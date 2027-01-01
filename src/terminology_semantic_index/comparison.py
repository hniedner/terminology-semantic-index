"""Several rankings on one build, measured with the same questions, and the interval of a difference.

The section "Comparing rankings" of the overview says how to read a report.
"""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
import hashlib
from typing import TYPE_CHECKING
from typing import Literal
from typing import cast

from .arrays import load_numpy
from .building import require_kept_model
from .errors import IndexEvaluationError
from .evaluation import DEPTH
from .evaluation import MRR_UNITS
from .evaluation import binding
from .evaluation import first_rank
from .evaluation import missing_records
from .evaluation import plain_records
from .evaluation import rates
from .evaluation import records_of
from .evaluation import versions_of
from .fusion import Ranking
from .fusion import rank_by_places
from .fusion import rank_candidates
from .searching import Query
from .searching import Search
from .spool import stored_entries
from .store import Filter
from .store import RecordId
from .words import split_words

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from .catalog import Embedding
    from .catalog import Manifest
    from .embeddings import EmbeddingProvider
    from .evaluation_sets import Judgment
    from .evaluation_sets import Questions
    from .fusion import Ranked
    from .fusion import Span
    from .store import Candidates
    from .store import Store

__all__ = ['Measured', 'compare_rankings', 'difference']

type Part = Literal['chosen_on', 'set_aside']
type Result = dict[str, object]
# The words of each stored text of a record.
type _Texts = Mapping[RecordId, list[set[str]]]

_WEIGHTED = {
    f'weighted-{weight}': Ranking(lexical_weight=weight, vector_weight=1 - weight)
    for weight in (number / 10 for number in range(1, 10))
}
_NAMES = ('lexical', 'vector', *_WEIGHTED, 'index', 'reciprocal-rank')
# The usual constant of reciprocal rank fusion.
_CONSTANT = 60
_DRAWS, _SEED = 2000, 85
# With fewer independent groups a bootstrap gives intervals that are too narrow, and with one an interval of no width.
_FEWEST_GROUPS = 10


@dataclass(frozen=True, slots=True)
class _Answer:
    """The rank of the first expected record in each ranking, for one question."""

    judgment: Judgment
    part: Part
    shares_words: bool
    ranks: Mapping[str, int | None]


def compare_rankings(index: Measured, questions: Questions, *, final: bool) -> Result:
    """The report. The rankings are compared on the first part. The second is not searched unless ``final`` is true."""
    held = index.store.read(index.manifest.build_id, records_of(questions.judgments))
    there = [one for one in questions.judgments if not held.keys().isdisjoint(one.expected)]
    measured = index.without_exact(there)
    all_question_links = _linked(one.expected for one in questions.judgments)
    parts = _parts(measured, all_question_links)
    _require_questions(parts, final=final)
    report = {
        **index.described(),
        'set': {'version': questions.version, 'digest': questions.digest},
        'missing': missing_records(questions.judgments, held),
        'skipped': len(questions.judgments) - len(there),
        'exact': len(there) - len(measured),
        'questions': _sizes(parts),
        'groups': _groups(parts),
    }
    texts = index.words_of_texts(records_of(measured))
    answers = index.answers(parts['chosen_on'], 'chosen_on', _NAMES, texts)
    chosen = _choose(answers, index.ranking)
    report |= {'rankings': _measures(_NAMES, answers), 'chosen': chosen, 'final': None}
    if final:
        names = dict.fromkeys(('index', chosen, 'lexical', 'vector', 'reciprocal-rank'))
        second = index.answers(parts['set_aside'], 'set_aside', names, texts)
        report['final'] = _final(second, chosen)
        answers += second
    return {**report, 'answers': _in_order(answers, questions)}


@dataclass(slots=True)
class Measured:
    """The build that is searched, with the ranking and the model of the index."""

    store: Store
    manifest: Manifest
    ranking: Ranking
    provider: EmbeddingProvider
    # Of the provider, when the comparison began, with the revision as soon as it is known.
    model: Embedding

    def search(self, judgment: Judgment) -> Search:
        query = Query(text=judgment.query.strip(), limit=DEPTH, mode='hybrid', offset=0, condition=Filter())
        return Search(self.store, self.manifest, query, self.ranking)

    def without_exact(self, judgments: Iterable[Judgment]) -> list[Judgment]:
        """The questions that equal no name. Every ranking puts the same records first for the others."""
        return [one for one in judgments if not self.search(one).exact()]

    def described(self) -> Result:
        return {
            'build_id': self.manifest.build_id,
            'releases': versions_of(self.manifest),
            **binding(self.manifest, self.ranking.identity(self.store.ranking)),
            'window': self.store.window,
            'shortened': None if self.manifest.shortened is None else asdict(self.manifest.shortened),
        }

    def answers(
        self, judgments: Iterable[Judgment], part: Part, names: Collection[str], texts: _Texts
    ) -> list[_Answer]:
        """Ask every question once, and rank what comes back in each of the ways."""
        answers: list[_Answer] = []
        for one in judgments:
            found = self._found(one)
            ranks = {name: first_rank(one, found.first(name)) for name in names}
            answers.append(_Answer(one, part, _shares_words(one, texts), ranks))
        return answers

    def _found(self, judgment: Judgment) -> _Found:
        search = self.search(judgment)
        vector = search.vector(self.provider)
        self.model = require_kept_model(self.provider, self.model)
        words, _ = search.by_words(search.lexical_words())
        return _Found(words, search.candidates('hybrid', vector), self.ranking, search.query.span)

    def words_of_texts(self, wanted: Iterable[RecordId]) -> _Texts:
        """The words of each stored text of the wanted records."""
        records = set(wanted)
        return {
            entry.id: [set(split_words(text)) for _, text in entry.texts]
            for entry in stored_entries(self.store, self.manifest)
            if entry.id in records
        }


@dataclass(frozen=True, slots=True)
class _Found:
    """What the store gives for one question in each mode. No record equals the question."""

    words: list[Ranked]
    fields: Candidates
    ranking: Ranking
    span: Span

    def first(self, name: str) -> list[RecordId]:
        """The first records of the ranking with this name."""
        if name == 'reciprocal-rank':
            return rank_by_places(self.fields, _CONSTANT, self.span.limit)
        return [one.record for one in self._ranked(name)]

    def _ranked(self, name: str) -> list[Ranked]:
        match name:
            case 'lexical':
                return self.words
            case 'vector':
                # Also with a window: the records that are best by vector alone are among the candidates of both.
                return rank_candidates(self.fields, {}, self.ranking, 'vector', self.span)
            case _:
                return rank_candidates(self.fields, {}, _WEIGHTED.get(name, self.ranking), 'hybrid', self.span)


def _parts(judgments: Iterable[Judgment], groups: Mapping[RecordId, RecordId]) -> dict[Part, list[Judgment]]:
    parts: dict[Part, list[Judgment]] = {'chosen_on': [], 'set_aside': []}
    for one in judgments:
        parts[_part_of(groups[one.expected[0]])].append(one)
    return parts


def _linked(expected: Iterable[Sequence[RecordId]]) -> dict[RecordId, RecordId]:
    """For each record the smallest one of its group. Questions that share a record are in one group.

    So no record can help to choose a ranking and then to confirm it, and the bootstrap draws what depends on each other
    together.
    """
    above: dict[RecordId, RecordId] = {}

    def smallest(record: RecordId) -> RecordId:
        while (next_ := above.setdefault(record, record)) != record:
            above[record] = record = above[next_]  # a shorter way for the next question
        return record

    for records in expected:
        tops = [smallest(record) for record in records]
        above |= dict.fromkeys(tops, min(tops))
    return {record: smallest(record) for record in above}


def _part_of(record: RecordId) -> Part:
    """The half of a group, by its smallest record. It is the same in every run and build."""
    digest = hashlib.sha256(f'{record.source}\0{record.key}'.encode()).digest()
    return 'set_aside' if digest[0] % 2 else 'chosen_on'


def _require_questions(parts: Mapping[Part, Sequence[Judgment]], *, final: bool) -> None:
    if not parts['chosen_on'] or (final and not parts['set_aside']):
        raise IndexEvaluationError(
            'There are too few questions to compare rankings',
            code='too_few_questions',
            **_sizes(parts),
        )


def _groups(parts: Mapping[Part, Sequence[Judgment]]) -> dict[str, object]:
    """How many groups of questions each half has. Only these are independent of each other."""
    return {part: _number_of_groups(ones) for part, ones in parts.items()}


def _sizes(parts: Mapping[Part, Sequence[Judgment]]) -> dict[str, object]:
    return {part: len(ones) for part, ones in parts.items()}


def _shares_words(judgment: Judgment, texts: _Texts) -> bool:
    """Whether one text of an expected record holds all words of the question."""
    words = set(split_words(judgment.query))
    return bool(words) and any(words <= text for record in judgment.expected for text in texts.get(record, ()))


# Measuring


def _choose(answers: Sequence[_Answer], ranking: Ranking) -> str:
    """The best ranking by MRR@10. Of equal ones that of the index, then the nearest weights, then the first."""
    found = {name: sum(_worth(one.ranks[name]) for one in answers) for name in _NAMES}
    highest = max(found.values())
    return min((name for name in _NAMES if found[name] == highest), key=lambda name: _distance(name, ranking))


def _distance(name: str, ranking: Ranking) -> float:
    if name in _WEIGHTED:
        return round(abs(_WEIGHTED[name].lexical_weight - ranking.lexical_weight), 9)
    return -1.0 if name == 'index' else 1.0


def _measures(names: Iterable[str], answers: Sequence[_Answer]) -> list[Result]:
    return [_measure(name, answers) for name in names]


def _measure(name: str, answers: Sequence[_Answer]) -> Result:
    categories: dict[str, list[_Answer]] = {}
    by_words: dict[bool, list[_Answer]] = {True: [], False: []}
    for one in answers:
        categories.setdefault(one.judgment.category, []).append(one)
        by_words[one.shares_words].append(one)
    return {
        'name': name,
        'all': _rates_of(name, answers),
        'categories': {category: _rates_of(name, ones) for category, ones in sorted(categories.items())},
        'shared_words': _rates_of(name, by_words[True]),
        'other_words': _rates_of(name, by_words[False]),
    }


def _rates_of(name: str, answers: Sequence[_Answer]) -> Result | None:
    return {'questions': len(answers), **rates([one.ranks[name] for one in answers])} if answers else None


def _final(answers: Sequence[_Answer], chosen: str) -> Result:
    names = list(answers[0].ranks)
    apart = {name: _gain(name, answers) for name in names if name != 'index'}
    rankings = [{**_measure(name, answers), 'difference': apart.get(name)} for name in names]
    return {'rankings': rankings, 'better': _is_above_0(apart.get(chosen)) and _are_enough(answers)}


def _are_enough(answers: Iterable[_Answer]) -> bool:
    return _number_of_groups(one.judgment for one in answers) >= _FEWEST_GROUPS


def _is_above_0(interval: Mapping[str, float] | None) -> bool:
    return interval is not None and interval['low'] > 0


def _gain(name: str, answers: Sequence[_Answer]) -> dict[str, float]:
    return _interval(
        [one.judgment.expected for one in answers], [(one.ranks[name], one.ranks['index']) for one in answers]
    )


def _interval(
    expected: Sequence[Sequence[RecordId]], pairs: Sequence[tuple[int | None, int | None]]
) -> dict[str, float]:
    """The mean difference of 1 / rank, and a 95 % interval from a bootstrap that draws groups of linked questions."""
    numpy = load_numpy()
    gains = [_worth(one) - _worth(other) for one, other in pairs]
    of = _numbered(expected)
    sums, sizes = numpy.bincount(of, gains), numpy.bincount(of)
    draw = numpy.random.default_rng(_SEED)
    means: list[float] = []
    for _ in range(_DRAWS):
        drawn = draw.integers(0, len(sums), len(sums))
        means.append(float(sums[drawn].sum() / sizes[drawn].sum()) / MRR_UNITS)
    low, high = cast('list[float]', numpy.percentile(means, (2.5, 97.5)).tolist())
    return {'mrr_at_10': sum(gains) / len(gains) / MRR_UNITS, 'low': low, 'high': high}


def _numbered(expected: Sequence[Sequence[RecordId]]) -> list[int]:
    """The number of the group of each question, by the order of records: the order of questions does not count."""
    linked = _linked(expected)
    groups = [linked[records[0]] for records in expected]
    numbers = {group: number for number, group in enumerate(sorted(set(groups)))}
    return [numbers[group] for group in groups]


def _number_of_groups(judgments: Iterable[Judgment]) -> int:
    return len(set(_numbered([one.expected for one in judgments])))


def _worth(rank: int | None) -> int:
    """1 / rank in whole numbers, so that equal sums are equal and an interval that ends at 0 ends at 0."""
    return 0 if rank is None else MRR_UNITS // rank


def _in_order(answers: Iterable[_Answer], questions: Questions) -> list[Result]:
    places = {one.query: place for place, one in enumerate(questions.judgments)}
    return [_plain(one) for one in sorted(answers, key=lambda one: places[one.judgment.query])]


def _plain(answer: _Answer) -> Result:
    query = answer.judgment.query
    searched_query = query.strip()
    return {
        'query': query,
        **({'searched_query': searched_query} if searched_query != query else {}),
        'category': answer.judgment.category,
        'expected': plain_records(answer.judgment.expected),
        'part': answer.part,
        'ranks': dict(answer.ranks),
    }


# Two reports


def difference(
    one: Mapping[str, object],
    other: Mapping[str, object],
    *,
    ranking: str = 'index',
    other_ranking: str = 'index',
    part: str = 'set_aside',
) -> dict[str, object]:
    """How much more ``one`` finds than ``other``: two reports of ``compare`` with the same questions on two builds.

    So two models or stores are compared. The numbers are the difference in MRR@10 over the questions that both measured
    in this part, with a 95 % interval. ``left_out`` counts those that only one of them measured: with two profiles they
    can be many, and then the difference says little. ``chosen`` stands for the ranking that a report has chosen.

    ``IndexEvaluationError`` if the reports have other questions, or did not score this part or ranking.
    """
    if one['set'] != other['set']:
        raise IndexEvaluationError('The two reports were made with different questions', code='reports_differ')
    mine, others = _scored(one, ranking, part), _scored(other, other_ranking, part)
    both = sorted(mine.keys() & others.keys())
    if not both:
        raise IndexEvaluationError('The two reports have no question in common', code='too_few_questions')
    expected = [mine[query][0] for query in both]
    left_out = len(mine.keys() ^ others.keys())
    counts = {'questions': len(both), 'groups': len(set(_numbered(expected))), 'left_out': left_out}
    return {**counts, **_interval(expected, [(mine[query][1], others[query][1]) for query in both])}


def _scored(report: Mapping[str, object], ranking: str, part: str) -> dict[str, tuple[list[RecordId], int | None]]:
    """The records and the rank of each question in this part, by the text of the question."""
    name = cast('str', report['chosen']) if ranking == 'chosen' else ranking
    answers = _answers_of(report, part)
    scored = {cast('str', one['query']): (_expected(one), _ranks(one).get(name)) for one in answers}
    if name not in _names(answers):
        raise IndexEvaluationError(f'A report has no ranks of {name!r} for the part {part!r}', code='not_scored')
    return scored


def _answers_of(report: Mapping[str, object], part: str) -> list[Result]:
    return [one for one in cast('list[Result]', report['answers']) if one['part'] == part]


def _names(answers: Sequence[Result]) -> Collection[str]:
    """The rankings of a part. Each of its answers has all of them."""
    return _ranks(answers[0]) if answers else ()


def _ranks(answer: Result) -> dict[str, int | None]:
    return cast('dict[str, int | None]', answer['ranks'])


def _expected(answer: Result) -> list[RecordId]:
    return [RecordId(one['key'], one['source']) for one in cast('list[dict[str, str]]', answer['expected'])]
