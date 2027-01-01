"""``SemanticIndex.compare`` and ``comparison.difference``: what is measured, with which ranking, and what is told.

The expected values are computed here: from what the searches of an index give, from the scores that the store gives,
and with a bootstrap of its own.
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from collections.abc import Callable
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Sequence
from fractions import Fraction
import hashlib
import itertools
import json
import math
import random
import struct
import sys
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import override

import pytest

from index_subject import ORIGINAL
from index_subject import PROFILE
from index_subject import SOURCE
from index_subject import VERSION
from index_subject import Events
from index_subject import Limited
from index_subject import Model
from index_subject import built
from index_subject import opened
from index_subject import record
from memory_store import Database
from memory_store import MemoryStore
from terminology_semantic_index import evaluation_sets
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.errors import IndexCapabilityError
from terminology_semantic_index.errors import IndexCompatibilityError
from terminology_semantic_index.errors import IndexEvaluationError
from terminology_semantic_index.errors import IndexStateError
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextPolicy
from terminology_semantic_index.store import Candidates
from terminology_semantic_index.store import Filter
from terminology_semantic_index.store import RecordId
from terminology_semantic_index.words import split_words

if TYPE_CHECKING:
    from terminology_semantic_index.evaluation_sets import Questions
    from terminology_semantic_index.store import RecordRow

WEIGHTED = [f'weighted-0.{tenth}' for tenth in range(1, 10)]
NAMES = ['lexical', 'vector', *WEIGHTED, 'index', 'reciprocal-rank']
WORDS = ['liver', 'lung', 'cell', 'tumor', 'benign', 'acute', 'node', 'duct', 'renal', 'skin']

type Ask = Callable[[str], list[str]]


def is_set_aside(key: str, source: str = SOURCE) -> bool:
    return hashlib.sha256(f'{source}\0{key}'.encode()).digest()[0] % 2 == 1


def keys_of(prefix: str, set_aside: bool, count: int, source: str = SOURCE) -> list[str]:
    """Keys whose records belong to one part."""
    found = (f'{prefix}{number:03}' for number in range(1000))
    return [key for key in found if is_set_aside(key, source) is set_aside][:count]


def asked(query: str, *expected: object, category: str = 'any') -> dict[str, Any]:
    return {'query': query, 'category': category, 'expected': list(expected)}


def questions_of(queries: Sequence[dict[str, object]], *sources: str, version: str = 'questions-1') -> Questions:
    document = {'format': 1, 'version': version, 'sources': list(sources or (SOURCE,)), 'queries': list(queries)}
    return evaluation_sets.read_questions(json.dumps(document).encode())


def memory(model: Model | None = None, store: MemoryStore | None = None, **options: Any) -> SemanticIndex:
    return opened(store or MemoryStore(Database('comparison')), model, **options)


FIRST = keys_of('a', False, 3)
ASIDE = keys_of('b', True, 3)
SMALL = [*FIRST, *ASIDE]


def small(model: Model | None = None, store: MemoryStore | None = None, **options: Any) -> tuple[SemanticIndex, str]:
    """Six records with the name ``name of KEY``; the question ``name KEY`` equals no name."""
    index = memory(model, store, **options)
    return index, built(index, [record(key, f'name of {key}') for key in SMALL]).build_id


def named(key: str) -> dict[str, object]:
    return asked(f'name {key}', key)


# Rankings, on data where they differ


def scattered() -> tuple[list[SourceRecord], list[dict[str, object]]]:
    """Records and questions from few words, so that words and vectors rank them unlike and many scores are equal."""
    draw = random.Random(2)  # noqa: S311

    def text(least: int, most: int) -> str:
        return ' '.join(draw.choices(WORDS, k=draw.randint(least, most)))

    records = [record(f'C{number:02}', text(2, 3), text(1, 4), text(3, 8)) for number in range(40)]
    names = [dict(one.fields)['name'] for one in records]
    queries: dict[str, None] = dict.fromkeys([*names[:8], 'zz', 'zz cell'])
    while len(queries) < 100:
        queries[text(1, 3)] = None

    def answers(query: str) -> list[str]:
        sharing = [one.key for one in records if set(query.split()) & set(' '.join(t for _, t in one.fields).split())]
        key = draw.choice(sharing or [one.key for one in records])
        # Some questions name a second record, always the same one of the same part, so that small groups are linked.
        half = [one.key for one in records if is_set_aside(one.key) == is_set_aside(key)]
        partner = half[min(half.index(key) ^ 1, len(half) - 1)]
        return draw.sample([key, partner], k=2) if draw.random() < 0.4 and partner != key else [key]

    return records, [asked(query, *answers(query), category=f'{len(query.split())}-words') for query in queries]


def measured(queries: Sequence[dict[str, Any]], records: Sequence[SourceRecord]) -> list[dict[str, Any]]:
    """The questions that equal no name."""
    names = {dict(one.fields)['name'] for one in records}
    return [query for query in queries if query['query'] not in names]


def part_of(query: dict[str, Any]) -> str:
    return 'set_aside' if is_set_aside(min(query['expected'])) else 'chosen_on'


def of_part(queries: Sequence[dict[str, Any]], part: str) -> list[dict[str, Any]]:
    return [query for query in queries if part_of(query) == part]


def groups_of(queries: Sequence[dict[str, Any]]) -> list[set[str]]:
    """The records that questions link with each other."""
    groups: list[set[str]] = []
    for query in queries:
        joined = [group for group in groups if group & set(query['expected'])]
        groups = [group for group in groups if group not in joined] + [set(query['expected']).union(*joined)]
    return groups


def best_scores(store: MemoryStore, build_id: str, model: Model, query: str) -> tuple[dict[str, float], ...]:
    """The best word score and the best similarity of each record, from the fields that the store gives."""
    vector = model.embed_query(query)
    found: Candidates = store.candidates(build_id, query.split(), struct.pack(f'<{len(vector)}f', *vector), Filter())
    lists: tuple[dict[str, float], ...] = ({}, {})
    for scores, best in zip((found.lexical, found.similarity), lists, strict=True):
        for at, score in zip(found.record.tolist(), scores.tolist(), strict=True):
            key = found.records[at].key
            if not math.isnan(score):
                best[key] = max(score, best.get(key, -math.inf))
    return lists


def reciprocal_rank(lists: Iterable[dict[str, float]]) -> list[str]:
    sums: dict[str, Fraction] = defaultdict(Fraction)
    for best in lists:
        for key, score in best.items():
            sums[key] += Fraction(1, 60 + 1 + sum(other > score for other in best.values()))
    return sorted(sums, key=lambda key: (-sums[key], key))[:10]


def rankings_of(index: SemanticIndex, build_id: str) -> dict[str, Ask]:
    """Each named ranking, asked in another way than by ``compare``."""

    def searched(searcher: SemanticIndex, mode: Any) -> Ask:
        return lambda query: [hit.record.key for hit in searcher.search_build(build_id, query, mode=mode).hits]

    store, model = index.store, index.provider
    assert isinstance(store, MemoryStore) and isinstance(model, Model)
    weighted = {
        f'weighted-0.{tenth}': searched(
            SemanticIndex(store, model, ranking=Ranking(lexical_weight=tenth / 10, vector_weight=1 - tenth / 10)),
            'hybrid',
        )
        for tenth in range(1, 10)
    }
    return {
        'lexical': searched(index, 'lexical'),
        'vector': searched(index, 'vector'),
        **weighted,
        'index': searched(index, 'hybrid'),
        'reciprocal-rank': lambda query: reciprocal_rank(best_scores(store, build_id, model, query)),
    }


def rank_of(ranked: Sequence[str], expected: Any) -> int | None:
    return next((rank for rank, key in enumerate(ranked, 1) if key in expected), None)


def reciprocal(rank: int | None) -> Fraction:
    return Fraction(1, rank) if rank else Fraction(0)


def ranks_of(queries: Sequence[dict[str, Any]], ask: Ask) -> list[int | None]:
    return [rank_of(ask(query['query']), query['expected']) for query in queries]


def measures(ranks: Sequence[int | None]) -> dict[str, object] | None:
    if not ranks:
        return None
    count = len(ranks)
    return {
        'questions': count,
        'hit_at_1': pytest.approx(sum(rank == 1 for rank in ranks) / count),
        'hit_at_5': pytest.approx(sum(rank is not None and rank <= 5 for rank in ranks) / count),
        'mrr_at_10': pytest.approx(float(sum(map(reciprocal, ranks), Fraction(0)) / count)),
    }


def shares_words(query: dict[str, Any], records: Sequence[SourceRecord]) -> bool:
    words = set(split_words(query['query']))
    texts = (text for one in records if one.key in query['expected'] for _, text in one.fields)
    return bool(words) and any(words <= set(split_words(text)) for text in texts)


def scored(
    queries: Sequence[dict[str, Any]], ranks: Sequence[int | None], records: Sequence[SourceRecord]
) -> dict[str, object]:
    categories: dict[str, list[int | None]] = defaultdict(list)
    words: dict[bool, list[int | None]] = defaultdict(list)
    for query, rank in zip(queries, ranks, strict=True):
        categories[query['category']].append(rank)
        words[shares_words(query, records)].append(rank)
    return {
        'all': measures(ranks),
        'categories': {name: measures(found) for name, found in categories.items()},
        'shared_words': measures(words[True]),
        'other_words': measures(words[False]),
    }


def answered(query: dict[str, Any], ranks: dict[str, int | None]) -> dict[str, object]:
    return {
        'query': query['query'],
        'category': query['category'],
        'expected': [{'source': SOURCE, 'key': key} for key in query['expected']],
        'part': part_of(query),
        'ranks': ranks,
    }


def choice(ranks: dict[str, list[int | None]], weight: float) -> str:
    sums = {name: sum(map(reciprocal, found), Fraction(0)) for name, found in ranks.items()}
    best = [name for name in NAMES if sums[name] == max(sums.values())]
    if 'index' in best:
        return 'index'
    weighted = [name for name in best if name in WEIGHTED]
    nearest = sorted(weighted, key=lambda name: (round(abs(float(name[-3:]) - weight), 6), name))
    return (nearest or best)[0]


CASES: dict[str, tuple[int | None, Ranking]] = {
    'every-record': (None, ORIGINAL),
    'window-and-other-weights': (15, Ranking(lexical_weight=0.25, vector_weight=0.75)),
}


@pytest.mark.parametrize(('window', 'ranking'), CASES.values(), ids=CASES)
def test_each_ranking_is_measured_on_the_first_part_as_its_name_says(window: int | None, ranking: Ranking) -> None:
    records, queries = scattered()
    index = memory(Model(8), MemoryStore(Database('comparison'), window=window), ranking=ranking)
    build_id = built(index, records).build_id
    kept = measured(queries, records)
    first = of_part(kept, 'chosen_on')
    asks = rankings_of(index, build_id)
    lists = {name: tuple(tuple(ask(query['query'])) for query in first) for name, ask in asks.items()}
    assert len(set(lists.values())) == len(NAMES), 'the data must tell every ranking from every other one'
    ranks = {name: ranks_of(first, asks[name]) for name in NAMES}

    report: Any = index.compare(build_id, questions_of(queries))

    assert [one['name'] for one in report['rankings']] == NAMES
    for one in report['rankings']:
        assert one == {'name': one['name'], **scored(first, ranks[one['name']], records)}, one['name']
    assert report['answers'] == [
        answered(query, {name: ranks[name][number] for name in NAMES}) for number, query in enumerate(first)
    ]
    assert report['chosen'] == choice(ranks, ranking.lexical_weight)
    assert report['final'] is None
    assert report['window'] == window
    assert report['exact'] == len(queries) - len(kept) >= 8
    assert report['skipped'] == 0
    assert report['questions'] == {'chosen_on': len(first), 'set_aside': len(kept) - len(first)}
    assert report['groups'] == {part: len(groups_of(of_part(kept, part))) for part in ('chosen_on', 'set_aside')}


def resampled(groups: Sequence[Sequence[Fraction]]) -> tuple[float, float]:
    """The interval of a bootstrap of 20,000 draws of whole records."""
    draw = random.Random(1)  # noqa: S311
    sums = [(float(sum(group)), len(group)) for group in groups]
    means: list[float] = []
    for _ in range(20_000):
        drawn = draw.choices(sums, k=len(sums))
        means.append(sum(total for total, _ in drawn) / sum(count for _, count in drawn))
    means.sort()
    return means[499], means[19_499]


class Meanwhile(MemoryStore):
    """After the first question another model is there, and after the second one the old one again."""

    model: Model | None = None
    asked: int = 0

    @override
    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        found = super().candidates(build_id, words, vector, condition)
        if self.model is not None:
            self.asked += 1
            self.model.revision = 'another' if self.asked == 1 else 'v1'
        return found


@pytest.mark.parametrize(('stored', 'first'), [('v1', 'v1'), (None, 'v1'), (None, None)])
def test_a_model_that_changes_for_one_question_ends_the_comparison(stored: str | None, first: str | None) -> None:
    model, store = Model(revision=stored), Meanwhile(Database('comparison'))
    index, build = small(model, store)
    model.revision = first  # a build of an unknown revision accepts every one
    store.model = model

    with pytest.raises(IndexCompatibilityError):
        _ = index.compare(build, questions_of([named(key) for key in SMALL]))


def test_the_part_set_aside_is_scored_with_the_difference_to_the_index_and_its_interval() -> None:
    records, queries = scattered()
    index = memory(Model(8), ranking=ORIGINAL)
    build_id = built(index, records).build_id
    asks = rankings_of(index, build_id)
    kept = measured(queries, records)
    aside = of_part(kept, 'set_aside')
    judged = questions_of(queries)
    before: Any = index.compare(build_id, judged)

    report: Any = index.compare(build_id, judged, final=True)

    unchanged = [one for one in report['answers'] if one['part'] == 'chosen_on']
    assert {**report, 'final': None, 'answers': unchanged} == before
    chosen = report['chosen']
    assert chosen in WEIGHTED, 'the data must give a fifth ranking to score'
    final = report['final']
    names = ['index', chosen, 'lexical', 'vector', 'reciprocal-rank']
    assert [one['name'] for one in final['rankings']] == names
    ranks = {name: ranks_of(aside, asks[name]) for name in names}
    assert [one['query'] for one in report['answers']] == [query['query'] for query in kept]
    assert [one for one in report['answers'] if one['part'] == 'set_aside'] == [
        answered(query, {name: ranks[name][number] for name in names}) for number, query in enumerate(aside)
    ]
    base = list(map(reciprocal, ranks['index']))
    for one in final['rankings']:
        name = one['name']
        expected = scored(aside, ranks[name], records)
        assert {key: one[key] for key in expected} == expected, name
        if name == 'index':
            assert one['difference'] is None
            continue
        reciprocals = list(map(reciprocal, ranks[name]))
        gains = [mine - theirs for mine, theirs in zip(reciprocals, base, strict=True)]
        groups = [
            [gain for query, gain in zip(aside, gains, strict=True) if query['expected'][0] in group]
            for group in groups_of(aside)
        ]
        low, high = resampled(groups)
        difference = one['difference']
        assert difference.keys() == {'mrr_at_10', 'low', 'high'}
        assert difference['mrr_at_10'] == pytest.approx(float(sum(reciprocals) - sum(base)) / len(aside)), name
        # Another seed moves an end by about 1.5 % of the width; an interval of 90 % or 99 % by 8 % and more.
        assert (difference['low'], difference['high']) == pytest.approx((low, high), abs=0.06 * (high - low)), name
    [mine] = [one for one in final['rankings'] if one['name'] == chosen]
    assert final['better'] is (mine['difference']['low'] > 0)


def test_the_same_call_gives_the_same_report_in_plain_data() -> None:
    records, queries = scattered()
    index = memory(Model(8))
    build_id = built(index, records).build_id
    judged = questions_of(queries)

    report = index.compare(build_id, judged, final=True)
    random.seed(1)
    again = index.compare(build_id, judged, final=True)

    assert again == report == json.loads(json.dumps(report))


def test_shared_words_are_all_words_of_a_question_in_one_text_of_one_expected_record() -> None:
    index = memory()
    one, two = keys_of('K', False, 2)
    records = [record(one, 'alpha beta', 'gamma delta'), record(two, 'epsilon', 'zeta eta')]
    build_id = built(index, records).build_id
    shared = [
        asked('BETA, alpha!', one, category='other order, case and marks'),
        asked('delta', one, category='a synonym'),
        asked('eta zeta', one, two, category='the second record'),
    ]
    other = [
        asked('alpha gamma', one, category='two texts'),
        asked('alpha epsilon', one, two, category='two records'),
        asked('beta theta', one, category='one word of two'),
        asked('?!', one, category='no word'),
    ]

    report: Any = index.compare(build_id, questions_of(shared + other))

    for ranking in report['rankings']:
        name = ranking['name']
        ranks = [answer['ranks'][name] for answer in report['answers']]
        expected = (measures(ranks[: len(shared)]), measures(ranks[len(shared) :]))
        assert (ranking['shared_words'], ranking['other_words']) == expected, name


# Made scores: each question has its own word and its own two dimensions, so the block of one does not touch another.


class Directed(Model):
    """A model whose similarity of a query and a text of the same block is what the table says."""

    def __init__(self, table: dict[str, tuple[int, float]], blocks: int) -> None:
        super().__init__(2 * blocks)
        self.table = table

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        return [self._vector(*self.table[text]) for text in texts]

    def _vector(self, block: int, cosine: float) -> list[float]:
        vector = [0.0] * self.dimensions
        vector[2 * block : 2 * block + 2] = cosine, math.sqrt(1 - cosine**2)
        return vector


class Counted(MemoryStore):
    """The word score of a field is how often it has the word."""

    @override
    def _weight(self, fields: int, holders: int, occurrences: int) -> float:
        return float(occurrences)


# A field is (times the word of its block, similarity). With the word scores from 1 to 101 and the similarities from 0 to
# 1, a field has the two scores (times - 1) / 100 and the similarity. The first record of a block is the expected one.
# The index (0.55) finds it second behind a record that scores 0.56 with all weights; weighted-0.5 finds it first.
GAIN = (((101, 0.0), (19, 1.0)), ((57, 0.56),))
# The other way round: first with the index, second with weighted-0.5 and vector.
LOSS = (((101, 0.05),), ((11, 1.0),))
# First with every ranking.
SAME = (((101, 1.0),),)

type Block = tuple[tuple[tuple[int, float], ...], ...]


def made(
    blocks: Sequence[tuple[Block, bool, int]], ranking: Ranking | None = None, without: Sequence[int] = ()
) -> tuple[SemanticIndex, str, Questions]:
    """An index for blocks of (scores, whether it is set aside, number of questions about its expected record).

    The build lacks the expected record of each block whose number is in ``without``.
    """
    records: list[SourceRecord] = []
    queries: list[dict[str, object]] = []
    table: dict[str, tuple[int, float]] = {}
    for number, (shape, set_aside, repeats) in enumerate(blocks):
        word = f'w{number}'
        [expected] = keys_of(f'k{number}-', set_aside, 1)
        anchor = f'{word} end'
        table[anchor] = (number, 0.0)
        records.append(record(f'z{number}', anchor))
        for key, fields in zip(
            (expected, *(f'y{number}-{other}' for other in range(1, len(shape)))), shape, strict=True
        ):
            texts = [' '.join([word] * times) for times, _ in fields]
            table |= {text: (number, cosine) for text, (_, cosine) in zip(texts, fields, strict=True)}
            if key != expected or number not in without:
                records.append(record(key, *texts))
        for repeat in range(repeats):
            query = ' '.join([word, *['pad'] * repeat])
            table[query] = (number, 1.0)
            queries.append(asked(query, expected))
    store = Counted(Database('made'))
    index = memory(Directed(table, len(blocks)), store, ranking=ranking or ORIGINAL)
    return index, built(index, records).build_id, questions_of(queries)


HALF = Ranking(lexical_weight=0.5, vector_weight=0.5)
# The rankings with the best MRR on the first part, and the one of them that is chosen.
TIES: dict[str, tuple[Block, Ranking, set[str], str]] = {
    'all': ((((101, 1.0),), ((2, 0.01),)), ORIGINAL, set(NAMES), 'index'),
    'as-far-below-as-above': (GAIN, ORIGINAL, {'lexical', 'vector', *WEIGHTED}, 'weighted-0.5'),
    # Here the second field of the expected record has no word score beyond the least, so 0.5 is where it is lowest.
    'as-far-from-other-weights': (
        (((101, 0.0), (1, 1.0)), ((53, 0.52),)),
        HALF,
        {'lexical', 'vector', *WEIGHTED} - {'weighted-0.5'},
        'weighted-0.4',
    ),
    'no-weighted': ((GAIN[0], ((96, 0.95),)), ORIGINAL, {'lexical', 'vector'}, 'lexical'),
}


@pytest.mark.parametrize(('shape', 'ranking', 'best', 'chosen'), TIES.values(), ids=TIES)
def test_a_tie_goes_to_the_ranking_of_the_index_or_the_nearest_weight_and_none_is_scored_twice(
    shape: Block, ranking: Ranking, best: set[str], chosen: str
) -> None:
    index, build_id, judged = made([(shape, False, 1), (SAME, True, 1)], ranking)

    report: Any = index.compare(build_id, judged, final=True)

    means = {one['name']: one['all']['mrr_at_10'] for one in report['rankings']}
    found = {name for name, mean in means.items() if mean == max(means.values())}
    assert found - {'reciprocal-rank'} == best - {'reciprocal-rank'}
    assert report['chosen'] == chosen
    scored_names = [one['name'] for one in report['final']['rankings']]
    assert scored_names == list(dict.fromkeys(['index', chosen, 'lexical', 'vector', 'reciprocal-rank']))
    assert report['final']['better'] is False


def test_rankings_with_equal_sums_of_ranks_are_a_tie_also_if_their_ranks_differ() -> None:
    """The index finds the answers at 1, 3, 3 and every other ranking at 1, 2, 6. In binary numbers these means differ."""
    best = ((101, 1.0),)
    behind_the_flat_one_with_the_index = ((100, 0.0), (19, 0.99))
    flat = ((57, 0.56),)
    second = (behind_the_flat_one_with_the_index, best, flat)
    sixth = (flat, best, best, *[behind_the_flat_one_with_the_index] * 3)
    index, build_id, judged = made([(shape, False, 1) for shape in (SAME, second, sixth)])

    report: Any = index.compare(build_id, judged)

    found = [one['ranks'] for one in report['answers']]
    assert [ranks['index'] for ranks in found] == [1, 3, 3]
    assert {tuple(ranks[name] for ranks in found) for name in NAMES if name != 'index'} == {(1, 2, 6)}
    assert report['chosen'] == 'index'


def all_draws(groups: Sequence[Sequence[Fraction]]) -> dict[Fraction, int]:
    """In how many of all draws of as many records as there are each mean comes out."""
    ways: dict[tuple[Fraction, int], int] = {(Fraction(0), 0): 1}
    for _ in groups:
        following: dict[tuple[Fraction, int], int] = defaultdict(int)
        for (total, count), number in ways.items():
            for group in groups:
                following[total + sum(group), count + len(group)] += number
        ways = following
    means: dict[Fraction, int] = defaultdict(int)
    for (total, count), number in ways.items():
        means[total / count] += number
    return means


def percentiles(groups: Sequence[Sequence[Fraction]]) -> tuple[float, float]:
    """The 2.5 and 97.5 percentiles of all draws, by counting every one."""
    distribution = all_draws(groups)
    draws = sum(distribution.values())
    reached = list(itertools.accumulate(distribution[mean] for mean in sorted(distribution)))
    low, high = (
        sorted(distribution)[bisect.bisect_left(reached, level * draws)]
        for level in (Fraction(25, 1000), Fraction(975, 1000))
    )
    return float(low), float(high)


UP, DOWN, EVEN = Fraction(1, 2), Fraction(-1, 2), Fraction(0)
# The blocks that are set aside, the differences of weighted-0.5 to the index for each record, and whether it is better.
ASIDE_CASES: dict[str, tuple[list[tuple[Block, int]], list[list[Fraction]], bool]] = {
    'gain-everywhere': ([(GAIN, 1)] * 10, [[UP]] * 10, True),
    'gain-everywhere-but-few-records': ([(GAIN, 1)] * 8 + [(GAIN, 9)], [[UP]] * 8 + [[UP] * 9], False),
    'interval-above-0': ([(GAIN, 1)] * 5 + [(SAME, 1)] * 5, [[UP]] * 5 + [[EVEN]] * 5, True),
    'interval-touches-0': ([(GAIN, 4)] + [(SAME, 1)] * 9, [[UP] * 4] + [[EVEN]] * 9, False),
    'loss': ([(LOSS, 1)] * 10, [[DOWN]] * 10, False),
}


@pytest.mark.parametrize(('blocks', 'differences', 'better'), ASIDE_CASES.values(), ids=ASIDE_CASES)
def test_the_chosen_ranking_is_better_only_if_the_interval_of_drawn_records_is_above_0(
    blocks: list[tuple[Block, int]], differences: list[list[Fraction]], better: bool
) -> None:
    first = [(GAIN, False, 1)] * 2
    index, build_id, judged = made([*first, *[(shape, True, repeats) for shape, repeats in blocks]])

    report: Any = index.compare(build_id, judged, final=True)

    assert report['chosen'] == 'weighted-0.5'
    chosen = report['final']['rankings'][1]
    low, high = percentiles(differences)
    mean = sum(map(sum, differences), Fraction(0)) / sum(map(len, differences))
    assert chosen['name'] == 'weighted-0.5'
    assert chosen['difference'] == pytest.approx({'mrr_at_10': float(mean), 'low': low, 'high': high})
    assert report['final']['better'] is better


# The parts


class Noted(MemoryStore):
    """Notes the words that the store is searched for, and how often the candidates are read."""

    def __init__(self, database: Database) -> None:
        super().__init__(database)
        self.reads: int = 0
        self.searched: list[str] = []

    @override
    def words(self, build_id: str, words: Sequence[str], condition: Filter) -> Generator[tuple[RecordId, int, float]]:
        self.searched += words
        return super().words(build_id, words, condition)

    @override
    def candidates(self, build_id: str, words: Sequence[str], vector: bytes, condition: Filter) -> Candidates:
        self.reads += 1
        self.searched += words
        return super().candidates(build_id, words, vector, condition)


class Heard(Model):
    """Notes the texts that it is asked to embed."""

    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        given = list(texts)
        self.texts += given
        return super().embed(given)


def test_without_final_nothing_of_the_part_set_aside_is_computed_or_told() -> None:
    model, store = Heard(), Noted(Database('comparison'))
    index, build_id = small(model, store)
    queries = [named(key) for key in FIRST] + [asked(f'name {key}', key, category='hidden') for key in ASIDE]
    model.texts.clear()

    report: Any = index.compare(build_id, questions_of(queries))

    assert sorted(model.texts) == sorted(f'name {key}' for key in FIRST)
    assert {*FIRST} <= {*store.searched} and not {*ASIDE} & {*store.searched}
    assert report['final'] is None and report['questions'] == {'chosen_on': 3, 'set_aside': 3}
    told = json.dumps(report).replace(build_id, '')  # which is random and could hold a key by chance
    assert 'hidden' not in told and not any(key in told for key in ASIDE)


def test_each_question_is_embedded_once_without_outer_blanks_and_read_at_most_twice() -> None:
    model, store = Heard(), Noted(Database('comparison'))
    index, build_id = small(model, store)
    judged = questions_of([asked(f' \tname {key} \n', key) for key in SMALL])
    model.texts.clear()

    report: Any = index.compare(build_id, judged, final=True)

    assert sorted(model.texts) == sorted(f'name {key}' for key in SMALL)
    assert 0 < store.reads <= 2 * len(SMALL)
    assert report['answers'][0]['ranks']['index'] == 1
    assert {one['query']: one['searched_query'] for one in report['answers']} == {
        f' \tname {key} \n': f'name {key}' for key in SMALL
    }


def test_the_order_of_the_questions_and_of_their_records_does_not_change_the_parts() -> None:
    index, build_id = small()
    queries = [asked(f'name {a}', a, b, category=a) for a, b in zip(FIRST, ASIDE, strict=True)]
    queries += [asked(f'name {b}', b, a, category=b) for a, b in zip(FIRST, ASIDE, strict=True)]
    turned = [{**one, 'expected': one['expected'][::-1]} for one in reversed(queries)]

    one: Any = index.compare(build_id, questions_of(queries))
    two: Any = index.compare(build_id, questions_of(turned))

    for key in ('questions', 'rankings', 'chosen'):
        assert one[key] == two[key], key
    # The smallest record names the part, whatever place it has in the list.
    aside = sum(is_set_aside(min(a, b)) for a, b in zip(FIRST, ASIDE, strict=True)) * 2
    assert one['questions'] == {'chosen_on': len(queries) - aside, 'set_aside': aside}


def test_the_part_is_that_of_the_first_record_by_key_and_then_by_source() -> None:
    sources = ('alpha-source', 'zeta-source')
    profile = Profile(
        kinds=PROFILE.kinds, policies={name: TextPolicy(name=name) for name in sources}, attributes=('status',)
    )

    def found(prefix: str, first: bool, second: bool, one: str, two: str) -> str:
        """A key that puts the record of source ``one`` in the part ``first`` and that of ``two`` in ``second``."""
        keys = (f'{prefix}{number}' for number in range(1000))
        return next(key for key in keys if (is_set_aside(key, one), is_set_aside(key, two)) == (first, second))

    # The key decides before the source: 'a…' of zeta comes before 'b…' of alpha.
    low = found('a', True, True, 'zeta-source', 'zeta-source')
    high = found('b', False, False, 'alpha-source', 'alpha-source')
    # With one key the source decides.
    shared = found('c', True, False, 'alpha-source', 'zeta-source')
    plain = found('d', False, False, 'alpha-source', 'alpha-source')
    keys = [(low, 'zeta-source'), (high, 'alpha-source'), (shared, 'alpha-source'), (shared, 'zeta-source')]
    keys.append((plain, 'alpha-source'))
    index = memory()
    releases = [SourceRelease(name, VERSION) for name in sources]
    records = [record(key, f'name {key} {source}', source=source) for key, source in keys]
    build_id = built(index, records, releases, profile).build_id

    def of(key: str, source: str) -> dict[str, str]:
        return {'source': source, 'key': key}

    queries = [
        asked('one', of(high, 'alpha-source'), of(low, 'zeta-source')),
        asked('two', of(shared, 'zeta-source'), of(shared, 'alpha-source')),
        asked('three', of(plain, 'alpha-source')),
    ]

    report: Any = index.compare(build_id, questions_of(queries, *sources))

    assert report['questions'] == {'chosen_on': 1, 'set_aside': 2}
    assert report['releases'] == dict.fromkeys(sources, VERSION)


EXACT = [asked(f'name of {key}', key) for key in SMALL]
FEW: dict[str, tuple[list[dict[str, object]], bool, tuple[int, int]]] = {
    'nothing-to-choose-on': ([named(key) for key in ASIDE], False, (0, 3)),
    'nothing-to-choose-on-final': ([named(key) for key in ASIDE], True, (0, 3)),
    'nothing-set-aside': ([named(key) for key in FIRST], True, (3, 0)),
    'nothing-in-the-build': ([named('gone')], False, (0, 0)),
    'only-exact-names': (EXACT, False, (0, 0)),
}


@pytest.mark.parametrize(('queries', 'final', 'counts'), FEW.values(), ids=FEW)
def test_a_part_that_has_to_be_scored_and_has_no_question_is_refused(
    queries: list[dict[str, object]], final: bool, counts: tuple[int, int]
) -> None:
    index, build_id = small()

    with pytest.raises(IndexEvaluationError) as refusal:
        _ = index.compare(build_id, questions_of(queries), final=final)

    assert refusal.value.code == 'too_few_questions' and 'too few questions' in str(refusal.value)
    assert refusal.value.details == {'chosen_on': counts[0], 'set_aside': counts[1]}


def test_without_final_the_part_set_aside_may_be_empty() -> None:
    index, build_id = small()

    report: Any = index.compare(build_id, questions_of([named(FIRST[0])]))

    assert report['questions'] == {'chosen_on': 1, 'set_aside': 0}


# What is not measured, and what the report names


def test_a_question_that_equals_an_exact_name_or_has_no_record_in_the_build_is_counted_and_not_measured() -> None:
    index, build_id = small()
    lost = [f'x{number:03}' for number in range(105)]
    # Smaller than every key of the build, and in the other part than the record that is there.
    [aside_gone] = keys_of('0', True, 1)
    queries = [
        named(FIRST[0]),
        asked(f'  NAME of {FIRST[1]} ', FIRST[0], category='exact'),
        asked(f'name of {ASIDE[0]}', ASIDE[0], category='exact'),
        asked('nothing', *reversed(lost), category='gone'),
        # Without a record in the build and equal to a name: it counts as skipped only.
        asked(f'name of {FIRST[2]}', 'x000', category='gone'),
        asked(f'name {FIRST[1]}', aside_gone, FIRST[1], category='partly'),
    ]

    report: Any = index.compare(build_id, questions_of(queries), final=True)

    assert (report['skipped'], report['exact']) == (2, 2)
    assert report['questions'] == {'chosen_on': 1, 'set_aside': 1}
    records = sorted([aside_gone, *lost])[:100]
    assert report['missing'] == {'count': 106, 'records': [{'source': SOURCE, 'key': key} for key in records]}
    assert [one['query'] for one in report['answers']] == [f'name {FIRST[0]}', f'name {FIRST[1]}']
    for block, category in ((report['rankings'], 'any'), (report['final']['rankings'], 'partly')):
        assert {(one['all']['questions'], *one['categories']) for one in block} == {(1, category)}


def test_the_report_names_the_file_and_what_the_build_is_and_changes_nothing() -> None:
    events = Events()
    database = Database('comparison')
    index, build_id = small(store=MemoryStore(database), on_event=events)
    judged = questions_of([named(key) for key in SMALL])
    catalog, builds = database.catalog, index.list_builds()
    events.clear()

    report: Any = index.compare(build_id, judged, final=True)

    assert (database.catalog, index.list_builds(), list(events)) == (catalog, builds, [])
    assert report.keys() == {
        'build_id', 'set', 'releases', 'model', 'profile', 'ranking', 'window', 'missing', 'skipped', 'exact',
        'questions', 'groups', 'rankings', 'chosen', 'final', 'answers', 'shortened',
    }  # fmt: skip
    assert report['build_id'] == build_id
    assert report['set'] == {'version': 'questions-1', 'digest': judged.digest}
    assert report['releases'] == {SOURCE: VERSION}
    assert {key: report[key] for key in ('model', 'profile', 'ranking')} == index.evaluation_binding(build_id)
    assert (report['window'], report['skipped'], report['exact']) == (None, 0, 0)
    assert report['missing'] == {'count': 0, 'records': []}


@pytest.mark.parametrize(
    ('longest', 'told'),
    [(8, {'limit': '8 characters', 'kinds': {'name': 6, 'synonym': 0, 'definition': 0}}), (None, None)],
    ids=['counted', 'cannot-say'],
)
def test_the_report_says_which_texts_of_the_build_were_shortened(longest: int | None, told: object) -> None:
    builder, build_id = small(Limited(longest, '8 characters'))
    # The model that compares has another limit: the report is about the build.
    index = SemanticIndex(builder.store, Limited(1000, '1000 characters'))

    report: Any = index.compare(build_id, questions_of([named(key) for key in SMALL]))

    assert report['shortened'] == told


# Refusals


@pytest.mark.parametrize(
    ('provider', 'error'),
    [
        (None, IndexCapabilityError),
        (Model(model='other'), IndexCompatibilityError),
        (Model(revision='other'), IndexCompatibilityError),
    ],
    ids=['no-provider', 'other-model', 'other-revision'],
)
def test_an_index_without_the_model_of_the_build_does_not_compare(
    provider: Model | None, error: type[Exception]
) -> None:
    builder, build_id = small()

    with pytest.raises(error):
        _ = SemanticIndex(builder.store, provider).compare(build_id, questions_of([named(FIRST[0])]))


def test_without_numpy_nothing_is_compared_or_embedded(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Model()
    index, build_id = small(model)
    judged, calls = questions_of([named(FIRST[0])]), model.calls
    monkeypatch.setitem(sys.modules, 'numpy', None)

    with pytest.raises(IndexCapabilityError):
        _ = index.compare(build_id, judged)

    assert model.calls == calls


@pytest.mark.parametrize('state', ['unknown', 'discarded'])
def test_only_a_complete_build_is_compared(state: str) -> None:
    index, build_id = small()
    if state == 'discarded':
        index.discard_build(build_id)

    with pytest.raises(IndexStateError):
        _ = index.compare('0' * 32 if state == 'unknown' else build_id, questions_of([named(FIRST[0])]))


class Changing(Noted):
    """Ranks otherwise after the first read of candidates."""

    @property
    @override
    def ranking(self) -> str:
        return super().ranking + ('/upgraded' if self.reads else '')


def test_a_server_that_ranks_otherwise_during_the_comparison_gives_no_report() -> None:
    index, build_id = small(store=Changing(Database('comparison')))

    with pytest.raises(IndexStateError):
        _ = index.compare(build_id, questions_of([named(FIRST[0])]))


class Removing(Model):
    """Runs the pending action the first time it embeds after the action was set."""

    pending: Callable[[], object] | None = None

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        action, self.pending = self.pending, None
        if action is not None:
            _ = action()
        return super().embed(texts)


def test_a_comparison_whose_build_is_removed_meanwhile_raises() -> None:
    model = Removing()
    index, build_id = small(model)
    model.pending = lambda: SemanticIndex(index.store).discard_build(build_id)

    with pytest.raises(IndexStateError):
        _ = index.compare(build_id, questions_of([named(FIRST[0])]))

    assert model.pending is None


# Two reports


def difference(one: object, other: object, **options: str) -> dict[str, Any]:
    from terminology_semantic_index.comparison import difference as of_reports

    return of_reports(one, other, **options)  # pyright: ignore[reportArgumentType]


def reported(
    blocks: Sequence[tuple[Block, bool, int]], *, final: bool = True, without: Sequence[int] = ()
) -> dict[str, Any]:
    """The report of a build for these blocks, as it is read back from a file."""
    index, build_id, judged = made(blocks, without=without)
    return json.loads(json.dumps(index.compare(build_id, judged, final=final)))


def of_blocks(first: Block, *aside: tuple[Block, int]) -> list[tuple[Block, bool, int]]:
    return [(first, False, 1), *[(shape, True, repeats) for shape, repeats in aside]]


def expected_difference(*groups: Sequence[Fraction], left_out: int = 0) -> Any:
    low, high = percentiles(groups)
    count = sum(map(len, groups))
    mean = float(sum(map(sum, groups), Fraction(0)) / count)
    counts = {'questions': count, 'groups': len(groups), 'left_out': left_out}
    return pytest.approx({**counts, 'mrr_at_10': mean, 'low': low, 'high': high})


def test_the_difference_of_two_reports_is_one_minus_other_with_an_interval_over_drawn_records() -> None:
    one = reported(of_blocks(GAIN, (SAME, 4), (SAME, 1), (SAME, 1), (SAME, 1)))
    other = reported(of_blocks(SAME, (GAIN, 4), (SAME, 1), (SAME, 1), (SAME, 1)))
    before = json.dumps([one, other])

    assert difference(one, other) == expected_difference([UP] * 4, [EVEN], [EVEN], [EVEN])
    assert difference(other, one) == expected_difference([DOWN] * 4, [EVEN], [EVEN], [EVEN])
    assert json.dumps([one, other]) == before


# Which rankings and which part, and the difference of each of the two questions of that part.
ASKED: dict[str, tuple[dict[str, str], Fraction]] = {
    'index-of-both': ({}, UP),
    'chosen-of-one': ({'ranking': 'chosen'}, EVEN),
    'chosen-of-each': ({'ranking': 'chosen', 'other_ranking': 'chosen'}, EVEN),
    'chosen-of-the-other': ({'other_ranking': 'chosen'}, UP),
    'a-ranking-of-the-other': ({'other_ranking': 'vector'}, EVEN),
    'the-first-part': ({'part': 'chosen_on'}, DOWN),
    'a-ranking-of-the-first-part': ({'part': 'chosen_on', 'ranking': 'weighted-0.1'}, EVEN),
}


@pytest.mark.parametrize(('options', 'each'), ASKED.values(), ids=ASKED)
def test_the_difference_is_of_the_named_rankings_and_part(options: dict[str, str], each: Fraction) -> None:
    one = reported([(GAIN, False, 1), (GAIN, False, 1), (LOSS, True, 1), (LOSS, True, 1)])
    other = reported([(SAME, False, 1), (SAME, False, 1), (GAIN, True, 1), (GAIN, True, 1)])
    assert (one['chosen'], other['chosen']) == ('weighted-0.5', 'index')

    assert difference(one, other, **options) == expected_difference([each], [each])


def test_the_difference_leaves_out_and_counts_the_questions_that_only_one_report_measured() -> None:
    blocks = of_blocks(SAME, (SAME, 1), (SAME, 2), (SAME, 1), (SAME, 1))
    others = of_blocks(SAME, (GAIN, 1), (GAIN, 2), (GAIN, 1), (GAIN, 1))
    one = reported(blocks, without=[1])
    other = reported(others, without=[2])

    assert difference(one, other) == expected_difference([UP], [UP], left_out=3)


def test_the_difference_of_reports_that_cannot_be_compared_is_refused() -> None:
    blocks = of_blocks(GAIN, (SAME, 1), (SAME, 1))
    full = reported(blocks)
    index, build_id, judged = made(blocks)
    renamed = index.compare(
        build_id, questions_of([asked(q.query, q.expected[0].key) for q in judged.judgments], version='2'), final=True
    )
    unscored, apart = "'index' for the part 'set_aside'", "'weighted-0.1' for the part 'set_aside'"
    cases: list[tuple[str, str, object, object, dict[str, str]]] = [
        ('reports_differ', 'different questions', full, renamed, {}),
        ('not_scored', unscored, reported(blocks, final=False), full, {}),
        ('not_scored', unscored, full, reported(blocks, final=False), {}),
        ('not_scored', apart, full, full, {'ranking': 'weighted-0.1'}),
        ('not_scored', apart, full, full, {'other_ranking': 'weighted-0.1'}),
        ('too_few_questions', 'in common', reported(blocks, without=[1]), reported(blocks, without=[2]), {}),
    ]

    for code, told, one, other, options in cases:
        with pytest.raises(IndexEvaluationError) as refusal:
            _ = difference(one, other, **options)
        assert refusal.value.code == code and told in str(refusal.value), (code, options)


def test_records_with_one_key_in_two_sources_are_two_groups_of_a_difference() -> None:
    sources = ('alpha-source', 'zeta-source')
    profile = Profile(
        kinds=PROFILE.kinds, policies={name: TextPolicy(name=name) for name in sources}, attributes=('status',)
    )
    numbered = (f'k{number}' for number in range(1000))
    key = next(key for key in numbered if all(is_set_aside(key, source) for source in sources))
    other = keys_of('a', False, 1, sources[0])[0]
    index = memory()
    supplied = [record(one, f'name of {one} in {source}', source=source) for one in (key, other) for source in sources]
    build_id = built(index, supplied, [SourceRelease(name, VERSION) for name in sources], profile).build_id
    queries = [asked(f'name {source}', {'source': source, 'key': key}) for source in sources]
    queries.append(asked('name', {'source': sources[0], 'key': other}))
    report = json.loads(json.dumps(index.compare(build_id, questions_of(queries, *sources), final=True)))

    told = difference(report, report)

    assert (told['questions'], told['groups']) == (2, 2)


def test_an_interval_that_ends_at_0_ends_exactly_there() -> None:
    """Thirds and sixths leave a rest in binary numbers, which would make a ranking better that is not."""
    ranks = [(6, None), (1, None), (3, 5), (2, 9), (4, 3), *[(1, 1)] * 35]

    def report(side: int) -> dict[str, object]:
        answers = [
            {
                'query': f'question {number}',
                'expected': [{'source': SOURCE, 'key': f'K{number}'}],
                'part': 'set_aside',
                'ranks': {'index': pair[side]},
            }
            for number, pair in enumerate(ranks)
        ]
        return {'set': {'version': '1', 'digest': 'same'}, 'chosen': 'index', 'answers': answers}

    assert difference(report(0), report(1))['low'] == 0


def test_questions_that_share_a_record_are_in_one_part_and_drawn_together() -> None:
    """Else a record could help to choose a ranking and then to confirm it."""
    chosen_on, set_aside = next((a, b) for a in FIRST for b in ASIDE if a < b)
    index, build_id = small()
    queries = [asked('name one', chosen_on), asked('name two', chosen_on, set_aside), asked('name three', set_aside)]

    report: Any = index.compare(build_id, questions_of(queries))

    assert report['questions'] == {'chosen_on': 3, 'set_aside': 0}
    better: Any = json.loads(json.dumps(report))
    for number, answer in enumerate(better['answers'], 1):
        answer['ranks']['index'] = number
    found = difference(better, report, part='chosen_on')
    assert found['low'] == found['high'] == pytest.approx(found['mrr_at_10'])


@pytest.mark.parametrize('order', list(itertools.permutations(range(3))))
def test_a_chain_of_questions_is_one_group_in_every_order(order: tuple[int, ...]) -> None:
    index, build_id = small()
    chain = [FIRST[0], *ASIDE]
    links = [asked(f'name link {number}', *pair) for number, pair in enumerate(itertools.pairwise(chain))]

    for queries in (
        [links[number] for number in order],
        [links[number] | {'expected': links[number]['expected'][::-1]} for number in order],
    ):
        report: Any = index.compare(build_id, questions_of(queries))

        assert report['questions'] == {'chosen_on': 3, 'set_aside': 0}
        assert report['groups'] == {'chosen_on': 1, 'set_aside': 0}


def test_the_halves_are_the_same_in_a_build_that_answers_a_linking_question_by_its_name() -> None:
    """Else two reports of the same questions could not be compared."""
    index, build_id = small()
    first, second = FIRST[0], ASIDE[0]
    judged = questions_of([asked('name one', first), asked('the link', first, second), asked('name two', second)])
    renamed = memory()
    other = built(renamed, [record(key, f'name of {key}') for key in SMALL] + [record('z', 'the link')]).build_id

    reports: list[Any] = [index.compare(build_id, judged), renamed.compare(other, judged)]

    assert [report['questions'] for report in reports] == [
        {'chosen_on': 3, 'set_aside': 0},
        {'chosen_on': 2, 'set_aside': 0},
    ]


def test_a_model_that_becomes_another_one_during_the_comparison_gives_no_report() -> None:
    class Changing(Model):
        @override
        def embed_query(self, text: str) -> Sequence[float]:
            vector = super().embed_query(text)
            self.revision = 'another'
            return vector

    index, build_id = small(Changing())

    with pytest.raises(IndexCompatibilityError):
        _ = index.compare(build_id, questions_of([named(key) for key in FIRST]))


def test_the_records_of_a_build_are_read_through_only_once() -> None:
    class Scanned(MemoryStore):
        scans = 0

        @override
        def scan(self, build_id: str) -> Generator[RecordRow]:
            self.scans += 1
            return super().scan(build_id)

    store = Scanned(Database('scanned'))
    index, build_id = small(store=store)

    _ = index.compare(build_id, questions_of([named(key) for key in SMALL]), final=True)

    assert store.scans == 1


def test_the_same_ranks_have_one_interval_in_every_order_and_in_both_ways() -> None:
    records, queries = scattered()
    index = memory(Model(8), ranking=ORIGINAL)
    build_id = built(index, records).build_id

    report, turned = (index.compare(build_id, questions_of(asks), final=True) for asks in (queries, queries[::-1]))

    of: Any = [
        {one['name']: one['difference'] for one in each['final']['rankings']} for each in cast('Any', (report, turned))
    ]
    assert of[0] == of[1]
    apart = difference(report, report, ranking='chosen')
    assert {key: apart[key] for key in ('mrr_at_10', 'low', 'high')} == of[0][cast('Any', report)['chosen']]
