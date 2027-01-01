"""What an evaluation compares, measures and reports. The engine asks the questions and stores the report."""

from __future__ import annotations

from dataclasses import asdict
from functools import partial
import json
import math
from typing import TYPE_CHECKING
from typing import cast

from .errors import IndexEvaluationError
from .fusion import MODES
from .ingest import utc_now

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from .catalog import Manifest
    from .evaluation_sets import EvaluationSet
    from .evaluation_sets import Floor
    from .evaluation_sets import Judgment
    from .fusion import Mode
    from .store import RecordId

__all__ = [
    'DEPTH',
    'MRR_UNITS',
    'binding',
    'expected_records',
    'first_rank',
    'missing_records',
    'plain_records',
    'rates',
    'records_of',
    'report_of',
    'require_same_binding',
    'versions_of',
]

# The hits of a query that count.
DEPTH = 10
# Each reciprocal rank through DEPTH is a whole number of these units.
MRR_UNITS = math.lcm(*range(1, DEPTH + 1))
_CUTOFF = 5
# How many missing records a report names.
_NAMED = 100

type Result = dict[str, object]


def binding(manifest: Manifest, ranking: str) -> Result:
    """The model, the profile and the ranking of a build, in the form of the file of a set."""
    return {
        'model': None if manifest.embedding is None else asdict(manifest.embedding),
        'profile': manifest.profile.digest,
        'ranking': cast('Result', json.loads(ranking)),
    }


def require_same_binding(judged: EvaluationSet, manifest: Manifest, ranking: str) -> None:
    differences = _differences(judged, manifest, ranking)
    if differences:
        raise IndexEvaluationError(
            f'Evaluation set {judged.version} was not measured for build {manifest.build_id}; '
            f'these differ: {", ".join(differences)}',
            code='calibration_mismatch',
            differences=differences,
        )


def _differences(judged: EvaluationSet, manifest: Manifest, ranking: str) -> dict[str, dict[str, object]]:
    """What differs, with the value of each side that has one."""
    stated: Result = {'model': asdict(judged.model), 'profile': judged.profile, 'ranking': json.loads(judged.ranking)}
    sides = {'set': _flat(stated), 'build': _flat(binding(manifest, ranking))}
    differences = {
        name: {side: parts[name] for side, parts in sides.items() if name in parts}
        for name in sorted({*sides['set'], *sides['build']})
        if not _is_same(name, sides['set'], sides['build'])
    }
    return differences | _other_releases(judged, manifest)


def _is_same(name: str, one: Result, other: Result) -> bool:
    """Whether both have it with the same value and type. For Python alone, 1, 1.0 and true are equal."""
    return name in one and name in other and json.dumps(one[name]) == json.dumps(other[name])


def _other_releases(judged: EvaluationSet, manifest: Manifest) -> dict[str, dict[str, object]]:
    versions = versions_of(manifest)
    if _accepts(judged.releases, versions):
        return {}
    stated = {source: named and list(named) for source, named in judged.releases.items()}
    return {'releases': {'set': stated, 'build': versions}}


def _accepts(releases: Mapping[str, tuple[str, ...] | None], versions: Mapping[str, str]) -> bool:
    if versions.keys() != releases.keys():
        return False
    return all(named is None or versions[source] in named for source, named in releases.items())


def _flat(parts: Result) -> Result:
    """The members of the objects under dotted names, such as ``model.revision``."""
    flat: Result = {}
    for name, value in parts.items():
        members = cast('Result', value) if isinstance(value, dict) else {'': value}
        flat.update({f'{name}.{member}' if member else name: one for member, one in members.items()})
    return flat


def versions_of(manifest: Manifest) -> dict[str, str]:
    return {release.source: release.version for release in manifest.releases}


def expected_records(judged: EvaluationSet) -> list[RecordId]:
    return records_of(judged.judgments)


def records_of(judgments: Iterable[Judgment]) -> list[RecordId]:
    return sorted({record for judgment in judgments for record in judgment.expected})


def missing_records(judgments: Iterable[Judgment], held: Collection[RecordId]) -> Result:
    """How many expected records the build does not have, with the names of the first ones."""
    missing = [record for record in records_of(judgments) if record not in held]
    return {'count': len(missing), 'records': plain_records(missing[:_NAMED])}


def report_of(
    judged: EvaluationSet,
    manifest: Manifest,
    ranking: str,
    held: Collection[RecordId],
    ask: Callable[[Mode, str], Sequence[RecordId]],
) -> Result:
    """Ask every question in every mode. ``held`` are those of the expected records that the build has."""
    missing = missing_records(judged.judgments, held)
    results: dict[Mode, Result] = {mode: _measured(judged.judgments, partial(ask, mode)) for mode in MODES}
    floors = {'vector': asdict(judged.vector), 'hybrid': asdict(judged.hybrid)}
    if judged.lexical is not None:
        floors['lexical'] = asdict(judged.lexical)
    return {
        'build_id': manifest.build_id,
        'set': {'version': judged.version, 'digest': judged.digest, 'test_only': judged.test_only},
        'releases': versions_of(manifest),
        **binding(manifest, ranking),
        'floors': floors,
        'evaluated_at': utc_now(),
        'passed': _is_passed(judged, manifest, results) and missing['count'] == 0,
        'score': min(cast('float', results['vector']['mrr_at_10']), cast('float', results['hybrid']['mrr_at_10'])),
        'missing': missing,
        'results': results,
    }


def plain_records(records: Iterable[RecordId]) -> list[dict[str, str]]:
    return [{'source': record.source, 'key': record.key} for record in records]


def _is_passed(judged: EvaluationSet, manifest: Manifest, results: Mapping[Mode, Result]) -> bool:
    if judged.test_only and manifest.kind == 'production':
        return False
    return _reaches_floors(judged, results)


def _reaches_floors(judged: EvaluationSet, results: Mapping[Mode, Result]) -> bool:
    """The lexical floor only counts if the set has one."""
    return (
        _reaches(results['vector'], judged.vector)
        and _reaches(results['hybrid'], judged.hybrid)
        and (judged.lexical is None or _reaches(results['lexical'], judged.lexical))
    )


def _reaches(result: Result, floor: Floor) -> bool:
    return cast('float', result['hit_at_5']) >= floor.hit_at_5 and cast('float', result['mrr_at_10']) >= floor.mrr_at_10


def _measured(judgments: Sequence[Judgment], ask: Callable[[str], Sequence[RecordId]]) -> Result:
    answers = [_answered(judgment, ask(judgment.query.strip())) for judgment in judgments]
    ranks = [cast('int | None', answer['first_expected_rank']) for answer in answers]
    return {'query_count': len(ranks), **rates(ranks), 'queries': answers}


def rates(ranks: Sequence[int | None]) -> Result:
    """The share of questions with an answer at 1 and up to 5, and the mean of 1 / rank. No answer counts as 0."""
    found = list(filter(None, ranks))
    return {
        'hit_at_1': ranks.count(1) / len(ranks),
        'hit_at_5': sum(rank <= _CUTOFF for rank in found) / len(ranks),
        'mrr_at_10': sum(MRR_UNITS // rank for rank in found if rank <= DEPTH) / (MRR_UNITS * len(ranks)),
    }


def first_rank(judgment: Judgment, ranked: Iterable[RecordId]) -> int | None:
    return next((rank for rank, record in enumerate(ranked, 1) if record in judgment.expected), None)


def _answered(judgment: Judgment, ranked: Sequence[RecordId]) -> Result:
    searched_query = judgment.query.strip()
    return {
        'query': judgment.query,
        **({'searched_query': searched_query} if searched_query != judgment.query else {}),
        'category': judgment.category,
        'expected': plain_records(judgment.expected),
        'ranked': plain_records(ranked),
        'first_expected_rank': first_rank(judgment, ranked),
    }
