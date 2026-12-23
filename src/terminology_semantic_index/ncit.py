"""NCI Thesaurus (NCIt) policy: the source profile, the concept code pattern and the packaged calibrations.

The engine does not import this module; a caller that indexes NCIt does.
"""

from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from pathlib import Path
import re
from typing import TYPE_CHECKING
from typing import NotRequired
from typing import Self
from typing import TypedDict
from typing import cast

from . import evaluation_sets
from .ingest import SourceRecord
from .sources import SourceProfile

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping

    from .evaluation_sets import EvaluationSet
    from .records import StoredRecord

__all__ = ['PROFILE', 'Concept', 'load_set', 'parse_set', 'production_set']

_CODE = re.compile(r'C[1-9][0-9]*')
# The terminology and SapBERT commit each packaged set was measured with. The files are byte copies without these keys,
# so they live here; the measurement records are linked from docs/index.md.
_SAPBERT = {'terminology': 'ncit', 'embedding_revision': '090663c3ae57bf35ffe4d0d468a2a88d03051a4d'}
_PACKAGED_BINDINGS = {'ncit-26.09d-sapbert-v1': _SAPBERT, 'ncit-26.11e-sapbert-v1': _SAPBERT}


def parse_set(value: object) -> EvaluationSet:
    """Parse a set of NCIt judgments; a packaged version is always bound to its own measurement."""
    return _bound(evaluation_sets.parse_set(value, code_pattern=_CODE))


def load_set(path: Path) -> EvaluationSet:
    """Load a set of NCIt judgments; a packaged version is always bound to its own measurement."""
    return _bound(evaluation_sets.load_set(path, code_pattern=_CODE))


def production_set() -> EvaluationSet:
    """The shipped engineering calibration, measured on full NCIt with SapBERT."""
    return load_set(Path(__file__).with_name('data') / 'ncit-26.11e-sapbert-v1.json')


def _bound(stated: EvaluationSet) -> EvaluationSet:
    measured = _PACKAGED_BINDINGS.get(stated.version)
    if measured is None:
        return stated
    if any(getattr(stated, key) not in {None, value} for key, value in measured.items()):
        raise ValueError(
            f'Evaluation set {stated.version} was measured with terminology {measured["terminology"]} and '
            f'embedding revision {measured["embedding_revision"]}; it accepts no other'
        )
    return replace(stated, **measured)


class _StoredConcept(TypedDict):
    code: str
    preferred_name: str
    source_vocabulary: str
    terminology: str
    release_version: str
    release_date: str | None
    retrieved_at: str
    source: str
    evidence: NotRequired[dict[str, object]]
    raw: NotRequired[dict[str, object]]


@dataclass(frozen=True, slots=True)
class Concept:
    """The EVS-shaped record that nci-sip-mcp stores."""

    code: str
    preferred_name: str
    source_vocabulary: str
    terminology: str
    release_version: str
    release_date: str | None
    retrieved_at: str
    source: str
    evidence: dict[str, object] = field(default_factory=dict)
    raw: dict[str, object] = field(default_factory=dict)

    def to_stored(self) -> dict[str, object]:
        return cast('dict[str, object]', asdict(self))

    def to_record(self) -> SourceRecord:
        """The record as the index takes it; the caller supplies the release of the build."""
        payload = self.to_stored()
        return replace(_project(payload), payload=payload)

    @classmethod
    def from_record(cls, record: StoredRecord) -> Self:
        """Restore a concept from a search hit or a snapshot."""
        return cls(**cast('_StoredConcept', cast('object', record.payload)))


def _project(payload: Mapping[str, object]) -> SourceRecord:
    evidence = _mapping(payload.get('evidence', {}))
    return SourceRecord(
        key=cast('str', payload['code']),
        fields=(
            ('name', cast('str', payload['preferred_name'])),
            *(('synonym', text) for text in _texts(evidence, 'synonyms', 'name')),
            *(('definition', text) for text in _texts(evidence, 'definitions', 'definition')),
        ),
        status=cast('str | None', _mapping(payload.get('raw', {})).get('conceptStatus')),
    )


def _mapping(value: object) -> Mapping[str, object]:
    return cast('Mapping[str, object]', value)


def _texts(evidence: Mapping[str, object], key: str, text: str) -> list[str]:
    return [cast('str', item[text]) for item in cast('Iterable[Mapping[str, object]]', evidence.get(key, ()))]


#: The store that nci-sip-mcp writes: EVS-shaped records, whose raw EVS identity must agree with the build's.
PROFILE = SourceProfile(
    'nci_si.sqlite3',
    identity_paths=((('raw', 'terminology'), 'source'), (('raw', 'version'), 'version')),
    project=_project,
)
