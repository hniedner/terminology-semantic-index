"""167 NCIt concepts with recorded vectors, and what the original code answered (``fixtures/evaluation/PROVENANCE.md``)."""

from __future__ import annotations

from collections.abc import Iterable
import gzip
import json
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import override

from terminology_semantic_index.embeddings import EmbeddingProvider
from terminology_semantic_index.ingest import SourceRecord
from terminology_semantic_index.ingest import SourceRelease
from terminology_semantic_index.profile import Profile
from terminology_semantic_index.profile import TextKind
from terminology_semantic_index.profile import TextPolicy

if TYPE_CHECKING:
    from terminology_semantic_index.catalog import Manifest
    from terminology_semantic_index.engine import SemanticIndex

SAMPLE: dict[str, Any] = json.loads(
    gzip.decompress((Path(__file__).parent / 'fixtures' / 'evaluation' / 'recorded-sample.json.gz').read_bytes())
)
PROFILE = Profile(
    kinds=(
        TextKind(name='name', required=True, single=True, exact=True),
        TextKind(name='synonym'),
        TextKind(name='definition'),
    ),
    policies={'ncit': TextPolicy(name='ncit-fields-1')},
    attributes=('status',),
)


class RecordedModel(EmbeddingProvider):
    name = 'hashing'
    model = 'hashing-128'
    revision: str | None = 'hashing-v1'

    @override
    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        return [SAMPLE['vectors'][text] for text in texts]


def recorded_build(index: SemanticIndex) -> Manifest:
    return index.build(map(_record, SAMPLE['records']), [SourceRelease('ncit', '26.09d')], PROFILE, kind='production')


def _record(concept: dict[str, Any]) -> SourceRecord:
    evidence = concept['evidence']
    return SourceRecord(
        concept['code'],
        (
            ('name', concept['preferred_name']),
            *(('synonym', one['name']) for one in evidence.get('synonyms', ())),
            *(('definition', one['definition']) for one in evidence.get('definitions', ())),
        ),
        payload=concept,
        attributes={'status': (concept['raw']['conceptStatus'],)},
    )
