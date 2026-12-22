"""Versioned retrieval judgments and measured regression floors."""

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import TypeGuard
from typing import cast

__all__ = ['EvaluationSet', 'GoldQuery', 'MetricFloor', 'load_set', 'parse_set', 'production_set']

_NCIT_CODE = re.compile(r'^C[1-9][0-9]*$')
# The terminology and SapBERT commit each packaged set was measured with. The files are byte copies without these keys,
# so they live here; the measurement records are linked from docs/index.md.
_NCIT_SAPBERT = {'terminology': 'ncit', 'embedding_revision': '090663c3ae57bf35ffe4d0d468a2a88d03051a4d'}
_BINDING_KEYS = frozenset(_NCIT_SAPBERT)
_PACKAGED_BINDINGS = {'ncit-26.09d-sapbert-v1': _NCIT_SAPBERT, 'ncit-26.11e-sapbert-v1': _NCIT_SAPBERT}


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'Evaluation {label} must be nonempty text')
    return value


def _is_dict(value: object) -> TypeGuard[dict[object, object]]:
    return isinstance(value, dict)


def _object(value: object, keys: set[str], label: str) -> dict[str, object]:
    if not _is_dict(value) or set(value) != keys:
        raise ValueError(f'Evaluation {label} must contain exactly {sorted(keys)}')
    return cast('dict[str, object]', value)


def _fraction(value: object, label: str) -> float:
    if type(value) is not float and type(value) is not int:
        raise ValueError(f'Evaluation {label} must be a finite fraction')
    if not 0 <= value <= 1:
        raise ValueError(f'Evaluation {label} must be between zero and one')
    return float(value)


def _dimensions(value: object) -> int:
    if type(value) is not int or value < 1:
        raise ValueError('Evaluation embedding dimensions must be a positive integer')
    return value


def _optional_text(value: object, label: str) -> str | None:
    return None if value is None else _text(value, label)


def _test_label(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError('Evaluation test_only must be a boolean')
    return value


def _distinct_codes(value: object) -> tuple[str, ...]:
    if not isinstance(value, tuple) or not value:
        raise ValueError('Evaluation expected_codes must be a nonempty tuple')
    codes = tuple(_text(code, 'expected code') for code in cast('tuple[object, ...]', value))
    if len(set(codes)) != len(codes):
        raise ValueError('Evaluation expected_codes must be distinct')
    return codes


@dataclass(frozen=True, slots=True)
class GoldQuery:
    query: str
    expected_codes: tuple[str, ...]
    category: str = 'furnished'

    def __post_init__(self) -> None:
        _ = _text(self.query, 'query')
        _ = _distinct_codes(self.expected_codes)
        _ = _text(self.category, 'category')


@dataclass(frozen=True, slots=True)
class MetricFloor:
    hit_at_5: float
    mrr_at_10: float

    def __post_init__(self) -> None:
        _ = _fraction(self.hit_at_5, 'Hit@5 floor')
        _ = _fraction(self.mrr_at_10, 'MRR@10 floor')


def require_distinct(queries: Sequence[GoldQuery]) -> None:
    """Refuse judgments that repeat a search: the evaluator strips each query before it searches."""
    if len({query.query.strip() for query in queries}) != len(queries):
        raise ValueError('Evaluation queries must be distinct')


@dataclass(frozen=True, slots=True)
class EvaluationSet:
    """Judgments and floors, with the build identity the floors were measured on.

    ``evaluate_build`` refuses a set without a ``terminology``.
    """

    version: str
    queries: tuple[GoldQuery, ...]
    semantic: MetricFloor
    hybrid: MetricFloor
    embedding_provider: str
    embedding_model: str
    embedding_dimensions: int
    release: str
    test_only: bool
    terminology: str | None = None
    embedding_revision: str | None = None

    def __post_init__(self) -> None:
        _ = _text(self.version, 'version')
        if not self.queries:
            raise ValueError('Evaluation queries must be nonempty')
        require_distinct(self.queries)
        _ = _text(self.embedding_provider, 'embedding provider')
        _ = _text(self.embedding_model, 'embedding model')
        _ = _dimensions(self.embedding_dimensions)
        _ = _text(self.release, 'release')
        _ = _test_label(self.test_only)
        _ = _optional_text(self.terminology, 'terminology')
        _ = _optional_text(self.embedding_revision, 'embedding revision')


def _floor(value: object) -> MetricFloor:
    record = _object(value, {'hit_at_5', 'mrr_at_10'}, 'floor')
    return MetricFloor(
        _fraction(record['hit_at_5'], 'Hit@5 floor'),
        _fraction(record['mrr_at_10'], 'MRR@10 floor'),
    )


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _required_list(value: object, label: str) -> list[object]:
    if not _is_list(value) or not value:
        raise ValueError(f'Evaluation {label} must be a nonempty list')
    return value


def _code(value: object) -> str:
    if not isinstance(value, str) or not _NCIT_CODE.fullmatch(value):
        raise ValueError('Evaluation expected_codes must contain NCIt concept codes')
    return value


def _codes(value: object) -> tuple[str, ...]:
    return tuple(_code(code) for code in _required_list(value, 'expected_codes'))


def _query(value: object) -> GoldQuery:
    row = _object(value, {'query', 'expected_codes', 'category'}, 'query')
    return GoldQuery(
        _text(row['query'], 'query'),
        _codes(row['expected_codes']),
        _text(row['category'], 'category'),
    )


def _queries(value: object) -> tuple[GoldQuery, ...]:
    return tuple(_query(row) for row in _required_list(value, 'queries'))


def _binding(row: dict[str, object], version: str) -> dict[str, str]:
    """What the set says it was measured with; a packaged version is always bound to its own measurement."""
    stated = {key: _text(row[key], key.replace('_', ' ')) for key in sorted(_BINDING_KEYS & row.keys())}
    measured = _PACKAGED_BINDINGS.get(version, stated)
    if stated.items() - measured.items():
        raise ValueError(f'Evaluation set {version} was measured with another terminology or embedding revision')
    return measured


def parse_set(value: object) -> EvaluationSet:
    """Reject incomplete or mistyped judgments instead of scoring a smaller denominator."""
    stated = _BINDING_KEYS & value.keys() if _is_dict(value) else ()
    row = _object(
        value,
        {
            'version',
            'queries',
            'thresholds',
            'embedding_provider',
            'embedding_model',
            'embedding_dimensions',
            'release',
            'test_only',
            *stated,
        },
        'set',
    )
    thresholds = _object(row['thresholds'], {'semantic', 'hybrid'}, 'thresholds')
    version = _text(row['version'], 'version')
    return EvaluationSet(
        version,
        _queries(row['queries']),
        _floor(thresholds['semantic']),
        _floor(thresholds['hybrid']),
        _text(row['embedding_provider'], 'embedding provider'),
        _text(row['embedding_model'], 'embedding model'),
        _dimensions(row['embedding_dimensions']),
        _text(row['release'], 'release'),
        _test_label(row['test_only']),
        **_binding(row, version),
    )


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Evaluation JSON repeats key {key!r}')
        result[key] = value
    return result


def load_set(path: Path) -> EvaluationSet:
    """Load an explicitly versioned set; malformed JSON never becomes an empty evaluation."""
    raw = cast('object', json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique_keys))
    return parse_set(raw)


def production_set() -> EvaluationSet:
    """The shipped engineering calibration, measured on full NCIt with SapBERT."""
    return load_set(Path(__file__).with_name('data') / 'ncit-26.11e-sapbert-v1.json')
