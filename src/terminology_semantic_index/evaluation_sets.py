"""Versioned retrieval judgments and measured regression floors."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import TypeGuard
from typing import cast

__all__ = ['EvaluationSet', 'GoldQuery', 'MetricFloor', 'load_set', 'parse_set', 'production_set']

_NCIT_CODE = re.compile(r'^C[1-9][0-9]*$')


@dataclass(frozen=True, slots=True)
class GoldQuery:
    query: str
    expected_codes: tuple[str, ...]
    category: str = 'furnished'


@dataclass(frozen=True, slots=True)
class MetricFloor:
    hit_at_5: float
    mrr_at_10: float


@dataclass(frozen=True, slots=True)
class EvaluationSet:
    version: str
    queries: tuple[GoldQuery, ...]
    semantic: MetricFloor
    hybrid: MetricFloor
    embedding_provider: str
    embedding_model: str
    embedding_dimensions: int
    release: str
    test_only: bool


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
    codes = tuple(_code(code) for code in _required_list(value, 'expected_codes'))
    if len(set(codes)) != len(codes):
        raise ValueError('Evaluation expected_codes must be distinct')
    return codes


def _query(value: object) -> GoldQuery:
    row = _object(value, {'query', 'expected_codes', 'category'}, 'query')
    return GoldQuery(
        _text(row['query'], 'query'),
        _codes(row['expected_codes']),
        _text(row['category'], 'category'),
    )


def _queries(value: object) -> tuple[GoldQuery, ...]:
    queries = tuple(_query(row) for row in _required_list(value, 'queries'))
    if len({query.query for query in queries}) != len(queries):
        raise ValueError('Evaluation queries must be distinct')
    return queries


def parse_set(value: object) -> EvaluationSet:
    """Reject incomplete or mistyped judgments instead of scoring a smaller denominator."""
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
        },
        'set',
    )
    thresholds = _object(row['thresholds'], {'semantic', 'hybrid'}, 'thresholds')
    test_only = row['test_only']
    if type(test_only) is not bool:
        raise ValueError('Evaluation test_only must be a boolean')
    return EvaluationSet(
        _text(row['version'], 'version'),
        _queries(row['queries']),
        _floor(thresholds['semantic']),
        _floor(thresholds['hybrid']),
        _text(row['embedding_provider'], 'embedding provider'),
        _text(row['embedding_model'], 'embedding model'),
        _dimensions(row['embedding_dimensions']),
        _text(row['release'], 'release'),
        test_only,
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
