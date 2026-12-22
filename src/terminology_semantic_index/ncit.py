"""NCI Thesaurus (NCIt) policy: the concept code pattern and the packaged calibrations.

The engine does not import this module; a caller that indexes NCIt does.
"""

from dataclasses import replace
from pathlib import Path
import re
from typing import TYPE_CHECKING

from . import evaluation_sets

if TYPE_CHECKING:
    from .evaluation_sets import EvaluationSet

__all__ = ['load_set', 'parse_set', 'production_set']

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
