"""Every error of the index has a stable code and plain details, and is still caught as before."""

from __future__ import annotations

import json
from pathlib import Path
import pickle

import pytest

from terminology_semantic_index import errors
from terminology_semantic_index import store

BUILD = (errors.IndexBuildError, RuntimeError)
STATE = (errors.IndexStateError, *BUILD)
COMPATIBILITY = (errors.IndexCompatibilityError, RuntimeError)

# One error of each class, its code and the classes that an existing `except` names.
ERRORS: list[tuple[Exception, str, tuple[type[Exception], ...]]] = [
    (errors.SemanticIndexError('m'), 'index_failure', (RuntimeError,)),
    (errors.IndexCompatibilityError('m'), 'incompatible', (RuntimeError,)),
    (errors.IndexModelRevisionError('m'), 'model_revision_mismatch', COMPATIBILITY),
    (errors.IndexBuildError('m'), 'invalid_build', (RuntimeError,)),
    (errors.IndexEvaluationError('m'), 'evaluation_required', BUILD),
    (errors.IndexStateError('m'), 'build_state', BUILD),
    (errors.NoActiveIndexError('m'), 'no_active_build', (RuntimeError,)),
    (errors.IndexStorageError('m', location=str(Path('index.sqlite3'))), 'storage', (RuntimeError,)),
    (errors.StoreLockedError('m'), 'store_locked', (RuntimeError, errors.IndexStorageError)),
    (
        getattr(errors, 'StoreTimeoutError', errors.IndexStorageError)('m'),  # the second one until the first exists
        'store_timeout',
        (RuntimeError, errors.IndexStorageError),
    ),
    (errors.IndexCapabilityError('m', capability='c'), 'missing_capability', (RuntimeError,)),
    (errors.IndexReleaseError({'s': '1'}, {'s': '2'}), 'other_release', (RuntimeError,)),
    (errors.IndexCursorError({'s': '1'}, {'s': '2'}, build_id='b'), 'build_replaced', (RuntimeError,)),
    (errors.IndexQueryError('m'), 'invalid_query', (RuntimeError, ValueError)),
    (errors.EvaluationSetError('m'), 'invalid_evaluation_set', (RuntimeError, ValueError)),
    (errors.ConfigurationError('m'), 'invalid_configuration', (RuntimeError, ValueError)),
    (store.CatalogConflictError('m'), 'catalog_conflict', STATE),
    (store.BuildGoneError('m'), 'build_gone', STATE),
]


@pytest.mark.parametrize(('error', 'code', 'bases'), ERRORS, ids=[type(error).__name__ for error, _, _ in ERRORS])
def test_an_error_has_its_code_plain_details_and_its_old_base_classes(
    error: Exception, code: str, bases: tuple[type[Exception], ...]
) -> None:
    assert isinstance(error, errors.SemanticIndexError)
    assert all(isinstance(error, base) for base in bases)
    assert error.code == code
    assert json.loads(json.dumps(error.details)) == error.details


def test_every_error_of_the_two_modules_is_listed_here_and_exported() -> None:
    """It cannot see an error class that another module of the package defines."""
    defined = {
        value
        for module in (errors, store)
        for value in vars(module).values()
        if isinstance(value, type) and issubclass(value, Exception) and value.__module__ == module.__name__
    }

    assert defined == {type(error) for error, _, _ in ERRORS}
    assert {cls.__name__ for cls in defined if cls.__module__ == errors.__name__} <= set(errors.__all__)


@pytest.mark.parametrize(
    ('error', 'details'),
    [
        (errors.IndexCapabilityError('m', capability='c'), {'capability': 'c'}),
        (errors.IndexReleaseError({'s': '1'}, {'s': '2'}), {'requested': {'s': '1'}, 'served': {'s': '2'}}),
        (
            errors.IndexCursorError({'s': '1'}, {'s': '2'}, build_id='b'),
            {'requested': {'s': '1'}, 'served': {'s': '2'}, 'build_id': 'b'},
        ),
    ],
    ids=['capability', 'release', 'cursor'],
)
def test_the_constructors_keep_their_details(error: Exception, details: dict[str, object]) -> None:
    assert isinstance(error, errors.SemanticIndexError)
    assert error.details == details


@pytest.mark.parametrize(
    ('error', 'advice'),
    [
        (errors.IndexReleaseError({'s': '1'}, {'s': '2'}), 'Rebuild it for the requested release'),
        (errors.IndexCursorError({'s': '1'}, {'s': '2'}, build_id='b'), 'start again without the pin'),
    ],
    ids=['release', 'cursor'],
)
def test_an_error_of_a_search_says_what_to_do(error: Exception, advice: str) -> None:
    assert advice in str(error)


def test_a_storage_error_has_a_public_message_without_the_location() -> None:
    error = errors.IndexStorageError('disk gone', location='/srv/secret/index.sqlite3')

    assert str(error) == 'disk gone (/srv/secret/index.sqlite3)'
    assert error.public_message == 'Index storage is unavailable.'
    assert str(errors.IndexStorageError('no file is known')) == 'no file is known'


def test_one_error_can_carry_a_more_precise_code() -> None:
    switched_off = errors.IndexCapabilityError('m', code='switched_off')

    assert (switched_off.code, switched_off.details) == ('switched_off', {})
    assert errors.IndexCapabilityError('m').code == 'missing_capability'


@pytest.mark.parametrize('error', [error for error, _, _ in ERRORS], ids=lambda error: type(error).__name__)
def test_an_error_survives_the_way_from_another_process(error: errors.SemanticIndexError) -> None:
    received = pickle.loads(pickle.dumps(error))  # noqa: S301 - our own bytes

    assert (type(received), str(received), received.code) == (type(error), str(error), error.code)
    assert received.details == error.details
