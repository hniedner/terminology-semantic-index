"""``examples/table``: ``tsi`` builds the index, and a table of datatables-backend shows what a search finds."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import shutil
from typing import TYPE_CHECKING
from typing import Any

from datatables_backend import parse_request
import pytest
import sqlalchemy as sa

from terminology_semantic_index.command import main
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.sqlite_store import SqliteStore

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

EXAMPLE = Path(__file__).parent.parent / 'examples' / 'table'
STOCK = {'B': 5, 'G': 0, 'R': 7, 'T': 3, 'W': 9}

type Ask = Callable[..., dict[str, Any]]


@pytest.fixture
def ask(tmp_path: Path) -> Iterator[Ask]:
    """Sends the search text and more fields of a DataTables request to the example."""
    folder = shutil.copytree(EXAMPLE, tmp_path / 'table')
    arguments = ['sample', str(folder / 'deployment.toml'), '--records', str(folder / 'colours.jsonl')]
    assert main([*arguments, '--release', '2026-01']) == 0
    index = SemanticIndex(SqliteStore(folder / 'index.sqlite3'), HashingEmbeddingProvider())

    spec = importlib.util.spec_from_file_location('table_example', folder / 'table.py')
    assert spec is not None and spec.loader is not None
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    engine = sa.create_engine('sqlite://')
    with engine.begin() as connection:
        example.paints.metadata.create_all(connection)
        rows = [{'id': key, 'name': f'paint {key}', 'stock': stock} for key, stock in STOCK.items()]
        connection.execute(example.paints.insert(), rows)

        def ask(text: str, **more: object) -> dict[str, Any]:
            columns = [{'data': name, 'search': {'value': ''}} for name in ('id', 'name', 'stock')]
            request = {'draw': 1, 'start': 0, 'length': 10, 'search': {'value': text}, 'columns': columns, 'order': []}
            return example.answer(parse_request({**request, **more}), connection, index)

        yield ask
    engine.dispose()


def keys(answer: dict[str, Any]) -> list[str]:
    assert 'error' not in answer, answer
    return [row['id'] for row in answer['data']]


def test_the_rows_of_the_application_come_in_the_order_of_the_search(ask: Ask) -> None:
    answer = ask('green')

    assert keys(answer)[:2] == ['G', 'T']
    assert answer['data'][0] == {'id': 'G', 'name': 'paint G', 'stock': 0}


def test_an_order_of_the_request_comes_before_that_of_the_search(ask: Ask) -> None:
    assert keys(ask('green', order=[{'column': 2, 'dir': 'desc'}])) == ['W', 'R', 'B', 'T', 'G']


def test_a_filter_of_the_table_narrows_what_the_search_found(ask: Ask) -> None:
    columns = [{'data': 'id', 'search': {'value': ''}}, {'data': 'stock', 'search': {'value': '3'}}]

    answer = ask('green', columns=columns)

    assert keys(answer) == ['T']
    assert (answer['recordsTotal'], answer['recordsFiltered'], answer['found']) == (5, 1, 5)


def test_without_a_search_the_table_is_as_it_is(ask: Ask) -> None:
    answer = ask(' ')

    assert keys(answer) == ['B', 'G', 'R', 'T', 'W']
    assert 'found' not in answer


def test_a_text_that_is_too_long_is_refused_by_the_table(ask: Ask) -> None:
    assert ask('x' * 256)['errorCode'] == 'value_too_long'


def test_the_page_shows_the_function_of_the_example() -> None:
    code = (EXAMPLE / 'table.py').read_text(encoding='utf-8')
    page = (EXAMPLE.parents[1] / 'docs' / 'table.md').read_text(encoding='utf-8')

    assert f'```python\n{code[code.index("MAX_KEYS =") :]}```' in page
