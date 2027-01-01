"""Answer a DataTables request with the rows that a search of the index finds, best first."""

from __future__ import annotations

from typing import TYPE_CHECKING

from datatables_backend import Column
from datatables_backend.sqlalchemy import SQLTable
import sqlalchemy as sa

if TYPE_CHECKING:
    from datatables_backend import DTParams

    from terminology_semantic_index.engine import SemanticIndex

MAX_KEYS = 256  # the most keys that datatables-backend takes in one request
MAX_SEARCH = 255  # the longest search text that it takes

# The application's own table. Its primary key holds the keys of the index.
paints = sa.Table(
    'paints',
    sa.MetaData(),
    sa.Column('id', sa.String, primary_key=True),
    sa.Column('name', sa.String),
    sa.Column('stock', sa.Integer),
)
table = SQLTable(paints, [Column('id'), Column('name'), Column('stock', type='number')])


def answer(params: DTParams, connection: sa.Connection, index: SemanticIndex) -> dict[str, object]:
    text = params.search.value.strip()
    if not text or len(text) > MAX_SEARCH:  # no search, or one that the table refuses
        return table.fetch_sync(params, connection).to_dict()
    page = index.search_page(text, limit=MAX_KEYS)
    params.search.value = ''  # answered by the index: do not match it against the columns too
    ranked = [hit.record.key for hit in page.hits]
    return {**table.fetch_sync(params, connection, ranked=ranked).to_dict(), 'found': page.total}
