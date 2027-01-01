# Show a search in a table

An application often wants the records that a search finds in a table with pages, filters and columns from its own database.
[datatables-backend](https://github.com/hniedner/datatables-backend) answers the requests of such a table. This package finds the records,
and their keys are the joint: `fetch` and `fetch_sync` take them as `ranked` and show those rows in that order. Neither package needs the other.

## Run the sample

Clone or download this repository, then enter the [sample folder](../examples/table/) (`examples/table`). Run the commands there in an active Python 3.12 or later virtual environment:

```bash
python -m pip install 'terminology-semantic-index[index]==1.1.0' 'datatables-backend[sqlalchemy]==2.8.4'
tsi sample deployment.toml --records colours.jsonl --release 2026-01
```

This builds and activates a small sample in `index.sqlite3`. Its hashing provider is for tests only. In the same folder, make an in-memory table and send one request:

```bash
python - <<'PY'
import sqlalchemy as sa
from datatables_backend import parse_request
from table import answer, paints
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.sqlite_store import SqliteStore

index = SemanticIndex(SqliteStore('index.sqlite3'), HashingEmbeddingProvider())
params = parse_request({
    'draw': 1, 'start': 0, 'length': 2, 'search': {'value': 'green'},
    'columns': [{'data': name} for name in ('id', 'name', 'stock')], 'order': [],
})
with sa.create_engine('sqlite://').begin() as connection:
    paints.metadata.create_all(connection)
    stock = {'B': 5, 'G': 0, 'R': 7, 'T': 3, 'W': 9}
    connection.execute(paints.insert(), [{'id': key, 'name': f'paint {key}', 'stock': n} for key, n in stock.items()])
    result = answer(params, connection, index)
    print(result['data'])
    print(result['found'])
PY
```

It prints the rows for `paint G` and `paint T`, in that order, then `5`: two rows on this page and five records counted by the hybrid search.

## Send the search keys to the table

In `table.py`, `search_page` finds the records and `fetch_sync` reads their rows from the application's database:

```python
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
```

`params` is the request as `datatables_backend.parse_request` reads it, `connection` one of SQLAlchemy, and `index` a `SemanticIndex` on the store of
`deployment.toml` with the same model.

## What to know

- **At most 256 different keys go into `ranked`.** This is the table library's limit, not a limit of `search_page`.
  The example sends at most the first 256 hits from the index. It also checks the table's 255-character search-text limit before asking the index.
- **Three numbers:** `recordsTotal` counts the table rows allowed by `base_filter` and `scope`, before the ranked keys and the request's filters.
  `recordsFiltered` counts the allowed rows among those keys that also pass the request's filters. The index's `Page.total` counts the records the search matches;
  the example sends it as `found`.
- **A search by meaning or a hybrid search counts every record that passes the index condition.** The best come first, but even a query that fits nothing can fill the table.
  In `mode='lexical'`, the total counts lexical matches. In that mode, 1.1.0 can also require all words in one text, a phrase, or an exact name with `word_match`.
  The supported choices and their limits depend on the index store; see [Search](index.md#search).
- **The filters of the table narrow the 256.** A row that the search did not put among them is not shown, however well it fits a filter. If the index has the attribute too, give
  the search a [condition](index.md#search).
- **An order in the request replaces that of the search.** DataTables sends one with every request unless the page sets `order: []`.
- **The keys must be those of the table:** the text of the index as the type of the key column, for example `int(hit.record.key)`. A key without a row shows nothing.
  If a build has several sources, one key can stand for several records. Then give each record its source as an attribute too, and search with a
  [condition](index.md#search) for the source that the table shows.
- **If the table itself is on OpenSearch, use a unique key in that index.** The key list must fit the table's `max_result_window` as well as the 256-key cap.
  If the matching documents exceed that window and there is no sort in the request, the table returns `page_out_of_range` instead of silently cutting the ranked rows
  ([hniedner/datatables-backend#730](https://github.com/hniedner/datatables-backend/issues/730)).
- **Who may see what** is decided by the `base_filter` and the `scope` of the table, which hold for the listed rows too. `found` counts without them, so do not send it if the number
  itself tells too much.
- **Each request searches again,** also for the next page or another order. If that is too slow, keep the keys of a text for a while.

More is in the documentation of datatables-backend: [rows found by meaning](https://github.com/hniedner/datatables-backend/blob/main/docs/usage.md#rows-found-by-meaning-pass-their-keys-to-fetch)
and [decision 028](https://github.com/hniedner/datatables-backend/blob/main/docs/decisions/028-ranked-keys.md).
