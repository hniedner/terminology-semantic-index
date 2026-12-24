# Show a search in a table

An application often wants the records that a search finds in a table with pages, filters and columns from its own database.
[datatables-backend](https://github.com/hniedner/datatables-backend) answers the requests of such a table. This package finds the records,
and their keys are the joint: `fetch` and `fetch_sync` take them as `ranked` and show those rows in that order. Neither package needs the other.

The [example](https://github.com/hniedner/terminology-semantic-index/tree/main/examples/table) has everything in one folder. From there:

```bash
pip install 'terminology-semantic-index[index]' 'datatables-backend[sqlalchemy]>=2.7'
tsi sample deployment.toml --records colours.jsonl --release 2026-01
```

This builds and activates a small sample. Its model is the hashing provider, which is for tests only. Then `table.py` answers a request:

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

- **At most 256 keys go into one request.** So the table shows the best 256 records of a search, and `limit` must not be higher.
- **Three numbers:** `recordsTotal` stays that of the whole table. `recordsFiltered` counts the rows among those keys that pass the filters of the
  table. How many records the search matches is `total` of the page of this package; the example sends it as `found`.
- **A search by meaning, and so a hybrid one, matches every record,** because each has a distance to the query. The best come first, but a query that fits nothing fills the table
  too. For the matching words only, search with `mode='lexical'`.
- **The filters of the table narrow the 256.** A row that the search did not put among them is not shown, however well it fits a filter. If the index has the attribute too, give
  the search a [condition](index.md#search).
- **An order in the request replaces that of the search.** DataTables sends one with every request unless the page sets `order: []`.
- **The keys must be those of the table:** the text of the index as the type of the key column, for example `int(hit.record.key)`. A key without a row shows nothing.
  If a build has several sources, one key can stand for several records. Then give each record its source as an attribute too, and search with a
  [condition](index.md#search) for the source that the table shows.
- **If the table itself is on OpenSearch, its key must be unique in that index.** Otherwise one key brings several rows, and a request whose keys match more documents than the
  `max_result_window` of the table is refused ([hniedner/datatables-backend#730](https://github.com/hniedner/datatables-backend/issues/730)).
- **Who may see what** is decided by the `base_filter` and the `scope` of the table, which hold for the listed rows too. `found` counts without them, so do not send it if the number
  itself tells too much.
- **Each request searches again,** also for the next page or another order. If that is too slow, keep the keys of a text for a while.

More is in the documentation of datatables-backend: [rows found by meaning](https://github.com/hniedner/datatables-backend/blob/main/docs/usage.md#rows-found-by-meaning-pass-their-keys-to-fetch)
and [decision 028](https://github.com/hniedner/datatables-backend/blob/main/docs/decisions/028-ranked-keys.md).
