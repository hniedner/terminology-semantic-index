"""Where the time of a page goes with PostgreSQL at the size of NCIt. python probe/profile.py FOLDER VECTORS"""
import json, os, statistics, sys, time
from contextlib import closing
from pathlib import Path
sys.path[:0] = ['tests', 'examples/ncit']
import build as example, postgres_client
from collect_release import RELEASE
from material import Prepared, check, page
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.sources import load_source, profile_of
folder, vectors = Path(sys.argv[1]), Path(sys.argv[2]); check(folder, vectors)
address = os.environ['TSI_TEST_POSTGRES']; spent = []; seen = {}
class Cursor:
    """Passes everything on, and adds up the time in the driver and the server."""
    def __init__(self, inner): self._inner = inner
    def __getattr__(self, name): return getattr(self._inner, name)
    def __iter__(self): return iter(self._inner)
    def _timed(self, what, *args):
        start = time.perf_counter(); found = getattr(self._inner, what)(*args); took = time.perf_counter() - start
        spent.append((what, took, args[0] if what == 'execute' else '')); return found
    def execute(self, *args):
        if args and 'EXPLAIN' not in args[0]: seen[args[0]] = args
        return self._timed('execute', *args)
    def fetchall(self): return self._timed('fetchall')
    def fetchone(self): return self._timed('fetchone')
    def fetchmany(self, *a): return self._timed('fetchmany', *a)
class Connection:
    def __init__(self, inner): self._inner = inner
    def __getattr__(self, name): return getattr(self._inner, name)
    def cursor(self, *a, **k): return Cursor(self._inner.cursor(*a, **k))
def connect(workers):
    import psycopg
    return Connection(psycopg.connect(address, options=f'-c max_parallel_workers_per_gather={workers} -c max_parallel_workers=8 -c work_mem=256MB'))
def index(workers): return SemanticIndex(PostgresStore(lambda: connect(workers), 'measured'), Prepared(vectors))
source = load_source(example.SOURCE)
one = index(2)
with source.read_pages(RELEASE, lambda address: page(folder, address, '')) as records:
    one.activate(one.build(records, [RELEASE], profile_of([source]), kind='sample').build_id)
with closing(postgres_client.connect(address)) as plain:
    plain.autocommit = True; plain.cursor().execute('VACUUM ANALYZE')
asked = json.loads((folder / 'queries.json').read_text())['queries'][:100]
import psycopg; print('driver psycopg', psycopg.__version__, psycopg.pq.__impl__)
print('processors', os.cpu_count(), 'searches', len(asked))
used = index(2)
for query in asked[:3]: used.search_page(query, mode='hybrid')
rows = []
for number, query in enumerate(asked):
    spent.clear(); start = time.perf_counter(); used.search_page(query, mode='hybrid'); whole = time.perf_counter() - start
    by = {}
    for what, took, text in spent:
        name = 'vectors' if '.vectors_' in text else 'word hits' if 'tsquery' in text and 'string_agg' in text else 'keys' if text.startswith('SELECT r.number') else 'other'
        by[name] = by.get(name, 0) + took
    rows.append((whole, number, len(query.split()), by, whole - sum(t for _, t, _ in spent)))
print('hybrid searches by time; the words are not printed')
for whole, number, words, by, own in sorted(rows, reverse=True)[:12] + sorted(rows)[:3]:
    print(f'search {number}: {whole:.2f} s, {words} words | ' + ', '.join(f'{k} {v:.2f}' for k, v in sorted(by.items())) + f' | Python {own:.2f}')
over = sum(w > 1.5 for w, *_ in rows); print('over 1.5 s:', over, 'of', len(rows))
worst = max(rows)[1]; spent.clear(); used.search_page(asked[worst], mode='hybrid')
text = max((s for s in spent if s[0] == 'execute' and 'tsquery' in s[2]), key=lambda s: s[1])[2]
with closing(connect(2)) as c:
    cursor = c.cursor(); cursor.execute('EXPLAIN (ANALYZE, BUFFERS) ' + text, *seen[text][1:])
    for (line,) in cursor.fetchall(): print('     ', line[:150])
    c.rollback()
