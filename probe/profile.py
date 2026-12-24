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
for workers in (2, 4):
    used = index(workers)
    for query in asked[:3]: used.search_page(query, mode='hybrid')
    for mode in ('vector', 'hybrid'):
        whole, driver = [], []
        for query in asked:
            spent.clear(); start = time.perf_counter(); used.search_page(query, mode=mode)
            whole.append(time.perf_counter() - start); driver.append(sum(t for _, t, _ in spent))
        order = sorted(whole); own = [a - b for a, b in zip(whole, driver)]
        print(f'workers {workers} {mode}: median {statistics.median(whole):.2f} p95 {order[94]:.2f} slowest {order[-1]:.2f} | server and driver {statistics.median(driver):.2f} | Python {statistics.median(own):.2f}', flush=True)
    by = {}
    for what, took, text in spent: by.setdefault((what, text[:90].replace('\n', ' ')), []).append(took)
    for key, times in sorted(by.items(), key=lambda kv: -sum(kv[1]))[:6]: print('   last search', key, round(sum(times), 3), len(times))
    slow = max((s for s in spent if s[0] == 'execute'), key=lambda s: s[1])[2]
    with closing(connect(workers)) as c:
        cursor = c.cursor(); cursor.execute('EXPLAIN (ANALYZE, BUFFERS) ' + slow, *seen[slow][1:])
        for (line,) in cursor.fetchall(): print('     ', line[:170])
        c.rollback()
