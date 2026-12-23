"""Do repeated searches on one psycopg 3 connection get slower, when PostgreSQL turns to a generic plan?"""
import os, statistics, sys, time
import numpy, psycopg
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.store import FieldRow, Filter, Layout, RecordId, RecordRow

ADDRESS = os.environ['TSI_TEST_POSTGRES']
B, D, N = '0' * 31 + '1', 768, 20000
class Lent:
    def __init__(self, c): self.c = c
    def __getattr__(self, name): return getattr(self.c, name)
    def close(self): self.c.rollback()
def lend(**settings):
    c = psycopg.connect(ADDRESS, **settings); return lambda: Lent(c)
g = numpy.random.default_rng(1)
store = PostgresStore(lend(), 'generic')
store.replace_catalog('{}', None); store.create(B, Layout(attributes=('status',), dimensions=D, similarity='cosine'))
begun = time.time()
for at in range(0, N, 500):
    vs = g.standard_normal((1000, D)).astype('<f4')
    store.write(B, [RecordRow(id=RecordId(f'{at + i:06}', 's'), payload='{}', attributes={'status': ('a' if i % 3 else 'b',)},
        fields=tuple(FieldRow(kind=k, text='t', words=tuple(f'w{x}' for x in g.integers(0, 300, 6)), name=None, vector=vs[2 * i + k].tobytes()) for k in (0, 1))) for i in range(500)])
store.finish(B); print(f'built in {time.time() - begun:.0f} s', flush=True)
q = [g.standard_normal(D).astype('<f4').tobytes() for _ in range(16)]
w = [tuple(f'w{x}' for x in g.integers(0, 300, n)) for n in (2, 8, 30, 64) for _ in range(4)]
ACTIVE = Filter(any_of={'status': ('b',)})
READS = {
    'candidates': lambda s, i: s.candidates(B, (), q[i], Filter()),
    'candidates filtered': lambda s, i: s.candidates(B, (), q[i], ACTIVE),
    'hybrid 8 words': lambda s, i: s.candidates(B, w[4 + i % 4], q[i], Filter()),
    'words 8': lambda s, i: list(s.words(B, w[4 + i % 4], Filter())),
    'words 64 filtered': lambda s, i: list(s.words(B, w[12 + i % 4], ACTIVE)),
    'total 64': lambda s, i: s.total(B, w[12 + i % 4], None, Filter()),
    'exact': lambda s, i: s.exact(B, 'none', ACTIVE),
}
for name, read in READS.items():
    for how, settings in {'psycopg default': {}, 'never prepared': {'prepare_threshold': None}, 'generic forced': {'prepare_threshold': 0, 'options': '-c plan_cache_mode=force_generic_plan'}}.items():
        connect = lend(**settings); s = PostgresStore(connect, 'generic'); times = []
        for i in range(16):
            begun = time.perf_counter(); read(s, i); times.append((time.perf_counter() - begun) * 1000)
        found = connect().c.execute('SELECT sum(generic_plans), sum(custom_plans) FROM pg_prepared_statements').fetchone()
        print(f'{name:20} {how:16} first four {statistics.median(times[:4]):7.0f} ms, last four {statistics.median(times[-4:]):7.0f} ms, plans generic/custom {found}', flush=True)
