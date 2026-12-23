"""Do repeated searches on one psycopg 3 connection get slower, when PostgreSQL turns to a generic plan?"""
import os, statistics, sys, time
import numpy, psycopg
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.store import FieldRow, Filter, Layout, RecordId, RecordRow

ADDRESS = os.environ['TSI_TEST_POSTGRES']
B, D, N = '0' * 31 + '1', 768, 80000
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
from terminology_semantic_index import postgres_store as module
NOW = dict(module._COMPARED)
ONCE = {'cosine': "coalesce(-(v.embedding <#> (SELECT l2_normalize(%s::vector))), 'NaN')::real", 'dot': "coalesce(-(v.embedding <#> (SELECT %s::vector)), 'NaN')::real"}
READS = {
    'candidates': lambda s, i: s.candidates(B, (), q[i % 16], Filter()),
    'filtered': lambda s, i: s.candidates(B, (), q[i % 16], ACTIVE),
    'hybrid': lambda s, i: s.candidates(B, w[4 + i % 4], q[i % 16], ACTIVE),
}
MODES = {'psycopg default': {}, 'never prepared': {'prepare_threshold': None}, 'generic forced': {'prepare_threshold': 0, 'options': '-c plan_cache_mode=force_generic_plan'}}
kept = {}
for workers in (0, 2):
    for name, read in READS.items():
        for form, compared in {'now': NOW, 'once': ONCE}.items():
            module._COMPARED.update(compared)
            for how, settings in MODES.items():
                settings = {**settings, 'options': settings.get('options', '') + f' -c max_parallel_workers_per_gather={workers}'}
                connect = lend(**settings); s = PostgresStore(connect, 'generic'); times = []
                for i in range(14):
                    begun = time.perf_counter(); found = read(s, i); times.append((time.perf_counter() - begun) * 1000)
                    bits = (found.records == kept.setdefault((name, i), found).records, *(numpy.array_equal(getattr(found, a).view('V%d' % getattr(found, a).itemsize), getattr(kept[name, i], a).view('V%d' % getattr(found, a).itemsize)) for a in ('record', 'kind', 'lexical', 'similarity')))
                    assert all(bits), (name, form, how, i, bits)
                plans = connect().c.execute("SELECT generic_plans, custom_plans FROM pg_prepared_statements WHERE statement LIKE '%<#>%'").fetchall()
                print(f'{workers} workers {name:10} {form:4} {how:15} first four {statistics.median(times[:4]):5.0f} ms, last six {statistics.median(times[-6:]):5.0f} ms, generic/custom {plans}', flush=True)
c = psycopg.connect(ADDRESS, options='-c plan_cache_mode=force_generic_plan')
for form, compared in {'now': NOW, 'once': ONCE}.items():
    c.execute(f'PREPARE p{form} AS SELECT v.record, {compared["cosine"].replace("%s", "$1")} FROM generic.vectors_{B} v')
    print(form, *(row[0] for row in c.execute(f"EXPLAIN (VERBOSE, COSTS OFF) EXECUTE p{form}('[{','.join(['1'] * D)}]')")), sep='\n  ')
