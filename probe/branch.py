"""The branch for 1.1 against the way of 1.0 on the same build. python branch.py build|equal|time FOLDER VECTORS

old: the engine sees only the methods of `Store`, so it asks for all fields, as 1.0 does. new: the branch.
plain: the same as new, without the table of the word scores, if the branch makes one.
"""
import json, multiprocessing, os, random, statistics, sys, time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests', 'examples/ncit']
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.store import Filter, Store

step, folder, vectors = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
ADDRESS = os.environ['TSI_TEST_POSTGRES']
SETTINGS = {'jit': 'off', 'work_mem': '64MB', 'max_parallel_workers': '8'}


class Kept:
    def __init__(self, inner): self._inner = inner
    def __getattr__(self, name): return getattr(self._inner, name)
    def close(self): self._inner.rollback()


def connect(driver, workers):
    settings = SETTINGS | {'max_parallel_workers_per_gather': str(workers)}
    if driver == 'psycopg':
        import psycopg
        return Kept(psycopg.connect(ADDRESS, options=' '.join(f'-c {k}={v}' for k, v in settings.items())))
    import postgres_client
    return Kept(postgres_client.connect(ADDRESS, **settings))


def provider():
    from material import Prepared
    class Asked(Prepared):
        def embed(self, texts): return super().embed([{'a': 'A', 'ewing sarcoma': 'Ewing Sarcoma'}.get(t, t) for t in texts])
    return Asked(vectors)


class Old:
    def __init__(self, store): self._store = store
    def __getattr__(self, name):
        if name not in vars(Store): raise AttributeError(name)
        return getattr(self._store, name)


def index(driver, workers, way):
    connection = connect(driver, workers)
    store = PostgresStore(lambda: connection, 'measured')
    return SemanticIndex(Old(store) if way == 'old' else store, provider())


def say(**facts): print(json.dumps(facts), flush=True)


def admin():
    import postgres_client
    plain = postgres_client.connect(ADDRESS); plain.autocommit = True
    return plain.cursor()


def build():
    import build as example
    from collect_release import RELEASE
    from material import check, page
    from terminology_semantic_index.sources import load_source, profile_of
    check(folder, vectors)
    store = index('psycopg', 2, 'new'); source = load_source(example.SOURCE); start = time.perf_counter()
    with source.read_pages(RELEASE, lambda address: page(folder, address, '')) as records:
        made = store.build(records, [RELEASE], profile_of([source]), kind='sample')
    took = time.perf_counter() - start; store.activate(made.build_id)
    cursor = admin(); cursor.execute('VACUUM ANALYZE'); cursor.execute('CREATE EXTENSION IF NOT EXISTS pg_prewarm')
    cursor.execute("SELECT sum(pg_prewarm(c.oid)) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = 'measured' AND c.relkind IN ('r', 'i')")
    cursor.execute("SELECT c.relname, pg_total_relation_size(c.oid) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = 'measured' AND c.relkind = 'r'")
    say(step='build', seconds=round(took), records=made.counts.records, fields=made.counts.fields, mb={name.split('_')[0]: size >> 20 for name, size in cursor.fetchall()})


def chosen():
    """Stored texts by how common their most common word is, the same ones each time, and the two of the first measurement."""
    from material import read_texts
    from terminology_semantic_index.words import split_words
    cursor = admin(); cursor.execute("SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = 'measured' AND c.relname LIKE 'words\\_%'")
    cursor.execute(f'SELECT word, holders FROM measured.{cursor.fetchone()[0]}'); holders = dict(cursor.fetchall())
    texts = [t for t in random.Random(3).sample(read_texts(folder), 4000) if len(t) < 60]
    most = {t: max((holders.get(w, 0) for w in split_words(t)), default=0) for t in texts}
    kinds = {'very common': (60_000, 10**9), 'common': (10_000, 60_000), 'middle': (500, 10_000), 'rare': (1, 50)}
    found = {name: [t for t in texts if low <= most[t] < high][:3] for name, (low, high) in kinds.items()}
    return [('letter', 'a', holders.get('a', 0)), ('first', 'ewing sarcoma', max(holders.get(w, 0) for w in ('ewing', 'sarcoma'))),
            *((name, t, most[t]) for name, some in found.items() for t in some)]


def conditions():
    asked = json.loads((folder / 'queries.json').read_text())
    named = {k: Filter(any_of={a: tuple(v) for a, v in one['any_of'].items()}) for k, one in asked['filters'].items()}
    return {'no filter': Filter()} | named | {'retired': Filter(any_of={'status': ('Retired_Concept',)}),
            'not retired': Filter(none_of={'status': ('Retired_Concept',)}), 'nothing': Filter(any_of={'status': ('no such',)})}


def shown(page): return [(h.record.key, h.record.source, h.score, h.lexical, h.vector, h.matched_on) for h in page.hits]


def equal():
    texts = [t for _, t, _ in chosen()] + json.loads((folder / 'queries.json').read_text())['queries'][:12]
    old, new = index('psycopg', 4, 'old'), index('pg8000', 4, 'new')
    asked = []; plain = type(new.store).narrow
    def counted(self, *search):
        from contextlib import contextmanager
        @contextmanager
        def watched():
            with plain(self, *search) as inner:
                class Seen:
                    identify = staticmethod(inner.identify)
                    @staticmethod
                    def nearest(fields): asked[-1].append(fields); return inner.nearest(fields)
                yield Seen
        return watched()
    type(new.store).narrow = counted
    for name, condition in conditions().items():
        pages = bits = order = totals = again = 0; far = 0.0; total = None
        for text in texts:
            for mode in ('vector', 'hybrid'):
                for limit, offset in ((10, 0), (50, 50)):
                    one = old.search_page(text, mode=mode, limit=limit, offset=offset, condition=condition)
                    asked.append([]); two = new.search_page(text, mode=mode, limit=limit, offset=offset, condition=condition)
                    pages += 1; bits += shown(one) == shown(two); again += len(asked[-1]) > 1; total = one.total
                    order += [r[:2] for r in shown(one)] == [r[:2] for r in shown(two)]; totals += one.total == two.total
                    far = max([far, *(abs(x.score - y.score) for x, y in zip(one.hits, two.hits))])
        say(step='equal', filter=name, passing=total, pages=pages, equal_in_every_bit=bits, same_order=order, same_total=totals, largest_difference=far, asked_again=again)


def client(driver, workers, cases, rounds, ready, out):
    stores = {way: index(driver, workers, way) for way in ('old', 'new')}; took = {}
    for number, (_, text, _, mode, condition) in enumerate(cases):
        for turn in range(rounds + 1):
            for way in ('old', 'new'):
                ready.wait()
                for _ in range(3):
                    start = time.perf_counter(); stores[way].search_page(text, mode=mode, limit=10, condition=condition)
                    if turn: took.setdefault((number, way), []).append(time.perf_counter() - start)
    out.put(took)


def timed():
    texts, every = chosen(), conditions()
    clients, driver, workers = int(os.environ['CLIENTS']), os.environ['DRIVERS'], int(os.environ['WORKERS'])
    cases = [(*text, mode, every['no filter']) for text in texts for mode in (('hybrid', 'vector') if text[0] == 'first' else ('hybrid',))]
    names = ['no filter'] * len(cases)
    if clients == 1:
        for name, condition in every.items():
            if name != 'no filter':
                for text in (texts[0], texts[1]): cases.append((*text, 'hybrid', condition)); names.append(name)
    ready, out = multiprocessing.Barrier(clients), multiprocessing.Queue()
    all_of = [multiprocessing.Process(target=client, args=(driver, workers, cases, 4 if clients == 1 else 2, ready, out)) for _ in range(clients)]
    for one in all_of: one.start()
    parts = [out.get(timeout=5400) for _ in all_of]
    for one in all_of: one.join()
    together = {'old': [], 'new': []}
    for number, ((kind, text, holders, mode, _), name) in enumerate(zip(cases, names, strict=True)):
        row = {}
        for way in ('old', 'new'):
            took = sorted(t for part in parts for t in part[number, way]); row[way] = [round(statistics.median(took), 3), round(took[int(len(took) * 0.95 + 0.999) - 1], 3)]
            if name == 'no filter' and mode == 'hybrid': together[way] += took
        say(step='time', processors=os.cpu_count(), clients=clients, driver=driver, workers=workers, kind=kind, text=text, holders=holders, mode=mode, filter=name, n=len(took), median_and_p95=row, ratio=round(row['new'][0] / row['old'][0], 2))
    say(step='all hybrid without a filter', clients=clients, driver=driver, workers=workers, **{way: {'n': len(t), 'median': round(statistics.median(t), 3), 'p95': round(sorted(t)[int(len(t) * 0.95 + 0.999) - 1], 3)} for way, t in together.items()})


{'build': build, 'equal': equal, 'time': timed}[step]()
