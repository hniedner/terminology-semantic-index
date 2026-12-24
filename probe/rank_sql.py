"""Prototype for #106: rank a page of PostgreSQL without sending the scores of all fields. Not for the package.

python rank_sql.py build|equal|one|four|explain FOLDER VECTORS      (FOLDER 'small': made-up records)

SCAN  now: 1.0.0. two: a scan for the bounds of the scores, a second one with ORDER BY ... LIMIT.
      one: a sample guesses a threshold; one scan gives the bounds, and the fields above it or with a word.
WORDS now: a subplan for each field. set: grouped rows of unnest. stored: a table made after the build.
"""
import json, multiprocessing, os, random, statistics, sys, time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests', 'examples/ncit']
from terminology_semantic_index import fusion, searching
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.postgres_scan import Part
from terminology_semantic_index.postgres_store import (
    _BM25, _COMPARED, PostgresStore, _any_of, _condition, _entry, _hits, _rarity, _vector)
from terminology_semantic_index.store import RecordId

step, folder, vectors = sys.argv[1], sys.argv[2], Path(sys.argv[3])
SMALL = folder == 'small'
ADDRESS = os.environ['TSI_TEST_POSTGRES']
NOW = searching.Search.by_vector
SETTINGS = {'jit': 'off', 'work_mem': '64MB', 'max_parallel_workers': '8'}
again = 0  # how often the guess was too high


class Kept:
    """A connection that stays open, as a pool lends it."""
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
    if SMALL:
        from terminology_semantic_index.embeddings import HashingEmbeddingProvider
        return HashingEmbeddingProvider()
    from material import Prepared

    class Asked(Prepared):
        # As OncoSpec did: a query that is no stored text gets the vector of the nearest one.
        def embed(self, texts): return super().embed([{'a': 'A', 'ewing sarcoma': 'Ewing Sarcoma'}.get(t, t) for t in texts])
    return Asked(vectors)


def index(driver='psycopg', workers=4):
    connection = connect(driver, workers)
    return SemanticIndex(PostgresStore(lambda: connection, 'measured'), provider())


def word_part(run, store, build, words, how):
    """A query for record, position and score of each field with a word, or None."""
    if how == 'now' or not words:
        return _hits(run, build, words, 'f.record, f.position', _condition(searching_filter()))
    searched, length = _entry(run, build, 'searched, length')
    rows = run.run('SELECT word, holders FROM {words} WHERE word = ANY(%s::text[])', [*words]).fetchall()
    if not rows:
        return None
    held = [word for word, _ in rows]
    weights = [words.count(word) * _rarity(searched, holders) for word, holders in rows]
    if how == 'stored':
        table = store._table(f'parts_{build}')
        if len(held) == 1:
            return Part(f'SELECT p.record, p.position, p.part * %s::float8 AS score FROM {table} p WHERE p.word = %s',
                        (weights[0], held[0]))
        return Part(f'SELECT p.record, p.position, sum(q.weight * p.part ORDER BY p.word) AS score FROM {table} p '
                    'JOIN unnest(%s::text[], %s::float8[]) q(word, weight) ON q.word = p.word '
                    'GROUP BY p.record, p.position', (held, weights))
    return Part('SELECT f.record, f.position, sum(q.weight * (cardinality(u.positions)::float8 * 2.2::float8 / '
                '(cardinality(u.positions)::float8 + 1.2::float8 * (0.25::float8 + 0.75::float8 * f.length / %s::float8))) '
                'ORDER BY u.lexeme) AS score FROM {fields} f CROSS JOIN LATERAL unnest(f.words) u '
                'JOIN unnest(%s::text[], %s::float8[]) q(word, weight) ON q.word = u.lexeme '
                'WHERE f.words @@ %s::tsquery GROUP BY f.record, f.position', (length, held, weights, _any_of(held)))


def searching_filter():
    from terminology_semantic_index.store import Filter
    return Filter()


# One value for each field that is kept: as few aggregates as possible, because each computes the similarity again.
FIELD = np.dtype([('record', '>i4'), ('position', '>i4'), ('kind', '>i2'), ('s', '>f4'), ('score', '>f8')])
SENT = "string_agg(int4send(record) || int4send(position) || int2send(kind) || float4send(s) || float8send(coalesce(score, 'NaN')), '')"
# NaN, of a field without a vector, is above every number for PostgreSQL. No subquery with OFFSET 0: that is not aggregated in parallel.
LOW = 'min(s)::float8, count(*), sum(record::bigint)'


def arrays(value):
    rows = np.frombuffer(value or b'', FIELD)
    return [rows[name] for name in FIELD.names]


def scored(compared, hits):
    """All fields with their similarity ``s`` and the score of their words."""
    join = f'LEFT JOIN ({hits.text}) h ON h.record = v.record AND h.position = v.position' if hits else ''
    return Part(f"SELECT v.record, v.position, v.kind, {compared.text} AS s, {'h.score' if hits else 'NULL::float8'} AS score "
                f'FROM {{vectors}} v {join}', (*compared.values, *(hits.values if hits else ())))


def one_scan(run, compared, hits, weights, wanted, factor):
    # About `wanted` fields of all are above the threshold. NCIt has 4.4 fields for each record.
    percent, rank = (1, max(wanted * factor // 100, 5)) if not SMALL else (50, wanted * factor)
    found = run.run(f"SELECT s FROM (SELECT {compared.text} AS s FROM {{vectors}} v TABLESAMPLE SYSTEM ({percent}) "
                    f"OFFSET 0) x WHERE s < 'NaN' ORDER BY s DESC LIMIT {rank}", *compared.values).fetchall()
    threshold = found[-1][0] if len(found) == rank else -1e30
    inner = scored(compared, hits)
    keep = 's >= %s::real' if not hits else 'score IS NOT NULL OR s >= %s::real'
    low, count, numbers, value = run.row(f'SELECT {LOW}, {SENT} FILTER (WHERE {keep}) FROM ({inner.text}) x',
                                         threshold, *inner.values)
    found = arrays(value)
    high = float(np.nanmax(found[3]))
    bound = weights[1] * ((float(np.float32(threshold)) - low) / (high - low) if high > low else 1.0) if threshold > -1e29 else -1.0
    return found, (low, high), None, (count, numbers), bound


def scale(name, low, high):
    return '1::float8' if low == high else f'(({name}::float8 - {low!r}::float8) / ({high!r}::float8 - {low!r}::float8))'


def two_scans(run, compared, hits, weights, wanted, factor):
    low, high, count, numbers = run.row(
        f"SELECT min(s)::float8, max(s)::float8, count(*), sum(record::bigint) FROM (SELECT v.record, {compared.text} AS s FROM {{vectors}} v) x", *compared.values)
    least = most = None
    if hits:
        least, most = run.row(f'SELECT min(score), max(score) FROM ({hits.text}) x', *hits.values)
    total = f'{weights[1]!r}::float8 * {scale("s", low, high)}'
    if hits:
        total = f'{weights[0]!r}::float8 * CASE WHEN score IS NULL THEN 0 ELSE {scale("score", least, most)} END + ' + total
    inner, limit = scored(compared, hits), wanted * factor
    count_of, last, value = run.row(
        f'SELECT count(*), min(total), {SENT} FROM (SELECT *, {total} AS total FROM ({inner.text}) y '
        f'ORDER BY total DESC LIMIT {limit}) x', *inner.values)
    return arrays(value), (low, high), (least, most) if hits else None, (count, numbers), last if count_of == limit else -1.0


def scaled(values, low, high):
    if low == high:
        return np.where(np.isnan(values), 0.0, 1.0)
    out = (values.astype(np.float64) - low) / (high - low)
    out[np.isnan(values)] = 0.0
    return out


def by_vector(scan, how):
    def page(self, embedder, ranking):
        global again
        store, build = self.store, self.manifest.build_id
        mode, span = self.query.mode, self.query.span
        weights = (ranking.lexical_weight, ranking.vector_weight) if mode == 'hybrid' else (0.0, 1.0)
        exact, vector = self.exact(), self.vector(embedder)
        wanted = span.offset + span.limit + len(exact)
        with store._read(build) as run:
            similarity, records = _entry(run, build, 'similarity, written')
            compared = Part(_COMPARED[similarity], (_vector(vector),))
            hits = word_part(run, store, build, self._words(), how) if mode == 'hybrid' else None
            expected = run.row('SELECT sum(fields), sum(number::bigint * fields) FROM {records}')
            factor = 16
            while True:
                found, bounds, lexical_bounds, counted, bound = scan(run, compared, hits, weights, wanted, factor)
                assert tuple(map(int, counted)) == tuple(map(int, expected)), 'damaged'
                record, position, kind, s, score = found
                order = np.lexsort((position, record))
                record, kind, s, score = record[order], kind[order].astype(np.int8), s[order].astype(np.float32), score[order].astype(np.float64)
                numbers, at = np.unique(record, return_inverse=True)
                if hits and lexical_bounds is None:
                    lexical_bounds = (float(np.nanmin(score)), float(np.nanmax(score)))
                lexical = scaled(score, *lexical_bounds) if hits else np.zeros(len(s))
                near = scaled(s, *bounds)
                totals = np.where(np.isnan(s), -np.inf, near) if mode == 'vector' else weights[0] * lexical + weights[1] * near
                best, winning = fusion._winners(totals, searching_candidates(numbers, at, kind))
                enough = len(numbers) >= wanted
                least = float(np.partition(best, len(best) - wanted)[len(best) - wanted]) if enough else -np.inf
                if least > bound * (1 + 1e-12) + 1e-15 or bound < 0:
                    break
                factor, again = factor * 8, again + 1
            near_top = np.flatnonzero(best >= least)
            keys = run.run('SELECT number, key, source FROM {records} WHERE number = ANY(%s::integer[])',
                           numbers[near_top].tolist()).fetchall()
        names = {number: RecordId(key, source) for number, key, source in keys}
        rows = sorted((-best.item(i), names[int(numbers[i])], i) for i in near_top.tolist())
        first, rest = fusion._split(exact, span)
        ranked = [fusion.Ranked(one, 1.0, float(mode == 'hybrid'), 1.0, exact[one]) for one in first]
        others = [row for row in rows if row[1] not in exact and row[0] < np.inf]
        for value, name, i in others[rest.offset:rest.offset + rest.limit]:
            field = winning.item(i)
            ranked.append(fusion.Ranked(name, -value, lexical.item(field), near.item(field), kind.item(field)))
        return ranked, records
    return page


def searching_candidates(numbers, at, kind):
    from types import SimpleNamespace
    return SimpleNamespace(record=at.astype(np.int32), kind=kind, records=numbers)


WAYS = {'now': NOW, 'two+now': by_vector(two_scans, 'now'), 'one+now': by_vector(one_scan, 'now'),
        'one+set': by_vector(one_scan, 'set'), 'one+stored': by_vector(one_scan, 'stored'),
        'two+stored': by_vector(two_scans, 'stored')}


def use(way): searching.Search.by_vector = WAYS[way]


def say(**facts): print(json.dumps(facts), flush=True)


def build():
    import postgres_client
    if not SMALL:
        from material import check
        check(Path(folder), vectors)
    store = index('psycopg', 2)
    start = time.perf_counter()
    if SMALL:
        from terminology_semantic_index.ingest import SourceRecord, SourceRelease
        from terminology_semantic_index.profile import Profile, TextKind, TextPolicy
        chosen = random.Random(1); words = ['a', *(f'w{i}' for i in range(60))]
        text = lambda: ' '.join(chosen.choices(words, [30, *[1] * 60], k=chosen.randint(1, 9)))
        profile = Profile(kinds=(TextKind(name='name', single=True, exact=True), TextKind(name='other')),
                          policies={'made': TextPolicy(name='x-1')}, attributes=())
        records = [SourceRecord(f'R{i:05}', (('name', text() + f' n{i % 900}'), *(('other', t) for t in {text() for _ in range(chosen.randint(0, 6))})), attributes={})
                   for i in range(4000)]
        made = store.build(records, [SourceRelease('made', '1')], profile, kind='sample')
    else:
        import build as example
        from collect_release import RELEASE
        from material import page
        from terminology_semantic_index.sources import load_source, profile_of
        source = load_source(example.SOURCE)
        with source.read_pages(RELEASE, lambda address: page(Path(folder), address, '')) as records:
            made = store.build(records, [RELEASE], profile_of([source]), kind='sample')
    store.activate(made.build_id)
    say(step='build', seconds=round(time.perf_counter() - start), records=made.counts.records, fields=made.counts.fields)
    plain = postgres_client.connect(ADDRESS); plain.autocommit = True; cursor = plain.cursor()
    b = made.build_id; start = time.perf_counter()
    cursor.execute(f'''CREATE TABLE measured.parts_{b} AS SELECT u.lexeme COLLATE "C" AS word, f.record, f.position,
        cardinality(u.positions)::float8 * 2.2::float8 / (cardinality(u.positions)::float8 + 1.2::float8 * (0.25::float8 + 0.75::float8 * f.length / b.length)) AS part
        FROM measured.fields_{b} f JOIN measured.builds b ON b.build = '{b}' CROSS JOIN LATERAL unnest(f.words) u ORDER BY 1, 2, 3''')
    cursor.execute(f'CREATE INDEX ON measured.parts_{b} (word)')
    took = time.perf_counter() - start
    cursor.execute('VACUUM ANALYZE'); cursor.execute('CREATE EXTENSION IF NOT EXISTS pg_prewarm')
    cursor.execute("SELECT sum(pg_prewarm(c.oid)) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = 'measured' AND c.relkind IN ('r', 'i')")
    cursor.execute(f"SELECT count(*), pg_table_size('measured.parts_{b}'), pg_indexes_size('measured.parts_{b}') FROM measured.parts_{b}")
    rows, table, indexes = cursor.fetchone()
    cursor.execute("SELECT sum(pg_total_relation_size(c.oid)) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = 'measured' AND c.relkind = 'r'")
    say(step='parts', seconds=round(took, 1), rows=rows, table_mb=table >> 20, index_mb=indexes >> 20, all_mb=int(cursor.fetchone()[0]) >> 20)


QUERIES = ('a', 'w3 w5') if SMALL else ('a', 'ewing sarcoma')


def equal():
    asked = [f'w{i} w{i * 7 % 60}' for i in range(20)] + ['a w1', 'a', 'none'] if SMALL else [
        *json.loads((Path(folder) / 'queries.json').read_text())['queries'][:40], *QUERIES]
    store = index()
    pages = [(q, m, o) for q in asked for m in ('vector', 'hybrid') for o in (0, 50)]
    use('now'); right = [store.search_page(q, mode=m, limit=50, offset=o) for q, m, o in pages]
    for way in list(WAYS)[1:]:
        use(way); same = keys = totals = 0; far = 0.0; before = again
        for (q, m, o), one in zip(pages, right, strict=True):
            other = store.search_page(q, mode=m, limit=50, offset=o)
            same += [(h.record, h.score, h.lexical, h.vector) for h in one.hits] == [(h.record, h.score, h.lexical, h.vector) for h in other.hits]
            keys += [h.record.key for h in one.hits] == [h.record.key for h in other.hits]; totals += one.total == other.total
            far = max([far, *(abs(x.score - y.score) for x, y in zip(one.hits, other.hits))])
        say(step='equal', way=way, pages=len(pages), equal_in_every_bit=same, same_order=keys, same_total=totals, largest_difference_by_place=far, guesses_repeated=again - before)


TURN = 4  # searches of one way before the next way has its turn


def client(driver, workers, ways, mode, query, rounds, ready, out):
    store = index(driver, workers); took = {way: [] for way in ways}
    for number in range(rounds + 1):  # the first round is not counted
        for way in ways:
            use(way); ready.wait()
            for _ in range(TURN):
                start = time.perf_counter(); store.search_page(query, mode=mode, limit=10)
                if number: took[way].append(time.perf_counter() - start)
    out.put(took)


def cells(clients, rounds, drivers, kinds, hybrid):
    for driver in drivers:
        for workers in kinds:
            for mode, ways in (('vector', ('now', 'two+now', 'one+now')), ('hybrid', hybrid)):
                for query in QUERIES if mode == 'hybrid' else QUERIES[1:]:
                    ready, out = multiprocessing.Barrier(clients), multiprocessing.Queue()
                    all_of = [multiprocessing.Process(target=client, args=(driver, workers, ways, mode, query, rounds, ready, out)) for _ in range(clients)]
                    for one in all_of: one.start()
                    parts = [out.get(timeout=1500) for _ in all_of]
                    for one in all_of: one.join()
                    base = None
                    for way in ways:
                        took = sorted(t for part in parts for t in part[way]); middle = statistics.median(took); base = base or middle
                        say(step='time', processors=os.cpu_count(), clients=clients, driver=driver, workers=workers, mode=mode, query=query, way=way, n=len(took),
                            median=round(middle, 3), p95=round(took[int(len(took) * 0.95 + 0.999) - 1], 3), slowest=round(took[-1], 3), part_of_now=round(middle / base, 2))


def explain():
    import psycopg
    seen = []
    class Cursor(psycopg.Cursor):
        def execute(self, query, params=None, **k): seen.append((query, params)); return super().execute(query, params, **k)
    connection = psycopg.connect(ADDRESS, cursor_factory=Cursor, options=' '.join(f'-c {k}={v}' for k, v in (SETTINGS | {'max_parallel_workers_per_gather': '4'}).items()))
    store = SemanticIndex(PostgresStore(lambda: Kept(connection), 'measured'), provider())
    for way, mode, query in (('two+stored', 'hybrid', 'a'), ('two+now', 'vector', QUERIES[1]), ('one+now', 'hybrid', 'a'), ('one+stored', 'hybrid', 'a'), ('one+stored', 'hybrid', QUERIES[1]), ('one+now', 'vector', QUERIES[1])):
        use(way); store.search_page(query, mode=mode); seen.clear(); store.search_page(query, mode=mode)
        for text, values in [s for s in seen if 'vectors_' in str(s[0]) and 'SAMPLE' not in str(s[0])]:
            print('===', way, mode, query)
            for (line,) in psycopg.Cursor(connection).execute('EXPLAIN (ANALYZE, BUFFERS) ' + text, values).fetchall(): print('   ', line[:170])
        connection.rollback()


if __name__ == '__main__':
    if step == 'build': build()
    elif step == 'equal': equal()
    elif step == 'one': cells(1, 1 if SMALL else 5, tuple(os.environ.get('DRIVERS', 'pg8000 psycopg').split()), (4,), tuple(WAYS))
    elif step == 'four': cells(4, 1 if SMALL else 3, tuple(os.environ.get('DRIVERS', 'pg8000 psycopg').split()), (4, 0), ('now', 'one+now', 'one+stored', 'two+stored'))
    else: explain()
