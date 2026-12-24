"""Step 3: build and search in one store.

python measure/store.py FOLDER VECTORS STORE check|build|time|rank|memory|evaluate|export|segments|rest|merge|refresh [MODE] [QUERIES]

STORE is sqlite, postgres or opensearch. Each step is a process of its own.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import resource
import statistics
import sys
import time

sys.path[:0] = ['tests', 'examples/ncit']
import build as example
from collect_release import RELEASE
from material import Prepared, check, page, say

from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.evaluation_sets import load_set
from terminology_semantic_index.sources import load_source, profile_of
from terminology_semantic_index.store import Filter

folder, vectors, name, step = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]


def peak() -> int:
    """MB of this process at most so far. Linux counts in KB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1024 if sys.platform == 'linux' else 1 << 20)


def store():
    if name == 'sqlite':
        from terminology_semantic_index.sqlite_store import SqliteStore

        return SqliteStore(Path('measured.sqlite3'))
    if name == 'postgres':
        import postgres_client

        from terminology_semantic_index.postgres_store import PostgresStore

        return PostgresStore(lambda: postgres_client.connect(os.environ['TSI_TEST_POSTGRES']), 'measured')
    import opensearch_client

    from terminology_semantic_index.opensearch_store import OpenSearchStore

    address = os.environ['TSI_TEST_OPENSEARCH']
    def send(method, path, body):
        begun = time.perf_counter()
        try:
            return opensearch_client.send(address, method, path, body)
        finally:
            if '_flush' in path or '_forcemerge' in path:
                say(step='request', path=path.rpartition('/')[2], seconds=round(time.perf_counter() - begun, 1))

    return OpenSearchStore(send, 'measured')


def size() -> int:
    """Bytes on disk of everything that the store wrote."""
    if name == 'sqlite':
        return sum(path.stat().st_size for path in Path().glob('measured.sqlite3*'))
    if name == 'postgres':
        import postgres_client

        connection = postgres_client.connect(os.environ['TSI_TEST_POSTGRES'])
        cursor = connection.cursor()
        cursor.execute(
            "select sum(pg_total_relation_size(c.oid)) from pg_class c join pg_namespace n on n.oid = c.relnamespace"
            " where n.nspname = 'measured' and c.relkind = 'r'"
        )
        return int(cursor.fetchone()[0])
    import opensearch_client

    _, answer = opensearch_client.send(os.environ['TSI_TEST_OPENSEARCH'], 'GET', '/_stats/store', None)
    return json.loads(answer)['_all']['total']['store']['size_in_bytes']


if step == 'check':
    say(step='check', vectors=check(folder, vectors))
    sys.exit()
asked = json.loads((folder / 'queries.json').read_text())
conditions = {
    key: Filter(any_of={attribute: tuple(values) for attribute, values in one['any_of'].items()})
    for key, one in asked['filters'].items()
}
provider = Prepared(vectors)
used, waited = store(), 0.0
if hasattr(used, 'compact'):
    plain = used.compact

    def timed(build_id):
        global waited
        begun = time.perf_counter()
        time.sleep(12)  # the server keeps the size of an index for 10 seconds
        say(step='before compact', bytes=size())
        waited = time.perf_counter() - begun
        begun = time.perf_counter()
        try:
            plain(build_id)
        finally:
            say(step='compact', seconds=round(time.perf_counter() - begun, 1))

    used.compact = timed
index = SemanticIndex(used, provider, on_event=lambda event, data: say(step='event', event=event, data=str(data)[:600]) if 'progress' not in event else None)
before = peak()

if step == 'build':
    source = load_source(example.SOURCE)
    with source.read_pages(RELEASE, lambda address: page(folder, address, os.environ.get('WITHOUT', ''))) as records:
        start = time.perf_counter()
        manifest = index.build(records, [RELEASE], profile_of([source]), kind='sample')
    built = time.perf_counter() - start - waited
    index.activate(manifest.build_id)
    say(step='build', store=name, records=manifest.counts.records, fields=manifest.counts.fields, seconds=round(built),
        bytes=size(), peak_mb=peak(), peak_mb_before=before, ranking=index.store.ranking,
        machine=os.cpu_count(), python=sys.version.split()[0])
elif step == 'time':
    mode, count = sys.argv[5], int(sys.argv[6])
    for query in asked['queries'][-2:]:
        index.search_page(query, mode=mode)
    for key, condition in conditions.items():
        times = []
        for query in asked['queries'][:count]:
            start = time.perf_counter()
            index.search_page(query, mode=mode, condition=condition)
            times.append(time.perf_counter() - start)
        times.sort()
        say(step='time', store=name, mode=mode, filter=key, searches=count, median=round(statistics.median(times), 3),
            quarter=round(times[count // 4], 3), three_quarters=round(times[count * 3 // 4], 3), slowest=round(times[-1], 3))
elif step == 'rank':
    mode, count = sys.argv[5], int(sys.argv[6])

    def ranked(job):
        key, query = job
        page = index.search_page(query, mode=mode, condition=conditions[key], limit=100)
        return key, query, [(hit.record.key, hit.score) for hit in page.hits]

    with ThreadPoolExecutor(2) as pool:
        jobs = [(key, query) for key in conditions for query in asked['queries'][:count]]
        rows = list(pool.map(ranked, jobs))
    Path('ranked').mkdir(exist_ok=True)
    Path(f'ranked/{name}-{mode}.json').write_text(json.dumps(rows))
    say(step='rank', store=name, mode=mode, searches=len(rows))
elif step == 'evaluate':
    # The recorded set of the example names SQLite. For another store only the ranking in it is replaced.
    judged = json.loads(Path('examples/ncit/ncit-26.11e.json').read_text())
    judged['ranking'] = json.loads(index.ranking.identity(index.store.ranking))
    Path('judged.json').write_text(json.dumps(judged))
    active = index.get_active_manifest()
    say(step='evaluate', store=name, report=index.evaluate(active.build_id, load_set(Path('judged.json'))))
elif step == 'export':
    target = Path('exported')
    start = time.perf_counter()
    index.export_vectors(index.get_active_manifest().build_id, target)
    took = time.perf_counter() - start
    say(step='export', store=name, seconds=round(took), peak_mb=peak(), peak_mb_before=before,
        bytes={one.name: one.stat().st_size for one in target.iterdir()})
elif step in {'segments', 'rest', 'merge', 'refresh'}:
    # What takes the space in OpenSearch: the files of all segments by their kind, before and after a merge into one.
    import opensearch_client

    def ask(method, path):
        status, answer = opensearch_client.send(os.environ['TSI_TEST_OPENSEARCH'], method, path, None)
        return json.loads(answer) | {'status': status}

    start = time.perf_counter()
    if step == 'merge':
        said = ask('POST', '/measured*/_forcemerge?max_num_segments=1&wait_for_completion=false')
        say(step='asked', answer=said)
    if step == 'refresh':
        say(step='refreshed', answer=ask('POST', '/measured*/_refresh'))
    if step in {'merge', 'rest'}:
        # Until nothing has been merged for a minute.
        quiet = 0
        while quiet < 6:
            time.sleep(10)
            now = ask('GET', '/_stats/merge')['_all']['total']['merges']['current']
            quiet = 0 if now else quiet + 1
    stats = ask('GET', '/_stats/store,segments,docs?include_segment_file_sizes=true')['_all']['total']
    files = {kind: one['size_in_bytes'] for kind, one in stats['segments']['file_sizes'].items()}
    say(step=step, store=name, seconds=round(time.perf_counter() - start), bytes=stats['store']['size_in_bytes'],
        segments=stats['segments']['count'], documents=stats['docs']['count'], files=files)
else:
    mode = sys.argv[5]
    index.search_page(asked['queries'][0], mode=mode)
    say(step='memory', store=name, mode=mode, peak_mb=peak(), peak_mb_before=before)
