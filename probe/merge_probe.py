"""Does a merge right after a build free the second copy of the documents? python probe/merge_probe.py"""
import json, os, sys, threading, time
sys.path.insert(0, 'tests')
import numpy as np
import opensearch_client
from terminology_semantic_index.embeddings import EmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.ingest import SourceRecord, SourceRelease
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.profile import Profile, TextKind, TextPolicy

ADDRESS = os.environ['TSI_TEST_OPENSEARCH']


class Noise(EmbeddingProvider):
    name, model, revision = 'noise', 'noise', '1'

    def embed(self, texts):
        found = np.random.default_rng(1).standard_normal((len(list(texts)), 384)).astype(np.float32)
        return found / np.linalg.norm(found, axis=1, keepdims=True)


def ask(method, path, body=None):
    status, answer = opensearch_client.send(ADDRESS, method, path, body)
    return status, json.loads(answer)


PROFILE = Profile(kinds=(TextKind(name='name', required=True, single=True, exact=True),), policies={'s': TextPolicy(name='p')})


def case(name, steps):
    store = OpenSearchStore(lambda m, p, b: opensearch_client.send(ADDRESS, m, p, b), name)
    index = SemanticIndex(store, Noise())
    records = (SourceRecord(f'C{n}', (('name', f'word{n} text{n % 97}'),), payload={'n': n}) for n in range(12000))
    build = index.build(records, [SourceRelease('s', '1')], PROFILE).build_id
    done = time.monotonic()
    for step in ('state', *steps):
        if isinstance(step, int):
            time.sleep(step)
            continue
        if step == 'raw':
            print(json.dumps({'raw': ask('GET', f'/{name}-{build}/_stats/docs,segments,merge?level=shards&filter_path=_shards,indices.*.shards.*.*.routing,indices.*.shards.*.*.commit,indices.*.shards.*.*.seq_no,indices.*.shards.*.*.retention_leases,indices.*.shards.*.*.segments.count,indices.*.shards.*.*.merges.current')}), flush=True)
            continue
        at = round(time.monotonic() - done)
        if step == 'lease':
            def moved():
                [one] = next(iter(ask('GET', f'/{name}-{build}/_stats/docs?level=shards')[1]['indices'].values()))['shards'].values()
                return one[0]['retention_leases']['leases'][0]['retaining_seq_no'] > one[0]['seq_no']['max_seq_no']
            while not moved() and time.monotonic() - done < 120:
                time.sleep(1)
            said = f'moved after {time.monotonic() - done:.0f} s'
        else:
            said = None if step == 'state' else ask('POST', f'/{name}-{build}/{step}')[1]
        _ = ask('POST', f'/{name}-{build}/_refresh')
        if step not in {'state', 'lease'}:
            time.sleep(15)  # the server keeps the size of a store for 10 seconds
        _, stats = ask('GET', f'/{name}-{build}/_stats/store,segments,docs?level=shards&include_segment_file_sizes=true')
        total = stats['_all']['total']
        [shard] = next(iter(stats['indices'][f'{name}-{build}']['shards'].values()))
        leases = [(one['id'], one['retaining_seq_no']) for one in shard.get('retention_leases', {}).get('leases', [])]
        print(json.dumps({'case': name, 'step': step, 'asked_at': at, 'mb': round(total['store']['size_in_bytes'] / 1e6, 1),
                          'segments': total['segments']['count'], 'leases': leases, 'seq': shard.get('seq_no', {}).get('max_seq_no'), 'said': said, 'files': {k: round(v['size_in_bytes'] / 1e6, 1) for k, v in total['segments']['file_sizes'].items() if v['size_in_bytes'] > 5e5}}), flush=True)


ONE = '_forcemerge?max_num_segments=1'
CASES = {'flush-lease-merge': ['raw', '_flush', 'raw', 'lease', 'raw', ONE, 'raw', '_forcemerge?max_num_segments=1&wait_for_completion=false', 'raw']}
threads = [threading.Thread(target=case, args=one) for one in CASES.items()]
for one in threads:
    one.start()
for one in threads:
    one.join()
