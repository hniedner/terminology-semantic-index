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


def ask(method, path):
    status, answer = opensearch_client.send(ADDRESS, method, path, None)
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
        said = None if step == 'state' else ask('POST', f'/{name}-{build}/{step}')[1].get('_shards')
        _ = ask('POST', f'/{name}-{build}/_refresh')
        _, stats = ask('GET', f'/{name}-{build}/_stats/store,segments,docs?level=shards')
        total = stats['_all']['total']
        [shard] = next(iter(stats['indices'][f'{name}-{build}']['shards'].values()))
        leases = [(one['id'], one['retaining_seq_no']) for one in shard.get('retention_leases', {}).get('leases', [])]
        print(json.dumps({'case': name, 'step': step, 'after': round(time.monotonic() - done), 'mb': round(total['store']['size_in_bytes'] / 1e6, 1),
                          'segments': total['segments']['count'], 'leases': leases, 'seq': shard.get('seq_no', {}).get('max_seq_no'), 'said': said}), flush=True)


ONE = '_forcemerge?max_num_segments=1'
CASES = {
    'at-once': [ONE, 5, ONE, 40, ONE, 40, ONE],
    'after-flush': ['_flush?force=true', ONE, 40, ONE],
    'waited': [40, ONE],
    'waited-twice': [70, ONE],
    'no-number': [40, '_forcemerge'],
}
threads = [threading.Thread(target=case, args=one) for one in CASES.items()]
for one in threads:
    one.start()
for one in threads:
    one.join()
