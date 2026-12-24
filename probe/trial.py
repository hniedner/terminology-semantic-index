"""Does a real OpenSearch refuse the question of the probe when it no longer allows scripts? python trial.py build|ask"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, 'tests')
import opensearch_client
from terminology_semantic_index.embeddings import HashingEmbeddingProvider
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.ingest import SourceRecord, SourceRelease
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.profile import Profile, TextKind, TextPolicy
ADDRESS = os.environ['TSI_TEST_OPENSEARCH']
send = lambda method, path, body: opensearch_client.send(ADDRESS, method, path, body)
index = lambda: SemanticIndex(OpenSearchStore(send, 'trial'), HashingEmbeddingProvider())


def ask(what):
    def tried(f):
        try: return f()
        except Exception as error: return [type(error).__name__, getattr(error, 'code', None), str(error)[:160]]
    one = index(); build = one.list_builds()[0].manifest.build_id if what != 'never' else None
    print('ASKED', json.dumps({'when': what, 'modes': tried(lambda: list(one.verify_active().modes)),
        **{mode: tried(lambda: index().search_page('lute', mode=mode).total) for mode in ('lexical', 'vector', 'hybrid')},
        'read_vectors': tried(lambda: len(list(index().read_vectors(build)))), 'build': tried(lambda: make(index(), 'sample') and 'done')}), flush=True)


def make(one, kind):
    profile = Profile(kinds=(TextKind(name='name', single=True, exact=True),), policies={'x': TextPolicy(name='1')}, attributes=())
    return one.build([SourceRecord(f'R{i}', (('name', text),)) for i, text in enumerate(('lute', 'red lute', 'drum'))], [SourceRelease('x', '1')], profile, kind=kind)


def expensive(value):
    body = json.dumps({'persistent': {'search.allow_expensive_queries': value}}).encode()
    print('SET', value, send('PUT', '/_cluster/settings', body)[0], flush=True)


if sys.argv[1] == 'build':
    one = index(); one.activate(make(one, 'sample').build_id); ask('as built')
    expensive(False); ask('expensive queries off'); expensive(None); ask('on again')
else: ask(sys.argv[2])
