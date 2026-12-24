"""Which rights a reader and a builder need, with the security plugin on. Usage: rights.py https://127.0.0.1:9200"""
import base64, http.client, json, os, ssl, sys, urllib.parse
sys.path.insert(0, 'tests')
from store_contract import SAMPLE, BUILD, READS, layout
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index import opensearch_compact
opensearch_compact.WORTH = 0  # the build is small
HOST = urllib.parse.urlsplit(sys.argv[1]).netloc; ADMIN = ('admin', os.environ['ADMIN_PASSWORD'])
context = ssl.create_default_context(); context.check_hostname = False; context.verify_mode = ssl.CERT_NONE
def sender(user, password, log=None):
    def send(method, path, body):
        c = http.client.HTTPSConnection(HOST, timeout=60, context=context)
        c.request(method, path, body, {'Content-Type': 'application/json', 'Authorization': 'Basic ' + base64.b64encode(f'{user}:{password}'.encode()).decode()})
        a = c.getresponse(); content = a.read(); c.close()
        if log is not None and (a.status == 403 or b'security_exception' in content): log.append((method, path.split('?')[0], json.loads(content).get('error', {}).get('reason', content[:300].decode()) if a.status == 403 else content[:400].decode()))
        return a.status, content
    return send
def admin(method, path, body): 
    s, a = sender(*ADMIN)(method, path, json.dumps(body).encode()); assert s < 300, (s, a)
READ_CLUSTER = ['cluster:monitor/main', 'indices:data/read/mget']
READ_INDEX = ['indices:data/read/search', 'indices:data/read/get', 'indices:data/read/mget*', 'indices:admin/mappings/get']
BUILD_CLUSTER = ['indices:data/write/bulk']
SPACE = ['indices:admin/flush*', 'indices:admin/forcemerge*', 'indices:monitor/stats*']
BUILD_INDEX = ['indices:admin/create', 'indices:admin/aliases', 'indices:admin/delete', 'indices:admin/refresh*', 'indices:admin/block/add*', 'indices:monitor/settings/get', 'indices:data/write/index', 'indices:data/write/bulk*']
def role(name, cluster, index):
    admin('PUT', f'/_plugins/_security/api/roles/{name}', {'cluster_permissions': cluster, 'index_permissions': [{'index_patterns': ['terms-*'], 'allowed_actions': index}]})
    admin('PUT', f'/_plugins/_security/api/internalusers/{name}', {'password': 'Only-4-the-tests!'})
    admin('PUT', f'/_plugins/_security/api/rolesmapping/{name}', {'users': [name]})
def attempt(name, cluster, index, work):
    role(name, cluster, index); log = []
    store = OpenSearchStore(sender(name, 'Only-4-the-tests!', log), 'terms')
    try: work(store); return True, log
    except Exception as error: return False, [*log, type(error).__name__ + ': ' + str(error)]
def build(store):
    v = store.catalog_version()
    store.remove(BUILD)
    v = store.replace_catalog('{}', v); store.create(BUILD, layout()); store.write(BUILD, SAMPLE); store.finish(BUILD); store.counts(BUILD)
def read(store):
    store.ranking; store.read_catalog(); store.counts(BUILD)
    for call, _ in READS.values(): call(store, BUILD)
def both(store): build(store); read(store)
def fresh():
    for n in ('terms-catalog', f'terms-{BUILD}'): sender(*ADMIN)('DELETE', f'/{n}', None)
fresh(); print('builder', attempt('builder', READ_CLUSTER + BUILD_CLUSTER, READ_INDEX + BUILD_INDEX, both))
print('reader', attempt('reader', READ_CLUSTER, READ_INDEX, read)); print('a reader cannot write', attempt('reader', READ_CLUSTER, READ_INDEX, lambda s: s.remove(BUILD))[0] is False)
for left in READ_CLUSTER: print('reader without', left, attempt('reader', [x for x in READ_CLUSTER if x != left], READ_INDEX, read)[0])
for left in READ_INDEX: print('reader without', left, attempt('reader', READ_CLUSTER, [x for x in READ_INDEX if x != left], read)[0])
for left in ['none', *SPACE]:
    fresh(); print('builder that compacts without', left, attempt('builder', READ_CLUSTER + BUILD_CLUSTER, READ_INDEX + BUILD_INDEX + [x for x in SPACE if x != left], lambda s: (build(s), s.compact(BUILD))))
