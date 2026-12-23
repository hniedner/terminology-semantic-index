"""Shows on a running OpenSearch what the plan of #56 assumes. Usage: probe.py http://127.0.0.1:PORT"""
import hashlib, json, math, random, sys, urllib.error, urllib.request

BASE = sys.argv[1]
B = 'tsiprobe-' + '0' * 31 + '1'
W = B + '-write'


def send(method, path, body=None):
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    request = urllib.request.Request(BASE + path, data, {'Content-Type': 'application/json'}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=120) as r:
            return r.status, json.loads(r.read() or b'{}')
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b'{}')


def show(name, good, detail=''):
    print('OK  ' if good else 'FAIL', name, detail if not good else str(detail)[:160])


def bulk(docs, target=W, alias=True):
    lines = []
    for i, d in docs:
        lines += [json.dumps({'create': {'_id': i}}), json.dumps(d)]
    return send('POST', f'/{target}/_bulk?require_alias={str(alias).lower()}', ('\n'.join(lines) + '\n').encode())


def search(body, **kw):
    return send('POST', f'/{B}/_search?preference=abc&allow_partial_search_results=false', body)


_, info = send('GET', '/')
print(info)
send('DELETE', f'/{B}')
mapping = {
    'settings': {
        'index': {'number_of_shards': 1, 'number_of_replicas': 0, 'knn': False, 'replication.type': 'DOCUMENT', 'refresh_interval': '-1'},
        'analysis': {'analyzer': {'w': {'type': 'custom', 'tokenizer': 'w'}}, 'tokenizer': {'w': {'type': 'whitespace', 'max_token_length': 1020}}},
    },
    'aliases': {W: {'is_write_index': True}},
    'mappings': {
        'dynamic': 'strict',
        '_source': {'excludes': ['words', 'all_words', 'vector']},
        'properties': {
            'record': {'type': 'keyword'}, 'kind': {'type': 'byte'},
            'words': {'type': 'text', 'analyzer': 'w', 'index_options': 'freqs'},
            'all_words': {'type': 'text', 'analyzer': 'w', 'index_options': 'docs', 'norms': False},
            'name': {'type': 'keyword', 'doc_values': False}, 'held': {'type': 'keyword', 'doc_values': False},
            'vector': {'type': 'knn_vector', 'dimension': 3},
            'stored': {'type': 'object', 'enabled': False}, 'records': {'type': 'long'}, 'fields': {'type': 'long'},
        },
    },
}
s, a = send('PUT', f'/{B}', mapping); show('create', s == 200, a)
s, a = send('PUT', f'/{B}', mapping); show('second create is refused', s == 400 and a['error']['type'] == 'resource_already_exists_exception', a)

random.seed(1)
keys = ['a', 'a\x01', 'ab', 'é', '\uffff', '\U0001f600', 'z'] + [f'k{i:04}' for i in range(300)]
truth, docs = {}, []
for k in random.sample(keys, len(keys)):
    rec = k + '\0s'
    fields = []
    for j in range(4):
        v = [random.uniform(-1, 1) for _ in range(3)]
        n = math.hypot(*v); v = [x / n for x in v] if random.random() > .05 else [0.0, 0.0, 0.0]
        w = ' '.join(random.choice(['alpha', 'beta', 'gamma', 'x' * 255, '\U00010400' * 255]) for _ in range(random.randint(1, 6)))
        fields.append((v, w))
        docs.append((f'{hashlib.sha256(rec.encode()).hexdigest()}-{j}', {'record': rec, 'kind': j, 'words': w, 'vector': v}))
    truth[rec] = fields
    docs.append((hashlib.sha256(rec.encode()).hexdigest(), {'record': rec, 'all_words': ' '.join(w for _, w in fields), 'stored': {'payload': '{"a": 1.0}'}}))
docs.append(('write-1', {'records': len(keys), 'fields': 4 * len(keys)}))
half = len(docs) // 2
for part in (docs[:half], docs[half:]):
    s, a = bulk(part); show('bulk as application/json', s == 200 and not a['errors'], a if s != 200 or a['errors'] else '')
    send('POST', f'/{B}/_refresh')
s, a = bulk(docs[:1]); show('second create of a document gives 409', a['items'][0]['create']['status'] == 409, a['items'][0]['create'].get('error', {}).get('type'))
s, a = bulk(docs[:1], target='tsiprobe-missing'); show('missing alias is refused', s == 404 or a['items'][0]['create']['status'] == 404, (s, a))
show('and nothing was created', send('GET', '/tsiprobe-missing')[0] == 404)

s, a = search({'size': 1000, 'query': {'exists': {'field': 'stored'}}, 'sort': ['record']}); print('exists(stored):', s, len(a.get('hits', {}).get('hits', [])))
s, a = search({'size': 1000, 'query': {'exists': {'field': 'all_words'}}, 'sort': ['record'], '_source': False})
got = [h['sort'][0] for h in a['hits']['hits']]
show('order of records is that of code points, NUL survives', got == sorted(truth), got[:8])

q = [0.6, 0.8, 0.0]
dot = lambda v: sum(x * y for x, y in zip(q, v))
knn = lambda f: {'script_score': {'query': {'bool': {'filter': [{'exists': {'field': 'vector'}}, *f]}}, 'script': {'lang': 'knn', 'source': 'knn_score', 'params': {'field': 'vector', 'query_value': q, 'space_type': 'innerproduct'}}}}
back = lambda x: x - 1 if x >= 1 else 1 - 1 / x
s, a = search({'size': 50, 'query': knn([]), 'collapse': {'field': 'record'}, 'sort': [{'_score': 'desc'}, {'record': 'asc'}], '_source': False, 'track_scores': True})
if s != 200: show('vector search with collapse', False, a)
else:
    best = sorted(((-max(dot(v) for v, _ in f), r) for r, f in truth.items()))[:50]
    have = [(h['sort'][1], back(h['sort'][0])) for h in a['hits']['hits']]
    show('best records by vector are exact', [r for r, _ in have] == [r for _, r in best] and all(abs(x + y) < 1e-6 for (_, x), (y, _) in zip(have, best)), have[:3])
wq = {'bool': {'should': [{'term': {'words': {'value': 'alpha', 'boost': 2}}}, {'term': {'words': '\U00010400' * 255}}], 'minimum_should_match': 1}}
words = {'size': 50, 'query': wq, 'collapse': {'field': 'record'}, 'sort': [{'_score': 'desc'}, {'record': 'asc'}], '_source': False, 'docvalue_fields': ['kind']}
s, before = search(words); show('word search with collapse', s == 200, before if s != 200 else before['hits']['hits'][0])
chosen = [h['sort'][1] for h in before['hits']['hits']]
def scores():
    out, after = {}, None
    while True:
        body = {'size': 60, 'query': {'bool': {'must': [wq], 'filter': [{'terms': {'record': chosen}}]}}, 'sort': ['record', 'kind'], 'track_scores': True, '_source': False, 'docvalue_fields': ['record', 'kind']}
        if after: body['search_after'] = after
        s, a = search(body)
        if s != 200: show('second step', False, a); return out
        hits = a['hits']['hits']
        for h in hits: out[tuple(h['sort'])] = h['_score']
        if len(hits) < 60: return out
        after = hits[-1]['sort']
one = scores()
want = {(r, j) for r in chosen for j, (_, w) in enumerate(truth[r]) if {'alpha', '\U00010400' * 255} & set(w.split())}
show('every matching field of the chosen records', set(one) == want, len(one))
show('filter does not change scores', all(abs(max(v for (r, _), v in one.items() if r == h['sort'][1]) - h['sort'][0]) == 0 for h in before['hits']['hits']))
s, a = search({'size': 50, 'query': knn([{'terms': {'record': chosen}}]), 'sort': ['record', 'kind'], 'track_scores': True, '_source': False})
show('similarity of zero vectors is 0', all(back(h['_score']) == 0 for h in a['hits']['hits'] if truth[h['sort'][0]][h['sort'][1]][0] == [0, 0, 0]))
q = [0.0, 0.0, 0.0]
s, a = search({'size': 5, 'query': knn([]), 'collapse': {'field': 'record'}, 'sort': [{'_score': 'desc'}, {'record': 'asc'}], '_source': False})
show('query of zeros takes the first records', s == 200 and [h['sort'][1] for h in a['hits']['hits']] == sorted(truth)[:5], a if s != 200 else '')
segments = lambda: len(send('GET', f'/{B}/_segments')[1]['indices'][B]['shards']['0'][0]['segments'])
n = segments(); send('POST', f'/{B}/_forcemerge?max_num_segments=1'); send('POST', f'/{B}/_refresh')
show('same scores after a merge', scores() == one and search(words)[1]['hits']['hits'] == before['hits']['hits'], (n, segments()))

s, a = bulk(docs[:400]); show('a replayed bulk gives only 409', s == 200 and {i['create']['status'] for i in a['items']} == {409})
s, c = send('POST', f'/{B}/_count', {'query': {'match_all': {}}}); show('and adds nothing', c['count'] == len(docs), c)
# The same fields without the record documents: is BM25 the same?
D = 'tsiprobe-fieldsonly'; send('DELETE', f'/{D}'); send('PUT', f'/{D}', {**mapping, 'aliases': {}})
bulk([d for d in docs if 'words' in d[1]], target=D, alias=False); send('POST', f'/{D}/_refresh')
alone = send('POST', f'/{D}/_search', words)[1]['hits']['hits']
show('record documents do not change BM25', [h['sort'] for h in alone] == [h['sort'] for h in before['hits']['hits']])
s, a = send('PUT', f'/{D}/_settings', {'index': {'number_of_replicas': 5}}); s, a = send('POST', f'/{D}/_refresh'); print('refresh with missing replicas:', a)
send('DELETE', f'/{D}')
s, a = send('PUT', '/_cluster/settings', {'persistent': {'compatibility.override_main_response_version': True}}); print('override:', s, json.dumps(a)[:200]); print(send('GET', '/')[1]['version'])
send('PUT', '/_cluster/settings', {'persistent': {'compatibility.override_main_response_version': None}})
s, a = send('PUT', f'/{B}/_block/write'); show('write block', s == 200 and a.get('shards_acknowledged'), a)
s, a = bulk([('x', {'record': 'x'})]); print('write after block:', s, json.dumps(a)[:300])
s, a = send('PUT', f'/{B}/_mapping', {'_meta': {'finished': {'records': 1}}}); show('_meta after block', s == 200, a)
print('_meta:', send('GET', f'/{B}/_mapping')[1][B]['mappings'].get('_meta'))
s, a = search({'size': 0, 'aggs': {'r': {'sum': {'field': 'records'}}, 'f': {'sum': {'field': 'fields'}}}}); print('sums:', a.get('aggregations'))
print('count:', send('POST', f'/{B}/_count', {'query': {'exists': {'field': 'vector'}}}))
s, a = send('POST', f'/{B}/_mget', {'docs': [{'_id': hashlib.sha256(b'a\0s').hexdigest()}, {'_id': 'none'}]}); print('mget:', s, json.dumps(a)[:300])
s, a = send('DELETE', f'/{B}'); show('delete a blocked index', s == 200, a)
print('search of a removed build:', send('POST', f'/{B}/_search', {})[0], '; write:', json.dumps(bulk([('x', {'record': 'x'})]))[:300], '; delete again:', send('DELETE', f'/{B}')[0])

C = 'tsiprobe-catalog'
send('DELETE', f'/{C}'); send('PUT', f'/{C}', {'mappings': {'dynamic': 'strict', 'properties': {'version': {'type': 'keyword'}, 'document': {'type': 'text', 'index': False}}}})
s, a = send('PUT', f'/{C}/_doc/catalog?op_type=create', {'version': '1', 'document': '{}'}); show('first catalog', s == 201, a)
s, b = send('PUT', f'/{C}/_doc/catalog?op_type=create', {'version': '1', 'document': '{}'}); show('second first catalog', s == 409, b)
s, g = send('GET', f'/{C}/_doc/catalog?preference=_primary&_source_includes=version'); show('get without refresh', s == 200 and g['_source'] == {'version': '1'}, g)
put = f'/{C}/_doc/catalog?if_seq_no={g["_seq_no"]}&if_primary_term={g["_primary_term"]}'
show('conditional write', send('PUT', put, {'version': '2', 'document': '{}'})[0] == 200 and send('PUT', put, {'version': '3', 'document': '{}'})[0] == 409)
send('DELETE', f'/{C}')
