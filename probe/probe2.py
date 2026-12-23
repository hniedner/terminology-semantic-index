"""Two nodes and a full queue. Usage: probe2.py NODE1 NODE2 SMALLQUEUE"""
import concurrent.futures, json, random, sys, time, urllib.error, urllib.request

N1, N2, Q = sys.argv[1:4]
B = 'tsiprobe-' + '0' * 31 + '2'


def send(base, method, path, body=None):
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(base + path, data, {'Content-Type': 'application/json'}, method=method), timeout=120) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def js(answer): return answer[0], json.loads(answer[1] or b'{}')
def show(name, good, detail=''): print('OK  ' if good else 'FAIL', name, str(detail)[:400])


def green(): return js(send(N1, 'GET', f'/_cluster/health/{B}?wait_for_status=green&timeout=90s&wait_for_no_relocating_shards=true'))


settings = {'settings': {'index': {'number_of_shards': 1, 'number_of_replicas': 1, 'refresh_interval': '-1', 'replication.type': 'DOCUMENT'}, 'analysis': {'analyzer': {'w': {'type': 'custom', 'tokenizer': 'whitespace'}}}},
            'mappings': {'dynamic': 'strict', 'properties': {'record': {'type': 'keyword'}, 'kind': {'type': 'byte'}, 'words': {'type': 'text', 'analyzer': 'w', 'index_options': 'freqs'}, 'vector': {'type': 'knn_vector', 'dimension': 64}}}}
print(send(N1, 'PUT', f'/{B}', settings)); print('health', green()[1].get('status'))
random.seed(2); vocabulary = [f'w{i}' for i in range(200)]
docs = [{'record': f'k{r:05}\0s', 'kind': k, 'words': ' '.join(random.choice(vocabulary) for _ in range(random.randint(1, 12))), 'vector': [round(random.gauss(0, 1), 1) for _ in range(64)]} for r in range(3000) for k in range(4)]
random.shuffle(docs)
for at in range(0, len(docs), 1000):
    body = ''.join(json.dumps({'create': {'_id': f'{at + i}'}}) + '\n' + json.dumps(d) + '\n' for i, d in enumerate(docs[at:at + 1000])).encode()
    s, a = js(send(N1 if at % 2000 else N2, 'POST', f'/{B}/_bulk', body)); assert s == 200 and not a['errors'], a
    if at % 3000 == 0: print('refresh', js(send(N1, 'POST', f'/{B}/_refresh')))
send(N1, 'POST', f'/{B}/_refresh')
def queries():
    for seed in range(20):
        random.seed(seed)
        ws = random.sample(vocabulary, random.choice([1, 2, 5, 20]))
        yield {'bool': {'should': [{'term': {'words': w}} for w in ws]}}
        yield {'script_score': {'query': {'exists': {'field': 'vector'}}, 'script': {'lang': 'knn', 'source': 'knn_score', 'params': {'field': 'vector', 'query_value': [random.gauss(0, 1) for _ in range(64)], 'space_type': 'innerproduct'}}}}
def nodes(): return list(json.loads(send(N1, 'GET', '/_nodes')[1])['nodes'])
def answers(node):
    out = []
    for q in queries():
        s, a = js(send(N1, 'POST', f'/{B}/_search?preference=_only_nodes:{node}&allow_partial_search_results=false', {'size': 1000, 'track_scores': True, 'query': q, 'collapse': {'field': 'record'}, 'sort': [{'_score': 'desc'}, {'record': 'asc'}], '_source': False}))
        assert s == 200, a
        out.append([h['sort'] for h in a['hits']['hits']])
    return out
def compare(name, other=None):
    a, b = map(answers, nodes()); base = other or a
    differ = [(i, sum(x != y for x, y in zip(p, q))) for c in (a, b) for i, (p, q) in enumerate(zip(base, c)) if p != q]
    show(f'{name}: both copies give the same scores and order', not differ, differ); return base
first = compare('fresh'); print('groups', [len(x) for x in first[:6]])
for n in nodes(): print('segments', n, [(x['segment'], x['docs.count'], x['prirep']) for x in json.loads(send(N1, 'GET', f'/_cat/segments/{B}?format=json')[1])][:20]); break
print('merge', js(send(N1, 'POST', f'/{B}/_forcemerge?max_num_segments=1'))); send(N1, 'POST', f'/{B}/_refresh'); compare('merged', first)
send(N1, 'PUT', f'/{B}/_settings', {'index': {'number_of_replicas': 0}}); send(N1, 'PUT', f'/{B}/_settings', {'index': {'number_of_replicas': 1}}); print('health', green()[1].get('status')); compare('replica rebuilt', first)
send(N1, 'PUT', f'/{B}/_block/write')
wrong = 0
for i in range(200):
    a, b = random.sample([N1, N2], 2); s, x = js(send(a, 'PUT', f'/{B}/_mapping', {'_meta': {'n': i}})); assert s == 200, x
    wrong += js(send(b, 'GET', f'/{B}/_mapping'))[1][B]['mappings']['_meta']['n'] != i
show('_meta is read from the other node at once', not wrong, wrong)
C = 'tsiprobe-catalog'; send(N1, 'PUT', f'/{C}', {'settings': {'number_of_replicas': 1}}); send(N1, 'PUT', f'/{C}/_doc/c', {'v': -1}); send(N1, 'GET', f'/_cluster/health/{C}?wait_for_status=green&timeout=60s')
wrong = 0
for i in range(300):
    a, b = random.sample([N1, N2], 2); g = js(send(a, 'GET', f'/{C}/_doc/c?preference=_primary'))[1]
    s, x = js(send(a, 'PUT', f'/{C}/_doc/c?if_seq_no={g["_seq_no"]}&if_primary_term={g["_primary_term"]}', {'v': i})); assert s == 200, x
    wrong += js(send(b, 'GET', f'/{C}/_doc/c?preference=_primary'))[1]['_source']['v'] != i
show('the catalog is read from the other node at once', not wrong, wrong)
send(Q, 'PUT', '/tsiprobe-q', {'settings': {'number_of_replicas': 0}})
def one(n): return js(send(Q, 'POST', '/tsiprobe-q/_bulk', ''.join(json.dumps({'create': {'_id': f'{n}-{i}'}}) + '\n' + json.dumps({'t': 'x ' * 200}) + '\n' for i in range(500)).encode()))
with concurrent.futures.ThreadPoolExecutor(40) as pool: got = list(pool.map(one, range(200)))
print('status of bulk requests', {s: sum(1 for x, _ in got if x == s) for s, _ in got})
items = [i['create'] for s, a in got if s == 200 for i in a['items'] if i['create']['status'] == 429]
print('items refused', len(items), json.dumps(items[:1])[:600]); print('whole requests refused', json.dumps([a for s, a in got if s != 200][:1])[:600])
