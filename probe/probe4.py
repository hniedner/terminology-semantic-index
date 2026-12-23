"""Is a scalar loop in Painless stable from the first query on, and how fast is it? Usage: probe4.py SINGLE"""
import array, base64, json, random, sys, time, urllib.error, urllib.request
S = sys.argv[1]
def send(method, path, body=None):
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(S + path, data, {'Content-Type': 'application/json'}, method=method), timeout=120) as r: return r.status, json.loads(r.read() or b'{}')
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())
N, D = 20000, 768
print(send('PUT', '/loop', {'settings': {'index': {'number_of_shards': 1, 'number_of_replicas': 0, 'refresh_interval': '-1'}}, 'mappings': {'_source': {'enabled': False}, 'properties': {'r': {'type': 'integer'}, 'vector': {'type': 'knn_vector', 'dimension': D}}}})[0])
random.seed(4); pool = [f'{random.gauss(0, .036):.7f}' for _ in range(200000)]
for at in range(0, N, 500):
    lines = []
    for i in range(at, at + 500):
        o = random.randrange(len(pool) - D); lines += [json.dumps({'create': {'_id': str(i)}}), f'{{"r":{i},"vector":[{",".join(pool[o:o + D])}]}}']
    s, a = send('POST', '/loop/_bulk', ('\n'.join(lines) + '\n').encode()); assert s == 200 and not a['errors'], a
send('POST', '/loop/_refresh')
q = [random.gauss(0, .036) for _ in range(D)]
knn = {'lang': 'knn', 'source': 'knn_score', 'params': {'field': 'vector', 'query_value': q, 'space_type': 'innerproduct'}}
back = 'return s >= 0 ? s + 1 : 1 / (1 - s);'
loops = {
    'knn_score': knn,
    'loop over list': {'source': f'def v = doc["vector"].value; List q = params.q; double s = 0; for (int i = 0; i < v.length; i++) {{ s += (double) v[i] * (double) q.get(i); }} {back}', 'params': {'q': q}},
    'loop typed': {'source': f'float[] v = doc["vector"].value; List q = params.q; double s = 0; for (int i = 0; i < v.length; ++i) {{ s += (double) v[i] * (double) q.get(i); }} {back}', 'params': {'q': q}},
}
for name, script in loops.items():
    times, last, changes = [], None, []
    for i in range(25):
        begun = time.time()
        s, a = send('POST', '/loop/_search', {'size': 10000, 'track_scores': True, 'sort': ['r'], '_source': False, 'query': {'script_score': {'query': {'match_all': {}}, 'script': script}}})
        if s != 200: print(name, json.dumps(a)[:700]); break
        now = [h['_score'] for h in a['hits']['hits']]; times.append(a['took'])
        if last and now != last: changes.append((i, sum(x != y for x, y in zip(now, last)), max(abs(x - y) for x, y in zip(now, last))))
        last = now
    print(name, 'ms', times, 'changes', changes)
