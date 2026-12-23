"""Script sort with 64 bits, the largest dimension, many different queries. Usage: probe5.py SINGLE"""
import json, math, random, sys, urllib.error, urllib.request
S = sys.argv[1]
def send(method, path, body=None):
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(S + path, data, {'Content-Type': 'application/json'}, method=method), timeout=120) as r: return r.status, json.loads(r.read() or b'{}')
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())
def f32(x):
    import struct; return struct.unpack('<f', struct.pack('<f', x))[0]
LOOP = 'List q = params.q; double s = 0; for (int i = 0; i < v.length; ++i) { s += (double) v[i] * ((Number) q.get(i)).doubleValue(); } '
SORT = 'float[] v = (float[]) doc["vector"].get(0); ' + LOOP + 'return s;'
SCORE = 'float[] v = doc["vector"].value; ' + LOOP + 'return s >= 0 ? 1 + s : 1 / (1 - s);'
def there(s): return f32(1 + s if s >= 0 else 1 / (1 - s))
def back(x): return x - 1 if x >= 1 else 1 - 1 / x
for D, n in ((8, 2000), (16000, 20)):
    I = f'/sort-{D}'
    print(D, send('PUT', I, {'settings': {'index': {'number_of_shards': 1, 'number_of_replicas': 0, 'refresh_interval': '-1'}}, 'mappings': {'properties': {'record': {'type': 'keyword'}, 'kind': {'type': 'byte'}, 'vector': {'type': 'knn_vector', 'dimension': D}}}})[0])
    random.seed(D); vs = {}; lines = []
    for i in range(n):
        scale = 10.0 ** random.randint(-3, 2)
        v = [f32(random.gauss(0, scale)) for _ in range(D)] if i % 50 else [0.0] * D
        vs[(f'r{i // 4:05}', i % 4)] = v; lines += [json.dumps({'create': {'_id': str(i)}}), json.dumps({'record': f'r{i // 4:05}', 'kind': i % 4, 'vector': v})]
    s, a = send('POST', f'{I}/_bulk', ('\n'.join(lines) + '\n').encode()); assert s == 200 and not a['errors'], a
    send('POST', f'{I}/_refresh')
    s, a = send('POST', f'{I}/_search', {'sort': [{'_script': {'type': 'number', 'script': {'source': SORT, 'params': {'q': [1] * D}}}}]})
    print('sort with get(0):', s, json.dumps([f['reason'].get('caused_by') for f in a['error']['failed_shards']])[:300] if s != 200 else a['hits']['hits'][0]['sort'])
    bad, seen, error, example = 0, 0, 0.0, ''
    for turn in range(300 if D == 8 else 3):
        q = [f32(random.gauss(0, 1)) for _ in range(D)]
        if turn == 1: q = [0 for _ in range(D)]
        if turn == 2: q = [1] + [0.5] * (D - 1)  # JSON gives an integer, then decimals
        true = {}
        for k, v in vs.items():
            t = 0.0
            for x, y in zip(v, q): t += x * y
            true[k] = t
        query = lambda *f: {'script_score': {'query': {'bool': {'filter': [{'exists': {'field': 'vector'}}, *f]}}, 'script': {'lang': 'painless', 'source': SCORE, 'params': {'q': q}}}}
        s, a = send('POST', f'{I}/_search', {'size': 100, 'query': query(), 'sort': [{'_score': 'desc'}, 'record'], 'collapse': {'field': 'record'}, '_source': False})
        if s != 200: print('step 1', json.dumps([f['reason'].get('caused_by') for f in a['error']['failed_shards']])[:900]); break
        best = {}
        for (r, _), t in true.items(): best[r] = max(there(t), best.get(r, 0))
        want = sorted((-t, r) for r, t in best.items())[:100]
        got = [(-h['sort'][0], h['sort'][1]) for h in a['hits']['hits']]
        if [(f32(x), r) for x, r in got] != want: bad += 1; example = (got[:2], want[:2])
        s, a = send('POST', f'{I}/_search', {'size': 1000, 'query': query({'terms': {'record': [r for _, r in want]}}), 'sort': ['record', 'kind'], 'track_scores': True, '_source': False})
        for h in a['hits']['hits']:
            t = true[tuple(h['sort'])]; seen += 1
            if f32(h['_score']) != there(t): bad += 1; example = (h, t)
            error = max(error, abs(back(f32(h['_score'])) - t) / max(1, abs(t)))
            if (t == 0) != (back(f32(h['_score'])) == 0) and abs(t) > 1e-6: bad += 1; example = ('zero', h, t)
    print(D, 'queries', turn + 1, 'fields', seen, 'scores that differ from Python in any bit:', bad, example, 'largest error after the way back:', f'{error:.1e}')
print(json.dumps(send('GET', '/_nodes/stats/script?filter_path=nodes.*.script')[1]))
