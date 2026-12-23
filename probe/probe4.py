"""Is a scalar loop in Painless stable from the first query on, and how fast is it? Usage: probe4.py SINGLE"""
import array, base64, json, random, sys, time, urllib.error, urllib.request
S = sys.argv[1]
def send(method, path, body=None):
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(S + path, data, {'Content-Type': 'application/json'}, method=method), timeout=120) as r: return r.status, json.loads(r.read() or b'{}')
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())
N, D = 40000, 768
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
typed = {'source': f'float[] v = doc["vector"].value; List q = params.q; double s = 0; for (int i = 0; i < v.length; ++i) {{ s += (double) v[i] * (double) q.get(i); }} {back}', 'params': {'q': q}}
print('segments', len(send('GET', '/loop/_segments')[1]['indices']['loop']['shards']['0'][0]['segments']), 'cpus', send('GET', '/_nodes/os?filter_path=nodes.*.os.allocated_processors')[1])
for name, script in {'nothing': {'source': '1.0'}, 'read only': {'source': 'doc["vector"].value.length'}, 'knn_score': knn, 'loop typed': typed}.items():
    for mode in ('none', 'all'):
        send('PUT', '/loop/_settings', {'index.search.concurrent_segment_search.mode': mode}); times = []
        for i in range(12):
            s, a = send('POST', '/loop/_search?request_cache=false', {'size': 10, 'sort': [{'_score': 'desc'}, 'r'], 'collapse': {'field': 'r'}, '_source': False, 'query': {'script_score': {'query': {'exists': {'field': 'vector'}}, 'script': script}}})
            if s != 200: print(name, json.dumps(a)[:500]); break
            times.append(a['took'])
        else: print(f'{name:10} {mode:5} {sorted(times)[6]} ms, {sorted(times)[6] * 1000 / N:.2f} us for a vector', times[:4])
