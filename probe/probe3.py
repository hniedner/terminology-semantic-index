"""Why vector scores differ on 3.x, and why a blocked index has no shard on 2.19. Usage: probe3.py SINGLE NODE1 NODE2"""
import json, random, sys, time, urllib.error, urllib.request
S, N1, N2 = sys.argv[1:4]
def send(base, method, path, body=None):
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(base + path, data, {'Content-Type': 'application/json'}, method=method), timeout=120) as r: a = r.status, r.read()
    except urllib.error.HTTPError as e: a = e.code, e.read()
    try: return a[0], json.loads(a[1] or b'{}')
    except ValueError: return a[0], a[1].decode()
def make(base, name, replicas, n=4000, dim=64, digits=None):
    print(send(base, 'PUT', f'/{name}', {'settings': {'index': {'number_of_shards': 1, 'number_of_replicas': replicas, 'refresh_interval': '-1', 'replication.type': 'DOCUMENT'}}, 'mappings': {'properties': {'r': {'type': 'keyword'}, 'vector': {'type': 'knn_vector', 'dimension': dim}}}})[0], end=' ')
    random.seed(4); vs = {}
    for at in range(0, n, 500):
        lines = []
        for i in range(at, at + 500):
            v = [random.gauss(0, 1) for _ in range(dim)]; h = sum(x * x for x in v) ** .5; vs[f'{i:06}'] = v = [x / h for x in v]
            lines += [json.dumps({'create': {'_id': str(i)}}), json.dumps({'r': f'{i:06}', 'vector': v})]
        s, a = send(base, 'POST', f'/{name}/_bulk', ('\n'.join(lines) + '\n').encode()); assert s == 200 and not a['errors']
        if at % 1500 == 0: send(base, 'POST', f'/{name}/_refresh')
    send(base, 'POST', f'/{name}/_refresh'); return vs
def scores(base, name, q, preference='x', source=None):
    script = source or {'lang': 'knn', 'source': 'knn_score', 'params': {'field': 'vector', 'query_value': q, 'space_type': 'innerproduct'}}
    s, a = send(base, 'POST', f'/{name}/_search?preference={preference}', {'size': 4000, 'track_scores': True, 'sort': ['r'], '_source': False, 'query': {'script_score': {'query': {'match_all': {}}, 'script': script}}})
    assert s == 200, a
    return {h['sort'][0]: h['_score'] for h in a['hits']['hits']}
def differ(a, b):
    d = [abs(a[k] - b[k]) for k in a if a[k] != b[k]]
    return f'{len(d)} of {len(a)} differ, most {max(d, default=0):.2e}'
# 1. the blocked index
for how in ('api', 'setting'):
    make(S, f'blk-{how}', 0, 500)
    print('\n--', how, send(S, 'PUT', f'/blk-{how}/_block/write') if how == 'api' else send(S, 'PUT', f'/blk-{how}/_settings', {'index.blocks.write': True}))
    begun = time.time()
    for _ in range(40):
        s, a = send(S, 'POST', f'/blk-{how}/_count', {}); print(f'{time.time() - begun:.2f}s', s, a.get('count'), end='; ')
        if s == 200: break
        time.sleep(.5)
    print(send(S, 'GET', f'/_cat/shards/blk-{how}?format=json&h=state,unassigned.reason,unassigned.details'))
    print('meta', send(S, 'PUT', f'/blk-{how}/_mapping', {'_meta': {'a': 1}})[0], 'count', send(S, 'POST', f'/blk-{how}/_count', {})[0])
    if s != 200: print(json.dumps(send(S, 'GET', '/_cluster/allocation/explain', {'index': f'blk-{how}', 'shard': 0, 'primary': True}))[:1500])
s, a = send(S, 'PUT', '/_cluster/settings', {'persistent': {'compatibility.override_main_response_version': None}}); print('setting reset', s, 'count', send(S, 'POST', '/blk-api/_count', {})[0])
# 2. the scores
for dim in (64, 768):
    vs = make(N1, f'vec-{dim}', 1, dim=dim); print(send(N1, 'GET', f'/_cluster/health/vec-{dim}?wait_for_status=green&timeout=60s')[1].get('status'))
    nodes = list(send(N1, 'GET', '/_nodes')[1]['nodes'])
    random.seed(9); q = [random.gauss(0, 1) for _ in range(dim)]; h = sum(x * x for x in q) ** .5; q = [x / h for x in q]
    back = lambda x: x - 1 if x >= 1 else 1 - 1 / x
    first = {n: scores(N1, f'vec-{dim}', q, f'_only_nodes:{n}') for n in nodes}
    print(dim, 'between copies, first query:', differ(*first.values()))
    exact = {k: sum(x * y for x, y in zip(q, v)) for k, v in vs.items()}
    print(dim, 'error against 64 bits:', f'{max(abs(back(first[nodes[0]][k]) - exact[k]) for k in exact):.2e}')
    for n in nodes:
        last, seen = first[n], []
        for i in range(60):
            now = scores(N1, f'vec-{dim}', q, f'_only_nodes:{n}')
            if now != last: seen.append((i, differ(last, now))); last = now
        print(dim, n[:4], 'changes over 60 repetitions:', seen)
        first[n] = last
    print(dim, 'between copies, warm:', differ(*first.values()))
    send(N1, 'POST', f'/vec-{dim}/_forcemerge?max_num_segments=1'); send(N1, 'POST', f'/vec-{dim}/_refresh')
    merged = {n: scores(N1, f'vec-{dim}', q, f'_only_nodes:{n}') for n in nodes}
    print(dim, 'after merge between copies:', differ(*merged.values()), '; against before:', differ(merged[nodes[0]], first[nodes[0]]))
    s, a = send(N1, 'POST', f'/vec-{dim}/_search', {'size': 1, 'query': {'script_score': {'query': {'match_all': {}}, 'script': {'source': 'cosineSimilarity(params.q, doc["vector"]) + 1.0', 'params': {'q': q}}}}}); print('painless cosineSimilarity', s, json.dumps(a)[:300] if s != 200 else '')
print(send(N1, 'GET', '/_nodes/jvm?filter_path=nodes.*.jvm.version,nodes.*.jvm.using_compressed_ordinary_object_pointers,nodes.*.jvm.input_arguments')[1])
print(send(N1, 'GET', '/_cluster/settings?include_defaults=true&flat_settings=true&filter_path=defaults.knn*,defaults.search.concurrent*')[1])
