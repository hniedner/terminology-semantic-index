"""usage: run.py load|time PORT ... 200,000 records, 900,000 fields, 768 dimensions; Zipf words. Times words and finish."""
import statistics, sys, time, json
from urllib.parse import quote
import numpy as np, psycopg
from terminology_semantic_index.postgres_store import PostgresStore
from terminology_semantic_index.store import *
from terminology_semantic_index.catalog import *
mode, port = sys.argv[1:]
connect = lambda: psycopg.connect(f"host=127.0.0.1 port={port} user=tsi dbname=tsi password='tsi pg:test/%only'")
store = PostgresStore(connect, 'bench'); B = '0'*31+'1'; R, V = 200_000, 60_000
rng = np.random.default_rng(7)
if mode == 'load':
    p = 1/np.arange(1, V+1); p /= p.sum(); order = rng.permutation(R); vocab = [f'w{i}' for i in range(V)]
    pool = [v.astype('<f4').tobytes() for v in rng.normal(size=(5000, 768))]
    toks = rng.choice(V, size=8_500_000, p=p).tolist(); at = 0
    store.replace_catalog('{}', None); store.create(B, Layout(attributes=('status',), dimensions=768, similarity='cosine'))
    t = time.time(); rows = []; n = 0
    for i in range(R):
        fields = []
        for pos in range(4 + i % 2):
            kind = (0, 2)[pos] if pos < 2 else 1; L = int(rng.integers(12, 40)) if kind == 2 else int(rng.integers(1, 7))
            words = tuple(vocab[k] for k in toks[at:at+L]); at += L; text = ' '.join(words)
            fields.append(FieldRow(kind=kind, text=text, words=words, name=text if kind == 0 else None, vector=pool[n % 5000])); n += 1
        rows.append(RecordRow(id=RecordId(f'C{order[i]+100000}', 'demo'), payload=json.dumps({'x': 'y'*int(rng.integers(300, 1500))}), fields=tuple(fields), attributes={'status': ('active' if i % 10 else 'retired',)}))
        if len(rows) == 2000: store.write(B, rows); rows = []
    print(port, 'written', n, round(time.time()-t), 's', flush=True)
else:
    def clock(f):
        t = time.perf_counter(); r = f(); return time.perf_counter()-t, r
    if len(sys.argv) < 3: print(port, 'finish', round(clock(lambda: store.finish(B))[0], 2), 'counts', clock(lambda: store.counts(B)), flush=True)
    many = [f'w{k}' for k in range(0, 6400, 100)]
    for name, words in {'few': ['w5000', 'w7000', 'w9000'], 'third': ['w0', 'w5000'], '64': many}.items():
        times = []; n = 0
        for _ in range(7):
            s, n = clock(lambda: sum(1 for _ in store.words(B, words, Filter()))); times.append(s)
        print(port, name, 'fields', n, 'median', round(statistics.median(times), 3), [round(x, 2) for x in times], flush=True)
