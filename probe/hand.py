import pathlib,subprocess
f=pathlib.Path('src/terminology_semantic_index/decoding.py'); s=f.read_text()
def run():
    try: r=subprocess.run(['timeout','-k','2','45','uv','run','--frozen','pytest','-q','-p','no:cacheprovider','tests/test_results.py'],capture_output=True,text=True,timeout=60)
    except subprocess.TimeoutExpired: return 'TIMEOUT'
    return r.returncode,[l for l in r.stdout.splitlines() if l.startswith('FAILED')][:4],r.stdout.splitlines()[-1]
print('clean',run(),flush=True)
for a,b in [('_require_no_more_than_it_holds(value)\n        #','_require_no_more_than_it_holds(None)\n        #'),('_own_size(value), _parts(value)','_own_size(value), _parts(None)'),('parts is None and own <=','parts is None or own <='),('id(value) not in','id(None) not in'),('+= sum(map','-= sum(map'),('if isinstance(value, list | tuple) else None','if isinstance(value, list | tuple) and False else None')]:
    assert s.count(a)==1,a
    f.write_text(s.replace(a,b)); print(repr(b[:60]),run(),flush=True); f.write_text(s)
