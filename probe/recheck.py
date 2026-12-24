"""Applies survivors by hand to a copy of src and runs tests: does a real change of the source get noticed?

recheck.py CHECKOUT ALL_OUT PATTERN PROCESSES TEST...    PATTERN is a regular expression on the name of the mutant
all.out has whole lines cut at 230 characters; a change that cannot be placed exactly once is reported as unplaced.
"""
import ast, re, shutil, subprocess, sys, tempfile, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
checkout, survivors, pattern, processes, tests = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:]
SRC = checkout / 'src/terminology_semantic_index'
def function(name):
    module, _, name = name.rpartition('.')
    base = name.split('__mutmut_')[0]
    cls, fn = base[2:].split('ǁ') if base.startswith('xǁ') else (None, base[2:])
    return module, cls, fn
def places(module, cls, fn):
    for path in SRC.glob(f'{module or "*"}.py'):
        for node in ast.parse(path.read_text()).body:
            if cls is None and isinstance(node, ast.FunctionDef) and node.name == fn: yield path, node
            if isinstance(node, ast.ClassDef) and node.name == cls:
                yield from ((path, one) for one in node.body if isinstance(one, ast.FunctionDef) and one.name == fn)
def changed(name, body):
    """Each hunk replaces its removed lines by the added ones."""
    found = []
    for path, node in places(*function(name)):
        lines = path.read_text().split('\n'); part = lines[node.lineno - 1:node.end_lineno]; ok = True
        for start, hunk in re.findall(r'^@@ -(\d+).*\n((?:[-+].*\n?)*)', body, re.M):
            old = [l[1:] for l in hunk.splitlines() if l.startswith('-')]; new = [l[1:] for l in hunk.splitlines() if l.startswith('+')]
            if not old: continue
            pad = lambda ls: [l.rstrip() for l in ls]
            at = [i for i in range(len(part)) if [x.strip() for x in part[i:i+len(old)]] == [x.strip() for x in old]]
            if not at: ok = False; break
            # The diff begins with up to 3 lines of context, which the lists leave out.
            i = min(at, key=lambda one: abs(one - (int(start) - 1 + 3))); shift = (len(part[i]) - len(part[i].lstrip())) - (len(old[0]) - len(old[0].lstrip()))
            part[i:i+len(old)] = [' ' * max(shift, 0) + l for l in new]
        if ok: found.append((path, '\n'.join(lines[:node.lineno - 1] + part + lines[node.end_lineno:])))
    return found[0] if len(found) == 1 else None
def run(job):
    name, body = job
    placed = changed(name, body)
    if placed is None: return name, 'UNPLACED'
    path, text = placed
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as folder:
        shutil.copytree(checkout / 'src', Path(folder) / 'src', ignore=shutil.ignore_patterns('__pycache__'))
        (Path(folder) / 'src/terminology_semantic_index' / path.name).write_text(text)
        env = dict(os.environ, PYTHONPATH=f'{folder}/src', PYTHONDONTWRITEBYTECODE='1')
        try: done = subprocess.run([str(checkout / '.venv/bin/python'), '-m', 'pytest', '-q', '-x', '-p', 'no:cacheprovider', *tests], cwd=checkout, env=env, capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired: return name, 'killed (timeout)'
    return name, {0: 'SURVIVED', 1: 'killed', 2: 'killed (no import)', 4: 'killed (no import)'}.get(done.returncode, f'exit {done.returncode} ' + done.stdout[-200:])
jobs = [(n, b) for n, b in re.findall(r'^@@ ((?:\w+\.)?x\S+)\n((?:(?:@@ -|[-+]).*\n?)*)', Path(survivors).read_text(), re.M) if re.search(pattern, n)]
count = {}
with ThreadPoolExecutor(processes) as pool:
    for name, state in pool.map(run, jobs):
        count[state[:8]] = count.get(state[:8], 0) + 1
        print(state, name, flush=True)
print(count)
