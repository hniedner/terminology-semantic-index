"""The changes that mutmut 3.10.0 would make in decorated functions, which it skips. Each is made in the real file.

decorated.py list | decorated.py run GROUP PART PARTS      GROUP: plain, postgres or opensearch
"""
import difflib, os, pathlib, subprocess, sys, time
import libcst as cst
from mutmut.mutation import file_mutation as fm

skip = fm.MutationVisitor._skip_node_and_children


def never(self, node):
    if isinstance(node, cst.FunctionDef) and node.decorators and node.name.value not in fm.NEVER_MUTATE_FUNCTION_NAMES:
        return False
    return skip(self, node)


fm.MutationVisitor._skip_node_and_children = never
SRC = pathlib.Path('src/terminology_semantic_index')
TESTS = {
    'hand': ['tests/test_index_postgres.py', 'tests/test_postgres_statements.py', 'tests/test_postgres_store.py'],
    'postgres': ['tests/test_postgres_statements.py', 'tests/test_postgres_store.py', 'tests/test_index_postgres.py', 'tests/test_postgres_pools.py', 'tests/test_store_contract.py'],
    'opensearch': ['tests/test_opensearch_requests.py', 'tests/test_opensearch_store.py', 'tests/test_index_opensearch.py', 'tests/test_opensearch_clients.py'],
}


def group_of(path):
    return path.stem.partition('_')[0] if path.stem.startswith(('opensearch_', 'postgres_')) else 'plain'


def mutants():
    for path in sorted(SRC.glob('*.py')):
        code = path.read_text()
        module, found, _, _ = fm.create_mutations(str(path), code)
        counts = {}
        for one in found:
            outer = one.contained_by_top_level_function
            if not isinstance(outer, cst.FunctionDef) or not outer.decorators:
                continue
            kinds = [d.decorator.value for d in outer.decorators if isinstance(d.decorator, cst.Name)]
            if kinds in (['staticmethod'], ['classmethod']):
                continue
            changed = module.deep_replace(one.original_node, one.mutated_node).code
            if changed == code:
                continue
            name = f'{path.stem}.{outer.name.value}@{one.source_span.start_line if one.source_span else 0}'
            counts[name] = counts.get(name, 0) + 1
            yield group_of(path), path, f'{name}#{counts[name]}', code, changed


HAND = [('postgres_connection.py', "{'42704', '42883'}", "{'42883'}"), ('postgres_connection.py', "{'42704', '42883'}", "{'42704'}"),
        ('postgres_store.py', 'with self._comparing(), self._transaction(WRITE, build_id) as run:', 'with self._transaction(WRITE, build_id) as run:'),
        ('postgres_store.py', '            with self._comparing():\n                self._write(build_id, rows)', '            self._write(build_id, rows)'),
        ('postgres_store.py', 'with self._comparing(), self._read(build_id) as run:', 'with self._read(build_id) as run:'),
        ('postgres_store.py', '                with suppress(IndexStorageError), self._transaction(READ) as run:', '                with self._transaction(READ) as run:')]


def by_hand():
    for number, (name, old, new) in enumerate(HAND, 1):
        path = SRC / name; code = path.read_text(); assert code.count(old) == 1, (name, old, code.count(old))
        yield 'hand', path, f'by hand {number}', code, code.replace(old, new)


def diff(code, changed):
    return [l for l in difflib.unified_diff(code.split('\n'), changed.split('\n'), n=0, lineterm='') if l[:1] in '+-' and l[:3] not in ('+++', '---')]


if sys.argv[1] == 'list':
    every = list(mutants()); print(len(every), {g: sum(e[0] == g for e in every) for g in ('plain', 'postgres', 'opensearch')})
    for group, _, name, code, changed in every: print(group, name, ' | '.join(diff(code, changed))[:200])
else:
    group, part, parts = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    plain = [str(p) for p in sorted(pathlib.Path('tests').glob('test_*.py')) if not p.stem.startswith(('test_opensearch', 'test_postgres', 'test_index_postgres', 'test_index_opensearch', 'test_release', 'test_neutrality', 'test_docs', 'test_package'))]
    # What a store of a server shows without one comes last. A plain function is also asked by the stores on servers.
    tests = TESTS.get(group, plain + TESTS['postgres'][:1] + TESTS['opensearch'][:1])
    command = [sys.executable, '-m', 'pytest', '-q', '-x', '-p', 'no:cacheprovider', '-p', 'no:rerunfailures', '--deselect=tests/test_sqlite_turns.py::test_searches_at_once_take_about_as_long_as_one_after_the_other', *(f'--deselect={one}::test_services_go_on_after_the_server_was_restarted_while_they_searched' for one in ('tests/test_postgres_pools.py', 'tests/test_opensearch_clients.py')), *tests]
    start = time.time(); clean = subprocess.run(command, capture_output=True, text=True)
    print('CLEAN', clean.returncode, clean.stdout.strip().split('\n')[-1], round(time.time() - start), 's', flush=True); assert clean.returncode == 0
    mine = [m for m in (by_hand() if group == 'hand' else mutants()) if m[0] == group and any(one in m[2] for one in os.environ.get('ONLY', '').split(','))][part - 1::parts]; assert mine
    for _, path, name, code, changed in mine:
        path.write_text(changed)
        try:
            ran = subprocess.run(command, capture_output=True, text=True, timeout=900); result = {0: 'SURVIVED', 1: 'killed'}.get(ran.returncode, f'exit {ran.returncode}')
        except subprocess.TimeoutExpired: result = 'timeout'
        finally: path.write_text(code)
        print('RESULT', result, name, ' | '.join(diff(code, changed))[:300] if result != 'killed' else '', flush=True)
