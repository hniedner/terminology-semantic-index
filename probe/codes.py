"""The raw exit codes of the tested mutants, and the names of all whose code is neither 0 nor 1."""
import collections, json, pathlib, sys
codes = {name: code for f in pathlib.Path('mutants/src').rglob('*.meta') for name, code in json.loads(f.read_text())['exit_code_by_key'].items() if code is not None}
print('CODES', dict(collections.Counter(codes.values())))
for name, code in sorted(codes.items()):
    if code not in (0, 1): print('CODE', code, name)
