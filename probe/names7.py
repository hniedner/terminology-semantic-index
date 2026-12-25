"""The patterns of the mutants of one part of the functions in changed.json: python names7.py GROUP PART PARTS."""
import json, pathlib, sys
group, part, parts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
names = json.loads((pathlib.Path(__file__).parent / 'changed.json').read_text())['mutmut'][group]
print(*(f'terminology_semantic_index.{name}__mutmut_*' for name in sorted(names)[part - 1 :: parts]))
