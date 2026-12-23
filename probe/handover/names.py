"""The patterns of mutants of one part. The functions of the store are dealt out to four parts."""
import ast, pathlib, sys
module, _, part = sys.argv[1].partition('-')
tree = ast.parse(pathlib.Path(f'src/terminology_semantic_index/{module}.py').read_text())
names = []
for node in tree.body:
    if isinstance(node, ast.FunctionDef): names.append(f'x_{node.name}')
    if isinstance(node, ast.ClassDef): names += [f'xǁ{node.name}ǁ{one.name}' for one in node.body if isinstance(one, ast.FunctionDef)]
if part: names = names[int(part) - 1::{"opensearch_store": 6}.get(module, 2)]
print(*(f'terminology_semantic_index.{module}.{name}__mutmut_*' for name in names))
