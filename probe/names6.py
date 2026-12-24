"""The patterns of the mutants of one part: python names.py GROUP PART PARTS. The functions of a group are dealt out."""
import ast, pathlib, sys
group, part, parts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
names = []
for path in sorted(pathlib.Path('src/terminology_semantic_index').glob('*.py')):
    if (path.stem.partition('_')[0] if path.stem.startswith(('opensearch_', 'postgres_')) else 'plain') != group:
        continue
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef):
            names.append(f'{path.stem}.x_{node.name}')
        if isinstance(node, ast.ClassDef):
            names += [f'{path.stem}.xǁ{node.name}ǁ{one.name}' for one in node.body if isinstance(one, ast.FunctionDef)]
CHANGED = {  # since the full run; the OpenSearch store runs whole
    'plain': ['embeddings.xǁEmbeddingProviderǁembed_query', 'engine.xǁSemanticIndexǁverify_active', 'searching.xǁQueryǁ__post_init__',
              'searching.x__require_page', 'searching.x__is_whole', 'vectors.x_vector_bytes', 'vectors.x__list_bytes', 'vectors.x__array_bytes', 'vectors.x_width_of'],
    'postgres': ['postgres_store.xǁPostgresStoreǁembedded', 'postgres_connection.x_is_unknown_name', 'postgres_store.xǁPostgresStoreǁcreate', 'postgres_store.xǁPostgresStoreǁwrite', 'postgres_store.xǁPostgresStoreǁcandidates'],
}
import os
if os.environ.get('CHANGED') and group in CHANGED:
    assert set(CHANGED[group]) <= set(names), set(CHANGED[group]) - set(names)
    names = CHANGED[group]
print(*(f'terminology_semantic_index.{name}__mutmut_*' for name in names[part - 1 :: parts]))
