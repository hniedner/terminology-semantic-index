import sys
G = {'plain': ['sqlite_store.x__condition', 'sqlite_store.x\u01c1SqliteStore\u01c1create', 'raw_records.x\u01c1Layout\u01c1_key'],
 'postgres': ['postgres_store.x\u01c1PostgresStore\u01c1replace_catalog'],
 'opensearch': ['opensearch_store.x__record', 'opensearch_search.x__products', 'opensearch_compact.x__copies', 'opensearch_requests.x\u01c1Requests\u01c1_is_refused_for_now', 'opensearch_store.x__hits', 'opensearch_store.x__place', 'opensearch_store.x\u01c1OpenSearchStore\u01c1_server']}
print(*(f'terminology_semantic_index.{n}__mutmut_*' for n in G[sys.argv[1]][int(sys.argv[2]) - 1::int(sys.argv[3])]))
