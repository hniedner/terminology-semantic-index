"""Public entry points and serialization fields with consumers outside Vulture's scan.

Each external MCP reference is to the pinned source 50b1bdca. These names are
read by Vulture, not executed. Remove an entry when its consumer moves in.
"""

# pyright: reportUndefinedVariable=false, reportUnusedExpression=false

HashingEmbeddingProvider  # MCP container_entry.py:63 derives the default hashing model name.
public_message  # MCP invocation.py:142 projects a storage error without its local path.
get_active_manifest  # MCP index_adapter.py:118 reads the serving snapshot.
verify_active  # MCP container_entry.py:89 checks readiness without embedding.
list_builds  # MCP handlers.py:433 serializes the operator build inventory.
evaluation_inputs  # MCP evaluation.py:146 reads candidate judgments.
record_evaluation  # MCP evaluation.py:170 commits the candidate evaluation report.
activate  # MCP tests/test_evaluation_gate.py:93 exercises the portable activation API.
rebuild  # MCP handlers.py:440 runs the index-rebuild operator.
upsert_concepts  # MCP handlers.py:407 builds and activates the combined sample.
get_concept_snapshot  # MCP index_adapter.py:125 reads a concept and its snapshot together.
search  # MCP evaluation.py:69 evaluates the active snapshot.
search_build  # MCP evaluation.py:71 evaluates an inactive candidate.
source_vocabulary  # MCP index_adapter.py:67 reads Concept.to_stored(), including this field.
retrieved_at  # MCP index_adapter.py:67 reads Concept.to_stored(), including this field.
built_at  # MCP index_adapter.py:41 projects the manifest timestamp.
evaluation_score  # MCP handlers.py:433 reads IndexManifest.to_dict(), including this field.
rank  # MCP index_adapter.py:164 projects the ranked hit.
matched_on  # MCP index_adapter.py:165 projects the winning field.
score_components  # MCP index_adapter.py:166 projects lexical and vector scores.
_StoredConcept  # Concept.from_json uses this type via a quoted cast at the SQLite boundary.
_StoredManifest  # IndexManifest.from_payload uses this type via a quoted cast at the SQLite boundary.
