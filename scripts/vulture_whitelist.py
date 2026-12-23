"""Public entry points and serialization fields with consumers outside Vulture's scan.

Each external MCP reference is to the pinned source 50b1bdca. These names are
read by Vulture, not executed. Remove an entry when its consumer moves in.
"""

# pyright: reportUndefinedVariable=false, reportUnusedExpression=false

from __future__ import annotations

HashingEmbeddingProvider  # MCP container_entry.py:63 derives the default hashing model name.
public_message  # MCP invocation.py:142 projects a storage error without its local path.
get_active_manifest  # MCP index_adapter.py:118 reads the serving snapshot.
verify_active  # MCP container_entry.py:89 checks readiness without embedding.
list_builds  # MCP handlers.py:433 serializes the operator build inventory.
activate  # MCP tests/test_evaluation_gate.py:93 exercises the portable activation API.
rebuild  # MCP handlers.py:440 runs the index-rebuild operator.
upsert_records  # Replaces upsert_concepts, with which MCP handlers.py:407 builds and activates the combined sample.
get_record_snapshot  # Replaces get_concept_snapshot, with which MCP index_adapter.py:125 reads a concept.
to_record  # MCP needs it to pass a concept to the index; tests/test_ncit.py exercises it outside this scan.
from_record  # MCP needs it to read a concept from a hit; tests/test_ncit.py exercises it outside this scan.
search  # MCP container/smoke_assets.py:38 runs the unpaged search in the image smoke check.
preferred_name  # MCP index_adapter.py:67 reads Concept.to_stored(), including this field.
source_vocabulary  # MCP index_adapter.py:67 reads Concept.to_stored(), including this field.
retrieved_at  # MCP index_adapter.py:67 reads Concept.to_stored(), including this field.
built_at  # MCP index_adapter.py:41 projects the manifest timestamp.
evaluation_score  # MCP handlers.py:433 reads IndexManifest.to_dict(), including this field.
rank  # MCP index_adapter.py:164 projects the ranked hit.
matched_on  # MCP index_adapter.py:165 projects the winning field.
score_components  # MCP index_adapter.py:166 projects lexical and vector scores.
_StoredConcept  # Concept.from_record uses this type via a quoted cast.
_StoredManifest  # IndexManifest.from_payload uses this type via a quoted cast at the SQLite boundary.
index_path  # MCP reads IndexManifest.to_dict(), including this field; the engine names the opened file instead.
CatalogConflictError  # The store interface is implemented and called by the next pull requests of issue 42.
BuildGoneError
split_words
attributes
similarity
searched
Store
any_of
none_of
id
window
location
candidates
condition
layout
scan
finish
lease
is_abandoned
catalog_version
read_catalog
replace_catalog
removable
record_report  # The catalog steps up to decode are called by the engine of 1.0.0, which issue 42 adds next.
complete_and_activate
rollback
discard
remove
choose
decode
