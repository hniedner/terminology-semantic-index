"""Public entry points and fields whose callers are outside of the package.

These names are read by Vulture, not executed. Remove an entry when the package calls it itself.
"""

# pyright: reportUndefinedVariable=false, reportUnusedExpression=false

from __future__ import annotations

HashingEmbeddingProvider
public_message
get_active_manifest
verify_active
list_builds
rebuild
upsert_records
get_record_snapshot
rank
matched_on
evaluate
evaluation_binding
discard_build
admitted
pending
search_page
search_build
words_searched
modes
evidence
to_dict
from_dict
read_lines
latest_release
read_pages
load_source
profile_of
__suppress_context__  # read by the traceback module
writelines  # of standard error in tsi, for the functions of the operator
