"""The conformance suite on OpenSearch, for the first runs."""
import pytest
from opensearch_subject import opensearch_subject
from store_contract import CHECKS

@pytest.mark.parametrize('check', CHECKS)
def test_the_store_keeps_its_promise(check):
    made = opensearch_subject()
    try:
        CHECKS[check](made)
    finally:
        made.close()
