"""The first half of the main set of issue 85 on OpenSearch: every weight, compared with 0.55 for words. Prints counts only.

python probe/windowed.py FOLDER VECTORS QUESTIONS VECTORS_OF_QUESTIONS
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests', 'examples/ncit']
import build as example
import opensearch_client
from collect_release import RELEASE
from material import Prepared, check, page, say

from terminology_semantic_index.comparison import difference
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.evaluation_sets import load_questions
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.opensearch_store import OpenSearchStore
from terminology_semantic_index.sources import load_source, profile_of

folder, vectors, questions, own = map(Path, sys.argv[1:])
say(step='check', vectors=check(folder, vectors))


class Asked(Prepared):
    def __init__(self):
        super().__init__(vectors)
        held = np.load(own)
        self.questions = dict(zip(held['texts'].tolist(), held['vectors'], strict=True))

    def embed_query(self, text):
        return self.questions[text]


address = os.environ['TSI_TEST_OPENSEARCH']
store = OpenSearchStore(lambda method, path, body: opensearch_client.send(address, method, path, body), 'measured')
index = SemanticIndex(store, Asked(), ranking=Ranking(lexical_weight=0.55, vector_weight=0.45))
source = load_source(example.SOURCE)
with source.read_pages(RELEASE, lambda address: page(folder, address, '')) as records:
    build = index.build(records, [RELEASE], profile_of([source]), kind='sample').build_id
start = time.perf_counter()
report = index.compare(build, load_questions(questions))
print(round(time.perf_counter() - start), 'seconds', report['questions'], report['set'], report['ranking'], 'chosen', report['chosen'])
for one in report['rankings']:
    gain = difference(report, report, ranking=one['name'], other_ranking='index', part='chosen_on')
    print(f"{one['name']:16} MRR {one['all']['mrr_at_10']:.4f} hit@5 {one['all']['hit_at_5']:.4f}  minus 0.55: {gain['mrr_at_10']:+.4f} ({gain['low']:+.4f} to {gain['high']:+.4f})")
for other in ('vector', 'weighted-0.1'):
    gain = difference(report, report, ranking='weighted-0.3', other_ranking=other, part='chosen_on')
    print(f"weighted-0.3 minus {other}: {gain['mrr_at_10']:+.4f} ({gain['low']:+.4f} to {gain['high']:+.4f})")
