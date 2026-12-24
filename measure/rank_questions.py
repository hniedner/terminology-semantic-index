"""Step 5 of issue 85: compare the rankings with a file of questions, on this computer only.

python measure/rank_questions.py embed QUESTIONS VECTORS_OF_QUESTIONS          needs sentence-transformers
python measure/rank_questions.py build FOLDER VECTORS
python measure/rank_questions.py compare FOLDER VECTORS QUESTIONS VECTORS_OF_QUESTIONS REPORT [LEXICAL_WEIGHT] [final]

WITHOUT=NCI-GLOSS leaves the texts of that origin out of the build. A report holds codes and ranks but no text of a
question; it is printed without them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import numpy as np

step = sys.argv[1]
if step == 'embed':
    from material import LONGEST, MODEL, REVISION
    from sentence_transformers import SentenceTransformer

    texts = sorted({one['query'] for one in json.loads(Path(sys.argv[2]).read_text())['queries']})
    model = SentenceTransformer(MODEL, revision=REVISION)
    model.max_seq_length = LONGEST
    np.savez(sys.argv[3], texts=np.array(texts), vectors=model.encode(texts, batch_size=64, normalize_embeddings=True))
    print(len(texts), 'questions embedded')
    sys.exit()

sys.path[:0] = ['tests', 'examples/ncit']
import build as example
from collect_release import RELEASE
from material import Prepared, check, page, say

from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.evaluation_sets import load_questions
from terminology_semantic_index.fusion import Ranking
from terminology_semantic_index.sources import load_source, profile_of
from terminology_semantic_index.sqlite_store import SqliteStore

folder, vectors = Path(sys.argv[2]), Path(sys.argv[3])
questions, own, report = (Path(one) for one in sys.argv[4:7]) if step == 'compare' else (None, None, None)
rest = sys.argv[7:]
final = 'final' in rest
weights = [float(one) for one in rest if one != 'final']


class Asked(Prepared):
    """The questions have vectors of their own."""

    def __init__(self) -> None:
        super().__init__(vectors)
        if own is None:
            return
        held = np.load(own)
        self.questions = dict(zip(held['texts'].tolist(), held['vectors'], strict=True))

    def embed_query(self, text):
        return self.questions[text]


without = os.environ.get('WITHOUT', '')
name = '-'.join(one for one in ('measured', os.environ.get('SHORT', ''), without) if one)
path = Path(os.environ.get('STORES', '.')) / f'{name}.sqlite3'
if not (vectors / 'hashes.npy').exists():
    say(step='check', vectors=check(folder, vectors))
provider = Asked()
index = SemanticIndex(SqliteStore(path), provider)
if not path.exists():
    source = load_source(example.SOURCE)
    with source.read_pages(RELEASE, lambda address: page(folder, address, without)) as records:
        index.activate(index.build(records, [RELEASE], profile_of([source]), kind='sample').build_id)
if step == 'build':
    sys.exit()
if weights:
    index = SemanticIndex(SqliteStore(path), provider, ranking=Ranking(weights[0], round(1 - weights[0], 2)))
start = time.perf_counter()
build_id = index.get_active_manifest().build_id
found = index.compare(build_id, load_questions(questions), final=final)
report.write_text(json.dumps(found))
print(round(time.perf_counter() - start), 'seconds')
