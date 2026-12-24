"""The one look at the halves that were set aside: every set with one model, for one candidate.

python measure/final.py CANDIDATE PROCESSES OUT SET=FOLDER,VECTORS,QUESTIONS,VECTORS_OF_QUESTIONS,STORE...

It uses the parts, the ranks and the interval of the package, asks each question once, and shares the questions among
processes. Printed are the ranking of the index (0.55), the candidate, both searches alone and reciprocal rank fusion.
"""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from material import Prepared
from terminology_semantic_index import comparison
from terminology_semantic_index.engine import SemanticIndex
from terminology_semantic_index.evaluation_sets import load_questions
from terminology_semantic_index.sqlite_store import SqliteStore


class Asked(Prepared):
    def __init__(self, vectors, own):
        super().__init__(Path(vectors))
        held = np.load(own)
        self.questions = dict(zip(held['texts'].tolist(), held['vectors'], strict=True))

    def embed_query(self, text):
        return self.questions[text]


def ranked(job):
    (vectors, questions, own, store), candidate, number, of = job
    index = SemanticIndex(SqliteStore(Path(store)), Asked(vectors, own))
    asked = load_questions(Path(questions))
    measured = comparison.Measured(index.store, index.get_active_manifest(), index.ranking, index.provider)
    held = index.store.read(measured.manifest.build_id, comparison.records_of(asked.judgments))
    assert all(not held.keys().isdisjoint(one.expected) for one in asked.judgments)
    linked = comparison._linked(one.expected for one in asked.judgments)
    aside = [one for one in asked.judgments if comparison._part_of(linked[one.expected[0]]) == 'set_aside']
    names = ('index', candidate, 'lexical', 'vector', 'reciprocal-rank')
    answers = measured.answers(measured.without_exact(aside[number::of]), 'set_aside', names, {})
    return {'version': asked.version, 'digest': asked.digest}, measured.described(), [comparison._plain(one) for one in answers]


if __name__ == '__main__':
    candidate, processes, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    sets = {name: rest.split(',') for name, rest in (one.split('=', 1) for one in sys.argv[4:])}
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(processes) as pool:
        found = {
            name: [pool.submit(ranked, (tuple(files[1:]), candidate, number, processes)) for number in range(processes)]
            for name, files in sets.items()
        }
        for name, parts in found.items():
            parts = [one.result() for one in parts]
            report = {**parts[0][1], 'set': parts[0][0], 'chosen': candidate, 'answers': [one for part in parts for one in part[2]]}
            (out / f'{name}.json').write_text(json.dumps(report))
            print(name, report['model']['model'], len(report['answers']), 'questions')
            for ranking in ('index', candidate, 'lexical', 'vector', 'reciprocal-rank'):
                gain = comparison.difference(report, report, ranking=ranking)
                worth = [one['ranks'][ranking] for one in report['answers']]
                mrr = sum(1 / rank for rank in worth if rank) / len(worth)
                hit = sum(rank is not None and rank <= 5 for rank in worth) / len(worth)
                print(f'  {ranking:16} MRR {mrr:.4f} hit@5 {hit:.4f}  minus index {gain["mrr_at_10"]:+.4f} ({gain["low"]:+.4f} to {gain["high"]:+.4f})', flush=True)
            gain = comparison.difference(report, report, ranking=candidate, other_ranking='vector')
            print(f'  candidate minus vector alone {gain["mrr_at_10"]:+.4f} ({gain["low"]:+.4f} to {gain["high"]:+.4f})', flush=True)
