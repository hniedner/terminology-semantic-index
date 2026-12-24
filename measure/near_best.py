"""Which weights are as good as the best one on the first half? python measure/near_best.py REPORT...

For each ranking the best weight minus this one, in MRR@10, with the interval of `difference`.
"""

import json
from pathlib import Path
import sys

from terminology_semantic_index.comparison import difference

shared = None
for path in sys.argv[1:]:
    report = json.loads(Path(path).read_text())
    scores = {one['name']: one['all']['mrr_at_10'] for one in report['rankings']}
    weights = [name for name in scores if name.startswith('weighted-')]
    best = max(weights, key=scores.get)
    print(report['model']['model'], '| best', best)
    near = set()
    for name in scores:
        found = difference(report, report, ranking=best, other_ranking=name, part='chosen_on')
        print(f'  {name:16} {scores[name]:.4f}  best is better by {found["mrr_at_10"]:.4f} ({found["low"]:.4f} to {found["high"]:.4f})')
        if name in weights and found['low'] <= 0 <= found['high']:
            near.add(name)
    print('  as good as the best:', *sorted(near))
    shared = near if shared is None else shared & near
print('as good as the best with every model:', *sorted(shared))
