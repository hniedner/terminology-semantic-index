"""Step 4: what each store finds of the first 10 and 100 of SQLite, which compares every vector. python compare.py FOLDER"""

from __future__ import annotations

import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
for other in sorted(folder.rglob('*-*.json')):
    store, mode = other.stem.split('-')
    exact = next(folder.rglob(f'sqlite-{mode}.json'), None)
    if store == 'sqlite' or exact is None:
        continue
    truth = {(key, query): hits for key, query, hits in json.loads(exact.read_text())}
    for key in dict.fromkeys(key for key, _ in truth):
        rows = [(truth[k, q], hits) for k, q, hits in json.loads(other.read_text()) if k == key]
        line = {'store': store, 'mode': mode, 'filter': key, 'searches': len(rows)}
        for first in (10, 100):
            wanted = [({code for code, _ in one[:first]}, {code for code, _ in two[:first]}) for one, two in rows]
            lost = [len(one - two) for one, two in wanted]
            line |= {f'lost_of_{first}': sum(lost), f'of_{first}': sum(len(one) for one, _ in wanted),
                     f'searches_with_loss_{first}': sum(n > 0 for n in lost), f'worst_{first}': max(lost)}
        line['same_order_of_10'] = sum([c for c, _ in one[:10]] == [c for c, _ in two[:10]] for one, two in rows)
        line['largest_score_difference'] = max(
            (abs(dict(map(tuple, one))[code] - score) for one, two in rows for code, score in two if code in dict(map(tuple, one))), default=0)
        print(json.dumps(line))
