"""Step 2: the vectors of one part of the texts, or of all. python measure/embed.py FOLDER PART|all OUT"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from sentence_transformers import SentenceTransformer
import torch

from material import LONGEST, MODEL, PARTS, REVISION, digest_of, read_texts, say

folder, wanted, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
every = read_texts(folder)
torch.set_num_threads(os.cpu_count() or 1)
model = SentenceTransformer(MODEL, revision=REVISION, device=os.environ.get('DEVICE') or 'cpu')
model.max_seq_length = LONGEST
out.mkdir(parents=True, exist_ok=True)
for part in range(PARTS) if wanted == 'all' else [int(wanted)]:
    texts = every[part::PARTS]
    start = time.perf_counter()
    vectors = model.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    seconds = time.perf_counter() - start
    content = np.asarray(vectors, np.float32).tobytes()
    (out / f'{part}.bin').write_bytes(content)
    (out / f'{part}.json').write_text(json.dumps({'texts': digest_of(texts), 'vectors': hashlib.sha256(content).hexdigest()}))
    say(step='embed', part=part, texts=len(texts), seconds=round(seconds), pooling=str(model[1]))
