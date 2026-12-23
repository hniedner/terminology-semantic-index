"""Step 2: the vectors of one part of the texts. python measure/embed.py FOLDER PART OUT"""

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

from material import MODEL, PARTS, REVISION, digest_of, read_texts, say

folder, part, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
texts = read_texts(folder)[part::PARTS]
torch.set_num_threads(os.cpu_count() or 1)
model = SentenceTransformer(MODEL, revision=REVISION, device='cpu')
model.max_seq_length = 512
start = time.perf_counter()
vectors = model.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
seconds = time.perf_counter() - start
content = np.asarray(vectors, np.float32).tobytes()
out.mkdir(parents=True, exist_ok=True)
(out / f'{part}.bin').write_bytes(content)
(out / f'{part}.json').write_text(json.dumps({'texts': digest_of(texts), 'vectors': hashlib.sha256(content).hexdigest()}))
say(step='embed', part=part, texts=len(texts), seconds=round(seconds), pooling=str(model[1]))
