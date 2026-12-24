"""What every step shares: where the files are, and a provider that reads vectors which were made before."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from terminology_semantic_index.embeddings import EmbeddingProvider

WIDTH, PARTS = int(os.environ.get('WIDTH') or 768), 20
# Another model is measured by setting these, and LONGEST for the number of tokens that it takes.
LONGEST = int(os.environ.get('LONGEST') or 512)
MODEL = os.environ.get('MODEL') or 'cambridgeltl/SapBERT-from-PubMedBERT-fulltext'
REVISION = os.environ.get('REVISION') or '090663c3ae57bf35ffe4d0d468a2a88d03051a4d'


def read_texts(folder: Path) -> list[str]:
    return json.loads((folder / 'texts.json').read_text())


def page_file(folder: Path, address: str) -> Path:
    return folder / 'pages' / (hashlib.sha256(address.encode()).hexdigest() + '.json')


def page(folder: Path, address: str, without: str = '') -> bytes:
    """An answer of the API, without the synonyms and definitions of one origin."""
    content = page_file(folder, address).read_bytes()
    if not without:
        return content
    answer = json.loads(content)
    for concept in answer['concepts']:
        for part in ('synonyms', 'definitions'):
            if part in concept:
                concept[part] = [one for one in concept[part] if one.get('source') != without]
    return json.dumps(answer).encode()


def key(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest())


def digest_of(texts: list[str]) -> str:
    return hashlib.sha256(json.dumps(texts).encode()).hexdigest()


def check(folder: Path, vectors: Path) -> str:
    """Compare all parts with their digests, and write which text has which number. Gives one digest of all vectors."""
    texts, whole = read_texts(folder), hashlib.sha256()
    for part in range(PARTS):
        about, content = json.loads((vectors / f'{part}.json').read_text()), hashlib.sha256()
        assert about['texts'] == digest_of(texts[part::PARTS]), f'part {part} belongs to other texts'
        with (vectors / f'{part}.bin').open('rb') as file:
            while chunk := file.read(1 << 24):
                content.update(chunk)
        assert about['vectors'] == content.hexdigest(), f'part {part} is damaged'
        whole.update(content.digest())
    hashes = np.array([key(text) for text in texts], np.uint64)
    order = np.argsort(hashes)
    assert (np.diff(hashes[order]) > 0).all(), 'two texts have the same key'
    np.save(vectors / 'hashes.npy', hashes[order])
    np.save(vectors / 'order.npy', order)
    return whole.hexdigest()


class Prepared(EmbeddingProvider):
    """The vectors of the parallel jobs. Each is read from its file, so 14 MB of keys are all that is in memory."""

    name = 'sentence-transformers'
    model = MODEL
    revision = REVISION

    def __init__(self, vectors: Path) -> None:
        self.hashes, self.order = np.load(vectors / 'hashes.npy'), np.load(vectors / 'order.npy')
        self.files = [(vectors / f'{part}.bin').open('rb', buffering=0) for part in range(PARTS)]

    def embed(self, texts):
        wanted = np.array([key(text) for text in texts], np.uint64)
        at = np.searchsorted(self.hashes, wanted)
        assert (self.hashes[np.minimum(at, len(self.hashes) - 1)] == wanted).all(), 'a text has no vector'
        out = np.empty((len(wanted), WIDTH), np.float32)
        for row, number in zip(out, self.order[at].tolist(), strict=True):
            file = self.files[number % PARTS]
            file.seek(number // PARTS * WIDTH * 4)
            row[:] = np.frombuffer(file.read(WIDTH * 4), np.float32)
        return out


def say(**facts: object) -> None:
    """One line of JSON, which the last step collects."""
    line = json.dumps(facts)
    print(line, flush=True)
    with Path('facts.jsonl').open('a') as file:
        file.write(line + '\n')
