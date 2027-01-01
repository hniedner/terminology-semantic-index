"""Caller-supplied embedding contract and deterministic provider for offline use."""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod
from collections.abc import Iterable
from collections.abc import Sequence
import hashlib
import math
from typing import Literal
from typing import override

from .errors import IndexCompatibilityError

type Similarity = Literal['cosine', 'dot']

SIMILARITIES: tuple[Similarity, ...] = ('cosine', 'dot')


_NOT_ONE = 'Embedding provider returned an unexpected query vector count'


class EmbeddingProvider(ABC):
    """The caller's model. A build stores this identity, and searches and evaluations must match it.

    ``name`` is the kind of provider and ``model`` the public name of the model, never the place it was loaded from.
    ``revision`` stands for everything else that changes a vector: the weights and how they are used, such as pooling,
    normalisation, maximum length, precision, or a prefix or instruction for records or queries. It is None when it is
    not known. ``similarity`` is how two vectors of the model are compared. The index changes no vector: a model that
    needs vectors of the length 1 for ``dot`` has to give such vectors. ``longest_input`` is what the model takes of a
    text at most, in words such as ``512 tokens``, for the report of ``shortened``.
    """

    name: str
    model: str
    revision: str | None = None
    similarity: Similarity = 'cosine'
    longest_input: str | None = None

    @abstractmethod
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        """Return one vector per text, in order and all of one length, for however many texts are passed."""

    def embed_query(self, text: str) -> Sequence[float]:
        """Return the vector of one search query. Override it for a model that treats queries unlike records."""
        vectors = self.embed([text])
        try:
            number, found = len(vectors), iter(vectors)
        except TypeError as error:  # a provider can break its type
            raise IndexCompatibilityError(_NOT_ONE) from error
        if number != 1:
            raise IndexCompatibilityError(_NOT_ONE)
        return next(found)  # apart, because an error of the provider in here is not ours

    def shortened(self, texts: Sequence[str]) -> Sequence[bool] | None:  # noqa: ARG002  # pyright: ignore[reportUnusedParameter] - for those who override it
        """For each text whether the model takes only a part of it, or None if that is not known, as by default.

        A build asks with exactly the texts that it embeds, in the same order, and counts the answers in its manifest.
        """
        return None


class HashingEmbeddingProvider(EmbeddingProvider):
    # Names the algorithm of `_embed_one`; change it whenever those vectors change.
    revision: str | None = 'hashing-v1'

    def __init__(self, dimensions: int = 128) -> None:
        if dimensions < 1:
            raise ValueError('Hashing embedding dimensions must be at least 1')
        self.name: str = 'hashing'
        self.model: str = f'hashing-{dimensions}'
        self.dimensions: int = dimensions

    @override
    def embed(self, texts: Iterable[str]) -> Sequence[Sequence[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode('utf-8')).digest()
            idx = int.from_bytes(digest[:4], 'big') % self.dimensions
            sign = -1.0 if digest[4] % 2 else 1.0
            vector[idx] += sign
        return _unit_vector(vector)


def _unit_vector(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector
