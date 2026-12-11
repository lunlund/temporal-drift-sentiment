"""Build an embedding matrix for a vocabulary from pretrained word vectors (GloVe).

Words found in GloVe get their pretrained vector; the rest get small random
vectors; <PAD> stays all zeros. The download (~128 MB) is cached by gensim in
~/gensim-data after the first run.
"""

import numpy as np
import torch

from src import config
from src.dataset import PAD_IDX

_vectors = None  # loaded once per process


def load_vectors():
    global _vectors
    if _vectors is None:
        import gensim.downloader as api

        print(f"Loading pretrained vectors: {config.PRETRAINED_EMBEDDING} ...")
        _vectors = api.load(config.PRETRAINED_EMBEDDING)
        if _vectors.vector_size != config.EMBED_DIM:
            raise ValueError(
                f"{config.PRETRAINED_EMBEDDING} has {_vectors.vector_size} dims, "
                f"but config.EMBED_DIM is {config.EMBED_DIM}."
            )
    return _vectors


def build_embedding_matrix(vocab):
    """Return a [len(vocab), EMBED_DIM] float tensor aligned with vocab ids."""
    vectors = load_vectors()
    rng = np.random.default_rng(config.SEED)

    matrix = rng.normal(0.0, 0.1, size=(len(vocab), config.EMBED_DIM)).astype(np.float32)
    found = 0
    for word, idx in vocab.items():
        if word in vectors.key_to_index:
            matrix[idx] = vectors[word]
            found += 1
    matrix[PAD_IDX] = 0.0

    print(f"Pretrained vectors found for {found}/{len(vocab)} words "
          f"({100 * found / len(vocab):.1f}%)")
    return torch.from_numpy(matrix)
