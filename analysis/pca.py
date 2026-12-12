"""Training-only standardization and exact PCA for wide feature blocks.

A residual block has far more columns (368,640 for Qwen3-4B) than rows (about
1,700 solutions), so PCA is computed exactly from the n-by-n Gram matrix of
the standardized training rows instead of from a d-by-d covariance. The Gram
matrix is accumulated in float64 over column blocks, so the standardized
matrix is never held whole; the source can be a NumPy memory map.

Rules (``docs/analysis-plan.md``):

- columns are standardized with the training rows' mean and population
  standard deviation; a column whose training standard deviation is at most
  ``max(1e-6, 1e-6 * |mean|)`` counts as constant and is dropped, since
  standardizing it would only amplify rounding noise (the rehearsal found
  MiniLM dimensions with standard deviations near 1e-33);
- eigenvalues below ``max(n, d) * eps64 * lambda_max`` are treated as zero,
  which sets the numerical rank;
- each retained component is scaled to unit training variance.

No label is used, so one fit serves every PCA size, every C, and every
shuffled-label repeat in a fold.

``fold_scores`` gives the same training and validation scores as
``ExactPCA.fit`` followed by ``transform`` without ever forming the d-by-k
basis: it accumulates the validation-by-training cross product in the same
pass as the Gram matrix, so it reads the source twice instead of four times and
needs no basis memory (a 368,640 x 4,096 basis is 12 GB). ``ExactPCA`` with
``keep_components=False`` likewise folds weights back onto raw columns in one
streaming pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

COLUMN_BLOCK = 16_384
ABSOLUTE_VARIANCE_FLOOR = 1e-6
RELATIVE_VARIANCE_FLOOR = 1e-6


def varying(mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Columns whose spread is real rather than rounding noise."""

    return std > np.maximum(ABSOLUTE_VARIANCE_FLOOR, RELATIVE_VARIANCE_FLOOR * np.abs(mean))


def _blocks(width: int, size: int = COLUMN_BLOCK):
    for start in range(0, width, size):
        yield slice(start, min(start + size, width))


def _column_stats(source: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = source.shape[1]
    mean = np.empty(d, dtype=np.float64)
    scale = np.empty(d, dtype=np.float64)
    for cols in _blocks(d):
        block = np.asarray(source[rows, cols], dtype=np.float64)
        mean[cols] = block.mean(axis=0)
        scale[cols] = block.std(axis=0)
    kept = varying(mean, scale)
    return mean, np.where(kept, scale, 1.0), kept


def _standardized(block: np.ndarray, mean, scale, kept) -> np.ndarray:
    block = (np.asarray(block, dtype=np.float64) - mean) / scale
    block[:, ~kept] = 0.0
    return block


def _eigen(gram: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray, int]:
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    tolerance = max(gram.shape[0], d) * np.finfo(np.float64).eps * max(values[0], 0.0)
    return values, vectors, int(np.sum(values > tolerance))


def fold_scores(source: np.ndarray, train: np.ndarray, validation: np.ndarray,
                max_components: int | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Unit-variance scores of the training and validation rows on the leading
    components of the training rows, and the training rows' numerical rank.

    Equal to ``ExactPCA(k).fit(source, train)`` then ``transform(source,
    validation)``: a validation row's score on component j is
    ``x_v . v_j / std_j`` with ``v_j = X_t' u_j / sqrt(lambda_j)`` and
    ``std_j = sqrt(lambda_j / n)``, which is ``(X_v X_t') u_j sqrt(n) / lambda_j``.
    ``max_components=None`` keeps every component up to the rank.
    """

    train, validation = np.asarray(train), np.asarray(validation)
    n, d = len(train), source.shape[1]
    mean, scale, kept = _column_stats(source, train)
    both = np.concatenate([train, validation])
    gram = np.zeros((n, n), dtype=np.float64)
    cross = np.zeros((len(validation), n), dtype=np.float64)
    for cols in _blocks(d):
        block = _standardized(source[both, cols], mean[cols], scale[cols], kept[cols])
        block_train, block_validation = block[:n], block[n:]
        gram += block_train @ block_train.T
        cross += block_validation @ block_train.T
    values, vectors, rank = _eigen(gram, d)
    k = rank if max_components is None else min(max_components, rank)
    vectors_k = vectors[:, :k]
    return vectors_k * np.sqrt(n), (cross @ vectors_k) * (np.sqrt(n) / values[:k]), rank


def fold_scores_torch(source: np.ndarray, train: np.ndarray, validation: np.ndarray,
                      max_components: int | None = None, device=None) -> tuple[np.ndarray, np.ndarray, int]:
    """``fold_scores`` with the Gram and cross products on a GPU in float64.

    The column statistics, and so the choice of dropped columns, are computed on
    the CPU exactly as in ``fold_scores``; the eigendecomposition also runs on
    the CPU. Results equal ``fold_scores`` up to floating-point rounding.
    """

    import torch

    train, validation = np.asarray(train), np.asarray(validation)
    n, d = len(train), source.shape[1]
    mean, scale, kept = _column_stats(source, train)
    both = np.concatenate([train, validation])
    gram = torch.zeros((n, n), dtype=torch.float64, device=device)
    cross = torch.zeros((len(validation), n), dtype=torch.float64, device=device)
    for cols in _blocks(d):
        block = torch.as_tensor(np.ascontiguousarray(source[both, cols]), device=device).to(torch.float64)
        block = (block - torch.as_tensor(mean[cols], device=device)) / torch.as_tensor(scale[cols], device=device)
        block[:, torch.as_tensor(~kept[cols], device=device)] = 0.0
        block_train, block_validation = block[:n], block[n:]
        gram += block_train @ block_train.T
        cross += block_validation @ block_train.T
    gram_np, cross_np = gram.cpu().numpy(), cross.cpu().numpy()
    values, vectors, rank = _eigen(gram_np, d)
    k = rank if max_components is None else min(max_components, rank)
    vectors_k = vectors[:, :k]
    return vectors_k * np.sqrt(n), (cross_np @ vectors_k) * (np.sqrt(n) / values[:k]), rank


@dataclass
class ExactPCA:
    """Standardize, then project onto the leading principal components.

    With ``keep_components=False`` the d-by-k basis is not stored; ``raw_weights``
    then streams over the training rows of the source passed to ``fit``, and
    ``transform`` is unavailable.
    """

    max_components: int
    keep_components: bool = True
    mean: np.ndarray = field(init=False)
    scale: np.ndarray = field(init=False)
    kept: np.ndarray = field(init=False)
    components: np.ndarray = field(init=False)  # d x k, unit-length columns (zeros on dropped columns)
    component_std: np.ndarray = field(init=False)  # training standard deviation of each component score
    eigenvalues: np.ndarray = field(init=False)
    rank: int = field(init=False)
    train_scores: np.ndarray = field(init=False)  # n x k, unit training variance

    def fit(self, source: np.ndarray, rows: np.ndarray) -> "ExactPCA":
        rows = np.asarray(rows)
        n, d = len(rows), source.shape[1]
        mean, safe, kept = _column_stats(source, rows)
        gram = np.zeros((n, n), dtype=np.float64)
        for cols in _blocks(d):
            block = _standardized(source[rows, cols], mean[cols], safe[cols], kept[cols])
            gram += block @ block.T
        values, vectors, rank = _eigen(gram, d)
        k = min(self.max_components, rank)
        values_k, vectors_k = values[:k], vectors[:, :k]
        root = np.sqrt(values_k)
        self.mean, self.scale, self.kept = mean, safe, kept
        if self.keep_components:
            components = np.zeros((d, k), dtype=np.float64)
            for cols in _blocks(d):
                block = _standardized(source[rows, cols], mean[cols], safe[cols], kept[cols])
                components[cols] = block.T @ (vectors_k / root)
            self.components = components
        else:
            self._source, self._rows, self._coefficients = source, rows, vectors_k / root
        self.eigenvalues = values
        self.rank = rank
        self.component_std = root / np.sqrt(n)
        # Training scores are U * sqrt(lambda); divided by their std that is U * sqrt(n).
        self.train_scores = vectors_k * np.sqrt(n)
        return self

    def transform(self, source: np.ndarray, rows: np.ndarray, k: int | None = None) -> np.ndarray:
        """Unit-variance component scores of ``rows`` for the leading ``k`` components."""

        k = self.components.shape[1] if k is None else k
        rows = np.asarray(rows)
        scores = np.zeros((len(rows), k), dtype=np.float64)
        for cols in _blocks(source.shape[1]):
            block = (np.asarray(source[rows, cols], dtype=np.float64) - self.mean[cols]) / self.scale[cols]
            block[:, ~self.kept[cols]] = 0.0
            scores += block @ self.components[cols, :k]
        return scores / self.component_std[:k]

    def raw_weights(self, weights: np.ndarray) -> np.ndarray:
        """Fold weights on the leading components back onto raw coordinates.

        Returns ``a`` with ``transform(x)[:k] @ weights == (x - self.mean) @ a``.
        The mean stays separate so scoring never subtracts two huge numbers.
        """

        k = len(weights)
        if self.keep_components:
            per_column = self.components[:, :k] @ (weights / self.component_std[:k])
        else:
            # components[:, :k] = X_t' coefficients[:, :k], streamed over column blocks.
            loading = self._coefficients[:, :k] @ (weights / self.component_std[:k])
            per_column = np.zeros(len(self.mean), dtype=np.float64)
            for cols in _blocks(len(self.mean)):
                block = _standardized(self._source[self._rows, cols], self.mean[cols], self.scale[cols],
                                      self.kept[cols])
                per_column[cols] = block.T @ loading
        return np.where(self.kept, per_column / self.scale, 0.0)


@dataclass
class Standardizer:
    """Column standardization for the narrow control block; zero-variance columns dropped."""

    mean: np.ndarray = field(init=False)
    scale: np.ndarray = field(init=False)
    kept: np.ndarray = field(init=False)

    def fit(self, values: np.ndarray) -> "Standardizer":
        values = np.asarray(values, dtype=np.float64)
        self.mean = values.mean(axis=0)
        std = values.std(axis=0)
        self.kept = varying(self.mean, std)
        self.scale = np.where(self.kept, std, 1.0)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        values = (np.asarray(values, dtype=np.float64) - self.mean) / self.scale
        return values[:, self.kept]

    def raw_weights(self, weights: np.ndarray) -> np.ndarray:
        """Weights ``a`` with ``transform(x) @ weights == (x - self.mean) @ a``."""

        full = np.zeros(len(self.kept), dtype=np.float64)
        full[self.kept] = weights / self.scale[self.kept]
        return full
