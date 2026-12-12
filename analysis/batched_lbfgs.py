"""Several L2-penalized logistic regressions on one design, solved together by L-BFGS.

The verifier tuning fits 13 or more values of C on the same design matrix. Each
L-BFGS iteration needs two passes over the matrix (scores ``X w`` and the
gradient ``X' r``), and with designs of 250 to 430 MB those passes, not the
arithmetic, set the speed (about 50 to 80 ms per iteration on a Kaggle CPU).
Here every C keeps its own L-BFGS state, but the passes are made for all of
them at once as one matrix product, so the matrix is read once per iteration
instead of once per C.

The objective and stopping rules are scikit-learn's ``LogisticRegression``
with ``solver="lbfgs"`` (version 1.9): the mean binomial log-loss plus
``||w||^2 / (2 C n)``, the intercept unpenalized, a start at zero, and a fit
counted as converged when the largest gradient entry (intercept included) is
at most ``tol``, or when the objective's relative decrease is at most
``64 * eps``. L-BFGS keeps 10 correction pairs, as scipy does. The line search
finds a step meeting the strong Wolfe conditions (scipy's constants: 1e-3 and
0.9); since the scores are linear in the step, ``X w + t X p``, trying a step
costs no pass over the matrix. A fit that does not converge within
``max_iter`` iterations, or whose line search fails, is reported as ``None``.

Two correct solvers stop at different points inside the tolerance, so the
coefficients agree with scikit-learn's to about the precision the tolerance
allows, not bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MEMORY = 10
C1, C2 = 1e-3, 0.9
MAX_LINE_SEARCH = 50
FTOL = 64 * np.finfo(float).eps
REFRESH = 200  # recompute the scores exactly every so many iterations


@dataclass
class Fit:
    coef: np.ndarray  # p
    intercept: float
    n_iter: int

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        return np.asarray(features, dtype=np.float64) @ self.coef + self.intercept


def _softplus(z: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, z)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    e = np.exp(z[~positive])
    out[~positive] = e / (1.0 + e)
    return out


class _Line:
    """phi(t) and phi'(t) along one column's search direction, from cached vectors."""

    def __init__(self, z, xp, y, l2, ww, wp, pp):
        self.z, self.xp, self.y, self.l2 = z, xp, y, l2
        self.ww, self.wp, self.pp = ww, wp, pp
        self.n = len(y)

    def __call__(self, t: float) -> tuple[float, float]:
        zt = self.z + t * self.xp
        value = float(np.mean(_softplus(zt) - self.y * zt)) + 0.5 * self.l2 * (self.ww + 2 * t * self.wp + t * t * self.pp)
        slope = float(np.dot(_sigmoid(zt) - self.y, self.xp)) / self.n + self.l2 * (self.wp + t * self.pp)
        return value, slope


def _wolfe_step(line: _Line, f0: float, g0: float, t0: float) -> float | None:
    """A step meeting the strong Wolfe conditions, or ``None``.

    phi is convex in t (log-loss plus a quadratic), so phi' increases with t:
    the search expands until phi' turns non-negative or the decrease condition
    fails, then narrows the bracket by safeguarded secant steps on phi'.
    """

    if g0 >= 0:
        return None
    lo, hi = 0.0, None
    g_lo = g0
    t = t0
    for _ in range(MAX_LINE_SEARCH):
        f, g = line(t)
        if f > f0 + C1 * t * g0 or (hi is None and g >= 0 and f > f0 + C1 * t * g0):
            hi, g_hi = t, g
        elif abs(g) <= -C2 * g0:
            return t
        elif g >= 0:
            hi, g_hi = t, g
        else:
            lo, g_lo = t, g
        if hi is None:
            t = 2.0 * t
            continue
        # Secant on phi' inside the bracket, kept away from its ends.
        width = hi - lo
        if g_hi > g_lo and g_hi > 0 > g_lo:
            t = lo - g_lo * width / (g_hi - g_lo)
            t = min(max(t, lo + 0.1 * width), hi - 0.1 * width)
        else:
            t = lo + 0.5 * width
        if width <= 1e-16 * max(1.0, hi):
            return None
    return None


def fit_many(features: np.ndarray, labels: np.ndarray, cs, tol: float = 1e-6,
             max_iter: int = 20_000) -> list[Fit | None]:
    """Fit one L2 logistic regression per C on ``features`` (n x p) and 0/1 ``labels``."""

    X = np.ascontiguousarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    n, p = X.shape
    cs = [float(c) for c in cs]
    B = len(cs)
    l2 = np.array([1.0 / (c * n) for c in cs])

    W = np.zeros((p, B))
    b = np.zeros(B)
    Z = np.zeros((n, B))  # X W + b

    def value_and_gradient(Z_, W_, columns):
        R = (_sigmoid(Z_) - y[:, None]) / n
        values = np.mean(_softplus(Z_) - y[:, None] * Z_, axis=0) + 0.5 * l2[columns] * np.sum(W_ * W_, axis=0)
        grad_w = X.T @ R + W_ * l2[columns]
        grad_b = R.sum(axis=0)
        return values, grad_w, grad_b

    f, G, gb = value_and_gradient(Z, W, np.arange(B))
    S = [[] for _ in range(B)]  # per column: list of (s_w, s_b, y_w, y_b, rho)
    results: list[Fit | None] = [None] * B
    active = [j for j in range(B)]
    iterations = np.zeros(B, dtype=int)
    for j in list(active):
        if max(np.max(np.abs(G[:, j])), abs(gb[j])) <= tol:
            results[j] = Fit(W[:, j].copy(), float(b[j]), 0)
            active.remove(j)

    step = 0
    while active:
        step += 1
        cols = np.array(active)
        # Two-loop recursion per column for the search direction.
        P = np.empty((p, len(cols)))
        pb = np.empty(len(cols))
        for i, j in enumerate(cols):
            q, qb = -G[:, j].copy(), -gb[j]
            history = S[j]
            alphas = []
            for s_w, s_b, y_w, y_b, rho in reversed(history):
                a = rho * (s_w @ q + s_b * qb)
                q -= a * y_w
                qb -= a * y_b
                alphas.append(a)
            if history:
                s_w, s_b, y_w, y_b, rho = history[-1]
                gamma = (s_w @ y_w + s_b * y_b) / (y_w @ y_w + y_b * y_b)
                q *= gamma
                qb *= gamma
            for (s_w, s_b, y_w, y_b, rho), a in zip(history, reversed(alphas)):
                beta = rho * (y_w @ q + y_b * qb)
                q += (a - beta) * s_w
                qb += (a - beta) * s_b
            P[:, i], pb[i] = q, qb
        XP = X @ P + pb  # the one pass for the line search
        ts = np.empty(len(cols))
        failed = []
        for i, j in enumerate(cols):
            slope0 = G[:, j] @ P[:, i] + gb[j] * pb[i]
            first = not S[j] and iterations[j] == 0
            t0 = 1.0 / np.sqrt(P[:, i] @ P[:, i] + pb[i] ** 2) if first else 1.0
            line = _Line(Z[:, j], XP[:, i], y, l2[j], W[:, j] @ W[:, j], W[:, j] @ P[:, i], P[:, i] @ P[:, i])
            t = _wolfe_step(line, float(f[j]), float(slope0), float(t0))
            if t is None:
                failed.append(i)
                ts[i] = 0.0
            else:
                ts[i] = t
        keep = np.array([i for i in range(len(cols)) if i not in failed], dtype=int)
        for i in failed:
            active.remove(int(cols[i]))  # line search failed: reported as None
        if not len(keep):
            continue
        kc = cols[keep]
        t = ts[keep]
        W[:, kc] += P[:, keep] * t
        b[kc] += pb[keep] * t
        if step % REFRESH == 0:
            Z[:, kc] = X @ W[:, kc] + b[kc]
        else:
            Z[:, kc] += XP[:, keep] * t
        f_new, G_new, gb_new = value_and_gradient(Z[:, kc], W[:, kc], kc)  # the pass for the gradient
        for i, j in enumerate(kc):
            s_w, s_b = P[:, keep[i]] * t[i], pb[keep[i]] * t[i]
            y_w, y_b = G_new[:, i] - G[:, j], gb_new[i] - gb[j]
            sy = s_w @ y_w + s_b * y_b
            if sy > np.finfo(float).eps * (y_w @ y_w + y_b * y_b):
                S[j].append((s_w, s_b, y_w, y_b, 1.0 / sy))
                if len(S[j]) > MEMORY:
                    S[j].pop(0)
            decrease = (f[j] - f_new[i]) / max(abs(f[j]), abs(f_new[i]), 1.0)
            f[j], G[:, j], gb[j] = f_new[i], G_new[:, i], gb_new[i]
            iterations[j] += 1
            if max(np.max(np.abs(G[:, j])), abs(gb[j])) <= tol or decrease <= FTOL:
                Z[:, j] = X @ W[:, j] + b[j]  # exact scores before the result is used
                results[j] = Fit(W[:, j].copy(), float(b[j]), int(iterations[j]))
                active.remove(int(j))
            elif iterations[j] >= max_iter:
                active.remove(int(j))
    return results
