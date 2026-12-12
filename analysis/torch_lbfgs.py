"""The L-BFGS logistic fit of ``analysis.batched_lbfgs`` on a GPU, one C at a time, in float64.

On Kaggle's T4, one fit iteration (the two passes over a 5,375 x 5,890 design)
takes about 2.2 ms on the GPU against about 53 ms on a Kaggle CPU core, because
the fits are limited by memory speed. Batching C
values does not help on a T4 (its float64 arithmetic is slow), so each C is
fitted on its own, with the design kept on the GPU across all C values.

The objective, start, line search, memory, and stopping rules are those of
``analysis.batched_lbfgs`` (scikit-learn's lbfgs objective and tolerances), so
a fit here follows the same path as there up to floating-point rounding.
"""

from __future__ import annotations

import numpy as np
import torch

from analysis.batched_lbfgs import C1, C2, FTOL, MAX_LINE_SEARCH, MEMORY, Fit


def _wolfe_step(line, f0: float, g0: float, t0: float) -> float | None:
    if g0 >= 0:
        return None
    lo, hi, g_lo, g_hi = 0.0, None, g0, None
    t = t0
    for _ in range(MAX_LINE_SEARCH):
        f, g = line(t)
        if f > f0 + C1 * t * g0:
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
        width = hi - lo
        if g_hi > g_lo and g_hi > 0 > g_lo:
            t = lo - g_lo * width / (g_hi - g_lo)
            t = min(max(t, lo + 0.1 * width), hi - 0.1 * width)
        else:
            t = lo + 0.5 * width
        if width <= 1e-16 * max(1.0, hi):
            return None
    return None


def fit_one(X: torch.Tensor, y: torch.Tensor, c: float, tol: float = 1e-6, max_iter: int = 20_000) -> Fit | None:
    """One L2 logistic regression on a float64 design ``X`` (n x p) and 0/1 ``y``, both on one device."""

    n, p = X.shape
    l2 = 1.0 / (c * n)
    zero = torch.zeros((), dtype=X.dtype, device=X.device)
    w = torch.zeros(p, dtype=X.dtype, device=X.device)
    b = zero.clone()
    z = torch.zeros(n, dtype=X.dtype, device=X.device)

    def value_and_gradient(z_, w_):
        r = (torch.sigmoid(z_) - y) / n
        value = torch.mean(torch.logaddexp(zero, z_) - y * z_) + 0.5 * l2 * (w_ @ w_)
        return value, X.T @ r + l2 * w_, r.sum()

    f_t, g, gb = value_and_gradient(z, w)
    f = float(f_t)
    history = []
    if max(float(g.abs().max()), abs(float(gb))) <= tol:
        return Fit(w.cpu().numpy(), float(b), 0)
    for iteration in range(1, max_iter + 1):
        q, qb = -g, -gb
        alphas = []
        for s_w, s_b, y_w, y_b, rho in reversed(history):
            a = rho * (s_w @ q + s_b * qb)
            q = q - a * y_w
            qb = qb - a * y_b
            alphas.append(a)
        if history:
            s_w, s_b, y_w, y_b, rho = history[-1]
            gamma = (s_w @ y_w + s_b * y_b) / (y_w @ y_w + y_b * y_b)
            q, qb = q * gamma, qb * gamma
        for (s_w, s_b, y_w, y_b, rho), a in zip(history, reversed(alphas)):
            beta = rho * (y_w @ q + y_b * qb)
            q = q + (a - beta) * s_w
            qb = qb + (a - beta) * s_b
        xp = X @ q + qb
        ww, wp, pp, slope0 = (float(v) for v in torch.stack([w @ w, w @ q, q @ q, g @ q + gb * qb]).tolist())
        t0 = 1.0 / float(torch.sqrt(pp + qb * qb)) if not history and iteration == 1 else 1.0

        def line(t):
            zt = z + t * xp
            value = torch.mean(torch.logaddexp(zero, zt) - y * zt)
            slope = torch.dot(torch.sigmoid(zt) - y, xp) / n
            value, slope = torch.stack([value, slope]).tolist()
            return value + 0.5 * l2 * (ww + 2 * t * wp + t * t * pp), slope + l2 * (wp + t * pp)

        t = _wolfe_step(line, f, slope0, t0)
        if t is None:
            return None
        s_w, s_b = q * t, qb * t
        w = w + s_w
        b = b + s_b
        z = z + t * xp if iteration % 200 else X @ w + b
        f_new_t, g_new, gb_new = value_and_gradient(z, w)
        y_w, y_b = g_new - g, gb_new - gb
        f_new, gmax, sy, yy = torch.stack([f_new_t, torch.maximum(g_new.abs().max(), gb_new.abs()),
                                           s_w @ y_w + s_b * y_b, y_w @ y_w + y_b * y_b]).tolist()
        if sy > np.finfo(float).eps * yy:
            history.append((s_w, s_b, y_w, y_b, 1.0 / sy))
            if len(history) > MEMORY:
                history.pop(0)
        decrease = (f - f_new) / max(abs(f), abs(f_new), 1.0)
        f, g, gb = f_new, g_new, gb_new
        if gmax <= tol or decrease <= FTOL:
            return Fit(w.cpu().numpy(), float(b), iteration)
    return None


def devices() -> list[torch.device]:
    return [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())] or [torch.device("cpu")]


def fit_grid(design_train: np.ndarray, labels: np.ndarray, design_validation: np.ndarray, cs, device,
             tol: float = 1e-6, max_iter: int = 20_000) -> list[np.ndarray | None]:
    """Validation scores for each C (``None`` where the fit fails), the design kept on ``device``."""

    X = torch.as_tensor(np.asarray(design_train, dtype=np.float64), device=device)
    y = torch.as_tensor(np.asarray(labels, dtype=np.float64), device=device)
    V = torch.as_tensor(np.asarray(design_validation, dtype=np.float64), device=device)
    out = []
    for c in cs:
        fit = fit_one(X, y, float(c), tol, max_iter)
        if fit is None:
            out.append(None)
        else:
            coef = torch.as_tensor(fit.coef, device=device)
            out.append((V @ coef + fit.intercept).cpu().numpy())
    return out
