# Copyright (c) 2026 Beestream Ltd
# SPDX-License-Identifier: Apache-2.0
"""Sub-PCA and MatrixProfile in PyTorch with the algorithms of the TornadoVM detectors (anomaly_gpu).

The TSB-AD GPU detectors in detectors.py build the window matrix on the host and use GEMMs: the Sub-PCA
covariance as X^T X and the matrix profile as Z Z^T, block by block. The TornadoVM detectors use different
algorithms, and these are the same algorithms in PyTorch, so that the two paths can be compared on the
implementation alone:

* Sub-PCA: column statistics and the Gram matrix of the window matrix from the Hankel recurrence
  G[a][b] = G[a-1][b-1] - x[a-1] x[b-1] + x[a-1+N] x[b-1+N] (O(N m) instead of O(N m^2)), the same eigen
  decomposition, and the score of each window computed on the device from the series without materialising
  the window matrix on the host.
* MatrixProfile: the SCAMP diagonal recurrence, cov(i, i+d) = cov(i-1, i-1+d) + df[i] dg[i+d] + df[i+d] dg[i],
  evaluated a block of diagonals at a time with a float64 cumulative sum, and the best match of every row
  refined in float64 as the TSB-AD detector does.

Both return the same scores as the TSB-AD detectors of the same name.
"""
import math

import numpy as np
import torch


_ROWS = 1 << 15


def _pad(scores, window, n):
    """The padding of the TornadoVM detectors (and of TSB-AD's CPU ones)."""
    if len(scores) >= n:
        return scores
    front = window // 2
    idx = np.clip(np.arange(n) - front, 0, len(scores) - 1)
    return scores[idx]


class SubPCAHankel:
    """TSB-AD's Sub-PCA (all components, weighted by explained variance) with the TornadoVM algorithm."""

    def __init__(self, slidingWindow=100, device="cuda"):
        self.m = slidingWindow
        self.device = device

    def fit(self, X, y=None):
        x = np.asarray(X, dtype=np.float64).ravel()
        n, m = len(x), self.m
        N = n - m + 1
        dev = self.device
        shift = x.mean()
        xd = torch.as_tensor(x - shift, device=dev, dtype=torch.float64)

        # column means and standard deviations of the window matrix, from cumulative sums
        cs = torch.cat([torch.zeros(1, device=dev, dtype=torch.float64), torch.cumsum(xd, 0)])
        cs2 = torch.cat([torch.zeros(1, device=dev, dtype=torch.float64), torch.cumsum(xd * xd, 0)])
        b = torch.arange(m, device=dev)
        cmu = (cs[b + N] - cs[b]) / N
        csd = torch.sqrt(torch.clamp((cs2[b + N] - cs2[b]) / N - cmu * cmu, min=0))
        # first row of the Gram matrix: m dot products of length N, then the Hankel recurrence
        g0 = torch.stack([torch.dot(xd[:N], xd[k:k + N]) for k in range(m)])
        g0 = g0.cpu().numpy()
        xh = xd.cpu().numpy()
        cmu, csd = cmu.cpu().numpy(), csd.cpu().numpy()
        G = np.empty((m, m))
        G[0] = g0
        for a in range(1, m):
            G[a, a:] = G[a - 1, a - 1:m - 1] - xh[a - 1] * xh[a - 1:m - 1] + xh[a - 1 + N] * xh[a - 1 + N:m - 1 + N]
        G = np.triu(G) + np.triu(G, 1).T

        keep = np.flatnonzero(csd > 0)
        C = (G[np.ix_(keep, keep)] - N * np.outer(cmu[keep], cmu[keep])) / np.outer(csd[keep], csd[keep]) / (N - 1)
        evals, evecs = np.linalg.eigh(C)
        evals, evecs = evals[::-1].copy(), evecs[:, ::-1]
        evals[evals < 0] = 0
        total = evals.sum()
        V = np.zeros((m, m))
        inv_w = np.zeros(m)
        for c in range(len(keep)):
            e = evecs[:, c]
            sgn = -1.0 if e[np.argmax(np.abs(e))] < 0 else 1.0
            V[c, keep] = sgn * e
            inv_w[c] = total / evals[c] if evals[c] > 0 else 0.0
        col_inv = np.where(csd > 0, 1.0 / np.where(csd > 0, csd, 1.0), 0.0)

        # scores on the device, the windows taken as views of the series
        x32 = xd.float()
        mu = torch.as_tensor(cmu, device=dev, dtype=torch.float32)
        ci = torch.as_tensor(col_inv, device=dev, dtype=torch.float32)
        Vt = torch.as_tensor(V, device=dev, dtype=torch.float32).T
        w = torch.as_tensor(inv_w, device=dev, dtype=torch.float32)
        win = x32.unfold(0, m, 1)
        out = torch.empty(N, device=dev, dtype=torch.float32)
        for s in range(0, N, _ROWS):
            z = (win[s:s + _ROWS] - mu) * ci
            nrm = (z * z).sum(dim=1, keepdim=True)
            out[s:s + len(z)] = torch.sqrt(torch.clamp(nrm + 1.0 - 2.0 * (z @ Vt), min=0)) @ w
        self.decision_scores_ = _pad(out.double().cpu().numpy(), m, n)
        return self


class MatrixProfileScamp:
    """TSB-AD's MatrixProfile (stumpy.stump self-join, exclusion zone ceil(m / 4)) with the SCAMP diagonal
    recurrence of the TornadoVM detector instead of blocks of Z Z^T. The best match of every row is refined
    in float64 and constant windows are handled as in the TSB-AD detector (detectors.MatrixProfile)."""

    DIAGONALS = 64

    def __init__(self, window, device="cuda"):
        self.window = window
        self.device = device

    def _best_matches(self, x, m, N):
        """Index of the most correlated non-trivial match of every window (-1 if there is none)."""
        dev = self.device
        xd = torch.as_tensor(x - x.mean(), device=dev, dtype=torch.float64)
        cs = torch.cat([torch.zeros(1, device=dev, dtype=torch.float64), torch.cumsum(xd, 0)])
        i = torch.arange(N, device=dev)
        mu = (cs[i + m] - cs[i]) / m
        win = xd.unfold(0, m, 1)
        cen = win - mu[:, None]
        q = (cen * cen).sum(dim=1)
        inv = torch.where(q > 0, 1 / torch.sqrt(torch.where(q > 0, q, torch.ones_like(q))), torch.zeros_like(q))
        cov_first = cen @ cen[0]  # covariance of window 0 with every window: the start of every diagonal
        df = torch.zeros(N, device=dev, dtype=torch.float64)
        dg = torch.zeros(N, device=dev, dtype=torch.float64)
        df[1:] = (xd[m:m + N - 1] - xd[:N - 1]) / 2
        dg[1:] = (xd[m:m + N - 1] - mu[1:]) + (xd[:N - 1] - mu[:N - 1])
        best = torch.full((N,), -2.0, device=dev, dtype=torch.float64)
        arg = torch.full((N,), -1, device=dev, dtype=torch.int64)
        excl = int(math.ceil(m / 4))
        p = torch.arange(N, device=dev)
        for d0 in range(excl + 1, N, self.DIAGONALS):
            d = torch.arange(d0, min(d0 + self.DIAGONALS, N), device=dev)
            L = N - d0
            r = torch.arange(L, device=dev)
            valid = r[None, :] < (N - d)[:, None]
            j = torch.clamp(r[None, :] + d[:, None], max=N - 1)
            inc = torch.where(valid, df[r][None, :] * dg[j] + df[j] * dg[r][None, :], torch.zeros((), device=dev, dtype=torch.float64))
            inc[:, 0] = 0
            c = (cov_first[d][:, None] + torch.cumsum(inc, dim=1)) * inv[r][None, :] * inv[j]
            c = torch.where(valid, c, torch.full((), -2.0, device=dev, dtype=torch.float64))
            # row r against column r + d
            v, k = c.max(dim=0)
            upd = v > best[:L]
            best[:L] = torch.where(upd, v, best[:L])
            arg[:L] = torch.where(upd, r + d[k], arg[:L])
            # row p against column p - d: element (k, p - d_k) of the block
            rr = p[None, :] - d[:, None]
            ok = (rr >= 0) & (rr < L) & (rr < (N - d)[:, None])
            g = torch.gather(c, 1, torch.clamp(rr, 0, L - 1))
            g = torch.where(ok, g, torch.full((), -2.0, device=dev, dtype=torch.float64))
            v, k = g.max(dim=0)
            upd = v > best
            best = torch.where(upd, v, best)
            arg = torch.where(upd, p - d[k], arg)
        return arg.cpu().numpy()

    def fit(self, X, y=None):
        x = np.asarray(X, dtype=np.float64).ravel()
        m = self.window
        S = np.lib.stride_tricks.sliding_window_view(x, m)
        N = S.shape[0]
        arg = self._best_matches(x, m, N)
        mu = S.mean(axis=1)
        const = S.max(axis=1) == S.min(axis=1)
        excl = int(math.ceil(m / 4))
        cum = np.concatenate([[0], np.cumsum(const)])
        lo = np.clip(np.arange(N) - excl, 0, N)
        hi = np.clip(np.arange(N) + excl + 1, 0, N)
        const_far = (cum[-1] - (cum[hi] - cum[lo])) > 0
        best = np.zeros(N)
        for s in range(0, N, 1 << 15):
            i = np.arange(s, min(s + (1 << 15), N))
            j = np.maximum(arg[i], 0)
            ci = S[i] - mu[i, None]
            cj = S[j] - mu[j, None]
            num = (ci * cj).sum(axis=1)
            den = np.sqrt((ci * ci).sum(axis=1) * (cj * cj).sum(axis=1))
            with np.errstate(divide="ignore", invalid="ignore"):
                best[i] = np.where((den > 0) & (arg[i] >= 0), num / den, 0.0)
        prof = np.sqrt(np.clip(2 * m * (1 - best), 0, None))
        prof = np.where(const_far, np.minimum(prof, np.sqrt(m)), prof)
        prof = np.where(const & const_far, 0.0, prof)
        res = np.full(len(x), prof.min())
        res[m // 2:-m // 2 + 1] = prof
        self.decision_scores_ = res
        return self


class MatrixProfileStumpyGpu:
    """TSB-AD's MatrixProfile with stumpy's own GPU implementation (stumpy.gpu_stump, numba CUDA kernels) in place
    of its CPU stumpy.stump: the same self-join, exclusion zone and padding of the profile to one score per
    point."""

    def __init__(self, window):
        self.window = window

    def fit(self, X, y=None):
        import stumpy

        x = np.asarray(X, dtype=np.float64).ravel()
        m = self.window
        prof = np.asarray(stumpy.gpu_stump(x, m)[:, 0], dtype=np.float64)
        res = np.full(len(x), prof.min())
        res[m // 2:-m // 2 + 1] = prof
        self.decision_scores_ = res
        return self


class MatrixProfilePyscamp:
    """TSB-AD's MatrixProfile with SCAMP's own CUDA kernels (pyscamp.selfjoin): the same self-join and the same
    padding of the profile to one score per point."""

    def __init__(self, window, precision="double"):
        self.window = window
        self.precision = precision

    def fit(self, X, y=None):
        import pyscamp

        x = np.asarray(X, dtype=np.float64).ravel()
        m = self.window
        prof = np.asarray(pyscamp.selfjoin(x, m, gpus=[0], precision=self.precision)[0], dtype=np.float64)
        res = np.full(len(x), prof.min())
        res[m // 2:-m // 2 + 1] = prof
        self.decision_scores_ = res
        return self
