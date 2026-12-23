r"""
verify_jacobi_stability.py
==============================
Standalone verification script for Table 11 (Part A):
  - Synthetic O(8) perturbation & 5-start Jacobi multi-start stability sweep with
    exact Student-t 95% CIs, Delta_perm finite-sample margin, and oracle gates.
  - Dependencies: numpy, scipy only (no network downloads).

Usage:
  python3 -W error verify_jacobi_stability.py --selftest
  python3 verify_jacobi_stability.py --dir <DATA_DIR>
"""

import argparse
import io
import os
import platform
import re
import sys
import time
import zipfile
import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta as beta_dist
from scipy.stats import t as t_dist


# ==============================================================================
# 1. Core Statistics, Student-t & Exact Clopper-Pearson CIs
# ==============================================================================

def student_t_ci95_half(vals) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    if n <= 1:
        return 0.0
    t_crit = float(t_dist.ppf(0.975, df=n - 1))
    return t_crit * float(np.std(arr, ddof=1)) / np.sqrt(n)


def clopper_pearson_95(k: int, n: int):
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return 100.0 * lo, 100.0 * hi


def col_standardize_fit_apply(X_cal: np.ndarray, X_eval: np.ndarray):
    mu = np.mean(X_cal, axis=0, keepdims=True)
    sd = np.std(X_cal, axis=0, keepdims=True)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (X_cal - mu) / sd, (X_eval - mu) / sd


def whiten_fit_apply(X_cal: np.ndarray, X_eval: np.ndarray):
    mu = np.mean(X_cal, axis=0, keepdims=True)
    Xc = X_cal - mu
    Xe = X_eval - mu
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0])
    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1]
    evals = np.maximum(evals[idx], 1e-10)
    evecs = evecs[:, idx]
    W = evecs @ np.diag(1.0 / np.sqrt(evals))
    return Xc @ W, Xe @ W


def pca_top_d(X: np.ndarray, d: int) -> np.ndarray:
    Xc = X - np.mean(X, axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :d] * S[:d][None, :]


def top1_retrieval_acc(X_B_eval: np.ndarray, X_k_eval: np.ndarray) -> float:
    nb = np.linalg.norm(X_B_eval, axis=1, keepdims=True)
    nk = np.linalg.norm(X_k_eval, axis=1, keepdims=True)
    Ub = X_B_eval / np.maximum(nb, 1e-12)
    Uk = X_k_eval / np.maximum(nk, 1e-12)
    sim = Ub @ Uk.T
    return 100.0 * float(np.mean(np.argmax(sim, axis=1) == np.arange(sim.shape[0])))


def sym_polar(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def procrustes_diagnostics(X_B: np.ndarray, X_k: np.ndarray):
    M = X_k.T @ X_B
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    d = R.shape[0]
    eta_raw = float(np.sum(np.diag(R) ** 2) / d)
    row_ind, col_ind = linear_sum_assignment(-(R ** 2))
    pi_c = np.zeros(d, dtype=np.int64)
    for r, c in zip(row_ind, col_ind):
        pi_c[c] = r
    eta_perm = float(np.sum(R[pi_c, np.arange(d)] ** 2) / d)
    s_c = np.where(R[pi_c, np.arange(d)] >= 0.0, 1.0, -1.0)
    return R, eta_raw, eta_perm, pi_c, s_c


def unit_profiles_from_D(D: np.ndarray, land_idx: np.ndarray, probe_idx: np.ndarray) -> np.ndarray:
    X = D[np.ix_(probe_idx, land_idx)]
    Xc = X - np.mean(X, axis=1, keepdims=True)
    norms = np.linalg.norm(Xc, axis=1, keepdims=True)
    return Xc / np.maximum(norms, 1e-12)


def kappa3_matrix(U_B: np.ndarray, U_k: np.ndarray) -> float:
    C = U_B @ U_k.T
    return float(np.mean(C ** 3))


def offdiag_corr(G1: np.ndarray, G2: np.ndarray) -> float:
    m = G1.shape[0]
    mask = ~np.eye(m, dtype=bool)
    a, b = G1[mask], G2[mask]
    a = a - np.mean(a)
    b = b - np.mean(b)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denom < 1e-15 else float(np.dot(a, b) / denom)


# ==============================================================================
# 2. Cubic Tensor & Zero-Oracle S_d x Z_2^d Solver
# ==============================================================================

def empirical_cubic_tensor(X: np.ndarray) -> np.ndarray:
    return np.einsum("ia,ib,ic->abc", X, X, X, optimize=True) / float(X.shape[0])


def two_body_slice_matrix(T: np.ndarray) -> np.ndarray:
    idx = np.arange(T.shape[0])
    return T[:, idx, idx]


def solve_z2d_given_perm(T_B: np.ndarray, T_k: np.ndarray, pi: np.ndarray, max_sweeps: int = 20):
    d = T_B.shape[0]
    T_kp = T_k[pi][:, pi][:, :, pi]
    M_B = two_body_slice_matrix(T_B)
    M_kp = two_body_slice_matrix(T_kp)
    diag_term = np.diag(M_B) * np.diag(M_kp)
    off_term = np.sum(M_B * M_kp, axis=1) - diag_term
    h_tilde = diag_term + 3.0 * off_term
    s = np.where(h_tilde >= 0.0, 1.0, -1.0)

    W = T_B * T_kp
    W_pure = W.copy()
    idx = np.arange(d)
    W_pure[idx, idx, :] = 0.0
    W_pure[idx, :, idx] = 0.0
    W_pure[:, idx, idx] = 0.0

    for _ in range(max_sweeps):
        improved = False
        for a in range(d):
            tri_a = 3.0 * float(s @ W_pure[a] @ s)
            field_a = float(h_tilde[a]) + tri_a
            if -2.0 * s[a] * field_a > 1e-12:
                s[a] = -s[a]
                improved = True
        if not improved:
            break

    obj = float(((W @ s) @ s) @ s)
    return s, obj


def faq_qap_match(A: np.ndarray, B: np.ndarray, init_P: np.ndarray = None, max_iter: int = 25) -> np.ndarray:
    d = A.shape[0]
    P = np.full((d, d), 1.0 / d, dtype=np.float64) if init_P is None else init_P.astype(np.float64).copy()
    for _ in range(max_iter):
        grad = A @ P @ B.T + A.T @ P @ B
        r, c = linear_sum_assignment(-grad)
        Q = np.zeros((d, d), dtype=np.float64)
        Q[r, c] = 1.0
        D = Q - P
        c2 = float(np.sum(A * (D @ B @ D.T)))
        c1 = float(np.sum(A * (P @ B @ D.T + D @ B @ P.T)))
        if c2 < -1e-15:
            alpha = np.clip(-c1 / (2.0 * c2), 0.0, 1.0)
        elif c1 + c2 > 1e-15:
            alpha = 1.0
        else:
            alpha = 0.0
        if alpha < 1e-10:
            break
        P = P + alpha * D
    r, c = linear_sum_assignment(-P)
    pi = np.zeros(d, dtype=np.int64)
    pi[r] = c
    return pi


def refine_sd_z2d_2opt(T_B: np.ndarray, T_k: np.ndarray, pi_init: np.ndarray, max_rounds: int = 12):
    d = T_B.shape[0]
    pi = pi_init.copy()
    s, best_obj = solve_z2d_given_perm(T_B, T_k, pi)
    for _ in range(max_rounds):
        best_move = None
        best_cand_obj = best_obj + 1e-12
        for a in range(d):
            for b in range(a + 1, d):
                pi_try = pi.copy()
                pi_try[a], pi_try[b] = pi_try[b], pi_try[a]
                W_try = T_B * T_k[pi_try][:, pi_try][:, :, pi_try]
                for sa in (-1.0, 1.0):
                    for sb in (-1.0, 1.0):
                        s_try = s.copy()
                        s_try[a] = sa
                        s_try[b] = sb
                        val = float(((W_try @ s_try) @ s_try) @ s_try)
                        if val > best_cand_obj:
                            best_cand_obj = val
                            best_move = (pi_try, s_try)
        if best_move is not None:
            pi, s = best_move
            s, best_obj = solve_z2d_given_perm(T_B, T_k, pi)
        else:
            break
    return pi, s, best_obj


def solve_cubic_sd_z2d(X_B_cal: np.ndarray, X_k_cal: np.ndarray):
    d = X_B_cal.shape[1]
    T_B = empirical_cubic_tensor(X_B_cal)
    T_k = empirical_cubic_tensor(X_k_cal)
    M_B = two_body_slice_matrix(T_B)
    M_k = two_body_slice_matrix(T_k)

    Q_B, Q_k = np.abs(M_B), np.abs(M_k)
    Q_B2, Q_k2 = M_B ** 2, M_k ** 2

    def mode_features(T, M):
        f1 = np.abs(np.diag(M))
        f2 = np.linalg.norm(M, axis=1)
        f3 = np.linalg.norm(M, axis=0)
        f4 = np.sqrt(np.sum(T ** 2, axis=(1, 2)))
        F = np.stack([f1, f2, f3, f4], axis=1)
        norms = np.linalg.norm(F, axis=0, keepdims=True)
        return F / np.maximum(norms, 1e-12)

    FB, Fk = mode_features(T_B, M_B), mode_features(T_k, M_k)
    cost_fp = np.sum((FB[:, None, :] - Fk[None, :, :]) ** 2, axis=2)
    r_fp, c_fp = linear_sum_assignment(cost_fp)
    pi_fp = np.zeros(d, dtype=np.int64)
    pi_fp[r_fp] = c_fp

    P_fp = np.zeros((d, d), dtype=np.float64)
    P_fp[np.arange(d), pi_fp] = 1.0
    P_mix = 0.5 * P_fp + 0.5 * np.full((d, d), 1.0 / d)

    inits = [
        np.arange(d, dtype=np.int64),
        pi_fp,
        faq_qap_match(Q_B, Q_k, init_P=None),
        faq_qap_match(Q_B2, Q_k2, init_P=P_mix),
    ]
    seen, uniq_inits = set(), []
    for p in inits:
        key = tuple(p.tolist())
        if key not in seen:
            seen.add(key)
            uniq_inits.append(p)

    best_pi, best_s, best_obj = None, None, -np.inf
    for p0 in uniq_inits:
        pi_r, s_r, obj_r = refine_sd_z2d_2opt(T_B, T_k, p0)
        if obj_r > best_obj:
            best_pi, best_s, best_obj = pi_r, s_r, obj_r
    return best_pi, best_s, best_obj


# ==============================================================================
# 3. Unsupervised Basis Reconfiguration Methods (Skew-3rd, Kurt-4th, FastICA)
# ==============================================================================

def _jacobi_single_start(Z: np.ndarray, W0: np.ndarray, order: int = 3, max_sweeps: int = 25):
    """Exact scalar-moment Givens Jacobi maximization of sum_a (cum_order(x_a))^2."""
    n, d = Z.shape
    inv_n = 1.0 / float(n)
    W = W0.copy()
    Y = Z @ W
    thetas_coarse = np.linspace(-0.25 * np.pi, 0.25 * np.pi, 37)
    ct, st = np.cos(thetas_coarse), np.sin(thetas_coarse)
    if order == 3:
        c3, c2s, cs2, s3 = ct ** 3, 3.0 * (ct ** 2) * st, 3.0 * ct * (st ** 2), st ** 3
    else:
        c4, c3s, c2s2, cs3, s4 = ct ** 4, 4.0 * (ct ** 3) * st, 6.0 * (ct ** 2) * (st ** 2), 4.0 * ct * (st ** 3), st ** 4

    for _ in range(max_sweeps):
        max_rot = 0.0
        for a in range(d):
            for b in range(a + 1, d):
                ya, yb = Y[:, a], Y[:, b]
                ya2, yb2 = ya * ya, yb * yb
                if order == 3:
                    m30 = float(np.dot(ya2, ya)) * inv_n
                    m21 = float(np.dot(ya2, yb)) * inv_n
                    m12 = float(np.dot(ya, yb2)) * inv_n
                    m03 = float(np.dot(yb2, yb)) * inv_n
                    ta = c3 * m30 + c2s * m21 + cs2 * m12 + s3 * m03
                    tb = -s3 * m30 + cs2 * m21 - c2s * m12 + c3 * m03
                    sc = ta * ta + tb * tb
                    th0 = float(thetas_coarse[int(np.argmax(sc))])
                    th_f = np.linspace(th0 - 0.045, th0 + 0.045, 19)
                    cf, sf = np.cos(th_f), np.sin(th_f)
                    ta_f = (cf ** 3) * m30 + 3.0 * (cf ** 2) * sf * m21 + 3.0 * cf * (sf ** 2) * m12 + (sf ** 3) * m03
                    tb_f = -(sf ** 3) * m30 + 3.0 * (sf ** 2) * cf * m21 - 3.0 * sf * (cf ** 2) * m12 + (cf ** 3) * m03
                    th_best = float(th_f[int(np.argmax(ta_f * ta_f + tb_f * tb_f))])
                else:
                    m40 = float(np.dot(ya2, ya2)) * inv_n
                    m31 = float(np.dot(ya2 * ya, yb)) * inv_n
                    m22 = float(np.dot(ya2, yb2)) * inv_n
                    m13 = float(np.dot(ya, yb2 * yb)) * inv_n
                    m04 = float(np.dot(yb2, yb2)) * inv_n
                    ka = c4 * m40 + c3s * m31 + c2s2 * m22 + cs3 * m13 + s4 * m04 - 3.0
                    kb = s4 * m40 - cs3 * m31 + c2s2 * m22 - c3s * m13 + c4 * m04 - 3.0
                    sc = ka * ka + kb * kb
                    th0 = float(thetas_coarse[int(np.argmax(sc))])
                    th_f = np.linspace(th0 - 0.045, th0 + 0.045, 19)
                    cf, sf = np.cos(th_f), np.sin(th_f)
                    ka_f = (cf ** 4) * m40 + 4.0 * (cf ** 3) * sf * m31 + 6.0 * (cf ** 2) * (sf ** 2) * m22 + 4.0 * cf * (sf ** 3) * m13 + (sf ** 4) * m04 - 3.0
                    kb_f = (sf ** 4) * m40 - 4.0 * (sf ** 3) * cf * m31 + 6.0 * (sf ** 2) * (cf ** 2) * m22 - 4.0 * sf * (cf ** 3) * m13 + (cf ** 4) * m04 - 3.0
                    th_best = float(th_f[int(np.argmax(ka_f * ka_f + kb_f * kb_f))])
                if abs(th_best) > 1e-4:
                    c, s = np.cos(th_best), np.sin(th_best)
                    ya_new = c * ya + s * yb
                    yb_new = -s * ya + c * yb
                    Y[:, a], Y[:, b] = ya_new, yb_new
                    wa_new = c * W[:, a] + s * W[:, b]
                    wb_new = -s * W[:, a] + c * W[:, b]
                    W[:, a], W[:, b] = wa_new, wb_new
                    max_rot = max(max_rot, abs(th_best))
        if max_rot < 1e-3:
            break
    if order == 3:
        obj = float(np.sum(np.mean(Y ** 3, axis=0) ** 2))
    else:
        obj = float(np.sum((np.mean(Y ** 4, axis=0) - 3.0) ** 2))
    return W, obj


def fit_ortho_cumulant_basis(Z: np.ndarray, order: int = 3, n_starts: int = 5, seed: int = 0, return_all: bool = False):
    rng = np.random.default_rng(seed)
    d = Z.shape[1]
    best_W, best_obj = None, -np.inf
    all_objs, all_Ws = [], []
    for s_idx in range(n_starts):
        W0 = np.eye(d) if s_idx == 0 else sym_polar(rng.normal(size=(d, d)))
        W, obj = _jacobi_single_start(Z, W0, order=order)
        all_objs.append(obj)
        all_Ws.append(W)
        if obj > best_obj:
            best_W, best_obj = W, obj
    if return_all:
        return best_W, best_obj, all_objs, all_Ws
    return best_W


def fit_fastica_basis(Z: np.ndarray, nonlinearity: str = "tanh", n_starts: int = 5, max_iter: int = 200, seed: int = 0):
    """Symmetric FastICA on whitened Z (n x d), pure NumPy/SciPy."""
    rng = np.random.default_rng(seed)
    n, d = Z.shape
    best_W, best_score = None, -np.inf
    for s_idx in range(n_starts):
        W = np.eye(d) if s_idx == 0 else sym_polar(rng.normal(size=(d, d)))
        for _ in range(max_iter):
            Y = Z @ W  # (n, d)
            if nonlinearity == "tanh":
                g = np.tanh(Y)
                gp = 1.0 - g ** 2
            elif nonlinearity == "cube":
                g = Y ** 3
                gp = 3.0 * (Y ** 2)
            else:
                raise ValueError(nonlinearity)
            W_new = (Z.T @ g) / float(n) - W * np.mean(gp, axis=0, keepdims=True)
            W_new = sym_polar(W_new)
            lim = float(np.max(np.abs(np.abs(np.sum(W_new * W, axis=0)) - 1.0)))
            W = W_new
            if lim < 1e-6:
                break
        Y = Z @ W
        if nonlinearity == "tanh":
            # Negentropy proxy: mean log cosh deviation
            score = float(np.sum((np.mean(np.log(np.cosh(np.clip(Y, -20.0, 20.0))), axis=0) - 0.3745672075) ** 2))
        else:
            score = float(np.sum((np.mean(Y ** 4, axis=0) - 3.0) ** 2))
        if score > best_score:
            best_score = score
            best_W = W
    return best_W


# ==============================================================================
# 4. Entropic Gromov-Wasserstein (Explicit Continuation Schedule)
# ==============================================================================

def _sinkhorn_log(cost: np.ndarray, eps: float, n_iter: int = 60) -> np.ndarray:
    n, m = cost.shape
    log_a = np.full(n, -np.log(n))
    log_b = np.full(m, -np.log(m))
    K = -cost / eps
    u = np.zeros(n)
    v = np.zeros(m)
    for _ in range(n_iter):
        M_u = K + v[None, :]
        m_u = np.max(M_u, axis=1)
        u = log_a - (m_u + np.log(np.sum(np.exp(M_u - m_u[:, None]), axis=1) + 1e-300))
        M_v = K + u[:, None]
        m_v = np.max(M_v, axis=0)
        v = log_b - (m_v + np.log(np.sum(np.exp(M_v - m_v[None, :]), axis=0) + 1e-300))
    P = np.exp(K + u[:, None] + v[None, :])
    return P / np.maximum(np.sum(P), 1e-300)


def entropic_gw_coupling(C1: np.ndarray, C2: np.ndarray, eps_target: float = 0.005, outer_iters: int = 25) -> np.ndarray:
    """
    Coarse-to-fine Entropic GW (Peyre et al., 2016) with explicit continuation:
    3 stages at [4*eps, 2*eps, eps], uniform initialization P0 = (1/n^2) 11^T.
    """
    n1, n2 = C1.shape[0], C2.shape[0]
    # Normalize internal distance matrices to [0, 1] scale for fair epsilon across domains
    s1 = float(np.max(np.abs(C1)))
    s2 = float(np.max(np.abs(C2)))
    A = C1 / max(s1, 1e-12)
    B = C2 / max(s2, 1e-12)
    A2 = A ** 2
    B2 = B ** 2
    p = np.full(n1, 1.0 / n1)
    q = np.full(n2, 1.0 / n2)
    const_C = (A2 @ p)[:, None] + (B2 @ q)[None, :]
    P = np.outer(p, q)
    for eps_stage in (4.0 * eps_target, 2.0 * eps_target, eps_target):
        for _ in range(outer_iters):
            G = const_C - 2.0 * (A @ P @ B.T)
            P_new = _sinkhorn_log(G, eps=eps_stage, n_iter=50)
            diff = float(np.max(np.abs(P_new - P)))
            P = P_new
            if diff < 1e-7:
                break
    return P


def pairwise_euclid(X: np.ndarray) -> np.ndarray:
    sq = np.sum(X ** 2, axis=1, keepdims=True)
    D2 = np.maximum(sq + sq.T - 2.0 * (X @ X.T), 0.0)
    return np.sqrt(D2)


# ==============================================================================
# 5. Local Cache Loaders (9xwr2, f5rn6, 384D Text)
# ==============================================================================

def symmetrize_observed(mat: np.ndarray) -> np.ndarray:
    sym = np.full(mat.shape, np.nan, dtype=np.float64)
    m_ij, m_ji = np.isfinite(mat), np.isfinite(mat.T)
    both = m_ij & m_ji
    sym[both] = 0.5 * (mat[both] + mat.T[both])
    sym[m_ij & ~m_ji] = mat[m_ij & ~m_ji]
    sym[~m_ij & m_ji] = mat.T[~m_ij & m_ji]
    np.fill_diagonal(sym, 0.0)
    return sym


def parse_93x93_csv(raw_bytes: bytes) -> np.ndarray:
    lines = [ln for ln in raw_bytes.decode("utf-8", errors="replace").strip().splitlines() if ln.strip()]
    rows = [[p.strip().strip('"').strip("'") for p in ln.split(",")] for ln in lines]
    if len(rows) == 94:
        rows = rows[1:]
    mat = np.full((93, 93), np.nan, dtype=np.float64)
    for i, r in enumerate(rows):
        if len(r) == 94:
            r = r[1:]
        for j, cell in enumerate(r):
            if cell != "" and cell.lower() not in {"nan", "na", "none"}:
                mat[i, j] = float(cell)
    return symmetrize_observed(mat)


def load_9xwr2_nt_halves(data_dir: str):
    zp = os.path.join(data_dir, "9xwr2-osfstorage-archive.zip")
    if not os.path.exists(zp):
        return None
    nt_mats = []
    with zipfile.ZipFile(zp, "r") as zf:
        for name in sorted(zf.namelist()):
            low = name.lower()
            if not low.endswith(".csv"):
                continue
            if "nt" in low or "neurotypical" in low or "color_sim" in low or "human" in low:
                try:
                    m = parse_93x93_csv(zf.read(name))
                    if np.isfinite(m).mean() > 0.5:
                        nt_mats.append(m)
                except Exception:
                    pass
    if len(nt_mats) < 4:
        # Fallback: load all 93x93 csvs from NT folder
        nt_mats = []
        with zipfile.ZipFile(zp, "r") as zf:
            for name in sorted(zf.namelist()):
                if name.lower().endswith(".csv") and "at" not in name.lower() and "gpt" not in name.lower():
                    try:
                        m = parse_93x93_csv(zf.read(name))
                        if np.isfinite(m).mean() > 0.3:
                            nt_mats.append(m)
                    except Exception:
                        pass
    if len(nt_mats) < 2:
        return None
    half = len(nt_mats) // 2
    D_A = np.nanmean(np.stack(nt_mats[:half], axis=0), axis=0)
    D_B = np.nanmean(np.stack(nt_mats[half:2 * half], axis=0), axis=0)
    for D in (D_A, D_B):
        med = float(np.nanmedian(D))
        D[~np.isfinite(D)] = med
        np.fill_diagonal(D, 0.0)
    return D_B, D_A, len(nt_mats)


def load_f5rn6_cache(data_dir: str):
    fp = os.path.join(data_dir, "_cache_v22_f5rn6_v6_pool384.npz")
    if not os.path.exists(fp):
        return None
    z = np.load(fp, allow_pickle=True)
    keys = list(z.keys())
    out = {}
    if all(k in keys for k in ("shard_0", "shard_1", "shard_2", "shard_3")):
        out = {"DB": z["shard_0"], "DH1": z["shard_1"], "DH2": z["shard_2"], "DL": z["shard_3"]}
    elif all(k in keys for k in ("DB", "DH1", "DH2")):
        out = {k: z[k] for k in ("DB", "DH1", "DH2") if k in keys}
    return out if len(out) >= 3 else None


def load_text_cache(data_dir: str):
    fp = os.path.join(data_dir, "_cache_v26_text_20ng_500.npz")
    if not os.path.exists(fp):
        return None
    z = np.load(fp, allow_pickle=True)
    return {k: z[k].astype(np.float64) for k in ("BGE", "E5", "MiniLM", "GTE") if k in z.keys()}


# ==============================================================================
# 6. Self-Enforcing Oracle Gates (Gate 0 & Gate 1)
# ==============================================================================

def run_oracle_gates():
    print("=" * 100)
    print("SELF-ENFORCING ORACLE GATES ( Delta_perm Margin, ICA/Skew-3rd O(6), GW Exact, Null Guard)")
    print("=" * 100)

    # Gate 0: Proposition 3(1b) Delta_perm recovery + noiseless O(6) Haar collapse
    rng = np.random.default_rng(30001)
    n_cal, n_eval, d = 400, 80, 6
    # Asymmetric skewed independent sources -> guaranteed Delta_perm > 0
    S = np.column_stack([rng.gamma(shape=0.55 + 0.35 * a, scale=1.0, size=n_cal + n_eval) for a in range(d)])
    ZB_cal, ZB_eval = whiten_fit_apply(S[:n_cal], S[n_cal:])
    R_true = sym_polar(rng.normal(size=(d, d)))
    p_row = rng.permutation(n_cal)
    Zk_cal = (ZB_cal @ R_true)[p_row]
    Zk_eval = ZB_eval @ R_true

    # Verify |T_abb| invariance on permuted signed copy
    pi_t = rng.permutation(d)
    s_t = rng.choice([-1.0, 1.0], size=d)
    inv_pi = np.argsort(pi_t)
    Xk_ps = (ZB_cal * s_t[None, :])[:, inv_pi][p_row]
    MB = np.abs(two_body_slice_matrix(empirical_cubic_tensor(ZB_cal)))
    Mk = np.abs(two_body_slice_matrix(empirical_cubic_tensor(Xk_ps)))
    inv_err = float(np.max(np.abs(MB - Mk[np.ix_(pi_t, pi_t)])))
    assert inv_err < 1e-12, f"Gate 0a FAIL: inv_err={inv_err}"

    # Verify Skew-3rd & FastICA-tanh both collapse exact noiseless O(6) Haar rotation
    WB_sk = fit_ortho_cumulant_basis(ZB_cal, order=3, n_starts=6, seed=1)
    Wk_sk = fit_ortho_cumulant_basis(Zk_cal, order=3, n_starts=6, seed=2)
    pi_sk, s_sk, _ = solve_cubic_sd_z2d(ZB_cal @ WB_sk, Zk_cal @ Wk_sk)
    id_sk = top1_retrieval_acc(ZB_eval @ WB_sk, (Zk_eval @ Wk_sk)[:, pi_sk] * s_sk[None, :])
    assert id_sk == 100.0, f"Gate 0b FAIL: Skew-3rd noiseless O(6) ID={id_sk}"

    WB_ic = fit_fastica_basis(ZB_cal, nonlinearity="tanh", n_starts=6, seed=3)
    Wk_ic = fit_fastica_basis(Zk_cal, nonlinearity="tanh", n_starts=6, seed=4)
    pi_ic, s_ic, _ = solve_cubic_sd_z2d(ZB_cal @ WB_ic, Zk_cal @ Wk_ic)
    id_ic = top1_retrieval_acc(ZB_eval @ WB_ic, (Zk_eval @ Wk_ic)[:, pi_ic] * s_ic[None, :])
    assert id_ic == 100.0, f"Gate 0c FAIL: FastICA-tanh noiseless O(6) ID={id_ic}"
    print(f"  [Gate 0] |T_abb| Inv (err={inv_err:.1e}) & Noiseless O(6) Haar: Skew-3rd={id_sk:.1f}%, FastICA={id_ic:.1f}% -> PASS")

    # Gate 1: Entropic GW exact noiseless permutation recovery & Gaussian null guard
    rng1 = np.random.default_rng(30002)
    n_gw = 24
    Pts = rng1.normal(size=(n_gw, 4))
    Pts[:, 0] *= 2.5
    Pts[:, 1] *= 1.6
    perm_gw = rng1.permutation(n_gw)
    C1 = pairwise_euclid(Pts)
    C2 = pairwise_euclid(Pts[perm_gw])
    P_gw = entropic_gw_coupling(C1, C2, eps_target=0.005)
    rec_gw = 100.0 * float(np.mean(np.argmax(P_gw, axis=1) == np.argsort(perm_gw)))
    assert rec_gw == 100.0, f"Gate 1a FAIL: GW exact recovery={rec_gw}%"

    G1c, G1e = col_standardize_fit_apply(rng1.normal(size=(120, 6)), rng1.normal(size=(64, 6)))
    G2c, G2e = col_standardize_fit_apply(rng1.normal(size=(120, 6)), rng1.normal(size=(64, 6)))
    pin, sn, _ = solve_cubic_sd_z2d(G1c, G2c)
    null_id = top1_retrieval_acc(G1e, G2e[:, pin] * sn[None, :])
    assert null_id < 12.0, f"Gate 1b FAIL: Null ID={null_id}%"
    print(f"  [Gate 1] Entropic GW Noiseless Recovery ({rec_gw:.1f}%) & Gaussian Null Guard (ID={null_id:.1f}%) -> PASS")


# ==============================================================================
# 7. Exp 1: Synthetic O(d) Perturbation & Jacobi Multi-Start Stability Sweep
# ==============================================================================

def run_exp1_synthetic_od_perturbation():
    print("\n" + "=" * 108)
    print("  EXP 1: SYNTHETIC O(d) PERTURBATION & JACOBI MULTI-START STABILITY SWEEP (d=8, n=250, 12 reps, Student-t CI)")
    print("=" * 108)
    print(f"  {'sigma':>6} | {'PCA eta':>7} | {'Sk3 eta':>7} | {'Jacobi Spread':>13} | {'GlobalBasin%':>12} | {'0-Orc pi%':>9} | {'0-Orc ID% +/- t95CI':>19}")
    print("  " + "-" * 96)

    rng = np.random.default_rng(30100)
    d, n_cal, n_eval, reps = 8, 250, 80, 12
    shapes = np.array([0.45, 0.70, 1.00, 1.40, 1.90, 2.60, 3.60, 5.00])

    for sigma in (0.00, 0.05, 0.10, 0.20, 0.35, 0.50):
        eta_pca_l, eta_sk_l, spread_l, basin_l, pim_l, id_l = [], [], [], [], [], []
        for r in range(reps):
            S = np.column_stack([rng.gamma(shape=shapes[a], scale=1.0, size=n_cal + n_eval) for a in range(d)])
            ZB_cal, ZB_eval = whiten_fit_apply(S[:n_cal], S[n_cal:])
            R_true = sym_polar(rng.normal(size=(d, d)))
            E_cal = rng.normal(0.0, sigma, size=(n_cal, d))
            E_eval = rng.normal(0.0, sigma, size=(n_eval, d))
            Xk_cal_raw = ZB_cal @ R_true + E_cal
            Xk_eval_raw = ZB_eval @ R_true + E_eval
            Zk_cal, Zk_eval = whiten_fit_apply(Xk_cal_raw, Xk_eval_raw)
            row_p = rng.permutation(n_cal)
            Zk_cal_perm = Zk_cal[row_p]

            _, _, ep, _, _ = procrustes_diagnostics(ZB_eval, Zk_eval)
            eta_pca_l.append(ep)

            WB, objB, objsB, _ = fit_ortho_cumulant_basis(ZB_cal, order=3, n_starts=5, seed=100 * r + 1, return_all=True)
            Wk, objk, _, _ = fit_ortho_cumulant_basis(Zk_cal_perm, order=3, n_starts=5, seed=100 * r + 2, return_all=True)
            rel_spread = (max(objsB) - min(objsB)) / max(max(objsB), 1e-12)
            in_basin = float(np.mean([o >= 0.99 * max(objsB) for o in objsB]))
            spread_l.append(rel_spread)
            basin_l.append(100.0 * in_basin)

            UB_c, UB_e = ZB_cal @ WB, ZB_eval @ WB
            Uk_c, Uk_e = Zk_cal_perm @ Wk, Zk_eval @ Wk
            _, _, esk, pi_c, _ = procrustes_diagnostics(UB_e, Uk_e)
            eta_sk_l.append(esk)

            pi_h, s_h, _ = solve_cubic_sd_z2d(UB_c, Uk_c)
            pim_l.append(100.0 * float(np.mean(pi_h == pi_c)))
            id_l.append(top1_retrieval_acc(UB_e, Uk_e[:, pi_h] * s_h[None, :]))

        print(f"  {sigma:6.2f} | {np.mean(eta_pca_l):7.3f} | {np.mean(eta_sk_l):7.3f} | "
              f"{np.mean(spread_l):13.4f} | {np.mean(basin_l):11.1f}% | "
              f"{np.mean(pim_l):8.1f}% | {np.mean(id_l):6.1f} +/- {student_t_ci95_half(id_l):5.1f}%")


# ==============================================================================
# 8. Exp 2: ICA / Tensor Diagonalization Baselines vs Skew-3rd (Real 384D Text)
# ==============================================================================

def run_exp2_ica_vs_skew3rd(text_data: dict):
    print("\n" + "=" * 114)
    print("  EXP 2: ICA & HIGHER-ORDER TENSOR DIAGONALIZATION BASELINES vs SKEW-3RD (384D Text, d=14, Regime B, 15 reps)")
    print("  All 95% CIs use exact Student-t_{14, 0.975} critical values.")
    print("=" * 114)
    print(f"  {'Pair (d=14)':<16} | {'Method':<13} | {'eta_perm':>8} | {'0-Orc ID% +/- t95CI':>20} | {'pi_c ID%':>8} | {'O(d)Ceil':>8} | {'Time(ms)':>8}")
    print("  " + "-" * 100)

    d, n_cal, n_eval, reps = 14, 300, 100, 15
    XB_full = pca_top_d(text_data["BGE"], d)
    methods = ["PCA", "FastICA-tanh", "FastICA-cube", "Kurt-4th", "Skew-3rd"]

    for src_name in ("GTE", "E5", "MiniLM"):
        Xk_full = pca_top_d(text_data[src_name], d)
        res = {m: {"eta": [], "id0": [], "id_pic": [], "od": [], "ms": []} for m in methods}
        rng = np.random.default_rng(30200 + abs(hash(src_name)) % 1000)

        for r in range(reps):
            idx = rng.permutation(XB_full.shape[0])
            cal_i, eval_i = idx[:n_cal], idx[n_cal:n_cal + n_eval]
            ZB_c, ZB_e = whiten_fit_apply(XB_full[cal_i], XB_full[eval_i])
            Zk_c, Zk_e = whiten_fit_apply(Xk_full[cal_i], Xk_full[eval_i])
            row_p = rng.permutation(n_cal)
            Zk_cp = Zk_c[row_p]

            R_od, _, _, _, _ = procrustes_diagnostics(ZB_c, Zk_c)
            od_ceil = top1_retrieval_acc(ZB_e, Zk_e @ R_od)

            for m in methods:
                t0 = time.perf_counter()
                if m == "PCA":
                    WB = np.eye(d)
                    Wk = np.eye(d)
                elif m == "FastICA-tanh":
                    WB = fit_fastica_basis(ZB_c, nonlinearity="tanh", n_starts=4, seed=10 * r + 1)
                    Wk = fit_fastica_basis(Zk_cp, nonlinearity="tanh", n_starts=4, seed=10 * r + 2)
                elif m == "FastICA-cube":
                    WB = fit_fastica_basis(ZB_c, nonlinearity="cube", n_starts=4, seed=10 * r + 3)
                    Wk = fit_fastica_basis(Zk_cp, nonlinearity="cube", n_starts=4, seed=10 * r + 4)
                elif m == "Kurt-4th":
                    WB = fit_ortho_cumulant_basis(ZB_c, order=4, n_starts=4, seed=10 * r + 5)
                    Wk = fit_ortho_cumulant_basis(Zk_cp, order=4, n_starts=4, seed=10 * r + 6)
                else:
                    WB = fit_ortho_cumulant_basis(ZB_c, order=3, n_starts=4, seed=10 * r + 7)
                    Wk = fit_ortho_cumulant_basis(Zk_cp, order=3, n_starts=4, seed=10 * r + 8)

                UB_c, UB_e = ZB_c @ WB, ZB_e @ WB
                Uk_cp, Uk_e = Zk_cp @ Wk, Zk_e @ Wk
                pi_h, s_h, _ = solve_cubic_sd_z2d(UB_c, Uk_cp)
                dt_ms = 1000.0 * (time.perf_counter() - t0)

                _, _, eta_p, pi_c, _ = procrustes_diagnostics(UB_e, Uk_e)
                id0 = top1_retrieval_acc(UB_e, Uk_e[:, pi_h] * s_h[None, :])
                s_pic, _ = solve_z2d_given_perm(empirical_cubic_tensor(UB_c), empirical_cubic_tensor(Uk_cp), pi_c)
                id_pic = top1_retrieval_acc(UB_e, Uk_e[:, pi_c] * s_pic[None, :])

                res[m]["eta"].append(eta_p)
                res[m]["id0"].append(id0)
                res[m]["id_pic"].append(id_pic)
                res[m]["od"].append(od_ceil)
                res[m]["ms"].append(dt_ms)

        for m in methods:
            d_m = res[m]
            print(f"  {src_name+'->BGE':<16} | {m:<13} | {np.mean(d_m['eta']):8.3f} | "
                  f"{np.mean(d_m['id0']):6.1f} +/- {student_t_ci95_half(d_m['id0']):5.1f}%   | "
                  f"{np.mean(d_m['id_pic']):7.1f}% | {np.mean(d_m['od']):7.1f}% | {np.mean(d_m['ms']):8.1f}")
        print("  " + "-" * 100)


# ==============================================================================
# 9. Exp 3: Entropic GW Regularization Sensitivity Audit
# ==============================================================================

def run_exp3_gw_sensitivity(nt_halves, text_data):
    print("\n" + "=" * 110)
    print("  EXP 3: ENTROPIC GW REGULARIZATION SENSITIVITY AUDIT (eps in {0.002, 0.005, 0.02, 0.05}, 20 reps, CP 95% CI)")
    print("  Schedule: 3-stage continuation [4*eps, 2*eps, eps], max 25 outer iters, 50 log-Sinkhorn iters, uniform init.")
    print("=" * 110)
    print(f"  {'Pair':<18} | {'Reg':<3} | {'Method / eps':<14} | {'SignAcc% [95% CP CI]':<25} | {'Runtime (ms)':>12}")
    print("  " + "-" * 86)

    eps_list = (0.002, 0.005, 0.02, 0.05)
    reps = 20

    def eval_domain(label, D_B, D_k, m, n_cal, seed):
        N = D_B.shape[0]
        for reg in ("A", "B"):
            rng = np.random.default_rng(seed + (0 if reg == "A" else 99))
            k3_hits, k3_ms = 0, []
            gw_hits = {e: 0 for e in eps_list}
            gw_ms = {e: [] for e in eps_list}
            for _ in range(reps):
                perm = rng.permutation(N)
                L = perm[:m]
                if reg == "A":
                    cal_B = perm[m:m + n_cal]
                    cal_k = perm[m + n_cal:m + 2 * n_cal]
                else:
                    cal_B = perm[m:m + n_cal]
                    cal_k = cal_B[rng.permutation(n_cal)]
                U_B = unit_profiles_from_D(D_B, L, cal_B)
                U_k = unit_profiles_from_D(D_k, L, cal_k)
                sgn_true = 1.0 if rng.random() < 0.5 else -1.0
                U_ks = sgn_true * U_k

                t0 = time.perf_counter()
                k3_val = kappa3_matrix(U_B, U_ks)
                k3_ms.append(1000.0 * (time.perf_counter() - t0))
                if (1.0 if k3_val >= 0 else -1.0) == sgn_true:
                    k3_hits += 1

                CB = pairwise_euclid(U_B)
                Ck = pairwise_euclid(U_ks)
                for e in eps_list:
                    t1 = time.perf_counter()
                    P = entropic_gw_coupling(CB, Ck, eps_target=e, outer_iters=20)
                    sc = float(np.sum(P * (U_B @ U_ks.T)))
                    gw_ms[e].append(1000.0 * (time.perf_counter() - t1))
                    if (1.0 if sc >= 0 else -1.0) == sgn_true:
                        gw_hits[e] += 1

            lo, hi = clopper_pearson_95(k3_hits, reps)
            print(f"  {label:<18} |  {reg}  | {'Ours (k3)':<14} | {100*k3_hits/reps:5.1f}% [{lo:5.1f}%, {hi:5.1f}%]  | {np.mean(k3_ms):12.2f}")
            for e in eps_list:
                lo_e, hi_e = clopper_pearson_95(gw_hits[e], reps)
                print(f"  {label:<18} |  {reg}  | {'GW eps='+str(e):<14} | {100*gw_hits[e]/reps:5.1f}% [{lo_e:5.1f}%, {hi_e:5.1f}%]  | {np.mean(gw_ms[e]):12.2f}")
            print("  " + "-" * 86)

    if nt_halves is not None:
        D_B, D_A, _ = nt_halves
        eval_domain("9xwr2 NT->NT", D_B, D_A, m=24, n_cal=24, seed=30301)

    if text_data is not None and "BGE" in text_data and "GTE" in text_data:
        def cos_rdm(E):
            En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
            D = np.maximum(1.0 - En @ En.T, 0.0)
            np.fill_diagonal(D, 0.0)
            return D
        eval_domain("Text GTE->BGE", cos_rdm(text_data["BGE"]), cos_rdm(text_data["GTE"]), m=64, n_cal=48, seed=30350)


# ==============================================================================
# 10. Exp 4: 1,000-Resample Cluster Bootstrap (kappa_3 Sign + Top-1 ID% CI)
# ==============================================================================

def run_exp4_cluster_bootstrap_1000(nt_halves, f5_data, text_data):
    print("\n" + "=" * 116)
    print("  EXP 4: 1,000-RESAMPLE STIMULUS/CONCEPT CLUSTER BOOTSTRAP (kappa_3 Sign AND Held-Out 50%-Inv Top-1 ID% CI)")
    print("  Leak-free cluster resampling: draw unique stimulus IDs with replacement, assign disjoint L / P_cal / P_eval.")
    print("=" * 116)
    print(f"  {'Domain / Pair':<24} | {'k3 Mean [95% Boot CI]':<26} | {'k3>0%':>6} | {'TCKA-p2 ID% [95% CI]':<22} | {'Ours-Rect ID% [95% CI]':<22}")
    print("  " + "-" * 110)

    def boot_pair(label, D_B, D_1, D_2, m, n_cal, n_eval, n_boot=1000, seed=30400):
        """
        50% Sign-Inversion scenario: 1 honest source (D_1) + 1 sign-inverted honest source (-D_2)
        evaluated strictly out-of-sample on cluster-bootstrapped disjoint (L, P_cal, P_eval).
        """
        N = D_B.shape[0]
        rng = np.random.default_rng(seed)
        k3_vals, id_tcka, id_ours = [], [], []
        for _ in range(n_boot):
            # Cluster bootstrap over stimuli: resample N indices with replacement,
            # then partition unique cluster IDs into disjoint L, P_cal, P_eval to prevent cluster leakage
            drawn = rng.integers(0, N, size=N)
            uniq = np.unique(drawn)
            if len(uniq) < m + n_cal + n_eval:
                # Fallback if extreme duplicate draw: permute all N
                uniq = rng.permutation(N)
            else:
                rng.shuffle(uniq)
            L = uniq[:m]
            cal = uniq[m:m + n_cal]
            ev = uniq[m + n_cal:m + n_cal + n_eval]

            UB_c = unit_profiles_from_D(D_B, L, cal)
            U1_c = unit_profiles_from_D(D_1, L, cal[rng.permutation(n_cal)])
            U2_c = -unit_profiles_from_D(D_2, L, cal[rng.permutation(n_cal)])  # 50% inverted

            GB = (UB_c.T @ UB_c) / n_cal
            G1 = (U1_c.T @ U1_c) / n_cal
            G2 = (U2_c.T @ U2_c) / n_cal
            w1 = max(0.0, offdiag_corr(G1, GB)) ** 2
            w2 = max(0.0, offdiag_corr(G2, GB)) ** 2

            k1 = kappa3_matrix(UB_c, U1_c)
            k2 = kappa3_matrix(UB_c, U2_c)
            k3_vals.append(k1)
            s1 = 1.0 if k1 >= 0 else -1.0
            s2 = 1.0 if k2 >= 0 else -1.0

            UB_e = unit_profiles_from_D(D_B, L, ev)
            U1_e = unit_profiles_from_D(D_1, L, ev)
            U2_e = -unit_profiles_from_D(D_2, L, ev)

            denom = max(w1 + w2, 1e-12)
            U_tcka = (w1 * U1_e + w2 * U2_e) / denom
            U_ours = (w1 * s1 * U1_e + w2 * s2 * U2_e) / denom
            id_tcka.append(top1_retrieval_acc(UB_e, U_tcka))
            id_ours.append(top1_retrieval_acc(UB_e, U_ours))

        k3_arr = np.asarray(k3_vals)
        t_arr = np.asarray(id_tcka)
        o_arr = np.asarray(id_ours)
        k_lo, k_hi = np.percentile(k3_arr, [2.5, 97.5])
        t_lo, t_hi = np.percentile(t_arr, [2.5, 97.5])
        o_lo, o_hi = np.percentile(o_arr, [2.5, 97.5])
        pos_pct = 100.0 * float(np.mean(k3_arr > 0.0))
        print(f"  {label:<24} | {np.mean(k3_arr):.4f} [{k_lo:.4f}, {k_hi:.4f}] | {pos_pct:5.1f}% | "
              f"{np.mean(t_arr):5.1f}% [{t_lo:4.1f}%, {t_hi:4.1f}%] | "
              f"{np.mean(o_arr):5.1f}% [{o_lo:4.1f}%, {o_hi:4.1f}%]")

    if nt_halves is not None:
        D_B, D_A, _ = nt_halves
        boot_pair("9xwr2 NT (50% Inv)", D_B, D_A, D_A, m=20, n_cal=18, n_eval=18, n_boot=1000, seed=30401)

    if f5_data is not None:
        boot_pair("f5rn6 DH1+DH2 (50% Inv)", f5_data["DB"], f5_data["DH1"], f5_data["DH2"], m=64, n_cal=48, n_eval=48, n_boot=1000, seed=30402)

    if text_data is not None and all(k in text_data for k in ("BGE", "GTE", "E5")):
        def cos_rdm(E):
            En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
            D = np.maximum(1.0 - En @ En.T, 0.0)
            np.fill_diagonal(D, 0.0)
            return D
        DB = cos_rdm(text_data["BGE"])
        DG = cos_rdm(text_data["GTE"])
        DE = cos_rdm(text_data["E5"])
        boot_pair("Text GTE+E5 (50% Inv)", DB, DG, DE, m=64, n_cal=64, n_eval=64, n_boot=1000, seed=30403)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, default=".", help="Directory containing local caches")
    parser.add_argument("--selftest", action="store_true", help="Run only oracle gates + synthetic Exp 1")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"Platform: {platform.system()} {platform.release()} | CPU: {platform.processor() or platform.machine()} | "
          f"Python {sys.version.split()[0]} | NumPy {np.__version__} | SciPy {scipy.__version__}")

    run_oracle_gates()
    run_exp1_synthetic_od_perturbation()

    if args.selftest:
        print(f"\nSELFTEST + EXP 1 COMPLETED IN {time.perf_counter() - t_start:.1f}s.")
        return

    print("\n" + "=" * 100)
    print(f"LOADING REAL DATA CACHES FROM: {os.path.abspath(args.dir)}")
    print("=" * 100)
    nt_halves = load_9xwr2_nt_halves(args.dir)
    f5_data = load_f5rn6_cache(args.dir)
    text_data = load_text_cache(args.dir)
    print(f"  [Loader] 9xwr2: {'OK (' + str(nt_halves[2]) + ' mats)' if nt_halves else 'NOT FOUND'}")
    print(f"  [Loader] f5rn6: {'OK ' + str(list(f5_data.keys())) if f5_data else 'NOT FOUND'}")
    print(f"  [Loader] text : {'OK ' + str(list(text_data.keys())) if text_data else 'NOT FOUND'}")

    if text_data is not None:
        run_exp2_ica_vs_skew3rd(text_data)
    run_exp3_gw_sensitivity(nt_halves, text_data)
    run_exp4_cluster_bootstrap_1000(nt_halves, f5_data, text_data)

    print(f"\nALL JACOBI STABILITY BENCHMARKS COMPLETED IN {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
