#!/usr/bin/env python3
"""
verify_transductive_ica_and_gw.py
=====================================
Standalone verification script for Table 11 (Part B) and Table 17 (Part A):
  - Gate 0: Theorem 3(4) counterexample & Z_2^d equivariance audit.
  - Gate 1: Entropic GW coupling uniformity identities & noiseless O(6) / Z_2 recovery.
  - Gate 2: Zero-leakage & isotropic Gaussian null guard.
  - Exp 1: Transductive full-pool PCA 5-method x 3-encoder paired benchmark (R=20 splits)
           with exact paired-difference CIs and two-sided Wilcoxon tests.
  - Exp 2: Entropic GW regularization sensitivity, uniformity diagnostics, and Centroid-1st.

Usage:
  python3 -W error verify_transductive_ica_and_gw.py --selftest
  python3 verify_transductive_ica_and_gw.py --dir <DATA_DIR>
"""

import argparse
import os
import platform
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta as beta_dist
from scipy.stats import t as student_t
from scipy.stats import wilcoxon


# ==============================================================================
# 1. Exact Statistical & Geometry Helpers
# ==============================================================================

def student_t_ci95_half(vals) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    r = arr.size
    if r <= 1:
        return 0.0
    sd = float(np.std(arr, ddof=1))
    tcrit = float(student_t.ppf(0.975, df=r - 1))
    return tcrit * sd / np.sqrt(r)


def paired_diff_stats(a, b):
    """Return (mean_diff, ci95_half_t, p_ttest, p_wilcoxon) for paired a - b."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    r = diff.size
    mean_d = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if r > 1 else 0.0
    se = sd / np.sqrt(r) if r > 1 else 0.0
    ci = float(student_t.ppf(0.975, df=r - 1)) * se if r > 1 else 0.0
    if se <= 1e-15:
        p_t = 1.0 if abs(mean_d) <= 1e-15 else 0.0
    else:
        t_stat = abs(mean_d / se)
        p_t = float(2.0 * (1.0 - student_t.cdf(t_stat, df=r - 1)))
    if np.all(np.abs(diff) <= 1e-15):
        p_w = 1.0
    else:
        try:
            p_w = float(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            p_w = 1.0
    return mean_d, ci, p_t, p_w


def clopper_pearson_95(k: int, n: int):
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return lo, hi


def col_standardize_fit_apply(X_cal: np.ndarray, X_eval: np.ndarray):
    mu = np.mean(X_cal, axis=0, keepdims=True)
    sd = np.std(X_cal, axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X_cal - mu) / sd, (X_eval - mu) / sd


def whiten_fit_apply(X_cal: np.ndarray, X_eval: np.ndarray):
    mu = np.mean(X_cal, axis=0, keepdims=True)
    Xc = X_cal - mu
    Xe = X_eval - mu
    n = Xc.shape[0]
    C = (Xc.T @ Xc) / float(n)
    evals, evecs = np.linalg.eigh(C)
    evals = np.maximum(evals, 1e-10)
    W_inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
    return Xc @ W_inv_sqrt, Xe @ W_inv_sqrt


def pca_top_d(X: np.ndarray, d: int) -> np.ndarray:
    Xc = X - np.mean(X, axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :d] * S[:d]


def top1_retrieval_acc(X_B_eval: np.ndarray, X_k_eval: np.ndarray) -> float:
    B = X_B_eval / np.maximum(np.linalg.norm(X_B_eval, axis=1, keepdims=True), 1e-12)
    K = X_k_eval / np.maximum(np.linalg.norm(X_k_eval, axis=1, keepdims=True), 1e-12)
    sim = K @ B.T
    preds = np.argmax(sim, axis=1)
    return float(np.mean(preds == np.arange(B.shape[0])))


def sym_polar(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def procrustes_diagnostics(X_B: np.ndarray, X_k: np.ndarray):
    """Supervised post-hoc diagnostics ONLY (never inputs to zero-oracle solvers)."""
    d = X_B.shape[1]
    C = (X_B.T @ X_k) / float(X_B.shape[0])
    _, col_ind = linear_sum_assignment(-np.abs(C))
    s_pic = np.where(C[np.arange(d), col_ind] >= 0.0, 1.0, -1.0)
    Xk_pic = X_k[:, col_ind] * s_pic[None, :]
    U, _, Vt = np.linalg.svd(Xk_pic.T @ X_B)
    R_pic = U @ Vt
    eta_perm = float(np.sum(np.diag(R_pic) ** 2) / d)
    U0, _, Vt0 = np.linalg.svd(X_k.T @ X_B)
    R_od = U0 @ Vt0
    return eta_perm, col_ind, s_pic, R_od


def unit_profiles_from_D(D: np.ndarray, land_idx: np.ndarray, probe_idx: np.ndarray) -> np.ndarray:
    sub = D[np.ix_(probe_idx, land_idx)]
    sub = sub - np.mean(sub, axis=1, keepdims=True)
    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    return sub / np.maximum(norms, 1e-12)


def kappa3_matrix(U_B: np.ndarray, U_k: np.ndarray) -> float:
    G = U_B @ U_k.T
    return float(np.mean(G ** 3))


def centroid_dot_1st(U_B: np.ndarray, U_k: np.ndarray) -> float:
    """Standalone 1st-moment centroid polarity estimator <mean(U_B), mean(U_k)>."""
    mu_B = np.mean(U_B, axis=0)
    mu_k = np.mean(U_k, axis=0)
    return float(np.dot(mu_B, mu_k))


def coupling_uniformity_metrics(P: np.ndarray):
    """
    Exact coupling-matrix uniformity diagnostics for P in R^{n x n} (sum P = 1):
      - H_norm = (-sum P_ij ln P_ij) / ln(n^2)  in [0.5, 1.0] for doubly stochastic P
        (0.500 = exact permutation matrix; 1.000 = exact uniform (1/n^2) 11^T)
      - L1_unif = 0.5 * ||P - P_unif||_1 in [0, 1]
        (0.000 = exact uniform; 1 - 1/n = exact permutation matrix)
    """
    n1, n2 = P.shape
    P_safe = np.clip(P, 0.0, 1.0)
    P_safe = P_safe / np.maximum(np.sum(P_safe), 1e-300)
    mask = P_safe > 1e-300
    H = -float(np.sum(P_safe[mask] * np.log(P_safe[mask])))
    H_norm = H / float(np.log(n1 * n2))
    P_unif = np.full((n1, n2), 1.0 / float(n1 * n2))
    L1_unif = 0.5 * float(np.sum(np.abs(P_safe - P_unif)))
    return H_norm, L1_unif


# ==============================================================================
# 2. Zero-Oracle Cubic S_d x Z_2^d Alignment Solver
# ==============================================================================

def empirical_cubic_tensor(X: np.ndarray) -> np.ndarray:
    return np.einsum("ia,ib,ic->abc", X, X, X) / float(X.shape[0])


def two_body_slice_matrix(T: np.ndarray) -> np.ndarray:
    d = T.shape[0]
    idx = np.arange(d)
    return T[:, idx, idx]


def solve_z2d_given_perm(T_B: np.ndarray, T_k: np.ndarray, pi: np.ndarray, max_sweeps: int = 20):
    d = T_B.shape[0]
    Tk_p = T_k[np.ix_(pi, pi, pi)]
    M_B = two_body_slice_matrix(T_B)
    M_k = two_body_slice_matrix(Tk_p)
    W = np.full((d, d), 3.0)
    np.fill_diagonal(W, 1.0)
    h_lin = np.sum(W * M_B * M_k, axis=1)
    s = np.where(h_lin >= 0.0, 1.0, -1.0)

    C_mat = T_B * Tk_p
    for a in range(d):
        C_mat[a, a, :] = 0.0
        C_mat[a, :, a] = 0.0
        C_mat[:, a, a] = 0.0

    for _ in range(max_sweeps):
        improved = False
        for a in range(d):
            quad_a = float(s @ C_mat[a] @ s)
            contrib = s[a] * (h_lin[a] + 3.0 * quad_a)
            if -2.0 * contrib > 1e-12:
                s[a] = -s[a]
                improved = True
        if not improved:
            break

    obj = float(np.sum(h_lin * s) + np.einsum("a,b,c,abc->", s, s, s, C_mat))
    return s, obj


def faq_qap_match(A: np.ndarray, B: np.ndarray, init_P: np.ndarray = None, max_iter: int = 25) -> np.ndarray:
    d = A.shape[0]
    P = np.full((d, d), 1.0 / d) if init_P is None else init_P.astype(np.float64).copy()
    for _ in range(max_iter):
        grad = A @ P @ B.T + A.T @ P @ B
        row_ind, col_ind = linear_sum_assignment(-grad)
        Q = np.zeros((d, d))
        Q[row_ind, col_ind] = 1.0
        D = Q - P
        AD = A @ D
        DB = D @ B
        AP = A @ P
        PB = P @ B
        a_coef = float(np.sum(AD * (D @ B)))
        b_coef = float(np.sum(AP * DB) + np.sum(AD * PB))
        if a_coef < -1e-12:
            alpha = float(np.clip(-b_coef / (2.0 * a_coef), 0.0, 1.0))
        else:
            alpha = 1.0 if (a_coef + b_coef) > 0.0 else 0.0
        P_new = P + alpha * D
        if np.max(np.abs(P_new - P)) < 1e-8:
            P = P_new
            break
        P = P_new
    _, col_ind = linear_sum_assignment(-P)
    return col_ind


def refine_sd_z2d_2opt(T_B: np.ndarray, T_k: np.ndarray, pi_init: np.ndarray, max_rounds: int = 12):
    d = T_B.shape[0]
    pi = pi_init.copy()
    s, best_obj = solve_z2d_given_perm(T_B, T_k, pi)
    for _ in range(max_rounds):
        improved = False
        best_pair = None
        best_cand = None
        for i in range(d):
            for j in range(i + 1, d):
                pi_try = pi.copy()
                pi_try[i], pi_try[j] = pi_try[j], pi_try[i]
                s_try, obj_try = solve_z2d_given_perm(T_B, T_k, pi_try)
                if obj_try > best_obj + 1e-12:
                    best_obj = obj_try
                    best_pair = (i, j)
                    best_cand = (pi_try, s_try)
                    improved = True
        if not improved or best_pair is None:
            break
        pi, s = best_cand
    return pi, s, best_obj


def solve_cubic_sd_z2d(X_B_cal: np.ndarray, X_k_cal: np.ndarray):
    T_B = empirical_cubic_tensor(X_B_cal)
    T_k = empirical_cubic_tensor(X_k_cal)
    M_B = np.abs(two_body_slice_matrix(T_B))
    M_k = np.abs(two_body_slice_matrix(T_k))
    d = M_B.shape[0]

    def _sig_mat(M):
        diag = np.diag(M)[:, None]
        row_s = np.sort(M, axis=1)[:, ::-1]
        col_s = np.sort(M, axis=0)[::-1, :].T
        feat = np.hstack([diag, row_s, col_s])
        mu = np.mean(feat, axis=0, keepdims=True)
        sd = np.std(feat, axis=0, keepdims=True)
        sd = np.where(sd < 1e-12, 1.0, sd)
        return (feat - mu) / sd

    SB, Sk = _sig_mat(M_B), _sig_mat(M_k)
    cost = np.sum((SB[:, None, :] - Sk[None, :, :]) ** 2, axis=2)
    _, pi_sig = linear_sum_assignment(cost)

    candidates = [np.arange(d), pi_sig]
    P_sig = np.zeros((d, d))
    P_sig[np.arange(d), pi_sig] = 1.0
    candidates.append(faq_qap_match(M_B, M_k, init_P=None))
    candidates.append(faq_qap_match(M_B, M_k, init_P=0.5 * P_sig + 0.5 / d))

    seen = set()
    best_pi, best_s, best_obj = None, None, -np.inf
    for pi0 in candidates:
        key = tuple(pi0.tolist())
        if key in seen:
            continue
        seen.add(key)
        pi_ref, s_ref, obj_ref = refine_sd_z2d_2opt(T_B, T_k, pi0)
        if obj_ref > best_obj:
            best_obj = obj_ref
            best_pi = pi_ref
            best_s = s_ref
    return best_pi, best_s, best_obj


# ==============================================================================
# 3. Orthogonal Cumulant Diagonalization (Skew-3rd & Kurt-4th) + FastICA
# ==============================================================================

def _jacobi_single_start(Z: np.ndarray, W0: np.ndarray, order: int = 3, max_sweeps: int = 25, tol: float = 1e-6):
    d = Z.shape[1]
    W = W0.copy()
    Y = Z @ W
    thetas = np.linspace(-np.pi / 4.0, np.pi / 4.0, 91)
    cs = np.cos(thetas)
    sn = np.sin(thetas)
    if order == 3:
        c3, c2s, cs2, s3 = cs ** 3, 3.0 * (cs ** 2) * sn, 3.0 * cs * (sn ** 2), sn ** 3
    else:
        c4 = cs ** 4
        c3s = 4.0 * (cs ** 3) * sn
        c2s2 = 6.0 * (cs ** 2) * (sn ** 2)
        cs3 = 4.0 * cs * (sn ** 3)
        s4 = sn ** 4

    for _ in range(max_sweeps):
        max_rot = 0.0
        for a in range(d):
            for b in range(a + 1, d):
                ya = Y[:, a]
                yb = Y[:, b]
                if order == 3:
                    ya2 = ya * ya
                    yb2 = yb * yb
                    m30 = float(np.mean(ya2 * ya))
                    m21 = float(np.mean(ya2 * yb))
                    m12 = float(np.mean(ya * yb2))
                    m03 = float(np.mean(yb2 * yb))
                    cur = m30 * m30 + m03 * m03
                    ta = c3 * m30 + c2s * m21 + cs2 * m12 + s3 * m03
                    tb = -s3 * m30 + cs2 * m21 - c2s * m12 + c3 * m03
                    vals = ta * ta + tb * tb
                else:
                    ya2 = ya * ya
                    yb2 = yb * yb
                    m40 = float(np.mean(ya2 * ya2))
                    m31 = float(np.mean(ya2 * ya * yb))
                    m22 = float(np.mean(ya2 * yb2))
                    m13 = float(np.mean(ya * yb2 * yb))
                    m04 = float(np.mean(yb2 * yb2))
                    cur = (m40 - 3.0) ** 2 + (m04 - 3.0) ** 2
                    ka = c4 * m40 + c3s * m31 + c2s2 * m22 + cs3 * m13 + s4 * m04 - 3.0
                    kb = s4 * m40 - cs3 * m31 + c2s2 * m22 - c3s * m13 + c4 * m04 - 3.0
                    vals = ka * ka + kb * kb
                idx = int(np.argmax(vals))
                if vals[idx] > cur + 1e-12:
                    t_star = thetas[idx]
                    lo = max(-np.pi / 4.0, t_star - np.pi / 180.0)
                    hi = min(np.pi / 4.0, t_star + np.pi / 180.0)
                    fine = np.linspace(lo, hi, 25)
                    fc, fs = np.cos(fine), np.sin(fine)
                    if order == 3:
                        ta_f = (fc ** 3) * m30 + 3.0 * (fc ** 2) * fs * m21 + 3.0 * fc * (fs ** 2) * m12 + (fs ** 3) * m03
                        tb_f = -(fs ** 3) * m30 + 3.0 * fc * (fs ** 2) * m21 - 3.0 * (fc ** 2) * fs * m12 + (fc ** 3) * m03
                        fvals = ta_f * ta_f + tb_f * tb_f
                    else:
                        ka_f = (fc ** 4) * m40 + 4.0 * (fc ** 3) * fs * m31 + 6.0 * (fc ** 2) * (fs ** 2) * m22 + 4.0 * fc * (fs ** 3) * m13 + (fs ** 4) * m04 - 3.0
                        kb_f = (fs ** 4) * m40 - 4.0 * fc * (fs ** 3) * m31 + 6.0 * (fc ** 2) * (fs ** 2) * m22 - 4.0 * (fc ** 3) * fs * m13 + (fc ** 4) * m04 - 3.0
                        fvals = ka_f * ka_f + kb_f * kb_f
                    fidx = int(np.argmax(fvals))
                    t_best = float(fine[fidx])
                    if abs(t_best) > tol:
                        c, s = np.cos(t_best), np.sin(t_best)
                        Y_a_new = c * ya + s * yb
                        Y_b_new = -s * ya + c * yb
                        Y[:, a] = Y_a_new
                        Y[:, b] = Y_b_new
                        W_a_new = c * W[:, a] + s * W[:, b]
                        W_b_new = -s * W[:, a] + c * W[:, b]
                        W[:, a] = W_a_new
                        W[:, b] = W_b_new
                        max_rot = max(max_rot, abs(t_best))
        if max_rot < tol:
            break

    if order == 3:
        obj = float(np.sum(np.mean(Y ** 3, axis=0) ** 2))
    else:
        obj = float(np.sum((np.mean(Y ** 4, axis=0) - 3.0) ** 2))
    return W, obj


def make_shared_ortho_starts(d: int, n_starts: int = 3, seed: int = 0):
    """Identical deterministic orthogonal initializations shared across all iterative baselines."""
    rng = np.random.default_rng(seed)
    starts = [np.eye(d)]
    for _ in range(1, n_starts):
        starts.append(sym_polar(rng.normal(size=(d, d))))
    return starts


def fit_ortho_cumulant_basis(Z: np.ndarray, starts: list, order: int = 3, max_sweeps: int = 25, tol: float = 1e-6):
    best_W, best_obj = None, -np.inf
    for W0 in starts:
        W, obj = _jacobi_single_start(Z, W0, order=order, max_sweeps=max_sweeps, tol=tol)
        if obj > best_obj:
            best_W, best_obj = W, obj
    return best_W


def fit_fastica_basis(Z: np.ndarray, starts: list, nonlinearity: str = "tanh", max_iter: int = 200, tol: float = 1e-6):
    n = Z.shape[0]
    best_W, best_score = None, -np.inf
    for W0 in starts:
        W = W0.copy()
        for _ in range(max_iter):
            Y = Z @ W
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
            if lim < tol:
                break
        Y = Z @ W
        if nonlinearity == "tanh":
            score = float(np.sum((np.mean(np.log(np.cosh(np.clip(Y, -20.0, 20.0))), axis=0) - 0.3745672075) ** 2))
        else:
            score = float(np.sum((np.mean(Y ** 4, axis=0) - 3.0) ** 2))
        if score > best_score:
            best_score = score
            best_W = W
    return best_W


# ==============================================================================
# 4. Entropic Gromov-Wasserstein
# ==============================================================================

def _sinkhorn_log(cost: np.ndarray, eps: float, n_iter: int = 50) -> np.ndarray:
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
    n1, n2 = C1.shape[0], C2.shape[0]
    A = C1 / max(float(np.max(np.abs(C1))), 1e-12)
    B = C2 / max(float(np.max(np.abs(C2))), 1e-12)
    A2, B2 = A ** 2, B ** 2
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


def load_text_cache(data_dir: str):
    fp = os.path.join(data_dir, "_cache_v26_text_20ng_500.npz")
    if not os.path.exists(fp):
        return None
    z = np.load(fp, allow_pickle=True)
    return {k: z[k].astype(np.float64) for k in ("BGE", "E5", "MiniLM", "GTE") if k in z.keys()}


# ==============================================================================
# 5. Self-Enforcing Oracle Gates (Gates 0-2)
# ==============================================================================

def run_oracle_gates():
    print("=" * 100)
    print("SELF-ENFORCING ORACLE GATES ( Thm 3(4) Audit, GW Uniformity Identities, Null Guard)")
    print("=" * 100)

    # Gate 0: Exact d=3 counterexample proving fixed-order Cubic-Ref is NOT S_d-equivariant,
    #         plus Z_2^d equivariance verification away from zero-margin ties (h_tilde_a != 0).
    h, M = 1.0, 2.0

    def _cubic_ref_toy(h_vec, M_val):
        s = np.where(h_vec >= 0.0, 1.0, -1.0)
        for _ in range(10):
            changed = False
            for a in range(3):
                # F(s) = sum h_a s_a - M s_1 s_2 s_3
                f_cur = float(np.dot(h_vec, s) - M_val * s[0] * s[1] * s[2])
                s_try = s.copy()
                s_try[a] = -s_try[a]
                f_try = float(np.dot(h_vec, s_try) - M_val * s_try[0] * s_try[1] * s_try[2])
                if f_try > f_cur + 1e-12:
                    s = s_try
                    changed = True
            if not changed:
                break
        return s

    s_orig = _cubic_ref_toy(np.array([h, h, h]), M)
    # Permute axes (1, 2): execute fixed-order Cubic-Ref, then unpermute
    P_12 = np.array([1, 0, 2])
    s_perm = _cubic_ref_toy(np.array([h, h, h])[P_12], M)[P_12]
    assert np.array_equal(s_orig, np.array([-1.0, 1.0, 1.0])), f"Unexpected s_orig={s_orig}"
    assert np.array_equal(s_perm, np.array([1.0, -1.0, 1.0])), f"Unexpected s_perm={s_perm}"

    # Verify exact Z_2^d equivariance away from zero-margin ties
    rng = np.random.default_rng(3101)
    Z_base = rng.gamma(shape=1.5, scale=1.0, size=(120, 6)) - 1.5
    Z_base, _ = col_standardize_fit_apply(Z_base, Z_base)
    T_B = empirical_cubic_tensor(Z_base)
    s_true = np.array([1.0, -1.0, 1.0, -1.0, -1.0, 1.0])
    T_k = empirical_cubic_tensor(Z_base * s_true[None, :])
    s_rec, _ = solve_z2d_given_perm(T_B, T_k, np.arange(6))
    assert np.array_equal(s_rec, s_true), f"Z_2^d equivariance failed: {s_rec} vs {s_true}"
    print(f"  [Gate 0] Thm 3(4) Counterexample (orig={s_orig.astype(int).tolist()} != perm={s_perm.astype(int).tolist()}) "
          f"& Non-Degenerate Z_2^6 Equivariance (100.0%) -> PASS")

    # Gate 1: Coupling uniformity identities + noiseless recovery
    n_g = 32
    P_unif = np.full((n_g, n_g), 1.0 / (n_g * n_g))
    P_perm = np.eye(n_g) / float(n_g)
    H_u, L1_u = coupling_uniformity_metrics(P_unif)
    H_p, L1_p = coupling_uniformity_metrics(P_perm)
    assert abs(H_u - 1.0) < 1e-12 and abs(L1_u - 0.0) < 1e-12
    assert abs(H_p - 0.5) < 1e-12 and abs(L1_p - (1.0 - 1.0 / n_g)) < 1e-12

    Z_sk = rng.gamma(shape=1.0, scale=1.0, size=(240, 6)) - 1.0
    Z_sk, _ = whiten_fit_apply(Z_sk, Z_sk)
    R_haar = sym_polar(rng.normal(size=(6, 6)))
    Z_rot = Z_sk[rng.permutation(240)] @ R_haar
    starts6 = make_shared_ortho_starts(6, n_starts=3, seed=3102)
    W_B = fit_ortho_cumulant_basis(Z_sk, starts6, order=3)
    W_k = fit_ortho_cumulant_basis(Z_rot, starts6, order=3)
    pi_hat, s_hat, _ = solve_cubic_sd_z2d(Z_sk @ W_B, Z_rot @ W_k)
    id_sk = top1_retrieval_acc(Z_sk @ W_B, ((Z_sk @ R_haar) @ W_k)[:, pi_hat] * s_hat[None, :])
    assert id_sk == 1.0, f"Noiseless Skew-3rd failed: {id_sk}"
    print(f"  [Gate 1] GW Uniformity Identities (H_unif={H_u:.4f}, H_perm={H_p:.4f}, L1_unif={L1_u:.4f}) "
          f"& Noiseless O(6) Skew-3rd (ID={100*id_sk:.1f}%) -> PASS")

    # Gate 2: Isotropic Gaussian Null Guard
    G_B = rng.normal(size=(240, 8))
    G_k = rng.normal(size=(240, 8))
    B_cal, B_ev = whiten_fit_apply(G_B[:120], G_B[120:])
    K_cal, K_ev = whiten_fit_apply(G_k[:120], G_k[120:])
    pi_n, s_n, _ = solve_cubic_sd_z2d(B_cal, K_cal)
    id_null = top1_retrieval_acc(B_ev, K_ev[:, pi_n] * s_n[None, :])
    assert id_null < 0.08, f"Null guard failed: {id_null}"
    print(f"  [Gate 2] Zero-Leakage & Isotropic Gaussian Null Guard (Eval ID={100*id_null:.1f}%, chance={100/120:.2f}%) -> PASS")


# ==============================================================================
# 6. Exp 1: Complete 5-Method x 3-Pair Paired ICA/Cumulant Benchmark (R=20)
# ==============================================================================

def run_exp1_complete_paired_ica(text_data: dict, reps: int = 20, d: int = 14, n_starts: int = 3):
    print("\n" + "=" * 116)
    print(f"  EXP 1: COMPLETE 5-METHOD x 3-PAIR PAIRED ICA/CUMULANT BENCHMARK (384D Text, d={d}, Reg B, R={reps} paired splits)")
    print(f"  Shared Protocol: identical splits, identical {n_starts}-start ortho init (I_d + {n_starts-1} Haar), tol=1e-6, max_iter=200/sweeps=25")
    print("=" * 116)
    print(f"  {'Pair':<12} | {'Method':<13} | {'eta_perm':>8} | {'0-Orc ID% +/- t19CI':>21} | {'pi_c ID%':>8} | {'O(d)Ceil':>8} | {'ms':>7}")
    print("  " + "-" * 108)

    X_B_full = pca_top_d(text_data["BGE"], d)
    n_tot = X_B_full.shape[0]
    n_cal = n_tot // 2
    methods = ["PCA", "FastICA-tanh", "FastICA-cube", "Kurt-4th", "Skew-3rd"]
    paired_records = {}

    for src_name in ("GTE", "E5", "MiniLM"):
        pair_label = f"{src_name}->BGE"
        X_k_full = pca_top_d(text_data[src_name], d)
        res = {m: {"eta": [], "z0": [], "pic": [], "ceil": [], "ms": []} for m in methods}

        for r in range(reps):
            rng = np.random.default_rng(31000 + 100 * ("GTE", "E5", "MiniLM").index(src_name) + r)
            perm_all = rng.permutation(n_tot)
            cal_idx = perm_all[:n_cal]
            eval_idx = perm_all[n_cal:]
            perm_k_cal = rng.permutation(n_cal)

            B_cal_w, B_ev_w = whiten_fit_apply(X_B_full[cal_idx], X_B_full[eval_idx])
            K_cal_w_aligned, K_ev_w = whiten_fit_apply(X_k_full[cal_idx], X_k_full[eval_idx])
            K_cal_w_unlab = K_cal_w_aligned[perm_k_cal]

            starts_B = make_shared_ortho_starts(d, n_starts=n_starts, seed=41000 + r)
            starts_k = make_shared_ortho_starts(d, n_starts=n_starts, seed=42000 + r)

            for m in methods:
                t0 = time.perf_counter()
                if m == "PCA":
                    W_B = np.eye(d)
                    W_k = np.eye(d)
                elif m == "FastICA-tanh":
                    W_B = fit_fastica_basis(B_cal_w, starts_B, nonlinearity="tanh", max_iter=200, tol=1e-6)
                    W_k = fit_fastica_basis(K_cal_w_unlab, starts_k, nonlinearity="tanh", max_iter=200, tol=1e-6)
                elif m == "FastICA-cube":
                    W_B = fit_fastica_basis(B_cal_w, starts_B, nonlinearity="cube", max_iter=200, tol=1e-6)
                    W_k = fit_fastica_basis(K_cal_w_unlab, starts_k, nonlinearity="cube", max_iter=200, tol=1e-6)
                elif m == "Kurt-4th":
                    W_B = fit_ortho_cumulant_basis(B_cal_w, starts_B, order=4, max_sweeps=25, tol=1e-6)
                    W_k = fit_ortho_cumulant_basis(K_cal_w_unlab, starts_k, order=4, max_sweeps=25, tol=1e-6)
                elif m == "Skew-3rd":
                    W_B = fit_ortho_cumulant_basis(B_cal_w, starts_B, order=3, max_sweeps=25, tol=1e-6)
                    W_k = fit_ortho_cumulant_basis(K_cal_w_unlab, starts_k, order=3, max_sweeps=25, tol=1e-6)

                B_c = B_cal_w @ W_B
                K_c_unlab = K_cal_w_unlab @ W_k
                B_e = B_ev_w @ W_B
                K_e = K_ev_w @ W_k

                pi_hat, s_hat, _ = solve_cubic_sd_z2d(B_c, K_c_unlab)
                elapsed_ms = 1000.0 * (time.perf_counter() - t0)

                z0_acc = 100.0 * top1_retrieval_acc(B_e, K_e[:, pi_hat] * s_hat[None, :])

                # Post-hoc supervised diagnostics ONLY (never inputs to solver)
                K_c_aligned = K_cal_w_aligned @ W_k
                eta_p, pi_c, s_pic, R_od = procrustes_diagnostics(B_c, K_c_aligned)
                pic_acc = 100.0 * top1_retrieval_acc(B_e, K_e[:, pi_c] * s_pic[None, :])
                ceil_acc = 100.0 * top1_retrieval_acc(B_e, K_e @ R_od)

                res[m]["eta"].append(eta_p)
                res[m]["z0"].append(z0_acc)
                res[m]["pic"].append(pic_acc)
                res[m]["ceil"].append(ceil_acc)
                res[m]["ms"].append(elapsed_ms)

        paired_records[pair_label] = res
        for idx_m, m in enumerate(methods):
            lbl = pair_label if idx_m == 0 else ""
            eta_m = float(np.mean(res[m]["eta"]))
            z0_m = float(np.mean(res[m]["z0"]))
            z0_ci = student_t_ci95_half(res[m]["z0"])
            pic_m = float(np.mean(res[m]["pic"]))
            ceil_m = float(np.mean(res[m]["ceil"]))
            ms_m = float(np.mean(res[m]["ms"]))
            print(f"  {lbl:<12} | {m:<13} | {eta_m:8.3f} | {z0_m:7.1f} +/- {z0_ci:5.1f}%   | {pic_m:7.1f}% | {ceil_m:7.1f}% | {ms_m:7.1f}")
        print("  " + "-" * 108)

    # Paired-Difference Table: Skew-3rd minus each baseline on identical splits
    print("\n  PAIRED DIFFERENCES (Skew-3rd minus Baseline on Identical R=20 Splits; Zero-Oracle ID% & Post-Hoc pi_c ID%)")
    print(f"  {'Pair':<12} | {'Comparison':<24} | {'Delta 0-Orc (+/-t19CI)':>24} | {'p_t':>8} | {'p_Wilc':>8} | {'Delta pi_c (+/-t19CI)':>22}")
    print("  " + "-" * 110)
    for pair_label in ("GTE->BGE", "E5->BGE", "MiniLM->BGE"):
        res = paired_records[pair_label]
        for idx_b, b in enumerate(["PCA", "FastICA-tanh", "FastICA-cube", "Kurt-4th"]):
            lbl = pair_label if idx_b == 0 else ""
            d_z0, ci_z0, p_t, p_w = paired_diff_stats(res["Skew-3rd"]["z0"], res[b]["z0"])
            d_pic, ci_pic, _, _ = paired_diff_stats(res["Skew-3rd"]["pic"], res[b]["pic"])
            print(f"  {lbl:<12} | Skew-3rd - {b:<13} | {d_z0:+7.1f} +/- {ci_z0:5.1f}%      | {p_t:8.4f} | {p_w:8.4f} | {d_pic:+7.1f} +/- {ci_pic:5.1f}%")
        print("  " + "-" * 110)


# ==============================================================================
# 7. Exp 2: GW Regularization Sensitivity + Coupling Uniformity + Centroid-1st
# ==============================================================================

def run_exp2_gw_uniformity_and_centroid(text_data: dict, reps: int = 20):
    print("\n" + "=" * 116)
    print(f"  EXP 2: ENTROPIC GW UNIFORMITY DIAGNOSTICS & STANDALONE CENTROID-1ST BASELINE (Text GTE->BGE, m=64, n=48, R={reps})")
    print("  H_norm = H(P*)/ln(n^2) [0.500=perm, 1.000=uniform];  L1_unif = 0.5*||P* - P_unif||_1 [0.000=uniform]")
    print("=" * 116)
    print(f"  {'Reg':<4} | {'Method / eps':<18} | {'SignAcc% [95% CP CI]':>24} | {'H_norm(P*)':>10} | {'L1_unif':>9} | {'ms':>8} | {'Speedup':>8}")
    print("  " + "-" * 102)

    X_B = text_data["BGE"]
    X_k = text_data["GTE"]
    D_B = pairwise_euclid(X_B)
    D_k = pairwise_euclid(X_k)
    n_tot = X_B.shape[0]
    m_land, n_cal = 64, 48
    eps_list = [0.002, 0.005, 0.02, 0.05]

    for regime in ("A", "B"):
        hits = {"k3": 0, "c1": 0}
        times_ms = {"k3": [], "c1": []}
        for eps in eps_list:
            hits[eps] = 0
            times_ms[eps] = []
        h_norms = {eps: [] for eps in eps_list}
        l1_unifs = {eps: [] for eps in eps_list}

        for r in range(reps):
            rng = np.random.default_rng(51000 + (0 if regime == "A" else 1000) + r)
            perm = rng.permutation(n_tot)
            land_idx = perm[:m_land]
            if regime == "A":
                cal_B_idx = perm[m_land:m_land + n_cal]
                cal_k_idx = perm[m_land + n_cal:m_land + 2 * n_cal]
            else:
                cal_B_idx = perm[m_land:m_land + n_cal]
                cal_k_idx = cal_B_idx[rng.permutation(n_cal)]

            U_B = unit_profiles_from_D(D_B, land_idx, cal_B_idx)
            U_k = unit_profiles_from_D(D_k, land_idx, cal_k_idx)
            true_sign = 1.0 if (r % 2 == 0) else -1.0
            U_k_obs = true_sign * U_k

            # Ours (k3)
            t0 = time.perf_counter()
            s_k3 = 1.0 if kappa3_matrix(U_B, U_k_obs) >= 0.0 else -1.0
            times_ms["k3"].append(1000.0 * (time.perf_counter() - t0))
            if s_k3 == true_sign:
                hits["k3"] += 1

            # Standalone 1st-moment Centroid baseline
            t0 = time.perf_counter()
            s_c1 = 1.0 if centroid_dot_1st(U_B, U_k_obs) >= 0.0 else -1.0
            times_ms["c1"].append(1000.0 * (time.perf_counter() - t0))
            if s_c1 == true_sign:
                hits["c1"] += 1

            # Entropic GW across epsilons
            C_B = pairwise_euclid(U_B)
            C_k = pairwise_euclid(U_k_obs)
            for eps in eps_list:
                t0 = time.perf_counter()
                P_gw = entropic_gw_coupling(C_B, C_k, eps_target=eps, outer_iters=25)
                score_gw = float(np.sum(P_gw * (U_B @ U_k_obs.T)))
                s_gw = 1.0 if score_gw >= 0.0 else -1.0
                times_ms[eps].append(1000.0 * (time.perf_counter() - t0))
                if s_gw == true_sign:
                    hits[eps] += 1
                hn, l1u = coupling_uniformity_metrics(P_gw)
                h_norms[eps].append(hn)
                l1_unifs[eps].append(l1u)

        base_ms = float(np.mean(times_ms["k3"]))
        for key, name in [("k3", "Ours (k3)"), ("c1", "Centroid-1st")]:
            acc = 100.0 * hits[key] / reps
            lo, hi = clopper_pearson_95(hits[key], reps)
            ms_m = float(np.mean(times_ms[key]))
            sp = f"{ms_m / max(base_ms, 1e-6):.2f}x"
            print(f"  {regime:<4} | {name:<18} | {acc:5.1f}% [{100*lo:5.1f}%, {100*hi:5.1f}%] | {'---':>10} | {'---':>9} | {ms_m:8.3f} | {sp:>8}")
        for eps in eps_list:
            acc = 100.0 * hits[eps] / reps
            lo, hi = clopper_pearson_95(hits[eps], reps)
            ms_m = float(np.mean(times_ms[eps]))
            hn_m = float(np.mean(h_norms[eps]))
            l1_m = float(np.mean(l1_unifs[eps]))
            sp = f"{ms_m / max(base_ms, 1e-6):.0f}x"
            print(f"  {regime:<4} | GW eps={eps:<11.3f} | {acc:5.1f}% [{100*lo:5.1f}%, {100*hi:5.1f}%] | {hn_m:10.4f} | {l1_m:9.4f} | {ms_m:8.2f} | {sp:>8}")
        print("  " + "-" * 102)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, default=".", help="Directory containing real data caches")
    parser.add_argument("--selftest", action="store_true", help="Run only self-enforcing oracle gates")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print(f"Platform: {platform.system()} {platform.release()} | CPU: {platform.processor()} | "
          f"Python {platform.python_version()} | NumPy {np.__version__} | SciPy {__import__('scipy').__version__}")

    run_oracle_gates()
    if args.selftest:
        print(f"\nSELFTEST PASSED IN {time.perf_counter() - t_start:.2f}s.")
        return

    data_dir = os.path.abspath(args.dir)
    print("\n" + "=" * 100)
    print(f"LOADING TEXT CACHE FROM: {data_dir}")
    print("=" * 100)
    text_data = load_text_cache(data_dir)
    if text_data is None:
        print("  [ERROR] _cache_v26_text_20ng_500.npz not found in --dir.")
        return
    print(f"  [Loader] text loaded keys={list(text_data.keys())} shape={next(iter(text_data.values())).shape}")

    run_exp1_complete_paired_ica(text_data, reps=20, d=14, n_starts=3)
    run_exp2_gw_uniformity_and_centroid(text_data, reps=20)
    print(f"\nALL TRANSDUCTIVE ICA & GW BENCHMARKS COMPLETED IN {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()