#!/usr/bin/env python3
r"""
verify_inductive_pca_and_bootstrap.py
=========================================
Standalone verification script for Table 11 (Part C) and Table 17 (Part B):
  - Gate 0: 4-stage strictly inductive calibration-only PCA isolation gate (1e6 eval shock).
  - Gate 1: Exact closed-form global 1D Givens-plane Jacobi (Skew-3rd & Kurt-4th) +
            degenerate edge-case unit tests.
  - Gate 2: End-to-end weighted cluster bootstrap & weighted Top-1 unit tests.
  - Gate 3: Noiseless Z_2 & isotropic Gaussian null guard.
  - Fail-closed cache loader (allow_pickle=False, strict schema validation; exits with
    status 2 when real-data caches are absent without --selftest).
  - Exp 1: Strictly inductive calibration-only PCA 5x3 paired benchmark (20 shared splits,
           Holm-Bonferroni p_Holm).
  - Exp 2: 1,000-resample multiplicity-preserving leak-free cluster bootstrap.

Usage:
  python3 -W error verify_inductive_pca_and_bootstrap.py --selftest
  python3 verify_inductive_pca_and_bootstrap.py --dir <DATA_DIR>
"""

import argparse
import os
import platform
import sys
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student_t
from scipy.stats import wilcoxon


# ==============================================================================
# 1. Statistical & Strictly Inductive Geometry Helpers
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


def holm_bonferroni(pvals):
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()


def pca_fit_transform_inductive(E_cal: np.ndarray, E_eval: np.ndarray, d: int):
    """
    Strictly inductive PCA: center and fit top-d right singular vectors ONLY on E_cal,
    then project E_cal and E_eval onto V_d. Zero eval covariates enter the basis fit.
    """
    mu = np.mean(E_cal, axis=0, keepdims=True)
    Ec = E_cal - mu
    Ee = E_eval - mu
    _, _, Vt = np.linalg.svd(Ec, full_matrices=False)
    V_d = Vt[:d].T  # (D, d)
    return Ec @ V_d, Ee @ V_d, V_d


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


def top1_retrieval_acc(X_B_eval: np.ndarray, X_k_eval: np.ndarray, weights: np.ndarray = None) -> float:
    B = X_B_eval / np.maximum(np.linalg.norm(X_B_eval, axis=1, keepdims=True), 1e-12)
    K = X_k_eval / np.maximum(np.linalg.norm(X_k_eval, axis=1, keepdims=True), 1e-12)
    sim = K @ B.T
    preds = np.argmax(sim, axis=1)
    hits = (preds == np.arange(B.shape[0])).astype(np.float64)
    if weights is None:
        return float(np.mean(hits))
    w = np.asarray(weights, dtype=np.float64)
    return float(np.sum(w * hits) / np.maximum(np.sum(w), 1e-12))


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
    return float(np.dot(np.mean(U_B, axis=0), np.mean(U_k, axis=0)))


def offdiag_corr(G1: np.ndarray, G2: np.ndarray) -> float:
    m = G1.shape[0]
    mask = ~np.eye(m, dtype=bool)
    v1 = G1[mask]
    v2 = G2[mask]
    v1 = v1 - np.mean(v1)
    v2 = v2 - np.mean(v2)
    denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    return 0.0 if denom < 1e-12 else float(np.dot(v1, v2) / denom)


def pairwise_euclid(X: np.ndarray) -> np.ndarray:
    sq = np.sum(X ** 2, axis=1, keepdims=True)
    D2 = np.maximum(sq + sq.T - 2.0 * (X @ X.T), 0.0)
    return np.sqrt(D2)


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


# ==============================================================================
# 2. Zero-Oracle Cubic S_d x Z_2^d Alignment Solver (With Convergence Flags)
# ==============================================================================

def empirical_cubic_tensor(X: np.ndarray) -> np.ndarray:
    return np.einsum("ia,ib,ic->abc", X, X, X) / float(X.shape[0])


def two_body_slice_matrix(T: np.ndarray) -> np.ndarray:
    d = T.shape[0]
    idx = np.arange(d)
    return T[:, idx, idx]


def solve_z2d_given_perm(T_B: np.ndarray, T_k: np.ndarray, pi: np.ndarray, max_sweeps: int = 20, return_info: bool = False):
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

    converged = False
    sweeps_used = 0
    for sw in range(1, max_sweeps + 1):
        sweeps_used = sw
        improved = False
        for a in range(d):
            quad_a = float(s @ C_mat[a] @ s)
            contrib = s[a] * (h_lin[a] + 3.0 * quad_a)
            if -2.0 * contrib > 1e-12:
                s[a] = -s[a]
                improved = True
        if not improved:
            converged = True
            break

    obj = float(np.sum(h_lin * s) + np.einsum("a,b,c,abc->", s, s, s, C_mat))
    if return_info:
        return s, obj, {"converged": converged, "sweeps": sweeps_used}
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


def refine_sd_z2d_2opt(T_B: np.ndarray, T_k: np.ndarray, pi_init: np.ndarray, max_rounds: int = 50, return_info: bool = False):
    d = T_B.shape[0]
    pi = pi_init.copy()
    s, best_obj, z2_inf = solve_z2d_given_perm(T_B, T_k, pi, return_info=True)
    all_z2_conv = bool(z2_inf["converged"])
    converged = False
    rounds_used = 0
    for rd in range(1, max_rounds + 1):
        rounds_used = rd
        improved = False
        best_pair = None
        best_cand = None
        for i in range(d):
            for j in range(i + 1, d):
                pi_try = pi.copy()
                pi_try[i], pi_try[j] = pi_try[j], pi_try[i]
                s_try, obj_try, z2_try = solve_z2d_given_perm(T_B, T_k, pi_try, return_info=True)
                all_z2_conv = all_z2_conv and bool(z2_try["converged"])
                if obj_try > best_obj + 1e-12:
                    best_obj = obj_try
                    best_pair = (i, j)
                    best_cand = (pi_try, s_try)
                    improved = True
        if not improved or best_pair is None:
            converged = True
            break
        pi, s = best_cand
    if return_info:
        return pi, s, best_obj, {"converged": converged, "rounds": rounds_used, "z2_converged": all_z2_conv}
    return pi, s, best_obj


def solve_cubic_sd_z2d(X_B_cal: np.ndarray, X_k_cal: np.ndarray, return_info: bool = False):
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
    best_info = None
    for pi0 in candidates:
        key = tuple(pi0.tolist())
        if key in seen:
            continue
        seen.add(key)
        pi_ref, s_ref, obj_ref, ref_info = refine_sd_z2d_2opt(T_B, T_k, pi0, return_info=True)
        if obj_ref > best_obj:
            best_obj = obj_ref
            best_pi = pi_ref
            best_s = s_ref
            best_info = ref_info
    if return_info:
        return best_pi, best_s, best_obj, best_info
    return best_pi, best_s, best_obj


# ==============================================================================
# 3. Exact Closed-Form Global 1D Givens-Plane Jacobi Cumulant Diagonalization + FastICA
# ==============================================================================

def exact_skew3_1d_theta(m30: float, m21: float, m12: float, m03: float):
    """
    Exact global maximizer of f_3(theta) = A(theta)^2 + B(theta)^2 on (-pi/4, pi/4].
    Since B(theta) = A(theta + pi/2), the 2*theta and 6*theta harmonics cancel identically:
        f_3(theta) = C_0 + C_4 cos(4*theta) + S_4 sin(4*theta),
    with exact global maximizer theta* = (1/4) * atan2(S_4, C_4) (unique on (-pi/4, pi/4]
    modulo pi/2 signed-axis-swap whenever C_4^2 + S_4^2 > 0; theta*=0 when C_4=S_4=0)
    and exact derivative f_3'(0) = 4 * S_4.
    """
    a1 = 0.75 * (m30 + m12)
    b1 = 0.75 * (m21 + m03)
    a3 = 0.25 * (m30 - 3.0 * m12)
    b3 = 0.25 * (3.0 * m21 - m03)
    C4 = 2.0 * (a1 * a3 - b1 * b3)
    S4 = 2.0 * (a1 * b3 + b1 * a3)
    C0 = a1 * a1 + b1 * b1 + a3 * a3 + b3 * b3
    amp = float(np.hypot(C4, S4))
    if amp < 1e-30:
        return 0.0, C0, 0.0
    th = 0.25 * float(np.arctan2(S4, C4))
    return th, C0 + amp, 4.0 * S4


def exact_kurt4_1d_theta(m40: float, m31: float, m22: float, m13: float, m04: float):
    """
    Exact global maximizer of f_4(theta) = (E[x'^4]-3)^2 + (E[y'^4]-3)^2 on [-pi/4, pi/4].
    In u = 4*theta in [-pi, pi], f_4(u) = A_0 + A_1 cos u + B_1 sin u + A_2 cos 2u + B_2 sin 2u.
    Weierstrass substitution t = tan(u/2) yields an exact degree-4 polynomial for f_4'(u) = 0
    (solved numerically in float64 via np.roots); evaluating all real roots plus u = pi
    gives the global maximizer on [-pi/4, pi/4].
    """
    b0 = 0.375 * (m40 + m04) + 0.75 * m22 - 3.0
    b2 = 0.5 * (m40 - m04)
    g2 = m31 + m13
    b4 = 0.125 * (m40 + m04) - 0.75 * m22
    g4 = 0.5 * (m31 - m13)

    A1 = 4.0 * b0 * b4 + (b2 * b2 - g2 * g2)
    B1 = 4.0 * b0 * g4 + 2.0 * b2 * g2
    A2 = b4 * b4 - g4 * g4
    B2 = 2.0 * b4 * g4
    grad0 = 4.0 * (B1 + 2.0 * B2)

    c4 = -B1 + 2.0 * B2
    c3 = -2.0 * A1 + 8.0 * A2
    c2 = -12.0 * B2
    c1 = -2.0 * A1 - 8.0 * A2
    c0 = B1 + 2.0 * B2

    cand_u = [0.0, np.pi]
    coeffs = np.array([c4, c3, c2, c1, c0], dtype=np.float64)
    nz = np.flatnonzero(np.abs(coeffs) > 1e-15)
    if len(nz) > 0:
        roots = np.roots(coeffs[nz[0]:])
        for r in roots:
            if abs(r.imag) < 1e-9:
                cand_u.append(2.0 * float(np.arctan(r.real)))

    best_th = 0.0
    best_val = -np.inf
    for u in cand_u:
        th = 0.25 * u
        while th > np.pi / 4.0:
            th -= np.pi / 2.0
        while th < -np.pi / 4.0:
            th += np.pi / 2.0
        c, s = np.cos(th), np.sin(th)
        ka = (c ** 4) * m40 + 4.0 * (c ** 3) * s * m31 + 6.0 * (c ** 2) * (s ** 2) * m22 + 4.0 * c * (s ** 3) * m13 + (s ** 4) * m04 - 3.0
        kb = (s ** 4) * m40 - 4.0 * c * (s ** 3) * m31 + 6.0 * (c ** 2) * (s ** 2) * m22 - 4.0 * (c ** 3) * s * m13 + (c ** 4) * m04 - 3.0
        val = ka * ka + kb * kb
        if val > best_val:
            best_val = val
            best_th = th
    return best_th, float(best_val), float(grad0)


def max_givens_plane_grad(Y: np.ndarray, order: int = 3) -> float:
    """Exact analytical max |dPhi/dtheta| at theta=0 across all d*(d-1)/2 Givens planes."""
    d = Y.shape[1]
    mg = 0.0
    for a in range(d):
        ya = Y[:, a]
        ya2 = ya * ya
        for b in range(a + 1, d):
            yb = Y[:, b]
            yb2 = yb * yb
            if order == 3:
                m30 = float(np.mean(ya2 * ya))
                m21 = float(np.mean(ya2 * yb))
                m12 = float(np.mean(ya * yb2))
                m03 = float(np.mean(yb2 * yb))
                _, _, g0 = exact_skew3_1d_theta(m30, m21, m12, m03)
            else:
                m40 = float(np.mean(ya2 * ya2))
                m31 = float(np.mean(ya2 * ya * yb))
                m22 = float(np.mean(ya2 * yb2))
                m13 = float(np.mean(ya * yb2 * yb))
                m04 = float(np.mean(yb2 * yb2))
                _, _, g0 = exact_kurt4_1d_theta(m40, m31, m22, m13, m04)
            if abs(g0) > mg:
                mg = abs(g0)
    return mg


def _jacobi_single_start_exact(Z: np.ndarray, W0: np.ndarray, order: int = 3, max_sweeps: int = 200, tol: float = 1e-10):
    """
    Cyclic exact closed-form global 1D Givens-plane maximization over all d*(d-1)/2 planes.
    Returns (W, obj, converged, sweeps_used, final_plane_grad), where converged indicates max |Delta theta| < tol (distinct from final_plane_grad).
    """
    d = Z.shape[1]
    W = W0.copy()
    Y = Z @ W
    converged = False
    sweeps_used = 0

    for sw in range(1, max_sweeps + 1):
        sweeps_used = sw
        max_rot = 0.0
        for a in range(d):
            for b in range(a + 1, d):
                ya = Y[:, a]
                yb = Y[:, b]
                ya2 = ya * ya
                yb2 = yb * yb
                if order == 3:
                    m30 = float(np.mean(ya2 * ya))
                    m21 = float(np.mean(ya2 * yb))
                    m12 = float(np.mean(ya * yb2))
                    m03 = float(np.mean(yb2 * yb))
                    cur = m30 * m30 + m03 * m03
                    t_best, val_best, _ = exact_skew3_1d_theta(m30, m21, m12, m03)
                else:
                    m40 = float(np.mean(ya2 * ya2))
                    m31 = float(np.mean(ya2 * ya * yb))
                    m22 = float(np.mean(ya2 * yb2))
                    m13 = float(np.mean(ya * yb2 * yb))
                    m04 = float(np.mean(yb2 * yb2))
                    cur = (m40 - 3.0) ** 2 + (m04 - 3.0) ** 2
                    t_best, val_best, _ = exact_kurt4_1d_theta(m40, m31, m22, m13, m04)

                if val_best >= cur - 1e-15 and abs(t_best) > tol:
                    c, s = np.cos(t_best), np.sin(t_best)
                    Y_a_new = c * ya + s * yb
                    Y_b_new = -s * ya + c * yb
                    Y[:, a] = Y_a_new
                    Y[:, b] = Y_b_new
                    W_a_new = c * W[:, a] + s * W[:, b]
                    W_b_new = -s * W[:, a] + c * W[:, b]
                    W[:, a] = W_a_new
                    W[:, b] = W_b_new
                    if abs(t_best) > max_rot:
                        max_rot = abs(t_best)
        if max_rot < tol:
            converged = True
            break

    if order == 3:
        obj = float(np.sum(np.mean(Y ** 3, axis=0) ** 2))
    else:
        obj = float(np.sum((np.mean(Y ** 4, axis=0) - 3.0) ** 2))
    final_grad = max_givens_plane_grad(Y, order=order)
    return W, obj, converged, sweeps_used, final_grad


def make_shared_ortho_starts(d: int, n_starts: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    starts = [np.eye(d)]
    for _ in range(1, n_starts):
        starts.append(sym_polar(rng.normal(size=(d, d))))
    return starts


def fit_ortho_cumulant_basis(Z: np.ndarray, starts: list, order: int = 3, max_sweeps: int = 200, tol: float = 1e-10, return_info: bool = False):
    best_W, best_obj = None, -np.inf
    best_info = None
    for W0 in starts:
        W, obj, conv, sw, grad = _jacobi_single_start_exact(Z, W0, order=order, max_sweeps=max_sweeps, tol=tol)
        if obj > best_obj:
            best_obj = obj
            best_W = W
            best_info = {"converged": conv, "sweeps": sw, "grad": grad, "obj": obj}
    if return_info:
        return best_W, best_info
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
# 4. Data Loaders with Strict Schema Validation
# ==============================================================================

def _validate_f5rn6_dict(d_map: dict, fp: str):
    if not all(k in d_map for k in ("DB", "DH1", "DH2")):
        raise ValueError(f"f5rn6 cache {fp} missing required keys (DB, DH1, DH2): got {list(d_map.keys())}")
    n_ref = None
    for k, arr in d_map.items():
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 100:
            raise ValueError(f"f5rn6 cache {fp} key {k} expected square 2D (N>=100), got {a.shape}")
        if n_ref is None:
            n_ref = a.shape[0]
        elif a.shape[0] != n_ref:
            raise ValueError(f"f5rn6 cache {fp} key {k} shape mismatch: {a.shape} vs ({n_ref}, {n_ref})")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"f5rn6 cache {fp} key {k} contains non-finite values")
        sym_err = float(np.max(np.abs(a - a.T)))
        if sym_err > 1e-8:
            raise ValueError(f"f5rn6 cache {fp} key {k} is not symmetric (max |D - D.T| = {sym_err:.2e})")
        d_map[k] = a
    return d_map


def load_f5rn6_cache(data_dir: str):
    fp = os.path.join(data_dir, "_cache_v22_f5rn6_v6_pool384.npz")
    if not os.path.exists(fp):
        return None
    z = np.load(fp, allow_pickle=False)
    keys = list(z.keys())
    if all(k in keys for k in ("shard_0", "shard_1", "shard_2", "shard_3")):
        raw = {"DB": z["shard_0"], "DH1": z["shard_1"], "DH2": z["shard_2"], "DL": z["shard_3"]}
    elif all(k in keys for k in ("DB", "DH1", "DH2")):
        raw = {k: z[k] for k in ("DB", "DH1", "DH2", "DL") if k in keys}
    else:
        raise ValueError(f"f5rn6 cache {fp} has unrecognized keys: {keys}")
    return _validate_f5rn6_dict(raw, fp)


def load_text_cache(data_dir: str):
    fp = os.path.join(data_dir, "_cache_v26_text_20ng_500.npz")
    if not os.path.exists(fp):
        return None
    z = np.load(fp, allow_pickle=False)
    req = ("BGE", "E5", "MiniLM", "GTE")
    missing = [k for k in req if k not in z.keys()]
    if missing:
        raise ValueError(f"text cache {fp} missing required keys {missing}: got {list(z.keys())}")
    out = {}
    n_ref = None
    for k in req:
        a = np.asarray(z[k], dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != 384 or a.shape[0] < 100:
            raise ValueError(f"text cache {fp} key {k} expected (N>=100, 384), got {a.shape}")
        if n_ref is None:
            n_ref = a.shape[0]
        elif a.shape[0] != n_ref:
            raise ValueError(f"text cache {fp} key {k} row mismatch: {a.shape[0]} vs {n_ref}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"text cache {fp} key {k} contains non-finite values")
        out[k] = a
    return out


# ==============================================================================
# 5. Reusable Multiplicity-Preserving Leak-Free Cluster Bootstrap Core
# ==============================================================================

def run_weighted_cluster_bootstrap_pair(D_B, D_1, D_2, m_land: int, n_cal_cl: int, n_eval_cl: int, n_boot: int, seed: int):
    """
    True multiplicity-preserving, leak-free cluster bootstrap:
      1. Draw w ~ Multinomial(N; 1/N, ..., 1/N).
      2. Partition active unique cluster IDs (w_c > 0) atomically into disjoint (C_L, C_cal, C_eval).
         (C_L uses unique active anchor IDs; zero cluster ever crosses split boundaries.)
      3. Expand C_cal into its exact bootstrap multiset via np.repeat(C_cal, w[C_cal]).
      4. Score Top-1 ID% on distinct C_eval gallery items weighted by w[C_ev].
      5. Log BOTH k3_1 (honest source 1) and k3_2 (pre-inversion honest source 2).
    """
    N = D_B.shape[0]
    rng = np.random.default_rng(seed)
    k1_vals, k2_vals, id_tcka, id_ours = [], [], [], []
    mean_w_cal_list, max_w_cal_list = [], []
    mean_w_act_list, max_w_act_list = [], []
    max_overlap = 0
    cal_multiset_exact = True

    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, N, size=N), minlength=N)
        active = np.where(w > 0)[0]
        mean_w_act_list.append(float(np.mean(w[active])))
        max_w_act_list.append(int(np.max(w[active])))
        rng.shuffle(active)
        if len(active) < m_land + n_cal_cl + n_eval_cl:
            rem = len(active) - m_land
            c_cal_cnt = rem // 2
            c_ev_cnt = rem - c_cal_cnt
        else:
            c_cal_cnt = n_cal_cl
            c_ev_cnt = n_eval_cl
        C_L = active[:m_land]
        C_cal = active[m_land:m_land + c_cal_cnt]
        C_ev = active[m_land + c_cal_cnt:m_land + c_cal_cnt + c_ev_cnt]

        ov = len(set(C_L) & set(C_cal)) + len(set(C_L) & set(C_ev)) + len(set(C_cal) & set(C_ev))
        if ov > max_overlap:
            max_overlap = ov

        cal_multiset = np.repeat(C_cal, w[C_cal])
        if cal_multiset.size != int(np.sum(w[C_cal])) or not np.array_equal(np.bincount(cal_multiset, minlength=N)[C_cal], w[C_cal]):
            cal_multiset_exact = False
        mean_w_cal_list.append(float(np.mean(w[C_cal])))
        max_w_cal_list.append(int(np.max(w[C_cal])))
        n_c = len(cal_multiset)

        UB_c = unit_profiles_from_D(D_B, C_L, cal_multiset)
        U1_c = unit_profiles_from_D(D_1, C_L, cal_multiset[rng.permutation(n_c)])
        U2_c_hon = unit_profiles_from_D(D_2, C_L, cal_multiset[rng.permutation(n_c)])
        U2_c = -U2_c_hon  # 50% sign inversion

        GB = (UB_c.T @ UB_c) / float(n_c)
        G1 = (U1_c.T @ U1_c) / float(n_c)
        G2 = (U2_c.T @ U2_c) / float(n_c)
        w1 = max(0.0, offdiag_corr(G1, GB)) ** 2
        w2 = max(0.0, offdiag_corr(G2, GB)) ** 2

        k1 = kappa3_matrix(UB_c, U1_c)
        k2_inv = kappa3_matrix(UB_c, U2_c)
        k1_vals.append(k1)
        k2_vals.append(-k2_inv)
        s1 = 1.0 if k1 >= 0.0 else -1.0
        s2 = 1.0 if k2_inv >= 0.0 else -1.0

        UB_e = unit_profiles_from_D(D_B, C_L, C_ev)
        U1_e = unit_profiles_from_D(D_1, C_L, C_ev)
        U2_e = -unit_profiles_from_D(D_2, C_L, C_ev)
        denom = max(w1 + w2, 1e-12)
        U_tcka = (w1 * U1_e + w2 * U2_e) / denom
        U_ours = (w1 * s1 * U1_e + w2 * s2 * U2_e) / denom
        w_ev = w[C_ev].astype(np.float64)
        id_tcka.append(100.0 * top1_retrieval_acc(UB_e, U_tcka, weights=w_ev))
        id_ours.append(100.0 * top1_retrieval_acc(UB_e, U_ours, weights=w_ev))

    return {
        "k1": np.asarray(k1_vals),
        "k2": np.asarray(k2_vals),
        "id_tcka": np.asarray(id_tcka),
        "id_ours": np.asarray(id_ours),
        "mean_w_cal": float(np.mean(mean_w_cal_list)),
        "med_max_w_cal": float(np.median(max_w_cal_list)),
        "max_w_cal_obs": int(np.max(max_w_cal_list)),
        "mean_w_act": float(np.mean(mean_w_act_list)),
        "med_max_w_act": float(np.median(max_w_act_list)),
        "max_overlap": max_overlap,
        "cal_multiset_exact": cal_multiset_exact,
    }


# ==============================================================================
# 6. Self-Enforcing Oracle Gates (Gates 0-3)
# ==============================================================================

def _eval_f3(th, m30, m21, m12, m03):
    c, s = np.cos(th), np.sin(th)
    a = (c ** 3) * m30 + 3.0 * (c ** 2) * s * m21 + 3.0 * c * (s ** 2) * m12 + (s ** 3) * m03
    b = -(s ** 3) * m30 + 3.0 * c * (s ** 2) * m21 - 3.0 * (c ** 2) * s * m12 + (c ** 3) * m03
    return float(a * a + b * b)


def _eval_f4(th, m40, m31, m22, m13, m04):
    c, s = np.cos(th), np.sin(th)
    ka = (c ** 4) * m40 + 4.0 * (c ** 3) * s * m31 + 6.0 * (c ** 2) * (s ** 2) * m22 + 4.0 * c * (s ** 3) * m13 + (s ** 4) * m04 - 3.0
    kb = (s ** 4) * m40 - 4.0 * c * (s ** 3) * m31 + 6.0 * (c ** 2) * (s ** 2) * m22 - 4.0 * (c ** 3) * s * m13 + (c ** 4) * m04 - 3.0
    return float(ka * ka + kb * kb)


def run_oracle_gates():
    print("=" * 108)
    print("SELF-ENFORCING ORACLE GATES ( 4-Stage Inductive, Exact 1D Jacobi + Degenerate Cases, End-to-End Bootstrap, Z_2/Null)")
    print("=" * 108)
    rng = np.random.default_rng(33001)

    # Gate 0: All-4-Stage Strict Inductive Isolation Gate (PCA out, PCA basis, Whitening, Exact Jacobi)
    E_cal = rng.gamma(shape=1.5, scale=1.0, size=(100, 40)) - 1.5
    E_ev1 = rng.normal(size=(100, 40))
    E_ev2 = E_ev1 + 1e6 * rng.normal(size=(100, 40))
    Xc1, _, V1 = pca_fit_transform_inductive(E_cal, E_ev1, d=6)
    Xc2, _, V2 = pca_fit_transform_inductive(E_cal, E_ev2, d=6)
    Zw1, _ = whiten_fit_apply(Xc1, Xc1)
    Zw2, _ = whiten_fit_apply(Xc2, Xc2)
    st6 = make_shared_ortho_starts(6, n_starts=3, seed=33002)
    W1 = fit_ortho_cumulant_basis(Zw1, st6, order=3, max_sweeps=200, tol=1e-10)
    W2 = fit_ortho_cumulant_basis(Zw2, st6, order=3, max_sweeps=200, tol=1e-10)
    err_pca = float(np.max(np.abs(Xc1 - Xc2)))
    err_V = float(np.max(np.abs(V1 - V2)))
    err_w = float(np.max(np.abs(Zw1 - Zw2)))
    err_jac = float(np.max(np.abs(W1 - W2)))
    assert max(err_pca, err_V, err_w, err_jac) == 0.0, f"Inductive leakage detected: {(err_pca, err_V, err_w, err_jac)}"
    print(f"  [Gate 0] 4-Stage Strict Inductive Isolation (1e6 eval shock: PCA={err_pca:.1e}, V={err_V:.1e}, White={err_w:.1e}, Jacobi={err_jac:.1e}) -> PASS")

    # Gate 1: Exact Closed-Form Global 1D Maximization (Two-Sided + Degenerate Unit Tests) + Machine-Precision Stationarity + O(6)
    grid = np.linspace(-np.pi / 4.0, np.pi / 4.0, 20001)
    cg, sg = np.cos(grid), np.sin(grid)
    max_gap3, max_gap4 = 0.0, 0.0
    max_self3, max_self4 = 0.0, 0.0
    for _ in range(50):
        XY = rng.exponential(1.0, size=(80, 2)) - 1.0
        x, y = XY[:, 0], XY[:, 1]
        m30, m21, m12, m03 = float(np.mean(x ** 3)), float(np.mean(x ** 2 * y)), float(np.mean(x * y ** 2)), float(np.mean(y ** 3))
        th3, v3, _ = exact_skew3_1d_theta(m30, m21, m12, m03)
        max_self3 = max(max_self3, abs(_eval_f3(th3, m30, m21, m12, m03) - v3))
        g3 = float(np.max(((cg ** 3) * m30 + 3 * (cg ** 2) * sg * m21 + 3 * cg * (sg ** 2) * m12 + (sg ** 3) * m03) ** 2 +
                          (-(sg ** 3) * m30 + 3 * cg * (sg ** 2) * m21 - 3 * (cg ** 2) * sg * m12 + (cg ** 3) * m03) ** 2))
        max_gap3 = max(max_gap3, g3 - v3)
        assert (v3 - g3) <= 1e-6 * max(1.0, abs(v3)), f"Skew-3rd exact value unexpectedly exceeds fine grid: {v3 - g3}"

        m40, m31, m22, m13, m04 = float(np.mean(x ** 4)), float(np.mean(x ** 3 * y)), float(np.mean(x ** 2 * y ** 2)), float(np.mean(x * y ** 3)), float(np.mean(y ** 4))
        th4, v4, _ = exact_kurt4_1d_theta(m40, m31, m22, m13, m04)
        max_self4 = max(max_self4, abs(_eval_f4(th4, m40, m31, m22, m13, m04) - v4))
        g4 = float(np.max(((cg ** 4) * m40 + 4 * (cg ** 3) * sg * m31 + 6 * (cg ** 2) * (sg ** 2) * m22 + 4 * cg * (sg ** 3) * m13 + (sg ** 4) * m04 - 3.0) ** 2 +
                          ((sg ** 4) * m40 - 4 * cg * (sg ** 3) * m31 + 6 * (cg ** 2) * (sg ** 2) * m22 - 4 * (cg ** 3) * sg * m13 + (cg ** 4) * m04 - 3.0) ** 2))
        max_gap4 = max(max_gap4, g4 - v4)
        assert (v4 - g4) <= 1e-6 * max(1.0, abs(v4)), f"Kurt-4th exact value unexpectedly exceeds fine grid: {v4 - g4}"
    assert max_gap3 <= 1e-12 and max_gap4 <= 1e-12 and max_self3 <= 1e-12 and max_self4 <= 1e-12

    # Degenerate edge-case unit tests:
    # (a) Skew-3rd flat case (C_4 = S_4 = 0 -> deterministic theta* = 0)
    th_flat, v_flat, g_flat = exact_skew3_1d_theta(0.0, 0.0, 0.0, 0.0)
    assert th_flat == 0.0 and v_flat == 0.0 and g_flat == 0.0
    # (b) Skew-3rd endpoint case (C_4 = -1.5 < 0, S_4 = 0 -> equal maxima at +/- pi/4)
    th_ep, v_ep, g_ep = exact_skew3_1d_theta(1.0, 0.0, 1.0, 0.0)
    assert abs(abs(th_ep) - np.pi / 4.0) <= 1e-14 and abs(g_ep) <= 1e-14
    assert abs(_eval_f3(np.pi / 4.0, 1.0, 0.0, 1.0, 0.0) - v_ep) <= 1e-12
    assert abs(_eval_f3(-np.pi / 4.0, 1.0, 0.0, 1.0, 0.0) - v_ep) <= 1e-12
    # (c) Kurt-4th isotropic zero-polynomial & symmetric degree-drop cases
    th_k0, v_k0, g_k0 = exact_kurt4_1d_theta(3.0, 0.0, 1.0, 0.0, 3.0)
    assert th_k0 == 0.0 and abs(v_k0) <= 1e-14 and abs(g_k0) <= 1e-14
    th_kd, v_kd, _ = exact_kurt4_1d_theta(5.0, 0.0, 1.0, 0.0, 5.0)
    g4_kd = float(np.max([_eval_f4(t, 5.0, 0.0, 1.0, 0.0, 5.0) for t in grid[::20]]))
    assert abs(_eval_f4(th_kd, 5.0, 0.0, 1.0, 0.0, 5.0) - v_kd) <= 1e-12 and (g4_kd - v_kd) <= 1e-12

    Z_sk = rng.gamma(shape=1.0, scale=1.0, size=(240, 6)) - 1.0
    Z_sk, _ = whiten_fit_apply(Z_sk, Z_sk)
    R_haar = sym_polar(rng.normal(size=(6, 6)))
    Z_rot = Z_sk[rng.permutation(240)] @ R_haar
    W_B, info_B = fit_ortho_cumulant_basis(Z_sk, st6, order=3, max_sweeps=200, tol=1e-14, return_info=True)
    W_k, info_k = fit_ortho_cumulant_basis(Z_rot, st6, order=3, max_sweeps=200, tol=1e-14, return_info=True)
    pi_hat, s_hat, _, sd_inf = solve_cubic_sd_z2d(Z_sk @ W_B, Z_rot @ W_k, return_info=True)
    id_sk = top1_retrieval_acc(Z_sk @ W_B, ((Z_sk @ R_haar) @ W_k)[:, pi_hat] * s_hat[None, :])
    assert info_B["converged"] and info_k["converged"] and info_B["grad"] < 1e-12 and id_sk == 1.0
    assert sd_inf["converged"] and sd_inf["z2_converged"]
    print(f"  [Gate 1] Exact Closed-Form 1D Jacobi + Degenerate Cases (gap3={max_gap3:.1e}, gap4={max_gap4:.1e}, |dPhi/dtheta|={info_B['grad']:.2e}, O(6) ID={100*id_sk:.1f}%) -> PASS")

    # Gate 2: End-to-End Multiplicity-Preserving Leak-Free Cluster Bootstrap Gate + Deterministic Weighted Top-1 Test
    B_unit = np.array([[1.0, 0.0], [0.0, 1.0]])
    K_unit = np.array([[1.0, 0.0], [1.0, 0.0]])  # item 0 hits, item 1 misses
    assert abs(top1_retrieval_acc(B_unit, K_unit) - 0.5) <= 1e-15
    assert abs(top1_retrieval_acc(B_unit, K_unit, weights=np.array([3.0, 1.0])) - 0.75) <= 1e-15
    assert abs(top1_retrieval_acc(B_unit, K_unit, weights=np.array([1.0, 3.0])) - 0.25) <= 1e-15

    X_syn = rng.gamma(shape=1.2, scale=1.0, size=(160, 12))
    D_B_syn = pairwise_euclid(X_syn)
    D_1_syn = pairwise_euclid(X_syn + 0.05 * rng.normal(size=X_syn.shape))
    D_2_syn = pairwise_euclid(X_syn + 0.05 * rng.normal(size=X_syn.shape))
    boot_syn = run_weighted_cluster_bootstrap_pair(D_B_syn, D_1_syn, D_2_syn, m_land=24, n_cal_cl=32, n_eval_cl=32, n_boot=40, seed=33003)
    assert boot_syn["max_overlap"] == 0 and boot_syn["max_w_cal_obs"] >= 3 and boot_syn["cal_multiset_exact"]
    assert np.all(boot_syn["k1"] > 0.0) and np.all(boot_syn["k2"] > 0.0)
    assert float(np.mean(boot_syn["id_ours"])) > float(np.mean(boot_syn["id_tcka"]))
    print(f"  [Gate 2] End-to-End Weighted Cluster Bootstrap (overlap=0, multiset=exact, max_w_cal={boot_syn['max_w_cal_obs']}, k1>0 & k2>0: 100%, Ours={np.mean(boot_syn['id_ours']):.1f}% > TCKA={np.mean(boot_syn['id_tcka']):.1f}%) -> PASS")

    # Gate 3: Noiseless Z_2 Polarity (Ours k3, Centroid-1st, Entropic GW) + Gaussian Null Guard
    U_syn = rng.gamma(shape=1.2, scale=1.0, size=(32, 16))
    U_syn = U_syn / np.maximum(np.linalg.norm(U_syn, axis=1, keepdims=True), 1e-12)
    U_inv = -U_syn[rng.permutation(32)]
    assert kappa3_matrix(U_syn, U_inv) < 0.0
    assert centroid_dot_1st(U_syn, U_inv) < 0.0
    P_gw = entropic_gw_coupling(pairwise_euclid(U_syn), pairwise_euclid(U_inv), eps_target=0.01)
    assert float(np.sum(P_gw * (U_syn @ U_inv.T))) < 0.0

    G_B = rng.normal(size=(240, 8))
    G_k = rng.normal(size=(240, 8))
    B_cal, B_ev = whiten_fit_apply(G_B[:120], G_B[120:])
    K_cal, K_ev = whiten_fit_apply(G_k[:120], G_k[120:])
    pi_n, s_n, _ = solve_cubic_sd_z2d(B_cal, K_cal)
    id_null = top1_retrieval_acc(B_ev, K_ev[:, pi_n] * s_n[None, :])
    assert id_null < 0.08, f"Null guard failed: {id_null}"
    print(f"  [Gate 3] Noiseless Z_2 (k3, Centroid-1st, GW: 100%) & Gaussian Null Guard (Eval ID={100*id_null:.1f}%) -> PASS")


# ==============================================================================
# 7. Exp 1: Strictly Inductive PCA + Exact Closed-Form 1D Jacobi 5x3 Benchmark
# ==============================================================================

def run_exp1_strict_inductive_ica(text_data: dict, reps: int = 20, d: int = 14, n_starts: int = 3):
    print("\n" + "=" * 124)
    print(f"  EXP 1: STRICTLY INDUCTIVE (CAL-ONLY PCA) + EXACT CLOSED-FORM 1D JACOBI 5x3 BENCHMARK (384D Text, d={d}, Reg B, R={reps})")
    print(f"  Shared Protocol: IDENTICAL {reps} splits across ALL 3 pairs; CAL-only PCA+whitening; identical {n_starts}-start ortho init; tol=1e-10, max_sweeps=200")
    print("=" * 124)
    print(f"  {'Pair':<12} | {'Method':<13} | {'eta_perm':>8} | {'0-Orc ID% +/- t19CI':>21} | {'pi_c ID%':>8} | {'O(d)Ceil':>8} | {'ms':>7}")
    print("  " + "-" * 112)

    E_B_all = text_data["BGE"]
    n_tot = E_B_all.shape[0]
    n_cal = n_tot // 2
    methods = ["PCA", "FastICA-tanh", "FastICA-cube", "Kurt-4th", "Skew-3rd"]
    paired_records = {}
    jac_diag = {"Kurt-4th": {"conv": [], "sw": [], "grad": []}, "Skew-3rd": {"conv": [], "sw": [], "grad": []}}
    sd_diag = {"2opt_conv": [], "z2_conv": []}

    shared_splits = []
    for r in range(reps):
        rng_sp = np.random.default_rng(32000 + r)
        perm_all = rng_sp.permutation(n_tot)
        cal_idx = perm_all[:n_cal]
        eval_idx = perm_all[n_cal:]
        perm_k_cal = rng_sp.permutation(n_cal)
        shared_splits.append((cal_idx, eval_idx, perm_k_cal))

    for src_name in ("GTE", "E5", "MiniLM"):
        pair_label = f"{src_name}->BGE"
        E_k_all = text_data[src_name]
        res = {m: {"eta": [], "z0": [], "pic": [], "ceil": [], "ms": []} for m in methods}

        for r in range(reps):
            cal_idx, eval_idx, perm_k_cal = shared_splits[r]

            X_B_cal, X_B_ev, _ = pca_fit_transform_inductive(E_B_all[cal_idx], E_B_all[eval_idx], d)
            X_k_cal_aligned, X_k_ev, _ = pca_fit_transform_inductive(E_k_all[cal_idx], E_k_all[eval_idx], d)

            B_cal_w, B_ev_w = whiten_fit_apply(X_B_cal, X_B_ev)
            K_cal_w_aligned, K_ev_w = whiten_fit_apply(X_k_cal_aligned, X_k_ev)
            K_cal_w_unlab = K_cal_w_aligned[perm_k_cal]

            starts_B = make_shared_ortho_starts(d, n_starts=n_starts, seed=43000 + r)
            starts_k = make_shared_ortho_starts(d, n_starts=n_starts, seed=44000 + r)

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
                    W_B, infB = fit_ortho_cumulant_basis(B_cal_w, starts_B, order=4, max_sweeps=200, tol=1e-10, return_info=True)
                    W_k, infk = fit_ortho_cumulant_basis(K_cal_w_unlab, starts_k, order=4, max_sweeps=200, tol=1e-10, return_info=True)
                    for inf in (infB, infk):
                        jac_diag["Kurt-4th"]["conv"].append(1.0 if inf["converged"] else 0.0)
                        jac_diag["Kurt-4th"]["sw"].append(inf["sweeps"])
                        jac_diag["Kurt-4th"]["grad"].append(inf["grad"])
                elif m == "Skew-3rd":
                    W_B, infB = fit_ortho_cumulant_basis(B_cal_w, starts_B, order=3, max_sweeps=200, tol=1e-10, return_info=True)
                    W_k, infk = fit_ortho_cumulant_basis(K_cal_w_unlab, starts_k, order=3, max_sweeps=200, tol=1e-10, return_info=True)
                    for inf in (infB, infk):
                        jac_diag["Skew-3rd"]["conv"].append(1.0 if inf["converged"] else 0.0)
                        jac_diag["Skew-3rd"]["sw"].append(inf["sweeps"])
                        jac_diag["Skew-3rd"]["grad"].append(inf["grad"])

                B_c = B_cal_w @ W_B
                K_c_unlab = K_cal_w_unlab @ W_k
                B_e = B_ev_w @ W_B
                K_e = K_ev_w @ W_k

                pi_hat, s_hat, _, sd_inf = solve_cubic_sd_z2d(B_c, K_c_unlab, return_info=True)
                sd_diag["2opt_conv"].append(1.0 if sd_inf["converged"] else 0.0)
                sd_diag["z2_conv"].append(1.0 if sd_inf["z2_converged"] else 0.0)
                elapsed_ms = 1000.0 * (time.perf_counter() - t0)

                z0_acc = 100.0 * top1_retrieval_acc(B_e, K_e[:, pi_hat] * s_hat[None, :])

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
        print("  " + "-" * 112)

    print("\n  EXACT CLOSED-FORM JACOBI & DISCRETE SOLVER CONVERGENCE DIAGNOSTICS (120 observer fits / 300 discrete fits):")
    for jm in ("Skew-3rd", "Kurt-4th"):
        c_pct = 100.0 * float(np.mean(jac_diag[jm]["conv"]))
        max_sw = int(np.max(jac_diag[jm]["sw"]))
        med_sw = float(np.median(jac_diag[jm]["sw"]))
        max_g = float(np.max(jac_diag[jm]["grad"]))
        med_g = float(np.median(jac_diag[jm]["grad"]))
        print(f"    {jm:<10}: converged={c_pct:5.1f}% (cap=200), median_sweeps={med_sw:4.1f}, max_sweeps={max_sw:3d}, median |dPhi/dth|={med_g:.2e}, max |dPhi/dth|={max_g:.2e}")
    print(f"    S_d x Z_2^d: 2-opt converged={100.0 * float(np.mean(sd_diag['2opt_conv'])):5.1f}% (cap=50), Z_2^d sweeps converged={100.0 * float(np.mean(sd_diag['z2_conv'])):5.1f}% (cap=20)")

    print("\n  PAIRED DIFFERENCES (Skew-3rd minus Baseline on IDENTICAL R=20 Splits; Holm-Bonferroni over 4 baselines/pair)")
    print(f"  {'Pair':<12} | {'Comparison':<24} | {'Delta 0-Orc (+/-t19CI)':>24} | {'p_t':>7} | {'p_Wilc':>7} | {'p_Holm':>7} | {'Delta pi_c (+/-t19CI)':>22}")
    print("  " + "-" * 118)
    for pair_label in ("GTE->BGE", "E5->BGE", "MiniLM->BGE"):
        res = paired_records[pair_label]
        bases = ["PCA", "FastICA-tanh", "FastICA-cube", "Kurt-4th"]
        stats_list = [paired_diff_stats(res["Skew-3rd"]["z0"], res[b]["z0"]) for b in bases]
        p_holm_list = holm_bonferroni([s[3] for s in stats_list])
        for idx_b, b in enumerate(bases):
            lbl = pair_label if idx_b == 0 else ""
            d_z0, ci_z0, p_t, p_w = stats_list[idx_b]
            p_h = p_holm_list[idx_b]
            d_pic, ci_pic, _, _ = paired_diff_stats(res["Skew-3rd"]["pic"], res[b]["pic"])
            print(f"  {lbl:<12} | Skew-3rd - {b:<13} | {d_z0:+7.1f} +/- {ci_z0:5.1f}%      | {p_t:7.4f} | {p_w:7.4f} | {p_h:7.4f} | {d_pic:+7.1f} +/- {ci_pic:5.1f}%")
        print("  " + "-" * 118)


# ==============================================================================
# 8. Exp 2: True Multiplicity-Preserving Leak-Free 1,000-Resample Cluster Bootstrap
# ==============================================================================

def run_exp2_weighted_cluster_bootstrap(f5_data, text_data, n_boot: int = 1000):
    print("\n" + "=" * 124)
    print(f"  EXP 2: TRUE MULTIPLICITY-PRESERVING LEAK-FREE CLUSTER BOOTSTRAP (n_boot={n_boot}, 50% Sign Inversion)")
    print("  Protocol: w ~ Multinomial(N; 1/N); unique active IDs partitioned into disjoint (C_L, C_cal, C_eval);")
    print("            unique anchor IDs in C_L; exact multiplicities w_c in C_cal (multiset) & C_eval (weighted Top-1); log BOTH k3_1 & k3_2.")
    print("=" * 124)
    print(f"  {'Domain / Pair':<22} | {'k3_1 [95% CI] (>0%)':<26} | {'k3_2 [95% CI] (>0%)':<26} | {'TCKA-p2 ID% [95% CI]':<21} | {'Ours-Rect ID% [95% CI]':<21}")
    print("  " + "-" * 122)

    def _report(label, out):
        k1_a, k2_a, t_a, o_a = out["k1"], out["k2"], out["id_tcka"], out["id_ours"]
        k1_lo, k1_hi = np.percentile(k1_a, [2.5, 97.5])
        k2_lo, k2_hi = np.percentile(k2_a, [2.5, 97.5])
        t_lo, t_hi = np.percentile(t_a, [2.5, 97.5])
        o_lo, o_hi = np.percentile(o_a, [2.5, 97.5])
        p1 = 100.0 * float(np.mean(k1_a > 0.0))
        p2 = 100.0 * float(np.mean(k2_a > 0.0))
        s_k1 = f"{np.mean(k1_a):.4f} [{k1_lo:.4f},{k1_hi:.4f}] ({p1:.0f}%)"
        s_k2 = f"{np.mean(k2_a):.4f} [{k2_lo:.4f},{k2_hi:.4f}] ({p2:.0f}%)"
        s_t = f"{np.mean(t_a):5.1f}% [{t_lo:4.1f}%, {t_hi:5.1f}%]"
        s_o = f"{np.mean(o_a):5.1f}% [{o_lo:4.1f}%, {o_hi:5.1f}%]"
        print(f"  {label:<22} | {s_k1:<26} | {s_k2:<26} | {s_t:<21} | {s_o:<21}")
        print(f"    -> C_cal diag:  mean(w_c | c in C_cal)={out['mean_w_cal']:.3f}, median(max_{{c in C_cal}} w_c)={out['med_max_w_cal']:.1f} | "
              f"Active pool: mean(w_c | active)={out['mean_w_act']:.3f}, median(max_act w_c)={out['med_max_w_act']:.1f}")

    if f5_data is not None:
        out = run_weighted_cluster_bootstrap_pair(f5_data["DB"], f5_data["DH1"], f5_data["DH2"],
                                                  m_land=64, n_cal_cl=48, n_eval_cl=48, n_boot=n_boot, seed=32401)
        _report("f5rn6 DH1+DH2 (384c)", out)
    if text_data is not None and all(k in text_data for k in ("BGE", "GTE", "E5")):
        def cos_rdm(E):
            En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
            D = np.maximum(1.0 - En @ En.T, 0.0)
            np.fill_diagonal(D, 0.0)
            return D
        DB, DG, DE = cos_rdm(text_data["BGE"]), cos_rdm(text_data["GTE"]), cos_rdm(text_data["E5"])
        out = run_weighted_cluster_bootstrap_pair(DB, DG, DE, m_land=64, n_cal_cl=64, n_eval_cl=64, n_boot=n_boot, seed=32402)
        _report("Text GTE+E5 (500d)", out)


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
    print("\n" + "=" * 108)
    print(f"LOADING REAL DATA CACHES FROM: {data_dir}")
    print("=" * 108)
    f5_data = load_f5rn6_cache(data_dir)
    text_data = load_text_cache(data_dir)
    print(f"  [Loader] f5rn6: {'OK ' + str(list(f5_data.keys())) if f5_data else 'NOT FOUND'}")
    print(f"  [Loader] text:  {'OK ' + str(list(text_data.keys())) if text_data else 'NOT FOUND'}")

    if f5_data is None or text_data is None:
        print(f"\nSKIPPED (missing real-data caches in {data_dir}; run with --selftest for synthetic oracle gates).")
        sys.exit(2)

    run_exp1_strict_inductive_ica(text_data, reps=20, d=14, n_starts=3)
    run_exp2_weighted_cluster_bootstrap(f5_data, text_data, n_boot=1000)
    print(f"\nALL INDUCTIVE PCA & BOOTSTRAP BENCHMARKS COMPLETED IN {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
