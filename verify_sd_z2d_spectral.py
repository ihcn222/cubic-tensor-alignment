r"""
verify_sd_z2d_spectral.py
=============================
Standalone verification script for Table 9:
  - Zero-oracle joint S_d \ltimes Z_2^d alignment using sign-invariant 3rd-order
    contraction matrices |T_{abb}| (QAP) + monotone 2-opt mode-swap & cubic sign
    refinement on transductive full-pool PCA/MDS embeddings.
  - Per-observer 3rd-order skewness (Skew-3rd) and 4th-order kurtosis (Kurt-4th)
    basis reconfiguration benchmarks.

Usage:
  python3 -W error verify_sd_z2d_spectral.py --selftest
  python3 verify_sd_z2d_spectral.py --dir <DATA_DIR>
"""

import argparse
import io
import os
import re
import sys
import time
import zipfile
import numpy as np
from scipy.optimize import linear_sum_assignment


# ==============================================================================
# 1. Core Linear Algebra, Standardization & Metrics
# ==============================================================================

def col_standardize_fit_apply(X_cal: np.ndarray, X_eval: np.ndarray):
    """Strict inductive column z-score: fit mean/std on X_cal only."""
    mu = np.mean(X_cal, axis=0, keepdims=True)
    sd = np.std(X_cal, axis=0, keepdims=True)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (X_cal - mu) / sd, (X_eval - mu) / sd


def whiten_fit_apply(X_cal: np.ndarray, X_eval: np.ndarray):
    """Strict inductive ZCA/PCA whitening on X_cal: (1/n) Z_cal^T Z_cal = I_d."""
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


def top1_retrieval_acc(X_B_eval: np.ndarray, X_k_eval: np.ndarray) -> float:
    """Row-normalized cosine Top-1 retrieval accuracy (%)."""
    nb = np.linalg.norm(X_B_eval, axis=1, keepdims=True)
    nk = np.linalg.norm(X_k_eval, axis=1, keepdims=True)
    Ub = X_B_eval / np.maximum(nb, 1e-12)
    Uk = X_k_eval / np.maximum(nk, 1e-12)
    sim = Ub @ Uk.T
    return 100.0 * float(np.mean(np.argmax(sim, axis=1) == np.arange(sim.shape[0])))


def ci95_half(vals) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) <= 1:
        return 0.0
    return 1.96 * float(np.std(arr, ddof=1)) / np.sqrt(len(arr))


def classical_mds_top_d(D: np.ndarray, d: int) -> np.ndarray:
    """Classical Metric MDS top-d eigenvectors scaled by sqrt(lambda)."""
    D_clean = np.where(np.isfinite(D), D, np.nanmedian(D))
    D2 = D_clean ** 2
    n = D2.shape[0]
    row_m = np.mean(D2, axis=1, keepdims=True)
    col_m = np.mean(D2, axis=0, keepdims=True)
    tot_m = np.mean(D2)
    B = -0.5 * (D2 - row_m - col_m + tot_m)
    B = 0.5 * (B + B.T)
    evals, evecs = np.linalg.eigh(B)
    idx = np.argsort(evals)[::-1][:d]
    vals = np.maximum(evals[idx], 1e-12)
    return evecs[:, idx] * np.sqrt(vals)[None, :]


def pca_top_d(X: np.ndarray, d: int) -> np.ndarray:
    """Top-d PCA coordinates of embedding matrix X (N x D)."""
    Xc = X - np.mean(X, axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :d] * S[:d][None, :]


def procrustes_diagnostics(X_B: np.ndarray, X_k: np.ndarray):
    """
    Supervised orthogonal Procrustes R* = argmin ||X_B - X_k R||_F
    and optimal paired mode permutation pi_c + signs s_c maximizing tr(R* P S).
    Returns: R_star, eta_raw, eta_perm, pi_c, s_c
    """
    M = X_k.T @ X_B
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt  # X_k @ R approx X_B
    d = R.shape[0]
    eta_raw = float(np.sum(np.diag(R) ** 2) / d)
    # Best permutation maximizing sum_a |R_{pi(a), a}|^2
    row_ind, col_ind = linear_sum_assignment(-(R ** 2))
    # col_ind[i] matched to row_ind[i]; we want pi[a] = row matched to target col a
    pi_c = np.zeros(d, dtype=np.int64)
    for r, c in zip(row_ind, col_ind):
        pi_c[c] = r
    eta_perm = float(np.sum(R[pi_c, np.arange(d)] ** 2) / d)
    s_c = np.where(R[pi_c, np.arange(d)] >= 0.0, 1.0, -1.0)
    return R, eta_raw, eta_perm, pi_c, s_c


# ==============================================================================
# 2. Door 1: Zero-Oracle Cubic S_d \ltimes Z_2^d Alignment
# ==============================================================================

def empirical_cubic_tensor(X: np.ndarray) -> np.ndarray:
    """Exact empirical 3rd-order moment tensor T_{abc} = mean_i x_{ia} x_{ib} x_{ic}."""
    n = X.shape[0]
    return np.einsum("ia,ib,ic->abc", X, X, X, optimize=True) / float(n)


def two_body_slice_matrix(T: np.ndarray) -> np.ndarray:
    """M_{ab} = T_{abb}. Under X' = X P_pi S, M'_{ab} = s_a M_{pi(a), pi(b)}."""
    d = T.shape[0]
    idx = np.arange(d)
    return T[:, idx, idx]


def cubic_objective_from_perm(T_B: np.ndarray, T_kp: np.ndarray, s: np.ndarray) -> float:
    """Exact F(pi, s) = <T_B, T_kp * (s x s x s)>_F via fast contractions."""
    W = T_B * T_kp
    # sum_{a,b,c} W_{abc} s_a s_b s_c = ((W @ s) @ s) @ s
    return float(((W @ s) @ s) @ s)


def cubic_objective(T_B: np.ndarray, T_k: np.ndarray, pi: np.ndarray, s: np.ndarray) -> float:
    """Exact F(pi, s) = <T_B, T_k(pi, s)>_F."""
    T_kp = T_k[pi][:, pi][:, :, pi]
    return cubic_objective_from_perm(T_B, T_kp, s)


def solve_z2d_given_perm(T_B: np.ndarray, T_k: np.ndarray, pi: np.ndarray, max_sweeps: int = 20):
    """
    Cross-Lin closed-form initialization (s_a s_b^2 = s_a) +
    strict-increase Cubic-Ref coordinate ascent on F(pi, s).
    """
    d = T_B.shape[0]
    T_kp = T_k[np.ix_(pi, pi, pi)]
    M_B = two_body_slice_matrix(T_B)
    M_kp = two_body_slice_matrix(T_kp)
    # h_tilde_a = T_{B,aaa} T_{kp,aaa} + 3 sum_{b != a} T_{B,abb} T_{kp,abb}
    diag_term = np.diag(M_B) * np.diag(M_kp)
    off_term = np.sum(M_B * M_kp, axis=1) - diag_term
    h_tilde = diag_term + 3.0 * off_term
    s = np.where(h_tilde >= 0.0, 1.0, -1.0)

    # Precompute pure 3-body interaction W = T_B * T_kp with zeroed-out repeated indices
    W = T_B * T_kp
    W_pure = W.copy()
    idx = np.arange(d)
    W_pure[idx, idx, :] = 0.0
    W_pure[idx, :, idx] = 0.0
    W_pure[:, idx, idx] = 0.0

    # Strict-increase coordinate ascent
    for _ in range(max_sweeps):
        improved = False
        for a in range(d):
            # Contribution of s_a to F(s):
            # linear part: h_tilde[a] * s[a]
            # 3-body part: 3 * sum_{b,c != a, b!=c} W_pure[a,b,c] * s[b] * s[c] * s[a]
            # Note: since W_pure is symmetric and counts (b,c) and (c,b), 3 * sum_{b,c} W_pure[a,b,c] s_b s_c
            # equals 6 * sum_{b<c, b,c!=a} W_pure[a,b,c] s_b s_c.
            tri_a = 3.0 * float(s @ W_pure[a] @ s)
            field_a = float(h_tilde[a]) + tri_a
            # Flip s[a] ONLY if strictly increasing F(s) (Delta_a F = -2 * s[a] * field_a > 1e-12)
            if -2.0 * s[a] * field_a > 1e-12:
                s[a] = -s[a]
                improved = True
        if not improved:
            break

    obj = float(((W @ s) @ s) @ s)
    return s, obj


def faq_qap_match(A: np.ndarray, B: np.ndarray, init_P: np.ndarray = None, max_iter: int = 30) -> np.ndarray:
    """
    Frank-Wolfe Fast Approximate QAP maximizing tr(A^T P B P^T) = <A, P B P^T>_F.
    Returns permutation pi such that P[a, pi[a]] = 1 (i.e. B[np.ix_(pi, pi)] ~ A).
    """
    d = A.shape[0]
    if init_P is None:
        P = np.full((d, d), 1.0 / d, dtype=np.float64)
    else:
        P = init_P.astype(np.float64).copy()

    for _ in range(max_iter):
        grad = A @ P @ B.T + A.T @ P @ B
        r, c = linear_sum_assignment(-grad)
        Q = np.zeros((d, d), dtype=np.float64)
        Q[r, c] = 1.0
        # Exact line search on quadratic f(P + alpha (Q - P))
        D = Q - P
        # f(P + a D) = const + a * (<A, P B D^T + D B P^T>) + a^2 * <A, D B D^T>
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

    # Final projection to permutation
    r, c = linear_sum_assignment(-P)
    pi = np.zeros(d, dtype=np.int64)
    pi[r] = c
    return pi


def refine_sd_z2d_2opt(T_B: np.ndarray, T_k: np.ndarray, pi_init: np.ndarray, max_rounds: int = 15):
    """
    Exact alternating Cubic-Ref (signs) + 2-opt mode swaps with optimal 2-mode sign
    re-flipping on the true cubic objective F(pi, s).
    """
    d = T_B.shape[0]
    pi = pi_init.copy()
    s, best_obj = solve_z2d_given_perm(T_B, T_k, pi)

    for _ in range(max_rounds):
        improved = False
        best_move = None
        best_cand_obj = best_obj + 1e-12

        for a in range(d):
            for b in range(a + 1, d):
                pi_try = pi.copy()
                pi_try[a], pi_try[b] = pi_try[b], pi_try[a]
                W_try = T_B * T_k[pi_try][:, pi_try][:, :, pi_try]
                # Test all 4 sign combos on (a, b) without re-permuting tensor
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
            # Re-optimize all signs strictly after swap
            s, best_obj = solve_z2d_given_perm(T_B, T_k, pi)
            improved = True

        if not improved:
            break

    return pi, s, best_obj


def solve_cubic_sd_z2d(X_B_cal: np.ndarray, X_k_cal: np.ndarray):
    r"""
    Zero-oracle, zero-hyperparameter joint S_d \ltimes Z_2^d cubic alignment.
    Multi-starts from strictly sign-invariant & row-permutation-invariant inits:
      0) Identity permutation
      1) Sign-invariant 3rd-order mode-fingerprint Hungarian match
      2) FAQ-QAP on |M_{ab}| = |T_{abb}| (barycenter init)
      3) FAQ-QAP on M_{ab}^2 = T_{abb}^2 (fingerprint init)
    Refines each via exact 2-opt + Cubic-Ref and returns highest-F (pi, s).
    """
    d = X_B_cal.shape[1]
    T_B = empirical_cubic_tensor(X_B_cal)
    T_k = empirical_cubic_tensor(X_k_cal)
    M_B = two_body_slice_matrix(T_B)
    M_k = two_body_slice_matrix(T_k)

    Q_B, Q_k = np.abs(M_B), np.abs(M_k)
    Q_B2, Q_k2 = M_B ** 2, M_k ** 2

    # Sign-invariant mode fingerprints: (|T_aaa|, ||M_{a,:}||_2, ||M_{:,a}||_2, ||T_{a,:,:}||_F)
    def mode_features(T, M):
        f1 = np.abs(np.diag(M))
        f2 = np.linalg.norm(M, axis=1)
        f3 = np.linalg.norm(M, axis=0)
        f4 = np.sqrt(np.sum(T ** 2, axis=(1, 2)))
        F = np.stack([f1, f2, f3, f4], axis=1)
        norms = np.linalg.norm(F, axis=0, keepdims=True)
        return F / np.maximum(norms, 1e-12)

    FB = mode_features(T_B, M_B)
    Fk = mode_features(T_k, M_k)
    # Cosine/L2 distance matrix between mode fingerprints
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
    # Deduplicate initial permutations
    seen = set()
    uniq_inits = []
    for p in inits:
        key = tuple(p.tolist())
        if key not in seen:
            seen.add(key)
            uniq_inits.append(p)

    best_pi, best_s, best_obj = None, None, -np.inf
    for pi0 in uniq_inits:
        pi_r, s_r, obj_r = refine_sd_z2d_2opt(T_B, T_k, pi0)
        if obj_r > best_obj:
            best_pi, best_s, best_obj = pi_r, s_r, obj_r

    return best_pi, best_s, best_obj


# ==============================================================================
# 3. Door 2: 3rd-Order (Skewness) & 4th-Order (Kurtosis) Orthogonal Tensor Bases
# ==============================================================================

def sym_polar(M: np.ndarray) -> np.ndarray:
    """Closest orthogonal matrix to M in Frobenius norm."""
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def fit_ortho_cumulant_basis(Z_cal: np.ndarray, order: int = 3, n_starts: int = 8, max_iter: int = 120, seed: int = 0):
    """
    Strictly row-permutation-invariant, O(d)-equivariant orthogonal basis in whitened R^d:
      - order=3 (Skew-3rd): maximize J_3(W) = sum_a (mean_i (ZW)_{ia}^3)^2 over W in O(d)
      - order=4 (Kurt-4th): maximize J_4(W) = sum_a (mean_i (ZW)_{ia}^4 - 3)^2 over W in O(d)
    Deterministic multi-start (identity + random Haar starts), returns W* in O(d) maximizing J.
    """
    n, d = Z_cal.shape
    rng = np.random.default_rng(seed)

    def eval_J(W):
        Y = Z_cal @ W
        if order == 3:
            m3 = np.mean(Y ** 3, axis=0)
            return float(np.sum(m3 ** 2))
        else:
            k4 = np.mean(Y ** 4, axis=0) - 3.0
            return float(np.sum(k4 ** 2))

    best_W = np.eye(d, dtype=np.float64)
    best_J = eval_J(best_W)

    for st in range(n_starts):
        if st == 0:
            W = np.eye(d, dtype=np.float64)
        else:
            A = rng.normal(0.0, 1.0, size=(d, d))
            W = sym_polar(A)

        cur_J = eval_J(W)
        for _ in range(max_iter):
            Y = Z_cal @ W
            if order == 3:
                # Exact gradient of (1/6) sum_a (mean Y_a^3)^2 w.r.t. W:
                # G_{:,a} = mean(Y_a^3) * (Z^T (Y_a^2) / n)
                m3 = np.mean(Y ** 3, axis=0)
                G = (Z_cal.T @ (Y ** 2)) / float(n) * m3[None, :]
                W_prop = sym_polar(G + 1e-12 * W)
            else:
                # Symmetric FastICA fixed-point for 4th-order kurtosis
                k4 = np.mean(Y ** 4, axis=0) - 3.0
                G = ((Z_cal.T @ (Y ** 3)) / float(n) - 3.0 * W) * k4[None, :]
                W_prop = sym_polar(G + 1e-12 * W)

            prop_J = eval_J(W_prop)
            if prop_J > cur_J + 1e-12:
                W = W_prop
                cur_J = prop_J
            else:
                # Damped Stiefel ascent fallback when fixed-point overshoots
                accepted = False
                for step in (0.5, 0.2, 0.05):
                    W_try = sym_polar(W + step * G / (np.linalg.norm(G) + 1e-12))
                    J_try = eval_J(W_try)
                    if J_try > cur_J + 1e-12:
                        W = W_try
                        cur_J = J_try
                        accepted = True
                        break
                if not accepted:
                    break

        if cur_J > best_J:
            best_J = cur_J
            best_W = W.copy()

    # Canonicalize column order by descending |cumulant| (strictly O(d)-equivariant, row-perm-invariant)
    Y = Z_cal @ best_W
    scores = np.abs(np.mean(Y ** 3, axis=0)) if order == 3 else np.abs(np.mean(Y ** 4, axis=0) - 3.0)
    ord_idx = np.argsort(scores)[::-1]
    return best_W[:, ord_idx]


# ==============================================================================
# 4. Self-Enforcing Oracle Gates (Gates 0, 1, 2)
# ==============================================================================

def run_self_enforcing_gates():
    print("=" * 100)
    print("SELF-ENFORCING ORACLE GATES ( S_d x Z_2^d & O(d) 3rd-Order Basis Collapse)")
    print("=" * 100)

    # --- Gate 0: Exact Z_2^d-Invariance, S_d-Equivariance & Synthetic S_d x Z_2^d Recovery ---
    rng = np.random.default_rng(29001)
    n_cal, n_eval, d = 240, 80, 8
    # Skewed independent components (exponential shifted/scaled + mild cross-coupling)
    raw = rng.exponential(scale=1.0, size=(n_cal + n_eval, d)) - 1.0
    # Add distinct per-axis scales & weak 2-body couplings to break any symmetry
    for a in range(d):
        raw[:, a] += 0.25 * (raw[:, (a + 1) % d] ** 2 - 1.0) * (1.0 + 0.15 * a)
    XB_cal, XB_eval = col_standardize_fit_apply(raw[:n_cal], raw[n_cal:])

    pi_true = rng.permutation(d)
    s_true = rng.choice([-1.0, 1.0], size=d)
    row_perm = rng.permutation(n_cal)

    # X_k has columns permuted by inv(pi_true) so that X_k[:, pi_true] * s_true == X_B
    inv_pi = np.argsort(pi_true)
    Xk_cal_clean = (XB_cal * s_true[None, :])[:, inv_pi]
    Xk_cal = Xk_cal_clean[row_perm]
    Xk_eval = (XB_eval * s_true[None, :])[:, inv_pi]

    TB = empirical_cubic_tensor(XB_cal)
    Tk = empirical_cubic_tensor(Xk_cal)
    QB = np.abs(two_body_slice_matrix(TB))
    Qk = np.abs(two_body_slice_matrix(Tk))
    inv_err = float(np.max(np.abs(QB - Qk[np.ix_(pi_true, pi_true)])))
    assert inv_err < 1e-12, f"Gate 0 FAIL: |T_abb| invariance/equivariance err={inv_err:.2e}"

    pi_hat, s_hat, _ = solve_cubic_sd_z2d(XB_cal, Xk_cal)
    exact_match = np.array_equal(pi_hat, pi_true) and np.array_equal(s_hat, s_true)
    acc0 = top1_retrieval_acc(XB_eval, Xk_eval[:, pi_hat] * s_hat[None, :])
    assert exact_match and acc0 == 100.0, f"Gate 0 FAIL: match={exact_match}, acc={acc0:.1f}%"
    print(f"  [Gate 0] |T_abb| Z_2^d-Inv/S_d-Equiv (err={inv_err:.1e}) & Zero-Oracle S_8 x Z_2^8 Recovery (ID={acc0:.1f}%) -> PASS")

    # --- Gate 1: Exact O(d) Continuous Rotation Collapse via Skew-3rd Basis ---
    rng1 = np.random.default_rng(29002)
    n_c1, n_e1, d1 = 400, 80, 6
    # Independent skewed non-Gaussian components (Gamma with distinct skewnesses)
    S_comp = np.column_stack([rng1.gamma(shape=0.6 + 0.35 * a, scale=1.0, size=n_c1 + n_e1) for a in range(d1)])
    ZB_cal, ZB_eval = whiten_fit_apply(S_comp[:n_c1], S_comp[n_c1:])
    # Apply arbitrary dense Haar orthogonal rotation R* in O(6) + unknown row permutation
    R_true = sym_polar(rng1.normal(0.0, 1.0, size=(d1, d1)))
    p_row1 = rng1.permutation(n_c1)
    Zk_cal = (ZB_cal @ R_true)[p_row1]
    Zk_eval = ZB_eval @ R_true

    _, _, eta_before, _, _ = procrustes_diagnostics(ZB_eval, Zk_eval)
    WB = fit_ortho_cumulant_basis(ZB_cal, order=3, n_starts=10, seed=1)
    Wk = fit_ortho_cumulant_basis(Zk_cal, order=3, n_starts=10, seed=2)
    UB_cal, UB_eval = ZB_cal @ WB, ZB_eval @ WB
    Uk_cal, Uk_eval = Zk_cal @ Wk, Zk_eval @ Wk
    _, _, eta_after, _, _ = procrustes_diagnostics(UB_eval, Uk_eval)

    pi_h1, s_h1, _ = solve_cubic_sd_z2d(UB_cal, Uk_cal)
    acc1 = top1_retrieval_acc(UB_eval, Uk_eval[:, pi_h1] * s_h1[None, :])
    assert eta_after > 0.99 and acc1 == 100.0, f"Gate 1 FAIL: eta {eta_before:.3f}->{eta_after:.3f}, acc={acc1:.1f}%"
    print(f"  [Gate 1] O(6) Haar Rotation Collapse via Skew-3rd Basis (eta_perm: {eta_before:.3f} -> {eta_after:.3f}, Zero-Oracle ID={acc1:.1f}%) -> PASS")

    # --- Gate 2: Isotropic Gaussian Regime-A Null Guard (Chance Retrieval) ---
    rng2 = np.random.default_rng(29003)
    G_B_c, G_B_e = col_standardize_fit_apply(rng2.normal(size=(120, 6)), rng2.normal(size=(64, 6)))
    G_k_c, G_k_e = col_standardize_fit_apply(rng2.normal(size=(120, 6)), rng2.normal(size=(64, 6)))
    pi_n, s_n, _ = solve_cubic_sd_z2d(G_B_c, G_k_c)
    acc_null = top1_retrieval_acc(G_B_e, G_k_e[:, pi_n] * s_n[None, :])
    assert acc_null < 15.0, f"Gate 2 FAIL: null accuracy too high ({acc_null:.1f}%)"
    print(f"  [Gate 2] Zero-Leakage & Isotropic Gaussian Null Guard (Eval ID={acc_null:.1f}%, chance=1.6%) -> PASS")


# ==============================================================================
# 5. Defensive Local Cache Loaders (9xwr2, f5rn6, 384D Text)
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


def parse_gpt_answer_mat(raw_bytes: bytes) -> np.ndarray:
    arr = np.load(io.BytesIO(raw_bytes), allow_pickle=True)
    mat = np.full((93, 93), np.nan, dtype=np.float64)
    num_re = re.compile(r"-?\d+(?:\.\d+)?")
    for i in range(93):
        for j in range(93):
            val = arr[i, j]
            if val is None:
                continue
            if isinstance(val, (int, float, np.number)):
                if np.isfinite(val):
                    mat[i, j] = float(val)
            else:
                m = num_re.search(str(val))
                if m:
                    mat[i, j] = float(m.group(0))
    return symmetrize_observed(mat)


def pool_9xwr2(mats):
    with np.errstate(invalid="ignore"):
        pooled = np.nanmean(np.stack(mats, axis=0), axis=0)
    np.fill_diagonal(pooled, 0.0)
    return pooled / 7.0


def load_9xwr2(data_dir: str):
    path = os.path.join(data_dir, "9xwr2-osfstorage-archive.zip")
    if not os.path.exists(path):
        return None
    nt_mats, at_mats, g4_mats = [], [], []
    with zipfile.ZipFile(path, "r") as zf:
        for name in sorted(zf.namelist()):
            if "GPT-4/answer_mat_gpt-4_" in name and name.endswith(".npy"):
                g4_mats.append(parse_gpt_answer_mat(zf.read(name)))
        with zipfile.ZipFile(io.BytesIO(zf.read("data/data_final.zip"))) as dfz:
            all_csv = [
                i.filename for i in dfz.infolist()
                if not i.is_dir() and "__MACOSX" not in i.filename
                and not os.path.basename(i.filename).startswith(".")
                and i.filename.lower().endswith(".csv")
            ]
            for f in sorted([f for f in all_csv if "color_neurotypical/renamed_participant_matrices/" in f]):
                nt_mats.append(parse_93x93_csv(dfz.read(f)))
            for f in sorted([f for f in all_csv if "color_atypical/new_participant_matrices/" in f]):
                at_mats.append(parse_93x93_csv(dfz.read(f)))
    rng_s = np.random.default_rng(18602)
    p_nt = rng_s.permutation(len(nt_mats))
    DA_NT = pool_9xwr2([nt_mats[i] for i in p_nt[:len(nt_mats) // 2]])
    DB_NT = pool_9xwr2([nt_mats[i] for i in p_nt[len(nt_mats) // 2:]])
    p_at = rng_s.permutation(len(at_mats))
    DA_AT = pool_9xwr2([at_mats[i] for i in p_at[:len(at_mats) // 2]])
    DA_G4 = pool_9xwr2(g4_mats[:2])
    return {"DB_NT": DB_NT, "DA_NT": DA_NT, "DA_AT": DA_AT, "DA_G4": DA_G4}


def find_npz_key(npz_files, candidates):
    low_map = {k.lower(): k for k in npz_files}
    for c in candidates:
        if c.lower() in low_map:
            return low_map[c.lower()]
    for c in candidates:
        for k in npz_files:
            if c.lower() in k.lower():
                return k
    return None


def load_f5rn6_cache(data_dir: str):
    path = os.path.join(data_dir, "_cache_v22_f5rn6_v6_pool384.npz")
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=True)
    out = {}
    for canonical, cands in (
        ("DB", ["DB", "D_B", "db"]),
        ("DH1", ["DH1", "D_H1", "dh1"]),
        ("DH2", ["DH2", "D_H2", "dh2"]),
        ("DL", ["DL", "D_L", "dl"]),
    ):
        k = find_npz_key(z.files, cands)
        if k is not None:
            out[canonical] = np.asarray(z[k], dtype=np.float64)
    print(f"  [Loader] f5rn6 cache keys: {z.files} -> mapped {list(out.keys())}")
    return out if "DB" in out and "DH1" in out else None


def load_text_cache(data_dir: str):
    path = os.path.join(data_dir, "_cache_v26_text_20ng_500.npz")
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=True)
    out = {}
    for canonical, cands in (
        ("BGE", ["BGE", "emb_bge", "X_bge", "bge"]),
        ("E5", ["E5", "emb_e5", "X_e5", "e5"]),
        ("MiniLM", ["MiniLM", "emb_minilm", "X_minilm", "minilm", "mini"]),
        ("GTE", ["GTE", "emb_gte", "X_gte", "gte"]),
    ):
        k = find_npz_key(z.files, cands)
        if k is not None:
            out[canonical] = np.asarray(z[k], dtype=np.float64)
    print(f"  [Loader] text cache keys: {z.files} -> mapped {list(out.keys())} (shapes={[v.shape for v in out.values()]})")
    return out if "BGE" in out and "GTE" in out else None


def extract_coords(arr: np.ndarray, d: int) -> np.ndarray:
    """If square N x N distance matrix -> Classical MDS top-d; else N x D -> PCA top-d."""
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and np.allclose(np.diag(arr), 0.0, atol=1e-6):
        return classical_mds_top_d(arr, d)
    return pca_top_d(arr, d)


# ==============================================================================
# 6. Spectral Benchmarks (Door 1 & Door 2)
# ==============================================================================

def evaluate_pair_xray(
    name: str,
    arr_B: np.ndarray,
    arr_k: np.ndarray,
    d: int,
    n_cal: int,
    n_eval: int,
    n_reps: int = 20,
    seed: int = 29100,
):
    r"""
    Runs both Door 1 (Zero-Oracle Cubic-SdZ2d vs Raw vs pi_c-Oracle on PCA/MDS basis)
    and Door 2 (PCA vs Skew-3rd vs Kurt-4th orthogonal basis reconfiguration)
    under strict inductive Regime B splits (P_cal \cap P_eval = empty, independent row
    permutation on P_cal, random unknown mode permutation + sign flip applied to source).
    """
    XB_full = extract_coords(arr_B, d)
    Xk_full = extract_coords(arr_k, d)
    N = XB_full.shape[0]

    # Full-pool paired oracle pi_c (for transparent comparison with v28 Table 6)
    XB_all_z, _ = col_standardize_fit_apply(XB_full, XB_full)
    Xk_all_z, _ = col_standardize_fit_apply(Xk_full, Xk_full)
    _, eta_raw_pool, eta_perm_pool, pi_c_pool, _ = procrustes_diagnostics(XB_all_z, Xk_all_z)

    rng = np.random.default_rng(seed)

    # Metrics storage
    d1_raw_id, d1_sdz2d_id, d1_pic_id, d1_z2orc_id, d1_od_id = [], [], [], [], []
    d1_mode_match, d1_times = [], []

    basis_stats = {
        "PCA":      {"eta": [], "sdz2d_id": [], "pic_id": [], "od_id": []},
        "Skew-3rd": {"eta": [], "sdz2d_id": [], "pic_id": [], "od_id": []},
        "Kurt-4th": {"eta": [], "sdz2d_id": [], "pic_id": [], "od_id": []},
    }

    for rep in range(n_reps):
        perm_all = rng.permutation(N)
        idx_cal = perm_all[:n_cal]
        idx_eval = perm_all[n_cal:n_cal + n_eval]

        # Independent row permutation on source P_cal (Regime B)
        row_p = rng.permutation(n_cal)
        # Random unknown true sign flip (and keep raw mode order for Raw baseline)
        rand_s = rng.choice([-1.0, 1.0], size=d)

        # --- Door 1: Standardized PCA/MDS Basis ---
        XB_c, XB_e = col_standardize_fit_apply(XB_full[idx_cal], XB_full[idx_eval])
        Xk_c_raw, Xk_e_raw = col_standardize_fit_apply(Xk_full[idx_cal], Xk_full[idx_eval])
        Xk_c = (Xk_c_raw * rand_s[None, :])[row_p]
        Xk_e = Xk_e_raw * rand_s[None, :]

        # 1a. Raw (identity mode order) + Cubic-Ref
        TB = empirical_cubic_tensor(XB_c)
        Tk = empirical_cubic_tensor(Xk_c)
        id_pi = np.arange(d, dtype=np.int64)
        s_raw, _ = solve_z2d_given_perm(TB, Tk, id_pi)
        d1_raw_id.append(top1_retrieval_acc(XB_e, Xk_e * s_raw[None, :]))

        # 1b. Zero-Oracle Cubic-(S_d x Z_2^d)
        t0 = time.perf_counter()
        pi_hat, s_hat, _ = solve_cubic_sd_z2d(XB_c, Xk_c)
        d1_times.append(1000.0 * (time.perf_counter() - t0))
        d1_sdz2d_id.append(top1_retrieval_acc(XB_e, Xk_e[:, pi_hat] * s_hat[None, :]))
        d1_mode_match.append(100.0 * float(np.mean(pi_hat == pi_c_pool)))

        # 1c. Paired-Oracle pi_c + Cubic-Ref
        s_pic, _ = solve_z2d_given_perm(TB, Tk, pi_c_pool)
        d1_pic_id.append(top1_retrieval_acc(XB_e, Xk_e[:, pi_c_pool] * s_pic[None, :]))

        # 1d. Supervised Z_2^d Oracle (with pi_c) & O(d) Procrustes ceiling (fit on paired P_cal)
        R_cal, _, _, pi_orc, s_orc = procrustes_diagnostics(XB_c, Xk_c_raw * rand_s[None, :])
        d1_z2orc_id.append(top1_retrieval_acc(XB_e, Xk_e[:, pi_orc] * s_orc[None, :]))
        d1_od_id.append(top1_retrieval_acc(XB_e, Xk_e @ R_cal))

        # --- Door 2: Whitened Space Reconfiguration (PCA vs Skew-3rd vs Kurt-4th) ---
        ZB_c, ZB_e = whiten_fit_apply(XB_full[idx_cal], XB_full[idx_eval])
        Zk_c_paired, Zk_e = whiten_fit_apply(Xk_full[idx_cal], Xk_full[idx_eval])
        Zk_c_unp = Zk_c_paired[row_p]

        for bname, order in (("PCA", 0), ("Skew-3rd", 3), ("Kurt-4th", 4)):
            if order == 0:
                UB_c, UB_e = ZB_c, ZB_e
                Uk_c_paired, Uk_c_unp, Uk_e = Zk_c_paired, Zk_c_unp, Zk_e
            else:
                WB = fit_ortho_cumulant_basis(ZB_c, order=order, n_starts=6, seed=100 * rep + order)
                Wk = fit_ortho_cumulant_basis(Zk_c_unp, order=order, n_starts=6, seed=200 * rep + order)
                UB_c, UB_e = ZB_c @ WB, ZB_e @ WB
                Uk_c_paired = Zk_c_paired @ Wk
                Uk_c_unp = Zk_c_unp @ Wk
                Uk_e = Zk_e @ Wk

            # Measure eta_perm on paired P_cal (rotational alignment quality of the basis)
            R_b, _, eta_p, pi_b_orc, _ = procrustes_diagnostics(UB_c, Uk_c_paired)
            basis_stats[bname]["eta"].append(eta_p)
            basis_stats[bname]["od_id"].append(top1_retrieval_acc(UB_e, Uk_e @ R_b))

            # Zero-Oracle Cubic-(S_d x Z_2^d) in this reconfigured basis
            pi_b, s_b, _ = solve_cubic_sd_z2d(UB_c, Uk_c_unp)
            basis_stats[bname]["sdz2d_id"].append(top1_retrieval_acc(UB_e, Uk_e[:, pi_b] * s_b[None, :]))

            # Oracle pi_b_orc + Cubic-Ref in this basis (to isolate basis quality from S_d search)
            TB_b = empirical_cubic_tensor(UB_c)
            Tk_b = empirical_cubic_tensor(Uk_c_unp)
            s_bp, _ = solve_z2d_given_perm(TB_b, Tk_b, pi_b_orc)
            basis_stats[bname]["pic_id"].append(top1_retrieval_acc(UB_e, Uk_e[:, pi_b_orc] * s_bp[None, :]))

    return {
        "name": name,
        "d": d,
        "eta_raw_pool": eta_raw_pool,
        "eta_perm_pool": eta_perm_pool,
        "d1": {
            "raw": (float(np.mean(d1_raw_id)), ci95_half(d1_raw_id)),
            "sdz2d": (float(np.mean(d1_sdz2d_id)), ci95_half(d1_sdz2d_id)),
            "pic": (float(np.mean(d1_pic_id)), ci95_half(d1_pic_id)),
            "z2orc": (float(np.mean(d1_z2orc_id)), ci95_half(d1_z2orc_id)),
            "od": (float(np.mean(d1_od_id)), ci95_half(d1_od_id)),
            "mode_match": float(np.mean(d1_mode_match)),
            "ms": float(np.mean(d1_times)),
        },
        "d2": {
            b: {
                "eta": float(np.mean(v["eta"])),
                "sdz2d": (float(np.mean(v["sdz2d_id"])), ci95_half(v["sdz2d_id"])),
                "pic": (float(np.mean(v["pic_id"])), ci95_half(v["pic_id"])),
                "od": float(np.mean(v["od_id"])),
            }
            for b, v in basis_stats.items()
        },
    }


def run_synthetic_e2e():
    """Fast synthetic E2E test confirming full pipeline formatting and execution."""
    print("\n" + "=" * 100)
    print("SYNTHETIC E2E SANITY BENCHMARK (Verifying S_d x Z_2^d & O(d) Collapse End-to-End)")
    print("=" * 100)
    rng = np.random.default_rng(29999)
    N, d = 260, 6
    # Case A: Aligned skewed axes with mode swap + noise (Door 1 target)
    S1 = np.column_stack([rng.gamma(0.7 + 0.3 * a, 1.0, size=N) for a in range(d)])
    X_B1 = S1
    swap = np.array([2, 0, 4, 1, 5, 3])
    X_k1 = S1[:, swap] + rng.normal(0.0, 0.25, size=(N, d))

    # Case B: Dense O(6) rotation + noise (Door 2 target)
    R = sym_polar(rng.normal(size=(d, d)))
    X_k2 = (S1 @ R) + rng.normal(0.0, 0.20, size=(N, d))

    res = [
        evaluate_pair_xray("Syn-Swapped (d=6)", X_B1, X_k1, d=6, n_cal=180, n_eval=60, n_reps=6, seed=1),
        evaluate_pair_xray("Syn-O(6)Rot (d=6)", X_B1, X_k2, d=6, n_cal=180, n_eval=60, n_reps=6, seed=2),
    ]
    print_summary_tables(res)


def print_summary_tables(results):
    print("\n" + "=" * 116)
    print("  DOOR 1 BENCHMARK: ZERO-ORACLE CUBIC-(S_d x Z_2^d) vs RAW vs PAIRED-ORACLE pi_c (PCA/MDS Basis, Eval Top-1 ID% +/- 95%CI)")
    print("=" * 116)
    print(f"  {'Pair (d)':<24s} | {'eta(r->p)':<11s} | {'Raw+Cub':<11s} | {'0-Orc SdZ2d':<11s} | {'pi_c+Cub':<11s} | {'Z2d-Orc':<9s} | {'O(d)Proc':<8s} | {'pi==pic':<7s} | {'ms':>5s}")
    print("  " + "-" * 112)
    for r in results:
        d1 = r["d1"]
        print(
            f"  {r['name']:<24s} | "
            f"{r['eta_raw_pool']:.2f}->{r['eta_perm_pool']:.2f}  | "
            f"{d1['raw'][0]:4.1f}+/-{d1['raw'][1]:4.1f} | "
            f"{d1['sdz2d'][0]:4.1f}+/-{d1['sdz2d'][1]:4.1f} | "
            f"{d1['pic'][0]:4.1f}+/-{d1['pic'][1]:4.1f} | "
            f"{d1['z2orc'][0]:5.1f}%    | "
            f"{d1['od'][0]:5.1f}%   | "
            f"{d1['mode_match']:5.1f}%  | "
            f"{d1['ms']:5.1f}"
        )

    print("\n" + "=" * 116)
    print("  DOOR 2 BENCHMARK: SPACE RECONFIGURATION (PCA vs Skew-3rd vs Kurt-4th) — eta_perm & Zero-Oracle SdZ2d Eval Top-1 ID%")
    print("=" * 116)
    print(f"  {'Pair (d)':<24s} | {'PCA eta / 0-Orc / pi_c':<26s} | {'Skew-3rd eta / 0-Orc / pi_c':<28s} | {'Kurt-4th eta / 0-Orc / pi_c':<28s}")
    print("  " + "-" * 112)
    for r in results:
        p, s3, k4 = r["d2"]["PCA"], r["d2"]["Skew-3rd"], r["d2"]["Kurt-4th"]
        print(
            f"  {r['name']:<24s} | "
            f"{p['eta']:.3f} / {p['sdz2d'][0]:4.1f}% / {p['pic'][0]:4.1f}%    | "
            f"{s3['eta']:.3f} / {s3['sdz2d'][0]:4.1f}% / {s3['pic'][0]:4.1f}%      | "
            f"{k4['eta']:.3f} / {k4['sdz2d'][0]:4.1f}% / {k4['pic'][0]:4.1f}%"
        )


def main():
    parser = argparse.ArgumentParser(description="Zero-Oracle Cubic-(S_d x Z_2^d) & 3rd-Order Basis Reconfiguration")
    parser.add_argument("--dir", type=str, default=".", help="Directory containing the 3 local data caches")
    parser.add_argument("--selftest", action="store_true", help="Run self-enforcing gates + synthetic E2E only")
    parser.add_argument("--reps", type=int, default=20, help="Number of inductive repetitions per pair (default: 20)")
    args = parser.parse_args()

    t0 = time.time()
    run_self_enforcing_gates()
    if args.selftest:
        run_synthetic_e2e()
        print(f"\nSELFTEST + SYNTHETIC E2E COMPLETED IN {time.time() - t0:.2f}s.")
        return

    print("\n" + "=" * 100)
    print(f"LOADING REAL DATA CACHES FROM: {os.path.abspath(args.dir)}")
    print("=" * 100)
    d9 = load_9xwr2(args.dir)
    df = load_f5rn6_cache(args.dir)
    dt = load_text_cache(args.dir)

    results = []
    if d9 is not None:
        print("  Running 9xwr2 pairs...")
        results.append(evaluate_pair_xray("9xwr2 NT->NT (d=6)", d9["DB_NT"], d9["DA_NT"], d=6, n_cal=60, n_eval=33, n_reps=args.reps, seed=29101))
        results.append(evaluate_pair_xray("9xwr2 AT->NT (d=3)", d9["DB_NT"], d9["DA_AT"], d=3, n_cal=60, n_eval=33, n_reps=args.reps, seed=29102))
        results.append(evaluate_pair_xray("9xwr2 G4->NT (d=3)", d9["DB_NT"], d9["DA_G4"], d=3, n_cal=60, n_eval=33, n_reps=args.reps, seed=29103))
    else:
        print("  [WARN] 9xwr2-osfstorage-archive.zip not found; skipping 9xwr2.")

    if df is not None:
        print("  Running f5rn6 pairs...")
        results.append(evaluate_pair_xray("f5rn6 DH1->DB (d=6)", df["DB"], df["DH1"], d=6, n_cal=256, n_eval=128, n_reps=args.reps, seed=29201))
        if "DH2" in df:
            results.append(evaluate_pair_xray("f5rn6 DH2->DB (d=14)", df["DB"], df["DH2"], d=14, n_cal=256, n_eval=128, n_reps=args.reps, seed=29202))
    else:
        print("  [WARN] _cache_v22_f5rn6_v6_pool384.npz not found; skipping f5rn6.")

    if dt is not None:
        print("  Running 384D Text pairs...")
        results.append(evaluate_pair_xray("Text GTE->BGE (d=10)", dt["BGE"], dt["GTE"], d=10, n_cal=360, n_eval=140, n_reps=args.reps, seed=29301))
        results.append(evaluate_pair_xray("Text GTE->BGE (d=14)", dt["BGE"], dt["GTE"], d=14, n_cal=360, n_eval=140, n_reps=args.reps, seed=29302))
        if "E5" in dt:
            results.append(evaluate_pair_xray("Text E5->BGE (d=6)", dt["BGE"], dt["E5"], d=6, n_cal=360, n_eval=140, n_reps=args.reps, seed=29303))
        if "MiniLM" in dt:
            results.append(evaluate_pair_xray("Text Mini->BGE (d=6)", dt["BGE"], dt["MiniLM"], d=6, n_cal=360, n_eval=140, n_reps=args.reps, seed=29304))
    else:
        print("  [WARN] _cache_v26_text_20ng_500.npz not found; skipping 384D Text.")

    if not results:
        print("  [ERROR] No data caches found in --dir. Run with --selftest or check --dir path.")
        sys.exit(1)

    print_summary_tables(results)
    print(f"\nALL S_d x Z_2^d SPECTRAL BENCHMARKS COMPLETED IN {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()