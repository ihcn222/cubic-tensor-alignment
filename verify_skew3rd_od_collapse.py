r"""
verify_skew3rd_od_collapse.py
==================================
Standalone verification script for Table 10 (left):
  - Evaluates per-observer 3rd-order orthogonal skewness diagonalization (Skew-3rd)
    combined with zero-oracle S_d \ltimes Z_2^d alignment across f5rn6 and 384D
    pretrained text encoders (GTE, E5, MiniLM -> BGE) in Regime B and Regime A.

Usage:
  python3 -W error verify_skew3rd_od_collapse.py --selftest
  python3 verify_skew3rd_od_collapse.py --dir <DATA_DIR>
"""

import argparse
import os
import sys
import time
import numpy as np
from scipy.optimize import linear_sum_assignment


# ==============================================================================
# 1. Core Linear Algebra & Metrics
# ==============================================================================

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


def top1_retrieval_acc(X_B_eval: np.ndarray, X_k_eval: np.ndarray) -> float:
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
    D_clean = np.where(np.isfinite(D), D, np.nanmedian(D))
    D2 = D_clean ** 2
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
    Xc = X - np.mean(X, axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :d] * S[:d][None, :]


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


def sym_polar(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


# ==============================================================================
# 2. Door 1: Zero-Oracle Cubic-(S_d x Z_2^d)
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


def faq_qap_match(A: np.ndarray, B: np.ndarray, init_P: np.ndarray = None, max_iter: int = 30) -> np.ndarray:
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


def refine_sd_z2d_2opt(T_B: np.ndarray, T_k: np.ndarray, pi_init: np.ndarray, max_rounds: int = 15):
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

    FB = mode_features(T_B, M_B)
    Fk = mode_features(T_k, M_k)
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
    for pi0 in uniq_inits:
        pi_r, s_r, obj_r = refine_sd_z2d_2opt(T_B, T_k, pi0)
        if obj_r > best_obj:
            best_pi, best_s, best_obj = pi_r, s_r, obj_r
    return best_pi, best_s, best_obj


# ==============================================================================
# 3. Door 2: 3rd-Order Skewness Orthogonal Tensor Basis (Skew-3rd)
# ==============================================================================

def fit_skew3_basis(Z_cal: np.ndarray, n_starts: int = 8, max_iter: int = 120, seed: int = 0):
    n, d = Z_cal.shape
    rng = np.random.default_rng(seed)

    def eval_J(W):
        Y = Z_cal @ W
        m3 = np.mean(Y ** 3, axis=0)
        return float(np.sum(m3 ** 2))

    best_W = np.eye(d, dtype=np.float64)
    best_J = eval_J(best_W)

    for st in range(n_starts):
        W = np.eye(d, dtype=np.float64) if st == 0 else sym_polar(rng.normal(size=(d, d)))
        cur_J = eval_J(W)
        for _ in range(max_iter):
            Y = Z_cal @ W
            m3 = np.mean(Y ** 3, axis=0)
            G = (Z_cal.T @ (Y ** 2)) / float(n) * m3[None, :]
            W_prop = sym_polar(G + 1e-12 * W)
            prop_J = eval_J(W_prop)
            if prop_J > cur_J + 1e-12:
                W, cur_J = W_prop, prop_J
            else:
                accepted = False
                for step in (0.5, 0.2, 0.05):
                    W_try = sym_polar(W + step * G / (np.linalg.norm(G) + 1e-12))
                    J_try = eval_J(W_try)
                    if J_try > cur_J + 1e-12:
                        W, cur_J = W_try, J_try
                        accepted = True
                        break
                if not accepted:
                    break
        if cur_J > best_J:
            best_J, best_W = cur_J, W.copy()

    Y = Z_cal @ best_W
    ord_idx = np.argsort(np.abs(np.mean(Y ** 3, axis=0)))[::-1]
    return best_W[:, ord_idx]


# ==============================================================================
# 4. Self-Enforcing Gates (Regime B + Regime A O(d) Collapse Oracle)
# ==============================================================================

def run_self_enforcing_gates():
    print("=" * 106)
    print("SELF-ENFORCING ORACLE GATES ( Regime B & Regime A Disjoint O(d) Collapse via Skew-3rd)")
    print("=" * 106)
    rng = np.random.default_rng(29501)
    d = 6
    R_true = sym_polar(rng.normal(size=(d, d)))

    # Gate 0a: Regime B (shared unlabeled batch under unknown row perm + Haar O(6) rotation)
    S_b = np.column_stack([rng.gamma(shape=0.6 + 0.35 * a, scale=1.0, size=480) for a in range(d)])
    ZB_cb, ZB_eb = whiten_fit_apply(S_b[:400], S_b[400:])
    Zk_cb, Zk_eb = whiten_fit_apply((S_b[:400] @ R_true)[rng.permutation(400)], S_b[400:] @ R_true)
    _, _, eta_b0, _, _ = procrustes_diagnostics(ZB_eb, Zk_eb)
    WBb = fit_skew3_basis(ZB_cb, n_starts=10, seed=1)
    Wkb = fit_skew3_basis(Zk_cb, n_starts=10, seed=2)
    _, _, eta_b1, _, _ = procrustes_diagnostics(ZB_eb @ WBb, Zk_eb @ Wkb)
    pib, sb, _ = solve_cubic_sd_z2d(ZB_cb @ WBb, Zk_cb @ Wkb)
    acc_b = top1_retrieval_acc(ZB_eb @ WBb, (Zk_eb @ Wkb)[:, pib] * sb[None, :])
    assert eta_b1 > 0.99 and acc_b == 100.0, f"Gate 0a FAIL: eta {eta_b0:.3f}->{eta_b1:.3f}, acc={acc_b:.1f}%"
    print(f"  [Gate 0a] Regime-B O(6) Haar Collapse via Skew-3rd (eta: {eta_b0:.3f}->{eta_b1:.3f}, 0-Orc ID={acc_b:.1f}%) -> PASS")

    # Gate 0b: Regime A (strictly disjoint calibration batches, separated skewnesses)
    shapes_sep = [0.25, 0.55, 1.1, 2.2, 4.5, 12.0]
    S_a = np.column_stack([rng.gamma(shape=sh, scale=1.0, size=2480) for sh in shapes_sep])
    ZB_ca, ZB_ea = whiten_fit_apply(S_a[:1200], S_a[2400:])
    Zk_ca, Zk_ea = whiten_fit_apply(S_a[1200:2400] @ R_true, S_a[2400:] @ R_true)
    _, _, eta_a0, _, _ = procrustes_diagnostics(ZB_ea, Zk_ea)
    WBa = fit_skew3_basis(ZB_ca, n_starts=10, seed=3)
    Wka = fit_skew3_basis(Zk_ca, n_starts=10, seed=4)
    _, _, eta_a1, _, _ = procrustes_diagnostics(ZB_ea @ WBa, Zk_ea @ Wka)
    pia, sa, _ = solve_cubic_sd_z2d(ZB_ca @ WBa, Zk_ca @ Wka)
    acc_a = top1_retrieval_acc(ZB_ea @ WBa, (Zk_ea @ Wka)[:, pia] * sa[None, :])
    assert eta_a1 > 0.96 and acc_a >= 98.0, f"Gate 0b FAIL: eta {eta_a0:.3f}->{eta_a1:.3f}, acc={acc_a:.1f}%"
    print(f"  [Gate 0b] Regime-A Disjoint-Cal O(6) Collapse via Skew-3rd (eta: {eta_a0:.3f}->{eta_a1:.3f}, 0-Orc ID={acc_a:.1f}%) -> PASS")

    # Gate 1: Isotropic Gaussian null guard
    G_Bc, G_Be = whiten_fit_apply(rng.normal(size=(200, 6)), rng.normal(size=(80, 6)))
    G_kc, G_ke = whiten_fit_apply(rng.normal(size=(200, 6)), rng.normal(size=(80, 6)))
    WBg = fit_skew3_basis(G_Bc, n_starts=4, seed=3)
    Wkg = fit_skew3_basis(G_kc, n_starts=4, seed=4)
    pn, sn, _ = solve_cubic_sd_z2d(G_Bc @ WBg, G_kc @ Wkg)
    acc_null = top1_retrieval_acc(G_Be @ WBg, (G_ke @ Wkg)[:, pn] * sn[None, :])
    assert acc_null < 15.0, f"Gate 1 FAIL: null acc={acc_null:.1f}%"
    print(f"  [Gate 1] Zero-Leakage & Gaussian Null Guard (Eval ID={acc_null:.1f}%, chance=1.25%) -> PASS")


# ==============================================================================
# 5. Cache Loaders (f5rn6 shard_0..3 & 384D Text)
# ==============================================================================

def load_f5rn6_cache(data_dir: str):
    path = os.path.join(data_dir, "_cache_v22_f5rn6_v6_pool384.npz")
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=True)
    files = list(z.files)
    if all(k in files for k in ("shard_0", "shard_1", "shard_2", "shard_3")):
        out = {
            "DB": np.asarray(z["shard_0"], dtype=np.float64),
            "DH1": np.asarray(z["shard_1"], dtype=np.float64),
            "DH2": np.asarray(z["shard_2"], dtype=np.float64),
            "DL": np.asarray(z["shard_3"], dtype=np.float64),
        }
    else:
        out = {k: np.asarray(z[k], dtype=np.float64) for k in files}
    # Sanity check RDM correlation
    m = ~np.eye(out["DB"].shape[0], dtype=bool)
    r01 = float(np.corrcoef(out["DB"][m], out["DH1"][m])[0, 1])
    r02 = float(np.corrcoef(out["DB"][m], out["DH2"][m])[0, 1])
    print(f"  [Loader] f5rn6 loaded {out['DB'].shape} (r(DB,DH1)={r01:+.4f}, r(DB,DH2)={r02:+.4f})")
    return out


def load_text_cache(data_dir: str):
    path = os.path.join(data_dir, "_cache_v26_text_20ng_500.npz")
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=True)
    out = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
    print(f"  [Loader] text loaded keys={list(out.keys())} shape={out['BGE'].shape}")
    return out


def extract_coords(arr: np.ndarray, d: int) -> np.ndarray:
    if arr.ndim == 2 and arr.shape[0] == arr.shape[1] and np.allclose(np.diag(arr), 0.0, atol=1e-6):
        return classical_mds_top_d(arr, d)
    return pca_top_d(arr, d)


# ==============================================================================
# 6. Main Benchmark Evaluator (Regime B & Regime A, with F_hat vs F_pic diagnostic)
# ==============================================================================

def evaluate_pair(
    name: str,
    arr_B: np.ndarray,
    arr_k: np.ndarray,
    d: int,
    regime: str,
    n_reps: int = 15,
    seed: int = 29600,
):
    XB_full = extract_coords(arr_B, d)
    Xk_full = extract_coords(arr_k, d)
    N = XB_full.shape[0]
    rng = np.random.default_rng(seed)

    if regime == "B":
        n_cal = int(0.70 * N)
        n_eval = N - n_cal
    else:
        # Regime A: disjoint calibration batches for B and k, plus disjoint eval
        n_eval = int(0.24 * N)
        n_cal = (N - n_eval) // 2

    pca_eta, pca_0orc, pca_pic, pca_od = [], [], [], []
    sk3_eta, sk3_0orc, sk3_pic, sk3_od = [], [], [], []
    # 1-bit diagnostic on Skew-3rd: fraction of reps where F_hat >= F_pic
    f_hat_ge_f_pic = 0

    for rep in range(n_reps):
        perm = rng.permutation(N)
        if regime == "B":
            idx_B_cal = perm[:n_cal]
            idx_k_cal = perm[:n_cal][rng.permutation(n_cal)]  # independent row perm
            idx_eval = perm[n_cal:n_cal + n_eval]
        else:
            idx_B_cal = perm[:n_cal]
            idx_k_cal = perm[n_cal:2 * n_cal]
            idx_eval = perm[2 * n_cal:2 * n_cal + n_eval]

        ZB_c, ZB_e = whiten_fit_apply(XB_full[idx_B_cal], XB_full[idx_eval])
        Zk_c, Zk_e = whiten_fit_apply(Xk_full[idx_k_cal], Xk_full[idx_eval])

        # --- PCA whitened basis ---
        R_p, _, eta_p, pi_p_orc, _ = procrustes_diagnostics(ZB_e, Zk_e)
        pca_eta.append(eta_p)
        pca_od.append(top1_retrieval_acc(ZB_e, Zk_e @ R_p))

        pi_p_hat, s_p_hat, _ = solve_cubic_sd_z2d(ZB_c, Zk_c)
        pca_0orc.append(top1_retrieval_acc(ZB_e, Zk_e[:, pi_p_hat] * s_p_hat[None, :]))
        s_p_pic, _ = solve_z2d_given_perm(empirical_cubic_tensor(ZB_c), empirical_cubic_tensor(Zk_c), pi_p_orc)
        pca_pic.append(top1_retrieval_acc(ZB_e, Zk_e[:, pi_p_orc] * s_p_pic[None, :]))

        # --- Skew-3rd basis ---
        WB = fit_skew3_basis(ZB_c, n_starts=6, seed=100 * rep + 3)
        Wk = fit_skew3_basis(Zk_c, n_starts=6, seed=200 * rep + 3)
        UB_c, UB_e = ZB_c @ WB, ZB_e @ WB
        Uk_c, Uk_e = Zk_c @ Wk, Zk_e @ Wk

        R_s, _, eta_s, pi_s_orc, _ = procrustes_diagnostics(UB_e, Uk_e)
        sk3_eta.append(eta_s)
        sk3_od.append(top1_retrieval_acc(UB_e, Uk_e @ R_s))

        pi_s_hat, s_s_hat, F_hat = solve_cubic_sd_z2d(UB_c, Uk_c)
        sk3_0orc.append(top1_retrieval_acc(UB_e, Uk_e[:, pi_s_hat] * s_s_hat[None, :]))

        TB_s = empirical_cubic_tensor(UB_c)
        Tk_s = empirical_cubic_tensor(Uk_c)
        s_s_pic, F_pic = solve_z2d_given_perm(TB_s, Tk_s, pi_s_orc)
        sk3_pic.append(top1_retrieval_acc(UB_e, Uk_e[:, pi_s_orc] * s_s_pic[None, :]))
        if F_hat >= F_pic - 1e-12:
            f_hat_ge_f_pic += 1

    return {
        "name": name,
        "reg": regime,
        "pca_eta": float(np.mean(pca_eta)),
        "pca_0orc": (float(np.mean(pca_0orc)), ci95_half(pca_0orc)),
        "pca_pic": float(np.mean(pca_pic)),
        "sk3_eta": float(np.mean(sk3_eta)),
        "sk3_0orc": (float(np.mean(sk3_0orc)), ci95_half(sk3_0orc)),
        "sk3_pic": float(np.mean(sk3_pic)),
        "od_ceil": float(np.mean(sk3_od)),
        "f_ge_pct": 100.0 * f_hat_ge_f_pic / n_reps,
    }


def print_table(results):
    print("\n" + "=" * 124)
    print("  BENCHMARK: PCA vs SKEW-3RD BASIS ACROSS f5rn6 & HIGHER-d TEXT PAIRS (REGIME B & REGIME A DISJOINT)")
    print("=" * 124)
    print(
        f"  {'Pair (d)':<23s} | {'Reg':<3s} | {'PCA eta':>7s} | {'PCA 0-Orc':<11s} | {'PCA pic':>7s} | "
        f"{'Sk3 eta':>7s} | {'Sk3 0-Orc':<11s} | {'Sk3 pic':>7s} | {'O(d)Ceil':>8s} | {'F>=Fpic':>7s}"
    )
    print("  " + "-" * 120)
    for r in results:
        print(
            f"  {r['name']:<23s} |  {r['reg']}  | "
            f"{r['pca_eta']:7.3f} | {r['pca_0orc'][0]:4.1f}+/-{r['pca_0orc'][1]:4.1f} | {r['pca_pic']:6.1f}% | "
            f"{r['sk3_eta']:7.3f} | {r['sk3_0orc'][0]:4.1f}+/-{r['sk3_0orc'][1]:4.1f} | {r['sk3_pic']:6.1f}% | "
            f"{r['od_ceil']:7.1f}% | {r['f_ge_pct']:6.1f}%"
        )


def main():
    parser = argparse.ArgumentParser(description="Skew-3rd O(d) Basis Collapse Across f5rn6 and Deep Text Encoders")
    parser.add_argument("--dir", type=str, default=".", help="Directory containing caches")
    parser.add_argument("--selftest", action="store_true", help="Run gates + synthetic E2E only")
    parser.add_argument("--reps", type=int, default=15, help="Repetitions per condition (default: 15)")
    args = parser.parse_args()

    t0 = time.time()
    run_self_enforcing_gates()
    if args.selftest:
        rng = np.random.default_rng(29777)
        S = np.column_stack([rng.gamma(0.7 + 0.3 * a, 1.0, size=320) for a in range(6)])
        R = sym_polar(rng.normal(size=(6, 6)))
        syn_res = [
            evaluate_pair("Syn-O(6)Rot (d=6)", S, S @ R + rng.normal(0, 0.2, S.shape), d=6, regime="B", n_reps=5, seed=1),
            evaluate_pair("Syn-O(6)Rot (d=6)", S, S @ R + rng.normal(0, 0.2, S.shape), d=6, regime="A", n_reps=5, seed=2),
        ]
        print_table(syn_res)
        print(f"\nSELFTEST COMPLETED IN {time.time() - t0:.2f}s.")
        return

    df = load_f5rn6_cache(args.dir)
    dt = load_text_cache(args.dir)
    results = []

    if df is not None:
        print("  Running f5rn6 pairs (Regime B & Regime A)...")
        results.append(evaluate_pair("f5rn6 DH1->DB (d=6)", df["DB"], df["DH1"], d=6, regime="B", n_reps=args.reps, seed=29601))
        results.append(evaluate_pair("f5rn6 DH1->DB (d=6)", df["DB"], df["DH1"], d=6, regime="A", n_reps=args.reps, seed=29602))
        results.append(evaluate_pair("f5rn6 DH2->DB (d=14)", df["DB"], df["DH2"], d=14, regime="B", n_reps=args.reps, seed=29603))

    if dt is not None:
        print("  Running 384D Text pairs (GTE / E5 / MiniLM at d=10, 14; Regime B & A)...")
        results.append(evaluate_pair("Text GTE->BGE (d=10)", dt["BGE"], dt["GTE"], d=10, regime="B", n_reps=args.reps, seed=29611))
        results.append(evaluate_pair("Text GTE->BGE (d=14)", dt["BGE"], dt["GTE"], d=14, regime="B", n_reps=args.reps, seed=29612))
        results.append(evaluate_pair("Text GTE->BGE (d=14)", dt["BGE"], dt["GTE"], d=14, regime="A", n_reps=args.reps, seed=29613))
        results.append(evaluate_pair("Text E5->BGE (d=10)", dt["BGE"], dt["E5"], d=10, regime="B", n_reps=args.reps, seed=29614))
        results.append(evaluate_pair("Text E5->BGE (d=14)", dt["BGE"], dt["E5"], d=14, regime="B", n_reps=args.reps, seed=29615))
        results.append(evaluate_pair("Text E5->BGE (d=14)", dt["BGE"], dt["E5"], d=14, regime="A", n_reps=args.reps, seed=29616))
        results.append(evaluate_pair("Text Mini->BGE (d=10)", dt["BGE"], dt["MiniLM"], d=10, regime="B", n_reps=args.reps, seed=29617))
        results.append(evaluate_pair("Text Mini->BGE (d=14)", dt["BGE"], dt["MiniLM"], d=14, regime="B", n_reps=args.reps, seed=29618))

    if not results:
        print("  [ERROR] No caches loaded.")
        sys.exit(1)

    print_table(results)
    print(f"\nALL SKEW-3RD O(d) BENCHMARKS COMPLETED IN {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()