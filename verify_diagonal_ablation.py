r"""
verify_diagonal_ablation.py
================================
Standalone verification script for Table 10 (right):
  - Zero-hyperparameter ablation in Skew-3rd space comparing Full-T, OffDiag-T,
    and UnitSlice objectives for S_d permutation matching prior to Z_2^d sign recovery.

Usage:
  python3 -W error verify_diagonal_ablation.py --selftest
  python3 verify_diagonal_ablation.py --dir <DATA_DIR>
"""

import argparse
import os
import sys
import time
import numpy as np
from scipy.optimize import linear_sum_assignment


def whiten_fit_apply(X_cal: np.ndarray, X_eval: np.ndarray):
    mu = np.mean(X_cal, axis=0, keepdims=True)
    Xc, Xe = X_cal - mu, X_eval - mu
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0])
    evals, evecs = np.linalg.eigh(cov)
    idx = np.argsort(evals)[::-1]
    W = evecs[:, idx] @ np.diag(1.0 / np.sqrt(np.maximum(evals[idx], 1e-10)))
    return Xc @ W, Xe @ W


def pca_top_d(X: np.ndarray, d: int) -> np.ndarray:
    Xc = X - np.mean(X, axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    return U[:, :d] * S[:d][None, :]


def top1_acc(XB: np.ndarray, Xk: np.ndarray) -> float:
    Ub = XB / np.maximum(np.linalg.norm(XB, axis=1, keepdims=True), 1e-12)
    Uk = Xk / np.maximum(np.linalg.norm(Xk, axis=1, keepdims=True), 1e-12)
    return 100.0 * float(np.mean(np.argmax(Ub @ Uk.T, axis=1) == np.arange(XB.shape[0])))


def ci95_half(vals) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    return 1.96 * float(np.std(arr, ddof=1)) / np.sqrt(len(arr)) if len(arr) > 1 else 0.0


def sym_polar(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def procrustes_diag(XB: np.ndarray, Xk: np.ndarray):
    U, _, Vt = np.linalg.svd(Xk.T @ XB)
    R = U @ Vt
    d = R.shape[0]
    r, c = linear_sum_assignment(-(R ** 2))
    pi_c = np.zeros(d, dtype=np.int64)
    for ri, ci in zip(r, c):
        pi_c[ci] = ri
    eta = float(np.sum(R[pi_c, np.arange(d)] ** 2) / d)
    return R, eta, pi_c


def empirical_cubic_tensor(X: np.ndarray) -> np.ndarray:
    return np.einsum("ia,ib,ic->abc", X, X, X, optimize=True) / float(X.shape[0])


def two_body_slice(T: np.ndarray) -> np.ndarray:
    idx = np.arange(T.shape[0])
    return T[:, idx, idx]


def solve_z2d_given_perm(T_B: np.ndarray, T_k: np.ndarray, pi: np.ndarray, max_sweeps: int = 20):
    d = T_B.shape[0]
    T_kp = T_k[pi][:, pi][:, :, pi]
    M_B, M_kp = two_body_slice(T_B), two_body_slice(T_kp)
    diag_t = np.diag(M_B) * np.diag(M_kp)
    h_tilde = diag_t + 3.0 * (np.sum(M_B * M_kp, axis=1) - diag_t)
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
            field_a = float(h_tilde[a]) + 3.0 * float(s @ W_pure[a] @ s)
            if -2.0 * s[a] * field_a > 1e-12:
                s[a] = -s[a]
                improved = True
        if not improved:
            break
    obj = float(((W @ s) @ s) @ s)
    return s, obj


def faq_qap(A: np.ndarray, B: np.ndarray, init_P: np.ndarray = None, max_iter: int = 30) -> np.ndarray:
    d = A.shape[0]
    P = np.full((d, d), 1.0 / d) if init_P is None else init_P.astype(np.float64).copy()
    for _ in range(max_iter):
        grad = A @ P @ B.T + A.T @ P @ B
        r, c = linear_sum_assignment(-grad)
        Q = np.zeros((d, d))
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


def refine_2opt(T_B_match: np.ndarray, T_k_match: np.ndarray, pi_init: np.ndarray, max_rounds: int = 12):
    d = T_B_match.shape[0]
    pi = pi_init.copy()
    s, best_obj = solve_z2d_given_perm(T_B_match, T_k_match, pi)
    for _ in range(max_rounds):
        best_move, best_cand = None, best_obj + 1e-12
        for a in range(d):
            for b in range(a + 1, d):
                pi_try = pi.copy()
                pi_try[a], pi_try[b] = pi_try[b], pi_try[a]
                W_try = T_B_match * T_k_match[pi_try][:, pi_try][:, :, pi_try]
                for sa in (-1.0, 1.0):
                    for sb in (-1.0, 1.0):
                        s_try = s.copy()
                        s_try[a], s_try[b] = sa, sb
                        val = float(((W_try @ s_try) @ s_try) @ s_try)
                        if val > best_cand:
                            best_cand = val
                            best_move = (pi_try, s_try)
        if best_move is not None:
            pi, s = best_move
            s, best_obj = solve_z2d_given_perm(T_B_match, T_k_match, pi)
        else:
            break
    return pi, s, best_obj


def transform_tensor_for_matching(T: np.ndarray, mode: str) -> np.ndarray:
    """
    Entity-separation transforms for S_d matching (zero hyperparameters):
      - 'full': raw T (full-tensor baseline)
      - 'offdiag': zero out diagonal T_{aaa} = 0 (pure cross-axis relational graph)
      - 'unit_slice': divide T_{abc} by (e_a e_b e_c)^{1/3} where e_a = ||T_{a,:,:}||_F
                      (quotients out per-mode amplitude / skewness height)
    """
    d = T.shape[0]
    if mode == "full":
        return T.copy()
    if mode == "offdiag":
        Tout = T.copy()
        idx = np.arange(d)
        Tout[idx, idx, idx] = 0.0
        return Tout
    if mode == "unit_slice":
        e = np.sqrt(np.sum(T ** 2, axis=(1, 2)))
        inv_e = 1.0 / np.maximum(e, 1e-12) ** (1.0 / 3.0)
        return T * inv_e[:, None, None] * inv_e[None, :, None] * inv_e[None, None, :]
    raise ValueError(mode)


def solve_sd_z2d_ablation(T_B_full: np.ndarray, T_k_full: np.ndarray, mode: str):
    """Find pi in S_d using mode-transformed tensor, then recover final signs s on FULL T."""
    d = T_B_full.shape[0]
    TB_m = transform_tensor_for_matching(T_B_full, mode)
    Tk_m = transform_tensor_for_matching(T_k_full, mode)
    MB, Mk = two_body_slice(TB_m), two_body_slice(Tk_m)
    QB, Qk = np.abs(MB), np.abs(Mk)

    inits = [
        np.arange(d, dtype=np.int64),
        faq_qap(QB, Qk, init_P=None),
        faq_qap(MB ** 2, Mk ** 2, init_P=None),
    ]
    seen, uniq = set(), []
    for p in inits:
        k = tuple(p.tolist())
        if k not in seen:
            seen.add(k)
            uniq.append(p)

    best_pi, best_obj = None, -np.inf
    for pi0 in uniq:
        pi_r, _, obj_r = refine_2opt(TB_m, Tk_m, pi0)
        if obj_r > best_obj:
            best_pi, best_obj = pi_r, obj_r

    # Final sign recovery always uses FULL tensor T
    s_final, _ = solve_z2d_given_perm(T_B_full, T_k_full, best_pi)
    return best_pi, s_final


def fit_skew3_basis(Z_cal: np.ndarray, n_starts: int = 6, max_iter: int = 120, seed: int = 0):
    n, d = Z_cal.shape
    rng = np.random.default_rng(seed)

    def eval_J(W):
        m3 = np.mean((Z_cal @ W) ** 3, axis=0)
        return float(np.sum(m3 ** 2))

    best_W = np.eye(d)
    best_J = eval_J(best_W)
    for st in range(n_starts):
        W = np.eye(d) if st == 0 else sym_polar(rng.normal(size=(d, d)))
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
    ord_idx = np.argsort(np.abs(np.mean((Z_cal @ best_W) ** 3, axis=0)))[::-1]
    return best_W[:, ord_idx]


def run_selftest():
    print("=" * 100)
    print("GATE 0: Synthetic Diagonal-Hijack Stress Test (Inverted 1D Skewness Ranks + Intact OffDiag Graph)")
    print("=" * 100)
    rng = np.random.default_rng(29801)
    n_c, n_e, d = 600, 80, 6
    # Asymmetric directed chain a -> a+1 (no cyclic symmetry!) + distinct edge weights
    Z = rng.normal(size=(n_c + n_e, d))
    X = Z.copy()
    for a in range(d - 1):
        X[:, a] += (0.35 + 0.06 * a) * (Z[:, a + 1] ** 2 - 1.0)
    # Deliberately give B and k OPPOSITE huge 1D skewness ranks while keeping identical off-diag chain
    XB, Xk = X.copy(), X.copy()
    for a in range(d):
        XB[:, a] += (0.20 + 0.25 * a) * (Z[:, a] ** 2 - 1.0)
        Xk[:, a] += (0.20 + 0.25 * (d - 1 - a)) * (Z[:, a] ** 2 - 1.0)
    def std_cols(A, B):
        mu, sd = A.mean(0, keepdims=True), np.maximum(A.std(0, keepdims=True), 1e-12)
        return (A - mu) / sd, (B - mu) / sd
    XB_c, XB_e = std_cols(XB[:n_c], XB[n_c:])
    pi_true = rng.permutation(d)
    s_true = rng.choice([-1.0, 1.0], size=d)
    inv_pi = np.argsort(pi_true)
    Xk_c, Xk_e = std_cols((Xk[:n_c] * s_true[None, :])[:, inv_pi], (Xk[n_c:] * s_true[None, :])[:, inv_pi])
    Xk_c = Xk_c[rng.permutation(n_c)]

    TB, Tk = empirical_cubic_tensor(XB_c), empirical_cubic_tensor(Xk_c)
    for mode in ("full", "offdiag", "unit_slice"):
        pi_h, s_h = solve_sd_z2d_ablation(TB, Tk, mode)
        acc = top1_acc(XB_e, Xk_e[:, pi_h] * s_h[None, :])
        pm = 100.0 * float(np.mean(pi_h == pi_true))
        print(f"  mode={mode:<10s} -> pi_match={pm:5.1f}%, Eval ID={acc:5.1f}%")
        if mode == "offdiag":
            assert pm == 100.0 and np.array_equal(s_h, s_true), f"Gate 0 FAIL on offdiag: pm={pm}"
    print("  [Gate 0] Diagonal-Hijack Separation Oracle -> PASS")


def run_text_ablation(data_dir: str, n_reps: int = 12):
    path = os.path.join(data_dir, "_cache_v26_text_20ng_500.npz")
    if not os.path.exists(path):
        print(f"[ERROR] {path} not found.")
        sys.exit(1)
    z = np.load(path, allow_pickle=True)
    dt = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}

    configs = [
        ("Text GTE->BGE (d=10)", "GTE", 10, "B", 29901),
        ("Text GTE->BGE (d=14)", "GTE", 14, "B", 29902),
        ("Text GTE->BGE (d=14)", "GTE", 14, "A", 29903),
        ("Text E5->BGE  (d=14)", "E5",  14, "B", 29904),
        ("Text Mini->BGE(d=14)", "MiniLM", 14, "B", 29905),
    ]

    print("\n" + "=" * 116)
    print("  DIAGONAL ABLATION IN SKEW-3RD SPACE (Eval Top-1 ID% +/- 95%CI; Zero-Oracle Full vs OffDiag vs UnitSlice)")
    print("=" * 116)
    print(f"  {'Pair (d)':<21s} | {'Reg':<3s} | {'Sk3 eta':>7s} | {'Full-T':<11s} | {'OffDiag-T':<11s} | {'UnitSlice':<11s} | {'pi_c+Full':>9s} | {'O(d)Ceil':>8s}")
    print("  " + "-" * 112)

    for label, src, d, reg, seed in configs:
        XB_full = pca_top_d(dt["BGE"], d)
        Xk_full = pca_top_d(dt[src], d)
        N = XB_full.shape[0]
        rng = np.random.default_rng(seed)
        if reg == "B":
            n_cal, n_eval = int(0.70 * N), N - int(0.70 * N)
        else:
            n_eval = int(0.24 * N)
            n_cal = (N - n_eval) // 2

        etas, acc_full, acc_off, acc_unit, acc_pic, acc_od = [], [], [], [], [], []
        for rep in range(n_reps):
            perm = rng.permutation(N)
            if reg == "B":
                iB = perm[:n_cal]
                ik = perm[:n_cal][rng.permutation(n_cal)]
                ie = perm[n_cal:n_cal + n_eval]
            else:
                iB = perm[:n_cal]
                ik = perm[n_cal:2 * n_cal]
                ie = perm[2 * n_cal:2 * n_cal + n_eval]

            ZB_c, ZB_e = whiten_fit_apply(XB_full[iB], XB_full[ie])
            Zk_c, Zk_e = whiten_fit_apply(Xk_full[ik], Xk_full[ie])
            WB = fit_skew3_basis(ZB_c, n_starts=6, seed=100 * rep + 3)
            Wk = fit_skew3_basis(Zk_c, n_starts=6, seed=200 * rep + 3)
            UB_c, UB_e = ZB_c @ WB, ZB_e @ WB
            Uk_c, Uk_e = Zk_c @ Wk, Zk_e @ Wk

            R_s, eta_s, pi_orc = procrustes_diag(UB_e, Uk_e)
            etas.append(eta_s)
            acc_od.append(top1_acc(UB_e, Uk_e @ R_s))

            TB, Tk = empirical_cubic_tensor(UB_c), empirical_cubic_tensor(Uk_c)
            s_pic, _ = solve_z2d_given_perm(TB, Tk, pi_orc)
            acc_pic.append(top1_acc(UB_e, Uk_e[:, pi_orc] * s_pic[None, :]))

            for mode, bucket in (("full", acc_full), ("offdiag", acc_off), ("unit_slice", acc_unit)):
                pi_h, s_h = solve_sd_z2d_ablation(TB, Tk, mode)
                bucket.append(top1_acc(UB_e, Uk_e[:, pi_h] * s_h[None, :]))

        print(
            f"  {label:<21s} |  {reg}  | {np.mean(etas):7.3f} | "
            f"{np.mean(acc_full):4.1f}+/-{ci95_half(acc_full):4.1f} | "
            f"{np.mean(acc_off):4.1f}+/-{ci95_half(acc_off):4.1f} | "
            f"{np.mean(acc_unit):4.1f}+/-{ci95_half(acc_unit):4.1f} | "
            f"{np.mean(acc_pic):8.1f}% | {np.mean(acc_od):7.1f}%"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, default=".")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--reps", type=int, default=12)
    args = parser.parse_args()
    t0 = time.time()
    run_selftest()
    if args.selftest:
        print(f"\nSELFTEST COMPLETED IN {time.time() - t0:.2f}s.")
        return
    run_text_ablation(args.dir, n_reps=args.reps)
    print(f"\nALL DIAGONAL ABLATIONS COMPLETED IN {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()