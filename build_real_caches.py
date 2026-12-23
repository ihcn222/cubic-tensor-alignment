#!/usr/bin/env python3
"""
build_real_caches.py
====================
Deterministic real-data cache builder for:
  1. `_cache_v22_f5rn6_v6_pool384.npz` (from unmodified OSF `f5rn6-osfstorage-archive.zip`)
  2. `_cache_v26_text_20ng_500.npz`    (from `20 Newsgroups` test set + 4 Hugging Face 384D encoders)

All splitting seeds, filtering rules, model identifiers, prompts, and output
dtypes match the original paper experiments verbatim (zero drift).

Usage:
  # Run pure-NumPy standalone oracle gates (no downloads, ~1s):
  python3 -W error build_real_caches.py --selftest

  # Build OSF f5rn6 cache (pure Python + NumPy; requires f5rn6-osfstorage-archive.zip):
  python3 -W error build_real_caches.py --f5rn6-zip /path/to/f5rn6-osfstorage-archive.zip --dir .

  # Build 384D pretrained text embedding cache (requires scikit-learn + sentence-transformers):
  python3 -W error build_real_caches.py --text --dir .

  # Verify SHA-256 of existing caches in --dir (exits 2 if missing, 1 if mismatch):
  python3 -W error build_real_caches.py --verify-only --dir .
"""

import argparse
import csv
import hashlib
import io
import os
import re
import sys
import time
import zipfile
import numpy as np

EPS = 1e-12

EXPECTED_SHA256 = {
    "_cache_v22_f5rn6_v6_pool384.npz": "2fe17b0a08502b1569bb5ad4f784232579c54dd21b8a2880c1fed5d65cfd394d",
    "_cache_v26_text_20ng_500.npz": "5ff133be81c3ac9d14dea7481ecd430ac0c1dfe9b3dc04471f6771b4a6dacd7d",
}

TEXT_MODELS = [
    ("BGE",    "BAAI/bge-small-en-v1.5",                 ""),
    ("E5",     "intfloat/e5-small-v2",                   "passage: "),
    ("MiniLM", "sentence-transformers/all-MiniLM-L6-v2", ""),
    ("GTE",    "thenlper/gte-small",                     ""),
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _symmetrize_nan(M: np.ndarray) -> np.ndarray:
    """Symmetrize a matrix without letting single-sided NaNs destroy valid entries."""
    M = np.asarray(M, dtype=np.float64)
    fin_M = np.isfinite(M)
    fin_T = np.isfinite(M.T)
    both = fin_M & fin_T
    S = np.full_like(M, np.nan)
    S = np.where(both, 0.5 * (M + M.T), S)
    S = np.where(fin_M & (~fin_T), M, S)
    S = np.where((~fin_M) & fin_T, M.T, S)
    return S


def _symmetrize_and_fill(M: np.ndarray) -> np.ndarray:
    S = _symmetrize_nan(M)
    mask = np.isfinite(S)
    if not np.all(mask):
        med = float(np.nanmedian(S[mask])) if np.any(mask) else 0.0
        S = np.where(mask, S, med)
    np.fill_diagonal(S, 0.0)
    return S


def _offdiag_corr(A: np.ndarray, B: np.ndarray) -> float:
    m = A.shape[0]
    iu = np.triu_indices(m, k=1)
    a = A[iu] - np.mean(A[iu])
    b = B[iu] - np.mean(B[iu])
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > EPS else 0.0


def _accum_f5rn6_rdm(sub: np.ndarray, n_obj: int = 1854) -> np.ndarray:
    """Accumulate odd-one-out dissimilarity matrix D(u, v) = 1 - P(other is odd-one-out | {u,v,other})."""
    a, b, c, odd = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
    Nf = np.zeros(n_obj * n_obj, dtype=np.int64)
    Kf = np.zeros(n_obj * n_obj, dtype=np.int64)
    for x, y, other in ((a, b, 2), (a, c, 1), (b, c, 0)):
        u = np.minimum(x, y).astype(np.int64)
        v = np.maximum(x, y).astype(np.int64)
        flat = u * n_obj + v
        Nf += np.bincount(flat, minlength=n_obj * n_obj)
        Kf += np.bincount(flat, weights=(odd == other).astype(np.int64), minlength=n_obj * n_obj).astype(np.int64)
    Nm = Nf.reshape(n_obj, n_obj)
    Km = Kf.reshape(n_obj, n_obj)
    Nm = Nm + Nm.T
    Km = Km + Km.T
    Dm = np.full((n_obj, n_obj), np.nan, dtype=np.float64)
    obs = Nm > 0
    Dm[obs] = 1.0 - (Km[obs] / Nm[obs])
    np.fill_diagonal(Dm, 0.0)
    return Dm


def build_f5rn6_cache(zip_path: str, out_dir: str, pool_size: int = 384) -> str:
    """
    Build `_cache_v22_f5rn6_v6_pool384.npz` from unmodified `f5rn6-osfstorage-archive.zip`
    (Hebart et al., 2020, https://osf.io/f5rn6/).
    Exact protocol: noise_ceiling == "0", seed=18001, 50% DB / 20% DH1 / 20% DH2 / 10% DL,
    pool_ids = np.sort(default_rng(2026).choice(1854, size=384, replace=False)).
    """
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Missing OSF f5rn6 archive: {zip_path}")

    t0 = time.time()
    n_obj = 1854
    rows = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        target_member = next(
            (n for n in zf.namelist()
             if "triplets_large_final_correctednc_correctedorder.csv" in n and "__MACOSX" not in n),
            None,
        )
        if target_member is None:
            raise RuntimeError("Could not locate triplets_large_final_correctednc_correctedorder.csv in f5rn6 zip.")

        print(f"[f5rn6] Reading {target_member} ...")
        with zf.open(target_member, "r") as raw:
            txt = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
            header = txt.readline().strip().split("\t")
            if len(header) < 6:
                header = header[0].split()
            h_low = [h.strip().lower() for h in header]
            c1, c2, c3 = h_low.index("image1"), h_low.index("image2"), h_low.index("image3")
            cch, cnc = h_low.index("choice"), h_low.index("noise_ceiling")
            max_c = max(c1, c2, c3, cch, cnc)
            for r in csv.reader(txt, delimiter="\t"):
                if len(r) > max_c and r[cnc] == "0":
                    rows.append((int(r[c1]) - 1, int(r[c2]) - 1, int(r[c3]) - 1, int(r[cch]) - 1))

    arr = np.asarray(rows, dtype=np.int32)
    assert arr.shape[0] > 4_000_000, f"f5rn6 row count too small: {arr.shape[0]}"
    rng_s = np.random.default_rng(18001)
    perm = rng_s.permutation(arr.shape[0])
    n = arr.shape[0]
    b_end, h1_end, h2_end = int(0.50 * n), int(0.70 * n), int(0.90 * n)

    DB_full = _accum_f5rn6_rdm(arr[perm[:b_end]], n_obj=n_obj)
    DH1_full = _accum_f5rn6_rdm(arr[perm[b_end:h1_end]], n_obj=n_obj)
    DH2_full = _accum_f5rn6_rdm(arr[perm[h1_end:h2_end]], n_obj=n_obj)
    DL_full = _accum_f5rn6_rdm(arr[perm[h2_end:]], n_obj=n_obj)

    rng_pool = np.random.default_rng(2026)
    pool_ids = np.sort(rng_pool.choice(n_obj, size=pool_size, replace=False))
    shards = [
        _symmetrize_and_fill(M[np.ix_(pool_ids, pool_ids)])
        for M in (DH1_full, DH2_full, DL_full, DB_full)
    ]

    r_h1_h2 = _offdiag_corr(shards[0], shards[1])
    r_b_h1 = _offdiag_corr(shards[3], shards[0])
    assert r_b_h1 > 0.30 and r_h1_h2 > 0.20, (
        f"f5rn6 alignment gate failed: r(DB,DH1)={r_b_h1:+.4f}, r(DH1,DH2)={r_h1_h2:+.4f}"
    )

    os.makedirs(out_dir, exist_ok=True)
    cache_name = f"_cache_v22_f5rn6_v6_pool{pool_size}.npz"
    cache_path = os.path.join(os.path.abspath(out_dir), cache_name)
    np.savez_compressed(cache_path, **{f"shard_{i}": shards[i] for i in range(4)})
    digest = sha256_file(cache_path)
    exp = EXPECTED_SHA256.get(cache_name)
    match_str = "EXACT SHA-256 MATCH" if digest == exp else f"differs from reference ({exp})"
    print(
        f"[f5rn6] Built {cache_name} from {n:,} trials in {time.time() - t0:.1f}s "
        f"(r(DB,DH1)={r_b_h1:+.4f}, r(DH1,DH2)={r_h1_h2:+.4f})\n"
        f"        SHA-256: {digest} [{match_str}]"
    )
    return cache_path


def filter_and_select_docs(raw_texts: list, n_docs: int = 500, seed: int = 2026) -> list:
    """Deterministic whitespace normalization, 80..600 char length filter, deduplication, and sorted sampling."""
    clean_texts = []
    seen = set()
    for txt in raw_texts:
        t = re.sub(r"\s+", " ", txt).strip()
        if 80 <= len(t) <= 600 and t not in seen:
            seen.add(t)
            clean_texts.append(t)
    assert len(clean_texts) >= n_docs, f"Only {len(clean_texts)} clean docs found (need {n_docs})"
    idx = np.sort(np.random.default_rng(seed).choice(len(clean_texts), size=n_docs, replace=False))
    return [clean_texts[i] for i in idx]


def build_text_cache(out_dir: str, n_docs: int = 500) -> str:
    """
    Build `_cache_v26_text_20ng_500.npz` from `20 Newsgroups` test split and 4 pretrained
    Hugging Face 384D text encoders (BGE, E5, MiniLM, GTE).
    """
    try:
        from sklearn.datasets import fetch_20newsgroups
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise SystemExit(
            f"[MISSING DEPENDENCY] {e}\n"
            "Install required CPU packages once with:\n"
            "  pip install sentence-transformers scikit-learn\n"
        )

    print(f"[text] Fetching 20 Newsgroups test corpus (deterministic seed=2026, N={n_docs}) ...")
    raw_ds = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"))
    docs = filter_and_select_docs(raw_ds.data, n_docs=n_docs, seed=2026)

    embs = {}
    for short_name, hf_id, prefix in TEXT_MODELS:
        t_m = time.time()
        print(f"[text] Encoding {short_name:<6} ({hf_id}) on {n_docs} docs ...")
        model = SentenceTransformer(hf_id)
        inp = [prefix + s for s in docs] if prefix else docs
        E = model.encode(inp, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        embs[short_name] = np.asarray(E, dtype=np.float64)
        print(f"       Done in {time.time() - t_m:.1f}s, shape={embs[short_name].shape}")

    os.makedirs(out_dir, exist_ok=True)
    cache_name = f"_cache_v26_text_20ng_{n_docs}.npz"
    cache_path = os.path.join(os.path.abspath(out_dir), cache_name)
    np.savez_compressed(cache_path, **{k: v.astype(np.float32) for k, v in embs.items()})
    digest = sha256_file(cache_path)
    exp = EXPECTED_SHA256.get(cache_name)
    match_str = "EXACT SHA-256 MATCH" if digest == exp else f"differs from reference ({exp})"
    print(f"[text] Saved {cache_name}\n       SHA-256: {digest} [{match_str}]")
    return cache_path


def verify_existing_caches(data_dir: str) -> int:
    """Verify SHA-256 of expected caches in data_dir. Returns 0 (all match), 2 (missing), or 1 (mismatch)."""
    missing = False
    mismatch = False
    for fname, expected in EXPECTED_SHA256.items():
        fp = os.path.join(os.path.abspath(data_dir), fname)
        if not os.path.exists(fp):
            print(f"[MISSING]  {fname} (not found in {os.path.abspath(data_dir)})")
            missing = True
            continue
        actual = sha256_file(fp)
        if actual == expected:
            print(f"[OK]       {fname}  SHA256={actual}")
        else:
            print(f"[MISMATCH] {fname}\n  expected: {expected}\n  actual:   {actual}")
            mismatch = True
    if mismatch:
        return 1
    if missing:
        return 2
    return 0


def run_selftest() -> None:
    print("=" * 76)
    print("[SELF-ENFORCING ORACLE GATES — build_real_caches.py]")

    # Gate 0: NaN-safe symmetrization & exact triplet RDM accumulation
    T_ut = np.full((4, 4), np.nan)
    T_ut[0, 1] = 0.25
    T_ut[2, 3] = 0.75
    S = _symmetrize_and_fill(T_ut)
    assert np.allclose(S, S.T) and np.all(np.diag(S) == 0.0)
    assert abs(S[1, 0] - 0.25) < 1e-12 and abs(S[3, 2] - 0.75) < 1e-12

    # Synthetic triplet array: (0, 1, 2) with odd=2 -> pair (0,1) chosen together => D(0,1)=0.0, D(0,2)=1.0, D(1,2)=1.0
    triplets = np.array([[0, 1, 2, 2], [0, 1, 2, 2], [0, 1, 2, 1]], dtype=np.int32)
    Dm = _accum_f5rn6_rdm(triplets, n_obj=4)
    assert abs(Dm[0, 1] - (1.0 - 2.0 / 3.0)) < 1e-12
    assert abs(Dm[0, 2] - (1.0 - 1.0 / 3.0)) < 1e-12
    assert abs(Dm[1, 2] - 1.0) < 1e-12
    assert np.isnan(Dm[0, 3])
    print("  [Gate 0] NaN-Safe Symmetrization & Triplet RDM Accumulation ...... PASS")

    # Gate 1: Deterministic text filtering, deduplication, and sorted seed=2026 sampling
    synth_docs = [
        "short",  # < 80 chars -> dropped
        "x" * 650,  # > 600 chars -> dropped
        "Duplicate   whitespace   doc " + ("alpha " * 18),
        "Duplicate whitespace doc " + ("alpha " * 18),  # exact duplicate after normalization
    ] + [f"Document number {i:03d}: " + ("semantic geometry " * 6) for i in range(40)]
    d1 = filter_and_select_docs(synth_docs, n_docs=20, seed=2026)
    d2 = filter_and_select_docs(synth_docs, n_docs=20, seed=2026)
    assert d1 == d2 and len(d1) == 20 and len(set(d1)) == 20
    assert all(80 <= len(x) <= 600 for x in d1)
    print("  [Gate 1] Deterministic 20NG Filtering & Seed=2026 Sampling ....... PASS")

    # Gate 2: Fail-closed missing cache verification returns exit code 2
    import tempfile
    with tempfile.TemporaryDirectory() as tmpd:
        rc = verify_existing_caches(tmpd)
        assert rc == 2, f"Expected exit code 2 on empty dir, got {rc}"
    print("  [Gate 2] Fail-Closed Cache Checksum Gate (exit_code=2) ........... PASS")
    print("=" * 76)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic real-data cache builder for Cubic Tensor Alignment")
    parser.add_argument("--selftest", action="store_true", help="Run pure-NumPy oracle gates only")
    parser.add_argument("--f5rn6-zip", type=str, default=None, help="Path to unmodified f5rn6-osfstorage-archive.zip")
    parser.add_argument("--text", action="store_true", help="Build _cache_v26_text_20ng_500.npz from 20 Newsgroups + 4 HF encoders")
    parser.add_argument("--verify-only", action="store_true", help="Verify SHA-256 of caches in --dir without rebuilding")
    parser.add_argument("--dir", type=str, default=".", help="Output/cache directory (default: current directory)")
    args = parser.parse_args()

    if args.selftest:
        t0 = time.time()
        run_selftest()
        print(f"[SELFTEST COMPLETE] Elapsed: {time.time() - t0:.2f}s")
        return

    if args.verify_only:
        sys.exit(verify_existing_caches(args.dir))

    if not args.f5rn6_zip and not args.text:
        parser.print_help()
        sys.exit(2)

    if args.f5rn6_zip:
        build_f5rn6_cache(args.f5rn6_zip, args.dir)
    if args.text:
        build_text_cache(args.dir)


if __name__ == "__main__":
    main()
