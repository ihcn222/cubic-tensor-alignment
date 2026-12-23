# Permutation-Invariant Cubic Tensor Alignment

[![Selftest CI](https://github.com/ihcn222/cubic-tensor-alignment/actions/workflows/selftest.yml/badge.svg)](https://github.com/ihcn222/cubic-tensor-alignment/actions/workflows/selftest.yml)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--6706--4562-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0002-6706-4562)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Paper License: CC BY 4.0](https://img.shields.io/badge/Paper%20License-CC%20BY%204.0-lightgrey.svg)](LICENSE)
<!-- Uncomment after Zenodo mints Concept DOI on first GitHub Release:
[![Zenodo Concept DOI](https://img.shields.io/badge/Zenodo%20Concept%20DOI-10.5281%2Fzenodo.XXXXXXX-blue)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->

**Author:** Yasuyuki Tanaka (Independent Researcher, ORCID: [0009-0002-6706-4562](https://orcid.org/0009-0002-6706-4562))  
**Repository:** https://github.com/ihcn222/cubic-tensor-alignment  

Public release (`v1.0.0`) of *Permutation-Invariant Cubic Tensor Alignment: High-Dimensional Concentration, Exact Regime B Variance Dichotomy, and Zero-Oracle $S_d \ltimes \mathbb{Z}_2^d$ Spectral Recovery*, together with its Overleaf source bundle and standalone Python reproducibility scripts.

## Contents

This initial release packages the compiled manuscript, Overleaf source bundle, and the six core verification scripts covering Tables 9, 10, 11 (Parts A–C), and 17 (Parts A–B) in Appendix E of the manuscript:

- `paper/cubic_tensor_alignment.pdf` — Compiled manuscript PDF (29 pages, zero LaTeX warnings).
- `paper/cubic_tensor_alignment_overleaf.zip` — Complete Overleaf-ready source bundle (`.tex` + `fig1`–`fig3` PDFs).
- `verify_inductive_pca_and_bootstrap.py` — Table 11 Part C (4-stage strictly inductive calibration-only PCA isolation gate, exact closed-form global 1D Givens-plane Jacobi, degenerate edge-case & weighted-Top-1 unit tests, schema-validated `allow_pickle=False` fail-closed cache loader, shared 20-split 5×3 paired benchmark with Holm–Bonferroni $p_{\mathrm{Holm}}$) and Table 17 Part B (1,000-resample multiplicity-preserving leak-free cluster bootstrap).
- `verify_transductive_ica_and_gw.py` — Table 11 Part B (transductive full-pool PCA 5×3 paired benchmark with paired-difference CIs and Wilcoxon tests) and Table 17 Part A (Entropic GW uniformity diagnostics and standalone `Centroid-1st`).
- `verify_jacobi_stability.py` — Table 11 Part A (synthetic $O(8)$ perturbation & 5-start Jacobi stability with exact Student-t CIs).
- `verify_sd_z2d_spectral.py` — Table 9 (zero-oracle $S_d \ltimes \mathbb{Z}_2^d$ on transductive full-pool PCA/MDS).
- `verify_skew3rd_od_collapse.py` — Table 10 left (`Skew-3rd` $O(d)$ collapse on `f5rn6` and 384D text encoders).
- `verify_diagonal_ablation.py` — Table 10 right (`Full-T` vs. `OffDiag-T` vs. `UnitSlice` ablation).
- `build_real_caches.py` — Deterministic builder & SHA-256 verifier for `_cache_v22_f5rn6_v6_pool384.npz` (from unmodified OSF `f5rn6` zip) and `_cache_v26_text_20ng_500.npz` (from `20 Newsgroups` + 4 Hugging Face 384D encoders).
- `requirements.txt` — Minimal Python dependencies (`numpy>=1.26.0`, `scipy>=1.11.0`).
- `.github/workflows/selftest.yml` — Automated CI verifying all 7 `--selftest` gates (`build_real_caches.py` + 6 `verify_*.py`) under `-W error` and the fail-closed exit-code-2 boundary.
- `SHA256SUMS.txt` — SHA-256 integrity manifest for all release files.

## Quick Start: Standalone Oracle Gates (`--selftest`, ~30s, `-W error`)

No external datasets are required to run the embedded synthetic oracle gates.

```bash
pip install -r requirements.txt

python3 -W error build_real_caches.py --selftest
python3 -W error verify_inductive_pca_and_bootstrap.py --selftest
python3 -W error verify_transductive_ica_and_gw.py --selftest
python3 -W error verify_jacobi_stability.py --selftest
python3 -W error verify_sd_z2d_spectral.py --selftest
python3 -W error verify_skew3rd_od_collapse.py --selftest
python3 -W error verify_diagonal_ablation.py --selftest
```

All six scripts pass under warnings-as-errors (`-W error`) with zero warnings in approximately 12–36 seconds total wall time on standard x86_64 CPUs.

## Fail-Closed Real-Data Boundary (Exit Code `2`)

When invoked without `--selftest`, `verify_inductive_pca_and_bootstrap.py` loads precomputed real-data `.npz` caches with `allow_pickle=False` and strict schema validation. If the required real-data caches are absent from `--dir`, it executes its embedded oracle gates and then **fails closed** with `SKIPPED` and **exit status `2`** (never falling back silently to synthetic proxies):

```bash
# Linux / macOS / Git Bash
EMPTY_DIR=$(mktemp -d)
python3 -W error verify_inductive_pca_and_bootstrap.py --dir "$EMPTY_DIR"
echo "Exit code: $?"   # Expected: 2
rmdir "$EMPTY_DIR"
```

## Real-Data Reproduction & Public Dataset Sources

Due to archive size and upstream redistribution terms, raw public datasets and precomputed `.npz` caches are not bundled in this repository. To reproduce real-data tables (`python3 verify_inductive_pca_and_bootstrap.py --dir <DATA_DIR>`), obtain the unmodified public sources below and place the archives/caches in `<DATA_DIR>`:

1. **OSF `9xwr2`** (Kawakita et al., 2024 — human color similarity matrices):
   - Source: https://osf.io/9xwr2/
   - Expected archive filename: `9xwr2-osfstorage-archive.zip` (used by `verify_sd_z2d_spectral.py` / `verify_jacobi_stability.py` when present in `<DATA_DIR>`).
2. **OSF `f5rn6`** (Hebart et al., 2020 — THINGS behavioral odd-one-out triplets):
   - Source: https://osf.io/f5rn6/
   - Cache filename: `_cache_v22_f5rn6_v6_pool384.npz` (0.3 MB; reference SHA-256: `2fe17b0a08502b1569bb5ad4f784232579c54dd21b8a2880c1fed5d65cfd394d`)
   - Deterministic build command: `python3 -W error build_real_caches.py --f5rn6-zip <DATA_DIR>/f5rn6-osfstorage-archive.zip --dir <DATA_DIR>`
   - Construction: `4,574,305` odd-one-out triplet trials (`noise_ceiling==0`) over `1,854` concepts, partitioned once before matrix construction into 4 disjoint trial shards (50% / 20% / 20% / 10%), then subsampled to a fixed 384-concept pool.
   - Expected `.npz` keys & shapes: `shard_0` (`DB`), `shard_1` (`DH1`), `shard_2` (`DH2`), `shard_3` (`DL`) — each a finite symmetric `(384, 384)` `float64` dissimilarity matrix (keys `DB`, `DH1`, `DH2`, `DL` are also accepted).
3. **Hugging Face 384D Pretrained Text Encoders over `20 Newsgroups`**:
   - Encoders:
     - `BAAI/bge-small-en-v1.5` (`BGE`) — https://huggingface.co/BAAI/bge-small-en-v1.5
     - `intfloat/e5-small-v2` (`E5`) — https://huggingface.co/intfloat/e5-small-v2
     - `sentence-transformers/all-MiniLM-L6-v2` (`MiniLM`) — https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
     - `thenlper/gte-small` (`GTE`) — https://huggingface.co/thenlper/gte-small
   - Corpus: 500 documents from `sklearn.datasets.fetch_20newsgroups` in fixed shared document order across all four encoders.
   - Cache filename: `_cache_v26_text_20ng_500.npz` (2.5 MB; reference SHA-256: `5ff133be81c3ac9d14dea7481ecd430ac0c1dfe9b3dc04471f6771b4a6dacd7d`)
   - Deterministic build command (requires `pip install sentence-transformers scikit-learn`): `python3 -W error build_real_caches.py --text --dir <DATA_DIR>`
   - Checksum verification command: `python3 -W error build_real_caches.py --verify-only --dir <DATA_DIR>`
   - Expected `.npz` keys & shapes: `BGE`, `E5`, `MiniLM`, `GTE` — each a finite `(500, 384)` `float64` embedding matrix aligned row-for-row by document index.

## Lean 4 Formalization (`cubic-tensor-alignment-lean4`, Modules M3–M8)

Core algebraic invariants of the manuscript (excluding probabilistic concentration proofs and Python `float64` numerics) are machine-checked in six standalone `Init`-only Lean 4 modules (`M3`–`M8`, Appendix C Table 12, zero Mathlib dependencies): **30 Tier A Core Theorems** and **22 Tier B Verified Design Invariants**, with **0 `sorryAx`** and **0 `Classical.choice`**.

The Lean 4 formalization is distributed in the companion archive `cubic-tensor-alignment-lean4` (attached alongside the GitHub Release / Zenodo record). To reproduce locally with a standard Lean 4 (`v4.x`) toolchain:

```bash
# Inside the unpacked cubic-tensor-alignment-lean4 directory:
lake env lean M3_OrthogonalSpanning.lean
lake env lean M4_MultiAnchorMonotonicity.lean
lake env lean M5_GramGatedFusion.lean
lake env lean M6_Z2PolarityGate.lean
lake env lean M7_ByzantineCapacity.lean
lake env lean M8_SphericalSpanningComposition.lean
```

Each module compiles cleanly with zero warnings and zero axioms beyond standard Lean `Init` (`propext`, `Quot.sound` only where applicable; zero `sorryAx`, zero `Classical.choice`).

## Zenodo DOIs & Citation

Replace the DOI placeholders below immediately after creating the first GitHub Release linked to Zenodo:

- **Zenodo Concept DOI (all versions):** `10.5281/zenodo.XXXXXXX` *(placeholder — update after Zenodo mints Concept DOI)*
- **Zenodo Version DOI (v1.0.0):** `10.5281/zenodo.YYYYYYY` *(placeholder — update after Zenodo mints Version DOI)*

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).

```bibtex
@misc{tanaka2026cubictensoralignment,
  author       = {Tanaka, Yasuyuki},
  title        = {Permutation-Invariant Cubic Tensor Alignment: High-Dimensional Concentration, Exact Regime B Variance Dichotomy, and Zero-Oracle $S_d \ltimes \mathbb{Z}_2^d$ Spectral Recovery},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1.0.0},
  % doi        = {10.5281/zenodo.XXXXXXX},  % Uncomment after Zenodo mints DOI
  url          = {https://github.com/ihcn222/cubic-tensor-alignment}
}
```

## Checksum Verification (`SHA256SUMS.txt`)

Verify all release files:

```bash
# Linux
sha256sum -c SHA256SUMS.txt

# macOS
shasum -a 256 -c SHA256SUMS.txt
```

To regenerate `SHA256SUMS.txt` (in identical sorted order) after updating DOIs or adding the Lean 4 companion archive:

```bash
sha256sum \
  .github/workflows/selftest.yml \
  .zenodo.json \
  CITATION.cff \
  LICENSE \
  README.md \
  paper/cubic_tensor_alignment.pdf \
  paper/cubic_tensor_alignment_overleaf.zip \
  build_real_caches.py \
  requirements.txt \
  verify_sd_z2d_spectral.py \
  verify_skew3rd_od_collapse.py \
  verify_diagonal_ablation.py \
  verify_jacobi_stability.py \
  verify_transductive_ica_and_gw.py \
  verify_inductive_pca_and_bootstrap.py \
  > SHA256SUMS.txt
```

## AI Assistance Disclosure & Archive Policy

Large language models were used as collaborative tools for mathematical formulation, proof drafting and verification assistance, code implementation, and manuscript editing. Core algebraic claims were independently machine-checked in Lean 4 and numerical routines were verified via standalone self-tests. This release is provided as-is as a research archive; the author takes full responsibility for its content.

## License

This repository uses a **dual license** (see [`LICENSE`](LICENSE) for full text):
- **Source code, verification scripts, and CI workflows:** [MIT License](LICENSE) — Copyright (c) 2026 Yasuyuki Tanaka.
- **Manuscript PDF, LaTeX source, and figures (`paper/`):** [Creative Commons Attribution 4.0 International (CC-BY-4.0)](https://creativecommons.org/licenses/by/4.0/).
