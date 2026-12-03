# Hexweave Publication & Commit-Readiness Checklist

Audit date: 2026-11-26  
Scope: `hexweave` (CPU reference & paper manuscripts) and `hexweave-gpu` (RTX 4060 CUDA PTX / AVX2-FMA3 runtime).  
Note: Read-only audit; no `git commit` or `git push` commands were executed.

---

## 1. Repository & Commit Provenance

| Repository | Local Path | Branch | HEAD SHA | Remote | License / Citation Metadata |
| --- | --- | --- | --- | --- | --- |
| `hexweave` | `C:\Users\atooz\Programming\hexweave` | `main` | `5830108f102a141a2d247c876a5718d406d20783` (`5830108`) | `origin` → `https://github.com/JadeZaher/hexweave.git` | `LICENSE` (Apache-2.0, `Copyright 2026 Jade Zaher`), `CITATION.cff` (v1.2.0, author `Ahmed Zaher`, `date-released: 2026-11-16`) |
| `hexweave-gpu` | `C:\Users\atooz\Programming\hexweave-gpu` | `main` | `34eef86b0d2c35fdc0f69efdb178c9e823049a67` (`34eef86`) | *(none configured)* | Missing `LICENSE` and `CITATION.cff` |

### Recent Commits (`git log -n 5`)

**`hexweave` (`5830108`)**
1. `5830108` — Growth spec: record v6.13 16K log_spans 8h pilot (best 3.2664 bpb)
2. `96add5f` — 16K log_spans context: raise landmark/log_spans window ceiling to 16383 bytes (~120 rows)
3. `afca52e` — Completion/reach: allow 4096-byte window for prefix_landmark and log_spans
4. `5ee99a1` — Growth spec: record v6.10 (1K mixed) and v6.12 (4K tierless log_spans, -0.080 bpb @ 300k)
5. `8e3d47a` — Corpus: allow window up to 4095 (gated by core_config for landmark/log_spans)

**`hexweave-gpu` (`34eef86`)**
1. `34eef86` — Wire live 4-slot RTX 4060 VRAM cache and AVX2/FMA3 into train and complete
2. `3ae163f` — Initialize hexweave-gpu: post-v5.4 connected paged tiles with RTX 4060 CUDA PTX + AVX2/FMA3 stacked tile queues

---

## 2. Dirty-Tree Audit

### `hexweave`
- `M CITATION.cff`: Author given name updated from `Jade` to `Ahmed` (LF/CRLF warning noted by Git).
- `M paper/main.tex`: Active Paper 1 audit/polish edits.
- `M paper/refs.bib`: Verified and expanded bibliography (2 existing entries upgraded to published venues; 6 primary-source entries added for Papers 2 & 3).
- `?? paper/PUBLISH-CHECKLIST.md`: This audit file.
- `?? paper/paper2-gpu-longcontext/main.tex` & `?? paper/paper3-mxfp4-energy/main.tex`: New Paper 2 & Paper 3 manuscripts (in progress by swarm peers).
- `?? conductor/`: Untracked directory — confirm whether it should be gitignored or excluded before committing.

### `hexweave-gpu`
- **Large uncommitted delta** on top of `34eef86`:
  - **68 modified tracked files** across `Cargo.toml`, `scripts/`, `src/main.rs`, and `src/causal/*` (including `MM src/causal/gpu_live.rs`, which has both staged and unstaged changes).
  - **44 untracked files** across `scripts/sample_quality.py`, `tests/test_sample_quality.py`, and `src/causal/connected_*.rs` + `src/causal/gpu_attention.rs`.
- **Active 25h GPU run**: Do not disturb `work/` or interrupt the active run when staging/committing code.
- **Metadata gap**: `hexweave-gpu` currently lacks `LICENSE`, `CITATION.cff`, and a configured `origin` remote.

---

## 3. Pre-Commit Checks (Do Not Commit Until Verified)

- [ ] **Authorship & License Alignment**: Confirm whether `LICENSE` line 189 (`Copyright 2026 Jade Zaher`) should remain as-is or align with `CITATION.cff` (`Ahmed Zaher`), and update `CITATION.cff` `date-released` if cutting a new release.
- [ ] **Exclude Scratch / Local Tooling**: Verify `conductor/` in `hexweave` and any `work/` runtime artifacts in both repos are ignored or excluded from commits.
- [ ] **Resolve Partially Staged File**: Inspect `git diff` and `git diff --cached` on `hexweave-gpu/src/causal/gpu_live.rs` (`MM`) before committing.
- [ ] **Add License & Citation to `hexweave-gpu`**: Copy/adapt `LICENSE` (Apache-2.0) and add `CITATION.cff` before publishing `hexweave-gpu` publicly.
- [ ] **Pin Exact Commits in Papers**: Once `hexweave` and `hexweave-gpu` are committed cleanly, update any manuscript commit-SHA references that cite post-`34eef86` GPU code to the new clean commit SHA.
- [ ] **Run Integrated Test/Lint Sweep**: Run `cargo test` / `pytest` in each repo once code edits settle (without interrupting active training runs).

---

## 4. Peer-Review Submission Checklist

- [ ] **Zero Unresolved Placeholders**: Search all `.tex` files for `\pending{`, `TODO`, `FIXME`, and `TBD`; resolve or explicitly frame as pre-registered future work (e.g., Paper 3 unexecuted MXFP4 tables).
- [ ] **LaTeX & BibTeX Clean Build**: Compile each manuscript (`pdflatex` → `bibtex` → `pdflatex` × 2) with zero undefined citations (`Citation '...' undefined`), zero undefined references (`Reference '...' undefined`), and zero BibTeX warnings.
- [ ] **Formula-to-Code Parity**: Confirm every equation in Papers 1–3 matches the pinned Rust implementation (`src/causal/`) symbol-for-symbol.
- [ ] **Measured-Only Claims**: Verify every numerical result in tables/figures traces to a concrete `report.json` or `log.jsonl` under `work/core-runs/`; no unmeasured performance, convergence, or quantization claims.
- [ ] **Repository Separation**: Ensure every file path and SHA reference explicitly distinguishes `hexweave` (CPU) from `hexweave-gpu` (GPU).
- [ ] **Reproducibility & Artifacts**: Verify public datasets/configs (`TinyStories`, `mixed-tiny-wiki`) are documented and no private evaluation material or secrets are included.
- [ ] **Update 2026-12-03 (paper revision from `hexweave-gpu/docs/HONEY-GROUPS.md` §23)**: adds
  `% TODO owner:` comments in all three papers and a `\pending{oracle-key ...}` cell in Paper 2
  (search `TODO owner`); adds six arXiv-only bib entries marked `TODO verify bibliographic details`
  (bietti2023birth, edelman2024evolution, reddy2023mechanistic, singh2024induction,
  khandelwal2018sharp, sun2021longrange); Paper 2 now cites results from post-`34eef86` experiment
  branches and from a 2026-12-02 session not yet in the spec, which affects "Pin Exact Commits" and
  "Measured-Only Claims". `hexweave-gpu` history was rewritten 2026-12-03 (now public at
  github.com/JadeZaher/hexweave-gpu): `34eef86` → `ada8361`; Papers 2 and 3 are re-pinned, but the
  provenance table in §1 of this checklist still quotes the old SHA.
- [ ] **Anonymization (if double-blind)**: If submitting to a double-blind venue, strip author names (`Ahmed Zaher`), GitHub URLs (`JadeZaher/hexweave`), and identifying local paths from the submission PDF.
