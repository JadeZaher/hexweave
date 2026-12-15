# Paper

`main.tex` is the lead write-up of Hexweave's CPU results: bounded-residency, per-tile online
training of a paged byte-level language model. `main.pdf` is the compiled copy.

- `main.tex`: the paper. Figures are drawn by TikZ/pgfplots directly from `data/*.csv`.
- `refs.bib`: bibliography (natbib, `plainnat`), shared with the two companion papers. Entries
  marked `TODO verify bibliographic details` carry only first author, title, year and arXiv id.
- `paper2-gpu-longcontext/`, `paper3-mxfp4-energy/`: companion working papers (GPU branch long
  context and context use; MXFP4 protocol and status). Both read `../refs.bib`.
- `paper4-text-generation/`: working paper on text generation and cue use in the `honey-world` byte-level
  model at 1,000 and 40,000 steps (no bibliography). Reads nothing from `data/`; sources are the run
  records in the `honey-world` repository.
- `data/`: exported held-out evaluation series (`anchors,heldout_bpb`) and 12-evaluation moving means
  (`anchors,mean_bpb`) for the two long runs and the 30-minute pilots.

## Build

Requires a TeX distribution with `pgfplots`, `tikz`, `booktabs`, `natbib`, `hyperref`, `amsmath`,
`enumitem`, `caption`, `microtype` and `lmodern` (MiKTeX and TeX Live both ship these). From this
directory:

```sh
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

With MiKTeX, add `--disable-installer` to the `pdflatex` calls to prevent automatic package
downloads.

## Build by-products

Not deliverables; suggested `.gitignore` entries for this directory:

```gitignore
paper/*.aux
paper/*.bbl
paper/*.blg
paper/*.log
paper/*.out
paper/*.toc
paper/*.synctex.gz
paper/*.fdb_latexmk
paper/*.fls
```
