# PANBIOTA (`panbiota`)

**Unified zero-tuning computational biology ecosystem and canonical workflow layer across all 16 OpenEvidence methods** — from raw sequencing reads, de novo genomes, isoform transcriptomes, variants, gene prediction, remote protein homology, and phylogenetics through single-cell RNA-seq, ATAC-seq, and spatial transcriptomics.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

![PANBIOTA Ecosystem Overview](https://raw.githubusercontent.com/openevidence/panbiota/main/figures/fig1_panbiota_ecosystem.png)

---

## Why PANBIOTA?

Each package in the stack is independently installable on PyPI and requires **no dataset-specific tuning** (zero resolution sliders, perplexity knobs, or sequencing-platform flags). **PANBIOTA** provides the lightweight, strictly lazy-imported glue layer uniting all 16 methods behind:

1. **One Canonical `AnnData` Contract & Provenance Ledger (`pb.schema`):**
   - Standardizes `.layers["counts"]`, `.layers["panbiota_clean"]`, `.obsm["X_panbiota"]`, `.obsm["X_meridian"]`, `.obs["panbiota_cluster"]`, `.obs["panbiota_pseudotime"]`, `.obs["panbiota_doublet_prob"]`, `.obs["panbiota_spatial_domain"]`, and an HDF5/h5ad-safe append-only provenance ledger in `.uns["panbiota"]["history"]`.
   - Every downstream single-cell wrapper automatically reads the canonical upstream contract (e.g., `pb.embed(adata)` and `pb.cluster(adata)` consume `X_panbiota`; `pb.de(adata)` defaults to Isocline's condition-orthogonal `within_donor_pca` on raw `.layers["counts"]`; `pb.da(adata)` uses `X_panbiota` and adds raw `.layers["counts"]` when `test_intrinsic=True`; `pb.run_scrna` forwards `donor` as `split_key` into `pb.grn`).
2. **One-Line End-to-End Pipelines:**
   - `pb.run_scrna(adata, batch_key=..., condition=..., donor=...)` chains `Meniscus -> MERIDIAN -> FISSURE -> Rheon` (+ `Fulcrum` & `Isocline` when `condition`/`formula` and `donor` are given, + `Nomos` when `tfs` or `run_grn=True` is supplied) in one call.
   - `pb.run_spatial(adata)` chains `SOLSTICE -> MERIDIAN` (with zero `scanpy` requirement).
   - `pb.run_atac(adata)` chains `INTAGLIO -> MERIDIAN -> FISSURE`.
   - `pb.run_genomics(...)` chains `VERNIER -> run_scrna`, `SCANSION -> PARALLAX -> CLADON`, `WEFT -> PARALLAX -> CLADON`, and `Carina -> SCANSION`.
3. **Zero Dependency Bloat & Fast Lazy Imports:**
   - Core `pip install panbiota` depends only on `anndata`, `numpy`, `scipy`, and `pandas` and imports in `< 0.15 s` (`~26–45 ms` measured with zero eager backend imports).
   - Calling a wrapper whose backend is not installed raises `MissingBackendError` with the exact `pip install` command.

---

## Installation

All 16 core methods and the optional Orrery observatory are published on PyPI:

```bash
# Minimal glue layer (lazy imports, CLI & provenance schema)
pip install panbiota

# Complete 16-method ecosystem + Orrery observatory
pip install "panbiota[all]"

# Domain-specific extras
pip install "panbiota[core-live]" # Core 8 methods (Meniscus, MERIDIAN, FISSURE, Rheon, Fulcrum, Nomos, SOLSTICE, PARALLAX)
pip install "panbiota[scrna]"     # Single-cell RNA-seq stack (7 methods)
pip install "panbiota[spatial]"   # Spatial transcriptomics (SOLSTICE + MERIDIAN)
pip install "panbiota[sc]"        # Full single-cell, spatial & ATAC stack (10 methods)
pip install "panbiota[genomics]"  # Read mapping, assembly, variants, annotation, homology & phylogeny (7 methods)
pip install "panbiota[trio]"      # One-click proband/duo/trio phased assembly & joint calling (CARINA + CHIASM)
pip install "panbiota[explore]"   # Optional Orrery billion-scale observatory
```

*Note: some genomics backends installed via `[genomics]` or `[all]` compile native C++20 extensions on platforms without prebuilt wheels and require `g++` or `clang++` (`panbiota doctor` reports any tool needing a C++ compiler).*

Inspect your environment at any time with:

```bash
panbiota doctor
```

---

## Quickstart

### 1. End-to-End Single-Cell RNA-seq (`AnnData`)

```python
import anndata as ad
import panbiota as pb

adata = ad.read_h5ad("pbmc_raw_counts.h5ad")

# Step-by-step with automatic canonical slot handoff:
pb.pp(adata, batch_key="batch")                          # Meniscus -> X_panbiota, panbiota_clean
pb.embed(adata)                                          # MERIDIAN -> X_meridian
pb.cluster(adata)                                        # FISSURE  -> panbiota_cluster
pb.traj(adata)                                           # Rheon    -> panbiota_pseudotime
pb.da(adata, condition="label", donor="replicate")       # Fulcrum  -> panbiota_da_lfc / fdr / sig
pb.de(adata, condition="label", donor="replicate")       # Isocline -> uns["panbiota_de"]
pb.grn(adata, tf_names=["STAT1", "IRF7", "SPI1"])        # Nomos    -> uns["nomos"]

# Or run the entire pipeline in one call:
pb.run_scrna(adata, batch_key="batch", condition="label", donor="replicate")

# Inspect append-only provenance ledger:
print(pb.schema.get_history(adata))
```

### 2. Spatial Transcriptomics & Peak-Free scATAC-seq

```python
# Spatial domains, SVGs, signaling & manifold embedding (SOLSTICE -> MERIDIAN)
pb.run_spatial(adata_visium, spatial_key="spatial")

# Peak-free scATAC embedding & clustering (INTAGLIO -> MERIDIAN -> FISSURE)
pb.run_atac(adata_atac)
```

### 3. Genomics & Sequence-to-Phylogeny Workflows

```python
# Raw single-cell FASTQs -> VERNIER -> full scRNA-seq stack
adata = pb.run_genomics(
    "fastq_to_scrna",
    fastq_paths=["sample_R1.fastq.gz", "sample_R2.fastq.gz"],
    fasta_path="genome.fa",
    gtf_path="genes.gtf",
)

# Genome FASTA -> SCANSION gene prediction -> PARALLAX homology search -> CLADON MSA & tree
res = pb.run_genomics(
    "genome_to_tree",
    genome_fasta="contigs.fa",
    protein_db="reference_proteins.faa",
    out_dir="results/genome_to_tree",
)
```

### 4. One-Click Proband / Trio (and experimental Duo) Phased Calling (`CARINA` + `CHIASM`)

```python
# Zero external binaries (no minimap2, samtools, hifiasm, yak, bgzip, or tabix)
res = pb.call_trio(  # or pb.trio_call(...)
    ref="reference.fa.gz",
    proband="child.hifi.fastq.gz",
    maternal="mother.hifi.fastq.gz",
    paternal="father.hifi.fastq.gz",
    out_vcf="trio_phased.vcf.gz",
)
print(res.mode, res.n_snp, res.n_indel, res.n_sv, res.n_denovo)
```

### 5. Command-Line Interface

```bash
panbiota doctor
panbiota run-scrna raw_counts.h5ad -o processed.h5ad --condition label --donor replicate
panbiota run-spatial visium.h5ad -o visium_processed.h5ad
panbiota trio-call --ref ref.fa --proband child.fq.gz --maternal mom.fq.gz --paternal dad.fq.gz -o trio.vcf.gz
panbiota info processed.h5ad
```

---

## Live End-to-End Performance: Pure CPU vs. NVIDIA H100

Measured end-to-end on real public datasets with zero subsampling and zero tuning knobs (`CUDA_VISIBLE_DEVICES=""` with 16 CPU threads vs. a single NVIDIA H100 80 GB GPU):

| Workflow & Dataset | Step / Package | Pure CPU (16 threads) | NVIDIA H100 | Key Output |
| :--- | :--- | :---: | :---: | :--- |
| **Kang 2018 PBMC** | `pb.pp` (`meniscus-sc 0.5.0`) | 81.8 s | 6.8 s | Ambient-cleaned counts + `X_panbiota` |
| *(24,673 cells × 15,706 genes,* | `pb.embed` (`meridian-embed 0.6.0`) | 3.4 s | 1.2 s | 2D `X_meridian` (all 24,673 cells) |
| *8 paired donors, IFN-β vs ctrl)* | `pb.cluster` (`fissure-cluster 0.4.1`) | 5.1 s | 2.5 s | 7–8 clusters (zero resolution knob) |
| | `pb.traj` (`rheon-sc 0.4.0`) | 1.0 s | 0.8 s | Pseudotime, branches & fate entropy |
| | `pb.da` (`fulcrum-sc 0.5.0`) | 6.0 s | 5.8 s | Differential abundance (`~75–84%` shifted) |
| | **Core 5-step scRNA subtotal** | **97.2 s** | **17.1 s** | Full QC -> embed -> cluster -> traj -> DA |
| | `pb.de` (`isocline 0.1.0`, `basis="X_panbiota"`, all 15,706 genes) | 454.7 s | 475.5 s | Continuous manifold DE (`IFI6`, `IFIT1`, `ISG15`, `CXCL10`) |
| | `pb.grn` (`nomos-grn 1.4.0`, 1,010 genes × 16 TFs) | 14.3 s | 6.4 s | 107 causal TF-target edges (counts layer) |
| **DLPFC 151673 Visium** | `pb.spatial` (`solstice-spatial 0.5.0`) | 89.2 s | 74.9 s | **7 domains** (ARI `0.507`), **3,652 SVGs** (`q < 0.05`) |
| *(3,639 spots × 33,538 genes)* | `pb.embed` (`meridian-embed 0.6.0`) | 2.3 s | 1.5 s | 2D `X_meridian` on `X_solstice` |
| | **Total `pb.run_spatial`** | **91.7 s** | **78.4 s** | Identical 7 domains (ARI 0.507) & 3,652 SVGs on CPU & GPU |

---

## The 16-Method PANBIOTA Ecosystem

| Method | Package | PANBIOTA API | Domain | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Meniscus** | `meniscus-sc>=0.5.0` | `pb.pp` | Single-cell | Ambient RNA, doublets, denoising & batch integration |
| **MERIDIAN** | `meridian-embed>=0.6.0` | `pb.embed` | Single-cell | Multi-scale 2D/3D manifold embedding & online transform |
| **FISSURE** | `fissure-cluster>=0.4.1` | `pb.cluster` | Single-cell | Hierarchical clustering & online label assignment |
| **Rheon** | `rheon-sc>=0.4.0` | `pb.traj` | Single-cell | Splicing-free manifold flow, pseudotime & fate |
| **Fulcrum** | `fulcrum-sc>=0.5.0` | `pb.da` | Single-cell | Cluster-free donor-aware differential abundance & state shifts |
| **Isocline** | `isocline>=0.1.0` | `pb.de`, `pb.de_bulk` | Single-cell / Bulk | Donor-aware continuous single-cell & bulk differential expression |
| **Nomos** | `nomos-grn>=1.4.0` | `pb.grn` | Single-cell | Causal gene regulatory networks & perturbation simulation |
| **SOLSTICE** | `solstice-spatial>=0.5.0` | `pb.spatial` | Spatial | Spatial domains, SVGs & cell-cell signaling |
| **INTAGLIO** | `intaglio-atac>=0.1.0` | `pb.atac` | Epigenomics | Peak-free scATAC embedding, TF footprinting & cis-linking |
| **VERNIER** | `vernier-sc>=0.2.0` | `pb.map` | Sequencing | Blind-chemistry single-cell short- & long-read mapper/quantifier |
| **Carina** | `carina-asm>=0.4.0` | `pb.assemble_genome`, `pb.call_trio` | Genomics | Haplotype-resolved de novo genome assembly |
| **WEFT** | `weft-asm>=0.2.0` | `pb.assemble_transcriptome` | Transcriptomics | De novo & reference-guided isoform transcriptome assembly |
| **CHIASM** | `chiasm>=1.4.0` | `pb.call_variants`, `pb.call_trio` | Genomics | Unified SNP, indel, mosaic & structural variant calling |
| **SCANSION** | `scansion>=1.0.0` | `pb.annotate` | Genomics | Zero-retrain eukaryotic & prokaryotic gene prediction |
| **PARALLAX** | `parallax-align>=0.7.0` | `pb.search` | Homology | Structure-aware translated DNA & protein remote homology search |
| **CLADON** | `cladon>=1.0.0` | `pb.align`, `pb.tree` | Phylogenetics | Structure-aware multiple sequence alignment & ML phylogeny |
| *Orrery (opt)* | `orrery-sc>=0.1.0` | `pb.explore` | Visualization | Interactive billion-scale `.h5ad` single-cell observatory |

---

## License

MIT License — see [LICENSE](LICENSE). Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
