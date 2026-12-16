"""Live cross-package end-to-end integration tests across single-cell, spatial, ATAC, and genomics.

Each test runs only when its required backend packages are installed in the active environment
(skipped cleanly in minimal `[dev]` CI, executed in full when optional backends are installed).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import pytest

import panbiota as pb
from panbiota import schema


def _has(*mods: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in mods)


def _make_structured_scrna(n_cells: int = 240, n_genes: int = 80, seed: int = 42) -> ad.AnnData:
    """Create a realistic donor-replicated multi-type raw-count scRNA-seq dataset."""
    rng = np.random.default_rng(seed)
    n_donors = 6
    n_types = 3
    per_donor = n_cells // n_donors
    donors, conds, ctypes = [], [], []
    rows = []

    base_profiles = rng.gamma(shape=1.5, scale=1.0, size=(n_types, n_genes))
    for k in range(n_types):
        base_profiles[k, k * 15 : (k + 1) * 15] += 8.0

    for d in range(n_donors):
        cond = "ctrl" if d < 3 else "stim"
        probs = [0.45, 0.45, 0.10] if cond == "ctrl" else [0.25, 0.25, 0.50]
        ct_assign = rng.choice(n_types, size=per_donor, p=probs)
        for c in ct_assign:
            rate = base_profiles[c].copy()
            if cond == "stim":
                rate[60:70] *= 5.0
            rows.append(rng.poisson(rate))
            donors.append(f"donor_{d}")
            conds.append(cond)
            ctypes.append(f"type_{c}")

    X = sp.csr_matrix(np.asarray(rows, dtype=np.float32))
    obs = pd.DataFrame(
        {"donor": donors, "condition": conds, "true_type": ctypes},
        index=[f"cell_{i}" for i in range(len(donors))],
    )
    var = pd.DataFrame(index=[f"GENE_{j:03d}" for j in range(n_genes)])
    return ad.AnnData(X=X, obs=obs, var=var)


@pytest.mark.skipif(
    not _has("meniscus", "meridian", "fissure", "rheon", "fulcrum", "nomos"),
    reason="Live scRNA backends not installed",
)
def test_live_scrna_pipeline_end_to_end(tmp_path: Path):
    """Pipeline 1: Meniscus -> MERIDIAN -> FISSURE -> Rheon -> Fulcrum -> (Isocline) -> Nomos."""
    adata = _make_structured_scrna()
    has_isocline = _has("isocline")

    pb.run_scrna(
        adata,
        condition="condition",
        donor="donor",
        tfs=["GENE_000", "GENE_015", "GENE_030", "GENE_060", "GENE_061"],
        run_traj=True,
        run_da=True,
        run_de=has_isocline,
        run_grn=True,
        device="cpu",
        seed=0,
    )

    assert "counts" in adata.layers
    assert "panbiota_clean" in adata.layers
    assert "X_panbiota" in adata.obsm
    assert "X_meridian" in adata.obsm and adata.obsm["X_meridian"].shape == (adata.n_obs, 2)
    assert "panbiota_cluster" in adata.obs.columns
    assert "panbiota_pseudotime" in adata.obs.columns
    assert "panbiota_doublet_prob" in adata.obs.columns
    assert "panbiota_da_lfc" in adata.obs.columns
    assert "panbiota_da_fdr" in adata.obs.columns
    assert "nomos" in adata.uns
    if has_isocline:
        assert "panbiota_de" in adata.uns
        de_df = adata.uns["panbiota_de"]
        assert "padj" in de_df.columns

    # Verify zero-drift online MERIDIAN transform via pb.embed(..., model=fitted)
    _, mer_model = pb.embed(adata, device="cpu", seed=0, return_model=True)
    ad_q = adata[:16].copy()
    del ad_q.obsm["X_meridian"]
    pb.embed(ad_q, model=mer_model)
    assert ad_q.obsm["X_meridian"].shape == (16, 2)

    # Verify append-only provenance & clean .h5ad roundtrip
    hist = schema.get_history(adata)
    expected_steps = ["pp", "embed", "cluster", "traj", "da"] + (["de"] if has_isocline else []) + ["grn", "embed"]
    assert [h["step"] for h in hist] == expected_steps

    h5_path = tmp_path / "scrna_out.h5ad"
    adata.write_h5ad(h5_path)
    reloaded = ad.read_h5ad(h5_path)
    assert [h["step"] for h in schema.get_history(reloaded)] == expected_steps


@pytest.mark.skipif(
    not _has("solstice", "meridian"),
    reason="SOLSTICE/MERIDIAN backends not installed",
)
def test_live_spatial_pipeline_end_to_end():
    """Pipeline 2: SOLSTICE spatial domains + SVGs + signaling -> MERIDIAN embedding."""
    rng = np.random.default_rng(7)
    gx, gy = np.meshgrid(np.arange(12), np.arange(12))
    coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
    n_spots = coords.shape[0]
    n_genes = 40
    X = rng.poisson(2.0, size=(n_spots, n_genes)).astype(np.float32)
    left = coords[:, 0] < 6
    X[left, :10] += rng.poisson(20.0, size=(int(left.sum()), 10))
    X[~left, 10:20] += rng.poisson(20.0, size=(int((~left).sum()), 10))

    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame(index=[f"spot_{i}" for i in range(n_spots)]),
        var=pd.DataFrame(index=[f"SG_{j}" for j in range(n_genes)]),
    )
    adata.obsm["spatial"] = coords

    _, sp_model = pb.spatial(
        adata,
        spatial_key="spatial",
        run_svgs=True,
        lr_pairs=[("SG_0", "SG_10")],
        device="cpu",
        seed=0,
        return_model=True,
    )
    pb.embed(adata, use_rep="X_solstice", device="cpu", seed=0)

    assert "panbiota_spatial_domain" in adata.obs.columns
    assert "X_solstice" in adata.obsm
    assert "X_panbiota" in adata.obsm
    assert "X_meridian" in adata.obsm
    assert "solstice_svg_qval" in adata.var.columns
    assert "solstice_ccc" in adata.uns
    assert "solstice_ccc_downstream" in adata.uns
    assert adata.uns["solstice_meta"]["normalized"] is True
    assert sp_model._anndata_normalized_ is True
    assert [h["step"] for h in schema.get_history(adata)] == ["spatial", "embed"]


@pytest.mark.skipif(
    not _has("intaglio", "meridian", "fissure"),
    reason="INTAGLIO/MERIDIAN/FISSURE backends not installed",
)
def test_live_atac_pipeline_end_to_end():
    """Pipeline 3: INTAGLIO peak-free scATAC -> MERIDIAN -> FISSURE."""
    rng = np.random.default_rng(11)
    n_cells, n_tiles = 120, 160
    X = rng.poisson(0.15, size=(n_cells, n_tiles)).astype(np.float32)
    X[:60, :40] += rng.poisson(1.8, size=(60, 40))
    X[60:, 40:80] += rng.poisson(1.8, size=(60, 40))
    var_names = [f"chr1:{i * 500}-{(i + 1) * 500}" for i in range(n_tiles)]
    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame(index=[f"atac_{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=var_names),
    )

    pb.run_atac(adata, max_rank=16, n_neighbors=10, device="cpu", seed=0)

    assert "X_intaglio" in adata.obsm
    assert "X_panbiota" in adata.obsm
    assert "X_meridian" in adata.obsm
    assert "panbiota_cluster" in adata.obs.columns
    assert "panbiota_doublet_prob" in adata.obs.columns
    assert [h["step"] for h in schema.get_history(adata)] == ["atac", "embed", "cluster"]


@pytest.mark.skipif(
    not _has("scansion", "parallax", "cladon"),
    reason="SCANSION/PARALLAX/CLADON backends not installed",
)
def test_live_genomics_scansion_parallax_cladon_handoff(tmp_path: Path):
    """Pipeline 4: SCANSION gene prediction -> PARALLAX homology search -> CLADON MSA & tree (non-vacuous)."""
    biased_codons = [
        ("CTG", "L"), ("GAA", "E"), ("AAA", "K"), ("GCG", "A"), ("CCG", "P"),
        ("GGC", "G"), ("ATT", "I"), ("ACC", "T"), ("AAC", "N"), ("GAT", "D"),
        ("TTC", "F"), ("TAT", "Y"), ("CAG", "Q"), ("CGT", "R"), ("AGC", "S"),
        ("GTG", "V"), ("GAT", "D"), ("GAA", "E"), ("CTG", "L"), ("GCG", "A"),
    ]
    aa_table = list("AELKVPGITNDFYQRSWMHE")
    rng = np.random.default_rng(123)

    orf_seqs = []
    prot_seqs = []
    for _ in range(25):
        idxs = rng.integers(0, len(biased_codons), size=220)
        dna = "AGGAGGTAAAAA" + "ATG" + "".join(biased_codons[i][0] for i in idxs) + "TAA"
        aa = "M" + "".join(biased_codons[i][1] for i in idxs)
        orf_seqs.append(dna)
        prot_seqs.append(aa)

    spacer = "TTTTAAAATTTTAAAA" * 4
    contig = spacer + spacer.join(orf_seqs) + spacer
    genome_fa = tmp_path / "mini_genome.fa"
    genome_fa.write_text(f">contig_1\n{contig}\n", encoding="utf-8")

    # Protein DB containing 4 divergent homologs of ORF 0 + decoys
    db_lines = []
    for k in range(4):
        seq = list(prot_seqs[0])
        for pos in rng.choice(range(1, len(seq)), size=15 + 5 * k, replace=False):
            seq[pos] = aa_table[int(rng.integers(0, len(aa_table)))]
        db_lines.append(f">homolog_{k}\n" + "".join(seq) + "\n")
    for g in range(1, 6):
        db_lines.append(f">other_{g}\n{prot_seqs[g]}\n")
    db_fa = tmp_path / "ref_db.faa"
    db_fa.write_text("".join(db_lines), encoding="utf-8")

    res = pb.run_genomics(
        "genome_to_tree",
        genome_fasta=genome_fa,
        protein_db=db_fa,
        out_dir=tmp_path / "g2t_out",
        device="cpu",
        run_null_calibration=False,
    )
    assert res["proteins_fasta"].exists()
    assert res["hits_tsv"].exists()
    assert len(res["annotation"].genes) >= 5, "SCANSION should predict genes on the synthetic prokaryotic contig"
    assert len(res["hits"]) >= 4, "PARALLAX should recover DB homolog hits"
    assert res["msa"] is not None and res["tree"] is not None
    assert any(n.startswith("homolog_") for n in res["msa"].names), f"Expected DB homologs in MSA, got {res['msa'].names}"
    assert ";" in res["tree"].newick


@pytest.mark.skipif(
    not _has("vernier", "meniscus"),
    reason="VERNIER/Meniscus backends not installed",
)
def test_live_vernier_to_meniscus_handoff(tmp_path: Path):
    """Pipeline 5: Raw paired-end FASTQ -> VERNIER (pb.map) -> Meniscus (pb.pp) handoff."""
    rng = np.random.default_rng(99)
    bases = np.array(list("ACGT"))

    n_genes = 12
    gene_len = 400
    spacer = "A" * 200
    gene_seqs = []
    gtf_lines = []
    contig_parts = []
    pos = 1
    for g in range(n_genes):
        seq = "".join(rng.choice(bases, size=gene_len))
        gene_seqs.append(seq)
        contig_parts.append(seq)
        contig_parts.append(spacer)
        start = pos
        end = pos + gene_len - 1
        gtf_lines.append(
            f'chr1\tpanbiota\texon\t{start}\t{end}\t.\t+\t.\tgene_id "G{g:02d}"; transcript_id "T{g:02d}"; gene_name "G{g:02d}";'
        )
        pos = end + 1 + len(spacer)

    fa_path = tmp_path / "mini_ref.fa"
    gtf_path = tmp_path / "mini_ref.gtf"
    fa_path.write_text(">chr1\n" + "".join(contig_parts) + "\n", encoding="utf-8")
    gtf_path.write_text("\n".join(gtf_lines) + "\n", encoding="utf-8")

    cbs = ["".join(rng.choice(bases, size=16)) for _ in range(24)]
    r1_lines, r2_lines = [], []
    read_id = 0
    for c_idx, cb in enumerate(cbs):
        pref_genes = range(0, 6) if c_idx < 12 else range(6, 12)
        for g in pref_genes:
            for _ in range(4):
                umi = "".join(rng.choice(bases, size=12))
                offset = int(rng.integers(0, gene_len - 75))
                r2_seq = gene_seqs[g][offset : offset + 75]
                r1_seq = cb + umi
                r1_lines.append(f"@r{read_id}/1\n{r1_seq}\n+\n{'I'*len(r1_seq)}\n")
                r2_lines.append(f"@r{read_id}/2\n{r2_seq}\n+\n{'I'*len(r2_seq)}\n")
                read_id += 1

    r1_path = tmp_path / "sample_R1.fastq"
    r2_path = tmp_path / "sample_R2.fastq"
    r1_path.write_text("".join(r1_lines), encoding="utf-8")
    r2_path.write_text("".join(r2_lines), encoding="utf-8")

    sam_out = tmp_path / "sam_out" / "vernier.sam"
    adata = pb.map(
        [r1_path, r2_path],
        fasta_path=fa_path,
        gtf_path=gtf_path,
        out_sam=sam_out,
        n_threads=2,
    )
    assert sam_out.is_file() and sam_out.stat().st_size > 0
    assert "@HD" in sam_out.read_text(encoding="utf-8")
    assert adata.n_obs >= 10
    assert "counts" in adata.layers
    assert "spliced" in adata.layers

    pb.pp(adata, device="cpu", seed=0)
    assert "X_panbiota" in adata.obsm
    assert "panbiota_clean" in adata.layers
    assert [h["step"] for h in schema.get_history(adata)] == ["map", "pp"]


@pytest.mark.skipif(
    not _has("intaglio", "meridian", "fissure"),
    reason="INTAGLIO/MERIDIAN/FISSURE backends not installed",
)
def test_live_atac_null_poisson_abstains_gracefully():
    """Null flat Poisson ATAC data yields 0-rank INTAGLIO embedding and pb.run_atac abstains cleanly."""
    rng = np.random.default_rng(7)
    X = sp.csr_matrix(rng.poisson(0.4, size=(200, 600)).astype(np.float32))
    var = pd.DataFrame(
        {
            "chrom": ["chr1"] * 300 + ["chr2"] * 300,
            "start": list(range(0, 150000, 500)) * 2,
            "width": [500] * 600,
            "gc": rng.uniform(0.35, 0.65, size=600).astype(np.float32),
        },
        index=[f"t{i}" for i in range(600)],
    )
    adata = ad.AnnData(X=X, var=var)
    with pytest.warns(UserWarning, match="0-dimensional"):
        out = pb.run_atac(adata, device="cpu", seed=0, copy=True)
    assert out.obsm["X_intaglio"].shape == (200, 0)
    assert out.obsm["X_panbiota"].shape == (200, 0)
    assert "X_meridian" not in out.obsm
    assert out.uns["panbiota"]["null_abstention"] is True


@pytest.mark.skipif(
    not _has("nomos"),
    reason="Nomos backend not installed",
)
def test_live_grn_dataframe_prior_permutation_invariance():
    """Metamorphic test: permuting DataFrame prior rows/cols must produce identical Nomos GRN weights."""
    adata = _make_structured_scrna(n_cells=180, n_genes=40, seed=17)
    tfs = ["GENE_000", "GENE_015", "GENE_030", "GENE_005"]
    genes = list(adata.var_names)

    rng = np.random.default_rng(77)
    raw_prior = rng.uniform(0.0, 1.0, size=(len(tfs), len(genes))).astype(np.float64)
    prior_canonical = pd.DataFrame(raw_prior, index=tfs, columns=genes)

    # Alphabetically sorted / shuffled prior (matching intaglio.to_nomos_prior ordering)
    tfs_shuf = sorted(tfs, reverse=True)
    genes_shuf = list(reversed(genes))
    prior_shuffled = prior_canonical.loc[tfs_shuf, genes_shuf]

    _, res_a = pb.grn(adata.copy(), tf_names=tfs, prior=prior_canonical, compute_fdr=False, device="cpu", seed=0, return_result=True)
    _, res_b = pb.grn(adata.copy(), tf_names=tfs, prior=prior_shuffled, compute_fdr=False, device="cpu", seed=0, return_result=True)

    assert res_a.tf_names == res_b.tf_names
    assert res_a.gene_names == res_b.gene_names
    assert np.allclose(res_a.weights, res_b.weights, atol=1e-6)
