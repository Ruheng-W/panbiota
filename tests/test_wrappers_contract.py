"""Contract & regression tests for all single-cell, genomics, explorer, and pipeline wrappers."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import pytest

import panbiota as pb
from panbiota import pipelines as pb_pipe
from panbiota import sc as pb_sc
from panbiota import schema


def _make_toy_adata(n_obs: int = 24, n_vars: int = 12, paired: bool = False) -> ad.AnnData:
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.poisson(2.0, size=(n_obs, n_vars)).astype(np.float32))
    if paired:
        donors = [f"d{i % 4}" for i in range(n_obs)]
        conds = ["ctrl" if (i // 4) % 2 == 0 else "stim" for i in range(n_obs)]
    else:
        donors = [f"d{i % 6}" for i in range(n_obs)]
        conds = ["ctrl" if (i % 6) < 3 else "stim" for i in range(n_obs)]
    obs = pd.DataFrame(
        {"donor": donors, "condition": conds, "batch": ["b0" if i < n_obs // 2 else "b1" for i in range(n_obs)]},
        index=[f"cell_{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(index=[f"G{j}" for j in range(n_vars)])
    return ad.AnnData(X=X, obs=obs, var=var)


def test_paired_unpaired_and_external_donor_metadata_design():
    ad_unpaired = _make_toy_adata(paired=False)
    s_key, design, contrast = pb_sc._resolve_sample_design(
        ad_unpaired, condition="condition", donor="donor", sample_key=None, design=None, auto_contrast=True
    )
    assert (s_key, design, contrast) == ("donor", "~ condition", "condition")

    ad_paired = _make_toy_adata(paired=True)
    s_key2, design2, contrast2 = pb_sc._resolve_sample_design(
        ad_paired, condition="condition", donor="donor", sample_key=None, design=None, auto_contrast=True
    )
    assert (s_key2, design2, contrast2) == ("panbiota_sample", "~ condition + donor", "condition")

    # External donor_metadata holding condition outside adata.obs
    ad_ext = _make_toy_adata(paired=False)
    del ad_ext.obs["condition"]
    donor_meta = pd.DataFrame({"treatment": ["a", "a", "a", "b", "b", "b"]}, index=[f"d{i}" for i in range(6)])
    s_key3, design3, contrast3 = pb_sc._resolve_sample_design(
        ad_ext, condition="treatment", donor="donor", sample_key=None, design=None,
        donor_metadata=donor_meta, auto_contrast=True,
    )
    assert (s_key3, design3, contrast3) == ("donor", "~ treatment", "treatment")


def test_pp_copy_semantics_and_custom_layer_provenance():
    adata = _make_toy_adata()
    adata.layers["raw_umi"] = adata.X.copy()

    class FakeMeniscus:
        def __init__(self, device="auto", seed=0):
            pass

        def fit_transform(self, target, batch_key=None, batch_idx=None, layer=None, empty_profile=None, empty_adata=None, copy=False):
            assert layer == "raw_umi"
            n = target.n_obs
            target.obsm["X_meniscus"] = np.ones((n, 5), dtype=np.float32)
            target.layers["meniscus_clean"] = target.layers[layer].copy()
            target.obs["meniscus_doublet_prob"] = np.zeros(n, dtype=np.float32)
            target.obs["meniscus_ambient_fraction"] = np.full(n, 0.05, dtype=np.float32)
            target.uns["meniscus"] = {"K_star": 5}
            return target

    fake_mod = SimpleNamespace(Meniscus=FakeMeniscus)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["pp"], "0.5.0")):
        out = pb.pp(adata, batch_key="batch", layer="raw_umi", copy=True)

    assert "X_panbiota" not in adata.obsm
    assert "X_panbiota" in out.obsm
    hist = schema.get_history(out)
    assert "layers/raw_umi" in hist[0]["outputs"]
    assert "layers/counts" not in hist[0]["outputs"]


def test_embed_explicit_X_online_model_and_neighbors_key():
    adata = _make_toy_adata()
    adata.obsm["X_pca"] = np.ones((adata.n_obs, 4), dtype=np.float32)

    calls = []

    def fake_embed_anndata(target, **kwargs):
        calls.append(kwargs)
        target.obsm[kwargs["key_added"]] = np.zeros((target.n_obs, 2), dtype=np.float32)
        return (target, "fitted_model") if kwargs.get("return_model") else target

    fake_mod = SimpleNamespace(embed_anndata=fake_embed_anndata)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["embed"], "0.6.0")):
        # 1. Explicit use_rep="X" must forward "X" (not None!)
        pb.embed(adata, use_rep="X")
        assert calls[-1]["use_rep"] == "X"
        assert "n_components" in calls[-1]

        # 2. Online model transform must NOT pass constructor kwargs
        pb.embed(adata, model="fitted_model")
        assert calls[-1]["model"] == "fitted_model"
        assert "n_components" not in calls[-1]
        assert "device" not in calls[-1]
        assert "seed" not in calls[-1]

        # 3. neighbors_key must pass use_rep=None
        pb.embed(adata, neighbors_key="neighbors")
        assert calls[-1]["neighbors_key"] == "neighbors"
        assert calls[-1]["use_rep"] is None


def test_traj_barcode_root_not_hijacked_by_cluster_key():
    adata = _make_toy_adata()
    adata.obsm["X_panbiota"] = np.ones((adata.n_obs, 4), dtype=np.float32)
    adata.obs["panbiota_cluster"] = pd.Categorical(["0"] * 12 + ["1"] * 12)
    seen = {}

    def fake_fit_anndata(target, **kwargs):
        seen.update(kwargs)
        target.obs["rheon_pseudotime"] = np.linspace(0, 1, target.n_obs, dtype=np.float32)
        return target, "rheon_model"

    fake_mod = SimpleNamespace(fit_anndata=fake_fit_anndata)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["traj"], "0.4.0")):
        # Cell barcode root must NOT force root_cluster_key
        pb.traj(adata, root="cell_0")
        assert seen["root"] == "cell_0"
        assert seen["root_cluster_key"] is None

        # Cluster label root binds root_cluster_key="panbiota_cluster"
        pb.traj(adata, root="1")
        assert seen["root_cluster_key"] == "panbiota_cluster"


def test_grn_defaults_to_counts_not_clean_layer():
    adata = _make_toy_adata()
    adata.layers["counts"] = adata.X.copy()
    adata.layers["panbiota_clean"] = adata.X.toarray() * 0.5
    seen = {}

    class FakeRes:
        tf_names = ["G0"]
        gene_names = ["G0", "G1"]
        selected = np.zeros((1, 2), dtype=bool)

        def to_anndata(self, target, key="nomos"):
            target.uns[key] = {"selected": self.selected}

    def fake_fit(target, **kwargs):
        seen.update(kwargs)
        return FakeRes()

    fake_mod = SimpleNamespace(fit=fake_fit)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["grn"], "1.4.0")):
        pb.grn(adata, tf_names=["G0"])
    assert seen["layer"] == "counts"


def test_atac_fragments_uses_model_dataset_and_populates_var():
    n_cells, n_leaves = 6, 4

    class FakeIntaglio:
        def __init__(self, device="auto", seed=0):
            self.dataset = None

        def fit_fragments(self, **kwargs):
            self.dataset = SimpleNamespace(
                X_leaf=sp.csr_matrix(np.ones((n_cells, n_leaves), dtype=np.float32)),
                barcodes=[f"bc_{i}" for i in range(n_cells)],
                chroms=["chr1"],
                leaf_chrom_idx=np.zeros(n_leaves, dtype=np.int32),
                leaf_start_bp=np.arange(n_leaves, dtype=np.int64) * 500,
                leaf_width_bp=np.full(n_leaves, 500, dtype=np.int64),
                leaf_gc=np.full(n_leaves, 0.45, dtype=np.float32),
            )
            return SimpleNamespace(
                embedding=np.ones((n_cells, 3), dtype=np.float32),
                doublet_posterior=np.zeros(n_cells, dtype=np.float32),
                doublet_collision_z=np.zeros(n_cells, dtype=np.float32),
                rank=3,
                n_input_leaves=n_leaves,
                n_selected_features=n_leaves,
                null_spectral_edge=1.2,
            )

    fake_mod = SimpleNamespace(Intaglio=FakeIntaglio)
    with mock.patch("panbiota.sc.load_backend", return_value=(fake_mod, pb.TOOLS_BY_KEY["atac"], "0.1.0")):
        out = pb.atac(frag_path="frags.tsv.gz", barcodes=[f"bc_{i}" for i in range(n_cells)], chrom_sizes={"chr1": 10000})
    assert out.shape == (n_cells, n_leaves)
    assert list(out.var.columns) == ["chrom", "start", "width", "gc"]
    assert "X_panbiota" in out.obsm


def test_parallax_blast6_parsing_and_no_nonhomolog_fallback(tmp_path: Path):
    # Verify BLAST6 TSV string parsing directly
    assert pb_pipe._parse_parallax_hit("pred_3\thom_1\t78.4\t140\t20\t0\t1\t140\t1\t140\t1e-40\t180\n") == ("pred_3", "hom_1")

    # Verify genome_to_tree sends ONLY query + matched DB homologs to CLADON (never unrelated ORFs)
    prot_fa = tmp_path / "g2t" / "scansion_proteins.faa"
    prot_fa.parent.mkdir(parents=True, exist_ok=True)
    prot_fa.write_text(">pred_0\nMAAAA\n>pred_1\nMCCCC\n>pred_2\nMDDDD\n>pred_3\nMEEEE\n", encoding="utf-8")
    db_fa = tmp_path / "db.faa"
    db_fa.write_text(">hom_0\nMEEEA\n>hom_1\nMEEEC\n>hom_2\nMEEED\n>decoy\nMKKKK\n", encoding="utf-8")
    genome_fa = tmp_path / "g.fa"
    genome_fa.write_text(">c1\nATGAAATAA\n", encoding="utf-8")

    blast6_hits = [
        "pred_3\thom_0\t90.0\t5\t0\t0\t1\t5\t1\t5\t1e-10\t50\n",
        "pred_3\thom_1\t85.0\t5\t0\t0\t1\t5\t1\t5\t1e-9\t45\n",
        "pred_3\thom_2\t80.0\t5\t0\t0\t1\t5\t1\t5\t1e-8\t40\n",
    ]
    captured = {}

    class FakeMSA:
        def __init__(self, names):
            self.names = names

        def to_fasta(self, path):
            Path(path).write_text(">x\nM\n", encoding="utf-8")

    def fake_align_and_tree(records, **kwargs):
        captured["names"] = [n for n, _ in records]
        return FakeMSA(captured["names"]), SimpleNamespace(newick="(query_pred_3:0.1,hom_0:0.1);")

    with mock.patch("panbiota.pipelines._genomics.annotate", return_value="ann_ok"), \
         mock.patch("panbiota.pipelines._genomics.search", return_value=blast6_hits), \
         mock.patch("panbiota.pipelines._genomics.align_and_tree", side_effect=fake_align_and_tree):
        res = pb.run_genomics("genome_to_tree", genome_fasta=genome_fa, protein_db=db_fa, out_dir=tmp_path / "g2t")
    assert captured["names"] == ["query_pred_3", "hom_0", "hom_1", "hom_2"]
    assert res["tree"] is not None

    # When 0 hits exist, must NOT pad with unrelated predicted genes
    with mock.patch("panbiota.pipelines._genomics.annotate", return_value="ann_ok"), \
         mock.patch("panbiota.pipelines._genomics.search", return_value=[]):
        res_empty = pb.run_genomics("genome_to_tree", genome_fasta=genome_fa, protein_db=db_fa, out_dir=tmp_path / "g2t")
    assert res_empty["msa"] is None and res_empty["tree"] is None and res_empty["selected_sequences"] == 0


def test_rna_to_tree_bam_uses_separate_gtf_and_fasta(tmp_path: Path):
    db_fa = tmp_path / "db.faa"
    db_fa.write_text(">h0\nMAAAA\n>h1\nMAAAC\n>h2\nMAAAD\n", encoding="utf-8")
    asm_calls = []

    def fake_asm(inputs, out_path, **kwargs):
        asm_calls.append((inputs, Path(out_path), kwargs))
        return ["tx"]

    with mock.patch("panbiota.pipelines._genomics.assemble_transcriptome", side_effect=fake_asm), \
         mock.patch("panbiota.pipelines._genomics.search", return_value=[]):
        # Reference BAM mode without ref_fasta must raise ValueError
        with pytest.raises(ValueError, match="ref_fasta"):
            pb.run_genomics("rna_to_tree", inputs="aligned.bam", protein_db=db_fa, out_dir=tmp_path / "r2t")

        # Reference BAM mode with ref_fasta writes .gtf as out_path and .fa as out_fasta
        pb.run_genomics("rna_to_tree", inputs="aligned.bam", ref_fasta="ref.fa", protein_db=db_fa, out_dir=tmp_path / "r2t")
    assert asm_calls[-1][1].suffix == ".gtf"
    assert Path(asm_calls[-1][2]["out_fasta"]).suffix == ".fa"


def test_genomics_wrappers_forward_exact_signatures():
    # Carina (auto threads when None)
    fake_carina = SimpleNamespace(assemble=mock.MagicMock(return_value="asm_ok"))
    with mock.patch("panbiota.genomics.load_backend", return_value=(fake_carina, pb.TOOLS_BY_KEY["assemble_genome"], "0.2.0")):
        res = pb.assemble_genome("r1.fq.gz", "out.fa", reads2="r2.fq.gz", out_gfa="out.gfa")
    assert res == "asm_ok"
    fake_carina.assemble.assert_called_once_with(
        reads="r1.fq.gz", out_fasta="out.fa", reads2="r2.fq.gz", out_gfa="out.gfa", out_stats=None
    )

    # WEFT auto-dispatch & empty input guard
    fake_weft = SimpleNamespace(
        assemble_reference=mock.MagicMock(return_value=["tx1"]),
        assemble_denovo=mock.MagicMock(return_value="denovo_res"),
    )
    with mock.patch("panbiota.genomics.load_backend", return_value=(fake_weft, pb.TOOLS_BY_KEY["assemble_transcriptome"], "0.2.0")):
        assert pb.assemble_transcriptome("aligned.bam", "out.gtf", ref_fasta="ref.fa") == ["tx1"]
        assert pb.assemble_transcriptome("reads_R1.fastq.gz", "out.fa", r2_paths="reads_R2.fastq.gz") == "denovo_res"
        with pytest.raises(ValueError):
            pb.assemble_transcriptome([], "out.fa")

    # CHIASM
    fake_chiasm = SimpleNamespace(call_variants=mock.MagicMock(return_value=0))
    with mock.patch("panbiota.genomics.load_backend", return_value=(fake_chiasm, pb.TOOLS_BY_KEY["call_variants"], "1.1.0")):
        rc = pb.call_variants("sample.bam", "ref.fa", "out.vcf", region="chr1:1-1000", threads=4)
    assert rc == 0
    fake_chiasm.call_variants.assert_called_once_with(
        bam_path="sample.bam", ref_path="ref.fa", out_vcf="out.vcf",
        region="chr1:1-1000", sample_name="SAMPLE", threads=4, paradigm="unified", verbose=False,
    )


def test_atac_region_var_parsing():
    adata = ad.AnnData(
        X=sp.csr_matrix(np.ones((4, 3), dtype=np.float32)),
        var=pd.DataFrame(index=["chr1:100-600", "chr1:1000-1500", "chr2:50-550"]),
    )
    chroms, starts, widths = pb_sc._parse_region_var(adata)
    assert chroms == ["chr1", "chr1", "chr2"]
    assert starts == [100, 1000, 50]
    assert widths == [500, 500, 500]


def test_explore_defaults_and_mode_guards(tmp_path: Path):
    adata = _make_toy_adata()
    adata.obsm["X_panbiota"] = np.zeros((adata.n_obs, 4), dtype=np.float32)
    adata.obsm["X_meridian"] = np.zeros((adata.n_obs, 2), dtype=np.float32)
    adata.obs["panbiota_cluster"] = pd.Categorical(["0"] * adata.n_obs)

    # mode="info" works directly on in-memory AnnData
    info = pb.explore(adata, mode="info")
    assert info["n_obs"] == adata.n_obs

    fake_orrery = SimpleNamespace(
        launch=mock.MagicMock(return_value="launched"),
        build=mock.MagicMock(return_value=tmp_path / "b.orrery"),
        serve=mock.MagicMock(return_value=None),
    )
    with mock.patch("panbiota._explore.load_backend", return_value=(fake_orrery, pb.TOOLS_BY_KEY["explore"], "0.1.0")):
        assert pb.explore(adata, open_browser=False) == "launched"
        _, kwargs = fake_orrery.launch.call_args
        assert kwargs["layout"] == "X_meridian"
        assert kwargs["space"] == "X_panbiota"
        assert kwargs["color_by"] == "panbiota_cluster"

        # mode="build" accepts explicit layouts= without duplicate-kwarg TypeError
        pb.explore(adata, mode="build", out_dir=tmp_path / "b", layouts=["X_meridian"])
        assert fake_orrery.build.call_args.kwargs["layouts"] == ["X_meridian"]

        # mode="serve" rejects in-memory AnnData cleanly
        with pytest.raises(TypeError, match="prebuilt"):
            pb.explore(adata, mode="serve")


def test_rna_to_tree_groups_homologs_by_query_transcript(tmp_path: Path):
    """rna_to_tree must never pool unrelated gene families from distinct transcripts into one tree."""
    db_fa = tmp_path / "db.faa"
    db_fa.write_text(
        ">famA_0\nMAAAA\n>famA_1\nMAAAC\n>famA_2\nMAAAD\n>famA_3\nMAAAE\n"
        ">famB_0\nMKKKK\n>famB_1\nMKKKL\n>famB_2\nMKKKM\n",
        encoding="utf-8",
    )
    mixed_hits = [
        "tx_B\tfamB_0\t90.0\t5\t0\t0\t1\t5\t1\t5\t1e-10\t50\n",
        "tx_B\tfamB_1\t85.0\t5\t0\t0\t1\t5\t1\t5\t1e-9\t45\n",
        "tx_B\tfamB_2\t80.0\t5\t0\t0\t1\t5\t1\t5\t1e-8\t40\n",
        "tx_A\tfamA_0\t95.0\t5\t0\t0\t1\t5\t1\t5\t1e-12\t60\n",
        "tx_A\tfamA_1\t92.0\t5\t0\t0\t1\t5\t1\t5\t1e-11\t55\n",
        "tx_A\tfamA_2\t88.0\t5\t0\t0\t1\t5\t1\t5\t1e-10\t50\n",
        "tx_A\tfamA_3\t84.0\t5\t0\t0\t1\t5\t1\t5\t1e-9\t45\n",
    ]
    captured = {}

    class FakeMSA:
        def to_fasta(self, path):
            Path(path).write_text(">x\nM\n", encoding="utf-8")

    def fake_align_and_tree(records, **kwargs):
        captured["names"] = [n for n, _ in records]
        return FakeMSA(), SimpleNamespace(newick="(famA_0:0.1,famA_1:0.1);")

    with mock.patch("panbiota.pipelines._genomics.assemble_transcriptome", return_value="asm_ok"), \
         mock.patch("panbiota.pipelines._genomics.search", return_value=mixed_hits), \
         mock.patch("panbiota.pipelines._genomics.align_and_tree", side_effect=fake_align_and_tree):
        res = pb.run_genomics("rna_to_tree", inputs="reads.fastq.gz", protein_db=db_fa, out_dir=tmp_path / "r2t_2fam")

    assert captured["names"] == ["famA_0", "famA_1", "famA_2", "famA_3"]
    assert res["selected_sequences"] == 4
    assert res["tree"] is not None
