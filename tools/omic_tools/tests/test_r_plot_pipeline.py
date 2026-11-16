"""Standalone plot stage integration; run inside a Slurm allocation."""
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd
import pytest
from test_r_pipeline_contract import cohort, RUNNER


def invoke(root, stage, *options):
    args = ["Rscript", str(RUNNER), str(root), str(root / "result"),
            "--ref-csv", "reference.csv", "--alt-csv", "alternate.csv",
            "--ref-label", "Control group", "--alt-label", "Patient group"]
    if stage is not None:
        args += ["--stage", stage]
    return subprocess.run(args + list(options), capture_output=True, text=True, cwd=root,
                          timeout=600, env={**os.environ, "PERMUTATIONS": "19"})


def test_plots_reuses_state_and_publishes_complete_manifest(cohort):
    result = invoke(cohort, "de")
    assert result.returncode == 0, result.stderr
    protected = list(cohort.rglob("*.csv")) + [cohort / "result/analysis_state.rds"]
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in protected}
    assert not list(cohort.rglob("*.png"))
    result = invoke(cohort, "plots")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DE input:" not in result.stderr and "DE complete:" not in result.stderr
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in protected}
    assert not (cohort / "Rplots.pdf").exists()
    manifest = json.loads((cohort / "result/plot_manifest.json").read_text())
    assert manifest["status"] == "success"
    files = [Path(p) for p in manifest["files"]]
    assert all(p.is_absolute() and p.is_file() and p.stat().st_size for p in files)
    expected = {f"DE_results_{panel}.{ext}" for panel in
                ["volcano", "corrgram_genes", "PCA_panel", "figure_ABCD"] for ext in ["png", "pdf"]}
    expected |= {"DE_results_violin_PC1_2groups.pdf", "DE_results_panel_A_labeled_genes.csv",
                 "DE_results_panel_B_corrgram_genes.csv"}
    assert not any(p.name.startswith("volcano_plot") for p in files)
    assert expected <= {p.name for p in files}
    for html in [p for p in files if p.suffix == ".html"]:
        text = html.read_text()
        assert "Control group" in text and "Patient group" in text
        assets = re.findall(r'(?:src|href)="([^"]+)"', text)
        local = [a for a in assets if not a.startswith(("http", "data:", "#"))]
        assert local
        for asset in local:
            assert not Path(asset).is_absolute()
            assert (html.parent / asset).resolve() in files


@pytest.mark.parametrize("mismatch", ["source", "label", "scale"])
def test_plot_state_mismatch_invalidates_manifest(cohort, mismatch):
    result = invoke(cohort, "de")
    assert result.returncode == 0, result.stderr
    manifest = cohort / "result/plot_manifest.json"
    manifest.write_text('{"status":"success","files":[]}')
    options = []
    if mismatch == "source":
        with (cohort / "reference.csv").open("a") as handle:
            handle.write("\n")
    elif mismatch == "label":
        # Change saved state, keeping CLI options unique.
        changed = subprocess.run(["Rscript", "-e", "p<-commandArgs(TRUE)[1]; s<-readRDS(p); s$config$ref_label<-'Other'; saveRDS(s,p)", str(cohort / "result/analysis_state.rds")], capture_output=True, text=True)
        assert changed.returncode == 0, changed.stderr
    else:
        options = ["--input-scale", "log2_already"]
    result = invoke(cohort, "plots", *options)
    assert result.returncode != 0
    assert "mismatch" in result.stderr.lower()
    assert not manifest.exists()


def test_default_runs_all_without_rmarkdown(cohort, monkeypatch):
    monkeypatch.setenv("COMPOSITE", "false")
    result = invoke(cohort, None)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (cohort / "result/analysis_state.rds").is_file()
    assert (cohort / "result/plot_manifest.json").is_file()
    assert not list(cohort.rglob("*.md"))


def test_redraw_rejects_pseudobulk_and_keeps_state(cohort, monkeypatch):
    result = invoke(cohort, "de")
    assert result.returncode == 0, result.stderr
    state = cohort / "result/analysis_state.rds"
    before = state.read_bytes()
    monkeypatch.setenv("PSEUDOBULK", "true")
    result = invoke(cohort, "plots")
    assert result.returncode != 0
    assert "PSEUDOBULK" in result.stderr
    assert state.read_bytes() == before
    assert not (cohort / "result/plot_manifest.json").exists()


def test_optional_composite_and_pc2_manifest(cohort, monkeypatch):
    monkeypatch.setenv("COMPOSITE", "false")
    monkeypatch.setenv("WHICH_PC", "PC2")
    stale = cohort / "volcano_plots/volcano_plot_files/stale.js"
    stale.parent.mkdir(parents=True)
    stale.write_text("previous dependency")
    result = invoke(cohort, None)
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads((cohort / "result/plot_manifest.json").read_text())
    names = {Path(p).name for p in manifest["files"]}
    assert "DE_results_violin_PC2_2groups.pdf" in names
    assert not any("figure_ABCD" in name or "heatmap" in name for name in names)
    assert "stale.js" not in names


def effect_cohort(root, up=12, down=12):
    """Clean small effects on the CP10K scale: changed genes all stay far below |log2FC| 1. With
    up == down the effects cancel in each column's sum, so normalizing leaves other genes unchanged."""
    root.mkdir()
    rng = np.random.default_rng(20261105)
    ref = rng.normal(500, 5, (60, 8))
    alt = rng.normal(500, 5, (60, 8))
    alt[:up] += 150
    alt[up:up + down] -= 150
    for matrix, name in [(ref, "reference"), (alt, "alternate")]:
        matrix *= 10000 / matrix.sum(axis=0)
        frame = pd.DataFrame(matrix, columns=[f"{name}_{i}" for i in range(8)])
        frame.insert(0, "Name", [f"G{i}" for i in range(1, 61)])
        frame.to_csv(root / f"{name}.csv", index=False)
    return root


def panel_a(root):
    return pd.read_csv(root / "result/DE_results_panel_A_labeled_genes.csv")


def test_volcano_colors_by_fdr_alone_and_labels_ten_per_direction(tmp_path):
    root = effect_cohort(tmp_path / "small effects")
    for stage in ("de", "plots"):
        result = invoke(root, stage)
        assert result.returncode == 0, result.stdout + result.stderr
    labeled = panel_a(root)
    assert labeled["status"].value_counts().to_dict() == {"Up": 10, "Down": 10}
    assert labeled["is_significant"].all()
    assert labeled["logFC"].abs().max() < 1


def test_label_list_limits_volcano_labels_to_listed_significant_genes(tmp_path):
    root = effect_cohort(tmp_path / "small effects")
    # G1 up, G13 down, G40 unchanged: only the two significant ones may be labeled
    pd.DataFrame({"gene": ["G1", "G13", "G40", "NOT_TESTED"]}).to_csv(root / "list.tsv", sep="\t", index=False)
    for stage, options in (("de", []), ("plots", ["--label-genes", str(root / "list.tsv")])):
        result = invoke(root, stage, *options)
        assert result.returncode == 0, result.stdout + result.stderr
    assert panel_a(root)["gene_symbol"].tolist() == ["G1", "G13"]


def test_missing_label_list_stops_the_plot_stage(tmp_path):
    root = effect_cohort(tmp_path / "small effects")
    assert invoke(root, "de").returncode == 0
    result = invoke(root, "plots", "--label-genes", str(root / "absent.tsv"))
    assert result.returncode != 0
    assert "Label gene list not found" in result.stderr


def test_volcano_renders_without_a_labeled_gene(tmp_path):
    """No gene passes FDR, as can happen for a weak cohort: an empty label layer, not a crash."""
    root = effect_cohort(tmp_path / "no effects", up=0, down=0)
    for stage in ("de", "plots"):
        result = invoke(root, stage)
        assert result.returncode == 0, result.stdout + result.stderr
    assert panel_a(root).empty
    assert (root / "result/DE_results_volcano.png").stat().st_size


def test_volcano_renders_when_every_gene_is_near_the_fdr_line(tmp_path):
    """The label band runs from the FDR line to 0.86 of the y maximum; here that band is inverted."""
    root = effect_cohort(tmp_path / "borderline")
    assert invoke(root, "de").returncode == 0
    edit = ("p<-commandArgs(TRUE)[1]; s<-readRDS(p); n<-s$native; "
            "n$adj.P.Val<-ifelse(n$Gene %in% c('G1','G2','G13'), 0.04, 0.5); s$native<-n; saveRDS(s,p)")
    changed = subprocess.run(["Rscript", "-e", edit, str(root / "result/analysis_state.rds")],
                             capture_output=True, text=True)
    assert changed.returncode == 0, changed.stderr
    result = invoke(root, "plots")
    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(panel_a(root)["gene_symbol"]) == ["G1", "G13", "G2"]


def test_all_preserves_explicit_optional_pseudobulk(cohort, monkeypatch):
    import pandas as pd
    pd.DataFrame({"disease": ["disease"] * 8 + ["healthy"] * 8,
                  "donor_id": [f"donor{i // 2}" for i in range(16)]}).to_csv(
        cohort / "labels.csv", index=False)
    monkeypatch.setenv("PSEUDOBULK", "true")
    monkeypatch.setenv("COMPOSITE", "false")
    result = invoke(cohort, "all")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (cohort / "result/DE_results_table_pseudobulk_donor.csv").is_file()
