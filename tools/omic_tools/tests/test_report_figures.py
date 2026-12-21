"""The reporter receives each AD cohort's volcano plot and the AD sex-stratified figure with the numbers
they show, read from the session folder; the sex stage starts only when all three AD cohorts are done."""

import asyncio
import concurrent.futures
import json
import os
import shutil
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO_ROOT)
agent_module = pytest.importorskip("agent.langgraph_agent")
from agent import prompt as prompts  # noqa: E402

Agent = agent_module.LangGraphOmniCellAgent
AD_CELL_TYPES = [cell_type for cell_type, _ in agent_module.ad_sex_stage.COHORTS]


def _run(cell_type, disease="Alzheimer's disease", **extra):
    return {"disease": disease, "cell_type": cell_type, "label": "disease", "de_success": True, **extra}


def _write_sex_model_inputs(session_dir, cell_type):
    """A finished discovery and replication cohort folder: both halves' inputs and the summary."""
    folder = session_dir / agent_module.cohort_folder_name(cell_type)
    for half in ("discovery", "."):
        (folder / half).mkdir(parents=True, exist_ok=True)
        for name in ("foranalysis_combined_normal_df_AD.csv", "foranalysis_combined_disease_df_AD.csv",
                     "de_covariates_AD.csv"):
            (folder / half / name).write_text("x\n")
    (folder / "differential_expression").mkdir(exist_ok=True)
    (folder / "differential_expression" / "discovery_replication_summary.json").write_text("{}")


def test_sex_stage_starts_only_when_all_three_ad_cohorts_are_done(tmp_path):
    for cell_type in AD_CELL_TYPES:
        _write_sex_model_inputs(tmp_path, cell_type)
    runs = [_run(cell_type, discovery_replication={"route": "same_study_split_by_study"})
            for cell_type in AD_CELL_TYPES]
    assert agent_module.ad_sex_stage_ready(str(tmp_path), runs)
    # "Alzheimer's Disease" (planner spelling) is the same disease
    assert agent_module.ad_sex_stage_ready(str(tmp_path), [_run(c, "Alzheimer's Disease") for c in AD_CELL_TYPES])
    assert not agent_module.ad_sex_stage_ready(str(tmp_path), runs[:2])
    assert not agent_module.ad_sex_stage_ready(str(tmp_path), runs[:2] + [_run(AD_CELL_TYPES[2], de_success=False)])
    assert not agent_module.ad_sex_stage_ready(str(tmp_path), [_run(c, "lung adenocarcinoma") for c in AD_CELL_TYPES])
    # A cohort whose discovery half is missing is not finished
    os.remove(tmp_path / agent_module.cohort_folder_name(AD_CELL_TYPES[0]) / "discovery" / "de_covariates_AD.csv")
    assert not agent_module.ad_sex_stage_ready(str(tmp_path), runs)


def test_sex_stage_colors_at_0_15():
    assert agent_module.ad_sex_stage.LFC_THRESHOLD == 0.15


def test_discovery_replication_figure_reaches_the_reporter(tmp_path):
    figure = tmp_path / "omic_astrocyte" / "discovery_replication" / "discovery_vs_replication_log2fc.png"
    figure.parent.mkdir(parents=True)
    figure.write_bytes(b"png")
    record = {"figure": str(figure), "p_value_threshold": 0.05, "tested_genes": 100, "discovery_genes": 40,
              "discovery_genes_tested_in_replication": 39, "same_direction": 30,
              "opposite_direction_significant": 3, "replicated_genes": 12, "replicated_up": 7,
              "replicated_down": 5, "pearson_r_discovery_genes": 0.4, "discovery_genes_plotted": 39,
              "pearson_r_all_genes": 0.21, "genes_plotted": 98}
    runs = [_run("astrocyte", discovery_replication=record), _run("microglial cell")]
    facts = agent_module.read_discovery_replication_facts(str(tmp_path), runs)
    assert [f["figure"] for f in facts] == ["omic_astrocyte/discovery_replication/discovery_vs_replication_log2fc.png"]
    text = prompts.discovery_replication_section(facts)
    assert "over the 39 discovery genes: 0.40" in text and "over all 98 genes tested in both halves: 0.21" in text
    assert "12 replicated (p < 0.05 there too): 7 up, 5 down; 3 reached p < 0.05 in the opposite direction" in text
    assert prompts.discovery_replication_section([]) == ""
    lines = "\n".join(prompts.discovery_replication_lines({**record, "route": "same_study_split_by_study"}))
    assert "p < 0.05 in the discovery half" in lines and "FDR" not in lines


def test_half_sizes_are_the_metacells_analysed():
    record = {"route": "same_study_split_by_study", "p_value_threshold": 0.05, "tested_genes": 100,
              "discovery_genes": 40, "discovery_genes_tested_in_replication": 39, "same_direction": 30,
              "replicated_genes": 12, "replicated_up": 7, "replicated_down": 5,
              "halves": {"discovery": {
                  "disease": {"studies": ["S1"], "metacells": 1000, "persons": 30,
                              "metacells_available": 8076, "persons_available": 31},
                  "control": {"studies": ["S1", "S2"], "metacells": 125, "persons": 9,
                              "metacells_available": 125, "persons_available": 9}}}}
    lines = "\n".join(prompts.discovery_replication_lines(record))
    assert ("discovery half: disease 1,000 metacells analysed (sampled from 8,076) from 30 persons in 1 study; "
            "control 125 metacells from 9 persons in 2 studies") in lines
    # A record written before the analysed counts existed reads as before
    old = {**record, "halves": {"discovery": {"disease": {"studies": ["S1"], "metacells": 8076, "persons": 31}}}}
    assert "discovery half: disease 8,076 metacells from 31 persons in 1 study" in "\n".join(
        prompts.discovery_replication_lines(old))


def test_volcano_numbers_follow_the_plot(tmp_path):
    folder = tmp_path / "omic_microglial_cell" / "casestudy_R"
    folder.mkdir(parents=True)
    (folder / "DE_results_volcano.png").write_bytes(b"png")
    # The plot colors by raw P.Value; adj.P.Val would give other counts
    pd.DataFrame({"Gene": ["A", "B", "C", "D", "E"], "logFC": [0.4, 0.1, -0.2, -0.9, 2.0],
                  "P.Value": [1e-9, 0.01, 0.04, 0.2, 0.5],
                  "adj.P.Val": [1e-8, 0.2, 0.2, 0.5, 0.5]}).to_csv(folder / "DE_results_table.csv", index=False)
    pd.DataFrame({"gene_symbol": ["A", "C"], "logFC": [0.4, -0.2], "P.Value": [1e-9, 0.04],
                  "adj.P.Val": [1e-8, 0.2],
                  "status": ["Up", "Down"]}).to_csv(folder / "DE_results_panel_A_labeled_genes.csv", index=False)
    runs = [_run("microglial cell"), _run("astrocyte"), _run("microglial cell", label="gender")]
    facts = agent_module.read_volcano_facts(str(tmp_path), runs)
    assert len(facts) == 1  # astrocyte has no plot; the gender run is not disease vs normal
    volcano = facts[0]
    assert (volcano["figure"], volcano["genes"], volcano["up"], volcano["down"]) == \
        ("omic_microglial_cell/casestudy_R/DE_results_volcano.png", 5, 2, 1)
    assert volcano["max_abs_log2fc"] == pytest.approx(0.4)
    assert "evidence in" in volcano["label_rule"]  # AD labels come from the curated AD gene list
    text = prompts.volcano_section(facts)
    assert "p < 0.05: 2 up and 1 down" in text and "A (+0.40, p 1e-09, up)" in text
    assert prompts.volcano_section([]) == ""


def _write_sex_stage_outputs(session_dir):
    out_dir = session_dir / "sex_stratified"
    out_dir.mkdir()
    (out_dir / f"{agent_module.ad_sex_stage.OUT_NAME}.png").write_bytes(b"png")
    for cell_type in AD_CELL_TYPES:
        folder = out_dir / agent_module.ad_sex_stage.slug(cell_type)
        folder.mkdir()
        summary = {"donor_block": "source|dataset_id|donor_id", "within_donor_correlation": 0.16, "genes": 3,
                   "groups": [{"group": "normal.female", "metacells": 10, "donors": 2},
                              {"group": "normal.male", "metacells": 11, "donors": 3},
                              {"group": "disease.female", "metacells": 12, "donors": 4},
                              {"group": "disease.male", "metacells": 13, "donors": 5}],
                   "cutoffs": {"abs_log2FC": 0.25, "FDR": 0.05}, "pearson_r_female_male": 0.3,
                   "one_sex_only": 1, "one_sex_same_sign_in_other_sex": 1,
                   "one_sex_interaction_FDR_below_cutoff": 0, "interaction_FDR_below_cutoff": 1,
                   "top_interaction_genes": [{"gene": "G1", "interaction_FDR": 0}]}
        (folder / "summary.json").write_text(json.dumps(summary))
        pd.DataFrame({"gene": ["G1", "G2", "G3"], "category": ["female_specific_up", "both_up", "ns"]}).to_csv(
            folder / "merged_de_categories.csv", index=False)
        pd.DataFrame({"Gene": ["G2", "G1", "G3"], "disease_in_female_logFC": [0.1, 0.4, 0.0],
                      "disease_in_male_logFC": [0.1, 0.0, 0.0], "interaction_P": [0.5, 1e-7, 0.9],
                      "interaction_FDR": [0.6, 4.9e-5, 0.9]}).to_csv(folder / "sex_disease_interaction.csv",
                                                                       index=False)


def test_sex_section_has_the_numbers_and_no_donor_wording(tmp_path):
    _write_sex_stage_outputs(tmp_path)
    facts = agent_module.read_ad_sex_stage_facts(str(tmp_path))
    assert facts["figure"] == "sex_stratified/foursector_scatter_AD.png"
    cohort = facts["cohorts"][0]
    assert cohort["metacells"] == [("AD female", 12), ("AD male", 13), ("normal female", 10), ("normal male", 11)]
    # summary.json rounds to 4 decimals; the interaction table keeps the FDR
    assert cohort["top_interaction"][0] == ("G1", 0.4, 0.0, 4.9e-5)
    text = prompts.sex_stratified_section(facts)
    assert "both up 1" in text and "female-specific up 1" in text and "FDR 4.9e-05" in text
    assert "donor" not in text.lower() and "diagnos" not in text.lower()
    assert prompts.sex_stratified_section(None) == ""


@pytest.mark.skipif(not (shutil.which("pandoc") and shutil.which("xelatex")), reason="needs pandoc and xelatex")
def test_pdf_survives_a_pipe_inside_math_in_a_table(tmp_path):
    # The 2026-11-09 AD report's "Median / Max $|\log_2\text{FC}|$" table row made xelatex fail.
    # The report has a figure, as every agent report does: the LaTeX header sets graphicx keys,
    # which pandoc loads only for a document with an image.
    import matplotlib.pyplot as plt
    plt.imsave(tmp_path / "figure.png", [[0.0, 1.0], [1.0, 0.0]])
    report = tmp_path / "report.md"
    report.write_text("# Report\n\n![Figure](figure.png)\n\n| Metric | Value | Cost |\n| :--- | :--- | :--- |\n"
                      "| **Median / Max $|\\log_2\\text{FC}|$ ($\\text{FDR} < 0.05$)** | 0.04 / 0.83 | $5M |\n",
                      encoding="utf-8")
    assert Agent._compile_pdf(SimpleNamespace(), str(report)) == str(tmp_path / "report.pdf")


def test_reporter_reports_a_failed_sex_stage(tmp_path):
    future = concurrent.futures.Future()
    future.set_exception(RuntimeError("R failed"))
    fake = SimpleNamespace(_ad_sex_stage=future)
    facts = asyncio.run(Agent._finish_ad_sex_stage(fake, str(tmp_path)))
    assert facts == {"error": "RuntimeError: R failed"}
    assert "state that this analysis is missing" in prompts.sex_stratified_section(facts)
    assert asyncio.run(Agent._finish_ad_sex_stage(SimpleNamespace(_ad_sex_stage=None), str(tmp_path))) is None
