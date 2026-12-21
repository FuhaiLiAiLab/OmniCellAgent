"""Sex-stratified stage of the three case-study diseases: the female-vs-male four-sector scatter.

One stage per disease (STAGES). The agent (agent/langgraph_agent.py) starts the stage of the session's
disease in a background thread once that disease's three cohorts are done, and its reporter interprets
the figure.

- Alzheimer's disease: run_ad_sex_stratified.main, unchanged.
- Pancreatic ductal adenocarcinoma and lung adenocarcinoma: the same whole-cohort inputs, sex model
  (sex_stratified_de.R) and figure script, with the two adaptations of the standalone tumor analysis
  of 2026-11-19 (run_sex_figure_borrow.py in docs/revision/case-study-revision), so that the same
  cohorts give the same model inputs:
  1. A cohort whose controls come from other studies has no de_covariates_*.csv, because its main
     model has no dataset term. The sex step needs one per half, so each cohort is staged in a
     temporary folder: links to the half matrices, and a de_covariates file written from
     selected_metacells.tsv in the workflow's row order. sex_stratified_de.R then omits the dataset
     term itself wherever it is confounded with the status x sex groups.
  2. PDAC: the release records no sex for the 18 donors of GSE202051. GSE202051_sex_sidecar.csv
     (sex from Hwang et al. 2022, Suppl. Table 1, checked against XIST and chrY expression) fills
     sex_normalized where the metadata leaves it blank, in the staged copy only. The filled rows are
     marked in labels.csv (column sex_source).

Run on its own, on a finished agent session of one of the three diseases:
  scripts/r_env.sh <omnicellagent python> tools/omic_tools/run_sex_stratified.py <session folder> <AD|PDAC|LUAD>
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Optional, Tuple

import pandas as pd

import run_ad_sex_stratified as ad

HERE = os.path.dirname(os.path.abspath(__file__))
HALF_MATRICES = ("foranalysis_combined_normal_df_*.csv", "foranalysis_combined_disease_df_*.csv")


@dataclass(frozen=True)
class Stage:
    """One disease's sex stage: its cohorts are the cell types the agent runs for that disease."""
    disease: str                                   # as the omics tool names it
    label: str                                     # short name in the figure and the report
    title_name: str                                # disease name in the figure title
    cohorts: Tuple[Tuple[str, str], ...]           # (cell type, panel title) in panel order
    borrowed_controls: bool = False                # controls from other studies: staged cohorts
    sex_sidecar: Optional[str] = None              # donor sex where the release records none

    @property
    def out_name(self):
        return f"foursector_scatter_{self.label}"


STAGES = (
    Stage("Alzheimer's disease", "AD", "Alzheimer's Disease", ad.COHORTS),
    Stage("pancreatic ductal adenocarcinoma", "PDAC", "Pancreatic Ductal Adenocarcinoma",
          (("epithelial cell", "Malignant Epithelial Cell"), ("fibroblast", "Fibroblast"),
           ("macrophage", "Macrophage")),
          borrowed_controls=True, sex_sidecar=os.path.join(HERE, "GSE202051_sex_sidecar.csv")),
    Stage("lung adenocarcinoma", "LUAD", "Lung Adenocarcinoma",
          (("malignant cell", "Malignant Cell"), ("fibroblast of lung", "Fibroblast"),
           ("macrophage", "Macrophage")),
          borrowed_controls=True),
)


def is_finished(cohort_dir, stage):
    """A cohort folder that holds what the stage reads: a finished discovery and replication
    analysis with both halves' matrices and, for a staged cohort, its selected metacells."""
    if not stage.borrowed_controls:
        return ad.is_finished(cohort_dir)
    if not os.path.isfile(os.path.join(cohort_dir, "differential_expression", "discovery_replication_summary.json")):
        return False
    if not os.path.isfile(os.path.join(cohort_dir, "selected_metacells.tsv")):
        return False
    return all(len(glob.glob(os.path.join(glob.escape(os.path.join(cohort_dir, folder)), pattern))) == 1
               for folder in ad.HALF_FOLDERS.values() for pattern in HALF_MATRICES)


def stage_cohort(cohort_dir, staged, sex_sidecar=None):
    """Write into `staged` what run_ad_sex_stratified.whole_cohort_inputs reads for a cohort with
    controls from other studies: selected_metacells.tsv (sex filled from the sidecar where blank),
    links to each half's matrices, and each half's de_covariates file."""
    meta = pd.read_csv(os.path.join(cohort_dir, "selected_metacells.tsv"), sep="\t", dtype=str,
                       keep_default_na=False)
    is_normal = meta["disease_BMG_name"].str.strip().str.lower().eq("normal")
    os.makedirs(staged, exist_ok=True)
    if sex_sidecar:
        side = pd.read_csv(sex_sidecar, dtype=str, keep_default_na=False)
        side = side.loc[side["sex_used"].isin(["female", "male"])]
        key = meta["dataset_id"] + "|" + meta["donor_id"]
        fill = key.map(dict(zip(side["dataset_id"] + "|" + side["donor_id"], side["sex_used"])))
        blank = meta["sex_normalized"].str.strip().eq("") & fill.notna()
        meta["sex_source"] = "metadata"
        meta.loc[blank, "sex_normalized"] = fill[blank]
        meta.loc[blank, "sex_source"] = "sidecar:" + os.path.basename(sex_sidecar)
        print(f"[Sex sidecar] {os.path.basename(cohort_dir)}: filled sex for {int(blank.sum()):,} metacells")
        meta.to_csv(os.path.join(staged, "selected_metacells.tsv"), sep="\t", index=False)
    else:
        os.symlink(os.path.join(cohort_dir, "selected_metacells.tsv"), os.path.join(staged, "selected_metacells.tsv"))
    for half, folder in ad.HALF_FOLDERS.items():
        source, target = os.path.join(cohort_dir, folder), os.path.join(staged, folder)
        os.makedirs(target, exist_ok=True)
        rows = []
        for kind, prefix, mask in (("normal", "ns_sample_", is_normal), ("disease", "ds_sample_", ~is_normal)):
            matrix = ad.find_one(source, f"foranalysis_combined_{kind}_df_*.csv")
            os.symlink(matrix, os.path.join(target, os.path.basename(matrix)))
            datasets = meta.loc[mask & meta["analysis_half"].eq(half), "dataset_id"].tolist()
            rows.append(pd.DataFrame({"sample": [f"{prefix}{i}" for i in range(len(datasets))],
                                      "dataset_id": datasets}))
        name = os.path.basename(matrix).replace("foranalysis_combined_disease_df_", "").removesuffix(".csv")
        pd.concat(rows, ignore_index=True).to_csv(os.path.join(target, f"de_covariates_{name}.csv"), index=False)
    return staged


def draw_figure(out_dir, stage):
    title = (f"Sex-Specific DEG Landscape in {stage.title_name} ({stage.label} vs Control, joint model on "
             f"both halves; FDR < 0.05, |log2FC| ≥ {ad.LFC_THRESHOLD:g}; controls from other studies)")
    command = [sys.executable, os.path.join(HERE, "plot_sex_stratified_scatter.py")]
    for cell_type, panel in stage.cohorts:
        command += ["--panel", f"{panel}={os.path.join(out_dir, ad.slug(cell_type))}"]
    command += ["--out-dir", out_dir, "--out-name", stage.out_name, "--title", title,
                "--disease-label", stage.label, "--lfc-threshold", str(ad.LFC_THRESHOLD),
                "--axis-limit", str(ad.AXIS_LIMIT)]
    subprocess.run(command, check=True)
    return [os.path.join(out_dir, f"{stage.out_name}.{extension}") for extension in ("png", "pdf")]


def main(output_root, stage):
    """Run `stage` on a session folder whose omic_<cell type>/ cohort folders are finished. Returns the
    figure paths. Alzheimer's disease goes through run_ad_sex_stratified.main, unchanged."""
    if not stage.borrowed_controls:
        return ad.main(output_root)
    output_root = os.path.abspath(output_root)
    out_dir = os.path.join(output_root, "sex_stratified")
    os.makedirs(out_dir, exist_ok=True)
    input_dirs = {}
    # The staged folders hold links only and are removed once the model inputs are written
    staging = tempfile.mkdtemp(prefix="staged_", dir=out_dir)
    try:
        for cell_type, _ in stage.cohorts:
            name = ad.slug(cell_type)
            cohort_dir = os.path.join(output_root, f"omic_{name}")
            if not is_finished(cohort_dir, stage):
                raise RuntimeError(f"{cell_type}: {cohort_dir} holds no finished discovery and replication analysis")
            staged = stage_cohort(cohort_dir, os.path.join(staging, name), stage.sex_sidecar)
            input_dirs[name] = ad.whole_cohort_inputs(staged, os.path.join(out_dir, name, "inputs"))
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    # Looked up on the module at call time, so a launcher that replaces run_sex_models (stored fits
    # of byte-identical inputs) covers every stage
    ad.run_sex_models(input_dirs, out_dir)
    return draw_figure(out_dir, stage)


if __name__ == "__main__":
    labels = {stage.label: stage for stage in STAGES}
    if len(sys.argv) != 3 or sys.argv[2] not in labels:
        sys.exit(f"Usage: run_sex_stratified.py <session folder> <{'|'.join(labels)}>")
    for path in main(sys.argv[1], labels[sys.argv[2]]):
        print(f"Figure: {path}")
