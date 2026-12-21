"""AD sex-stratified figure: the female-vs-male four-sector scatter of the AD case study.

A stage of its own, outside the omic workflow: the three sex models take 17 to 39 minutes each. The
agent (agent/langgraph_agent.py) calls main() on its session folder in a background thread once the
session's three AD cohorts are done, and its reporter interprets the figure. Run on its own, point it
at a finished agent session to extend that session.

1. Cohorts: for each AD cell type the agent runs (CASE_STUDY_COHORTS: microglial cell, astrocyte,
   glutamatergic neuron), the omic workflow with the agent's defaults, into
   <output_root>/omic_<slug>/ (the agent tool's folder names). A folder that already holds a
   finished discovery and replication analysis is reused. Each workflow result goes to
   <output_root>/omic_result_<slug>.json.
2. Whole-cohort inputs: the workflow's cohort folder holds the replication half's matrices at
   its top level and the discovery half's in discovery/. The sex model is fitted to both halves
   together, the metacells the discovery and replication analysis used, so the four files it
   reads are rebuilt for the whole cohort in <output_root>/sex_stratified/<slug>/inputs/.
3. Sex models: sex_stratified_de.R on the three whole-cohort inputs one after another, each on
   every CPU of the job (its duplicateCorrelation runs on forked workers, same result as serial),
   into <output_root>/sex_stratified/<slug>/. The sex figure is not filtered by replication.
4. Figure: plot_sex_stratified_scatter.py, one panel per cohort, into
   <output_root>/sex_stratified/foursector_scatter_AD.{png,pdf}. A gene is colored in a sex if
   FDR < 0.05 and |log2FC| >= LFC_THRESHOLD (0.15; the 2026-10-30 figure used 0.5). The axes are
   zoomed to the data (AXIS_LIMIT "auto"; the 2026-10-30 figure used +/-5).

Same code as tools/omic_tool_refactor/run_ad_sex_stratified.py (1fc39b2), with this header.

Run with R set up (scripts/r_env.sh), from any directory:
  scripts/r_env.sh <omnicellagent python> tools/omic_tools/run_ad_sex_stratified.py <output_root>
"""
import glob
import json
import os
import re
import subprocess
import sys

import pandas as pd

from omic_fetch_analysis_workflow import omic_fetch_analysis_workflow
from subprocess_r import run_r_script

DISEASE = "Alzheimer's disease"
ORGAN = "brain"
# (cell type, panel title) in panel order: the agent's AD case-study cell types
COHORTS = (
    ("microglial cell", "Microglia"),
    ("astrocyte", "Astrocyte"),
    ("glutamatergic neuron", "Glutamatergic Neuron"),
)
OUT_NAME = "foursector_scatter_AD"
# |log2FC| cutoff for coloring a gene in a sex. 0.5 (the 2026-10-30 figure) left 17, 7 and 4
# colored genes, because the per-sex fold changes on log2(CP10K + 1) are small.
LFC_THRESHOLD = 0.15
TITLE = ("Sex-Specific DEG Landscape in Alzheimer's Disease "
         f"(AD vs Control, joint model on both halves; FDR < 0.05, |log2FC| ≥ {LFC_THRESHOLD:g})")
# Both axes span -L..L. "auto": 1.2 x the largest |log2FC| in any panel (1.2 on 2026-11-02, since
# no gene exceeds 0.98); the 2026-10-30 figure used 5, which squeezed every gene near the origin.
AXIS_LIMIT = "auto"
# The full-gene models took 17, 27 and 39 minutes on 2026-11-02 (OmniCellTOSG). On the OCA release with
# both halves, glutamatergic neuron (4,000 metacells) took 3 h 15 min on 2026-11-19 (4 CPUs) after the
# former 2 h limit stopped it; almost all of it is duplicateCorrelation's per-gene mixed-model fits,
# which sex_stratified_de.R now spreads over the job's CPUs. The limit covers a job with few CPUs.
SEX_MODEL_TIMEOUT = 6 * 3600
HERE = os.path.dirname(os.path.abspath(__file__))
# Each half's files in a finished cohort folder: the discovery half's in discovery/, the
# replication half's at the top level
HALF_FOLDERS = {"discovery": "discovery", "replication": "."}
HALF_INPUTS = ("foranalysis_combined_normal_df_*.csv", "foranalysis_combined_disease_df_*.csv",
               "de_covariates_*.csv")


def slug(cell_type):
    """omic_analysis_tool's cohort folder name is omic_<slug>."""
    return re.sub(r"[^a-z0-9]+", "_", cell_type.split(";")[0].lower()).strip("_")


def find_one(folder, pattern):
    hits = glob.glob(os.path.join(glob.escape(folder), pattern))
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one {pattern} in {folder}, found {len(hits)}")
    return hits[0]


def is_finished(cohort_dir):
    """A cohort folder with both halves' inputs and the replication summary."""
    if not os.path.isfile(os.path.join(cohort_dir, "differential_expression", "discovery_replication_summary.json")):
        return False
    return all(len(glob.glob(os.path.join(glob.escape(os.path.join(cohort_dir, folder)), pattern))) == 1
               for folder in HALF_FOLDERS.values() for pattern in HALF_INPUTS)


def run_cohort(output_root, cell_type):
    """Return the cohort folder, running the omic workflow unless the folder is finished."""
    cohort_dir = os.path.join(output_root, f"omic_{slug(cell_type)}")
    if is_finished(cohort_dir):
        print(f"[Cohort] {cell_type}: reusing {cohort_dir}")
        return cohort_dir
    result = omic_fetch_analysis_workflow(disease=DISEASE, cell_type=cell_type, organ=ORGAN,
                                          session_dir=cohort_dir)
    with open(os.path.join(output_root, f"omic_result_{slug(cell_type)}.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1, default=str)
    print(f"[Cohort] {cell_type}: success={result.get('success')} num_samples={result.get('num_samples')}")
    if not is_finished(cohort_dir):
        raise RuntimeError(f"{cell_type}: the workflow wrote no discovery and replication analysis "
                           f"({result.get('message')})")
    return cohort_dir


def cohort_metadata(cohort_dir):
    """The workflow's selected metacells in its row order, with their half: selected_metacells.tsv
    (OCA release) or the loader's labels.csv (OmniCellTOSG)."""
    oca_table = os.path.join(cohort_dir, "selected_metacells.tsv")
    if os.path.isfile(oca_table):
        return pd.read_csv(oca_table, sep="\t", dtype=str, keep_default_na=False)
    return pd.read_csv(os.path.join(cohort_dir, "labels.csv"), dtype=str, keep_default_na=False)


def join_columns(paths, prefix, out_path):
    """Concatenate the sample columns of genes x samples CSVs (same genes, same order), renaming
    them <prefix>0.. in file order. Lines are joined as text, so no value is re-rounded."""
    handles = [open(path, encoding="utf-8") for path in paths]
    try:
        with open(out_path, "w", encoding="utf-8") as out:
            headers = [handle.readline().rstrip("\n").split(",") for handle in handles]
            n = sum(len(header) - 1 for header in headers)
            out.write(",".join(["Name"] + [f"{prefix}{i}" for i in range(n)]) + "\n")
            for lines in zip(*handles):
                parts = [line.rstrip("\n").split(",", 1) for line in lines]
                if len({gene for gene, _ in parts}) != 1:
                    raise ValueError(f"Gene rows differ between {paths}")
                out.write(parts[0][0] + "," + ",".join(values for _, values in parts) + "\n")
            if any(handle.readline() for handle in handles):
                raise ValueError(f"Files have different numbers of genes: {paths}")
    finally:
        for handle in handles:
            handle.close()
    return [len(header) - 1 for header in headers]


def whole_cohort_inputs(cohort_dir, inputs_dir):
    """The four files sex_stratified_de.R reads, for both halves together, in inputs_dir.

    Each half's matrix columns are its metadata rows of that group in the workflow's row order
    (omic_fetch_analysis_workflow splits X by group and half without reordering). Columns are
    renamed ds_sample_<i> / ns_sample_<i>, discovery half first; labels.csv lists the disease
    block, then the normal block, in that column order, as sex_stratified_de.R expects.
    """
    os.makedirs(inputs_dir, exist_ok=True)
    meta = cohort_metadata(cohort_dir)
    is_normal = meta["disease_BMG_name"].str.strip().str.lower().eq("normal")
    covariates, label_rows = [], []
    for group, prefix, kind, rows_of_group in (("disease", "ds_sample_", "disease", ~is_normal),
                                               ("normal", "ns_sample_", "normal", is_normal)):
        paths = [find_one(os.path.join(cohort_dir, folder), f"foranalysis_combined_{kind}_df_*.csv")
                 for folder in HALF_FOLDERS.values()]
        name = os.path.basename(paths[0]).replace(f"foranalysis_combined_{kind}_df_", "").removesuffix(".csv")
        widths = join_columns(paths, prefix, os.path.join(inputs_dir, os.path.basename(paths[0])))
        offset = 0
        for (half, folder), width in zip(HALF_FOLDERS.items(), widths):
            rows = meta.loc[rows_of_group & meta["analysis_half"].eq(half)]
            if len(rows) != width:
                raise ValueError(f"{half} {group}: {len(rows)} metadata rows for {width} matrix columns")
            # The half's own covariates name each column's study: check the row order against them
            half_cov = pd.read_csv(find_one(os.path.join(cohort_dir, folder), "de_covariates_*.csv"), dtype=str)
            studies = half_cov.set_index("sample")["dataset_id"].reindex([f"{prefix}{i}" for i in range(width)])
            if studies.tolist() != rows["dataset_id"].tolist():
                raise ValueError(f"{half} {group}: metadata rows do not follow the matrix columns")
            covariates.append(pd.DataFrame({"sample": [f"{prefix}{offset + i}" for i in range(width)],
                                            "dataset_id": rows["dataset_id"].tolist()}))
            label_rows.append(rows)
            offset += width
    # de_covariates lists normal samples first, as the workflow writes it
    pd.concat(covariates[2:] + covariates[:2], ignore_index=True).to_csv(
        os.path.join(inputs_dir, f"de_covariates_{name}.csv"), index=False)
    pd.concat(label_rows, ignore_index=True).to_csv(os.path.join(inputs_dir, "labels.csv"), index=False)
    return inputs_dir


def job_cores():
    """CPUs this job may use: the affinity mask a Slurm job sets (os.cpu_count() would count the
    whole machine)."""
    return len(os.sched_getaffinity(0))


SEX_MIN_DETECTION = "OCA_SEX_MIN_DETECTION"


def min_detection_setting():
    """The detection filter of the sex models as the text given to sex_stratified_de.R, or "" when the
    SEX_MIN_DETECTION variable is unset or 0 (no filter)."""
    value = os.getenv(SEX_MIN_DETECTION, "").strip()
    return value if value and float(value) > 0 else ""


def run_sex_models(input_dirs, out_dir, cores=None):
    """sex_stratified_de.R on each whole-cohort input folder in turn, each on all `cores` (default:
    job_cores()); an R failure raises. One model at a time on every CPU finishes sooner than the
    models side by side, where the largest cohort would keep a third of the CPUs busy alone."""
    script = os.path.join(HERE, "sex_stratified_de.R")
    cores = cores or job_cores()
    # Optional detection filter (off unless the variable is set): a fraction, see sex_stratified_de.R
    min_detection = min_detection_setting()
    for name, input_dir in input_dirs.items():
        print(f"[Sex model] {name}: {cores} cores" + (f", min_detection {min_detection}" if min_detection else ""))
        # One BLAS thread per R process: the model forks `cores` workers (duplicateCorrelation)
        arguments = [input_dir, os.path.join(out_dir, name), str(LFC_THRESHOLD), str(cores)]
        if min_detection:
            arguments.append(min_detection)
        run_r_script(script, arguments,
                     timeout=SEX_MODEL_TIMEOUT, env={"MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})


def draw_figure(out_dir):
    command = [sys.executable, os.path.join(HERE, "plot_sex_stratified_scatter.py")]
    for cell_type, label in COHORTS:
        command += ["--panel", f"{label}={os.path.join(out_dir, slug(cell_type))}"]
    command += ["--out-dir", out_dir, "--out-name", OUT_NAME, "--title", TITLE, "--disease-label", "AD",
                "--lfc-threshold", str(LFC_THRESHOLD), "--axis-limit", str(AXIS_LIMIT)]
    subprocess.run(command, check=True)
    return [os.path.join(out_dir, f"{OUT_NAME}.{extension}") for extension in ("png", "pdf")]


def main(output_root):
    output_root = os.path.abspath(output_root)
    os.makedirs(output_root, exist_ok=True)
    cohort_dirs = {slug(cell_type): run_cohort(output_root, cell_type) for cell_type, _ in COHORTS}
    out_dir = os.path.join(output_root, "sex_stratified")
    input_dirs = {name: whole_cohort_inputs(cohort_dir, os.path.join(out_dir, name, "inputs"))
                  for name, cohort_dir in cohort_dirs.items()}
    run_sex_models(input_dirs, out_dir)
    return draw_figure(out_dir)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: run_ad_sex_stratified.py <output_root>")
    for path in main(sys.argv[1]):
        print(f"Figure: {path}")
