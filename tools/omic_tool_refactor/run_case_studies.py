"""The nine case-study cohorts (AD, PDAC and LUAD, three cell types each) without the agent.

For each disease, into <output_root>/<AD|PDAC|LUAD>/:
1. omic_<cell type>/: the omic workflow for each cell type, with the query and options the agent
   uses (CASE_STUDY_COHORTS in agent/langgraph_agent.py), and omic_result_<cell type>.json. A cohort
   whose result file says success is reused, so an interrupted run can be started again.
2. sex_stratified/: the sex models of the three cohorts and the four-sector figure
   (run_sex_stratified.py), unless --no-sex.

Run with Python and R set up, from any directory:
  python tools/omic_tool_refactor/run_case_studies.py <output_root> [--oca-data DIR] \
      [--disease AD PDAC LUAD] [--no-sex]
--oca-data is the OCA metacell release (default: settings.py). It is checked before anything runs.
"""
import argparse
import json
import os
import shutil
import sys

import run_sex_stratified as sex
import settings
from omic_fetch_analysis_workflow import omic_fetch_analysis_workflow

ORGANS = {"AD": "brain", "PDAC": "pancreas", "LUAD": "lung"}
# Workflow options beyond disease, cell type and organ. No study holds enough tumor and normal
# metacells of these cell types for two halves, so the controls come from other studies. Malignant
# cells and PDAC fibroblasts have no normal cells of the same name; a normal cell type stands in.
OPTIONS = {
    ("PDAC", "epithelial cell"): {"disease_cell_label": "Malignant epithelial cell",
                                  "control_cell_type": "pancreatic ductal cell",
                                  "keep_unknown_donor": True, "borrow_controls": True},
    ("PDAC", "fibroblast"): {"control_cell_type": "pancreatic stellate cell",
                             "keep_unknown_donor": True, "borrow_controls": True},
    ("PDAC", "macrophage"): {"keep_unknown_donor": True, "borrow_controls": True},
    ("LUAD", "malignant cell"): {"control_cell_type": "pulmonary alveolar type 2 cell", "borrow_controls": True},
    ("LUAD", "fibroblast of lung"): {"borrow_controls": True},
    ("LUAD", "macrophage"): {"borrow_controls": True},
}


def missing_requirements():
    """What a run needs and cannot find, one message each."""
    problems = []
    for entry in ("OCA_METACELL_METADATA.csv.gz", "groups"):
        if not os.path.exists(os.path.join(settings.OCA_RELEASE_ROOT, entry)):
            problems.append(f"--oca-data: {settings.OCA_RELEASE_ROOT} is not the OCA metacell release "
                            f"(no {entry} in it)")
    if shutil.which("Rscript") is None:
        problems.append("Rscript is not on PATH: set up R first")
    return problems


def run_cohort(disease_dir, stage, cell_type):
    """Run one cohort, or reuse it when an earlier run succeeded. Returns whether it succeeded."""
    name = sex.ad.slug(cell_type)
    cohort_dir = os.path.join(disease_dir, f"omic_{name}")
    result_file = os.path.join(disease_dir, f"omic_result_{name}.json")
    if os.path.isfile(result_file) and sex.is_finished(cohort_dir, stage):
        with open(result_file, encoding="utf-8") as handle:
            if json.load(handle).get("success"):
                print(f"[Cohort] {stage.label} {cell_type}: reusing {cohort_dir}", flush=True)
                return True
    result = omic_fetch_analysis_workflow(disease=stage.disease, cell_type=cell_type, organ=ORGANS[stage.label],
                                          session_dir=cohort_dir, **OPTIONS.get((stage.label, cell_type), {}))
    with open(result_file, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1, default=str)
    counts = result.get("discovery_replication") or {}
    print(f"[Cohort] {stage.label} {cell_type}: success={result.get('success')} "
          f"discovery={counts.get('discovery_genes')} replicated={counts.get('replicated_genes')} "
          f"enrichment={result.get('enrichment_status')}", flush=True)
    return bool(result.get("success"))


def main(output_root, diseases, with_sex=True):
    """Run the cohorts of `diseases` and their sex stages. Returns the names of what failed."""
    stages = {stage.label: stage for stage in sex.STAGES}
    failed = []
    for label in diseases:
        stage = stages[label]
        disease_dir = os.path.join(os.path.abspath(output_root), label)
        os.makedirs(disease_dir, exist_ok=True)
        failed += [f"{label} {cell_type}" for cell_type, _ in stage.cohorts
                   if not run_cohort(disease_dir, stage, cell_type)]
        # The sex models read the expression matrices only, so a failed enrichment does not stop them
        if with_sex and all(sex.is_finished(os.path.join(disease_dir, f"omic_{sex.ad.slug(cell_type)}"), stage)
                            for cell_type, _ in stage.cohorts):
            for path in sex.main(disease_dir, stage):
                print(f"Figure: {path}", flush=True)
        elif with_sex:
            failed.append(f"{label} sex stage")
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the case-study cohorts without the agent.")
    parser.add_argument("output_root", help="folder for the results; one subfolder per disease")
    parser.add_argument("--disease", nargs="+", choices=list(ORGANS), default=list(ORGANS),
                        help="diseases to run (default: all three)")
    parser.add_argument("--no-sex", action="store_true", help="skip the sex-stratified stage")
    parser.add_argument("--oca-data", metavar="DIR", default=settings.OCA_RELEASE_ROOT,
                        help="OCA metacell release: the folder that holds OCA_METACELL_METADATA.csv.gz "
                             "and groups/ (default: %(default)s)")
    args = parser.parse_args()
    # The workflow reads the path from settings when it loads a cohort
    settings.OCA_RELEASE_ROOT = os.path.abspath(os.path.expanduser(args.oca_data))
    settings.DATA_SOURCE = "oca"
    problems = missing_requirements()
    if problems:
        parser.error("cannot start:\n  " + "\n  ".join(problems))
    failures = main(args.output_root, args.disease, with_sex=not args.no_sex)
    if failures:
        sys.exit("Failed: " + ", ".join(failures))
