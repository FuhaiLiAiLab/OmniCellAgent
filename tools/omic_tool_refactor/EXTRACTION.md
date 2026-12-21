# How this folder was extracted from the agent

This file records how the mini pipeline was cut out of the agent's code, where it still differs from the agent, and how equality was verified. For how to run it and what it does, see `README.md`.

The source is the agent's omic pipeline on branch `omic-shared-controls` at commit `bb92fab`.

The check folder `webapp/sessions/AD_20261030_refactor_check/` exists only in the cluster checkout, because `webapp/sessions/` is gitignored. It holds the comparison scripts (`compare_outputs.py`, `check_trim.py`, `check_lines.py`), both runs' outputs and `COMPARISON.md`.

## PDAC and LUAD cohorts (2026-12-21)

The options these cohorts need are back, so the notes below that call them removed describe the folder before this date:
- **`discovery_replication.assign_across_studies`**, and in `donor_sampling.py` and the workflow `control_cell_type`, `disease_cell_label`, `keep_unknown_donor` and `borrow_controls`. The code is the agent's, in the port behind `docs/revision/case-study-revision` (`patches/02_borrowed_controls_port.diff`). The defaults leave the AD cohorts unchanged.
- **`run_sex_stratified.py`:** the agent's file (`8473a78`), with the sidecar path from `settings.py`.
- **`run_case_studies.py`:** new; runs the nine cohorts and the sex stages.
- **No OmniCellTOSG needed for the OCA release:** the agent reads cell-type names from the OmniCellTOSG v3 metadata and two constants from `CellTOSG_Loader`. Here they are in the code (`oca_metacell_loader.CELL_TYPE_NAMES`, `FIELD_ALIAS` and `LABEL_ZERO_LABELS` in the workflow). The names equal the agent's for every metacell of the 2026-11-11 release.
- **Not ported:** the agent's two optional gene filters (`OCA_HANDOVER_REQUIRE_DISEASE_COUNTS`, `OCA_SEX_MIN_DETECTION`), which are off by default. `cohort_diagnostics.py` still has no `keep_unknown_donor` option, so for PDAC its advisory donor check can count kept metacells without a donor ID as a failure.

Verification: for all nine cohorts the sampler selects the same metacells, in the same order and halves, as `docs/revision/case-study-revision`.

## Discovery and replication, OCA release default (2026-11-17)

Ported from the agent at `0ca1d45` (branch `omic-discovery-replication`, with `9345e57` before it), trimmed by the rule below:
- **`run_casestudy.R`:** the reported log2FC is log2(mean AD / mean normal), and limma's estimate is kept as `logFC_limma`. The volcano draws extreme fold changes at the axis edge. `--label-genes` no longer defaults to `ad_label_genes.tsv`: the Python passes the replicated genes on that list.
- **`discovery_replication.py`:** a copy of the agent's file, checked byte-identical before trimming. `assign_across_studies` was then removed; only borrowed controls use it.
- **`donor_sampling.py`:** `sample_discovery_replication` and `_persons` replace `sample_known_donor_cohort`, which the agent no longer calls for a disease run.
- **`omic_analysis_components.py`:** `_de_frames` and `omic_analysis_discovery_replication` replace `omic_analysis`.
- **`omic_fetch_analysis_workflow.py`:** one fetch function reads either source, as in the agent. It also gains the per-half split, the discovery statistics in `top_genes_by_fdr`, the `discovery_replication` record and the failure reason in `message`.
- **`oca_metacell_loader.py`:** the agent's version, which renames composite cell-type names by `CMT_id`, with paths from `settings.py`.
- **`settings.DATA_SOURCE`:** defaults to `oca`.

Discovery and replication is always on; the agent's `discovery_replication=False` path is not kept.

`run_ad_sex_stratified.py` is the mini's own addition. It rebuilds whole-cohort inputs from the two halves (see `README.md`).

Verification (check folder `webapp/sessions/AD_20261117_dr_refactor_check/`):
- **Sampling:** for the three AD cohorts on the OCA release, the mini's sampler selects the same metacells, in the same order and halves, as the agent's 2026-11-16 run. `donor_sampling.json` is equal.
- **End to end, OCA release:** the agent tool (Slurm 4573459) and the mini (Slurm 4573461) both ran all three AD cohorts. `compare_outputs.py` finds 250 of 250 files equal per cohort, and `compare_results.py` finds the result dicts equal.
- **End to end, OmniCellTOSG** (`OMIC_DATA_SOURCE=celltosg`; Slurm 4573460 vs 4573462): 251 of 251 files equal per cohort, and the result dicts are equal. This is the first end-to-end discovery and replication run on OmniCellTOSG.
- **Against the agent's 2026-11-16 OCA run:** 21 DE tables and R states differ in the last digits, at most about 3e-11 relative. The genes, replicated sets, summaries and figures are identical.
- **Sex stage:** the whole-cohort inputs were built for all six cohorts, and the microglia sex model finished on both sources. The astrocyte and neuron models were cancelled after an hour, so the figure was not drawn.

## Added after the extraction: sex-stratified figure (2026-11-02)

These files are not from bb92fab:
- **`sex_stratified_de.R` and `plot_sex_stratified_scatter.py`:** copies of the scripts of the same name in `tools/omic_tools/`.
  - Those scripts were written on 2026-10-30 in the `revision` working tree, untracked.
  - On 2026-10-30 they drew `AD_20261027_v3_omic_only/sex_stratified/foursector_scatter_AD.pdf` from the agent's three AD cohorts.
  - The copies differ from the originals only in two settings that can now be set:
    - the |log2FC| cutoff (0.5 there): the plot script's `--lfc-threshold` and the R script's optional third argument;
    - the axis range (±5 there): the plot script's `--axis-limit`, a number or `auto`.
  - The defaults are the originals' values, and at the defaults both copies give the originals' outputs. The PNG and category files were checked byte-identical.
- **`run_ad_sex_stratified.py`:** new.
  - It runs the workflow for the agent's three AD cell types, with the call `run_ad_microglia.py` makes.
  - It then runs the two scripts with the panel labels of the 2026-10-30 figure, a cutoff of 0.15 (0.25 until 2026-11-17), `auto` axes, and a title that states the cutoff.

`run_ad_microglia.py` and the files it writes are unchanged.

Verification: on 2026-11-02 the driver ran into an empty folder (Slurm 4312736). Compared with the 2026-10-30 figure folder:
- The sex-model tables and the PNG are byte-identical.
- The PDF differs only in `/CreationDate`, and `summary.json` only in `cohort_dir`.

Its three cohort folders also equal the earlier runs, file for file (234 files each): the agent's for microglia and the mini's for the other two.

Rerun with `e58bcc7` (Slurm 4314758), still at the 0.5 cutoff:
- The sex-model tables and the PNG are again byte-identical to 2026-10-30.
- The volcano change does not reach the sex figure.

## Changed after the extraction: volcano plot (`e58bcc7`, 2026-11-02)

Commit `e58bcc7` (wenyuli23) changed the plot stage of `run_casestudy.R` and added `ad_label_genes.tsv`:
- **Colours:** volcano significance is FDR < 0.05 alone. The |log2FC| ≥ 1 lines are gone, because no gene in this cohort reached them.
- **Labels:** paper-style labels, the 10 most significant genes per direction.
- **Label list:** a new `--label-genes` option limits the labels to a gene list. It defaults to `ad_label_genes.tsv`.

Until the merge below, this left 7 of the 234 files per cohort different from the agent's. This was checked on 2026-11-02 with `compare_outputs.py`, for all three AD cohorts, against the runs before `e58bcc7`. The 7 files:
- `DE_results_volcano.{png,pdf}` and `DE_results_figure_ABCD.{png,pdf}`;
- `DE_results_panel_A_labeled_genes.csv` (20 labelled genes, where it had none);
- `DE_results_panel_B_corrgram_genes.csv`, whose `status` and `is_significant` now follow FDR alone;
- `analysis_state.rds`: its config gains `label_genes`, and the DE results are identical.

## Merged back into `tools/omic_tools` (2026-11-05)

The volcano and the sex figure were then merged into the agent's `tools/omic_tools/`. Only these two features moved. The trimmed code did not, because it lacks options the agent needs, such as `label="gender"`, separate control cell types and borrowed controls.

- **Volcano:** `e58bcc7`'s plot code. The one deliberate difference is that `--label-genes` has no default there. That script also runs LUAD and PDAC, and a default would limit their labels to Alzheimer's genes. Instead, `omic_analysis_components.py` passes `ad_label_genes.tsv` only for an Alzheimer's disease vs normal run.
- **Sex figure:** `sex_stratified_de.R` and `plot_sex_stratified_scatter.py` are byte-identical copies, as is `ad_label_genes.tsv`. `run_ad_sex_stratified.py` differs only in its docstring. The agent does not call it.

A later change to these files must be made in both folders.

Verification:
- **End to end (Slurm 4380147):** the merged driver ran from an empty folder through the agent's workflow in 61 minutes. `compare_outputs.py` against the mini's output finds 710 of 716 files equal, including all figures. The other 6:
  - `analysis_state.rds` (3 files): `config$label_genes` is the list's path here and NULL in the agent, where only the plot stage receives the list. The stored `input_md5` names carry the output folder's path, and the hash values are equal. The DE results are identical.
  - `summary.json` (3 files): only `cohort_dir`.
- **Results:** the three workflow result files show no differences, leaving out timing and the output folder's path.
- **Other diseases:** the plot stage drew all nine case-study cohorts without an error. The three LUAD and three PDAC cohorts label 20 genes each without using the AD list.

The rest of this file describes the extraction at `de8e82b`.

## Trimming rule

- Every function the run calls is kept, with the statements that do the work, in the original order.
- Failure handling inside that code is kept: Enrichr, R and diagnostics errors, and the no-data result.
- Removed: functions never called; options this call never sets, with their parameters, the branches they select, and statements that only serve them; and the paths for a missing input or a missing session folder.
- Option values that reach an output file are kept as constants.
- Apart from that, executed lines change only for the adaptations listed below.

## Files and their origin

| File | From `tools/omic_tools/` (or `enrichment/`) at bb92fab | Change |
|---|---|---|
| `run_ad_microglia.py` | `agent/langgraph_agent.py:omic_analysis_tool` | the tool's call and result post-processing for this cohort |
| `settings.py` | `utils/path_config.py` lookups in `configs/paths.yaml` | the four paths the run reads |
| `omic_fetch_analysis_workflow.py` | same name | trimmed (1,550 → 839 lines) |
| `omic_analysis_components.py` | same name | trimmed (577 → 500) |
| `donor_sampling.py` | same name | trimmed (320 → 204) |
| `enrichr_client.py` | same name | `read_enrichment_results` removed |
| `cohort_diagnostics.py` | same name | `keep_unknown_donor` option removed |
| `celltosg_runtime_adapter.py` | same name | metadata argument required; HGNC path from settings |
| `query_value_lists.py` | same name | flat import; "no filter requested" branch removed |
| `r_plotting.py` | same name | flat import only |
| `subprocess_r.py`, `de_results_io.py` | same name | unchanged |
| `run_casestudy.R` | same name | trimmed (852 → 736); volcano redrawn in `e58bcc7` (772 lines) |
| `ad_label_genes.tsv` | new in `e58bcc7` | AD genes the volcano may label |
| `kegg_simple.R` | `enrichment/kegg_simple.R` | arguments required; legacy branch removed |

`cell_type_lookup.py` is not included. The tool runs it as a gate before the workflow. For today's v3 data, microglia passes the gate, which writes no files. See *Where the mini differs from the agent*.

## Adaptations (changes needed to run without the agent)

Original line numbers are at bb92fab, in `tools/omic_tools/` unless noted.
- **Paths:** `get_path(...)` from `utils/path_config.py` is replaced by constants in `settings.py`:
  - `omic_fetch_analysis_workflow.py:48-50`: the repository-root `sys.path` entry and `get_path` import;
  - `omic_fetch_analysis_workflow.py:53` (`external.omnicell_root`), `:411` (`external.omnicell_data_root`) and `:1190` (`enrichment.kegg_script`);
  - `omic_analysis_components.py:11-13`: `sys.path` entry and `get_path` import.
- **Unused module constants deleted:**
  - `omic_analysis_components.py:27` `BMG_DIR` and `:29` `OUTPUT_DIR` are gone, along with their fallbacks for a missing session folder.
  - On import, the original's `OUTPUT_DIR` lookup also created `<repo>/dataset_outputs` (`create=True`). The mini does not.
- **R script path:** `omic_analysis_components.py:32-36` `_analysis_r_script()` now returns this folder's `run_casestudy.R`. The reference run used `tools/omic_tools/run_casestudy.R` of the same worktree.
- **Imports:** package-relative and `tools.omic_tools.` imports are now flat imports of this folder's modules:
  - `omic_analysis_components.py:14-25`;
  - `r_plotting.py:7-10`;
  - `donor_sampling.py:8`;
  - `query_value_lists.py:8`.
- **HGNC table:** `celltosg_runtime_adapter.py:13-15` pointed at `reference/hgnc_protein_coding.tsv` next to the module; it now reads `settings.HGNC_REFERENCE`.
  - That path is the agent's copy, `tools/omic_tools/reference/hgnc_protein_coding.tsv`: 1.4 MB, git blob `fd6bd8d`, the same in bb92fab and in the current checkout.
  - It is read in place, not copied. To make this folder self-contained, copy the file to `reference/` here and point `HGNC_REFERENCE` at it.
- **Data root:** `configs/paths.yaml` is gitignored, so bb92fab does not fix the data root. The reference run set it to the v3 root, and so does `settings.OMNICELL_DATA_ROOT`.
  - The main checkout's `configs/paths.yaml` still names the older `OmniCellTOSG_dataset`.
- **Option values that reach output files are kept as constants**, so the files stay identical:
  - `donor_sampling.json`: `keep_unknown_donor`, `control_cell_type`, `disease_cell_label`, `shared_datasets_only`, `borrow_controls`, `across_datasets`;
  - the DE input: `"adjust_chrY": True`;
  - `analysis_state.rds`: `diagnostics_text`.

## Removed

A line trace of the reference run (`sys.settrace` over `tools/omic_tools/`) guided the removal. Run `check_lines.py` in the check folder to list every executed line of the original that the mini removes or changes. There are 175, and each falls into one of these groups:
- **Adaptations** (above).
- **Functions never called:** their `def` lines, and module constants, ran at import:
  - name suggestions and query-builder caching (`get_suggestions`, `_get_query_builder`);
  - `.npy` compression (`compress_*`);
  - `keep_genes_detected_in_each_group` and `CHRY_GENES` in the workflow (used only when borrowing controls);
  - `read_enrichment_results`;
  - the donor-sampling helpers for pooling across datasets, and `ADULT_STAGES`;
  - the workflow's command-line `__main__` block;
  - imports left unused (`zipfile`, `Path`, `get_close_matches`, `typing`).
- **Options this call never sets.** Their parameters are gone. Conditions that ran with the default outcome are gone (for example `if tissue:` and `if keep_unknown_donor:`), and so are statements that only fed removed code (for example `smallest` in `donor_sampling.py`, used only by `borrow_controls`). The options are:
  - `tissue`, `gender`, `suspension_type`, `control_cell_type` and `disease_cell_label` filters;
  - `keep_unknown_donor`, `shared_datasets_only=False` and `borrow_controls`, with its `sampling_record` and `control_note`;
  - `enable_differential_expression=False`, `enable_plotting=False`, `enrichment_databases` and `fast_mode`.
- **The `label` option:** other labels (`gender`, `cell_type`), label normalisation, and the label fallback.
- **Missing-input paths:**
  - empty query or empty input (`if not conditions`, `if not fetch_dict`);
  - no session folder;
  - no `gene_names` (the `bmg_to_gene_choice.csv` sidecar read);
  - no requested value in the query lists.
- **Prints of removed options:** `Tissue: None` and `Gender: None`. The agent's job log has these two lines; no output file does.
- **R (`run_casestudy.R`):**
  - `--stage all`, `PSEUDOBULK` and `run_optional_pseudobulk`;
  - `--diagnostics-file`;
  - the `log2_already` input scale;
  - input-CSV discovery and the default output folder;
  - the `COMPOSITE`, `WHICH_PC` and `PERMUTATIONS` environment overrides, now fixed at the values the agent uses (composite on, PC1, 999).
- **R (`kegg_simple.R`):** default paths when arguments are missing, and the legacy return for folders without `enrichment_status.json`. The Python writes both status files before it calls the script.

Kept although this run cannot reach them, because they are input checks or edge handling inside executed code:
- the soft-matching `similar_terms` loop (the loader gets no conditions after sampling);
- in R, the relative-path branch of `pick_csv` and the `chry = FALSE` design path.

## Where the mini differs from the agent

These are deliberate, in the approved design. They do not change today's outputs, but they would if the data or the run failed differently:
- **Cell-type gate.** If the data changed so that microglia fell below 10 disease and 10 normal metacells in shared studies, the outcomes would differ:
  - the agent would return `success: False`, `reason: "cell_type_below_minimum"` and `cell_type_options`;
  - the mini would run the sampler, which refuses, and return the generic "No samples matched" result.
- **Name suggestions.** When retrieval fails, the agent adds a `"suggestions"` key with similar database terms and prints "Generating suggestions". The mini returns the same dict without that key.
- **Label fallback.** If the disease label could not be encoded into two groups (for example a row-count mismatch between matrix and metadata), the outcomes would differ:
  - the agent would fall back to `gender` and run a female-vs-male DE;
  - the mini skips DE and returns `success: True` with no contrast.

## Behaviour carried over from the agent (not fixed here)

- **`control_source` is `None`** in the result. The agent fills it only when controls are borrowed from other studies. The tool's docstring promises `"shared_datasets"` for this case, but `donor_sampling.json` records it.
- **The PERMANOVA is unseeded** (`adonis2`, 999 permutations). Its p-value is at the floor (`p <= 0.001`) and has matched across runs, but a rerun could differ in principle.
- **Enrichr is a live web service.** Enrichment tables reflect Enrichr's libraries on the day of the run. Per-run IDs and timings differ every time: `userListId`, `shortId`, `run_id`, `started_at` and `elapsed_seconds`.

## Verification

On 2026-10-30, the mini run (Slurm 4247353, started from `/`) and the agent tool at bb92fab (Slurm 4246694) were compared:
- They wrote the same 234 files.
- 214 files are byte-identical.
- The other 20 differ only in:
  - PDF timestamps;
  - Enrichr run IDs, upload IDs, start times and request durations;
  - random HTML widget IDs;
  - absolute output paths.
- The returned dicts are equal apart from `timing` and paths.
- No module from the agent or `tools/omic_tools/` was loaded.

A failure-path run was also compared (Slurm 4247802), with the sampler forced to raise on both sides. Both return the same "No samples matched" dict and the same two query-list files. The agent's dict also has the `suggestions` key, which the mini removes by design.

Details: `webapp/sessions/AD_20261030_refactor_check/COMPARISON.md`.
