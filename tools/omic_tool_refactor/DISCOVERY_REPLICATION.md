# Discovery and replication: how the DE genes are chosen

**The question:** is a gene that differs between AD and normal metacells in one set of people also different in another set of people? A gene is reported only if both sets agree.

The code is the agent's (`omic-discovery-replication`, commit `0ca1d45`). This folder runs it for the AD, PDAC and LUAD cohorts (`run_case_studies.py`; AD alone also with `run_ad_microglia.py` and `run_ad_sex_stratified.py`). The text says AD; for the tumors, read the disease instead. `EXTRACTION.md` lists what was trimmed.

## 1. Split the cohort into two halves that share no person

`donor_sampling.sample_discovery_replication` → `discovery_replication.assign_same_study`

- **Pool:** metacells of the cell type from the organ, labelled AD or normal, with a usable donor ID. A *person* is source + study + donor ID.
- **Usable study:** at least 10 metacells and 2 persons in *each* group (AD and normal). Studies that hold only one group, or too little, are left out (recorded as `studies_left_out`).
- **Two or more usable studies** (route `same_study_split_by_study`): the usable study with the most persons in its smaller group is the **discovery half**; every other usable study together is the **replication half**. Halves differ by study, so they also differ in lab, protocol and donors.
- **Exactly one usable study** (route `same_study_split_by_person`): its persons are divided between the halves, separately for AD and normal, balancing metacell counts (needs at least 4 persons per group).
- **No usable study:** no analysis, unless `borrow_controls` is set. The result says why (`message`).
- **Controls from other studies** (`borrow_controls`, PDAC and LUAD; route `controls_from_other_studies`, `discovery_replication.assign_across_studies`): used only when the rules above give no two halves.
  - Disease: split by study when two or more studies have at least 10 metacells and 2 persons, otherwise by person.
  - Controls: each study goes to one half, balancing metacells. Only controls with a recorded adult stage are used. Repeated copies of a donor are dropped, as are donors whose copies disagree on the disease.
  - The DE model has no `dataset` term, so study differences cannot be separated from disease effects. These results are exploratory.
- **Each group of each half:** at least 10 metacells and 2 persons, at most 1,000 metacells (one per donor first, then further rounds, seed 42).
- **Record:** `donor_sampling.json` (`design`: route, studies and counts per half), and the `analysis_half` column of `selected_metacells.tsv` (OCA release) or `labels.csv` (OmniCellTOSG).

## 2. Run the same DE in each half separately

`omic_analysis_components.omic_analysis_discovery_replication` → `run_casestudy.R --stage de`, once per half

- CP10K, then log2(CP10K + 1); genes without variance are not tested.
- limma `~ 0 + group + chrY_score + dataset` (the `dataset` term only when the half has more than one study), robust trended `eBayes`, Benjamini–Hochberg FDR.
- **Fold change:** the reported `log2_fold_change` is log2(mean AD / mean normal) on CP10K. limma's own estimate, the one its t and p test, is kept as `logFC_limma`. The two can disagree in sign for a few genes.

## 3. Keep the genes the replication half confirms

`discovery_replication.replicate`

1. **Discovery genes:** raw **p < 0.05** in the discovery half.
2. **Replicated genes:** a discovery gene that, in the replication half,
   - changes in the **same direction** (sign of limma's t), and
   - has raw **p < 0.05**.
3. A discovery gene the replication half could not test (no variance there) is not replicated.

This is the same set as taking each half's up and down lists at p < 0.05 and intersecting up with up and down with down (Bogomolov & Heller 2023, *Statistical Science* 38(4), §2: replicable when the larger of the two p-values is at most α and both effects point the same way). **No multiple-testing correction is applied across genes.** The FDR columns (`discovery_FDR`, `replication_FDR`) are kept for reference only. `opposite_direction_significant` in the summary counts discovery genes that reach p < 0.05 in the replication half in the opposite direction: genes without a real effect pass in either direction about equally often, so it is a rough yardstick for the replicated count.

Changed on 2026-11-19 from the earlier rule (discovery FDR < 0.05 over all tested genes, then replication FDR < 0.05 over the discovery genes only), following the teammate's branch `lyifei/dr-pvalue-overlap` (1f0a64f).

**Figure:** `discovery_replication_plot.py` draws `discovery_replication/discovery_vs_replication_log2fc.{png,pdf}`: each gene tested in both halves, limma's log2FC (`logFC_limma`) in the discovery half (x) against the replication half (y); grey other genes, light blue discovery genes that did not replicate, dark blue replicated. The title gives Pearson r over the discovery genes; `pearson_r_discovery_genes` and `pearson_r_all_genes` are in the summary. limma's estimate is used because the reported mean-ratio log2FC is infinite when one group mean is 0.

## 4. What lands in the cohort folder (what downstream reads)

| Where | What it holds |
|---|---|
| `differential_expression/significant_genes_by_fdr.csv`, `_by_fc`, `significant_upregulated_genes.csv`, `significant_downregulated_genes.csv` | **Replicated genes only**, same seven columns as before (`Name, log2_fold_change, effect_size, p_value, FDR, is_significant, abs_log2_fc`). Values are the replication half's; `FDR` is the replication FDR over the discovery genes, **for reference only** (it no longer selects genes); up/down follow limma's direction. Every list is ordered by the replication half's p-value and cut at 1,000 genes, including `significant_genes_by_fdr` (name kept for downstream readers); `_by_fc` is ordered by \|log2 fold change\|. |
| `differential_expression/discovery_replication_genes.csv` | Every discovery gene with both halves' fold change, p and FDR, `same_direction` and `replicated` |
| `differential_expression/discovery_replication_summary.json` | The counts: tested, discovery, same direction, opposite direction at p < 0.05, replicated (up/down); the two Pearson r of the figure |
| `discovery_replication/discovery_vs_replication_log2fc.{png,pdf}` | The discovery against replication fold-change figure |
| `discovery/` | The discovery half's DE inputs, `casestudy_R/` and genome-wide `differential_expression/` tables |
| `replication/differential_expression/` | The replication half's genome-wide tables |
| top-level `foranalysis_*.csv`, `de_covariates_*.csv`, `casestudy_R/` | The replication half's inputs and limma state. The volcano, PCA and correlation figures therefore show the **replication half**; the volcano's y axis and colours use the raw p-value (line at p = 0.05), and it labels only replicated genes on the curated AD list. |
| `enrichment_results/`, `plots/` | Enrichr and pathway plots of the replicated genes (all / up / down) |
| `omic_result.json` | `discovery_replication` (route, halves, counts, correlations, `figure`); `top_genes_by_fdr` = replicated genes ordered by replication p-value, each with `direction`, `discovery_log2_fold_change`, `discovery_p_value`, `discovery_FDR` |

**Changed for downstream readers:** the top-level `differential_expression/` no longer has `unpaired_differential_expression_results.csv` (the genome-wide table of all tested genes). A reader that needs it must take it from `replication/differential_expression/` or `discovery/differential_expression/`. Readers of the four `significant_*` files get the replicated genes in the old format.

## 5. Sex-stratified figure

`run_ad_sex_stratified.py` fits the sex × disease model to **both halves together** (the metacells the analysis used), rebuilt from the two halves' files into `sex_stratified/<cell type>/inputs/`. Its coloured genes (FDR < 0.05 and |log2FC| ≥ 0.15 in a sex) are **not** filtered by replication. The agent runs the same stage (`tools/omic_tools/run_ad_sex_stratified.py`, identical code) once its three AD cohorts are done.
