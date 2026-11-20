# Discovery and replication: how the DE genes are chosen

**The question:** is a gene that differs between AD and normal metacells in one set of people also different in another set of people? A gene is reported only if both sets agree.

The code is the agent's (`omic-discovery-replication`, commit `0ca1d45`). This folder runs it for the AD cohorts (`run_ad_microglia.py`, `run_ad_sex_stratified.py`); `EXTRACTION.md` lists what was trimmed.

## 1. Split the cohort into two halves that share no person

`donor_sampling.sample_discovery_replication` → `discovery_replication.assign_same_study`

- **Pool:** metacells of the cell type from the organ, labelled AD or normal, with a usable donor ID. A *person* is source + study + donor ID.
- **Usable study:** at least 10 metacells and 2 persons in *each* group (AD and normal). Studies that hold only one group, or too little, are left out (recorded as `studies_left_out`).
- **Two or more usable studies** (route `same_study_split_by_study`): the usable study with the most persons in its smaller group is the **discovery half**; every other usable study together is the **replication half**. Halves differ by study, so they also differ in lab, protocol and donors.
- **Exactly one usable study** (route `same_study_split_by_person`): its persons are divided between the halves, separately for AD and normal, balancing metacell counts (needs at least 4 persons per group).
- **No usable study:** no analysis. The result says why (`message`).
- **Each group of each half:** at least 10 metacells and 2 persons, at most 1,000 metacells (one per donor first, then further rounds, seed 42).
- **Record:** `donor_sampling.json` (`design`: route, studies and counts per half), and the `analysis_half` column of `selected_metacells.tsv` (OCA release) or `labels.csv` (OmniCellTOSG).

## 2. Run the same DE in each half separately

`omic_analysis_components.omic_analysis_discovery_replication` → `run_casestudy.R --stage de`, once per half

- CP10K, then log2(CP10K + 1); genes without variance are not tested.
- limma `~ 0 + group + chrY_score + dataset` (the `dataset` term only when the half has more than one study), robust trended `eBayes`, Benjamini–Hochberg FDR.
- **Fold change:** the reported `log2_fold_change` is log2(mean AD / mean normal) on CP10K. limma's own estimate, the one its t and p test, is kept as `logFC_limma`. The two can disagree in sign for a few genes.

## 3. Keep the genes the replication half confirms

`discovery_replication.replicate`

1. **Discovery genes:** FDR < 0.05 in the discovery half (FDR over all tested genes).
2. **Replicated genes:** a discovery gene that, in the replication half,
   - changes in the **same direction** (sign of limma's t), and
   - has **FDR < 0.05**, with the FDR computed **over the discovery genes only**, not over the whole genome.
3. A discovery gene the replication half could not test (no variance there) is not replicated.

So the result is not "the overlap of two genome-wide gene lists". The second half only has to confirm the first half's genes, which is why its FDR counts only those tests. This is the usual two-stage design.

## 4. What lands in the cohort folder (what downstream reads)

| Where | What it holds |
|---|---|
| `differential_expression/significant_genes_by_fdr.csv`, `_by_fc`, `significant_upregulated_genes.csv`, `significant_downregulated_genes.csv` | **Replicated genes only**, same seven columns as before (`Name, log2_fold_change, effect_size, p_value, FDR, is_significant, abs_log2_fc`). Values are the replication half's; `FDR` is the replication FDR over the discovery genes; up/down follow limma's direction. |
| `differential_expression/discovery_replication_genes.csv` | Every discovery gene with both halves' fold change, p and FDR, `same_direction` and `replicated` |
| `differential_expression/discovery_replication_summary.json` | The counts: tested, discovery, same direction, replicated (up/down) |
| `discovery/` | The discovery half's DE inputs, `casestudy_R/` and genome-wide `differential_expression/` tables |
| `replication/differential_expression/` | The replication half's genome-wide tables |
| top-level `foranalysis_*.csv`, `de_covariates_*.csv`, `casestudy_R/` | The replication half's inputs and limma state. The volcano, PCA and correlation figures therefore show the **replication half**; the volcano labels only replicated genes on the curated AD list. |
| `enrichment_results/`, `plots/` | Enrichr and pathway plots of the replicated genes (all / up / down) |
| `omic_result.json` | `discovery_replication` (route, halves, counts); `top_genes_by_fdr` = replicated genes, each with `direction`, `discovery_log2_fold_change`, `discovery_FDR` |

**Changed for downstream readers:** the top-level `differential_expression/` no longer has `unpaired_differential_expression_results.csv` (the genome-wide table of all tested genes). A reader that needs it must take it from `replication/differential_expression/` or `discovery/differential_expression/`. Readers of the four `significant_*` files get the replicated genes in the old format.

## 5. Sex-stratified figure

`run_ad_sex_stratified.py` fits the sex × disease model to **both halves together** (the metacells the analysis used), rebuilt from the two halves' files into `sex_stratified/<cell type>/inputs/`. Its coloured genes are **not** filtered by replication. The agent has no sex stage after a discovery and replication run; this is the mini's own step.
