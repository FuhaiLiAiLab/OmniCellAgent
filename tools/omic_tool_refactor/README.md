# Run the three case studies (AD, PDAC, LUAD)

**1. Get the code**

```bash
git clone -b omic-dr-pvalue-figure https://github.com/FuhaiLiAiLab/OmniCellAgent.git
cd OmniCellAgent
```

**2. Set the data path:** the OCA metacell release, the folder that holds `OCA_METACELL_METADATA.csv.gz` and `groups/`

```bash
OCA_DATA=/path/to/oca_metacell_release
```

**3. Run a case study** (same terminal; any order)

Alzheimer's disease:

```bash
python tools/omic_tool_refactor/run_case_studies.py results --disease AD --oca-data "$OCA_DATA"
```

Pancreatic ductal adenocarcinoma:

```bash
python tools/omic_tool_refactor/run_case_studies.py results --disease PDAC --oca-data "$OCA_DATA"
```

Lung adenocarcinoma:

```bash
python tools/omic_tool_refactor/run_case_studies.py results --disease LUAD --oca-data "$OCA_DATA"
```

Setting up Python, R and their packages is up to you; the packages are listed under [Data and software it reads](#data-and-software-it-reads).

Results are in `results/AD`, `results/PDAC` and `results/LUAD`: differential expression, enrichment and figures for three cell types each, then the sex-stratified analysis. A wrong path stops the run at once with a message.

---

# Details

You do not need the rest of this file to run the case studies.

## On the lab's cluster

The data path is already the default (`settings.py`), so it can be left out. From the repository root, for one disease (change `AD` for the others):

```bash
srun -p general-cpu -A compute2-fuhai.li -c 32 --mem 128G -t 2:00:00 scripts/r_env.sh /storage3/fs1/fuhai.li/Active/di.huang/cache/miniconda/omnicellagent/bin/python tools/omic_tool_refactor/run_case_studies.py results --disease AD
```

`scripts/r_env.sh` loads R with the package library in `R_LIBS`; set `R_LIBS` to a library you can read. With 32 CPUs, PDAC and LUAD took 21 and 23 minutes on 2026-12-21.

## What it does

The folder runs OmniCellAgent's single-cell omic analysis for the case studies without the LLM agent: AD, PDAC and LUAD, three cell types each, compared with normal metacells of the OCA MC2 metacell release (OmniCellTOSG v3 on request, AD only). The step-by-step sections further down describe one cohort, AD microglia.

The run has five stages:
1. selects disease and normal metacells as a discovery half and a replication half;
2. normalises the expression;
3. runs limma differential expression (DE) in each half and keeps the genes the replication half confirms;
4. runs Enrichr pathway enrichment on those genes;
5. draws the case-study figures.

It writes the same files and returns the same result as the agent's workflow (branch `omic-discovery-replication`, `0ca1d45`) for the three AD case-study cohorts, on both data sources (verified 2026-11-17, see `EXTRACTION.md`).

## Discovery and replication

1. **Two halves, no shared person.** Studies with at least 10 metacells and 2 persons in both AD and normal are usable. With two or more, the one with the most persons is the **discovery** half and the rest form the **replication** half. With one, its persons are split between the halves. With none, nothing is run, unless controls may come from other studies (`borrow_controls`, set for PDAC and LUAD).
2. **Same DE in each half:** limma on log2(CP10K + 1), `~ group + chrY_score (+ dataset)`, BH FDR.
3. **Discovery genes:** raw p < 0.05 in the discovery half.
4. **Replicated genes:** discovery genes that, in the replication half, change in the same direction and have raw p < 0.05. No multiple-testing correction (since 2026-11-19; before, FDR < 0.05 in both steps).
5. **Output:** the top-level `differential_expression/significant_*.csv` files hold the replicated genes only, in the old seven-column format, with the replication half's statistics, ordered by p-value. Enrichment uses the same genes. Both halves' full tables are in `discovery/` and `replication/`. `differential_expression/discovery_replication_genes.csv` lists every discovery gene with both halves' statistics. The top-level figures show the replication half; the volcano uses raw p. `discovery_replication/discovery_vs_replication_log2fc.png` plots each gene's log2FC in the two halves.

The top-level `differential_expression/` no longer has `unpaired_differential_expression_results.csv`. Details and caveats: `DISCOVERY_REPLICATION.md`.

On the OCA release, with the raw p rule. Metacells are disease / control, after the cap of 1,000 per group and half:

| Cohort | Control cells | discovery half | replication half | discovery genes | replicated (up / down) |
|---|---|---|---|---|---|
| AD microglia | same cell type | 243 / 125 | 131 / 44 | 5,579 | 840 (397 / 443) |
| AD astrocyte | same cell type | 675 / 648 | 487 / 780 | 9,125 | 3,252 (1,380 / 1,872) |
| AD glutamatergic neuron | same cell type | 1,000 / 1,000 | 1,000 / 1,000 | 7,947 | 3,413 (2,004 / 1,409) |
| PDAC malignant epithelial cell | pancreatic ductal cell | 773 / 296 | 770 / 306 | 13,875 | 11,046 (4,638 / 6,408) |
| PDAC fibroblast | pancreatic stellate cell | 311 / 44 | 307 / 42 | 10,988 | 8,671 (3,609 / 5,062) |
| PDAC macrophage | same cell type | 55 / 13 | 55 / 79 | 6,953 | 3,961 (1,710 / 2,251) |
| LUAD malignant cell | pulmonary alveolar type 2 cell | 1,000 / 1,000 | 28 / 1,000 | 13,985 | 8,048 (6,491 / 1,557) |
| LUAD fibroblast | same cell type | 87 / 156 | 87 / 39 | 11,165 | 8,442 (2,295 / 6,147) |
| LUAD macrophage | same cell type | 1,000 / 837 | 153 / 406 | 13,848 | 5,897 (2,588 / 3,309) |

- **AD studies:** the discovery half is Rexach2024 for microglia and astrocytes, and GSE263468 for neurons. GSE263468 and CSF1R_RD_2024 come from one lab and share six donors, so the neuron halves are not fully person-disjoint.
- **PDAC and LUAD are exploratory.** Their controls come from other studies, so disease and study effects cannot be separated. Study differences replicate along with disease effects, which is one reason so many genes pass.
- **Direction:** up and down follow limma's test. The reported `log2_fold_change` (a ratio of group means) has the opposite sign for 47, 481 and 194 of the replicated genes in the three AD cohorts.

There are three entry points:
- **`run_case_studies.py`:** all nine cohorts and the sex-stratified stage of each disease. See *All nine cohorts*.
- **`run_ad_microglia.py`:** the microglia run described below. It is the agent tool's call.
- **`run_ad_sex_stratified.py`:** runs the three AD cohorts and draws the female-vs-male four-sector figure. See *Sex-stratified figure*.

## All nine cohorts

The commands are at the top of this file. General form: `run_case_studies.py <output_root> [--disease AD PDAC LUAD] [--no-sex] [--oca-data DIR]`.

- **`--disease`:** one or more; without it, all three run one after another.
- **`--no-sex`:** skips the sex-stratified stage, the slowest part.
- **`--oca-data`:** defaults to `settings.py`. The run stops before any analysis if the path is wrong or `Rscript` is not found.

- **Output:** `<output_root>/<AD|PDAC|LUAD>/`, each with `omic_<cell type>/` folders as described under *Output folder*, `omic_result_<cell type>.json`, and `sex_stratified/`.
- **Running in parallel:** the diseases do not depend on each other. On the cluster, submit one job per disease with `--disease`, all with the same `<output_root>`.
- **Restarting:** a cohort whose `omic_result_*.json` says `success` is reused. The reuse does not check which code or data produced it; use a new folder after changing either.
- **Exit code:** 1 if a cohort or a sex stage failed, with their names.
- **Cohort options:** `OPTIONS` in the script, the same values as `CASE_STUDY_COHORTS` in `agent/langgraph_agent.py`. Change both together.
- **Sex stage** (`run_sex_stratified.py`): the model of *Sex-stratified figure*, for each disease. The release records no sex for the 18 PDAC donors of GSE202051; `tools/omic_tools/GSE202051_sex_sidecar.csv` supplies it.
- **Not included:** the KEGG bubble and cell-count figures by sex in `docs/revision/case-study-revision`, and that folder's file names and layout.

## Start: AD microglia only

```bash
OCA=$(git rev-parse --show-toplevel)   # run this inside the checkout you want to use
PY=/storage3/fs1/fuhai.li/Active/di.huang/cache/miniconda/omnicellagent/bin/python

$OCA/scripts/r_env.sh $PY $OCA/tools/omic_tool_refactor/run_ad_microglia.py <output_root>
```

- **`scripts/r_env.sh`** loads R (module `r/4.5.2`, library in `R_LIBS`), checks the R packages, then runs the command.
- **Working directory:** the command works from any directory.
- **`<output_root>`:** use a new, empty folder. It is created if missing. In a folder used before, Enrichr moves the previous results into `history/` subfolders.
- **Exit code:** 0 if the run succeeds, 1 if it fails. Either way it prints `success=... num_samples=...`.
- **Resources:** about 7 minutes on 8 CPUs. The verified jobs requested 64 GB; Slurm's sampled peak was about 4 GB. On the cluster:

  ```bash
  srun -p general-cpu -A compute2-fuhai.li -c 8 --mem 64G \
      $OCA/scripts/r_env.sh $PY $OCA/tools/omic_tool_refactor/run_ad_microglia.py <output_root>
  ```

From Python, with this folder on `sys.path` and R on `PATH` (for example, Python started through `scripts/r_env.sh`):

```python
import run_ad_microglia
result = run_ad_microglia.main("/absolute/output_root")  # the result dict; omic_result.json is written only by the command line
```

## Metacell source: the OCA MC2 release (default) or OmniCellTOSG v3

By default the cohort comes from the OCA metacell release (`settings.OCA_RELEASE_ROOT`), as in the agent, whose `configs/paths.yaml` sets `external.oca_release_root`. To read OmniCellTOSG v3 instead, set `OMIC_DATA_SOURCE=celltosg`:

```bash
OMIC_DATA_SOURCE=celltosg $OCA/scripts/r_env.sh $PY $OCA/tools/omic_tool_refactor/run_ad_microglia.py <output_root>
```

- **What is shared:** the query (disease, cell type, organ), the discovery/replication sampling, the label encoding and every later stage. The release keeps the OmniCellTOSG metadata column names, so `donor_sampling.py` reads it unchanged.
- **What differs:** `oca_metacell_loader.py` reads the counts from the release's `metacell_counts.h5ad` files. `CellTOSG_Loader` is not used for this source.
- **Cell-type names:** the release names some cell types by a composite of source labels. Each is renamed to the OmniCellTOSG v3 name of its `CMT_id`, and the original is kept in `CMT_name_release`. The name is the first source label, except for the 29 IDs listed in `oca_metacell_loader.CELL_TYPE_NAMES`; with a newer release, check that list.
- **Genes:** matched by gene symbol. A gene is kept when it is an approved protein-coding symbol in every selected file. A gene that one study lacks is dropped, not stored as 0.
- **Extra files:** `selected_metacells.tsv` (with the `analysis_half` of each metacell) and `gene_axis.json` (genes per study and genes kept). The OmniCellTOSG source writes `labels.csv`, `expression_gene.csv` and `bmg_to_gene_choice.csv` instead.
- **Not handled:** the release's `possible_duplicate_of` column is not used. GSE147528 is stored twice, and both copies can enter a cohort.

## Input

### What you give it

| Input | Where | Value |
|---|---|---|
| output folder | command-line argument | any path |
| disease | `run_ad_microglia.py` `DISEASE` | `"Alzheimer's disease"` |
| cell type | `run_ad_microglia.py` `CELL_TYPE` | `"microglial cell"` |
| organ | `run_ad_microglia.py` `ORGAN` | `"brain"` |
| comparison | `omic_fetch_analysis_workflow.py` | disease vs normal (label `"disease"`) |

The three names are matched against the OmniCellTOSG vocabulary:
- **Disease names:** both v3 spellings, "Alzheimer's Disease" and "Alzheimer disease", count as one disease. The match ignores letter case, surrounding spaces and a possessive "'s".
- **Cell-type and organ names:** the match is exact apart from letter case.

The workflow also takes the options the PDAC and LUAD cohorts need (`run_case_studies.OPTIONS`): `control_cell_type`, `disease_cell_label`, `keep_unknown_donor` and `borrow_controls`. The pipeline is meant only for the nine case-study cohorts; `EXTRACTION.md` says what has been verified for each.

### Data and software it reads

The case studies need one dataset, the OCA metacell release (`--oca-data`, or `OCA_RELEASE_ROOT` in `settings.py`). They read `OCA_METACELL_METADATA.csv.gz` (one row per metacell) and `groups/<study>/<group>/metacell_counts.h5ad` (counts) from it.

Only for the optional `OMIC_DATA_SOURCE=celltosg`, set in `settings.py`:

| Setting | Default path | What is read |
|---|---|---|
| `OMNICELL_ROOT` | `/storage3/fs1/fuhai.li/Active/di.huang/Research/LLM/OmniCellTOSG` | the `CellTOSG_Loader` package (checkout at `5abaf2e` for the verified run) |
| `OMNICELL_DATA_ROOT` | `/storage3/fs1/fuhai.li/Active/Shared/dataset/OmniCellTOSG_dataset_v3` | `cell_metadata_with_mappings.parquet` (one row per metacell), `bmg_gene_index.csv` (gene → matrix column), `expression_matrix/` (counts). Read only: a temporary folder links these files. |

Files in this repository:

| Setting | Path | What is read |
|---|---|---|
| `HGNC_REFERENCE` | `tools/omic_tools/reference/hgnc_protein_coding.tsv` | HGNC approved protein-coding symbols, which define the gene axis |
| `PDAC_SEX_SIDECAR` | `tools/omic_tools/GSE202051_sex_sidecar.csv` | sex of the 18 PDAC donors of GSE202051 |
| `KEGG_SCRIPT` | `kegg_simple.R` in this folder | the enrichment plot script |

`run_casestudy.R` also reads `ad_label_genes.tsv` from its own folder: the genes the volcano plot may label. It lists 375 Alzheimer's disease genes that at least two of GWAS Catalog 2023, KEGG hsa05010, DisGeNET and Jensen DISEASES name (Enrichr libraries, retrieved 2026-11-02).

It also needs:
- **Python:** pandas, numpy, requests, matplotlib and anndata (also pyarrow and scanpy for `OMIC_DATA_SOURCE=celltosg`). The versions used are in `tools/omic_tools/requirements.txt`.
- **R:**
  - `run_casestudy.R` uses limma, statmod, data.table, ggplot2, ggrepel, patchwork, RColorBrewer, corrgram, vegan, multcompView, ggpubr, ragg, withr, ggplotify and jsonlite. AnnotationDbi and org.Hs.eg.db are optional; they fill the gene full names.
  - `kegg_simple.R` uses dplyr, stringr, forcats, plotly and htmlwidgets.
- **Network:** the Enrichr web service (`https://maayanlab.cloud/Enrichr`).

### Fixed analysis settings

| Setting | Value | Set in |
|---|---|---|
| metacells per group and half (cap) | 1,000 | `donor_sampling.DEFAULT_SAMPLE_SIZE` |
| minimum per group and half | 10 metacells, 2 persons | `donor_sampling.MIN_METACELLS_PER_GROUP`, `discovery_replication.MIN_PERSONS_PER_GROUP` |
| sampling seed | 42 | `omic_fetch_analysis_workflow.py` |
| normalisation | counts per 10,000 (CP10K) per metacell; DE uses log2(CP10K + 1) | workflow, `run_casestudy.R` |
| DE significance | each half's own tables: Benjamini–Hochberg FDR < 0.05; replicated genes: raw p < 0.05 in both halves, same direction (see `DISCOVERY_REPLICATION.md`) | `omic_analysis_components.py` → `run_casestudy.R` |
| genes per significant-gene table | at most 1,000, ordered by the replication half's p-value | same |
| figure thresholds | raw p < 0.05, no fold-change cutoff (volcano y axis and colours); 10 labels per direction from `ad_label_genes.tsv` (volcano); top 100 genes (PCA); top 20 (correlation plot); 999 permutations (PERMANOVA) | `run_casestudy.R` |
| Enrichr | 14 libraries; 50 best terms saved per library; 60 s per request | `omic_analysis_components.py`, `enrichr_client.py` |
| R time limit | 3,600 s per call | workflow |

## Pipeline

```
run_ad_microglia.py ── disease, cell type, organ
  │
  ▼  omic_fetch_analysis_workflow.py
1 Select the cohort      donor_sampling.py, discovery_replication.py   discovery + replication halves
2 Load expression        oca_metacell_loader (or CellTOSG_Loader)       raw counts, HGNC protein-coding genes
3 Normalise, QC          CP10K; 20 most abundant genes
4 Differential expr.     run_casestudy.R --stage de per half; discovery_replication.replicate
5 Enrichment             enrichr_client.py → Enrichr: replicated all / up / down gene lists
6 Case-study figures     run_casestudy.R --stage plots (replication half)
7 Pathway plots          kegg_simple.R × 3 (all / up / down)
  │
  ▼
result dict ── omic_result.json
```

The step details and numbers below are from the verified run on 2026-10-30: OmniCellTOSG v3, one whole cohort, before discovery and replication. Steps 1, 4 and 5 now work per half as in *Discovery and replication*, and the counts there replace those below.

**1. Select the cohort** (`omic_fetch_with_new_loader`, `donor_sampling.sample_known_donor_cohort`)
- **Vocabularies:** reads the metadata of all metacells and writes every disease and cell-type name, with the matched name on line one, to `available_diseases.txt` (146 names) and `available_cell_types.txt` (757).
- **Candidates:** takes the microglia metacells from brain with an AD or normal label, and drops metacells without a usable donor ID.
- **Shared studies:** keeps only studies (`dataset_id`) that contribute both AD and normal metacells; there are 10. A study that holds one group only would carry its study effect into that group alone.
- **Minimum and cap:** stops if either group has fewer than 10 metacells. Otherwise each group is capped at 1,000 metacells: one per donor first, then further rounds, with seed 42.
- **This run:**
  - AD: 1,000 of 1,189 eligible metacells, from 110 donor IDs;
  - normal: all 649 metacells, from 85 donor IDs.
- **Record:** `donor_sampling.json`.

**2. Load expression** (`celltosg_runtime_adapter.writable_celltosg_root`, `CellTOSGDataLoader`)
- **Temporary data folder:** holds the selected metadata and a gene index restricted to HGNC approved protein-coding symbols.
- **Loader:** OmniCellTOSG's loader reads the raw count rows of the 1,649 metacells for 19,109 genes. It writes `expression_gene.csv` (counts), `labels.csv` (metadata per metacell) and `bmg_to_gene_choice.csv` (which matrix column each gene uses).
- **Labels:** normal = 0, Alzheimer's disease = 1.

**3. Normalise and QC**
- **Normalisation:** scales each metacell to 10,000 counts (CP10K), without a log.
- **Abundance check:** writes the 20 genes with the highest mean CP10K to `top_genes_by_expression.csv`. This checks that the intended cell type was retrieved; it is not a disease signal.

**4. Differential expression** (`select_contrast`, `cohort_diagnostics.py`, `omic_analysis_components.py`, `run_casestudy.R --stage de`)
- **Contrast:** normal (649) vs Alzheimer's disease (1,000).
- **Cohort diagnostics:**
  - six checks: protocol balance, dataset overlap, donor usability, donor count, donor dominance and sequencing-depth ratio;
  - written to `cohort_diagnostics.json` and `differential_expression/COHORT_DIAGNOSTICS.txt`; this run's verdict is OK;
  - advisory only: they never stop the run.
- **Inputs to R:** the two matrices (genes × metacells) go to `foranalysis_combined_{normal,disease}_df_*.csv`, and each metacell's study to `de_covariates_*.csv`.
- **In R:**
  - Expression is transformed to log2(CP10K + 1).
  - Genes without variance are removed, leaving 18,241 tested genes.
  - The limma model is `~ 0 + group + chrY_score + dataset`. `chrY_score` is the mean log2 expression of seven Y-chromosome genes and adjusts for each metacell's male RNA share. `dataset` adjusts for study and is dropped if it is confounded with group.
  - The model is fitted with robust, trended `eBayes`.
- **Result:** 5,175 genes at FDR < 0.05.
- **Output:**
  - `differential_expression/`: the full table (`unpaired_differential_expression_results.csv`, with log2 fold change, Cohen's d as `effect_size`, p-value and FDR) and four significant-gene tables (by FDR, by fold change, up, down), each with at most 1,000 genes;
  - `casestudy_R/DE_results_table.csv`: limma's own table;
  - `casestudy_R/analysis_state.rds`: the saved R state used by step 6.

**5. Enrichment** (`perform_enrichment_analysis`, `enrichr_client.fetch_enrichment`)
- **Gene lists:** three, all at FDR < 0.05 with no fold-change cutoff:
  - all: the 1,000 genes with the lowest FDR;
  - up: up to 1,000 up-regulated genes, by p-value;
  - down: up to 1,000 down-regulated genes, by p-value.
- **Libraries:** each list goes to Enrichr against 14 libraries: GO Biological Process, Molecular Function and Cellular Component (2021), KEGG 2021 Human, Reactome 2022, WikiPathways 2019 Human, MSigDB Hallmark 2020, DisGeNET, OMIM Disease, OMIM Expanded, Human Phenotype Ontology, Jensen DISEASES, and GTEx tissue expression up and down.
- **Output:** `enrichment_results/Alzheimer's_disease_{all,up,down}_regulated/`, each with:
  - one `<library>_results.csv` per library (the 50 terms with the lowest adjusted p);
  - the raw Enrichr responses (`all_enrichment_results.json`, `raw/`);
  - `gene_list.txt`, `summary.txt` and `enrichment_status.json`.

  `enrichment_results/enrichment_status.json` records the three groups.

**6. Case-study figures** (`r_plotting.render_analysis_plots`, `run_casestudy.R --stage plots`)

R reloads `analysis_state.rds`, checks that it matches the input matrices (MD5), and draws into `casestudy_R/`:
- **PCA and PERMANOVA:** PCA of the 100 genes with the lowest FDR, and a PERMANOVA on Bray–Curtis distances with 999 permutations. This run: R² = 0.087, p ≤ 0.001.
- **Volcano plot:** `DE_results_volcano.{png,pdf}`.
  - It colours genes with FDR < 0.05 by the sign of log2FC, with no fold-change cutoff, and draws the FDR = 0.05 line.
  - It labels up to 20 genes from `ad_label_genes.tsv`: the 10 most significant up and the 10 most significant down. Another list can be passed with `--label-genes`.
- **Correlation plot:** the 20 genes with the lowest FDR (`DE_results_corrgram_genes`).
- **PC1 violin plot:** by group, with a Wilcoxon test (`DE_results_violin_PC1_2groups.pdf`).
- **PCA panel:** with Tukey letters (`DE_results_PCA_panel`).
- **Composite figure A–D:** `DE_results_figure_ABCD`.
- **Gene lists:** the genes behind panels A and B (`DE_results_panel_{A,B}_*.csv`), plus `plot_manifest.json`.

**7. Pathway plots** (`r_plotting.render_enrichment_plots`, `kegg_simple.R`)

For each gene list it draws, as PNG and interactive HTML:
- a KEGG dot plot of the 20 best KEGG terms;
- a combined bar plot of the 5 best terms each from GO BP, CC, MF, KEGG and DisGeNET.

Output goes to `plots/` (all), `plots/up/`, `plots/down/` and `plots/plot_manifest.json`.

**8. Result** (`run_ad_microglia.main`)

The workflow's result dict, post-processed as the agent tool does, is saved by the command line to `omic_result.json`. Main fields:
- **Run:** `success`, `num_samples` (1,649 metacells), `num_features` (19,109 genes), `contrast` (groups and counts).
- **Findings:** `top_genes_by_fdr` (20 genes with log2FC, FDR, p, effect size) and `enrichment_top_terms` (up and down: at most 5 terms with adjusted p < 0.05 from KEGG, Reactome, GO BP and MSigDB Hallmark).
- **QC:** `qc_highest_mean_expression_genes` (the cell-identity check from step 3).
- **Status:** per step (`de_success`, `enrichment_status`, `de_plots_status`, `enrichment_plot_status`, ...).
- **Files:** `analysis_paths` and `plots_for_report` (figure paths), plus `timing`.

## Output folder

```
<output_root>/
├── omic_result.json                         result dict (step 8)
└── omic_microglial_cell/
    ├── available_diseases.txt, available_cell_types.txt   vocabularies (1)
    ├── donor_sampling.json                  cohort selection and halves (1)
    ├── selected_metacells.tsv, gene_axis.json   OCA loader output (2); OmniCellTOSG:
    │                                        expression_gene.csv, labels.csv, bmg_to_gene_choice.csv
    ├── top_genes_by_expression.csv          abundance check (3)
    ├── cohort_diagnostics.json              cohort checks (4)
    ├── foranalysis_combined_*_df_*.csv, de_covariates_*.csv   replication-half DE inputs (4)
    ├── differential_expression/             replicated genes: significant_*.csv,
    │                                        discovery_replication_genes.csv, _summary.json (4)
    ├── discovery/                           discovery half: DE inputs, casestudy_R/, differential_expression/
    ├── replication/differential_expression/ replication half: genome-wide DE tables
    ├── enrichment_results/                  Enrichr results per replicated gene list (5)
    ├── casestudy_R/                         replication half: figures, analysis_state.rds (4, 6)
    ├── plots/                               KEGG and pathway plots (7)
    └── volcano_plots/                       empty; kept from the agent's folder layout
```

`run_ad_sex_stratified.py` writes the same kind of cohort folder for each cell type: `omic_microglial_cell/`, `omic_astrocyte/` and `omic_glutamatergic_neuron/`. It also writes `omic_result_<cell type>.json` for each cohort it runs, and:

```
<output_root>/sex_stratified/
├── foursector_scatter_AD.png, .pdf          the figure
└── <cell type>/                             merged_de.csv, merged_de_categories.csv,
                                             sex_disease_interaction.csv, summary.json
```

The microglia session folder holds 234 files, about 710 MB:
- the two DE input matrices, about 400 MB;
- `expression_gene.csv`, 130 MB.

## Sex-stratified figure (three AD cohorts)

```bash
$OCA/scripts/r_env.sh $PY $OCA/tools/omic_tool_refactor/run_ad_sex_stratified.py <output_root>
```

This draws `foursector_scatter_AD.{png,pdf}`: for each cohort, the AD-vs-control log2 fold change in females (x) against males (y).
- It is the figure first drawn on 2026-10-30 in `AD_20261027_v3_omic_only/sex_stratified/`, with two changes:
  - the colouring cutoff is |log2FC| ≥ 0.15 instead of 0.5 (0.25 until 2026-11-17), and the title states it;
  - the axes are zoomed to the data, ±1.2 on this data, instead of ±5.
- Both are set in `run_ad_sex_stratified.py`, by `LFC_THRESHOLD` and `AXIS_LIMIT`.

1. **Cohorts:** the workflow above runs for "microglial cell", "astrocyte" and "glutamatergic neuron", the agent's AD cell types, into `omic_<cell type>/`.
   - The call is the one `run_ad_microglia.py` makes. On the 2026-11-02 data: 1,649, 2,000 and 1,599 metacells.
   - A cohort folder with a finished discovery and replication analysis is reused, so a `run_ad_microglia.py` output root can be extended without re-running microglia.
   - A reused folder is not checked for which code or data produced it.
2. **Whole-cohort inputs (since 2026-11-17):** the sex model uses **both halves together**, the metacells the discovery and replication analysis used. Its colours are not filtered by replication.
   - The four input files are rebuilt for each cohort in `sex_stratified/<cell type>/inputs/`.
   - The matrix columns are joined as text, so no value changes.
   - Each column's study is checked against the half's `de_covariates_*.csv`.
   - The agent has no sex stage after a discovery and replication run.
   - On the OCA release, the microglia model ran on all 543 metacells (17,002 genes). That cohort has only 7 normal female donors.
3. **Sex models:** `sex_stratified_de.R` on each cohort, all three at once. It reads four files: the two DE input matrices, `de_covariates_*.csv` (the study) and `labels.csv` (sex and donor).
   - **Join:** `labels.csv` is joined to the matrix columns by position (disease block, then normal block). The join is checked against each metacell's disease status and study.
   - **Data:** the same log2(CP10K + 1) values and gene filter as the main DE. Metacells without a female or male label are dropped: 4, 15 and 0 in the three cohorts.
   - **Model:** one limma model, `~ 0 + group + dataset` with group = status × sex. The donor (`source|dataset_id|donor_id`) is a random block (`duplicateCorrelation`; within-donor correlation 0.16, 0.23 and 0.19). The fit uses robust, trended `eBayes`.
   - **Contrasts:** the disease effect in each sex (the figure's axes), the sex effect within each status, and the sex × disease interaction.
   - **Output:**
     - `sex_stratified/<cell type>/merged_de.csv`, the figure's input;
     - `sex_disease_interaction.csv`, every contrast, ordered by interaction p;
     - `summary.json`, counts at the figure's cutoffs.
   - **Cutoff argument:** the driver passes the cutoff as the R script's optional third argument (default 0.5).
4. **Figure:** `plot_sex_stratified_scatter.py` draws one panel per cohort.
   - **Colouring:** a gene is coloured if, in a sex, FDR < 0.05 and |log2FC| ≥ 0.15.
     - The driver passes the cutoff with `--lfc-threshold`; the script's default is 0.5.
     - Categories: female-specific, male-specific, both up, both down, discordant.
   - **Axes:** `--axis-limit auto` sets both axes to ±1.2 × the largest |log2FC| in any panel, rounded up to 0.1. All panels share one scale.
     - On this data the result is ±1.2. The largest |log2FC| is 0.98 (PTPRG, microglia), so no gene falls outside.
     - The script's default is the original ±5.
   - **Labels:** up to 10 genes per panel. Label offsets and spacing scale with the axes.
   - **Output:** `sex_stratified/foursector_scatter_AD.{png,pdf}`, plus `merged_de_categories.csv` per cohort.

The runtime, verification and reading notes below are from the OmniCellTOSG whole-cohort version (2026-11-02). With discovery and replication on the OCA release, the three cohorts took about 19 minutes (2026-11-17). The astrocyte and neuron sex models were stopped after about an hour, unfinished, so the figure has not been drawn on this version yet.

**Runtime:** about an hour from an empty output root (58 minutes on 2026-11-02, 8 CPUs, 64 GB requested, peak about 6 GB):
- the three cohorts run one after another, about 18 minutes;
- the sex models then take as long as the slowest, about 40 minutes, almost all of it `duplicateCorrelation` on about 18,500 genes;
- the figure takes seconds.

**Verified 2026-11-02** with the cutoff at 0.5, as in 2026-10-30. A single run of this command went into an empty folder and was compared with the 2026-10-30 outputs in `AD_20261027_v3_omic_only`:
- For each cohort, the four sex-model inputs are byte-identical.
- So are `merged_de.csv`, `sex_disease_interaction.csv`, `merged_de_categories.csv` and the PNG.
- `summary.json` differs only in `cohort_dir`, and the PDF only in its creation date.
- See `COMPARISON.md` in the check folder.

A second run, after the volcano change of `e58bcc7` and still at the 0.5 cutoff, gave the same result.

A third run, at 0.25, reused that run's cohort folders and took 40 minutes. It left `merged_de.csv` and `sex_disease_interaction.csv` unchanged. The categories, the `summary.json` counts and the figure change, as intended.

**Reading it:**
- **Coloured genes:** 222, 112 and 157 in microglia, astrocytes and glutamatergic neurons at |log2FC| ≥ 0.25. At 0.5 there were only 17, 7 and 4.
  - Each sex has 764–1,953 genes at FDR < 0.05, but their median |log2FC| is about 0.1. Most fall inside the band.
- **"Female-specific" and "male-specific" are not tested sex differences.** They mean the gene passed both cutoffs in one sex and not in the other. Lowering the cutoff makes this weaker:
  - Of the 199, 101 and 150 one-sex genes, 161, 91 and 130 change in the same direction in the other sex.
  - Only 88, 32 and 11 have a sex × disease interaction at FDR < 0.05.
  - The excess of female-specific genes in glutamatergic neurons (114 female vs 36 male) may partly reflect the small female control group: 10 donors, against 25 male. Noisier estimates push more significant genes past a fold-change cutoff.
- **Do not cite the interaction counts in `summary.json` and `sex_disease_interaction.csv` yet.**
  - Y-chromosome genes come out as significant sex × disease interactions (FDR < 0.05) in every cohort: RPS4Y1 in microglia; UTY, DDX3Y, USP9Y and NLGN4Y in astrocytes; DDX3Y in glutamatergic neurons. That points to leftover study × sex × status confounding.
  - No donor-level sex-label permutation has been run to show the counts exceed chance.

## Reading the results

- **Samples are metacells,** about 200 cells of one cell type from one source file, not donors.
  - The 1,649 metacells carry 195 donor IDs: 110 AD and 85 normal.
  - Some studies record a sample rather than a person as the donor, so there are fewer persons.
  - limma treats metacells as independent, so its FDR overstates the evidence.
  - In a 2026-10-30 check on this cohort, AD and normal labels were shuffled among persons within each study. Each fold still gave 1,469–6,502 genes at FDR < 0.05 (`webapp/sessions/AD_20261030_v3_study_split/STUDY_SPLIT_SUMMARY.md` in the cluster checkout; `webapp/sessions/` is not in git).
  - The leading genes and the MHC signal did replicate across disjoint study sets.
- **No gene reaches |log2FC| ≥ 1** on the log2(CP10K + 1) scale. The 5,175 FDR < 0.05 genes all have smaller fold changes.
  - With the former |log2FC| ≥ 1 cutoff, the volcano coloured and labelled no genes. That is why `e58bcc7` colours by FDR alone.
  - The volcano's colours therefore mark statistical significance, not large effects.
- **Enrichr is a live service.** Its libraries can change between runs.

## Files in this folder

| File | Role |
|---|---|
| `run_case_studies.py` | entry point for the nine cohorts and their sex stages |
| `run_sex_stratified.py` | the sex stage of one finished disease folder (AD, PDAC or LUAD) |
| `tests/` | tests of the halves and the borrowed controls; run them in a pytest process of their own |
| `run_ad_microglia.py` | entry point: the AD microglia arguments, the call, result post-processing |
| `settings.py` | data, code and reference paths; `DATA_SOURCE` (`oca` default, `celltosg`) |
| `omic_fetch_analysis_workflow.py` | steps 1–8 in order |
| `donor_sampling.py` | cohort selection as two halves (step 1) |
| `discovery_replication.py` | the halves rule and the replication test (steps 1, 4) |
| `oca_metacell_loader.py` | OCA release metadata and counts (steps 1–2) |
| `DISCOVERY_REPLICATION.md` | how the discovery and replication halves and genes are formed |
| `query_value_lists.py` | vocabulary files (step 1) |
| `celltosg_runtime_adapter.py` | temporary data folder and HGNC gene filter (step 2) |
| `cohort_diagnostics.py` | cohort checks (step 4) |
| `omic_analysis_components.py` | DE input export and R call, Enrichr calls, enrichment summary (steps 4–5) |
| `de_results_io.py` | typed reading of the DE tables |
| `enrichr_client.py` | Enrichr requests, response checks, status files (step 5) |
| `r_plotting.py` | R plot calls and plot manifests (steps 6–7) |
| `subprocess_r.py` | runs `Rscript` |
| `run_casestudy.R` | limma DE (`--stage de`) and case-study figures (`--stage plots`) |
| `kegg_simple.R` | pathway plots |
| `ad_label_genes.tsv` | AD genes the volcano plot may label |
| `run_ad_sex_stratified.py` | entry point for the three AD cohorts and the sex-stratified figure |
| `sex_stratified_de.R` | sex × disease limma model for one cohort folder |
| `plot_sex_stratified_scatter.py` | the four-sector figure, one panel per cohort |
| `EXTRACTION.md` | how this folder was cut from the agent's code, where it differs, and how equality was verified |
