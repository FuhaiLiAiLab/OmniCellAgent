# OmniCell Omic Analysis Tools

This directory contains tools for analyzing single-cell omics data using the OmniCellTOSG dataset.

## Discovery and replication (the disease-vs-normal protocol)

Added 2026-11-16. A disease-vs-normal run (`label="disease"`) no longer reports the genes of one pooled comparison. It divides the cohort into two halves that share no person, runs limma in each, and reports only the genes the second half confirms. `discovery_replication=False` restores the single comparison.

**How the halves are formed** (`donor_sampling.sample_discovery_replication`, rules in `discovery_replication.py`). The first rule that works is used:

1. **Split by study.** A study is usable with at least 10 metacells and 2 persons in each group. With two or more usable studies, the one with the most persons in its smaller group is the discovery half; the other usable studies are the replication half.
2. **Split by person.** With one usable study, its persons are divided between the halves, balanced by metacells. This needs at least 4 persons per group.
3. **Controls from other studies** (only with `borrow_controls`, which the agent sets for the LUAD and PDAC case-study cohorts). Disease studies are split by study, or by person when there is one; control studies are balanced over the halves. Disease and study effects are confounded in each half.

Every group of each half needs at least 10 metacells and 2 persons, and is capped at `sample_size` metacells. A cohort that no rule can divide returns no analysis, with the reason in the message.

**Which genes are replicated** (`discovery_replication.replicate`):

- **Discovery genes:** raw p < 0.05 in the discovery half.
- **Replicated genes:** discovery genes with the same direction in the replication half and raw p < 0.05 there. The direction is the sign of limma's t statistic. No multiple-testing correction (since 2026-11-19; before, FDR < 0.05 in both steps). The FDR columns are kept for reference.
- **Figure:** `discovery_replication/discovery_vs_replication_log2fc.{png,pdf}` (`discovery_replication_plot.py`): each gene's limma log2FC in the discovery half against the replication half, replicated genes in dark blue, Pearson r over the discovery genes in the title.

**Files** (in the cohort's session folder):

- `differential_expression/discovery_replication_genes.csv`: one row per discovery gene with both halves' statistics.
- `differential_expression/discovery_replication_summary.json`: the gene counts.
- `differential_expression/significant_*.csv`: replicated genes only, with the replication half's fold change and p-value and the FDR over the discovery genes.
- `discovery/` and `replication/differential_expression/`: each half's own tables, FDR over all genes.
- `casestudy_R/` and the input matrices in the session folder: the replication half. The volcano and the other figures show that half; only replicated genes are labeled.
- `donor_sampling.json`: `design` records the rule used and each half's studies, metacells and persons.

Enrichment runs on the replicated up and down lists. The result dict's `discovery_replication` field carries the design and the counts to the agent.

**Not covered:** the AD sex-stratified stage does not start after discovery and replication runs. The reported fold change is a ratio of group means and can point the other way than limma's direction for a few replicated genes; `replicated_fold_change_sign_differs` counts them.

## Metacell source: the OCA MC2 release

Added 2026-11-16. When `configs/paths.yaml` sets `external.oca_release_root`, the tool reads its metacells from that release instead of OmniCellTOSG (`oca_metacell_loader.py`). Remove the key to read OmniCellTOSG.

- **Cell-type names:** the release names many cell-type IDs by a composite of source labels. The loader renames each `CMT_id` to its OmniCellTOSG name, so queries, the case-study cohorts and the lineage table keep one vocabulary. The release's own name stays in `CMT_name_release`.
- **Genes:** matched by gene symbol. A gene is kept when it is an approved protein-coding symbol in every selected file; a gene one study lacks is dropped, not stored as 0.
- **Extra files:** `selected_metacells.tsv` and `gene_axis.json`.
- **Limits:** `label="disease"` only; no closest-name suggestions; the release's `possible_duplicate_of` column is not used.

## Exact query value lists

Each session receives `available_diseases.txt` and `available_cell_types.txt`.
These are sorted, unique, nonempty values from the full dataset's
`disease_BMG_name` and `CMT_name` columns, respectively. Source spelling is
preserved. Each file starts with the requested value's match in that list:

```text
Matched disease in list: "Alzheimer's Disease"
```

The remaining lines contain one available value each. The header explicitly
reports `NONE` when the requested value is absent or no filter was requested.
Matching is exact and case-insensitive, as in the query path. A vocabulary match
does not guarantee that the combined query has eligible samples. Both lists
are written before sampling, including when retrieval finds no matching cohort.

## Disease/control sampling

The direct `omic_fetch_analysis_workflow.py` pipeline samples disease and normal
metacells independently from rows with usable donor IDs. It first applies the
disease, cell type, organ, tissue and optional sex/protocol query constraints,
excludes unknown donors, and removes repeated matrix pointers. Each group
contributes at most `--sample-size` metacells (default 1000), without replacement
and with random seed 42. Sampling takes one metacell per donor first, then fills
remaining slots in rounds across donors with unused rows. This maximizes donor
coverage to `min(sample limit, available donors)` and balances contributions
where donor pools permit. If fewer metacells than the limit are available, all
are retained. A group with zero eligible metacells stops retrieval; unknown
donors are not used as fallback.

For AD astrocytes in brain, the current dataset has 671 eligible disease rows
and 4,044 eligible controls. The default therefore returns 671 disease rows and
1,000 controls, covering all 54 AD and 244 control donor keys. Donor identity
uses `(source, dataset_id, donor_id)` so reused labels from different studies
are not merged. These keys do not establish whether the same biological donor
appears in multiple studies. Diagnostics use the same definition and also
report counts of the raw donor labels.

The previous age/sex balancing is bypassed, so groups may differ in size and
covariate composition. The existing cohort diagnostics still assess the cohort.
Maximizing donor coverage does not make the downstream metacell-level DE test
donor-aware; a donor-level pseudobulk or suitable mixed model is a separate step.

Metacell and available/selected donor counts are printed for both groups and
saved to `donor_sampling.json` in the
session directory. The loader receives only the selected metadata, ensuring
that saved labels and expression matrices refer to the same cohort. The shared
dataset remains unchanged. Other label tasks retain their existing sampling.

```bash
python tools/omic_tools/omic_fetch_analysis_workflow.py \
  --disease "Alzheimer's Disease" --organ brain --cell-type astrocyte \
  --sample-size 1000 --session-id alzheimer_known_donors
```

## Quick Start

### 1. Download the OmniCellTOSG Dataset

The dataset uses `.npy` format files that work with memory-efficient loading:

```bash
# Download to a specific directory (recommended)
cd /path/to/your/data/location
./tools/omic_tools/download_omnicell_dataset.sh /home/hao/BioProtocol/OmniCellTOSG/OmniCellTOSG_Dataset

# Or download to current directory
./tools/omic_tools/download_omnicell_dataset.sh ./OmniCellTOSG_Dataset
```

Requirements:
- `huggingface-cli` installed: `pip install huggingface_hub[cli]`
- Sufficient disk space (~500GB for full dataset)

### 2. Update Configuration

Edit `configs/paths.yaml` to point to your downloaded dataset:

```yaml
external:
  # Point to the directory containing cell_metadata_with_mappings.parquet
  omnicell_data_root: "/home/hao/BioProtocol/OmniCellTOSG/OmniCellTOSG_Dataset"
  
  # Point to the expression_matrix subdirectory
  expression_matrix_dir: "/home/hao/BioProtocol/OmniCellTOSG/OmniCellTOSG_Dataset/expression_matrix"
  
  # Point to BioMedGraphica data
  biomedgraphica_dir: "/home/hao/BioProtocol/OmniCellTOSG/OmniCellTOSG_Dataset/BioMedGraphica-Conn"
```

### 3. Run the Workflow

There is no microservice. The workflow runs in-process, either from the CLI or
by importing it. Matrices are still loaded on demand, so startup is cheap and
only the rows matching the query are read.

```bash
python tools/omic_tools/omic_fetch_analysis_workflow.py \
  --disease "Alzheimer's Disease" --organ brain --cell-type astrocyte \
  --sample-size 1000 --session-id alzheimer_demo
```

```python
from tools.omic_tools.omic_fetch_analysis_workflow import omic_fetch_analysis_workflow

result = omic_fetch_analysis_workflow(
    disease="pancreatic cancer", organ="pancreas", top_k=20,
)
if isinstance(result, dict):
    print(result["disease_name"], result["top_genes"])
else:
    print(f"Error: {result}")
```

Query parameters are passed directly. The earlier free-text entry point relied
on the NER tool, which has been removed; the LangGraph agent now does that
extraction with the LLM and calls this function with explicit arguments.

### 4. Check the Session Outputs

Each run writes `available_diseases.txt` and `available_cell_types.txt` so you
can confirm the requested values exist in the dataset vocabulary, plus
`donor_sampling.json` for the per-group metacell and donor counts. See the two
sections at the top of this file.

## Volcano plot

`run_casestudy.R` draws the volcano of every cohort, on its own and as panel A of
`DE_results_figure_ABCD`. A gene is colored if its raw p < 0.05 (the y axis is
-log10 P, since 2026-11-19; before, BH-adjusted P), and the sign of its
fold change sets the direction. There is no fold-change cutoff: the former
|log2FC| >= 1 cutoff, applied on the log2(CP10K + 1) scale, left the AD microglia
cohort with no colored gene.

The x axis, and the `logFC` column of `DE_results_table.csv` and
`log2_fold_change` of the DE tables, is log2(mean disease / mean normal): the
ratio of the two groups' mean linear CP10K, with no pseudocount and no covariate
adjustment. It is ±Inf when a gene's mean is 0 in one group; such genes stay in the
tables and the up/down counts. The axis range is set by the 10th most extreme
finite value on each side: genes beyond it, and the ±Inf genes, are drawn at that
edge as triangles, and the caption counts them (applied with at least 200 finite
genes). The tables keep the true value; the panel CSVs also give `logFC_plotted`. The test (t, P.Value, adj.P.Val) is unchanged: limma on log2(CP10K + 1)
with the chrY score and dataset as covariates. Its estimate, the adjusted
difference in mean log2(CP10K + 1), is the `logFC_limma` column. The two can
disagree in sign for a few genes (11 of 5,175 FDR < 0.05 genes in AD microglia,
e.g. USP9Y, where the unadjusted ratio reflects the cohort's sex imbalance).

Up to 20 genes are labeled, the 10 most significant per direction. If one
direction has fewer than 10, the other fills the free slots. Which genes can be
labeled depends on the run:

- **Alzheimer's disease vs normal:** only genes in `ad_label_genes.tsv`, which
  are listed by at least two of GWAS Catalog, KEGG hsa05010, DisGeNET and Jensen
  DISEASES (Enrichr libraries). The disease name is matched as in sampling, so
  "Alzheimer's Disease" and "Alzheimer disease" both count.
- **Every other run,** including other diseases and `label="gender"`: any
  colored gene.

To give another disease a list, add it to `VOLCANO_LABEL_GENES` in
`omic_analysis_components.py`.

Colored is not the same as reliably changed. The metacell FDR is not calibrated:
when AD and normal labels were shuffled among persons, each fold of AD microglia
still gave 1,469-6,502 genes at FDR < 0.05
(`webapp/sessions/AD_20261030_v3_study_split/`).

## Sex-stratified figure (AD)

`run_ad_sex_stratified.py` draws the female-vs-male scatter of the disease effect
for the three AD case-study cell types. The three sex models took 17, 27 and 39
minutes, so it is a stage of its own, outside the omic workflow. The agent
(`agent/langgraph_agent.py`) starts it in a background thread once a session's three
AD cohorts are done, while the other tasks run; the reporter waits for it, then
embeds the figure and interprets the numbers from `summary.json`, the category
table and the interaction table (without the donor fields). It can also be run
on its own:

```bash
scripts/r_env.sh <python> tools/omic_tools/run_ad_sex_stratified.py <output_root>
```

`<output_root>` can be a finished agent session: a cohort folder that already
holds the model's inputs is reused, and any other cohort runs through the workflow
first. Results go to `<output_root>/sex_stratified/`:

- `<cell type>/merged_de.csv`, `sex_disease_interaction.csv` and `summary.json`
  from `sex_stratified_de.R`, which fits one limma model per cohort:
  `~ 0 + group + dataset`, where group is status x sex, with donor as a random block;
- `<cell type>/merged_de_categories.csv` and `foursector_scatter_AD.{png,pdf}` from
  `plot_sex_stratified_scatter.py`.

A gene is colored in a sex if FDR < 0.05 and |log2FC| >= `LFC_THRESHOLD`. That
constant and the axis range, `AXIS_LIMIT`, are at the top of the driver.

"Female-specific" and "male-specific" are not tested sex differences. They mean
the gene passed both cutoffs in one sex and not in the other. The test of a sex
difference is `interaction_FDR` in `merged_de.csv`, and it has not been checked
against a null. `tools/omic_tool_refactor/README.md` gives the counts.

`disease_sex_de_analysis.py` and `plot_FC_4quadrant_scatter.py` are the older
per-cell version, which reads a separate data root. They are not used here.

## Architecture

### Memory-Efficient Design

The system uses **on-demand loading** instead of pre-loading all matrices:

1. **Query**: Take disease, cell type, organ and tissue as explicit arguments
2. **Metadata Query**: Find matching cells in metadata (~100MB)
3. **Donor-aware sampling**: Select known-donor disease and control metacells
4. **Matrix Loading**: Load ONLY expression data for matching cells using mmap
5. **Analysis**: Differential expression & enrichment

**Key insight**: You never need ALL 99 matrices (>1TB) loaded - only the tiny subset matching each specific query!

### Files

- `omic_fetch_analysis_workflow.py` - Entry point for the metacell-level workflow
- `omic_analysis_components.py` - Differential expression, volcano plots, enrichment
- `ad_label_genes.tsv` - Alzheimer's disease genes the AD volcano may label
- `run_ad_sex_stratified.py` - Stage for the AD sex-stratified figure (the agent runs it for the AD case study)
- `sex_stratified_de.R`, `plot_sex_stratified_scatter.py` - Its sex model and figure
- `donor_sampling.py` - Known-donor disease/control metacell selection
- `celltosg_runtime_adapter.py` - HGNC protein-coding selection and a writable CellTOSG root
- `query_value_lists.py` - Per-session disease and cell-type vocabularies
- `cohort_diagnostics.py` - Donor-key cohort checks written before DE
- `omic_fetch_tool.py` - Data fetching from metadata
- `subprocess_r.py` - R script execution for enrichment
- `reference/` - Bundled HGNC protein-coding gene table
- `tests/` - Focused tests for this workflow
- `pseudobulk_pipeline/` - Separate donor-level DESeq2 pipeline, see its own README
- `donor_sensitivity/` - Sensitivity audit of a finished pseudobulk run

### Data Loader

The system uses the **simple data loader** (`CellTOSG_Loader/data_loader.py`):
- Loads matrices with `np.load(mmap_mode="r")` - disk-backed, no RAM usage
- Only reads the specific rows needed for the query
- No pre-loading, no memory explosion

## Troubleshooting

### Memory Issues

If you experience memory issues:

1. **Lower the sample size**: `--sample-size` caps each group's metacells
   (default 1000), which bounds the loaded matrix.

2. **Verify dataset format**: Should have `.npy` files, not `.dat`+`.json`
   ```bash
   ls expression_matrix/ | head -5
   # Should show: *.npy files
   ```

3. **Monitor memory during query**:
   ```bash
   watch -n 1 'free -h'
   ```

### Dataset Format

The HuggingFace dataset uses `.npy` format which is optimal:
- ✅ `.npy` - NumPy native format, works with `np.load(mmap_mode="r")`
- ❌ `.dat`+`.json` - Custom format, requires special loader

If you have `.dat`+`.json` files, download the correct version from HuggingFace.

## Performance

Typical query performance:
- **Data fetch**: 2-10s (depends on query specificity)
- **Differential expression**: 5-30s (depends on sample size)
- **Enrichment analysis**: 5-15s (R KEGG analysis)
- **Total**: 15-60s per query

Memory usage stays under 10GB for most queries, even on 128GB systems.
