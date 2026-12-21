import os
import gc
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

import json

from subprocess_r import run_r_script
from de_results_io import DE_RESULT_DTYPES, read_de_results
from discovery_replication import HALVES, replicate
from discovery_replication_plot import agreement, plot_discovery_vs_replication
from r_plotting import render_analysis_plots
from enrichr_client import (EnrichrError, fetch_enrichment,
                            write_status, record_enrichment_failure, archive_enrichment_plots)


def _analysis_r_script():
    return str(Path(__file__).with_name("run_casestudy.R"))


# Curated Alzheimer's disease genes the volcano may label (the agent uses this list for an AD
# comparison only; this folder runs AD only)
AD_LABEL_GENES = Path(__file__).with_name("ad_label_genes.tsv")


def create_directories_parallel(directories):
    """Create output directories without spawning processes for filesystem I/O."""
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def _resolve_gene_names(gene_names, n_features: int) -> list:
    """Resolve gene symbols for the expression feature axis.

    The loader returns a DataFrame whose columns are HGNC symbols, so the caller
    passes them in.
    """
    names = list(gene_names)
    if len(names) != n_features:
        raise ValueError(
            f"gene_names has {len(names)} entries but the matrix has "
            f"{n_features} features."
        )
    return names


def _de_frames(data_dict, gene_names):
    """The genes x samples frames R reads, and the dataset covariate table (or None).

    Return (disease frame, normal frame, covariates): each frame has a leading "Name" column
    and one column per metacell; covariates names the source dataset of each sample column,
    for the dataset term of the limma model.
    """
    combined_normal_matrix = data_dict.get("normal_omic_feature", None)
    combined_disease_matrix = data_dict.get("disease_omic_feature", None)
    print(f"Input matrices - Disease: {combined_disease_matrix.shape}, Normal: {combined_normal_matrix.shape}")

    # Fill NaN values with 0
    combined_disease_matrix = np.nan_to_num(combined_disease_matrix, nan=0.0)
    combined_normal_matrix = np.nan_to_num(combined_normal_matrix, nan=0.0)

    # The workflow supplies an HGNC protein-coding mapping to CellTOSG, which
    # selects one representative column per retained symbol. With the bundled
    # reference and current BMG mapping this is 19,109 genes; use the supplied
    # names rather than assuming a fixed width or rebuilding the entity axis.
    gene_names = _resolve_gene_names(gene_names, combined_disease_matrix.shape[1])
    combined_disease_df = pd.DataFrame(
        combined_disease_matrix.T,
        columns=[f'ds_sample_{i}' for i in range(combined_disease_matrix.shape[0])],
    )
    combined_disease_df.insert(0, 'Name', gene_names)
    combined_normal_df = pd.DataFrame(
        combined_normal_matrix.T,
        columns=[f'ns_sample_{i}' for i in range(combined_normal_matrix.shape[0])],
    )
    combined_normal_df.insert(0, 'Name', gene_names)
    del combined_disease_matrix, combined_normal_matrix
    gc.collect()
    print(f"Disease DataFrame shape after aggregation: {combined_disease_df.shape}")
    print(f"Normal DataFrame shape after aggregation: {combined_normal_df.shape}")

    covariates = None
    normal_ids = data_dict.get("normal_dataset_id")
    disease_ids = data_dict.get("disease_dataset_id")
    if normal_ids is not None and disease_ids is not None:
        covariates = pd.DataFrame({
            "sample": combined_normal_df.columns[1:].tolist() + combined_disease_df.columns[1:].tolist(),
            "dataset_id": list(normal_ids) + list(disease_ids),
        })
    return combined_disease_df, combined_normal_df, covariates


def _half_study_label(data_dict, max_studies=3):
    """The studies of one half, for the discovery vs replication figure's axes ("" if unknown)."""
    studies = sorted({str(s) for key in ("disease_dataset_id", "normal_dataset_id")
                      for s in (data_dict.get(key) if data_dict.get(key) is not None else [])})
    if not studies:
        return ""
    # Study names stay whole; long IDs (CELLxGENE UUIDs) are cut to their first 8 characters
    shown = [s if len(s) <= 26 else s[:8] + "…" for s in studies[:max_studies]]
    return ", ".join(shown) + (f" +{len(studies) - max_studies}" if len(studies) > max_studies else "")


def omic_analysis_discovery_replication(disease_name: str, half_data: dict, session_dir: str,
                                        gene_names: list = None, diagnostics_text: str = "", *,
                                        ref_label="Healthy", alt_label="Diseased", input_scale="linear_cp10k",
                                        r_timeout=3600, enrichment_timeout=60, de_fdr=0.05,
                                        replication_p=0.05, sig_top_n=1000) -> dict:
    """Differential expression under the discovery and replication protocol.

    half_data maps "discovery" and "replication" to a data_dict (the two groups' matrices,
    their source datasets and the chrY flag). limma runs once per half, and only the genes
    the replication half confirms (discovery_replication.replicate: P.Value < replication_p
    in both halves, same direction) reach the significant-gene files, the enrichment and the
    volcano labels. Files, under session_dir:

    - discovery/: the discovery half's input matrices, casestudy_R/ and differential_expression/.
    - replication/differential_expression/: the replication half's five tables, FDR over all genes.
    - the session folder itself: the replication half's input matrices and casestudy_R/ (its
      limma state and the figures, which therefore show the replication half).
    - differential_expression/: discovery_replication_genes.csv (one row per discovery gene,
      both halves' statistics), discovery_replication_summary.json, and the four significant_*
      files holding replicated genes only: the replication half's fold change, effect size
      and p-value, with FDR over the discovery genes for reference. Every list is ordered by
      the replication half's p-value (significant_genes_by_fdr keeps its name for downstream
      readers), except significant_genes_by_fc.
    - discovery_replication/discovery_vs_replication_log2fc.{png,pdf}: each gene's fold change
      in the two halves (discovery_replication_plot); its correlations are in the summary.

    Returns the output folders, the stage statuses, "discovery_replication", the gene counts,
    and "discovery_replication_figure", the PNG path (None if drawing failed).
    """
    base_dir = Path(session_dir).resolve()
    de_output_dir = base_dir / "differential_expression"
    volcano_dir = base_dir / "volcano_plots"
    enrich_output_dir = base_dir / "enrichment_results"
    plot_enrich_dir = enrich_output_dir / "enrichment_plots"
    create_directories_parallel([str(de_output_dir), str(volcano_dir), str(enrich_output_dir), str(plot_enrich_dir)])
    if diagnostics_text:
        (de_output_dir / "COHORT_DIAGNOSTICS.txt").write_text(diagnostics_text + "\n", encoding="utf-8")

    native = {}
    for half in HALVES:
        data_dict = half_data[half]
        # The replication half's matrices and limma state sit in the session folder, where the
        # plot stage and the report look for them
        half_base = base_dir if half == "replication" else base_dir / half
        disease_df, normal_df, covariates = _de_frames(data_dict, gene_names)
        print(f"[DE] {half} half: {disease_df.shape[1] - 1:,} {alt_label} vs {normal_df.shape[1] - 1:,} {ref_label} metacells")
        perform_unpaired_differential_expression(
            disease_df=disease_df, normal_df=normal_df, p_value_threshold=de_fdr, sig_top_n=sig_top_n,
            disease=disease_name, de_output_dir=base_dir / half / "differential_expression",
            session_dir=half_base, covariates=covariates,
            chry_covariate=data_dict.get("adjust_chrY", False), ref_label=ref_label, alt_label=alt_label,
            input_scale=input_scale, r_timeout=r_timeout)
        native[half] = pd.read_csv(half_base / "casestudy_R" / "DE_results_table.csv")
        del disease_df, normal_df
        gc.collect()

    table, summary = replicate(native["discovery"], native["replication"], alpha=replication_p)
    table.to_csv(de_output_dir / "discovery_replication_genes.csv", index=False)
    # Discovery against replication fold changes, the figure of the protocol
    points, agreement_stats = agreement(native["discovery"], native["replication"], table)
    summary.update(agreement_stats)
    discovery_replication_figure = None
    try:
        half_labels = {half: _half_study_label(half_data[half]) for half in HALVES}
        discovery_replication_figure = plot_discovery_vs_replication(
            points, agreement_stats, str(base_dir / "discovery_replication" / "discovery_vs_replication_log2fc"),
            alpha=replication_p, labels=half_labels)[0]
    except Exception as error:
        print(f"[DE plots] Discovery vs replication figure failed: {type(error).__name__}: {error}")
    # The replicated genes in the seven-column contract: the replication half's statistics,
    # with FDR over the discovery genes
    replicated = table.loc[table["replicated"]].set_index("Gene")
    rows = read_de_results(base_dir / "replication" / "differential_expression"
                           / "unpaired_differential_expression_results.csv").set_index("Name")
    rows = rows.loc[replicated.index].assign(FDR=replicated["replication_FDR"], is_significant=True)
    rows = rows.rename_axis("Name").reset_index()[list(DE_RESULT_DTYPES)]
    up = (replicated["direction"] == "up").to_numpy()
    # The direction is limma's; the reported fold change is a ratio of group means and can disagree
    summary["replicated_fold_change_sign_differs"] = int(
        (np.sign(rows["log2_fold_change"].to_numpy()) != np.where(up, 1, -1)).sum())
    tables = {
        # Replicated genes are chosen by p-value, so this list (name kept) is ordered by p-value too
        "significant_genes_by_fdr": rows.sort_values("p_value").head(sig_top_n),
        "significant_genes_by_fc": rows.sort_values("abs_log2_fc", ascending=False).head(sig_top_n),
        "significant_upregulated_genes": rows.loc[up].sort_values("p_value").head(sig_top_n),
        "significant_downregulated_genes": rows.loc[~up].sort_values("p_value").head(sig_top_n),
    }
    for name, frame in tables.items():
        frame.to_csv(de_output_dir / f"{name}.csv", index=False)
    (de_output_dir / "discovery_replication_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DE] Discovery genes: {summary['discovery_genes']:,}; same direction in replication: "
          f"{summary['same_direction']:,}; replicated: {summary['replicated_genes']:,}")

    significant_genes = {"all": tables["significant_genes_by_fdr"], "up": tables["significant_upregulated_genes"],
                         "down": tables["significant_downregulated_genes"]}
    perform_enrichment_analysis(
        significant_genes=significant_genes, disease_name=disease_name,
        enrich_output_dir=str(enrich_output_dir), request_timeout=enrichment_timeout)
    enrichment_status = json.loads((enrich_output_dir / "enrichment_status.json").read_text(encoding="utf-8"))["status"]
    print(f"  - Enrichment analysis: {enrichment_status}")

    try:
        # Volcano labels: replicated genes on the curated AD list
        label_genes = replicated.index.intersection(pd.read_csv(AD_LABEL_GENES, sep="\t")["gene"].astype(str))
        label_file = base_dir / "casestudy_R" / "replicated_label_genes.tsv"
        pd.DataFrame({"gene": label_genes}).to_csv(label_file, sep="\t", index=False)
        de_plots = render_analysis_plots(
            _analysis_r_script(), base_dir,
            ref_csv=base_dir / f"foranalysis_combined_normal_df_{disease_name}.csv",
            alt_csv=base_dir / f"foranalysis_combined_disease_df_{disease_name}.csv",
            input_scale=input_scale, ref_label=ref_label, alt_label=alt_label, timeout=r_timeout,
            label_genes=label_file)
    except Exception as error:
        de_plots = {"status": "failed", "files": [], "error": f"{type(error).__name__}: {error}"}
        print(f"[DE plots] Failed; DE and enrichment results are preserved: {error}")

    return {
        "data_dir": str(base_dir),
        "differential_expression_dir": str(de_output_dir),
        "volcano_plots_dir": str(volcano_dir),
        "enrichment_results_dir": str(enrich_output_dir),
        "enrichment_plots_dir": str(plot_enrich_dir),
        "enrichment_status": enrichment_status,
        "enrichment_success": enrichment_status in ("success", "empty"),
        "de_plots_status": de_plots["status"],
        "de_plot_files": de_plots["files"],
        "de_plots_error": de_plots.get("error"),
        "discovery_replication": summary,
        "discovery_replication_figure": discovery_replication_figure,
    }


def perform_unpaired_differential_expression(disease_df, normal_df,
                                    p_value_threshold=0.05,
                                    sig_top_n=100, disease="Disease",
                                    de_output_dir=None, *,
                                    session_dir=None, ref_label="Healthy", alt_label="Diseased",
                                    input_scale="linear_cp10k", r_timeout=3600,
                                    covariates=None, chry_covariate=False) -> tuple[dict, pd.DataFrame]:
    """Delegate metacell-level DE to the existing R/limma implementation.

    Preserve the historical function name, five CSVs and (all/up/down subsets,
    full table) return structure.
    Input matrices must be on the explicitly declared scale. covariates, a
    sample/dataset_id table keyed by the matrix column names, adds the source
    dataset to the limma model; chry_covariate adds the chrY expression score
    (leave it off for a sex contrast).
    """
    de_dir = Path(de_output_dir).resolve()
    base_dir = Path(session_dir).resolve()
    analysis_dir = Path(session_dir).resolve() / "casestudy_R"
    base_dir.mkdir(parents=True, exist_ok=True)
    de_dir.mkdir(parents=True, exist_ok=True)
    ref_csv = base_dir / f"foranalysis_combined_normal_df_{disease}.csv"
    alt_csv = base_dir / f"foranalysis_combined_disease_df_{disease}.csv"
    normal_df.to_csv(ref_csv, index=False, encoding="utf-8")
    disease_df.to_csv(alt_csv, index=False, encoding="utf-8")

    r_script = _analysis_r_script()

    filenames = (
        "unpaired_differential_expression_results.csv",
        "significant_genes_by_fdr.csv",
        "significant_genes_by_fc.csv",
        "significant_upregulated_genes.csv",
        "significant_downregulated_genes.csv",
    )
    # Read only this invocation's outputs. A failed or empty R invocation cannot
    # accidentally succeed by reading CSVs left by an earlier session run.
    with tempfile.TemporaryDirectory(prefix=".r-de-", dir=base_dir) as temporary:
        staging = Path(temporary)
        staged_de = staging / "differential_expression"
        staged_analysis = staging / "casestudy_R"
        args = [
            "--stage", "de", str(base_dir), str(staged_analysis),
            "--ref-csv", str(ref_csv), "--alt-csv", str(alt_csv),
            "--ref-label", ref_label, "--alt-label", alt_label,
            "--input-scale", input_scale, "--de-dir", str(staged_de),
            "--final-out-dir", str(analysis_dir), "--final-de-dir", str(de_dir),
            "--de-fdr", str(p_value_threshold), "--top-n", str(sig_top_n),
        ]
        if covariates is not None:
            covariates_csv = base_dir / f"de_covariates_{disease}.csv"
            covariates.to_csv(covariates_csv, index=False, encoding="utf-8")
            args += ["--covariates-csv", str(covariates_csv)]
        if chry_covariate:
            args += ["--chry-covariate", "yes"]
        # The cohort diagnostics stay out of the DE tables; omic_analysis writes them
        # to COHORT_DIAGNOSTICS.txt in the same folder.
        run_r_script(r_script, args, timeout=r_timeout)
        tables = {name: read_de_results(staged_de / name) for name in filenames}
        if tables[filenames[0]].empty:
            raise ValueError("R produced an empty main DE table")
        for name, table in tables.items():
            if table.columns.tolist() != list(DE_RESULT_DTYPES):
                raise ValueError(f"Invalid DE output columns: {name}")
            # log2_fold_change = log2(mean disease / mean normal) is +-Inf when one group mean is 0
            numeric = table[["effect_size", "p_value", "FDR"]]
            fold = table[["log2_fold_change", "abs_log2_fc"]]
            if (table["Name"].isna().any() or not table["Name"].is_unique or not np.isfinite(numeric.to_numpy()).all()
                    or fold.isna().to_numpy().any()):
                raise ValueError(f"Invalid gene names or statistics in DE output: {name}")
        required_native = [staged_analysis / "DE_results_table.csv", staged_analysis / "analysis_state.rds"]
        for path in required_native:
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f"R did not produce required output: {path}")
        analysis_dir.mkdir(parents=True, exist_ok=True)
        for name in filenames:
            os.replace(staged_de / name, de_dir / name)
        for path in required_native:
            os.replace(path, analysis_dir / path.name)

    result_df = tables[filenames[0]]
    return {"all": tables[filenames[1]], "up": tables[filenames[3]],
            "down": tables[filenames[4]]}, result_df




def perform_enrichment_analysis(significant_genes, disease_name="Disease",
                               enrich_output_dir=None, request_timeout=60):
    """Keep any enrichment-stage failure distinct from DE failure or emptiness."""
    try:
        return _perform_enrichment_analysis(significant_genes, disease_name, enrich_output_dir, request_timeout)
    except Exception as error:
        if enrich_output_dir is not None:
            record_enrichment_failure(enrich_output_dir, error)
        if isinstance(error, EnrichrError):
            raise
        raise EnrichrError(f"Enrichment stage failed: {type(error).__name__}: {error}") from error


def _perform_enrichment_analysis(significant_genes, disease_name="Disease",
                                enrich_output_dir=None, request_timeout=60):
    """
    Performs enrichment analysis on significant genes from differential expression analysis.

    Args:
        significant_genes (dict): Dictionary containing dataframes of significant genes
                                 with keys 'all', 'up', and 'down'
        disease_name (str): Name of the disease for output directory naming
        enrich_output_dir (str): Directory to save enrichment results and plots

    Returns:
        dict: Dictionary with enrichment results for each gene set
    """
    # Full set for comprehensive analysis
    pathway_dbs = [
        'GO_Biological_Process_2021',
        'GO_Molecular_Function_2021',
        'GO_Cellular_Component_2021',
        'KEGG_2021_Human',
        'Reactome_2022',
        'WikiPathways_2019_Human',
        'MSigDB_Hallmark_2020',
    ]

    disease_dbs = [
        'DisGeNET',
        'OMIM_Disease',
        'OMIM_Expanded',
        'Human_Phenotype_Ontology',
        'Jensen_DISEASES',
        'GTEx_Tissue_Expression_Down',
        'GTEx_Tissue_Expression_Up',
    ]

    # Combine all databases
    all_dbs = pathway_dbs + disease_dbs

    results = {}
    status_path = Path(enrich_output_dir) / "enrichment_status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    run_status = {"status": "running", "groups": {}}
    write_status(status_path, run_status)
    archive_enrichment_plots(status_path.parent / "enrichment_plots")

    # Process each set of genes (all, up, down) in parallel
    def process_gene_set(set_name, gene_df):
        gene_list = gene_df['Name'].tolist()
        print(f"\nPerforming enrichment analysis on {len(gene_list)} {set_name}-regulated genes...")

        # Create a sanitized ID for the file paths
        sample_id = f"{disease_name.replace(' ', '_')}_{set_name}_regulated"

        # Store disease name for later use in results
        set_results = {"disease": disease_name, "gene_count": len(gene_list)}

        # Run enrichment analysis on this gene set with specified databases
        try:
            enrichr_results = enrichr_analysis(gene_list, sample_id, enrich_output_dir,
                                              databases=all_dbs, request_timeout=request_timeout)
        except EnrichrError as error:
            run_status["groups"][set_name] = {"status": "failed", "gene_count": len(gene_list), "error": str(error)}
            run_status["status"] = "failed"
            write_status(status_path, run_status)
            raise
        returned = sum(len(payload[db]) for db, payload in enrichr_results.items())
        run_status["groups"][set_name] = {
            "status": "skipped" if not gene_list else "success" if returned else "empty",
            "gene_count": len(gene_list), "returned_rows": returned,
        }
        write_status(status_path, run_status)

        # Combine enrichr results with metadata
        if enrichr_results:
            set_results.update(enrichr_results)
            return set_name, set_results
        return set_name, None

    # Process gene sets sequentially to avoid nested parallelism issues (which can cause segfaults)
    print("Processing enrichment analysis for gene sets...")
    parallel_results = []
    for set_name, gene_df in significant_genes.items():
        result = process_gene_set(set_name, gene_df)
        parallel_results.append(result)

    # Collect results
    for set_name, set_results in parallel_results:
        if set_results is not None:
            results[set_name] = set_results

    states = [value["status"] for value in run_status["groups"].values()]
    run_status["status"] = "success" if "success" in states else "empty" if "empty" in states else "skipped"
    write_status(status_path, run_status)
    return results


# Libraries whose significant terms are handed to the agents (the CSVs keep every library)
SUMMARY_LIBRARIES = ("KEGG_2021_Human", "Reactome_2022", "GO_Biological_Process_2021", "MSigDB_Hallmark_2020")


def summarize_enrichment(enrich_output_dir, top_n=5, max_q=0.05, max_genes=10):
    """
    Significant Enrichr terms per regulation direction, read from the saved <Library>_results.csv
    files: {"up": {library: [{"term", "adjusted_p", "n_genes", "genes"}]}, "down": {...}}.
    At most top_n terms per library with adjusted p < max_q, lowest first; an empty list means
    no term of that library reached max_q. Libraries without a results file are left out.
    """
    summary = {}
    for direction in ("up", "down"):
        folders = sorted(Path(enrich_output_dir).glob(f"*_{direction}_regulated"))
        if not folders:
            continue
        summary[direction] = {}
        for library in SUMMARY_LIBRARIES:
            path = folders[0] / f"{library}_results.csv"
            if not path.is_file():
                continue
            table = pd.read_csv(path)
            table = table[table["Adjusted P-value"] < max_q].sort_values(["Adjusted P-value", "P-value"])
            terms = []
            for _, row in table.head(top_n).iterrows():
                # Genes is a stringified Python list, e.g. "['HLA-A', 'B2M']"
                genes = [g.strip(" '\"") for g in str(row["Genes"]).strip("[]").split(",") if g.strip(" '\"")]
                terms.append({"term": row["Term"], "adjusted_p": float(f"{row['Adjusted P-value']:.3g}"),
                              "n_genes": len(genes), "genes": genes[:max_genes]})
            summary[direction][library] = terms
    return summary

def enrichr_analysis(gene_list, sample_id, enrich_output_dir=None, databases=None, *, request_timeout=60):
    """Call the real Enrichr endpoints; errors raise instead of becoming None."""
    try:
        results = fetch_enrichment(gene_list, sample_id, enrich_output_dir, databases, request_timeout)
        libraries = list(results)
        create_enrichment_summary(gene_list, results, sample_id,
                                  str(Path(enrich_output_dir) / sample_id), libraries)
        return results
    except Exception as error:
        if enrich_output_dir is not None and Path(sample_id).name == sample_id:
            record_enrichment_failure(Path(enrich_output_dir) / sample_id, error)
        if isinstance(error, EnrichrError):
            raise
        raise EnrichrError(f"Enrichr output failed for {sample_id}: {type(error).__name__}: {error}") from error

def create_enrichment_summary(gene_list, enrichr_results, sample_id, sample_dir, databases):
    """
    Creates summary files from enrichment results

    Args:
        gene_list (list): List of genes analyzed
        enrichr_results (dict): Enrichr API results
        sample_id (str): Sample identifier
        sample_dir (str): Directory to save summary
        databases (list): List of databases used for enrichment
    """
    # Classify databases as pathway or disease related
    pathway_dbs = [db for db in databases if any(db_prefix in db for db_prefix in
                  ['GO_', 'KEGG', 'Reactome', 'WikiPathways', 'MSigDB'])]

    disease_dbs = [db for db in databases if db not in pathway_dbs]

    # Create a comprehensive summary file
    summary_file = f"{sample_dir}/summary.txt"
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write(f"ENRICHMENT ANALYSIS SUMMARY FOR {sample_id}\n")
        f.write(f"Number of genes analyzed: {len(gene_list)}\n\n")

        # Pathway section
        f.write("=" * 80 + "\n")
        f.write("PATHWAY ENRICHMENT RESULTS\n")
        f.write("=" * 80 + "\n\n")

        for database in pathway_dbs:
            if database in enrichr_results and database in enrichr_results[database]:
                results = enrichr_results[database][database]
                if not results:
                    f.write(f"\n{database}: No returned terms.\n")
                if results:
                    top_terms = results[:5]

                    f.write(f"\n{database} Top 5 Terms:\n")

                    for term in top_terms:
                        term_name = term[1]
                        p_value = float(term[2])
                        adj_p = term[6] if len(term) > 6 else "N/A"
                        genes = term[5] if len(term) > 5 else "N/A"

                        f.write(f"  - {term_name} (P-value: {p_value:.3e}, Adj.P: {adj_p})\n")
                        f.write(f"    Genes: {genes}\n\n")

        # Disease section
        f.write("\n" + "=" * 80 + "\n")
        f.write("DISEASE ENRICHMENT RESULTS\n")
        f.write("=" * 80 + "\n\n")

        for database in disease_dbs:
            if database in enrichr_results and database in enrichr_results[database]:
                results = enrichr_results[database][database]
                if not results:
                    f.write(f"\n{database}: No returned terms.\n")
                if results:
                    top_terms = results[:5]

                    f.write(f"\n{database} Top 5 Terms:\n")

                    for term in top_terms:
                        term_name = term[1]
                        p_value = float(term[2])
                        adj_p = term[6] if len(term) > 6 else "N/A"
                        genes = term[5] if len(term) > 5 else "N/A"

                        f.write(f"  - {term_name} (P-value: {p_value:.3e}, Adj.P: {adj_p})\n")
                        f.write(f"    Genes: {genes}\n\n")

    print(f"Detailed enrichment summary saved to {summary_file}")
