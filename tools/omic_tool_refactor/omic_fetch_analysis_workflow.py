"""
Omic Fetch and Analysis Workflow

DATA TYPE: This workflow operates on a COHORT of SINGLE-CELL RNA-seq (scRNA-seq)
data drawn from a metacell atlas: the OCA MC2 metacell release by default, or OmniCellTOSG
v3 with OMIC_DATA_SOURCE=celltosg (settings.DATA_SOURCE). The expression matrix is per-cell
(samples = cells), NOT bulk RNA-seq. Downstream differential expression compares
disease and normal metacells.

This workflow performs:
1. Direct query construction from disease, cell type and organ
2. scRNA-seq retrieval using CellTOSGDataLoader with an
   HGNC-approved protein-coding gene mapping (or from the OCA metacell release),
   as a discovery half and a replication half that share no person
3. Differential expression analysis between disease and normal metacells in each
   half; the genes the replication half confirms are the result
4. KEGG pathway enrichment analysis of the replicated genes
5. Enrichment plotting (via R script)
6. Returns top genes and results for agent reflection

Based on the working CellTOSGDataLoader example pattern.
"""

from omic_analysis_components import omic_analysis_discovery_replication, EnrichrError, summarize_enrichment
from cohort_diagnostics import compute_cohort_diagnostics, format_diagnostics_text
from celltosg_runtime_adapter import writable_celltosg_root
from donor_sampling import DEFAULT_SAMPLE_SIZE, disease_key, sample_discovery_replication
from discovery_replication import analysed_halves
import oca_metacell_loader as oca
from query_value_lists import save_query_value_lists
from subprocess_r import run_r_script
from de_results_io import read_de_results
from r_plotting import render_enrichment_plots, collect_plot_outputs

import sys
import os
import time
import gc
import json
import numpy as np
import pandas as pd

import settings

# Query names -> metadata columns, as CellTOSG_Loader's CellTOSGSubsetBuilder.FIELD_ALIAS
FIELD_ALIAS = {
    "cell_type": "CMT_name",
    "disease": "disease_BMG_name",
    "development_stage": "development_stage_category",
    "sex": "sex_normalized",
}
# Labels of class 0, the reference group, as CellTOSGDataLoader.LABEL_ZERO_LABELS_BY_LABEL_COLUMN
LABEL_ZERO_LABELS = {"disease": {"normal", "unclassified", "unknown"}}


def read_cohort_metadata():
    """The metacell metadata of the configured source: the OCA metacell release (default), or
    OmniCellTOSG when OMIC_DATA_SOURCE=celltosg."""
    if settings.DATA_SOURCE == "oca":
        return oca.read_metadata(settings.OCA_RELEASE_ROOT)
    return pd.read_parquet(os.path.join(settings.OMNICELL_DATA_ROOT, "cell_metadata_with_mappings.parquet"))


class _OcaDataset:
    """The attributes omic_fetch_with_new_loader reads from a CellTOSGDataLoader, for a
    cohort read from the OCA metacell release. It has no `query`: the release has no soft
    matching."""

    def __init__(self, data, metadata):
        self.data, self.metadata = data, metadata
        self.labels = metadata  # as the loader's "inference" mode: labels are encoded by the caller


def _build_labels_from_metadata(metadata, label_col: str, field_alias: dict,
                                priority_labels: set):
    """
    Rebuild a Y vector from a metadata column.

    Returns (Y, mapping, counts, valid_mask) or None if the column has fewer
    than two non-empty classes.
    """
    resolved = field_alias.get(label_col, label_col)
    if metadata is None or resolved not in metadata.columns:
        return None

    series = metadata[resolved]
    if label_col == "disease":
        # One class per disease as the sampler matches it, named by its most common
        # spelling: v3 holds both "Alzheimer's Disease" and "Alzheimer disease".
        keys = disease_key(series)
        spelling = series.groupby(keys).agg(lambda names: names.value_counts().index[0])
        series = keys.map(spelling).where(series.notna())
    unique_vals = series.dropna().unique().tolist()
    if len(unique_vals) < 2:
        return None

    priority_lower = {p.lower() for p in (priority_labels or set())}
    if any(str(v).lower() in priority_lower for v in unique_vals):
        sorted_labels = sorted(
            set(unique_vals),
            key=lambda x: (str(x).lower() not in priority_lower, str(x).lower()),
        )
    else:
        sorted_labels = sorted(set(unique_vals), key=lambda x: str(x).lower())

    # Match CellTOSG_Loader.build_split_labels: ALL label-zero values collapse
    # into class 0. Giving each its own index produces an arbitrary contrast
    # downstream (e.g. normal vs "Unclassified" with 10 cells).
    has_priority = any(str(v).lower() in priority_lower for v in unique_vals)
    if has_priority:
        mapping = {}
        next_idx = 1
        for label_name in sorted_labels:
            if str(label_name).lower() in priority_lower:
                mapping[label_name] = 0
            else:
                mapping[label_name] = next_idx
                next_idx += 1
    else:
        mapping = {label_name: idx for idx, label_name in enumerate(sorted_labels)}
    # Sentinel -1 for NaN/unknown so we can filter them out
    Y_mapped = series.map(lambda x: mapping.get(x, -1)).values.astype(int)
    valid_mask = Y_mapped != -1
    counts = {
        int(idx): int(np.sum((Y_mapped == idx) & valid_mask))
        for idx in sorted(set(mapping.values()))
    }
    nonempty = sum(1 for c in counts.values() if c > 0)
    if nonempty < 2:
        return None
    return Y_mapped, mapping, counts, valid_mask


def select_contrast(Y, mapping: dict):
    """Choose the two-group contrast for differential expression.

    Reference is class 0 (the collapsed label-zero group, e.g. "normal").
    The alternate is the LARGEST non-reference class, so a cohort carrying many
    rare labels yields the dominant comparison rather than an arbitrary one.

    Returns None when fewer than two non-empty classes exist.
    """
    Y = np.asarray(Y)
    counts = {int(c): int(np.sum(Y == c)) for c in np.unique(Y) if int(c) >= 0}
    if counts.get(0, 0) == 0:
        return None
    non_ref = {c: n for c, n in counts.items() if c != 0 and n > 0}
    if not non_ref:
        return None

    alt_class = max(non_ref, key=lambda c: (non_ref[c], -c))
    reverse = {}
    for name, idx in mapping.items():
        reverse.setdefault(int(idx), []).append(str(name))

    return {
        "ref_class": 0,
        "alt_class": int(alt_class),
        "ref_name": "/".join(sorted(reverse.get(0, ["class_0"]))),
        "alt_name": "/".join(sorted(reverse.get(int(alt_class), [f"class_{alt_class}"]))),
        "excluded": sorted(c for c in non_ref if c != alt_class),
        "counts": counts,
    }


def omic_fetch_with_new_loader(fetch_dict: dict, output_dir: str, label: str = "disease",
                               sample_size: int = DEFAULT_SAMPLE_SIZE, sampling_record: dict = None,
                               keep_unknown_donor: bool = False, borrow_controls: bool = False):
    """
    Fetch single-cell RNA-seq data using the new CellTOSGDataLoader.

    By default the cohort is read from the OCA metacell release (oca_metacell_loader; no
    soft matching); with OMIC_DATA_SOURCE=celltosg, from OmniCellTOSG v3 by CellTOSGDataLoader.

    The cohort is selected as a discovery half and a replication half
    (donor_sampling.sample_discovery_replication); the returned metadata has an
    "analysis_half" column, and sampling_record receives the sampling summary.

    The expression matrix returned is per-cell (scRNA-seq cohort). Y is a binary/
    categorical group assignment derived from `label`.

    Args:
        fetch_dict (dict): Dictionary containing extracted entities (cell type,
            disease, organ).
        output_dir (str): Directory to save output files.
        label (str): Column used to split samples for downstream differential
            expression: "disease" (disease vs normal), the only label here.
        sample_size (int): Maximum metacells per disease/control group. Each
            group maximizes donor coverage, then fills in rounds across donors;
            use all known-donor metacells if fewer than the limit are available.

    fetch_dict may also hold "control cell type" and "disease cell label"; these,
    keep_unknown_donor and borrow_controls go to donor_sampling.sample_discovery_replication.

    Both groups come only from datasets that hold eligible disease and control
    metacells (see discovery_replication.assign_same_study), unless borrow_controls is
    set and no such datasets give two halves (discovery_replication.assign_across_studies).
    A cohort whose halves would leave a group with fewer than donor_sampling.MIN_METACELLS_PER_GROUP
    metacells or discovery_replication.MIN_PERSONS_PER_GROUP persons retrieves
    nothing; the reason is returned in the fallback-message slot.

    Returns:
        tuple: (X, Y, metadata, similar_terms, retrieval_success)
    """
    if sample_size < 1:
        raise ValueError("sample_size must be a positive integer")
    data_root = settings.OMNICELL_DATA_ROOT

    cell_type = fetch_dict.get("cell type", None)
    disease_name = fetch_dict.get("disease", None)
    organ = fetch_dict.get("organ", None)
    control_cell_type = fetch_dict.get("control cell type", None)
    disease_cell_label = fetch_dict.get("disease cell label", None)

    print(f"\n{'='*60}")
    print(f"[Omic Fetch] Starting scRNA-seq data retrieval")
    print(f"  Cell type: {cell_type}")
    if control_cell_type or disease_cell_label:
        print(f"  Control cell type: {control_cell_type}; disease cell label: {disease_cell_label}")
    if keep_unknown_donor or borrow_controls:
        print(f"  keep_unknown_donor: {keep_unknown_donor}; borrow_controls: {borrow_controls}")
    print(f"  Disease: {disease_name}")
    print(f"  Organ: {organ}")
    print(f"  Label column: {label}")
    print(f"{'='*60}\n")

    conditions = {}
    if cell_type:
        conditions["cell_type"] = cell_type
    if disease_name:
        conditions["disease"] = disease_name
    if organ:
        conditions["tissue_general"] = organ

    # Disease comparisons select known-donor case and normal pools before
    # extraction.
    task = label
    label_column = task

    oca_root = settings.OCA_RELEASE_ROOT if settings.DATA_SOURCE == "oca" else None
    try:
        all_metadata = read_cohort_metadata()
        save_query_value_lists(
            all_metadata, output_dir, disease=disease_name, cell_type=cell_type,
        )
        sampled_metadata, sampling_summary = sample_discovery_replication(
            all_metadata, conditions, FIELD_ALIAS,
            sample_size=sample_size, random_state=42, keep_unknown_donor=keep_unknown_donor,
            control_cell_type=control_cell_type, disease_cell_label=disease_cell_label,
            borrow_controls=borrow_controls)
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "donor_sampling.json"), "w", encoding="utf-8") as handle:
            json.dump(sampling_summary, handle, indent=2)
        # The temporary metadata already contains precisely the selected
        # case AND control rows. Do not filter it by disease or resample it.
        loader_conditions = {}
        loader_sample_size = None
        del all_metadata

        print(f"[Omic Fetch] Creating CellTOSGDataLoader...")
        print(f"  root: {oca_root or data_root}")
        print(f"  conditions: {conditions}")
        print(f"  task: {task}")
        print(f"  label_column: {label_column}")
        print("  stratified_balancing: False")
        sys.stdout.flush()

        if oca_root:
            sampled_metadata = sampled_metadata.reset_index(drop=True)
            counts, gene_axis = oca.load_expression(
                oca_root, sampled_metadata, oca.approved_protein_coding_symbols(settings.HGNC_REFERENCE))
            sampled_metadata.to_csv(os.path.join(output_dir, "selected_metacells.tsv"), sep="\t", index=False)
            with open(os.path.join(output_dir, "gene_axis.json"), "w", encoding="utf-8") as handle:
                json.dump(gene_axis, handle, indent=2)
            print(f"[Omic Fetch] OCA release: {gene_axis['files_read']:,} files; "
                  f"genes per dataset: {gene_axis['genes_per_dataset']}")
            dataset = _OcaDataset(counts, sampled_metadata)
        else:
            # Only this source needs the OmniCellTOSG code
            sys.path.insert(0, settings.OMNICELL_ROOT)
            from CellTOSG_Loader import CellTOSGDataLoader
            with writable_celltosg_root(data_root, metadata=sampled_metadata) as loader_root:
                dataset = CellTOSGDataLoader(
                    root=loader_root,
                    conditions=loader_conditions,
                    task=task,
                    label_column=label_column,
                    sample_ratio=None,
                    sample_size=loader_sample_size,
                    shuffle=False,
                    stratified_balancing=False,
                    extract_mode="inference",
                    random_state=42,
                    train_text=False,
                    train_bio=False,
                    correction_method=None,
                    output_dir=output_dir
                )

        X = dataset.data
        Y = dataset.labels
        metadata = dataset.metadata

        print(f"[Omic Fetch] Data retrieved successfully")
        print(f"  Samples: {X.shape[0] if X is not None else 0}")
        print(f"  Features: {X.shape[1] if X is not None and len(X.shape) > 1 else 0}")
        sys.stdout.flush()

        if X is None or X.shape[0] == 0:
            print(f"\n[Omic Fetch] No samples matched the conditions")
            return None, None, None, {}, False, label, None, None

        # Extract similar terms from soft matching
        similar_terms = {}
        if hasattr(dataset, 'query') and hasattr(dataset.query, 'last_query_conditions_resolved'):
            resolved = dataset.query.last_query_conditions_resolved
            raw = dataset.query.last_query_conditions_raw
            reverse_alias = {v: k for k, v in dataset.query.FIELD_ALIAS.items()}
            for resolved_key, resolved_value in resolved.items():
                original_key = reverse_alias.get(resolved_key, resolved_key)
                original_value = None
                for raw_key, raw_value in raw.items():
                    if dataset.query.FIELD_ALIAS.get(raw_key, raw_key) == resolved_key:
                        original_value = raw_value
                        break
                if original_value and original_value != resolved_value:
                    similar_terms[original_key] = {
                        "original": original_value,
                        "matched": resolved_value
                    }

        if similar_terms:
            print(f"\n[Soft Matching] Terms adjusted:")
            for key, mapping in similar_terms.items():
                print(f"  {key}: '{mapping['original']}' -> '{mapping['matched']}'")

        del dataset
        gc.collect()

        actual_label = label
        fallback_message = None
        label_mapping = None

        def _count_groups(Y_arr):
            if Y_arr is None:
                return {}
            arr = np.asarray(Y_arr)
            try:
                int_arr = arr.astype(int)
            except (TypeError, ValueError):
                return {}
            return {int(c): int(np.sum(int_arr == c)) for c in np.unique(int_arr)}

        # The loader only builds a numeric Y when extract_mode="train"; under
        # "inference" it deliberately returns the metadata frame as `.labels`
        # (CellTOSG_Loader/dataset.py:112-116). Encode the *requested* label here
        # so DE gets a usable Y.
        if metadata is not None and not isinstance(Y, np.ndarray):
            encoded = _build_labels_from_metadata(
                metadata, label, FIELD_ALIAS, LABEL_ZERO_LABELS.get(label, set())
            )
            if encoded is None:
                Y = None
                print(f"[Label] Could not encode '{label}' from metadata (<2 non-empty classes)")
            elif X.shape[0] != len(encoded[3]):
                Y = None
                print(f"[Label] Row mismatch (X={X.shape[0]}, metadata={len(encoded[3])}); skipping encode")
            else:
                Y_enc, enc_mapping, enc_counts, enc_mask = encoded
                X = X[enc_mask]
                Y = Y_enc[enc_mask]
                metadata = metadata[enc_mask].reset_index(drop=True)
                label_mapping = enc_mapping
                print(f"[Label] Encoded '{label}' from metadata: {enc_mapping} -> counts {enc_counts}")

        current_counts = _count_groups(Y)
        print(f"[Label Check] label='{label}' class counts: {current_counts}")

        if sampling_record is not None:
            sampling_record.update(sampling_summary)

        return X, Y, metadata, similar_terms, True, actual_label, fallback_message, label_mapping

    except ValueError as e:
        print(f"\n[Omic Fetch] No match: {str(e)}")
        # The reason travels in the fallback-message slot, so the caller can report it
        return None, None, None, {}, False, label, str(e), None

    except Exception as e:
        print(f"\n[Omic Fetch] Unexpected issue: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None, None, {}, False, label, None, None


def normalize_cp10k(X, target_sum: float = 1e4):
    """Scale each cell to `target_sum` total counts (counts per 10K).

    Depth is confounded with group membership in these cohorts, so every
    statistic downstream must run on normalized values. `log1p` is deliberately
    NOT applied: it does not change Mann-Whitney ranks, and feeding log-scale
    values into log2(mean_a / mean_b) silently turns the fold change into a
    ratio of log means. Staying linear keeps that formula correct.

    Returns the same container type it was given, so gene-symbol columns survive.
    """
    if X is None:
        return None
    is_frame = hasattr(X, "columns")
    values = (X.values if is_frame else np.asarray(X)).astype(np.float64)
    sums = values.sum(axis=1, keepdims=True)
    scaled = values * (target_sum / np.maximum(sums, 1e-12))
    if is_frame:
        return pd.DataFrame(scaled, index=X.index, columns=X.columns)

    return scaled


def compute_top_genes(X, top_k=100):
    """Compute top K genes by mean expression. Returns (indices, values)."""
    if X is None or X.shape[0] == 0:
        return [], []

    # Always work on a bare ndarray: np.mean() on a DataFrame returns a Series,
    # and indexing that Series with integer positions is deprecated in pandas.
    values = X.values if hasattr(X, "values") else np.asarray(X)
    mean_expr = np.mean(values, axis=0)
    top_k_indices = np.argsort(mean_expr)[-top_k:][::-1]
    top_k_values = mean_expr[top_k_indices]

    return top_k_indices.tolist(), top_k_values.tolist()


# Fixed number of top genes to return
TOP_K_GENES = 20

def omic_fetch_analysis_workflow(*, disease=None, cell_type=None, organ=None, session_dir=None,
                                 control_cell_type=None, disease_cell_label=None,
                                 keep_unknown_donor=False, borrow_controls=False,
                                 sample_size=DEFAULT_SAMPLE_SIZE,
                                 r_timeout=3600, enrichment_timeout=60):
    """
    Perform the complete single-cell omic analysis workflow.

    NOTE: This pipeline analyzes a COHORT of single-cell RNA-seq (scRNA-seq)
    data from the OCA metacell release (default) or OmniCellTOSG. Samples are
    metacells (the result's `sample_unit` says how they were built), not single
    cells, donors or bulk libraries.

    Query the cohort with direct, keyword-only parameters (disease, cell_type,
    organ). Disease metacells are compared with normal metacells of the same cell
    type and organ, only within datasets that hold both groups. Protocol: discovery
    and replication. The cohort is divided into a discovery half and a replication
    half that share no person (donor_sampling.sample_discovery_replication), limma
    runs in each half, and the result is the genes the replication half confirms
    (discovery_replication.replicate): the significant-gene files, the top genes and
    the enrichment hold replicated genes only. A cohort that cannot be divided (a
    group of a half below donor_sampling.MIN_METACELLS_PER_GROUP metacells or
    discovery_replication.MIN_PERSONS_PER_GROUP persons) stops the run before any
    analysis. Differential expression and plotting always run.

    Args:
        disease, cell_type, organ: Direct query parameters
        session_dir: Directory to save all outputs (REQUIRED)
        r_timeout: Maximum duration in seconds for each R invocation.
        enrichment_timeout: Timeout for each Enrichr HTTP request.
        sample_size: Maximum metacells per disease/control group of each half
            (default 1000). Maximize donor coverage, then fill in rounds. Use all
            known-donor metacells in a group if fewer than the limit are available.
        control_cell_type: Cell type of the normal group when it differs from the
            disease group's cell_type.
        disease_cell_label: Original source-study label ("cell_type" column) the
            disease metacells must also carry, e.g. "Malignant epithelial cell".
        keep_unknown_donor: Default False excludes metacells without a usable donor
            ID; True keeps them, as one person per source and study.
        borrow_controls: Default False. True is the fallback when no dataset holds
            enough of both groups: disease and normal metacells then come from every
            dataset (discovery_replication.assign_across_studies), the DE model has no
            dataset term (it would be the disease contrast itself), and the result's
            `control_source` is "other_datasets" with a `control_note`.
    """
    times = {}
    times['start'] = time.time()
    if sample_size < 1:
        raise ValueError("sample_size must be a positive integer")
    # The agent tool's label for this cohort: disease vs normal metacells
    label = "disease"

    if session_dir is None:
        raise ValueError("session_dir must be provided")
    os.makedirs(session_dir, exist_ok=True)
    print(f"\n[Session] Output directory: {session_dir}")

    # ===========================================================================
    # STEP 1: Build query from direct parameters
    # ===========================================================================
    print(f"\n{'='*70}")
    print(f"STEP 1: Direct Parameter Input")
    print(f"{'='*70}")
    fetch_dict = {}
    if disease is not None:
        fetch_dict["disease"] = disease
    if cell_type is not None:
        fetch_dict["cell type"] = cell_type
    if organ is not None:
        fetch_dict["organ"] = organ
    if control_cell_type is not None:
        fetch_dict["control cell type"] = control_cell_type
    if disease_cell_label is not None:
        fetch_dict["disease cell label"] = disease_cell_label

    print(f"[Input] Direct parameters: {fetch_dict}")
    times['input_end'] = time.time()

    # ===========================================================================
    # STEP 2: Data Retrieval
    # ===========================================================================
    print(f"\n{'='*70}")
    print(f"STEP 2: Data Retrieval with Soft Matching")
    print(f"{'='*70}")

    if settings.DATA_SOURCE not in ("celltosg", "oca"):
        raise ValueError(f"Unknown OMIC_DATA_SOURCE {settings.DATA_SOURCE!r}; use 'celltosg' or 'oca'")
    sampling_record = {}
    (X, Y, metadata, similar_terms, retrieval_success,
     actual_label, label_fallback_message, label_mapping) = omic_fetch_with_new_loader(
        fetch_dict, session_dir, label=label,
        sample_size=sample_size, sampling_record=sampling_record,
        keep_unknown_donor=keep_unknown_donor, borrow_controls=borrow_controls,
    )
    # "shared_datasets": both groups of both halves come from studies that hold both groups;
    # "other_datasets": controls borrowed from other studies (borrow_controls)
    control_source = sampling_record.get("control_source")
    control_note = None
    if control_source == "other_datasets":
        control_note = ("No study holds enough metacells of both groups, so the normal metacells come from "
                        "other studies than the disease metacells: disease and study effects cannot be "
                        "separated, and the differentially expressed genes are exploratory.")
    # Discovery and replication: which half each metacell belongs to
    halves = (metadata["analysis_half"].to_numpy()
              if metadata is not None and "analysis_half" in getattr(metadata, "columns", ()) else None)
    discovery_replication_record = None
    # The temporary loader root filters the BMG mapping to HGNC-approved
    # protein-coding symbols before extraction, including the saved raw matrix.
    # Capture them now: np.nan_to_num() downstream returns a bare ndarray and
    # destroys column labels.
    gene_names = list(X.columns) if hasattr(X, "columns") else None

    # Record pre-normalization depth for the cohort diagnostics, then normalize.
    lib_sizes = None
    if X is not None:
        raw_values = X.values if hasattr(X, "values") else np.asarray(X)
        lib_sizes = np.asarray(raw_values).sum(axis=1).astype(np.float64)
        X = normalize_cp10k(X)
        print(f"[Normalize] CP10K applied; median library size before = {np.median(lib_sizes):,.0f}")
    times['fetch_end'] = time.time()

    if not retrieval_success or X is None:
        print(f"\n{'='*70}")
        print(f"WORKFLOW: No matching data found")
        print(f"{'='*70}")

        return {
            "success": False,
            "message": ("No samples matched the specified conditions."
                        + (f" {label_fallback_message}" if label_fallback_message else "")),
            "data_type": "single-cell RNA-seq (scRNA-seq) cohort",
            "label_column": label,
            "requested_label": label,
            "actual_label": actual_label,
            "label_fallback_message": label_fallback_message,
            "similar_terms": similar_terms,
            "extracted_entities": fetch_dict,
            "retrieval_success": False,
            "timing": {
                "input": times['input_end'] - times['start'],
                "fetch": times['fetch_end'] - times['input_end'],
                "total": times['fetch_end'] - times['start']
            }
        }

    # ===========================================================================
    # STEP 3: Abundance QC — most-expressed genes
    # ===========================================================================
    # This is a data-quality check, NOT a discovery step. The list contains
    # only retained protein-coding genes, often including housekeeping genes.
    # Tissue markers appearing here (SFTPB/SFTPC in lung, SPP1/CD74 in microglia)
    # confirm the intended cell population was retrieved.
    print(f"\n{'='*70}")
    print(f"STEP 3: Abundance QC — Top {TOP_K_GENES} Genes by Mean Expression (CP10K)")
    print(f"{'='*70}")

    top_gene_indices, top_gene_values = compute_top_genes(X, TOP_K_GENES)
    top_gene_names = (
        [gene_names[i] for i in top_gene_indices] if gene_names else []
    )
    print(f"[QC] Top {len(top_gene_indices)} genes computed")
    if top_gene_names:
        print(f"  Top 5 genes: {top_gene_names[:5]}")
        print(f"  Top 5 mean values (CP10K): {[f'{v:.4f}' for v in top_gene_values[:5]]}")
        print("  NOTE: abundance reflects data characteristics, not disease signal.")

    times['gene_end'] = time.time()

    if len(top_gene_indices) > 0:
        top_genes_df = pd.DataFrame({
            "rank": range(1, len(top_gene_indices) + 1),
            "gene_index": top_gene_indices,
            "gene_name": top_gene_names or [""] * len(top_gene_indices),
            "mean_expression_cp10k": top_gene_values,
        })
        top_genes_path = os.path.join(session_dir, "top_genes_by_expression.csv")
        top_genes_df.to_csv(top_genes_path, index=False)
        print(f"[QC] Saved to: {top_genes_path}")

    # ===========================================================================
    # STEP 4: Differential Expression Analysis
    # ===========================================================================
    disease_name = fetch_dict.get("disease", None)
    analysis_success = False
    de_success = False
    enrichment_success = False
    enrichment_status = "not_run"
    enrichment_error = None
    de_plots_status = "not_run"
    de_plots_error = None
    de_plot_files = []
    analysis_paths = None
    top_genes_by_fdr = []
    enrichment_top_terms = {}
    cohort_diagnostics = None
    diagnostics_text = ""

    # Build a comparison name used for output directory / plot titles.
    comparison_name = disease_name or "comparison"

    # DE runs whenever two non-empty classes exist. The old disease-specific
    # gate is superseded: label collapsing now guarantees a meaningful class 0,
    # and select_contrast names exactly what is being compared.
    contrast = None
    if Y is not None:
        contrast = select_contrast(Y, label_mapping or {})
    de_gated = contrast is not None

    if de_gated:
        print(f"\n{'='*70}")
        print(f"STEP 4: Differential Expression Analysis (label='{actual_label}')")
        print(f"{'='*70}")

        unique_labels = np.unique(Y)

        # Count samples per label index (avoid shadowing the outer `label` arg).
        label_counts = {int(lbl): int(np.sum(Y == lbl)) for lbl in unique_labels}
        print(f"[DE] Label distribution: {label_counts}")

        # For DE analysis, we need at least 2 groups with samples
        if len(unique_labels) >= 2 and all(label_counts.get(l, 0) > 0 for l in unique_labels[:2]):
            # Get the two groups based on labels
            group0_count = int(np.sum(Y == contrast["ref_class"]))
            group1_count = int(np.sum(Y == contrast["alt_class"]))
            print(f"[DE] Contrast: '{contrast['ref_name']}' (n={group0_count}) "
                  f"vs '{contrast['alt_name']}' (n={group1_count})")
            if contrast["excluded"]:
                print(f"[DE] Excluded {len(contrast['excluded'])} other class(es) "
                      f"from this contrast: {contrast['excluded']}")

            if group0_count > 0 and group1_count > 0:
                # Split data into two groups. Group 0 is the reference class
                # ("normal" — see CellTOSGDataLoader.LABEL_ZERO_LABELS_BY_LABEL_COLUMN).
                normal_omic_feature = X[Y == contrast["ref_class"]]
                disease_omic_feature = X[Y == contrast["alt_class"]]

                data_dict = {
                    "normal_omic_feature": normal_omic_feature,
                    "disease_omic_feature": disease_omic_feature,
                    "omic_label": Y,
                    # chrY expression covariate for sex imbalance (off only for a sex contrast)
                    "adjust_chrY": True,
                }
                # Source dataset per row, so limma can model the study effect. Not across datasets:
                # there the term is the disease contrast itself, or it would confine the estimate
                # to the few datasets that hold both groups.
                if (control_source != "other_datasets" and metadata is not None
                        and "dataset_id" in metadata.columns and len(metadata) == len(Y)):
                    dataset_ids = metadata["dataset_id"].astype(str).to_numpy()
                    data_dict["normal_dataset_id"] = dataset_ids[Y == contrast["ref_class"]]
                    data_dict["disease_dataset_id"] = dataset_ids[Y == contrast["alt_class"]]

                # Diagnostics are advisory only: the gate warns, it never
                # withholds. Any failure here (bad metadata shape, a
                # read-only/full session_dir on the json.dump, a future bug
                # in compute_cohort_diagnostics) must not prevent DE from
                # running, so it gets its own non-fatal try/except separate
                # from the omic_analysis try/except below.
                try:
                    cohort_diagnostics = compute_cohort_diagnostics(
                        metadata,
                        Y == contrast["ref_class"],
                        Y == contrast["alt_class"],
                        lib_sizes=lib_sizes,
                        ref_name=contrast["ref_name"],
                        alt_name=contrast["alt_name"],
                    )
                    diagnostics_text = format_diagnostics_text(cohort_diagnostics)
                    print(f"\n{diagnostics_text}\n")

                    with open(os.path.join(session_dir, "cohort_diagnostics.json"), "w") as handle:
                        json.dump(cohort_diagnostics, handle, indent=2, default=str)
                except Exception as e:
                    print(f"[DE] WARNING: cohort diagnostics failed ({e}); proceeding without them")
                    cohort_diagnostics = None
                    diagnostics_text = ""

                try:
                    if halves is None:
                        raise ValueError("The cohort metadata has no analysis_half column")
                    # One data_dict per half, built like the whole-cohort one above
                    half_data = {}
                    for half in ("discovery", "replication"):
                        ref_rows = (Y == contrast["ref_class"]) & (halves == half)
                        alt_rows = (Y == contrast["alt_class"]) & (halves == half)
                        half_data[half] = {"normal_omic_feature": X[ref_rows],
                                           "disease_omic_feature": X[alt_rows],
                                           "adjust_chrY": data_dict["adjust_chrY"]}
                        if "normal_dataset_id" in data_dict:
                            half_data[half]["normal_dataset_id"] = dataset_ids[ref_rows]
                            half_data[half]["disease_dataset_id"] = dataset_ids[alt_rows]
                    data_and_analysis_dict = omic_analysis_discovery_replication(
                        comparison_name,
                        half_data,
                        session_dir=session_dir,
                        gene_names=gene_names,
                        diagnostics_text=diagnostics_text,
                        ref_label=contrast["ref_name"],
                        alt_label=contrast["alt_name"],
                        input_scale="linear_cp10k",
                        r_timeout=r_timeout,
                        enrichment_timeout=enrichment_timeout,
                    )
                    discovery_replication_record = {
                        **{key: sampling_record.get("design", {}).get(key)
                           for key in ("route", "disease_split", "control_split")},
                        # Metacells and persons analysed per half (fewer than the design's when sampled down)
                        "halves": analysed_halves(sampling_record),
                        **data_and_analysis_dict["discovery_replication"],
                        # discovery_replication/discovery_vs_replication_log2fc.png (None if not drawn)
                        "figure": data_and_analysis_dict.get("discovery_replication_figure")}
                    analysis_success = True
                    de_success = True
                    enrichment_success = data_and_analysis_dict["enrichment_success"]
                    enrichment_status = data_and_analysis_dict["enrichment_status"]
                    de_plots_status = data_and_analysis_dict["de_plots_status"]
                    de_plots_error = data_and_analysis_dict["de_plots_error"]
                    de_plot_files = data_and_analysis_dict["de_plot_files"]
                    analysis_paths = {
                        "differential_expression_dir": data_and_analysis_dict.get('differential_expression_dir'),
                        "enrichment_results_dir": data_and_analysis_dict.get('enrichment_results_dir'),
                    }

                    # Extract top genes by FDR with full statistics
                    gene_file = os.path.join(
                        data_and_analysis_dict.get('differential_expression_dir', ''),
                        "significant_genes_by_fdr.csv"
                    )
                    if os.path.exists(gene_file):
                        gene_df = read_de_results(gene_file)
                        # Store full statistics for top genes
                        top_genes_by_fdr = []
                        for idx, row in gene_df.head(TOP_K_GENES).iterrows():
                            top_genes_by_fdr.append({
                                "rank": idx + 1,
                                "gene_name": str(row['Name']),
                                "log2_fold_change": float(row['log2_fold_change']) if 'log2_fold_change' in row else None,
                                "FDR": float(row['FDR']) if 'FDR' in row else None,
                                "p_value": float(row['p_value']) if 'p_value' in row else None,
                                "effect_size": float(row['effect_size']) if 'effect_size' in row else None,
                            })
                        if top_genes_by_fdr:
                            # Replicated genes: the statistics above are the replication half's. Add the
                            # tested direction (limma's, which the mean-ratio fold change can contradict)
                            # and the discovery half's statistics.
                            both = pd.read_csv(os.path.join(os.path.dirname(gene_file),
                                                            "discovery_replication_genes.csv")).set_index("Gene")
                            for gene in top_genes_by_fdr:
                                row = both.loc[gene["gene_name"]]
                                gene["direction"] = str(row["direction"])
                                gene["discovery_log2_fold_change"] = float(row["discovery_log2_fold_change"])
                                gene["discovery_p_value"] = float(row["discovery_p_value"])
                                gene["discovery_FDR"] = float(row["discovery_FDR"])
                        print(f"[DE] Top {len(top_genes_by_fdr)} genes by FDR: {[g['gene_name'] for g in top_genes_by_fdr[:5]]}...")

                    # Significant Enrichr terms of the up and down lists, so the agents report the
                    # computed enrichment instead of annotating single genes
                    if enrichment_success and analysis_paths.get("enrichment_results_dir"):
                        enrichment_top_terms = summarize_enrichment(analysis_paths["enrichment_results_dir"])

                    del data_and_analysis_dict

                except EnrichrError as e:
                    analysis_success = False
                    de_success = True
                    enrichment_success = False
                    enrichment_status = "failed"
                    enrichment_error = str(e)
                    analysis_paths = {"differential_expression_dir": os.path.join(session_dir, "differential_expression"),
                                      "enrichment_results_dir": os.path.join(session_dir, "enrichment_results")}
                    print(f"[Enrichment] Analysis failed: {e}")
                except Exception as e:
                    analysis_success = False
                    analysis_paths = None
                    print(f"[DE] Analysis failed: {str(e)}")
                    import traceback
                    traceback.print_exc()

                del normal_omic_feature, disease_omic_feature, data_dict
            else:
                print(f"[DE] Skipped: need samples in both groups for comparison")
                print(f"     NOTE: label='{actual_label}' — DE requires two non-empty classes")
                print(f"           in this column within the queried subset.")
        else:
            print(f"[DE] Skipped: need at least 2 groups with samples")
            print(f"     Labels found: {unique_labels}")
            print(f"     NOTE: With label='{actual_label}', all returned cells share the same value.")
    else:
        print(f"\n{'='*70}")
        print(f"STEP 4: Differential Expression Analysis - SKIPPED")
        print(f"{'='*70}")
        if Y is not None and contrast is None:
            print("  Reason: fewer than two non-empty classes after label collapsing")
        elif Y is None:
            print("  Reason: no labels available")

    times['de_end'] = time.time()

    # ===========================================================================
    # STEP 5: KEGG Enrichment Plotting (via R script)
    # ===========================================================================
    kegg_success = False
    enrichment_plot_status = "not_run"
    enrichment_plot_error = None
    current_enrichment_plot_files = []
    if enrichment_status in ("empty", "skipped"):
        enrichment_plot_status = "empty"

    if analysis_success and enrichment_status == "success" and analysis_paths:
        print(f"\n{'='*70}")
        print(f"STEP 5: KEGG Pathway Enrichment Plotting")
        print(f"{'='*70}")

        try:
            enrichment_dir = analysis_paths.get('enrichment_results_dir', '')
            manifest = render_enrichment_plots(
                settings.KEGG_SCRIPT, session_dir,
                enrichment_dir, comparison_name, timeout=r_timeout, runner=run_r_script)
            current_enrichment_plot_files = manifest["files"]
            enrichment_plot_status = manifest["status"]
            kegg_success = enrichment_plot_status == "success"
        except Exception as e:
            enrichment_plot_status = "failed"
            enrichment_plot_error = f"{type(e).__name__}: {e}"
            current_enrichment_plot_files = []
            print(f"[KEGG] Plotting failed: {str(e)}")
    else:
        print(f"\n{'='*70}")
        print(f"STEP 5: KEGG Pathway Enrichment Plotting - SKIPPED")
        print(f"{'='*70}")
        if not de_success:
            print("  Reason: differential expression analysis did not complete")
        elif enrichment_status != "success":
            print(f"  Reason: enrichment status is {enrichment_status}")

    times['kegg_end'] = time.time()

    # ===========================================================================
    # Cleanup and return results
    # ===========================================================================
    # Capture the feature width before releasing X — the success return dict
    # below needs it for num_features, and X (like data_and_analysis_dict and
    # normal_omic_feature/disease_omic_feature/data_dict above) is freed via
    # `del` immediately after its last use rather than left for the frame to
    # release on return.
    n_features = int(X.shape[1]) if X is not None and len(X.shape) > 1 else 0
    del X
    if Y is not None:
        del Y
    gc.collect()

    times['end'] = time.time()

    # Print timing summary
    print(f"\n{'='*70}")
    print(f"WORKFLOW TIMING SUMMARY")
    print(f"{'='*70}")
    print(f"Step 1 - Direct Input:     {times['input_end'] - times['start']:.2f}s")
    print(f"Step 2 - Data Fetch:       {times['fetch_end'] - times['input_end']:.2f}s")
    print(f"Step 3 - Gene Analysis:    {times['gene_end'] - times['fetch_end']:.2f}s")
    print(f"Step 4 - DE Analysis:      {times['de_end'] - times['gene_end']:.2f}s")
    print(f"Step 5 - KEGG Plotting:    {times['kegg_end'] - times['de_end']:.2f}s")
    print(f"{'='*70}")
    print(f"Total Duration:            {times['end'] - times['start']:.2f}s")
    print(f"{'='*70}\n")

    # ===========================================================================
    # Collect all plot paths for UI display and report embedding
    # Returns both absolute paths and relative paths for markdown embedding
    # ===========================================================================
    plot_paths, plots_for_report = collect_plot_outputs(session_dir, de_plot_files, current_enrichment_plot_files)

    # Print summary
    print(f"[Plots] Collected plots for report:")
    print(f"  - Volcano plots: {len(plots_for_report['volcano_plots'])}")
    print(f"  - Enrichment bar plots: {len(plots_for_report['enrichment_bar_plots'])}")
    print(f"  - KEGG pathway plots: {len(plots_for_report['kegg_pathway_plots'])}")
    print(f"  - Total PNG plots: {len(plots_for_report['all_plots'])}")
    print(f"  - HTML interactive: {len(plot_paths)}")

    gc.collect()
    # The two sources build metacells differently; the result names the one that was read
    if settings.DATA_SOURCE == "oca":
        unit_size = "MC2 metacells of the OCA release"
        sample_unit = ("metacell (MC2 aggregate of cells from one donor/sample group of the OCA "
                       "release; cell type is the majority published label of its cells)")
    else:
        unit_size = "about 200 cells each"
        sample_unit = "metacell (SEACells aggregate of about 200 cells of one cell type from one source file)"
    success_message = (f"Successfully retrieved {metadata.shape[0] if metadata is not None else 0} "
                       f"metacells (scRNA-seq; {unit_size})")
    return {
        "success": (analysis_success and de_plots_status != "failed" and enrichment_plot_status != "failed") if de_gated else True,
        "session_dir": session_dir,
        "data_type": "single-cell RNA-seq (scRNA-seq) cohort",
        # num_samples counts these units
        "sample_unit": sample_unit,
        # How the halves were formed and how many genes were discovered and replicated; with
        # it, top_genes_by_fdr and enrichment_top_terms cover replicated genes only
        "discovery_replication": discovery_replication_record,
        "label_column": actual_label,
        "requested_label": label,
        "actual_label": actual_label,
        "label_fallback_message": label_fallback_message,
        "comparison_name": comparison_name if de_gated else None,
        "contrast": contrast,
        "control_source": control_source,
        "control_note": control_note,
        "num_samples": metadata.shape[0] if metadata is not None else 0,
        "num_features": n_features,
        "top_gene_indices": top_gene_indices,
        "top_gene_names": top_gene_names,
        "top_gene_values": top_gene_values,
        "top_genes_by_fdr": top_genes_by_fdr,
        "enrichment_top_terms": enrichment_top_terms,
        "similar_terms": similar_terms,
        "extracted_entities": fetch_dict,
        "retrieval_success": True,
        "analysis_success": analysis_success,
        "de_success": de_success,
        "enrichment_success": enrichment_success,
        "enrichment_status": enrichment_status,
        "enrichment_error": enrichment_error,
        "cohort_diagnostics": cohort_diagnostics,
        "cohort_verdict": (cohort_diagnostics or {}).get("verdict"),
        "kegg_success": kegg_success,
        "plot_success": (de_plots_status == "success" and enrichment_plot_status in ("success", "empty")) if de_gated else None,
        "de_plots_status": de_plots_status,
        "de_plots_error": de_plots_error,
        "enrichment_plot_status": enrichment_plot_status,
        "enrichment_plot_error": enrichment_plot_error,
        "analysis_paths": analysis_paths,
        "plot_paths": plot_paths,  # HTML paths for backward compatibility
        "plots_for_report": plots_for_report,  # Categorized plots with relative paths for embedding
        "message": success_message,
        "timing": {
            "input": times['input_end'] - times['start'],
            "fetch": times['fetch_end'] - times['input_end'],
            "gene_analysis": times['gene_end'] - times['fetch_end'],
            "de_analysis": times['de_end'] - times['gene_end'],
            "kegg_plotting": times['kegg_end'] - times['de_end'],
            "total": times['end'] - times['start']
        }
    }
