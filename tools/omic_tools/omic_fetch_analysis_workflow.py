"""
Omic Fetch and Analysis Workflow

DATA TYPE: This workflow operates on a COHORT of SINGLE-CELL RNA-seq (scRNA-seq)
data drawn from the OmniCellTOSG database. The expression matrix is per-cell
(samples = cells), NOT bulk RNA-seq. Downstream differential expression compares
two cell populations selected by the chosen label column.

This workflow performs:
1. Direct query construction from disease, cell type, organ, tissue, and gender
2. scRNA-seq retrieval using CellTOSGDataLoader with soft matching and an
   HGNC-approved protein-coding gene mapping
3. Differential expression analysis between two groups defined by `label`
   (default: disease vs non-disease; alternative: gender, etc.)
4. KEGG pathway enrichment analysis
5. Enrichment plotting (via R script)
6. Returns top genes and results for agent reflection

When no exact match is found, provides suggestions using:
- Fuzzy matching (difflib SequenceMatcher)
- Substring matching
- BiomedBERT semantic similarity (via microservice)

Based on the working CellTOSGDataLoader example pattern.
"""

from omic_analysis_components import (omic_analysis, omic_analysis_discovery_replication, EnrichrError,
                                      summarize_enrichment)
from cohort_diagnostics import compute_cohort_diagnostics, format_diagnostics_text
from celltosg_runtime_adapter import HGNC_PROTEIN_CODING_REFERENCE, writable_celltosg_root
from donor_sampling import (DEFAULT_SAMPLE_SIZE, disease_key, sample_discovery_replication,
                            sample_known_donor_cohort)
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
import zipfile
from pathlib import Path
from difflib import get_close_matches
import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, List, Tuple

# Add project root to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from utils.path_config import get_path

# Add the OmniCellTOSG directory to path to import the new loader
omnicell_root = get_path('external.omnicell_root', absolute=True)
sys.path.insert(0, omnicell_root)
from CellTOSG_Loader import CellTOSGDataLoader, CellTOSGSubsetBuilder


def read_cohort_metadata(columns=None):
    """The metacell metadata of the configured source: the OCA metacell release when
    paths.yaml sets external.oca_release_root, otherwise OmniCellTOSG."""
    release = oca.release_root()
    if release:
        return oca.read_metadata(release, columns=columns)
    return pd.read_parquet(os.path.join(get_path('external.omnicell_data_root', absolute=True),
                                        "cell_metadata_with_mappings.parquet"), columns=columns)


class _OcaDataset:
    """The attributes omic_fetch_with_new_loader reads from a CellTOSGDataLoader, for a
    cohort read from the OCA metacell release."""
    LABEL_ZERO_LABELS_BY_LABEL_COLUMN = CellTOSGDataLoader.LABEL_ZERO_LABELS_BY_LABEL_COLUMN
    query = CellTOSGSubsetBuilder  # FIELD_ALIAS only; the release has no soft matching

    def __init__(self, data, metadata):
        self.data, self.metadata = data, metadata
        self.labels = metadata  # as the loader's "inference" mode: labels are encoded by the caller


# Global cache for query builder
_query_builder = None

def _get_query_builder():
    """Get or create the global query builder instance."""
    global _query_builder
    if _query_builder is None:
        data_root = get_path('external.omnicell_data_root', absolute=True)
        _query_builder = CellTOSGSubsetBuilder(root=data_root)
    return _query_builder


def get_suggestions(conditions: dict, n_matches: int = 5) -> str:
    """
    Get similar terms from the database for failed query conditions.
    Uses difflib.get_close_matches for fuzzy string matching.
    Returns a formatted message with suggestions.
    """
    query_builder = _get_query_builder()
    # available_conditions() filters include_fields directly against dataframe
    # columns and does NOT apply FIELD_ALIAS (subset_builder.py:67). Resolve here
    # or suggestions come from a column the query never touches.
    field_map = dict(getattr(query_builder, "FIELD_ALIAS", {}))
    field_map.setdefault("tissue_general", "tissue_general")
    suggestions = {}
    
    for field, value in conditions.items():
        resolved = field_map.get(field, field)
        try:
            available = query_builder.available_conditions(include_fields=[resolved], max_uniques=None)
            if resolved in available.get("unique_values", {}):
                values = available["unique_values"][resolved]["values"]
                values_map = {v.lower(): v for v in values}
                matches = get_close_matches(value.lower(), list(values_map.keys()), n=n_matches, cutoff=0.3)
                suggestions[field] = [values_map[m] for m in matches]
        except:
            pass
    
    # Format message
    lines = [f"  {field}: '{conditions[field]}' -> try {sugg}" for field, sugg in suggestions.items() if sugg]
    if lines:
        return "Similar terms in database:\n" + "\n".join(lines)
    return "No similar terms found."


def compress_expression_matrix(npy_path: str) -> bool:
    """
    Compress expression_matrix.npy using lrzip with ZPAQ compression (-z) and remove original.
    This should be called immediately after CellTOSGDataLoader creates the file.
    
    Args:
        npy_path: Path to the expression_matrix.npy file
        
    Returns:
        bool: True if successful, False otherwise
    """
    import subprocess
    import shutil
    
    if not os.path.exists(npy_path):
        return False
    
    lrzip_path = shutil.which('lrzip')
    if not lrzip_path:
        print(f"[Cleanup] lrzip not found, skipping compression of {os.path.basename(npy_path)}")
        return False
    
    try:
        original_size = os.path.getsize(npy_path)
        lrz_path = npy_path + '.lrz'
        
        print(f"[Cleanup] Compressing {os.path.basename(npy_path)} with lrzip ZPAQ...")
        
        cmd = ['lrzip', '-z', '-q', '-o', lrz_path, npy_path]
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode != 0:
            print(f"[Cleanup] lrzip failed: {result.stderr}")
            return False
        
        compressed_size = os.path.getsize(lrz_path)
        os.remove(npy_path)
        
        print(f"[Cleanup] Compressed and removed: {os.path.basename(npy_path)} "
              f"({original_size/(1024*1024):.1f}MB -> {compressed_size/(1024*1024):.1f}MB, "
              f"{compressed_size/original_size*100:.1f}%)")
        return True
        
    except Exception as e:
        print(f"[Cleanup] Error compressing {npy_path}: {e}")
        return False


def compress_and_cleanup_npy_files(session_dir: str, remove_after_zip: bool = True) -> dict:
    """
    Compress large .npy files in session directory using lrzip with ZPAQ compression (-z)
    for extreme compression ratios (~15x for expression matrices).
    
    Args:
        session_dir: Directory containing .npy files to compress
        remove_after_zip: Whether to remove the original .npy files after compression
        
    Returns:
        dict: Summary of compression results
    """
    import subprocess
    import shutil
    
    if not session_dir or not os.path.exists(session_dir):
        return {"success": False, "message": "Session directory not found"}
    
    # Check if lrzip is available
    lrzip_path = shutil.which('lrzip')
    if not lrzip_path:
        print("[Cleanup] lrzip not found, falling back to standard zip compression")
        return _compress_with_zip(session_dir, remove_after_zip)
    
    # Find all .npy files recursively (in case they're in subdirectories)
    npy_files = []
    for root, dirs, files in os.walk(session_dir):
        for f in files:
            if f.endswith('.npy'):
                npy_files.append(os.path.join(root, f))
    
    if not npy_files:
        return {"success": True, "message": "No .npy files to compress", "files_processed": 0}
    
    print(f"[Cleanup] Found {len(npy_files)} .npy files to compress")
    
    results = {
        "success": True,
        "files_processed": 0,
        "total_original_size": 0,
        "total_compressed_size": 0,
        "files": []
    }
    
    for npy_path in npy_files:
        try:
            original_size = os.path.getsize(npy_path)
            results["total_original_size"] += original_size
            
            # Create lrzip file with ZPAQ compression (-z flag)
            lrz_path = npy_path + '.lrz'
            
            print(f"[Cleanup] Compressing {os.path.basename(npy_path)} with lrzip ZPAQ (this may take a few minutes)...")
            
            # Run lrzip with ZPAQ compression (-z) and quiet mode (-q)
            cmd = ['lrzip', '-z', '-q', '-o', lrz_path, npy_path]
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                raise Exception(f"lrzip failed: {result.stderr}")
            
            compressed_size = os.path.getsize(lrz_path)
            results["total_compressed_size"] += compressed_size
            
            file_result = {
                "file": os.path.basename(npy_path),
                "original_size_mb": round(original_size / (1024 * 1024), 2),
                "compressed_size_mb": round(compressed_size / (1024 * 1024), 2),
                "compression_ratio": round(compressed_size / original_size * 100, 1) if original_size > 0 else 0
            }
            results["files"].append(file_result)
            
            # Remove original file if requested
            if remove_after_zip:
                os.remove(npy_path)
                print(f"[Cleanup] Compressed and removed: {os.path.basename(npy_path)} "
                      f"({file_result['original_size_mb']}MB -> {file_result['compressed_size_mb']}MB, "
                      f"{file_result['compression_ratio']}%)")
            else:
                print(f"[Cleanup] Compressed: {os.path.basename(npy_path)} "
                      f"({file_result['original_size_mb']}MB -> {file_result['compressed_size_mb']}MB)")
            
            results["files_processed"] += 1
            
        except Exception as e:
            print(f"[Cleanup] Error processing {npy_path}: {e}")
            results["files"].append({
                "file": os.path.basename(npy_path),
                "error": str(e)
            })
    
    # Summary
    if results["total_original_size"] > 0:
        overall_ratio = round(results["total_compressed_size"] / results["total_original_size"] * 100, 1)
        saved_mb = round((results["total_original_size"] - results["total_compressed_size"]) / (1024 * 1024), 2)
        print(f"[Cleanup] Total: {results['files_processed']} files, "
              f"saved {saved_mb}MB ({100 - overall_ratio}% reduction)")
        results["saved_mb"] = saved_mb
        results["overall_compression_ratio"] = overall_ratio
    
    return results


def _build_labels_from_metadata(metadata, label_col: str, field_alias: dict,
                                priority_labels: set):
    """
    Rebuild a Y vector from an arbitrary metadata column. Used to fall back to
    a different label when the originally requested one has only one class in
    the fetched cohort.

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


# run_casestudy.R CHRY_GENES: the chrY covariate genes
CHRY_GENES = ("UTY", "NLGN4Y", "KDM5D", "ZFY", "USP9Y", "DDX3Y", "EIF1AY")


def keep_genes_detected_in_each_group(X, groups):
    """Columns of the count matrix X with counts in every group, plus the chrY covariate genes.

    The dataset stores a gene a study did not measure as 0. When disease and control
    metacells come from different datasets, no study term can absorb that, so a gene one
    side never measured would look differentially expressed. Detection is counted per group
    rather than per dataset: datasets of a few metacells miss thousands of genes by chance.
    The chrY genes stay because an all-female group lacks them for real.
    """
    values = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
    groups = np.asarray(groups)
    detected = np.all([values[groups == group].sum(axis=0) > 0 for group in np.unique(groups)], axis=0)
    detected |= np.isin(np.asarray(X.columns).astype(str), CHRY_GENES)
    return X.loc[:, detected]


def omic_fetch_with_new_loader(fetch_dict: dict, output_dir: str, label: str = "disease",
                               suspension_type: str = None, sample_size: int = DEFAULT_SAMPLE_SIZE,
                               keep_unknown_donor: bool = False, shared_datasets_only: bool = True,
                               borrow_controls: bool = False, sampling_record: dict = None,
                               discovery_replication: bool = False):
    """
    Fetch single-cell RNA-seq data using the new CellTOSGDataLoader with soft matching.

    With paths.yaml external.oca_release_root set, the cohort is read from the OCA metacell
    release instead (oca_metacell_loader; label "disease" only, no soft matching).

    discovery_replication (label "disease" only) selects the cohort as a discovery half and
    a replication half (donor_sampling.sample_discovery_replication, which replaces
    shared_datasets_only); the returned metadata then has an "analysis_half" column.

    The expression matrix returned is per-cell (scRNA-seq cohort). Y is a binary/
    categorical group assignment derived from `label`.

    Args:
        fetch_dict (dict): Dictionary containing extracted entities (cell type,
            disease, organ, tissue, gender).
        output_dir (str): Directory to save output files.
        label (str): Column used to split samples for downstream differential
            expression. Defaults to "disease" (disease vs non-disease). Other
            valid choices include "gender" (female vs male) and "cell_type".
        suspension_type (str): Optional 'cell' or 'nucleus'. Default None keeps
            current behaviour (no protocol filter). When set, constrains both
            the disease and control arms to a single assay protocol.
        sample_size (int): Maximum metacells per disease/control group. Each
            group maximizes donor coverage, then fills in rounds across donors;
            use all known-donor metacells if fewer than the limit are available.
        keep_unknown_donor (bool): Default False excludes metacells without a
            usable donor ID from disease comparisons. True keeps them, for studies
            that record no donor IDs (e.g. PDAC GSE202051).
        shared_datasets_only (bool): Default True draws both groups of a disease
            comparison only from datasets that hold eligible disease and control
            metacells (see donor_sampling.sample_known_donor_cohort).
        borrow_controls (bool): Default False. True draws both groups from every
            dataset when the shared datasets fall short of the minimum (see
            donor_sampling.sample_known_donor_cohort); the matrix then keeps only
            genes detected in each group (keep_genes_detected_in_each_group).
        sampling_record (dict): Optional; receives the disease comparison's sampling
            summary (donor_sampling.json), including "control_source".

    A disease comparison with fewer than donor_sampling.MIN_METACELLS_PER_GROUP
    eligible metacells in either group retrieves nothing.

    Returns:
        tuple: (X, Y, metadata, similar_terms, retrieval_success)
    """
    if sample_size < 1:
        raise ValueError("sample_size must be a positive integer")
    data_root = get_path('external.omnicell_data_root', absolute=True)

    cell_type = fetch_dict.get("cell type", None)
    disease_name = fetch_dict.get("disease", None)
    organ = fetch_dict.get("organ", None)
    tissue = fetch_dict.get("tissue", None)
    gender = fetch_dict.get("gender", None)
    control_cell_type = fetch_dict.get("control cell type", None)
    disease_cell_label = fetch_dict.get("disease cell label", None)

    print(f"\n{'='*60}")
    print(f"[Omic Fetch] Starting scRNA-seq data retrieval")
    print(f"  Cell type: {cell_type}")
    if control_cell_type or disease_cell_label:
        print(f"  Control cell type: {control_cell_type}; disease cell label: {disease_cell_label}")
    print(f"  Disease: {disease_name}")
    print(f"  Organ: {organ}")
    print(f"  Tissue: {tissue}")
    print(f"  Gender: {gender}")
    print(f"  Label column: {label}")
    print(f"{'='*60}\n")

    conditions = {}
    if cell_type:
        conditions["cell_type"] = cell_type
    if disease_name:
        conditions["disease"] = disease_name
    if organ:
        conditions["tissue_general"] = organ
    if tissue:
        conditions["tissue"] = tissue
    # Only filter by gender if it's a query condition AND we're not
    # using gender as the label column (otherwise filtering by one gender would
    # leave only one group).
    if gender and label != "gender":
        # The loader resolves condition keys through FIELD_ALIAS, which knows
        # "sex" (-> sex_normalized) but not "gender".
        conditions["sex"] = gender
    if suspension_type and conditions:
        # Whole-cell and single-nucleus profiles are not interchangeable. Setting
        # this constrains BOTH arms, because the loader applies query conditions
        # to the control group as well. suspension_type is a co-constraint on an
        # existing query, not a standalone filter -- unlike organ/disease/
        # cell_type/tissue/gender, it does not pin down a biological subset by
        # itself, so it must not by itself satisfy the empty-conditions guard
        # below (that would fetch the entire metadata table restricted only by
        # protocol, for both the "disease" and "normal" arms).
        conditions["suspension_type"] = suspension_type

    oca_root = oca.release_root()
    if not conditions:
        save_query_value_lists(
            read_cohort_metadata(columns=["disease_BMG_name", "CMT_name"]),
            output_dir, disease=disease_name, cell_type=cell_type,
        )
        print("[Omic Fetch] No valid query conditions provided")
        return None, None, None, {}, False, label, None, None

    # Resolve task and label_column from the user-supplied label argument.
    # Disease comparisons select known-donor case and normal pools before
    # extraction. Other label tasks retain the loader's existing sampling.
    label = (label or "disease").lower()
    valid_labels = {"disease", "gender", "cell_type"}
    if label not in valid_labels:
        print(f"[Omic Fetch] Unknown label '{label}', falling back to 'disease'")
        label = "disease"

    # This module's public vocabulary says "gender"; the loader's TASK_CONFIG and
    # LABEL_ZERO_LABELS_BY_LABEL_COLUMN say "sex". Translate at the boundary only,
    # so `actual_label` and the report naming below keep using "gender".
    _LOADER_LABEL = {"gender": "sex"}
    task = _LOADER_LABEL.get(label, label)
    label_column = task

    try:
        all_metadata = read_cohort_metadata()
        save_query_value_lists(
            all_metadata, output_dir, disease=disease_name, cell_type=cell_type,
        )
        sampled_metadata = sampling_summary = None
        loader_conditions = conditions
        loader_sample_size = sample_size
        if task == "disease":
            sampling_options = dict(
                sample_size=sample_size, random_state=42, keep_unknown_donor=keep_unknown_donor,
                control_cell_type=control_cell_type, disease_cell_label=disease_cell_label,
                borrow_controls=borrow_controls)
            if discovery_replication:
                sampled_metadata, sampling_summary = sample_discovery_replication(
                    all_metadata, conditions, CellTOSGSubsetBuilder.FIELD_ALIAS, **sampling_options)
            else:
                sampled_metadata, sampling_summary = sample_known_donor_cohort(
                    all_metadata, conditions, CellTOSGSubsetBuilder.FIELD_ALIAS,
                    shared_datasets_only=shared_datasets_only, **sampling_options)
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
            if sampled_metadata is None:
                raise ValueError("The OCA metacell release is read for label='disease' only")
            sampled_metadata = sampled_metadata.reset_index(drop=True)
            counts, gene_axis = oca.load_expression(
                oca_root, sampled_metadata,
                oca.approved_protein_coding_symbols(HGNC_PROTEIN_CODING_REFERENCE))
            sampled_metadata.to_csv(os.path.join(output_dir, "selected_metacells.tsv"), sep="\t", index=False)
            with open(os.path.join(output_dir, "gene_axis.json"), "w", encoding="utf-8") as handle:
                json.dump(gene_axis, handle, indent=2)
            print(f"[Omic Fetch] OCA release: {gene_axis['files_read']:,} files; "
                  f"genes per dataset: {gene_axis['genes_per_dataset']}")
            dataset = _OcaDataset(counts, sampled_metadata)
        else:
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

        # Capture loader constants before we delete `dataset` — needed for label fallback.
        field_alias = dict(dataset.query.FIELD_ALIAS)
        priority_by_task = dict(type(dataset).LABEL_ZERO_LABELS_BY_LABEL_COLUMN)
        # The fallback candidates below use this module's "gender" wording, while
        # both loader dicts are keyed "sex". Alias so the column lookup in
        # _build_labels_from_metadata and the priority-set lookup both resolve.
        field_alias.setdefault("gender", field_alias.get("sex", "sex_normalized"))
        priority_by_task.setdefault("gender", priority_by_task.get("sex", set()))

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

        # -----------------------------------------------------------------
        # Label fallback: if the requested label only has one non-empty
        # class in this cohort, try the alternative label(s) before giving
        # up on DE. This commonly happens when a disease query returns
        # only one sex, or when stratified balancing failed to find
        # matched normals.
        # -----------------------------------------------------------------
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
        # so DE gets a usable Y before the fallback logic below ever considers
        # switching to a different label.
        if metadata is not None and not isinstance(Y, np.ndarray):
            encoded = _build_labels_from_metadata(
                metadata, label, field_alias, priority_by_task.get(label, set())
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
        has_two_groups = sum(1 for c in current_counts.values() if c > 0) >= 2
        print(f"[Label Check] label='{label}' class counts: {current_counts}")

        if not has_two_groups and metadata is not None:
            fallback_candidates = [c for c in ("disease", "gender", "cell_type") if c != label]
            print(f"[Label Fallback] label='{label}' has <2 classes; trying {fallback_candidates}")
            for alt in fallback_candidates:
                result = _build_labels_from_metadata(
                    metadata, alt, field_alias, priority_by_task.get(alt, set())
                )
                if result is None:
                    print(f"[Label Fallback]   '{alt}': not viable (<2 classes)")
                    continue
                Y_new, _mapping, alt_counts, valid_mask = result
                # Subset X/Y/metadata to rows with a usable alt label
                X = X[valid_mask]
                Y = Y_new[valid_mask]
                metadata = metadata[valid_mask].reset_index(drop=True)
                actual_label = alt
                label_mapping = _mapping
                fallback_message = (
                    f"Requested label='{label}' had only one non-empty class in this cohort "
                    f"(counts={current_counts}); fell back to label='{alt}' with class counts {alt_counts}."
                )
                print(f"[Label Fallback]   '{alt}': SELECTED ({alt_counts})")
                break
            else:
                fallback_message = (
                    f"Requested label='{label}' has only one non-empty class in this cohort "
                    f"(counts={current_counts}); no alternative label among "
                    f"{fallback_candidates} yielded 2+ groups either. Differential expression will be skipped."
                )
                print(f"[Label Fallback] {fallback_message}")

        # Immediately compress and remove expression_matrix.npy (large file ~4GB)
        # expression_matrix_path = os.path.join(output_dir, "expression_matrix.npy")
        # if os.path.exists(expression_matrix_path):
        #     compress_expression_matrix(expression_matrix_path)

        if sampling_summary is not None:
            # Not for the OCA release: it never stores an unmeasured gene (load_expression)
            if (sampling_summary.get("control_source") == "other_datasets" and actual_label == "disease"
                    and Y is not None and len(Y) == X.shape[0] and not oca_root):
                genes_before = X.shape[1]
                X = keep_genes_detected_in_each_group(X, Y)
                sampling_summary["gene_filter"] = {
                    "rule": "detected in each group (chrY covariate genes kept)",
                    "genes_before": int(genes_before), "genes_kept": int(X.shape[1])}
                print(f"[Omic Fetch] Genes detected in each group: {X.shape[1]:,} of {genes_before:,}")
                with open(os.path.join(output_dir, "donor_sampling.json"), "w", encoding="utf-8") as handle:
                    json.dump(sampling_summary, handle, indent=2)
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

# Optional rule for the genes handed on (off unless this variable is "1"): a replicated gene without
# a single count in the disease group of both halves is not handed on. Its mean-ratio fold change is
# minus infinity, and where the disease profiles come from one study it is a gene that study did not
# report. The rule changes only top_genes_by_fdr; every result file keeps the gene.
HANDOVER_REQUIRE_DISEASE_COUNTS = "OCA_HANDOVER_REQUIRE_DISEASE_COUNTS"
GENES_NOT_HANDED_ON_FILE = "genes_not_handed_on.csv"


def genes_without_disease_counts(both):
    """Genes of discovery_replication_genes.csv (indexed by Gene) whose mean-ratio fold change is
    minus infinity in both halves: no disease sample of the cohort has a count."""
    absent = np.isneginf(both["discovery_log2_fold_change"]) & np.isneginf(both["replication_log2_fold_change"])
    return set(both.index[absent])


def handover_genes(gene_file, replicated, require_disease_counts=None):
    """The first TOP_K_GENES genes of significant_genes_by_fdr.csv with their statistics: the genes
    handed to the later agents. For replicated genes the statistics are the replication half's, and
    the tested direction and the discovery half's statistics are added. With require_disease_counts
    (default: the HANDOVER_REQUIRE_DISEASE_COUNTS variable), genes without disease counts are skipped
    and written, with the rank they had, to GENES_NOT_HANDED_ON_FILE beside gene_file."""
    if require_disease_counts is None:
        require_disease_counts = os.getenv(HANDOVER_REQUIRE_DISEASE_COUNTS) == "1"
    gene_df = read_de_results(gene_file)
    both = None
    if replicated and (require_disease_counts or len(gene_df)):
        both = pd.read_csv(os.path.join(os.path.dirname(gene_file),
                                        "discovery_replication_genes.csv")).set_index("Gene")
    if require_disease_counts and both is not None:
        absent = gene_df["Name"].astype(str).isin(genes_without_disease_counts(both))
        skipped = gene_df[absent].copy()
        skipped.insert(0, "rank", skipped.index + 1)
        skipped.to_csv(os.path.join(os.path.dirname(gene_file), GENES_NOT_HANDED_ON_FILE), index=False)
        gene_df = gene_df[~absent].reset_index(drop=True)
    top_genes = []
    for idx, row in gene_df.head(TOP_K_GENES).iterrows():
        top_genes.append({
            "rank": idx + 1,
            "gene_name": str(row['Name']),
            "log2_fold_change": float(row['log2_fold_change']) if 'log2_fold_change' in row else None,
            "FDR": float(row['FDR']) if 'FDR' in row else None,
            "p_value": float(row['p_value']) if 'p_value' in row else None,
            "effect_size": float(row['effect_size']) if 'effect_size' in row else None,
        })
    if replicated and top_genes:
        # Replicated genes: the statistics above are the replication half's. Add the tested
        # direction (limma's, which the mean-ratio fold change can contradict) and the discovery
        # half's statistics.
        for gene in top_genes:
            row = both.loc[gene["gene_name"]]
            gene["direction"] = str(row["direction"])
            gene["discovery_log2_fold_change"] = float(row["discovery_log2_fold_change"])
            gene["discovery_p_value"] = float(row["discovery_p_value"])
            gene["discovery_FDR"] = float(row["discovery_FDR"])
    return top_genes

def omic_fetch_analysis_workflow(*, disease=None, cell_type=None, organ=None,
                                 tissue=None, gender=None, control_cell_type=None,
                                 disease_cell_label=None, session_dir=None,
                                 enable_differential_expression=True, enable_plotting=True,
                                 label="disease", suspension_type=None, sample_size=DEFAULT_SAMPLE_SIZE,
                                 keep_unknown_donor=False, shared_datasets_only=True,
                                 borrow_controls=False, discovery_replication=True,
                                 r_timeout=3600, enrichment_timeout=60, enrichment_databases=None):
    """
    Perform the complete single-cell omic analysis workflow.

    NOTE: This pipeline analyzes a COHORT of single-cell RNA-seq (scRNA-seq)
    data from OmniCellTOSG. Samples are metacells (SEACells aggregates of about
    200 cells of one cell type from one source file), not single cells, donors
    or bulk libraries.

    Query the cohort with direct, keyword-only parameters (disease, cell_type,
    etc.). Keyword-only input prevents retired free-text positional calls from
    being silently reinterpreted as disease queries.

    Args:
        disease, cell_type, organ, tissue, gender: Direct query parameters
        control_cell_type: Cell type of the normal group when it differs from the
            disease group's cell_type (label="disease" only).
        disease_cell_label: Original source-study label the disease cells must
            also carry, e.g. "Malignant epithelial cell" (label="disease" only).
        session_dir: Directory to save all outputs (REQUIRED)
        enable_differential_expression: Run DE analysis (default True)
        enable_plotting: Run R plotting script (default True)
        r_timeout: Maximum duration in seconds for each R invocation.
        enrichment_timeout: Timeout for each Enrichr HTTP request.
        enrichment_databases: Optional library subset; None retains existing defaults.
        label: Column used to define the two groups for differential expression.
            Defaults to "disease" (known-donor disease vs normal pools).
            Set to "gender" to compare female vs male within the
            queried subset, or "cell_type" for cell-type-stratified analyses.
        suspension_type: Optional 'cell' or 'nucleus'. Default None keeps current
            behaviour. Assay protocol is confounded with disease status in several
            cohorts (breast_cancer is 73% whole-cell in normal vs 81% nucleus in
            disease); setting this constrains both arms to one protocol.
        sample_size: Maximum metacells per disease/control group (default 1000).
            Maximize donor coverage, then fill in rounds. Use all known-donor
            metacells in a group if fewer than the limit are available.
        keep_unknown_donor: Default False excludes metacells without a usable
            donor ID from disease comparisons; True keeps them (see
            donor_sampling.sample_known_donor_cohort).
        shared_datasets_only: Default True compares disease and normal metacells
            only within datasets that hold both groups (label="disease" only).
            Either group having fewer than donor_sampling.MIN_METACELLS_PER_GROUP
            eligible metacells stops the run before any analysis.
        borrow_controls: Default False. True is the fallback when no dataset holds
            enough of both groups: disease and normal metacells then come from every
            dataset, the DE model has no dataset term (it would be the disease
            contrast itself), only genes detected in each group are tested, and
            the result's `control_source` is "other_datasets" with a `control_note`.
        discovery_replication: Default True (label="disease" only). The cohort is
            divided into a discovery half and a replication half that share no person
            (donor_sampling.sample_discovery_replication), limma runs in each half, and
            the result is the genes the replication half confirms
            (discovery_replication.replicate): the significant-gene files, the top
            genes and the enrichment hold replicated genes only. A cohort that cannot
            be divided returns no result. False analyses the cohort as one group pair.
    """
    times = {}
    times['start'] = time.time()
    if sample_size < 1:
        raise ValueError("sample_size must be a positive integer")
    if (control_cell_type or disease_cell_label) and (label or "disease").lower() != "disease":
        raise ValueError("control_cell_type and disease_cell_label apply only to label='disease'")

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
    if tissue is not None:
        fetch_dict["tissue"] = tissue
    if gender is not None:
        fetch_dict["gender"] = gender
    if control_cell_type is not None:
        fetch_dict["control cell type"] = control_cell_type
    if disease_cell_label is not None:
        fetch_dict["disease cell label"] = disease_cell_label

    if not fetch_dict:
        save_query_value_lists(read_cohort_metadata(columns=["disease_BMG_name", "CMT_name"]), session_dir)
        print("[Input] No input provided.")
        return {
            "success": False,
            "message": "No input provided.",
            "similar_terms": {},
            "extracted_entities": {},
            "retrieval_success": False,
            "timing": {"total": 0.0}
        }

    print(f"[Input] Direct parameters: {fetch_dict}")
    times['input_end'] = time.time()
    
    # ===========================================================================
    # STEP 2: Data Retrieval
    # ===========================================================================
    print(f"\n{'='*70}")
    print(f"STEP 2: Data Retrieval with Soft Matching")
    print(f"{'='*70}")
    
    sampling_record = {}
    fetch_options = {"borrow_controls": True, "sampling_record": sampling_record} if borrow_controls else {}
    discovery_replication = bool(discovery_replication) and (label or "disease").lower() == "disease"
    if discovery_replication:
        fetch_options |= {"discovery_replication": True, "sampling_record": sampling_record}
    (X, Y, metadata, similar_terms, retrieval_success,
     actual_label, label_fallback_message, label_mapping) = omic_fetch_with_new_loader(
        fetch_dict, session_dir, label=label, suspension_type=suspension_type,
        sample_size=sample_size, keep_unknown_donor=keep_unknown_donor,
        shared_datasets_only=shared_datasets_only, **fetch_options,
    )
    control_source = sampling_record.get("control_source")
    control_note = None
    if control_source == "other_datasets":
        control_note = ("No study holds enough metacells of both groups, so the normal metacells come from "
                        "other studies than the disease metacells: disease and study effects cannot be "
                        "separated, and the differentially expressed genes are exploratory.")
    # Discovery and replication: which half each metacell belongs to (None without the protocol)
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

    if actual_label != label:
        print(f"\n[Label] Requested '{label}' but using '{actual_label}' for DE.")
    if label_fallback_message:
        print(f"[Label] {label_fallback_message}")
    
    if not retrieval_success or X is None:
        print(f"\n{'='*70}")
        print(f"WORKFLOW: No matching data found - Generating suggestions")
        print(f"{'='*70}")
        
        # Build conditions dict for suggestions
        conditions_for_matching = {}
        if fetch_dict.get("disease"):
            conditions_for_matching["disease"] = fetch_dict["disease"]
        if fetch_dict.get("cell type"):
            conditions_for_matching["cell_type"] = fetch_dict["cell type"]
        if fetch_dict.get("organ"):
            conditions_for_matching["tissue_general"] = fetch_dict["organ"]
        
        suggestions_message = ""
        # The suggestion engine searches OmniCellTOSG's vocabulary, not the OCA release's
        if conditions_for_matching and not oca.release_root():
            try:
                suggestions_message = get_suggestions(conditions_for_matching, n_matches=5)
                print(suggestions_message)
            except Exception as e:
                suggestions_message = f"Could not generate suggestions: {e}"
        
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
            "suggestions": suggestions_message,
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
    # STEP 4: Differential Expression Analysis (label-driven)
    # ===========================================================================
    disease_name = fetch_dict.get("disease", None)
    analysis_success = False
    de_success = False
    enrichment_success = False
    enrichment_status = "not_run"
    enrichment_error = None
    de_plots_status = "not_run" if enable_plotting else "skipped"
    de_plots_error = None
    de_plot_files = []
    analysis_paths = None
    top_genes_by_fdr = []
    enrichment_top_terms = {}
    cohort_diagnostics = None
    diagnostics_text = ""

    # Build a comparison name used for output directory / plot titles.
    # For label="disease" this stays as the disease string (back-compat);
    # for other labels we use a "<scope>_by_<label>" tag.
    if actual_label == "disease":
        comparison_name = disease_name or "comparison"
    elif actual_label == "gender":
        scope = disease_name or fetch_dict.get("organ") or fetch_dict.get("cell type") or "cohort"
        comparison_name = f"{scope}_by_gender"
    else:
        comparison_name = f"{disease_name or 'cohort'}_by_{actual_label}"

    # DE runs whenever two non-empty classes exist. The old disease-specific
    # gate is superseded: label collapsing now guarantees a meaningful class 0,
    # and select_contrast names exactly what is being compared.
    contrast = None
    if enable_differential_expression and Y is not None:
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
                # (e.g. "normal" for disease, "female" for gender — see
                # CellTOSGDataLoader.LABEL_ZERO_LABELS_BY_LABEL_COLUMN).
                normal_omic_feature = X[Y == contrast["ref_class"]]
                disease_omic_feature = X[Y == contrast["alt_class"]]

                data_dict = {
                    "normal_omic_feature": normal_omic_feature,
                    "disease_omic_feature": disease_omic_feature,
                    "omic_label": Y,
                    # chrY expression covariate for sex imbalance, except when sex is the contrast
                    "adjust_chrY": actual_label != "gender",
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
                        keep_unknown_donor=keep_unknown_donor,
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
                    analysis_options = dict(
                        enable_plotting=enable_plotting,
                        session_dir=session_dir,
                        gene_names=gene_names,
                        diagnostics_text=diagnostics_text,
                        ref_label=contrast["ref_name"],
                        alt_label=contrast["alt_name"],
                        input_scale="linear_cp10k",
                        r_timeout=r_timeout,
                        enrichment_timeout=enrichment_timeout,
                        enrichment_databases=enrichment_databases,
                    )
                    if halves is not None:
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
                            comparison_name, half_data, **analysis_options)
                        discovery_replication_record = {
                            **{key: sampling_record.get("design", {}).get(key)
                               for key in ("route", "disease_split", "control_split")},
                            # Metacells and persons analysed per half (fewer than the design's when sampled down)
                            "halves": analysed_halves(sampling_record),
                            **data_and_analysis_dict["discovery_replication"],
                            # discovery_replication/discovery_vs_replication_log2fc.png (None if not drawn)
                            "figure": data_and_analysis_dict.get("discovery_replication_figure")}
                    else:
                        data_and_analysis_dict = omic_analysis(comparison_name, data_dict, **analysis_options)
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
                        top_genes_by_fdr = handover_genes(gene_file, replicated=halves is not None)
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
        if not enable_differential_expression:
            print("  Reason: disabled by parameter")
        elif Y is not None and contrast is None:
            print("  Reason: fewer than two non-empty classes after label collapsing")
        elif Y is None:
            print("  Reason: no labels available")
        if label_fallback_message:
            print(f"  Label fallback note: {label_fallback_message}")
    
    times['de_end'] = time.time()
    
    # ===========================================================================
    # STEP 5: KEGG Enrichment Plotting (via R script)
    # ===========================================================================
    kegg_success = False
    enrichment_plot_status = "not_run" if enable_plotting else "skipped"
    enrichment_plot_error = None
    current_enrichment_plot_files = []
    if enable_plotting and enrichment_status in ("empty", "skipped"):
        enrichment_plot_status = "empty"
    
    if enable_plotting and analysis_success and enrichment_status == "success" and analysis_paths:
        print(f"\n{'='*70}")
        print(f"STEP 5: KEGG Pathway Enrichment Plotting")
        print(f"{'='*70}")
        
        try:
            enrichment_dir = analysis_paths.get('enrichment_results_dir', '')
            manifest = render_enrichment_plots(
                get_path('enrichment.kegg_script', absolute=True), session_dir,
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
        if not enable_plotting:
            print("  Reason: disabled by parameter")
        elif not de_success:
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
    
    # ===========================================================================
    # Compress and cleanup large .npy files in background (don't block workflow)
    # ===========================================================================
    # import threading
    
    # def background_cleanup():
    #     print(f"\n[Cleanup] Background thread: Compressing .npy files in {session_dir}...")
    #     cleanup_result = compress_and_cleanup_npy_files(session_dir, remove_after_zip=True)
    #     print(f"[Cleanup] Background thread: Completed - {cleanup_result.get('files_processed', 0)} files processed")
    
    # cleanup_thread = threading.Thread(target=background_cleanup, daemon=True)
    # cleanup_thread.start()
    # print(f"[Cleanup] Started background compression thread (not blocking workflow)")
    
    gc.collect()
    # The two sources build metacells differently; the result names the one that was read
    if oca.release_root():
        unit_size = "MC2 metacells of the OCA release"
        sample_unit = ("metacell (MC2 aggregate of cells from one donor/sample group of the OCA "
                       "release; cell type is the majority published label of its cells)")
    else:
        unit_size = "about 200 cells each"
        sample_unit = "metacell (SEACells aggregate of about 200 cells of one cell type from one source file)"
    success_message = (f"Successfully retrieved {metadata.shape[0] if metadata is not None else 0} "
                       f"metacells (scRNA-seq; {unit_size})")
    if label_fallback_message:
        success_message = f"{success_message}. NOTE: {label_fallback_message}"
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
        "plot_success": (de_plots_status == "success" and enrichment_plot_status in ("success", "empty")) if enable_plotting and de_gated else None,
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


# ==============================================================================
# CLI INTERFACE FOR DIRECT TESTING
# ==============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Omic Fetch and Analysis Workflow - Direct Testing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze lung cancer with organ filter (recommended)
  python omic_fetch_analysis_workflow.py --disease "lung adenocarcinoma" --organ "lung" --session-id "lung_cancer_test"
  
  # Analyze Alzheimer's disease
  python omic_fetch_analysis_workflow.py --disease "Alzheimer's Disease" --organ "brain" --cell-type "astrocyte" --session-id "alzheimer_test"
  
  # Analyze specific cell type
  python omic_fetch_analysis_workflow.py --cell-type "microglial cell" --organ "brain" --session-id "microglia_test"
  
  # Combination query
  python omic_fetch_analysis_workflow.py --disease "pancreatic ductal adenocarcinoma" --organ "pancreas" --cell-type "acinar cell" --session-id "pdac_acinar"
  
  # Run full test suite
  python omic_fetch_analysis_workflow.py --run-tests
        """
    )
    
    parser.add_argument("--disease", type=str, help="Disease name, matched against the disease_BMG_name column "
             "ignoring case and a possessive 's (e.g. 'lung adenocarcinoma', \"Alzheimer's Disease\"). A near-miss "
             "returns 0 samples and prints the closest valid alternatives.")
    parser.add_argument("--cell-type", type=str, help="Cell type, matched EXACTLY against the CMT_name column "
             "(e.g. 'microglial cell', 'CD4-positive, alpha-beta T cell').")
    parser.add_argument("--organ", type=str, help="Organ filter for memory efficiency (e.g., 'lung', 'brain')")
    parser.add_argument("--tissue", type=str, help="Specific tissue filter")
    parser.add_argument("--label", type=str, default="disease",
                        choices=["disease", "gender", "cell_type"],
                        help="Label column used for the DE comparison (default: 'disease' for disease-vs-normal)")
    parser.add_argument("--session-id", type=str, default="test_session", help="Session ID for output directory")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE,
                        help=f"Maximum metacells per disease/control group; maximize donor coverage, then fill in rounds; use all if fewer are available (default: {DEFAULT_SAMPLE_SIZE})")
    parser.add_argument("--no-de", action="store_true", help="Skip differential expression analysis")
    parser.add_argument("--no-plot", action="store_true", help="Skip plotting")
    parser.add_argument("--run-tests", action="store_true", help="Run the full test suite")
    
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be a positive integer")
    
    # Get sessions base directory
    sessions_base = get_path('sessions.base', absolute=True, create=True)
    
    if args.run_tests:
        # =====================================================================
        # FULL TEST SUITE
        # =====================================================================
        print("\n" + "="*80)
        print("OMIC FETCH AND ANALYSIS WORKFLOW - TEST SUITE")
        print("="*80)
        
        TEST_SESSION_DIR = os.path.join(sessions_base, 'test_suite')
        os.makedirs(TEST_SESSION_DIR, exist_ok=True)
        print(f"Test session directory: {TEST_SESSION_DIR}")
        
        # Test configurations
        TESTS = [
            {"name": "lung_adenocarcinoma", "disease": "lung adenocarcinoma", "organ": "lung"},
            # INTENTIONAL near-miss: "Alzheimers disease" matches no disease_BMG_name
            # value, even with the possessive ignored ("Alzheimer's Disease" and
            # "Alzheimer disease" both match). This case exists to
            # exercise the no-match path and assert the suggestion engine offers a
            # queryable alternative. Do not "correct" it -- doing so deletes the
            # only coverage of that path.
            {"name": "alzheimer_disease", "disease": "Alzheimers disease", "organ": "brain"},
            {"name": "breast_cancer", "disease": "breast cancer", "organ": "breast"},
            {"name": "leukemia", "disease": "leukemia"},
            {"name": "microglia_brain", "cell_type": "microglial cell", "organ": "brain"},
        ]
        
        all_results = []
        
        for test in TESTS:
            test_name = test.pop("name")
            print(f"\n{'='*60}")
            print(f"TEST: {test_name}")
            print(f"Parameters: {test}")
            print(f"{'='*60}")
            
            test_output_dir = os.path.join(TEST_SESSION_DIR, test_name)
            os.makedirs(test_output_dir, exist_ok=True)
            
            try:
                result = omic_fetch_analysis_workflow(
                    session_dir=test_output_dir,
                    enable_differential_expression=True,
                    enable_plotting=True,
                    sample_size=args.sample_size,
                    **test
                )
                
                success = result.get('success', False)
                num_samples = result.get('num_samples', 0)
                
                print(f"Result: {'SUCCESS' if success else 'FAILED'}")
                print(f"  Samples: {num_samples}")
                print(f"  DE Analysis: {result.get('analysis_success', False)}")
                print(f"  KEGG Plot: {result.get('kegg_success', False)}")
                print(f"  Plot files: {len(result.get('plot_paths', []))}")
                
                all_results.append({
                    "test": test_name,
                    "success": success,
                    "samples": num_samples,
                    "de_success": result.get('analysis_success', False),
                    "kegg_success": result.get('kegg_success', False),
                    "plots": len(result.get('plot_paths', [])),
                    "time": result.get('timing', {}).get('total', 0)
                })
                
            except Exception as e:
                print(f"ERROR: {e}")
                all_results.append({
                    "test": test_name,
                    "success": False,
                    "samples": 0,
                    "de_success": False,
                    "kegg_success": False,
                    "plots": 0,
                    "time": 0
                })
            
            gc.collect()
        
        # Print summary
        print("\n" + "="*80)
        print("TEST SUMMARY")
        print("="*80)
        summary_df = pd.DataFrame(all_results)
        print(summary_df.to_string(index=False))
        
        summary_path = os.path.join(TEST_SESSION_DIR, "test_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"\nSummary saved to: {summary_path}")
        
    else:
        # =====================================================================
        # SINGLE RUN MODE
        # =====================================================================
        if not args.disease and not args.cell_type:
            parser.print_help()
            print("\nError: Provide at least --disease or --cell-type")
            sys.exit(1)
        
        # Create session directory
        session_dir = os.path.join(sessions_base, args.session_id)
        os.makedirs(session_dir, exist_ok=True)
        
        print("\n" + "="*80)
        print("OMIC FETCH AND ANALYSIS WORKFLOW")
        print("="*80)
        print(f"Session ID: {args.session_id}")
        print(f"Session Directory: {session_dir}")
        print(f"Disease: {args.disease}")
        print(f"Cell Type: {args.cell_type}")
        print(f"Organ: {args.organ}")
        print(f"Tissue: {args.tissue}")
        print(f"DE Analysis: {not args.no_de}")
        print(f"Plotting: {not args.no_plot}")
        print("="*80 + "\n")
        
        # Build parameters
        params = {
            "session_dir": session_dir,
            "enable_differential_expression": not args.no_de,
            "enable_plotting": not args.no_plot,
            "label": args.label,
            "sample_size": args.sample_size,
        }
        
        if args.disease:
            params["disease"] = args.disease
        if args.cell_type:
            params["cell_type"] = args.cell_type
        if args.organ:
            params["organ"] = args.organ
        if args.tissue:
            params["tissue"] = args.tissue

        # Run the workflow
        result = omic_fetch_analysis_workflow(**params)
        
        # Print results
        print("\n" + "="*80)
        print("RESULTS")
        print("="*80)
        print(f"Success: {result.get('success', False)}")
        print(f"Data Type: {result.get('data_type', 'unknown')}")
        print(f"Requested Label: {result.get('requested_label')}")
        print(f"Actual Label: {result.get('actual_label')}")
        if result.get('label_fallback_message'):
            print(f"Label Fallback: {result.get('label_fallback_message')}")
        print(f"Comparison Name: {result.get('comparison_name')}")
        print(f"Samples Retrieved: {result.get('num_samples', 0)}")
        print(f"DE Analysis Success: {result.get('analysis_success', False)}")
        print(f"KEGG Plotting Success: {result.get('kegg_success', False)}")
        
        if result.get('top_genes_by_fdr'):
            print(f"\nTop 10 Genes by FDR:")
            for i, gene in enumerate(result.get('top_genes_by_fdr', [])[:10], 1):
                print(f"  {i}. {gene}")
        
        if result.get('plot_paths'):
            print(f"\nGenerated Plots ({len(result.get('plot_paths', []))}):")
            for p in result.get('plot_paths', []):
                print(f"  - {os.path.basename(p)}")
        
        if result.get('timing'):
            print(f"\nTiming:")
            for step, duration in result.get('timing', {}).items():
                print(f"  {step}: {duration:.2f}s")
        
        print(f"\nAll outputs saved to: {session_dir}")
        print("="*80)
