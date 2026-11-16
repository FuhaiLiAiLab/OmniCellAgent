"""Read metacells from the OCA metacell release (MC2 metacells, one h5ad per group).

The release keeps the OmniCellTOSG metadata column names (CMT_name, disease_BMG_name,
tissue_general, donor_id, dataset_id, matrix_file_path, matrix_row_idx), so cohorts are
chosen by donor_sampling as before. Only the expression storage differs: raw summed counts
in <release>/groups/<study>/<group>/metacell_counts.h5ad, each study on its own gene axis,
instead of .npy parts on the BMG gene axis.

The omic tool reads this release when configs/paths.yaml sets external.oca_release_root,
and OmniCellTOSG (external.omnicell_data_root) otherwise.
"""

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from utils.path_config import get_path

METADATA_FILE = "OCA_METACELL_METADATA.csv.gz"


def release_root():
    """The configured OCA release folder, or None when the tool reads OmniCellTOSG."""
    try:
        return get_path("external.oca_release_root", absolute=True)
    except KeyError:
        return None


@lru_cache(maxsize=1)
def _omnicelltosg_cell_type_names():
    """CMT_id -> CMT_name of the configured OmniCellTOSG release, or {} when it cannot be read."""
    try:
        table = pd.read_parquet(
            Path(get_path("external.omnicell_data_root", absolute=True)) / "cell_metadata_with_mappings.parquet",
            columns=["CMT_id", "CMT_name"]).dropna().drop_duplicates()
    except (KeyError, OSError):
        return {}
    return dict(zip(table["CMT_id"].astype(str), table["CMT_name"].astype(str)))


def harmonized_cell_type_names(cmt_id, cmt_name):
    """One cell-type name per CMT ID, in OmniCellTOSG's vocabulary.

    The release names many CMT IDs by a composite of source labels ("macrophage;
    macrophage:monocyte-derived;macrophage:1"), and some IDs by more than one name;
    OmniCellTOSG v3 gives each ID one name ("macrophage"), which the tool's cell-type
    queries, case-study cohorts and lineage table use. An ID that OmniCellTOSG lacks keeps
    the first component of its release name, without the ":" qualifier. A metacell
    without a CMT ID keeps its (empty) name.
    """
    names = _omnicelltosg_cell_type_names()
    first_component = cmt_name.str.split(";").str[0].str.split(":").str[0].str.strip()
    return cmt_id.map(names).fillna(first_component)


def read_metadata(release, columns=None):
    """One row per metacell of the main (UMI, tissue) table; missing values are "".

    CMT_name is harmonized (harmonized_cell_type_names); the release's own name stays in
    CMT_name_release.
    """
    wanted = None if columns is None else list(dict.fromkeys([*columns, "CMT_id"]))
    metadata = pd.read_csv(Path(release) / METADATA_FILE, dtype=str, keep_default_na=False,
                           usecols=wanted)
    if "matrix_row_idx" in metadata.columns:
        metadata["matrix_row_idx"] = metadata["matrix_row_idx"].astype(int)
    if "CMT_name" in metadata.columns:
        metadata["CMT_name_release"] = metadata["CMT_name"]
        metadata["CMT_name"] = harmonized_cell_type_names(metadata["CMT_id"], metadata["CMT_name"])
    if columns is not None:
        metadata = metadata[[*columns, *(["CMT_name_release"] if "CMT_name" in columns else [])]]
    return metadata


def approved_protein_coding_symbols(reference):
    """Approved protein-coding symbols of the HGNC snapshot the CellTOSG path filters by."""
    with open(reference, encoding="utf-8", newline="") as handle:
        symbols = {row["symbol"] for row in csv.DictReader(handle, delimiter="\t")
                   if row["status"] == "Approved" and row["locus_group"] == "protein-coding gene"
                   and row["symbol"]}
    if not symbols:
        raise ValueError(f"HGNC reference {reference} has no approved protein-coding symbols")
    return symbols


def load_expression(release, selected, symbols):
    """Raw counts of the selected metacells as a (metacells x genes) frame, plus a summary.

    Genes are matched by the gene symbol in each file's var index: var.ens holds Ensembl IDs
    in some studies and symbols in others, so it cannot join studies. A gene is kept when
    every selected file measures it under an approved protein-coding symbol; a gene that
    one study lacks is dropped, not filled with 0. Rows follow `selected`; columns are
    sorted symbols.
    """
    import anndata as ad

    release = Path(release)
    selected = selected.reset_index(drop=True)
    parts, axis_sizes = [], {}
    for path, rows in selected.groupby("matrix_file_path", sort=False):
        data = ad.read_h5ad(release / path)
        row_idx = rows["matrix_row_idx"].to_numpy()
        if data.obs_names[row_idx].tolist() != rows["global_metacell_id"].tolist():
            raise ValueError(f"{path}: matrix rows do not hold the metacell IDs the metadata names")
        names = pd.Index(data.var_names.astype(str))
        # A symbol on two rows of one file is ambiguous; neither row is used
        keep = np.flatnonzero(names.isin(symbols) & ~names.duplicated(keep=False))
        values = data.X[row_idx][:, keep]
        values = values.toarray() if hasattr(values, "toarray") else np.asarray(values)
        parts.append((rows.index.to_numpy(), names[keep], values))
        axis_sizes.setdefault(str(rows["dataset_id"].iloc[0]), set()).update(names[keep])

    common = sorted(set.intersection(*(set(names) for _, names, _ in parts)))
    if not common:
        raise ValueError("The selected files share no approved protein-coding gene symbol")
    counts = np.zeros((len(selected), len(common)), dtype=np.float32)
    for positions, names, values in parts:
        counts[positions] = values[:, names.get_indexer(common)]
    summary = {
        "gene_matching": "gene symbol (h5ad var index), approved protein-coding, measured in every selected file",
        "files_read": len(parts),
        "genes_per_dataset": {dataset: len(names) for dataset, names in sorted(axis_sizes.items())},
        "genes_in_any_dataset": len(set.union(*axis_sizes.values())),
        "genes_kept": len(common),
    }
    frame = pd.DataFrame(counts, index=selected["global_metacell_id"].to_numpy(), columns=common)
    return frame, summary
