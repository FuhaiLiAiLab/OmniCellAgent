"""Read metacells from the OCA metacell release (MC2 metacells, one h5ad per group).

The release keeps the OmniCellTOSG metadata column names (CMT_name, disease_BMG_name,
tissue_general, donor_id, dataset_id, matrix_file_path, matrix_row_idx), so cohorts are
chosen by donor_sampling as before. Only the expression storage differs: raw summed counts
in <release>/groups/<study>/<group>/metacell_counts.h5ad, each study on its own gene axis,
instead of .npy parts on the BMG gene axis.

The workflow reads this release (settings.OCA_RELEASE_ROOT) by default, and OmniCellTOSG
(settings.OMNICELL_DATA_ROOT) when OMIC_DATA_SOURCE=celltosg.
"""

import csv
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

METADATA_FILE = "OCA_METACELL_METADATA.csv.gz"
# Cell types whose OmniCellTOSG v3 name is not the first component of their name in the OCA release
# of 2026-11-11 (29 of its CMT IDs; for every other ID the two agree or v3 lacks the ID)
CELL_TYPE_NAMES = {
    "CMT0171": "glandular secretory epithelial cell",
    "CMT0192": "pancreatic A cell",
    "CMT0334": "sebocyte",
    "CMT0655": "spinous cell of epidermis",
    "CMT0864": "M1 macrophage",
    "CMT0891": "M2 macrophage",
    "CMT0941": "mucosal-associated invariant T cell",
    "CMT1150": "pulmonary alveolar type 1 cell",
    "CMT1151": "pulmonary alveolar type 2 cell",
    "CMT1232": "multiciliated columnar cell of tracheobronchial tree",
    "CMT1288": "tuft cell",
    "CMT1450": "respiratory tract epithelial cell",
    "CMT1452": "respiratory tract goblet cell",
    "CMT1877": "multiciliated epithelial cell",
    "CMT2205": "pulmonary neuroendocrine cell",
    "CMT2209": "lung multiciliated epithelial cell",
    "CMT2666": "lamp5 GABAergic interneuron",
    "CMT2670": "sncg GABAergic interneuron",
    "CMT2671": "VIP GABAergic interneuron",
    "CMT2672": "sst GABAergic interneuron",
    "CMT2673": "pvalb GABAergic interneuron",
    "CMT2691": "pvalb chandelier GABAergic interneuron",
    "CMT2713": "committed oligodendrocyte precursor",
    "CMT2718": "caudal ganglionic eminence derived interneuron",
    "CMT2798": "alveolar adventitial fibroblast",
    "CMT2825": "respiratory tract hillock cell",
    "CMT2828": "BEST4+ enterocyte",
    "CMT2836": "respiratory tract multiciliated cell",
    "CMT2918": "respiratory tract suprabasal cell",
}


def harmonized_cell_type_names(cmt_id, cmt_name):
    """One cell-type name per CMT ID, in OmniCellTOSG v3's vocabulary, which the tool's cell-type
    queries and case-study cohorts use.

    The release names many CMT IDs by a composite of source labels ("macrophage;
    macrophage:monocyte-derived;macrophage:1"). The name is the first component without the ":"
    qualifier ("macrophage"), or the entry in CELL_TYPE_NAMES. A metacell without a CMT ID
    keeps its (empty) name.
    """
    first_component = cmt_name.str.split(";").str[0].str.split(":").str[0].str.strip()
    return cmt_id.map(CELL_TYPE_NAMES).fillna(first_component)


def read_metadata(release):
    """One row per metacell of the main (UMI, tissue) table; missing values are "".

    CMT_name is harmonized (harmonized_cell_type_names); the release's own name stays in
    CMT_name_release.
    """
    metadata = pd.read_csv(Path(release) / METADATA_FILE, dtype=str, keep_default_na=False)
    metadata["matrix_row_idx"] = metadata["matrix_row_idx"].astype(int)
    metadata["CMT_name_release"] = metadata["CMT_name"]
    metadata["CMT_name"] = harmonized_cell_type_names(metadata["CMT_id"], metadata["CMT_name"])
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
