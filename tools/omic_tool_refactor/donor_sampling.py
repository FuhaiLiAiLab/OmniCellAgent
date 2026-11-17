"""Select disease/control metacells while maximizing known-donor coverage."""

from collections import deque

import numpy as np
import pandas as pd

from cohort_diagnostics import _usable_donor_mask, donor_key_columns, donor_keys
from discovery_replication import HALVES, MIN_PERSONS_PER_GROUP, assign_same_study

# Maximum metacells per disease/control group; the workflow and the cell-type lookup use it too
DEFAULT_SAMPLE_SIZE = 1000
# Fewest disease and fewest control metacells a comparison may use, counted after every
# selection rule (shared datasets included); the cell-type lookup lists cell types by it too
MIN_METACELLS_PER_GROUP = 10
POINTER_COLUMNS = ["matrix_file_path", "matrix_row_idx"]


def _sample_across_donors(metadata, take, random_state):
    """Visit shuffled donors in rounds, selecting one unused metacell at a time.

    Metacells without a usable donor ID share one pseudo-donor per source and study,
    because their donors cannot be told apart.
    """
    rng = np.random.default_rng(random_state)
    donor_id = metadata["donor_id"].where(_usable_donor_mask(metadata["donor_id"]), "")
    groups = list(metadata.groupby(donor_keys(metadata.assign(donor_id=donor_id)),
                                   sort=False).indices.values())
    queues = deque(iter(rng.permutation(groups[i])) for i in rng.permutation(len(groups)))
    positions = []
    while len(positions) < take:
        donor = queues.popleft()
        try:
            positions.append(int(next(donor)))
        except StopIteration:
            continue
        queues.append(donor)
    return metadata.iloc[positions].copy()


def _scope(metadata, resolved, disease_column):
    """Filter metadata by every resolved condition except the disease column."""
    scoped = metadata
    for column, value in resolved.items():
        if column == disease_column:
            continue
        if column not in scoped.columns:
            raise ValueError(f"Column {column!r} not found in metadata")
        values = value if isinstance(value, (list, tuple, set)) else [value]
        if pd.api.types.is_string_dtype(scoped[column]):
            mask = scoped[column].astype("string").str.lower().isin(
                [str(item).lower() for item in values]
            )
        else:
            mask = scoped[column].isin(values)
        scoped = scoped.loc[mask]
    return scoped


def disease_key(values):
    """Disease names as matched: surrounding whitespace stripped, case and a possessive
    "'s" ignored. OmniCellTOSG v3 spells one disease "Alzheimer's Disease" (Brain Cell
    Atlas) and "Alzheimer disease" (CellxGene)."""
    return (values.astype("string").str.strip().str.lower()
            .str.replace(r"['’]s\b", "", regex=True))


def _disease_mask(values, requested=None):
    """Rows whose disease names a disease and, if given, one of the requested ones.

    Matching strips surrounding whitespace and ignores case and a possessive "'s".
    """
    diseases = disease_key(values)
    mask = diseases.notna() & ~diseases.isin(
        {"normal", "unknown", "unclassified", "unannotated", "unannoted", "none", "nan", "na", ""}
    )
    if requested is not None:
        requested = requested if isinstance(requested, (list, tuple, set)) else [requested]
        mask &= diseases.isin(disease_key(pd.Series([str(item) for item in requested])))
    return mask


def _normal_mask(values):
    """Rows whose disease is "normal", ignoring case and surrounding whitespace."""
    return values.astype("string").str.strip().str.lower().eq("normal").fillna(False)


def _persons(rows):
    """One key per row naming its person: source, study and donor ID. Rows without a usable
    donor ID share one key per source and study, because their donors cannot be told apart."""
    donor_id = rows["donor_id"].where(_usable_donor_mask(rows["donor_id"]), "")
    return donor_keys(rows.assign(donor_id=donor_id))


def sample_discovery_replication(metadata, conditions, field_alias, sample_size=DEFAULT_SAMPLE_SIZE,
                                 random_state=42, min_metacells=MIN_METACELLS_PER_GROUP):
    """Select a disease/control cohort as a discovery half and a replication half.

    Only metacells with a usable donor ID are eligible. The two halves share no person.
    discovery_replication.assign_same_study divides the datasets that hold both groups,
    by study when two or more qualify and by person inside the only one otherwise. Each
    group of each half is capped at sample_size metacells: a pool smaller than the cap
    contributes every eligible metacell; otherwise one metacell is taken per donor before
    additional rounds (donors with exhausted pools drop out of later rounds), and if
    donors exceed the cap, as many distinct donors as there are slots are drawn at random.

    Return the selected metadata with an "analysis_half" column ("discovery" or
    "replication") and a summary; summary["design"] records how the halves were formed.
    Raise ValueError when no rule gives every group of both halves at least min_metacells
    metacells and discovery_replication.MIN_PERSONS_PER_GROUP persons (duplicate matrix
    rows count once).
    """
    if sample_size < 1:
        raise ValueError("sample_size must be a positive integer")
    if min_metacells < 1:
        raise ValueError("min_metacells must be a positive integer")
    disease_column = field_alias.get("disease", "disease_BMG_name")
    required = {"donor_id", "dataset_id", disease_column, *POINTER_COLUMNS}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"Known-donor sampling requires metadata columns: {', '.join(sorted(missing))}")

    resolved = {field_alias.get(key, key): value for key, value in conditions.items()
                if value is not None}
    scoped = _scope(metadata, resolved, disease_column)
    pools = {
        "disease": scoped.loc[_disease_mask(scoped[disease_column], resolved.get(disease_column))],
        "control": scoped.loc[_normal_mask(scoped[disease_column])],
    }
    eligible = {name: pool.loc[_usable_donor_mask(pool["donor_id"])] for name, pool in pools.items()}

    groups = {name: rows.drop_duplicates(POINTER_COLUMNS).assign(_person=_persons(rows))
              for name, rows in eligible.items()}
    assignment, design = assign_same_study(groups["disease"], groups["control"], min_metacells)
    if assignment is None:
        raise ValueError(f"No discovery and replication halves: {design['reason']}")
    print(f"[Donor sampling] discovery and replication halves: {design['route']}")

    summary = {
        "requested_per_group": sample_size,
        "random_state": random_state,
        "strategy": "maximize_donors_then_round_robin",
        "donor_key_columns": donor_key_columns(metadata),
        # The agent's sampler records its options; this cohort sets them to these values
        "keep_unknown_donor": False,
        "control_cell_type": None,
        "disease_cell_label": None,
        "borrow_controls": False,
        "control_source": "shared_datasets",
        "across_datasets": None,
        "min_metacells_per_group": min_metacells,
        "min_persons_per_group": MIN_PERSONS_PER_GROUP,
        "design": design,
        "halves": {half: {} for half in HALVES},
    }
    selected = []
    for name in ("disease", "control"):
        for half in HALVES:
            rows = groups[name].loc[(assignment[name] == half).to_numpy()]
            take = min(sample_size, len(rows))
            chosen = rows.copy() if take == len(rows) else _sample_across_donors(rows, take, random_state)
            summary["halves"][half][name] = {
                "available": len(rows),
                "selected": len(chosen),
                "persons_available": int(rows["_person"].nunique()),
                "persons_selected": int(chosen["_person"].nunique()),
                "selected_per_dataset": {str(dataset): int(n) for dataset, n
                                         in chosen["dataset_id"].astype(str).value_counts().items()},
            }
            print(f"[Donor sampling] {half} {name}: available={len(rows):,}; selected={len(chosen):,}; "
                  f"persons selected={chosen['_person'].nunique():,}/{rows['_person'].nunique():,}; "
                  f"datasets={chosen['dataset_id'].nunique():,}.")
            selected.append(chosen.drop(columns="_person").assign(analysis_half=half))
    return pd.concat(selected, ignore_index=True), summary
