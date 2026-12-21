"""Select disease/control metacells while maximizing known-donor coverage."""

from collections import deque

import numpy as np
import pandas as pd

from cohort_diagnostics import _usable_donor_mask, donor_key_columns, donor_keys
from discovery_replication import HALVES, MIN_PERSONS_PER_GROUP, assign_across_studies, assign_same_study

# Maximum metacells per disease/control group; the workflow and the cell-type lookup use it too
DEFAULT_SAMPLE_SIZE = 1000
# Fewest disease and fewest control metacells a comparison may use, counted after every
# selection rule (shared datasets included); the cell-type lookup lists cell types by it too
MIN_METACELLS_PER_GROUP = 10
# development_stage_category values of adult donors; borrowed controls keep only these. An
# unrecorded stage is left out too: in v3 it includes stem-cell differentiation cultures
# labelled as pancreatic ductal cells (CellxGene 6725ee8e)
ADULT_STAGES = {"young adult", "adult", "middle aged", "aged", "80 and over"}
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


def _donor_dataset_keys(metadata):
    """One "donor_id<sep>dataset_id" string per row."""
    return metadata["donor_id"].astype(str).str.strip() + "\x1f" + metadata["dataset_id"].astype(str)


def _repeated_donor_copies(metadata, disease_column):
    """Donors that one dataset stores again from another, among rows with a usable donor ID.

    A copy is the same donor ID in another dataset with the same number of metacells,
    suspension types and assays: collections such as CellxGene atlases re-host whole studies.
    Return the donor/dataset keys (see _donor_dataset_keys) of the redundant copies, keeping
    each donor's copy in the dataset with the fewest donors (normally the original study), and
    the keys of every copy of a donor whose copies disagree on the disease.
    """
    known = metadata.loc[_usable_donor_mask(metadata["donor_id"])].drop_duplicates(POINTER_COLUMNS)
    known = known.assign(_key=_donor_dataset_keys(known), _donor=known["donor_id"].astype(str).str.strip(),
                         _dataset=known["dataset_id"].astype(str),
                         _disease=disease_key(known[disease_column]).fillna(""))
    labels = [column for column in ("suspension_type", "assay") if column in known.columns]

    def joined(values):
        return "/".join(sorted(set(values.astype(str))))

    copies = known.groupby(["_donor", "_dataset"]).agg(
        metacells=("_key", "size"), diseases=("_disease", joined),
        **{column: (column, joined) for column in labels}).reset_index()
    donors_per_dataset = known.groupby("_dataset")["_donor"].nunique()
    redundant, conflicting = set(), set()
    for donor, group in copies[copies.duplicated("_donor", keep=False)].groupby("_donor"):
        if len(group[["metacells", *labels]].drop_duplicates()) > 1:
            continue  # the same ID names different donors
        keys = [f"{donor}\x1f{dataset}"
                for dataset in sorted(group["_dataset"], key=lambda d: (donors_per_dataset[d], d))]
        redundant.update(keys[1:])
        if group["diseases"].nunique() > 1:
            conflicting.update(keys)
    return redundant, conflicting


def _pools_across_datasets(eligible, scope, disease_column):
    """Both groups from every dataset, for a comparison across studies.

    Drop redundant copies of a donor and every copy of a donor whose copies disagree on the
    disease (see _repeated_donor_copies, looked up in `scope`, the rows of every cell type
    under the query's other conditions), and controls whose development_stage_category is
    not a recorded adult stage (ADULT_STAGES). Return the cleaned pools and the metacells
    each rule removed.
    """
    redundant, conflicting = _repeated_donor_copies(scope, disease_column)
    cleaned, removed = {}, {}
    for name, rows in eligible.items():
        keys = _donor_dataset_keys(rows)
        conflict = keys.isin(conflicting).to_numpy()
        copy = keys.isin(redundant).to_numpy() & ~conflict
        keep = ~conflict & ~copy
        removed[name] = {"repeated_donor_copy": int(copy.sum()), "conflicting_disease_label": int(conflict.sum())}
        if name == "control" and "development_stage_category" in rows.columns:
            adult = (rows["development_stage_category"].astype("string").str.strip().str.lower()
                     .isin(ADULT_STAGES).fillna(False).to_numpy(bool))
            removed[name]["not_adult"] = int((keep & ~adult).sum())
            keep &= adult
        cleaned[name] = rows.loc[keep]
    return cleaned, removed


def _eligible_pools(metadata, conditions, field_alias, keep_unknown_donor, control_cell_type,
                    disease_cell_label):
    """The disease and control rows a query matches, before any dataset rule or sampling.

    Return (eligible, resolved, disease_column): the rows per group that keep_unknown_donor
    allows, the conditions with metadata column names, and the disease column. See
    sample_discovery_replication for control_cell_type and disease_cell_label.
    """
    disease_column = field_alias.get("disease", "disease_BMG_name")
    required = {"donor_id", "dataset_id", disease_column, *POINTER_COLUMNS}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"Known-donor sampling requires metadata columns: {', '.join(sorted(missing))}")

    resolved = {field_alias.get(key, key): value for key, value in conditions.items()
                if value is not None}
    case_resolved, control_resolved = dict(resolved), dict(resolved)
    if control_cell_type is not None:
        control_resolved[field_alias.get("cell_type", "cell_type")] = control_cell_type
    if disease_cell_label is not None:
        # The source study's own label; the harmonized cell type is aliased to another column.
        case_resolved["cell_type"] = disease_cell_label
    scoped = _scope(metadata, case_resolved, disease_column)
    control_scoped = (scoped if control_resolved == case_resolved
                      else _scope(metadata, control_resolved, disease_column))

    pools = {
        "disease": scoped.loc[_disease_mask(scoped[disease_column], resolved.get(disease_column))],
        "control": control_scoped.loc[_normal_mask(control_scoped[disease_column])],
    }
    eligible = {name: pool if keep_unknown_donor else pool.loc[_usable_donor_mask(pool["donor_id"])]
                for name, pool in pools.items()}
    return eligible, resolved, disease_column


def _persons(rows):
    """One key per row naming its person: source, study and donor ID. Rows without a usable
    donor ID share one key per source and study, because their donors cannot be told apart."""
    donor_id = rows["donor_id"].where(_usable_donor_mask(rows["donor_id"]), "")
    return donor_keys(rows.assign(donor_id=donor_id))


def sample_discovery_replication(metadata, conditions, field_alias, sample_size=DEFAULT_SAMPLE_SIZE,
                                 random_state=42, min_metacells=MIN_METACELLS_PER_GROUP,
                                 keep_unknown_donor=False, control_cell_type=None,
                                 disease_cell_label=None, borrow_controls=False):
    """Select a disease/control cohort as a discovery half and a replication half.

    The two halves share no person. discovery_replication.assign_same_study divides the
    datasets that hold both groups, by study when two or more qualify and by person inside
    the only one otherwise. If that gives no two halves and borrow_controls is set, both
    groups come from every dataset (cleaned by _pools_across_datasets) and
    discovery_replication.assign_across_studies divides them; disease and study effects are
    then confounded in each half. Each group of each half is capped at sample_size
    metacells: a pool smaller than the cap contributes every eligible metacell; otherwise
    one metacell is taken per donor before additional rounds (donors with exhausted pools
    drop out of later rounds), and if donors exceed the cap, as many distinct donors as
    there are slots are drawn at random.

    keep_unknown_donor: False (default) keeps only metacells with a usable donor ID; True
    keeps the others too, as one person per source and study. control_cell_type: cell type
    of the control group when it differs from the disease group's. disease_cell_label:
    source-study label ("cell_type" column) the disease metacells must also carry.

    Return the selected metadata with an "analysis_half" column ("discovery" or
    "replication") and a summary; summary["design"] records how the halves were formed and
    summary["control_source"] is "shared_datasets" or "other_datasets". Raise ValueError
    when no rule gives every group of both halves at least min_metacells metacells and
    discovery_replication.MIN_PERSONS_PER_GROUP persons (duplicate matrix rows count once).
    """
    if sample_size < 1:
        raise ValueError("sample_size must be a positive integer")
    if min_metacells < 1:
        raise ValueError("min_metacells must be a positive integer")
    eligible, resolved, disease_column = _eligible_pools(
        metadata, conditions, field_alias, keep_unknown_donor, control_cell_type, disease_cell_label)

    def with_persons(pools):
        return {name: rows.drop_duplicates(POINTER_COLUMNS).assign(_person=_persons(rows))
                for name, rows in pools.items()}

    groups = with_persons(eligible)
    assignment, design = assign_same_study(groups["disease"], groups["control"], min_metacells)
    control_source, borrowed = "shared_datasets", None
    if assignment is None and borrow_controls:
        cell_type_column = field_alias.get("cell_type", "cell_type")
        scope = _scope(metadata, {column: value for column, value in resolved.items()
                                  if column not in (cell_type_column, "cell_type")}, disease_column)
        cleaned, removed = _pools_across_datasets(eligible, scope, disease_column)
        groups = with_persons(cleaned)
        borrowed = {"reason": design["reason"], "removed": removed}
        assignment, design = assign_across_studies(groups["disease"], groups["control"], min_metacells)
        control_source = "other_datasets"
    if assignment is None:
        raise ValueError(f"No discovery and replication halves: {design['reason']}")
    print(f"[Donor sampling] discovery and replication halves: {design['route']}")

    summary = {
        "requested_per_group": sample_size,
        "random_state": random_state,
        "strategy": "maximize_donors_then_round_robin",
        "donor_key_columns": donor_key_columns(metadata),
        "keep_unknown_donor": bool(keep_unknown_donor),
        "control_cell_type": control_cell_type,
        "disease_cell_label": disease_cell_label,
        "borrow_controls": bool(borrow_controls),
        "control_source": control_source,
        "across_datasets": borrowed,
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
