"""Discovery and replication: form two halves of a cohort and keep the genes both support.

Pure functions over tables. No I/O, no loader import.

A cohort is divided into a discovery half and a replication half that share no person.
Genes are selected in the discovery half and confirmed in the replication half; only
confirmed (replicated) genes are a result.
"""

import numpy as np
import pandas as pd

HALVES = ("discovery", "replication")
# Fewest persons in each group of each half; dividing one group by person needs twice as many
MIN_PERSONS_PER_GROUP = 2


def _study_counts(rows):
    """Metacells and persons per study (dataset_id); rows carry a "_person" key."""
    return rows.groupby("dataset_id").agg(metacells=("_person", "size"), persons=("_person", "nunique"))


def _largest(table, by):
    """Index label of the row with the largest values of `by` (in order), ties by name."""
    order = sorted(table.index, key=lambda name: (*(-int(table.loc[name, column]) for column in by), str(name)))
    return order[0]


def _balance(sizes, start=None):
    """Assign units to the half that holds fewer metacells so far, largest unit first.

    sizes maps a unit (person or study) to its metacell count; start gives metacells
    already in each half. Ties go to discovery, so the rule is deterministic.
    """
    totals = {half: 0 for half in HALVES} | (start or {})
    assigned = {}
    for unit, size in sorted(sizes.items(), key=lambda item: (-item[1], str(item[0]))):
        half = min(HALVES, key=lambda name: totals[name])
        assigned[unit] = half
        totals[half] += size
    return assigned


def _by_person(rows):
    """Half per row with the persons balanced over the halves, or None with too few persons."""
    sizes = rows["_person"].value_counts().to_dict()
    if len(sizes) < 2 * MIN_PERSONS_PER_GROUP:
        return None
    return rows["_person"].map(_balance(sizes))


def _checked(assignment, groups, min_metacells, design):
    """(assignment, design) if every group of both halves meets the minimum, else (None, reason)."""
    design["halves"] = {half: {} for half in HALVES}
    short = []
    for name, rows in groups.items():
        for half in HALVES:
            part = rows.loc[(assignment[name] == half).to_numpy()]
            design["halves"][half][name] = {
                "studies": sorted(part["dataset_id"].astype(str).unique()),
                "metacells": len(part), "persons": int(part["_person"].nunique())}
            if len(part) < min_metacells or part["_person"].nunique() < MIN_PERSONS_PER_GROUP:
                short.append(f"{half} {name} ({len(part):,} metacells, {part['_person'].nunique():,} persons)")
    if short:
        return None, {"reason": f"{design['route']} leaves too little in: {', '.join(short)}"}
    return assignment, design


def analysed_halves(sampling_summary):
    """Per half and group: the design's studies, and the metacells and persons analysed.

    The design (_checked) counts every metacell a half could use; a group above the per-group
    sample size is sampled down, so the analysed numbers are the sampling summary's "selected"
    and "persons_selected". The design's counts are kept as metacells_available and
    persons_available."""
    selected = sampling_summary.get("halves") or {}
    design = (sampling_summary.get("design") or {}).get("halves") or {}
    return {half: {name: {"studies": group["studies"],
                          "metacells": selected.get(half, {}).get(name, {}).get("selected", group["metacells"]),
                          "persons": selected.get(half, {}).get(name, {}).get("persons_selected", group["persons"]),
                          "metacells_available": group["metacells"], "persons_available": group["persons"]}
                   for name, group in groups.items()}
            for half, groups in design.items()}


def assign_same_study(disease, control, min_metacells):
    """Halves from the studies that hold both groups.

    A study is usable with at least min_metacells metacells and MIN_PERSONS_PER_GROUP
    persons in each group. With two or more usable studies, the one with the most persons
    in its smaller group is discovery and the other usable studies are replication. With
    one, its persons are divided between the halves, balanced by metacells, separately in
    each group; that needs 2 * MIN_PERSONS_PER_GROUP persons per group. Studies that are
    not usable are left out.

    disease and control are metadata rows with "dataset_id" and "_person". Return
    ({"disease": half per row, "control": half per row}, design), or (None, {"reason": ...})
    when no two halves meet the minimum. A row outside both halves has a missing half.
    """
    groups = {"disease": disease, "control": control}
    counts = _study_counts(disease).join(_study_counts(control), lsuffix="_disease",
                                         rsuffix="_control", how="inner")
    smaller = counts[["metacells_disease", "metacells_control"]].min(axis=1)
    persons = counts[["persons_disease", "persons_control"]].min(axis=1)
    usable = counts.assign(smaller_metacells=smaller, smaller_persons=persons).loc[
        (smaller >= min_metacells) & (persons >= MIN_PERSONS_PER_GROUP)]
    left_out = sorted(str(study) for study in set(counts.index) - set(usable.index))
    if len(usable) >= 2:
        discovery = _largest(usable, ["smaller_persons", "smaller_metacells"])
        halves = {study: "discovery" if study == discovery else "replication" for study in usable.index}
        assignment = {name: rows["dataset_id"].map(halves) for name, rows in groups.items()}
        design = {"route": "same_study_split_by_study", "studies_left_out": left_out}
    elif len(usable) == 1:
        study = usable.index[0]
        assignment = {}
        for name, rows in groups.items():
            halves = _by_person(rows.loc[rows["dataset_id"] == study])
            if halves is None:
                return None, {"reason": (f"the only study with both groups ({study}) has fewer than "
                                         f"{2 * MIN_PERSONS_PER_GROUP} {name} persons to divide")}
            assignment[name] = halves.reindex(rows.index)
        design = {"route": "same_study_split_by_person", "studies_left_out": left_out}
    else:
        return None, {"reason": (f"no study holds at least {min_metacells:,} metacells and "
                                 f"{MIN_PERSONS_PER_GROUP} persons of both groups")}
    return _checked(assignment, groups, min_metacells, design)


def assign_across_studies(disease, control, min_metacells):
    """Halves when disease and control metacells come from different studies.

    Disease: with two or more studies of at least min_metacells metacells and
    MIN_PERSONS_PER_GROUP persons, the one with the most persons is discovery and the
    others are replication; otherwise all disease persons are divided, balanced by
    metacells. Control: a study whose disease metacells all lie in one half follows it;
    the other control studies are balanced over the halves by metacells, or, with a
    single control study, its persons are. Disease and study effects are confounded in
    each half. Arguments and return value as assign_same_study.
    """
    groups = {"disease": disease, "control": control}
    counts = _study_counts(disease)
    usable = counts.loc[(counts["metacells"] >= min_metacells) & (counts["persons"] >= MIN_PERSONS_PER_GROUP)]
    if len(usable) >= 2:
        discovery = _largest(usable, ["persons", "metacells"])
        halves = {study: "discovery" if study == discovery else "replication" for study in usable.index}
        disease_half, disease_split = disease["dataset_id"].map(halves), "by_study"
    else:
        disease_half, disease_split = _by_person(disease), "by_person"
        if disease_half is None:
            return None, {"reason": (f"fewer than {2 * MIN_PERSONS_PER_GROUP} disease persons to divide "
                                     f"and fewer than two disease studies")}

    # A study with disease metacells in one half only keeps its control metacells there
    placed = disease.assign(_half=disease_half).dropna(subset=["_half"]).groupby("dataset_id")["_half"].unique()
    fixed = {study: halves[0] for study, halves in placed.items() if len(halves) == 1}
    sizes = control["dataset_id"].value_counts().to_dict()
    if len(sizes) >= 2:
        start = {half: sum(size for study, size in sizes.items() if fixed.get(study) == half) for half in HALVES}
        free = {study: size for study, size in sizes.items() if study not in fixed}
        control_half = control["dataset_id"].map(fixed | _balance(free, start))
        control_split = "by_study"
    else:
        control_half, control_split = _by_person(control), "by_person"
        if control_half is None:
            return None, {"reason": (f"fewer than {2 * MIN_PERSONS_PER_GROUP} control persons to divide "
                                     f"and fewer than two control studies")}
    design = {"route": "controls_from_other_studies", "disease_split": disease_split,
              "control_split": control_split,
              "studies_left_out": sorted(str(study) for study in set(counts.index) - set(usable.index))
              if disease_split == "by_study" else []}
    return _checked({"disease": disease_half, "control": control_half}, groups, min_metacells, design)


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg adjusted p-values, in the input order."""
    p = np.asarray(p_values, dtype=float)
    if not p.size:
        return p
    order = np.argsort(p)
    scaled = p[order] * p.size / np.arange(1, p.size + 1)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    return adjusted


def replicate(discovery, replication, alpha=0.05):
    """Discovery genes and whether the replication half confirms them.

    discovery and replication are the limma tables of the two halves (run_casestudy.R
    DE_results_table.csv: Gene, logFC, logFC_limma, t, P.Value, adj.P.Val). Discovery genes
    have a raw P.Value < alpha in the discovery half. A discovery gene is replicated when the
    replication half has the same direction (the sign of limma's t, the statistic the
    p-value tests) and a raw P.Value < alpha: the genes significant in both halves in the
    same direction (Bogomolov & Heller 2023, Statistical Science 38(4), section 2). No
    multiple-testing correction is applied across genes. The FDR columns are kept for
    reference only: discovery_FDR is the discovery half's BH over all tested genes,
    replication_FDR is BH over the discovery genes in the replication half.

    Return (table, summary): one row per discovery gene, replicated genes first by
    replication p-value, and the counts. R tests a gene only where it varies, so a
    discovery gene can be untested in the replication half; it is then not replicated and
    takes no part in the replication half's FDR. summary["opposite_direction_significant"]
    counts discovery genes with P.Value < alpha in the replication half but the opposite
    direction: under the same rule these are errors, a yardstick for the replicated count.
    """
    d = discovery.set_index("Gene")
    d = d.loc[(d["P.Value"] < alpha).to_numpy()]
    genes = d.index
    # Rows of untested genes are missing values
    r = replication.set_index("Gene").reindex(genes)
    tested = r["P.Value"].notna().to_numpy()
    replication_fdr = np.full(len(genes), np.nan)
    replication_fdr[tested] = benjamini_hochberg(r["P.Value"].to_numpy()[tested])
    table = pd.DataFrame({
        "Gene": genes,
        "direction": np.where(d["t"].to_numpy() > 0, "up", "down"),
        "discovery_log2_fold_change": d["logFC"].to_numpy(),
        "discovery_logFC_limma": d["logFC_limma"].to_numpy(),
        "discovery_p_value": d["P.Value"].to_numpy(),
        "discovery_FDR": d["adj.P.Val"].to_numpy(),
        "replication_log2_fold_change": r["logFC"].to_numpy(),
        "replication_logFC_limma": r["logFC_limma"].to_numpy(),
        "replication_p_value": r["P.Value"].to_numpy(),
        "replication_FDR": replication_fdr,
        "tested_in_replication": tested,
        "same_direction": tested & (np.sign(d["t"].to_numpy()) == np.sign(r["t"].to_numpy())),
    })
    table["replicated"] = table["same_direction"] & (table["replication_p_value"] < alpha)
    table = table.sort_values(["replicated", "replication_p_value", "Gene"],
                              ascending=[False, True, True], ignore_index=True)
    replicated = table.loc[table["replicated"]]
    summary = {
        "rule": (f"discovery: P.Value < {alpha:g}; replicated: same direction (sign of limma's t) and "
                 f"P.Value < {alpha:g} in the replication half; no multiple-testing correction"),
        "p_value_threshold": alpha,
        "tested_genes": int(len(discovery)),
        "discovery_genes": int(len(table)),
        "discovery_genes_tested_in_replication": int(tested.sum()),
        "same_direction": int(table["same_direction"].sum()),
        "opposite_direction_significant": int((table["tested_in_replication"] & ~table["same_direction"]
                                               & (table["replication_p_value"] < alpha)).sum()),
        "replicated_genes": int(len(replicated)),
        "replicated_up": int((replicated["direction"] == "up").sum()),
        "replicated_down": int((replicated["direction"] == "down").sum()),
    }
    return table, summary
