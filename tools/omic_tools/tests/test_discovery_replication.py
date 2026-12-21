"""Discovery and replication: how the halves are formed and which genes count as replicated."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from discovery_replication import (analysed_halves, assign_across_studies, assign_same_study,  # noqa: E402
                                   benjamini_hochberg, replicate)
from donor_sampling import sample_discovery_replication  # noqa: E402

ALIAS = {"cell_type": "CMT_name", "disease": "disease_BMG_name"}


def rows(spec):
    """Metacell rows from (study, person, metacells) triples."""
    records = [{"dataset_id": study, "_person": (study, person)}
               for study, person, n in spec for _ in range(n)]
    return pd.DataFrame(records)


def study_persons(study, persons, metacells_each):
    return [(study, f"p{i}", metacells_each) for i in range(persons)]


def halves_of(assignment, frame):
    return frame.assign(half=assignment).groupby("half")["dataset_id"].agg(lambda s: sorted(set(s))).to_dict()


def test_two_usable_studies_split_by_study_with_most_persons_as_discovery():
    disease = rows(study_persons("A", 3, 10) + study_persons("B", 6, 5) + study_persons("C", 1, 4))
    control = rows(study_persons("A", 3, 10) + study_persons("B", 5, 5) + study_persons("C", 1, 4))
    assignment, design = assign_same_study(disease, control, min_metacells=10)
    assert design["route"] == "same_study_split_by_study"
    assert halves_of(assignment["disease"], disease) == {"discovery": ["B"], "replication": ["A"]}
    assert halves_of(assignment["control"], control) == {"discovery": ["B"], "replication": ["A"]}
    # C has 4 metacells and 1 person per group: below the minimum, in neither half
    assert design["studies_left_out"] == ["C"]
    assert assignment["disease"][disease["dataset_id"] == "C"].isna().all()


def test_one_usable_study_is_divided_by_person_without_sharing_a_person():
    disease = rows(study_persons("A", 6, 5))
    control = rows(study_persons("A", 4, 10))
    assignment, design = assign_same_study(disease, control, min_metacells=10)
    assert design["route"] == "same_study_split_by_person"
    for name, frame in (("disease", disease), ("control", control)):
        persons = frame.assign(half=assignment[name]).groupby("half")["_person"].agg(set)
        assert not persons["discovery"] & persons["replication"]
        assert len(persons["discovery"]) == len(persons["replication"])


def test_one_study_with_three_persons_cannot_be_divided():
    disease = rows(study_persons("A", 3, 20))
    control = rows(study_persons("A", 6, 20))
    assignment, design = assign_same_study(disease, control, min_metacells=10)
    assert assignment is None
    assert "fewer than 4 disease persons" in design["reason"]


def test_no_study_with_both_groups_gives_no_same_study_halves():
    assignment, design = assign_same_study(rows(study_persons("A", 5, 10)), rows(study_persons("B", 5, 10)),
                                           min_metacells=10)
    assert assignment is None
    assert "no study holds" in design["reason"]


def test_across_studies_keeps_each_study_in_one_half():
    disease = rows(study_persons("D1", 6, 10) + study_persons("D2", 3, 10))
    control = rows(study_persons("C1", 4, 10) + study_persons("C2", 4, 8) + study_persons("C3", 2, 10))
    assignment, design = assign_across_studies(disease, control, min_metacells=10)
    assert design["route"] == "controls_from_other_studies"
    assert (design["disease_split"], design["control_split"]) == ("by_study", "by_study")
    assert halves_of(assignment["disease"], disease) == {"discovery": ["D1"], "replication": ["D2"]}
    control_halves = halves_of(assignment["control"], control)
    assert not set(control_halves["discovery"]) & set(control_halves["replication"])


def test_across_studies_divides_a_single_disease_study_by_person():
    disease = rows(study_persons("D1", 8, 5))
    control = rows(study_persons("C1", 4, 10) + study_persons("C2", 4, 10))
    assignment, design = assign_across_studies(disease, control, min_metacells=10)
    assert design["disease_split"] == "by_person"
    persons = disease.assign(half=assignment["disease"]).groupby("half")["_person"].agg(set)
    assert not persons["discovery"] & persons["replication"]


def test_across_studies_control_study_follows_its_disease_half():
    disease = rows(study_persons("D1", 6, 10) + study_persons("S", 3, 10))
    control = rows(study_persons("S", 3, 10) + study_persons("C1", 4, 10) + study_persons("C2", 4, 10))
    assignment, _ = assign_across_studies(disease, control, min_metacells=10)
    assert set(assignment["disease"][disease["dataset_id"] == "S"]) == {"replication"}
    assert set(assignment["control"][control["dataset_id"] == "S"]) == {"replication"}


def test_benjamini_hochberg_matches_the_definition():
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(adjusted, [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])
    assert benjamini_hochberg([]).size == 0


def limma_table(genes):
    """genes: (name, t, p, adjusted p)."""
    return pd.DataFrame([{"Gene": g, "logFC": np.sign(t), "logFC_limma": t / 10, "t": t, "P.Value": p,
                          "adj.P.Val": q} for g, t, p, q in genes])


def test_replicate_needs_same_direction_and_raw_p_in_both_halves():
    # Adjusted p-values are deliberately large: the rule reads raw P.Value only
    discovery = limma_table([("UP", 5, 1e-6, 0.9), ("FLIP", 5, 1e-6, 0.9), ("WEAK", 5, 1e-6, 0.9),
                             ("DOWN", -5, 0.04, 0.9), ("GONE", 5, 1e-6, 0.9), ("NOTDISC", 5, 0.06, 0.06),
                             ("EDGE", 5, 0.049, 0.9)])
    replication = limma_table([("UP", 4, 0.001, 0.9), ("FLIP", -4, 0.001, 0.9), ("WEAK", 1, 0.06, 0.9),
                               ("DOWN", -4, 0.03, 0.9), ("NOTDISC", 6, 1e-9, 1e-6), ("EDGE", 2, 0.049, 0.9)])
    table, summary = replicate(discovery, replication)
    replicated = set(table.loc[table["replicated"], "Gene"])
    assert replicated == {"UP", "DOWN", "EDGE"}
    assert "NOTDISC" not in set(table["Gene"])  # p 0.06 in the discovery half
    assert summary["discovery_genes"] == 6
    assert summary["discovery_genes_tested_in_replication"] == 5
    assert summary["same_direction"] == 4
    assert summary["opposite_direction_significant"] == 1  # FLIP
    assert (summary["replicated_up"], summary["replicated_down"]) == (2, 1)
    assert summary["p_value_threshold"] == 0.05
    # The replication FDR is kept for reference: BH over the five discovery genes it tested
    assert table.set_index("Gene").loc["UP", "replication_FDR"] == pytest.approx(0.001 * 5 / 2)


def test_replicated_genes_are_the_same_direction_overlap_of_the_two_p_lists():
    rng = np.random.default_rng(0)
    genes = [f"G{i}" for i in range(400)]
    discovery = limma_table([(g, t, p, 1.0) for g, t, p in zip(genes, rng.normal(size=400), rng.uniform(size=400))])
    replication = limma_table([(g, t, p, 1.0) for g, t, p in zip(genes, rng.normal(size=400), rng.uniform(size=400))])
    table, _ = replicate(discovery, replication, alpha=0.2)

    def lists(frame):
        sig = frame.loc[frame["P.Value"] < 0.2]
        return set(sig.loc[sig["t"] > 0, "Gene"]), set(sig.loc[sig["t"] < 0, "Gene"])

    (d_up, d_down), (r_up, r_down) = lists(discovery), lists(replication)
    assert set(table.loc[table["replicated"], "Gene"]) == (d_up & r_up) | (d_down & r_down)


def test_agreement_and_figure(tmp_path):
    from discovery_replication_plot import agreement, plot_discovery_vs_replication
    discovery = limma_table([("A", 5, 1e-6, 1), ("B", -5, 1e-6, 1), ("C", 4, 0.01, 1), ("D", 1, 0.5, 1),
                             ("E", -1, 0.6, 1)])
    replication = limma_table([("A", 4, 1e-4, 1), ("B", -3, 1e-3, 1), ("C", -2, 0.3, 1), ("D", 1, 0.5, 1)])
    table, _ = replicate(discovery, replication)
    points, stats = agreement(discovery, replication, table)
    # E is not tested in the replication half; logFC_limma = t / 10 in limma_table
    assert set(points["Gene"]) == {"A", "B", "C", "D"}
    assert points.set_index("Gene")["replicated"].to_dict() == {"A": True, "B": True, "C": False, "D": False}
    assert stats["discovery_genes_plotted"] == 3 and stats["genes_plotted"] == 4
    assert stats["pearson_r_discovery_genes"] == pytest.approx(np.corrcoef([0.5, -0.5, 0.4], [0.4, -0.3, -0.2])[0, 1])
    png, pdf = plot_discovery_vs_replication(points, stats, str(tmp_path / "sub" / "fig"),
                                             labels={"discovery": "S1", "replication": "S2, S3"})
    assert Path(png).stat().st_size > 0 and Path(pdf).stat().st_size > 0


def test_replicate_with_no_discovery_gene():
    table, summary = replicate(limma_table([("A", 1, 0.5, 0.9)]), limma_table([("A", 1, 0.5, 0.9)]))
    assert table.empty and summary["replicated_genes"] == 0


def metadata(spec):
    """Metacell metadata from (study, donor, disease, metacells) tuples, one cell type and organ."""
    records, pointer = [], 0
    for study, donor, disease, n in spec:
        for _ in range(n):
            records.append({"source": "s", "dataset_id": study, "donor_id": donor, "disease_BMG_name": disease,
                            "CMT_name": "microglial cell", "tissue_general": "brain",
                            "matrix_file_path": f"{study}.h5ad", "matrix_row_idx": pointer})
            pointer += 1
    return pd.DataFrame(records)


CONDITIONS = {"cell_type": "microglial cell", "disease": "AD", "tissue_general": "brain"}


def test_sampler_marks_two_halves_and_caps_each_group_of_each_half():
    spec = []
    for study in ("A", "B"):
        spec += [(study, f"d{i}", "AD", 6) for i in range(4)] + [(study, f"n{i}", "normal", 6) for i in range(4)]
    selected, summary = sample_discovery_replication(metadata(spec), CONDITIONS, ALIAS, sample_size=10)
    assert summary["design"]["route"] == "same_study_split_by_study"
    assert summary["control_source"] == "shared_datasets"
    counts = selected.groupby(["analysis_half", "disease_BMG_name"]).size()
    assert (counts == 10).all() and len(counts) == 4
    # A person, and here a study, is in one half only
    assert selected.groupby("dataset_id")["analysis_half"].nunique().eq(1).all()
    # The record gives the metacells and persons analysed (sampled down), and what was available
    halves = analysed_halves(summary)
    for half, group in [(h, g) for h in ("discovery", "replication") for g in ("disease", "control")]:
        record, chosen = halves[half][group], selected.loc[(selected["analysis_half"] == half)
                                                           & (selected["disease_BMG_name"] == ("AD" if group == "disease" else "normal"))]
        assert record["metacells"] == len(chosen) == 10 and record["metacells_available"] == 24
        assert record["persons"] == chosen["donor_id"].nunique() and record["persons_available"] == 4
        assert record["studies"] == sorted(chosen["dataset_id"].unique())


def test_analysed_halves_without_sampling_keeps_the_design_counts():
    design = {"halves": {"discovery": {"disease": {"studies": ["A"], "metacells": 5, "persons": 2}}}}
    assert analysed_halves({"design": design}) == {"discovery": {"disease": {
        "studies": ["A"], "metacells": 5, "persons": 2, "metacells_available": 5, "persons_available": 2}}}
    assert analysed_halves({}) == {}


def test_sampler_takes_controls_from_other_studies_only_when_allowed():
    # Donor IDs differ between studies: the same ID with the same metacell count in two
    # studies is a re-hosted copy, which the comparison across studies drops
    spec = [(study, f"{study}-{i}", disease, 6) for study, disease in
            (("D1", "AD"), ("D2", "AD"), ("C1", "normal"), ("C2", "normal")) for i in range(4)]
    frame = metadata(spec).assign(development_stage_category="adult")
    with pytest.raises(ValueError, match="No discovery and replication halves"):
        sample_discovery_replication(frame, CONDITIONS, ALIAS)
    selected, summary = sample_discovery_replication(frame, CONDITIONS, ALIAS, borrow_controls=True)
    assert summary["design"]["route"] == "controls_from_other_studies"
    assert summary["control_source"] == "other_datasets"
    assert selected.groupby("dataset_id")["analysis_half"].nunique().eq(1).all()
