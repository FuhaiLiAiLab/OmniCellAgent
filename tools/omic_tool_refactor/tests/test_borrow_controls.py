"""Halves of the discovery/replication protocol, including controls borrowed from other studies.

The modules here share their names with tools/omic_tools, so run this folder in a pytest process of
its own:
  python -m pytest tools/omic_tool_refactor/tests
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FOLDER))

import discovery_replication  # noqa: E402
from discovery_replication import assign_across_studies, assign_same_study  # noqa: E402
from donor_sampling import sample_discovery_replication  # noqa: E402

ALIAS = {"cell_type": "CMT_name", "disease": "disease_BMG_name"}
CONDITIONS = {"cell_type": "microglial cell", "disease": "AD", "tissue_general": "brain"}


def test_modules_come_from_this_folder():
    assert Path(discovery_replication.__file__).resolve().parent == FOLDER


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


def metadata(spec, cell_type="microglial cell", label="microglia"):
    """Metacell metadata from (study, donor, disease, metacells) tuples, one cell type and organ."""
    records = []
    for study, donor, disease, n in spec:
        for _ in range(n):
            records.append({"source": "s", "dataset_id": study, "donor_id": donor, "disease_BMG_name": disease,
                            "CMT_name": cell_type, "cell_type": label, "tissue_general": "brain",
                            "development_stage_category": "adult",
                            "matrix_file_path": f"{study}-{cell_type}-{label}.h5ad", "matrix_row_idx": len(records)})
    return pd.DataFrame(records)


def separate_studies(disease_studies=("D1", "D2"), control_studies=("C1", "C2")):
    """Four donors per study, no study with both groups. Donor IDs differ between studies: the same
    ID with the same metacell count in two studies is a re-hosted copy, which is dropped."""
    return ([(study, f"{study}-{i}", "AD", 6) for study in disease_studies for i in range(4)],
            [(study, f"{study}-{i}", "normal", 6) for study in control_studies for i in range(4)])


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


def test_sampler_takes_controls_from_other_studies_only_when_allowed():
    disease, control = separate_studies()
    frame = metadata(disease + control)
    with pytest.raises(ValueError, match="No discovery and replication halves"):
        sample_discovery_replication(frame, CONDITIONS, ALIAS)
    selected, summary = sample_discovery_replication(frame, CONDITIONS, ALIAS, borrow_controls=True)
    assert summary["design"]["route"] == "controls_from_other_studies"
    assert summary["control_source"] == "other_datasets"
    assert selected.groupby("dataset_id")["analysis_half"].nunique().eq(1).all()


def test_borrowed_controls_must_be_adult():
    disease, control = separate_studies(control_studies=("C1", "C2", "C3"))
    frame = metadata(disease + control)
    frame.loc[frame["dataset_id"] == "C3", "development_stage_category"] = "fetal"
    selected, summary = sample_discovery_replication(frame, CONDITIONS, ALIAS, borrow_controls=True)
    assert "C3" not in set(selected["dataset_id"])
    assert summary["across_datasets"]["removed"]["control"]["not_adult"] == 24


def test_control_cell_type_and_disease_cell_label_select_each_group():
    disease, control = separate_studies()
    frame = pd.concat([
        metadata(disease, "epithelial cell", "Malignant epithelial cell"),
        metadata(disease, "epithelial cell", "Epithelial cell"),     # not malignant: left out
        metadata(control, "pancreatic ductal cell", "ductal cell"),
        metadata(control, "epithelial cell", "epithelial cell"),     # normal, other cell type: left out
    ], ignore_index=True)
    selected, _ = sample_discovery_replication(
        frame, CONDITIONS | {"cell_type": "epithelial cell"}, ALIAS, borrow_controls=True,
        control_cell_type="pancreatic ductal cell", disease_cell_label="Malignant epithelial cell")
    labels = selected.groupby("disease_BMG_name")["cell_type"].agg(lambda s: sorted(set(s))).to_dict()
    assert labels == {"AD": ["Malignant epithelial cell"], "normal": ["ductal cell"]}


def test_metacells_without_donor_id_are_kept_only_on_request():
    disease, control = separate_studies()
    frame = metadata(disease + control + [("D1", "unknown", "AD", 5)])
    for keep, expected in ((False, 0), (True, 5)):
        selected, _ = sample_discovery_replication(frame, CONDITIONS, ALIAS, borrow_controls=True,
                                                   keep_unknown_donor=keep)
        assert int(selected["donor_id"].eq("unknown").sum()) == expected
