"""Local regression checks for evidence hand-offs. No external model or DB needed."""
import asyncio
import json
from unittest.mock import patch

import pytest
from agent import primekg as kg, panel_evidence as pe, report_evidence as report


def edge(gene="ABC1", kind="Drug", relation="TARGET", name="Drug A"):
    return dict(gene=gene, gene_id=1, node_id=3, kind=kind, name=name, ref="ID", source="Test",
                starts=[3, 1], relation=relation)


class FakeDB:
    def __init__(self):
        self.calls = []

    def run(self, q, **params):
        self.calls.append((q.text, params))
        return [
            [dict(gene="ABC1", ids=[1]), dict(gene="ABC2", ids=[2]), dict(gene="DUP", ids=[5, 6])],
            [edge(), edge("ABC2", "Pathway", "INTERACTS_WITH", "Module 1")],
            [edge(kind="BiologicalProcess", name="Process A", relation="INTERACTS_WITH")],
        ][len(self.calls)-1]


def test_read_followup_and_ambiguity():
    db = FakeDB()
    data = kg.fetch(db, ["ABC1", "ABC1", "ABC2", "DUP", "NOHIT"])
    assert data["ambiguous"] == ["DUP"]
    assert data["missing"] == ["NOHIT"]
    assert db.calls[0][1] == {"symbols": ["ABC1", "ABC2", "DUP", "NOHIT"]}
    assert db.calls[1][1] == {"ids": [1, 2]}
    assert db.calls[2][1] == {"ids": [1]}
    assert "ABC1" not in db.calls[0][0]
    assert all(e["starts"] == [1, 3] for e in data["edges"])
    rows = list(kg.per_gene(data))
    assert all(e["gene"] == row["gene"] for row in rows for e in row["edges"])
    assert not rows[-1]["edges"]
    assert "GO biological process" in kg.render(data, kg.select(data))


def test_no_cypher_or_fabrication():
    with pytest.raises(ValueError):
        kg.fetch(FakeDB(), ["x') MATCH (g) RETURN g //"])
    def broken(genes):
        raise ConnectionError("private")
    result = asyncio.run(kg.BioMarkerKGAgent(broken).execute("ABC1"))
    assert not result["success"] and "private" not in result["error"]


def test_plot_uses_only_direct_targets():
    net = report.network([edge(name=str(n)) for n in range(3)] + [edge(relation="ENZYME", name="B")])
    spec = json.loads(net.splitlines()[3])
    assert len(spec["edges"]) == 3 and "B" not in {n["id"] for n in spec["nodes"]}


def test_plan_respects_disabled_agents():
    tasks = [dict(assigned_agent=a, description="test") for a in (report.PANEL, "OmicMiningAgent")]
    result = report.plan(tasks, {report.PANEL, "OmicMiningAgent"})
    assert [t["assigned_agent"] for t in result] == ["OmicMiningAgent", report.PANEL]
    assert pe.TASK in result[-1]["description"]
    assert not report.plan([], set())
    assert len(report.plan([], {report.KG, report.PANEL})) == 2


DRAFT = """## Step 5: Ranked hypotheses
| Rank & Title | Gene Anchor(s) | Pathway | Mechanistic Chain |
|---|---|---|---|
| Rank 1: Astrocyte activity | ABC1, ABC2 | lipids | astrocyte lipid accumulation |
| Rank 2: Unrelated | XYZ1 | muscle | contractile failure |
### Hypothesis 1 validation
## Step 6: Conclusions
"""


def test_hypothesis_layouts():
    assert [h["genes"] for h in pe.hypotheses(DRAFT)] == [["ABC1", "ABC2"], ["XYZ1"]]
    alt = """### Hypothesis 1: Test
| **Rank & Title** | Rank 1: Test |
| **Gene Anchor(s)** | ABC1 [C1-G4], DEF3 |
| Pathway | Lipid |
"""
    assert pe.hypotheses(alt)[0]["genes"] == ["ABC1", "DEF3"]
    assert not pe.hypotheses("## Step 1: Data only\n")


def sample(title, date, body):
    return dict(title=title, doc_id="doc1", doi="10.1234/example", date=date, expert="Test",
                abstract=body, body=body, preprint=False)


def test_panel_boundaries_disease_and_offsets():
    panel = pe.PaperPanel([
        sample("Alzheimer disease", "2024-03", "ABC1 showed elevated lipid accumulation in astrocytes."),
        sample("Cancer", "2026-03", "ABC1 and ABC2 showed elevated lipid accumulation in astrocytes."),
        sample("Alzheimer disease", "2025-04", "ABC12 has a role in cancer."),
    ])
    checks = pe.review(DRAFT, panel, topic="Alzheimer disease")
    assert len(checks) == 2
    ev = checks[0]["anchor_passage"]
    assert ev["anchors"] == ["ABC1"]
    assert ev["quote"] == panel.papers[0][ev["field"]][ev["start"]:ev["end"]]
    assert not checks[0]["recent_context"]
    assert checks[1]["verdict"] == "no match"
    assert not panel.answer("astrocyte lipid accumulation", years={"2020"})
    assert not panel.answer("lipid accumulation", expert="Missing")


def test_report_replaces_invented_edges_and_rechecks_final_ranks(tmp_path):
    draft = "## Step 2: Graph\nInvented link\n## Step 3: Papers\n" + DRAFT
    state = dict(plan=[dict(assigned_agent=a, status="completed", id=a) for a in (report.PANEL, report.KG)],
                 agent_outputs={report.KG: dict(result="## Step 2: Real", selected_edges=[edge()])})
    panel = pe.PaperPanel([sample("Alzheimer disease", "2025", "ABC1 in astrocytes.")])
    with patch.object(pe, "cached_panel", return_value=panel):
        assert report.finalize(draft, state, tmp_path, set()) == draft
        assert not list(tmp_path.iterdir())
        text = report.finalize(draft, state, tmp_path, {report.PANEL, report.KG})
        assert "Invented link" not in text and "Step 3: Papers" in text
        assert "Step 2: Real" in text and "H2 · No match" in text
        assert len(json.loads((tmp_path / "panel_review.json").read_text())) == 2
        assert text.index("Expert review") < text.index("Step 6")
