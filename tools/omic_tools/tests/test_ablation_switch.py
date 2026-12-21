"""Ablation switch (--disable-agents): a disabled sub-agent is neither offered to the planner nor asked
for by the reporter, its planned tasks are dropped, and with no agent disabled the prompts are the full
system's."""

import os
import sys
from types import SimpleNamespace

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO_ROOT)
agent_module = pytest.importorskip("agent.langgraph_agent")
from agent import prompt as prompts  # noqa: E402

Agent = agent_module.LangGraphOmniCellAgent
ALL = prompts.SUB_AGENT_NAMES
QUERY = "What are the key dysfunctional genes and pathways in Alzheimer's Disease?"
COHORTS = prompts.fixed_cohorts_list([("Alzheimer's Disease", "brain", [{"cell_type": "microglial cell"}])])


def _without(name):
    return tuple(agent for agent in ALL if agent != name)


def _report(agents):
    return prompts.reporter_prompt(QUERY, [], "", "", "", agents=agents)


def test_full_system_prompts_list_every_agent_and_step():
    plan = prompts.planner_prompt(QUERY, COHORTS)
    assert plan == prompts.planner_prompt(QUERY, COHORTS, ALL)
    for name in ALL:
        assert f"**{name}**" in plan
    assert "FIXED CELL-TYPE COHORTS" in plan and "**ALWAYS USE ScientistsAgent**" in plan
    assert prompts.PLANNER_SYSTEM_MESSAGE == prompts.planner_system_message(ALL)
    report = _report(ALL)
    for heading in ("Step 1: scRNA-seq Cohort Analysis Summary", "Step 2: Knowledge Graph Analysis",
                    "Step 3: Literature-Validated Targets", "Step 4: Pathway Enrichment Analysis",
                    "Step 5: Gene-Anchored Mechanistic Hypotheses", "Step 6: Conclusions"):
        assert heading in report
    assert "## DATA PROVENANCE" in report


@pytest.mark.parametrize("name", ALL)
def test_a_disabled_agent_is_not_offered_to_the_planner(name):
    plan = prompts.planner_prompt(QUERY, COHORTS, _without(name))
    assert f"**{name}**" not in plan
    assert f"{name} →" not in plan
    # The remaining agents are numbered 1..4
    assert "4. **" in plan and "5. **" not in plan


def test_without_omics_the_cohort_block_and_omics_steps_are_gone():
    agents = _without("OmicMiningAgent")
    plan = prompts.planner_prompt(QUERY, COHORTS, agents)
    assert "FIXED CELL-TYPE COHORTS" not in plan and "DEGs" not in plan
    assert "omics" not in prompts.planner_system_message(agents)
    report = _report(agents)
    assert "## EVIDENCE SOURCES" in report and "## DATA PROVENANCE" not in report
    assert "Step 1: Candidate Genes and Pathways" in report and "scRNA-seq Cohort" not in report
    assert "Step 4: Pathway Analysis" in report and "Enrichr" not in report


def test_without_kg_or_literature_their_report_steps_are_gone():
    no_kg = _report(_without("BioMarkerKGAgent"))
    assert "Knowledge Graph Analysis" not in no_kg and "Step 3: Literature-Validated Targets" in no_kg
    no_literature = _report(_without("PubMedResearcher"))
    assert "Literature-Validated Targets" not in no_literature and "Step 2: Knowledge Graph Analysis" in no_literature
    # Step numbers stay fixed, so "Step 5" is the hypotheses in every configuration
    assert "### Step 5: Gene-Anchored Mechanistic Hypotheses" in no_kg and "### Step 5: Gene-Anchored" in no_literature


def test_without_scientists_the_planner_does_not_require_them():
    plan = prompts.planner_prompt(QUERY, COHORTS, _without("ScientistsAgent"))
    assert "ScientistsAgent" not in plan


def test_planned_tasks_of_a_disabled_agent_are_dropped():
    fake = SimpleNamespace(disabled_agents=["ScientistsAgent"])
    tasks = [{"id": "task_1", "assigned_agent": "OmicMiningAgent"},
             {"id": "task_2", "assigned_agent": "ScientistsAgent"}]
    kept = Agent._drop_disabled_tasks(fake, tasks)
    assert [t["id"] for t in kept] == ["task_1"]
