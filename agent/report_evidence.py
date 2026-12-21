"""Hand off retrieved evidence without asking the writer to recreate edges or quotes."""
import json
import re
from pathlib import Path

from agent import panel_evidence, primekg

KG = "BioMarkerKGAgent"
PANEL = "ScientistsAgent"
KG_TASK = ("Read direct drug and pathway edges for the supplied DEG symbols from every cohort. "
           "List exact gene symbols in the task if no omics run is available. "
           "Follow up missing pathways with separate GO lookups.")
FORMAT = ("\nUse a Markdown table with Rank & Title, Gene Anchor(s), Pathway and Mechanistic Chain "
          "columns, one row per hypothesis. Use exact gene symbols in the anchor column. "
          "Treat a paper mentioning an anchor as a lead, never proof of the causal chain.")


def plan(tasks, enabled):
    """Apply the same contract to structured, JSON and fallback plans. Honor ablations."""
    tasks = [dict(t) for t in tasks if t["assigned_agent"] not in (PANEL, KG) or t["assigned_agent"] in enabled]
    for agent, instruction in ((KG, KG_TASK), (PANEL, panel_evidence.TASK)):
        if agent not in enabled:
            continue
        assigned = [t for t in tasks if t["assigned_agent"] == agent]
        if not assigned:
            task_id = f"evidence_{agent}"
            while any(t["id"] == task_id for t in tasks):
                task_id += "_1"
            assigned = [dict(id=task_id, assigned_agent=agent, description=instruction,
                             attempts=0, result=None, error=None, status="pending")]
            tasks.extend(assigned)
        for task in assigned:
            if instruction not in task["description"]:
                task["description"] += "\n" + instruction
    # Preserve order within each group. The panel must see the KG and literature tasks.
    order = {"OmicMiningAgent": 0, KG: 1, PANEL: 3}
    return sorted(tasks, key=lambda t: order.get(t["assigned_agent"], 2))


def reporter_prompt(prompt, enabled):
    if KG in enabled:
        # Retire the conflicting "include every interaction" instruction in KG-enabled runs.
        prompt = prompt.partition("\n## DRUG-TARGET NETWORK FIGURE (REQUIRED)")[0]
        prompt += ("\nFor Step 2 output only the heading '## Step 2: Knowledge Graph Analysis'. "
                   "The program inserts the direct edges and network. Do not emit graph-spec. "
                   "Elsewhere attribute only retrieved edges to PrimeKG. Separate literature and "
                   "hypotheses from graph observations. Do not infer a target from co-mention.")
    if PANEL in enabled:
        prompt += FORMAT + "\nUse the panel's gaps to qualify claims before scoring."
    return prompt


def network(edges):
    """Only TARGET edges can enter the direct drug-target plot."""
    pairs, nodes = {}, {}
    for e in edges:
        if e["kind"] != "Drug" or e["relation"] != "TARGET":
            continue
        gene, drug = e["gene"], e["name"]
        nodes[gene] = dict(id=gene, type="gene")
        nodes[drug] = dict(id=drug, type="drug", status="unknown")
        pairs[gene, drug] = dict(source=gene, target=drug, type="target-drug",
                                 evidence=f"PrimeKG {e['gene_id']}/{e['node_id']}")
    if len(pairs) < 3:
        return ""
    spec = dict(title="Direct drug–target edges in PrimeKG", nodes=list(nodes.values()), edges=list(pairs.values()))
    fence = chr(96) * 3
    return "\n\n" + fence + "graph-spec\n" + json.dumps(spec, ensure_ascii=False) + "\n" + fence


def put_step2(report, section):
    """Replace the model's graph section, or insert it before the next numbered step."""
    headings = list(re.finditer(r"(?im)^#{1,6}\s*(?:\*\*)?Step\s+([2-6])\b.*$", report))
    if not headings:
        return report.rstrip() + "\n\n" + section
    start = headings[0].start()
    end = start
    if headings[0][1] == "2":
        if len(headings) > 1:
            end = headings[1].start()
        else:
            trailing = re.search(r"(?im)^#{1,6} +(References|Appendix|Conclusions)\b", report[start:])
            end = start + trailing.start() if trailing else len(report)
    return report[:start] + section + "\n\n" + report[end:]


def finalize(report, state, directory, enabled):
    """Runs on the actual final text, since the lead writer can change the panel's draft."""
    outputs = state.get("agent_outputs", {})
    completed = [t for t in state["plan"] if t["status"] == "completed"]
    if KG in enabled:
        kg = [outputs[t["id"]] for t in completed if t["assigned_agent"] == KG and t["id"] in outputs]
        tables = [r["result"] for r in kg if r.get("selected_edges")]
        edges = list({(e["gene_id"], e["relation"], e["node_id"]): e
                      for r in kg for e in r.get("selected_edges", [])}.values())
        if len(tables) > 1:
            coverage = [r["kg_coverage"] for r in kg if r.get("kg_coverage")]
            combined = {key: list(dict.fromkeys(g for c in coverage for g in c[key]))
                        for key in ("genes", "missing", "ambiguous", "resolved")}
            section = primekg.render(combined, edges)
        else:
            section = tables[0] if tables else "## Step 2: Knowledge Graph Analysis\n\nNo verified PrimeKG results."
        report = re.sub(r"(?s)\x60{3}(?:graph-spec|network-spec|graphspec)\s+.*?\x60{3}", "", report)
        report = put_step2(report, section + network(edges))
    if PANEL in enabled and any(t["assigned_agent"] == PANEL for t in completed):
        try:
            result = panel_evidence.review_saved(report, dict(
                paper_dois=state.get("shared_data", {}).get("paper_dois", []), query=state.get("query", "")))
            if result["success"]:
                (Path(directory) / "panel_review.json").write_text(
                    json.dumps(result["checks"], indent=2), encoding="utf-8")
                review = result["result"]
            else:
                review = "### Expert review unavailable\n\n" + result["error"]
        except (OSError, KeyError, ValueError) as exc:
            review = "### Expert review unavailable\n\nNo paper verification (" + type(exc).__name__ + ")."
        boundary = re.search(r"(?im)^#{1,6}\s*(?:\*\*)?(?:Step\s+6\b|References\b|Appendix\b)", report)
        pos = boundary.start() if boundary else len(report)
        report = report[:pos].rstrip() + "\n\n" + review + "\n\n" + report[pos:]
    return report
