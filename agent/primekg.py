"""Bounded, read-only PrimeKG retrieval. No generated Cypher, embeddings or KG LLM."""
import asyncio
import json
import os
import re
from collections import Counter
from pathlib import Path

from dotenv import dotenv_values
from neo4j import GraphDatabase, Query, READ_ACCESS

RESOLVE = """
MATCH (g:GeneOrProtein) WHERE g.name IN $symbols
RETURN g.name AS gene, collect(DISTINCT g.nodeId) AS ids
"""
DIRECT = """
UNWIND $ids AS id
MATCH (g:GeneOrProtein {nodeId: id})-[r:TARGET|ENZYME|CARRIER|TRANSPORTER|INTERACTS_WITH]-(n)
WHERE n:Drug OR n:Pathway
"""
# Second pass for seeds with no pathway. Never relabel a GO process as a pathway.
PROCESS = """
UNWIND $ids AS id
MATCH (g:GeneOrProtein {nodeId: id})-[r:INTERACTS_WITH]-(n:BiologicalProcess)
"""
FIELDS = """
RETURN g.name AS gene, g.nodeId AS gene_id, g.id AS gene_ref,
       type(r) AS relation, n.nodeId AS node_id, n.name AS name,
       n.source AS source, n.id AS ref,
       CASE WHEN n:Drug THEN 'Drug' WHEN n:Pathway THEN 'Pathway'
            ELSE 'BiologicalProcess' END AS kind,
       collect(DISTINCT startNode(r).nodeId) AS starts
ORDER BY gene, kind, node_id, relation
"""
SYMBOL = re.compile(r"(?<![\w-])[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*(?![\w-])")
IGNORE = set("AD KG GO DE DEG DEGS PPI RNA DNA FDR KEGG PMID DOI AND OR TOP".split())
# Added 2026-12-21 for the PDAC and LUAD case studies (not in agent-evidence-ablation.patch):
# disease abbreviations in a task text are not gene symbols, as with "AD" above.
IGNORE |= set("PDAC LUAD NSCLC".split())


def connect():
    from utils.path_config import get_path
    env_file = os.getenv("NEO4J_ENV_FILE") or get_path("config_files.db_env", absolute=True)
    cfg = {**dotenv_values(env_file), **os.environ}
    return GraphDatabase.driver(
        cfg["NEO4J_URI"], auth=(cfg["NEO4J_USERNAME"], cfg["NEO4J_PASSWORD"]),
        connection_timeout=5, connection_acquisition_timeout=10, max_transaction_retry_time=5)


def symbols(text):
    return list(dict.fromkeys(x for x in SYMBOL.findall(text) if x not in IGNORE and 2 <= len(x) <= 32))


def fetch(session, genes):
    """Resolve once, inspect primary results, follow gaps. Reject ambiguous symbols."""
    genes = list(dict.fromkeys(g for g in genes if isinstance(g, str) and SYMBOL.fullmatch(g)))
    if not genes or len(genes) > 256:
        raise ValueError("Provide between 1 and 256 gene symbols")

    def run(statement, **params):
        return [dict(r) for r in session.run(Query(statement, timeout=30), **params)]

    found = {r["gene"]: r["ids"] for r in run(RESOLVE, symbols=genes)}
    resolved = {g: found[g][0] for g in genes if len(found.get(g, [])) == 1}
    edges = run(DIRECT + FIELDS, ids=list(resolved.values())) if resolved else []
    pathways = {e["gene"] for e in edges if e["kind"] == "Pathway"}
    gaps = [g for g in resolved if g not in pathways]
    if gaps:
        edges.extend(run(PROCESS + FIELDS, ids=[resolved[g] for g in gaps]))
    for e in edges:
        e["starts"].sort()
    return dict(genes=genes, resolved=resolved, missing=[g for g in genes if g not in found],
                ambiguous=[g for g in genes if len(found.get(g, [])) > 1],
                process_followup=gaps, edges=edges)


def lookup(genes):
    with connect() as driver, driver.session(database=os.getenv("NEO4J_DATABASE", "neo4j"),
                                             default_access_mode=READ_ACCESS) as session:
        return fetch(session, genes)


def per_gene(data):
    """Keep evidence separate, so a query batch never implies a Cartesian product."""
    grouped = {g: [] for g in data["genes"]}
    for edge in data["edges"]:
        grouped[edge["gene"]].append(edge)
    for gene, edges in grouped.items():
        yield dict(gene=gene, node_id=data["resolved"].get(gene), edges=edges,
                   ambiguous=gene in data["ambiguous"], process_followup=gene in data["process_followup"])


def select(data, query="", limit=2):
    terms = set(re.findall(r"[a-z]{4,}", query.lower()))
    frequency = Counter(e["node_id"] for e in data["edges"])

    def rank(e):
        overlap = len(terms.intersection(re.findall(r"[a-z]{4,}", e["name"].lower())))
        return (-overlap, e["relation"] != "TARGET", -frequency[e["node_id"]], e["node_id"])

    selected = []
    for row in per_gene(data):
        for kind in ("Drug", "Pathway", "BiologicalProcess"):
            candidates = (e for e in row["edges"] if e["kind"] == kind)
            selected.extend(sorted(candidates, key=rank)[:limit if kind != "BiologicalProcess" else 1])
    return selected


def render(data, selected):
    """Render only returned rows, with IDs for checking against the stored graph."""
    lines = ["## Step 2: Knowledge Graph Analysis", "",
             f"PrimeKG resolved {len(data['resolved'])} of {len(data['genes'])} symbols. "
             "Each row is a direct edge. GO processes fill pathway gaps. "
             "A drug edge alone establishes neither efficacy nor indication.", ""]
    for label, key in [("Unresolved", "missing"), ("Ambiguous", "ambiguous")]:
        if data[key]:
            lines.append(f"{label} — " + ", ".join(data[key]))
    empty = sorted(set(data["resolved"]) - {e["gene"] for e in selected})
    if empty:
        lines.append("No matching relationship — " + ", ".join(empty))
    for kind, label in (("Drug", "Drug"), ("Pathway", "Pathway"), ("BiologicalProcess", "GO biological process")):
        rows = [e for e in selected if e["kind"] == kind]
        if rows:
            lines.extend(["", f"| Gene | {label} | Relationship | PrimeKG node IDs (gene / neighbor) | Source |",
                          "|---|---|---|---|---|"])
            for e in rows:
                name = " ".join(e["name"].split()).replace("|", "&#124;")
                lines.append(f"| {e['gene']} | {name} | {e['relation']} | {e['gene_id']} / {e['node_id']} "
                             f"| {e['source']} {e['ref']} |")
    return "\n".join(lines)


class BioMarkerKGAgent:
    name = "BioMarkerKGAgent"
    description = "Resolve gene symbols, read direct PrimeKG edges and follow up missing pathways."

    def __init__(self, retrieve=lookup):
        self.retrieve = retrieve

    async def execute(self, task, context=None):
        context = context or {}
        genes = [row["gene_name"] for row in context.get("top_genes", []) if row.get("gene_name")]
        genes = list(dict.fromkeys(genes + symbols(task) + symbols(context.get("query", ""))))[:256]
        try:
            data = await asyncio.to_thread(self.retrieve, genes)
            calls = [dict(tool="biomarker_kg_tool", args={"query": r["gene"]}, output=r)
                     for r in per_gene(data)]
            if not data["edges"]:
                return dict(success=False, error="No direct PrimeKG evidence for these symbols",
                            tool_outputs=calls)
            selected = select(data, context.get("query", "") + " " + task)
            return dict(success=True, result=render(data, selected), tool_outputs=calls,
                        iterations=2 + int(bool(data["process_followup"])), selected_edges=selected,
                        kg_coverage={k: v for k, v in data.items() if k != "edges"})
        except Exception as exc:
            return dict(success=False, error=f"PrimeKG lookup failed ({type(exc).__name__})")


def log_calls(directory, calls):
    with (Path(directory) / "kg_calls.jsonl").open("a", encoding="utf-8") as handle:
        for call in calls:
            handle.write(json.dumps(dict(query=call["args"]["query"],
                                         result=json.dumps(call["output"], ensure_ascii=False))) + "\n")
