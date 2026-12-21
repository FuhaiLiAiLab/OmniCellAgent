"""Replay only cached findings. No planner, LLM, internet, omics or original session writes."""
import argparse
import asyncio
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent import panel_evidence as pe, primekg as kg, report_evidence as rep

SESSIONS = ("ABL2_FULL_1 ABL2_FULL_2 ABL2_NO_EXPERT_B ABL2_NO_KG ABL2_NO_EXPERT "
            "ABL2_NO_LIT ABL2_NO_WEB ABL2_NO_OMICS ABL2_SINGLE ABL2_SINGLE2 ABL2_PRIOR "
            "AD_ablation_FULL AD_ablation_NO_EXPERT AD_ablation_NO_OMICS").split()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(paths):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def validate(db, edges):
    """Independently follow each displayed neighbor back to the exact seed and verify its fields."""
    query = """
    UNWIND $rows AS row
    MATCH (n:_Entity_ {nodeId: row.node_id})-[rel]-(g:GeneOrProtein {nodeId: row.gene_id})
    WHERE row.kind IN labels(n) AND n.name = row.name AND g.name = row.gene
      AND type(rel) = row.relation AND n.source = row.source AND n.id = row.ref
    RETURN count(DISTINCT row.idx) AS verified
    """
    return db.run(query, rows=[dict(e, idx=i) for i, e in enumerate(edges)]).single()["verified"]


def metric(sc, run, parsed, universe):
    result, details, _, _ = sc.m6(run, parsed, universe)
    return result["all"]["traceable"], details


def qa(panel, base, out, reference):
    """Questions only go to retrieval. Old arm answers and keys are read separately for scoring."""
    specs = json.loads((base / "scripts/questions.json").read_text())["questions"]
    docs = {k: (base / f"answers_{k}.md").read_text() for k in ("neuroscience", "genomics")}
    results = []
    for spec in specs:
        if spec["kind"] != "kb":
            continue
        qid = spec["id"]
        evidence = panel.answer(spec["question"], spec["expert"])
        row = dict(id=qid, recent=qid in {"N06", "N07", "N08", "G02"}, evidence=evidence)
        if reference:
            row["correct_source"] = bool(evidence and evidence["doc_id"] == reference[spec["source"]][0])
        text = docs[spec["expert"].removesuffix("Expert").lower()]
        block = re.split(r"(?m)^## [GN]\d\d ", text.split("## " + qid + " ", 1)[1])[0]
        arms = re.split(r"(?m)^### Arm [ABC] .*?\n", block)[1:]
        assert len(arms) == 3
        answers = {arm: re.sub(r"(?m)^\*Grading note:.*$", "", a) for arm, a in zip("ABC", arms)}
        answers["extract"] = evidence["quote"] if evidence else ""
        for arm, answer in answers.items():
            row[arm] = [any(word.lower() in answer.lower() for word in terms) for terms in spec["markers"]]
        print(qid, row.get("correct_source"), *(sum(row[a]) for a in answers), flush=True)
        # Post-hoc study-specific names from the existing keys, scored identically on all arms.
        # Presence can be correct, negated or incidental. It is not a correctness grade.
        names = {"N06": ["PLA2G2F"], "N07": ["GFAP", "KLF4", "LINGO1", "ATP8B1", "RELN", "MEF2C"],
                 "N08": ["AP-1", "STAT", "BACH"], "G02": ["SST", "FKBP5", "ELFN1", "MAD1L1", "KCNIP4"]}
        if qid in names:
            row["key_names"] = names[qid]
            row["mentions"] = {arm: [name for name in names[qid]
                                     if re.search(r"\b" + re.escape(name) + r"\b", answer, re.I)]
                               for arm, answer in answers.items()}
        results.append(row)
    dump(out / "questions.json", results)


async def replay(args):
    root, out = args.root.resolve(), args.out.resolve()
    sessions = root / "webapp/sessions"
    if out.is_relative_to(sessions.resolve()) or out.is_relative_to((root / "cache").resolve()):
        raise ValueError("Use a new folder outside webapp/sessions and cache")
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root / "docs/revision/subagent-ablation-v2/scripts"))
    import score_v2 as sc
    inputs = set()
    for name in SESSIONS:
        folder = sessions / name
        for pattern in ("*.jsonl", "run_config.json", "*.md", "network_plots/*.spec.json",
                        "omic_*/differential_expression/significant_genes_by_fdr.csv"):
            inputs.update(folder.glob(pattern))
    inputs.update((sessions / "ABL2_FULL_1").glob("omic_*/discovery/differential_expression/*.csv"))
    inputs.update((sessions / "ABL2_FULL_1").glob("omic_*/differential_expression/discovery_replication*"))
    before = digest(inputs)
    dump(out / "inputs.json", before)
    universe = sc.load_reference(sessions / "ABL2_FULL_1").universe
    panel = pe.cached_panel()
    qa(panel, root / "docs/revision/expert-test", out,
       json.loads(args.reference.read_text()) if args.reference else {})
    docs = {p["doc_id"]: p for p in panel.papers}
    summary = []
    with kg.connect() as driver, driver.session(database=os.getenv("NEO4J_DATABASE", "neo4j"),
                                                default_access_mode=kg.READ_ACCESS) as db:
        for sid in SESSIONS:
            path = sessions / sid
            report = sc.find_report(path)
            if not report:
                summary.append(dict(session=sid, skipped="no ranked report"))
                continue
            parsed = sc.parse_report(report, universe)
            data = SimpleNamespace(path=path, is_session=True,
                                   tasks=sc.load_jsonl(path / "task_outputs.jsonl") if (path / "task_outputs.jsonl").exists() else [],
                                   kg_calls=sc.load_jsonl(path / "kg_calls.jsonl") if (path / "kg_calls.jsonl").exists() else [])
            saved = path / "run_config.json"
            topic = (json.loads(saved.read_text()).get("query") if saved.exists() else "") or "Alzheimer disease"
            original, claims = metric(sc, data, parsed, universe)
            item = dict(session=sid, truncated=parsed.cut_off, original=original)
            folder = out / sid
            folder.mkdir()
            raw = report.read_text()
            old_tools = json.dumps(data.tasks, ensure_ascii=False).lower()
            saved_queries = [query for query, _ in sc.kg_records(data)]
            seeds = sorted(sc.genes_in(" ".join(saved_queries), universe))
            genes = []
            for f in sorted(path.glob("omic_*/differential_expression/significant_genes_by_fdr.csv")):
                with f.open() as stream:
                    genes.extend(row["Name"] for row in list(csv.DictReader(stream))[:25])
            genes = list(dict.fromkeys(genes)) or seeds
            if genes:
                # Use the exact original query symbols as a secondary matched comparison.
                if seeds:
                    same = kg.fetch(db, seeds)
                    item["old_query_genes"] = len(seeds)
                    item["same_query_gene_coverage"] = len({e["gene"] for e in same["edges"]})
                    item["same_query_edges"] = len(same["edges"])
                    item["same_query_drug_pathway"] = len({e["gene"] for e in same["edges"]
                                                          if e["kind"] in {"Drug", "Pathway"}})
                    old_logs = [text for _, text in sc.kg_records(data)]
                    item["old_seed_mentions"] = len(set(seeds) & sc.genes_in(" ".join(old_logs), universe))
                    same_run = SimpleNamespace(path=path, is_session=True, tasks=[],
                                               kg_calls=[dict(query=r["gene"], result=json.dumps(r)) for r in kg.per_gene(same)])
                    item["frozen_same_genes"], _ = metric(sc, same_run, parsed, universe)
                ctx = dict(query=topic, top_genes=[dict(gene_name=g) for g in genes])
                result = await kg.BioMarkerKGAgent().execute(rep.KG_TASK, ctx)
                if not result["success"]:
                    raise RuntimeError(sid + " " + result["error"])
                kg.log_calls(folder, result["tool_outputs"])
                fresh = SimpleNamespace(path=path, is_session=True, tasks=[], kg_calls=sc.load_jsonl(folder / "kg_calls.jsonl"))
                item["frozen_new_log"], frozen = metric(sc, fresh, parsed, universe)
                dump(folder / "original_claims.json", frozen)
                edges = result["selected_edges"]
                selected = {(e["gene"], e["node_id"], e["relation"]) for e in edges}
                assert len(selected) == len(edges)
                verified = validate(db, edges)
                assert verified == len(edges)
                dump(folder / "displayed_edges.json", edges)
                section = result["result"] + rep.network(edges)
                (folder / "step2.md").write_text(section)
                new_rep = sc.parse_report(folder / "step2.md", universe)
                item["section"], rebuilt = metric(sc, fresh, new_rep, universe)
                dump(folder / "parsed_section.json", rebuilt)
                item["old_log_new_section"], _ = metric(sc, data, new_rep, universe)
                item["mixed_old_network"], _ = metric(sc, fresh, SimpleNamespace(
                    step2=new_rep.step2, body=parsed.body, specs=parsed.specs), universe)
                item.update(genes=len(genes), verified_rows=verified, covered=len({e["gene"] for e in edges}),
                            direct_drug_or_pathway_genes=len({e["gene"] for e in edges
                                                              if e["kind"] in {"Drug", "Pathway"}}),
                            drugs=sum(e["kind"] == "Drug" for e in edges),
                            pathways=sum(e["kind"] == "Pathway" for e in edges),
                            processes=sum(e["kind"] == "BiologicalProcess" for e in edges))
            if parsed.step5:
                panel_result = pe.review_saved(raw, dict(query=topic))
                if not panel_result["success"]:
                    raise RuntimeError(sid + " " + panel_result["error"])
                checks = panel_result["checks"]
                evidence = [ev for c in checks for ev in (c["anchor_passage"], c["recent_context"]) if ev]
                for ev in evidence:
                    paper = docs[ev["doc_id"]]
                    assert paper["doi"] == ev["doi"] and paper[ev["field"]][ev["start"]:ev["end"]] == ev["quote"]
                expected = {int(b["number"]) for b in parsed.blocks}
                ranks = {c["hypothesis"]["rank"] for c in checks}
                if expected and ranks != expected:
                    raise ValueError(f"{sid} parsed {ranks}, expected {expected}")
                anchors = [c["anchor_passage"] for c in checks if c["anchor_passage"]]
                for ev in anchors:
                    assert all(g in ev["quote"] for g in ev["anchors"])
                report_text = raw.lower()
                historical = old_tools + "\n" + report_text
                normalized = pe.fingerprint(historical)
                new_anchors = [ev for ev in anchors if ev["doi"].lower() not in historical
                               and ev["doi"].lower().split("/", 1)[-1] not in historical
                               and pe.fingerprint(ev["title"]) not in normalized]
                item.update(hypotheses=len(checks), anchor_passages=len(anchors),
                            recent_anchors=sum(ev["date"][:4] in {"2025","2026"} for ev in anchors),
                            anchor_and_topic=sum(bool(ev["topic_terms"]) for ev in anchors),
                            anchor_and_cell=sum(bool(ev["cell_terms"]) for ev in anchors),
                            context_only=sum(c["verdict"] == "context only" for c in checks),
                            abstentions=sum(c["verdict"] == "no match" for c in checks),
                            new_anchor_dois=len({ev["doi"] for ev in new_anchors}), verified_quotes=len(evidence))
                dump(folder / "review.json", checks)
                (folder / "review.md").write_text(panel_result["result"])
            summary.append(item)
            print(json.dumps(item), flush=True)
            dump(out / "metrics.json", summary)
    assert before == digest(inputs)
    dump(out / "metrics.json", summary)
    dump(out / "verified.json", dict(host=socket.gethostname(), job=os.getenv("SLURM_JOB_ID"),
                                     cuda=os.getenv("CUDA_VISIBLE_DEVICES"), unchanged_files=len(inputs),
                                     expert_papers=len(docs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", type=Path, help="Optional independent question source mapping")
    asyncio.run(replay(parser.parse_args()))
