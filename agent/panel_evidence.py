"""Extractive paper review over the existing expert stores. No downloads or KB builds."""
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from agent.primekg import symbols

TASK = ("Check every ranked hypothesis against the expert paper stores. Identify which "
        "anchor genes and mechanisms appear together, cite a passage and DOI, and flag "
        "unsupported links. Which 2025–26 study in the local collection bears on this "
        "mechanism, in what population or model, and what did it find? Abstain on gaps.")
STOP = set("""this that with which when what were from about these than does into most such their
using after have been also among more changes change involved each both under these they only
other between versus human shown study results associated findings found across disease alzheimer
data individuals analysis expression genes gene cell cells type types role rank hypothesis
the and for are was its had via not out has may from all into while these other could that
which between there this than their through during each only among those more""".split())
GENERAL = set("""signaling activity response loss protein pathway pathways dysregulation one increase
decrease regulation mediated derived activation reduced induced down increased beta receptor
interaction system process processing function network dependent cellular metabolism specific novel
gap classical coordinated glial stress inhibitory inhibitor death loss suppression progression altered
level levels involved collapse risk target combined mediated increased reduced different common""".split())
# Added 2026-12-21 for the PDAC and LUAD case studies (not in agent-evidence-ablation.patch): the
# disease names of these questions are context shared by every qualifying paper, never specific
# evidence. They stay searchable, unlike "alzheimer" in STOP, because one expert store holds both tumors.
GENERAL |= set("""pancreatic pancreas ductal adenocarcinoma pdac lung luad nsclc cancer cancers
tumor tumors tumour tumours carcinoma""".split())
CELL = re.compile(r"microgli|astrocy|neuron|oligodendro|endothel|pericy|macrophag|epitheli|fibroblast", re.I)
# Question pattern, and the pattern its disease must show in the front matter of an indexed paper.
# The first row is the original Alzheimer's rule; the other two were added 2026-12-21.
DISEASE_CONTEXT = ((r"alzheimer|\bAD\b", r"alzheimer"),
                   (r"pancrea|\bPDAC\b", r"pancrea"),
                   (r"\blung\b|\bLUAD\b|\bNSCLC\b", r"\blung\b|pulmonary"))


def compatible(query, paper):
    """Require disease context in the indexed paper, never just a cited reference."""
    for asked, required in DISEASE_CONTEXT:
        if re.search(asked, query, re.I):
            return bool(re.search(required, paper["title"] + " " + paper["abstract"]
                                  + " " + paper["body"][:2500], re.I))
    return True


def window_at(text, start, end):
    left = text.rfind(". ", max(0, start - 350), start)
    left = left + 2 if left >= 0 else max(0, text.rfind(" ", 0, max(0, start - 180)) + 1)
    right = text.find(". ", end, end + 350)
    while right > 0 and text[max(0, right-3):right] in ("Fig", "e.g", "i.e"):
        right = text.find(". ", right + 2, end + 380)
    if right < 0:
        right = text.find(" ", end + 190)
    prefix = re.match(r"[A-Z_]+ (?:paragraph|title) \d+ ", text[left:start])
    return left + (prefix.end() if prefix else 0), right + 1 if right >= 0 else len(text)


def words(text):
    return [t for t in re.findall(r"[a-z0-9]{3,}", text.lower()) if t not in STOP]


def clean(text):
    return " ".join(text.split())


def hypotheses(markdown):
    """Read the reporter's row-per-hypothesis and field/value layouts, without validation repeats."""
    sections = re.split(r"(?im)^#{1,6}\s*(?:\*\*)?step\s+(\d+)\b", markdown)
    if len(sections) > 1:
        markdown = dict(zip(sections[1::2], sections[2::2])).get("5", "")
    rows, rank, columns = {}, 0, {}
    for line in markdown.splitlines():
        if re.match(r"^#{1,6}\s*(?:Appendix|References)\b", line, re.I):
            break
        bare = line.replace("*", "").replace(chr(96), "").strip()
        heading = re.match(r"^#{1,6}\s*(?:\d+[\d.]*\s+)?(?:rank|hypothesis|H)\s*#?(\d+)\b", bare, re.I)
        if heading:
            rank = int(heading[1])
            rows.setdefault(rank, {"title": bare.lstrip("# ")})
        if not bare.startswith("|"):
            columns = {}
            m = re.match(r"^[-\s\d.]*gene anchors?(?:\(s\))?\s*:\s*(.+)", bare, re.I)
            if m and rank:
                rows[rank].setdefault("anchors", m[1])
            continue
        cells = [x.strip() for x in bare.strip("|").split("|")]
        if len(cells) < 2 or re.fullmatch("[-: ]+", cells[0]):
            continue
        if len(cells) > 2 and any("anchor" in x.lower() for x in cells[1:]) and "rank" in cells[0].lower():
            columns = {j: k for j, name in enumerate(cells) for k, key in
                       [("anchors", "anchor"), ("pathway", "pathway"), ("chain", "mechanistic")]
                       if key in name.lower()}
            continue
        if columns:
            m = re.search(r"\b(?:rank\s*|H)?(\d+)\b", cells[0], re.I)
            if m:
                rank = int(m[1])
                rows[rank] = {"title": cells[0], **{v: cells[j] for j, v in columns.items() if j < len(cells)}}
            continue
        field, value = cells[0].lower(), cells[1]
        if "rank" in field and "title" in field:
            m = re.search(r"\b(?:rank\s*|H)?(\d+)\b", value, re.I)
            rank = int(m[1]) if m else rank or 1
            rows.setdefault(rank, {})["title"] = value
        if rank:
            for name, key in [("anchor", "anchors"), ("pathway", "pathway"), ("mechanistic", "chain")]:
                if name in field:
                    rows[rank][key] = value
    return [dict(rank=i, genes=symbols(re.sub(r"\[[^]]+\]", " ", row.get("anchors", ""))),
                 text=clean(" ".join(row.get(k, "") for k in ("title", "pathway", "chain"))))
            for i, row in sorted(rows.items())]


def fingerprint(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def load_papers(folder, alias):
    """Join full text to metadata only when a title or DOI in the front matter identifies it."""
    store = folder / "ragstore/kv_store_full_docs.json"
    metadata = folder / "jsonl_cache" / (folder.name + ".jsonl")
    if not store.is_file() or not metadata.is_file():
        return
    records = {}
    for line in metadata.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("doi"):
                records[rec["doi"].lower()] = rec
    titles = {doi: fingerprint(rec.get("title") or "") for doi, rec in records.items()}
    for doc_id, doc in json.loads(store.read_text(encoding="utf-8")).items():
        text = clean(doc["content"])
        prefix = fingerprint(text[:5500])
        matches = [doi for doi, title in titles.items() if len(title) >= 25 and title in prefix]
        if len(matches) != 1:
            matches = [doi for doi in records if doi in text[:4500].lower()]
        if len(matches) != 1:
            continue
        rec = records[matches[0]]
        # Exclude the bibliography and the common "references" heading of journal PDFs.
        body = re.split(r"(?i)\b(?:references|bibliography)\s+(?:1[.\s]|[A-Z][a-z]+,)", text, 1)[0]
        yield dict(expert=alias, doc_id=doc_id, doi=rec["doi"], date=str(rec.get("date") or ""),
                   title=clean(rec.get("title") or ""), abstract=clean(rec.get("abstract") or ""),
                   body=body, preprint=rec["doi"].startswith(("10.1101/", "10.64898/", "10.21203/")))


class PaperPanel:
    def __init__(self, papers):
        self.papers = list(papers)
        self.tf, self.df = [], Counter()
        for paper in self.papers:
            counts = Counter(words((paper["title"] + " ") * 3 + paper["abstract"] + " " + paper["body"][:4200]))
            self.tf.append(counts)
            self.df.update(counts.keys())
        self.mean_len = sum(sum(c.values()) for c in self.tf) / max(1, len(self.tf)) or 1

    def search(self, question, expert=None, years=None):
        """BM25 over front matter. Keep the original paper text and locator with every answer."""
        terms = set(words(question))
        found = []
        for paper, counts in zip(self.papers, self.tf):
            if (expert and paper["expert"] != expert) or (years and paper["date"][:4] not in years):
                continue
            overlap = terms.intersection(counts)
            if len(overlap) < 2:
                continue
            k = 1.2 * (0.25 + 0.75 * sum(counts.values()) / self.mean_len)
            score = sum(math.log((1 + len(self.papers)) / (self.df[t] + 0.5))
                        * counts[t] * 2.2 / (counts[t] + k) for t in sorted(overlap))
            found.append((score, paper))
        return sorted(found, key=lambda pair: (-pair[0], pair[1]["doi"]))

    @staticmethod
    def passage(paper, field, start, end):
        return {**{k: v for k, v in paper.items() if k not in ("abstract", "body")},
                "field": field, "start": start, "end": end, "quote": paper[field][start:end]}

    def answer(self, question, expert=None, years=None):
        if years is None:
            years = set(re.findall(r"\b20[12]\d\b", question))
            if "2025–26" in question or "2025-26" in question:
                years.add("2026")
        hits = self.search(question, expert, years)
        if not hits:
            return None
        paper = hits[0][1]
        field = "abstract" if len(paper["abstract"]) >= 600 else "body"
        text = paper[field]
        start = 0
        if field == "body":
            # Truncated PubMed records are common. Find the start of the abstract in the full paper.
            start = max(0, text.find(paper["abstract"][:55]))
        return self.passage(paper, field, start, min(len(text), start + 2800))

    def check(self, hypothesis, known_dois=(), topic=""):
        """Separate literal anchor evidence from context. Never infer causal support from a match."""
        genes = hypothesis["genes"]
        query = hypothesis["text"]
        terms = set(words(query)) - {g.lower() for g in genes}
        known = {s.lower() for s in known_dois}
        pattern = re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, genes)) + r")(?![A-Za-z0-9])")
        best, recent = [], []
        cells = {c.lower() for c in CELL.findall(query)}
        for paper in self.papers:
            if not compatible(topic, paper):
                continue
            for field in ("abstract", "body"):
                text = paper[field]
                if not text:
                    continue
                for match in pattern.finditer(text) if genes else ():
                    start, end = window_at(text, *match.span())
                    window = text[start:end]
                    overlap = sorted(terms.intersection(words(window)))
                    matched = sorted(set(pattern.findall(window)))
                    local_cells = {c.lower() for c in CELL.findall(window)}
                    same_cell = bool(cells & local_cells)
                    if cells and local_cells and not same_cell:
                        continue
                    # Gene lists and figure labels are not mechanistic evidence.
                    if (len(re.findall(r"\b[A-Z][A-Z0-9-]{2,}\b", window)) > 10
                            or re.search(r"10\.\d{4,}/|\b\d{6,}\b|^\([A-Z]\) ", window)):
                        continue
                    if not same_cell and not (set(overlap) - GENERAL):
                        continue
                    evidence = self.passage(paper, field, start, end)
                    evidence.update(anchors=matched, overlap=overlap, previously_cited=paper["doi"].lower() in known)
                    evidence["cell_terms"] = sorted(cells & local_cells)
                    specific = {w for w in overlap if not CELL.match(w) and w not in GENERAL}
                    evidence["topic_terms"] = sorted(specific)
                    observation = bool(re.search(r"\b(?:higher|lower|show\w*|associat\w*|increas\w*|"
                                                 r"decreas\w*|enrich\w*|upregulat\w*|downregulat\w*|"
                                                 r"reduc\w*|observ\w*|identif\w*|correlat\w*)\b", window, re.I))
                    score = (bool(specific), same_cell, observation, genes[0] in matched,
                             not paper["preprint"], len(specific), len(matched),
                             field == "abstract", not evidence["previously_cited"])
                    best.append((score, evidence))
        for _, paper in self.search(query, years={"2025", "2026"}):
            if not compatible(topic, paper):
                continue
            body = paper["abstract"]
            for sentence in re.finditer(r"[^.!?]+[.!?]", body):
                overlap = sorted(terms.intersection(words(sentence[0])))
                local_cells = {c.lower() for c in CELL.findall(sentence[0])}
                if cells and local_cells and cells.isdisjoint(local_cells):
                    continue
                specific = {w for w in overlap if w not in GENERAL and not CELL.match(w)}
                finding = re.search(r"\b(?:increas|decreas|reduc|enrich|enhanc|exacerbat|downregulat|"
                                    r"upregulat|suppress|accumulat|delet|prevent|improv|distinguish|"
                                    r"higher|lower|correlat|protect|associat)\w*", sentence[0], re.I)
                if (finding and specific and len(overlap) >= 2 and 55 <= len(sentence[0]) <= 550
                        and (len(specific) >= 2 or bool(cells & local_cells))):
                    evidence = self.passage(paper, "abstract", *sentence.span())
                    evidence.update(overlap=overlap, previously_cited=paper["doi"].lower() in known)
                    recent.append(((len(specific), bool(cells & local_cells), not paper["preprint"],
                                    len(overlap)), evidence))
        primary = max(best, default=(None, None), key=lambda x: x[0])[1]
        context = max(recent, default=(None, None), key=lambda x: x[0])[1]
        if primary and primary["date"][:4] in {"2025", "2026"}:
            context = None  # The primary passage already answers the date-limited check.
        return dict(hypothesis=hypothesis, anchor_passage=primary, recent_context=context,
                    unchecked_genes=sorted(set(genes) - set(primary["anchors"] if primary else [])),
                    verdict=("anchor mentioned" if primary else "context only" if context else "no match"))


@lru_cache(maxsize=1)
def cached_panel():
    import yaml
    from utils.path_config import get_path, get_project_root
    folder = Path(get_path("cache.author_kb", absolute=True))
    cfg = Path(get_project_root()) / "configs/experts.yaml"
    experts = yaml.safe_load(cfg.read_text())["experts"]
    return PaperPanel(p for e in experts for p in load_papers(folder / e["cache_key"], e["alias"]))


def review(markdown, panel, known_dois=(), topic=""):
    return [panel.check(h, known_dois, topic) for h in hypotheses(markdown)]


def review_saved(markdown, context):
    try:
        panel = cached_panel()
        if not panel.papers:
            raise ValueError("No indexed papers")
        checks = review(markdown, panel, context.get("paper_dois", []), context.get("query", ""))
    except (OSError, KeyError, ValueError) as exc:
        return {"success": False, "error": f"Indexed papers unavailable ({type(exc).__name__})"}
    if not checks:
        return {"success": False, "error": "No ranked hypothesis parsed"}
    calls = [dict(tool="review_paper", args={"rank": c["hypothesis"]["rank"]}, output=c) for c in checks]
    return dict(success=True, result=render(checks), checks=checks, tool_outputs=calls)


def render(checks):
    lines = ["### Expert review of ranked hypotheses", "",
             "Which findings in the 2025–26 expert collections bear on these mechanisms? "
             "Passages identify overlap and gaps. They do not establish the proposed causal chains.", ""]
    if not checks:
        lines.append("No ranked hypothesis could be parsed for review.")
    for check in checks:
        h = check["hypothesis"]
        lines.extend([f"**H{h['rank']} · {check['verdict'].capitalize()}**", ""])
        anchor = check["anchor_passage"]
        if anchor:
            if anchor["topic_terms"]:
                lines.append("Shared terms in the passage — " + ", ".join(anchor["topic_terms"]) + ".")
            else:
                lines.append("The passage mentions an anchor and a cell type. The proposed mechanism is unverified.")
        if check["unchecked_genes"]:
            lines.append("Unconfirmed in the selected anchor passage — " + ", ".join(check["unchecked_genes"]))
        for field in ("anchor_passage", "recent_context"):
            ev = check[field]
            if field == "recent_context" and check["anchor_passage"] and check["anchor_passage"]["date"][:4] in {"2025", "2026"}:
                continue
            if not ev:
                lines.append("No qualifying 2025–26 context." if field == "recent_context"
                             else "No qualifying anchor passage. Keep this link provisional.")
                continue
            tag = "Anchor " + ", ".join(ev["anchors"]) if field == "anchor_passage" else "Recent context"
            if ev["preprint"]:
                tag += " (preprint)"
            lines.extend(["", f"{tag} · {ev['title']} · {ev['expert']} · {ev['date']} · "
                          f"[{ev['doi']}](https://doi.org/{ev['doi']}) · {ev['field']} {ev['start']}–{ev['end']}",
                          "", "> " + ev["quote"].strip().replace("<", "&lt;"), ""])
        lines.append("")
    return "\n".join(lines)
