#!/usr/bin/env python3
"""
LangGraph-based OmniCellAgent for biomedical research.

This module implements a hierarchical agent system using LangGraph with:
1. A planning phase to break down user queries
2. Sub-agent execution for specialized tasks
3. Re-planning capability when tasks fail
4. Comprehensive reporting with detailed process information
"""

import asyncio
import argparse
import getpass
import json
import os
import re
import time
import logging
import uuid
from datetime import datetime
from typing import Optional, Dict, Any, List, Literal, TypedDict, Annotated
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

# Gemini uses GEMINI_API_KEY; GOOGLE_API_KEY is only a fallback because it may hold a
# Custom-Search-only key (see GOOGLE_SEARCH_API_KEY in tools/google_search_tools)
if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
    os.environ["GEMINI_API_KEY"] = getpass.getpass("Enter your Gemini API key: ")

import sys
# Add project root to Python path for absolute imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import path config
from utils.path_config import get_path
from utils.usage_tracker import (UsageTracker, LLMUsageCallback, usage_label,
                                 set_current_tracker, get_current_tracker)

# Suppress INFO logs
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("paperscraper").setLevel(logging.ERROR)

# LangGraph and LangChain imports
from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk, SystemMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import tool
import operator

# Global session directory for tools (set when agent is initialized)
_GLOBAL_SESSION_DIR: Optional[str] = None
_GLOBAL_SESSION_ID: Optional[str] = None

# Import tool functions directly (these are clean async functions without AutoGen dependencies)
from tools.pubmed_tools.query_pubmed_tool import query_medical_research_async
from tools.pubmed_tools.get_papers_info_tools import NUM_PAPERS_TO_DOWNLOAD
from tools.google_search_tools.google_search_w3m import google_search, web_search_tool
# Lite PubMed search (no PDF download, just metadata + abstracts)
from langchain_community.tools.pubmed.tool import PubmedQueryRun
from langchain_community.utilities.pubmed import PubMedAPIWrapper
from tools.scientist_rag_tools.scientist_tool import query_expert_kb, get_available_experts, get_built_experts
from agent import primekg, panel_evidence, report_evidence

# Add omic_tools to path for proper imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools', 'omic_tools'))
from omic_fetch_analysis_workflow import omic_fetch_analysis_workflow as _omic_workflow
import oca_metacell_loader
from tools.omic_tools.cell_type_lookup import (LOOKUP_COLUMNS, available_cell_types, format_cell_types,
                                               read_lookup_metadata)
# The AD case study's sex-stratified models and figure, and the volcano plots' facts for the reporter
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import run_ad_sex_stratified as ad_sex_stage
import run_sex_stratified as sex_stage
from donor_sampling import disease_key
from omic_analysis_components import VOLCANO_LABEL_GENES

# Import prompts
from utils.prompt import (
    MAGNETIC_ONE_ORCHESTRATOR_PROMPT, 
    SEARCH_AGENT_SYSTEM_MESSAGE_v1,
    PUBMED_AGENT_SYSTEM_MESSAGE_v1
)
# This agent's own prompts (system messages, task messages, planner/replanner/reporter prompts)
from agent import prompt as prompts


# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def extract_text_from_llm_response(content) -> str:
    """
    Extract text from LLM response content.
    Handles Gemini's various response formats:
    - String: returned as-is
    - List of dicts with 'text' key: extracts and joins text
    - List of strings: joins them
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for part in content:
            if isinstance(part, dict) and 'text' in part:
                texts.append(part['text'])
            elif isinstance(part, str):
                texts.append(part)
            else:
                texts.append(str(part))
        return "".join(texts)
    return str(content)


# ==============================================================================
# STATE DEFINITIONS
# ==============================================================================

# Pydantic models for structured LLM output (more robust than JSON parsing)
from pydantic import BaseModel, Field
from typing import List as PyList

class PlannedTask(BaseModel):
    """A single task in the research plan"""
    id: str = Field(description="Unique task identifier like task_1, task_2, etc.")
    description: str = Field(description="Detailed description of what this task should accomplish")
    assigned_agent: str = Field(description="Agent to execute this task: OmicMiningAgent, BioMarkerKGAgent, PubMedResearcher, ScientistsAgent, or GoogleSearcher")

class ResearchPlan(BaseModel):
    """Structured research plan output"""
    analysis: str = Field(description="Brief analysis of the query and research strategy")
    tasks: PyList[PlannedTask] = Field(description="List of tasks to execute in order")


class SubTask(TypedDict):
    """Represents a single sub-task in the plan"""
    id: str
    description: str
    assigned_agent: str
    status: Literal["pending", "in_progress", "completed", "failed"]
    result: Optional[str]
    error: Optional[str]
    attempts: int


class AgentState(TypedDict):
    """Main state for the LangGraph agent system"""
    # User input
    query: str
    session_id: str
    
    # Planning state
    plan: List[SubTask]
    current_task_index: int
    plan_revision_count: int
    max_plan_revisions: int
    
    # Execution state
    messages: Annotated[List[BaseMessage], operator.add]
    agent_outputs: Dict[str, Any]
    
    # Structured data for cross-agent sharing (programmatic, not via LLM parsing)
    shared_data: Dict[str, Any]  # Keys: 'top_genes', 'paper_dois', 'pathways', etc.
    
    # Process tracking for comprehensive reporting
    process_log: List[Dict[str, Any]]
    
    # Final output
    final_report: Optional[str]
    status: Literal["planning", "executing", "replanning", "reporting", "completed", "failed"]


# ==============================================================================
# TOOL WRAPPERS FOR LANGCHAIN
# ==============================================================================

def create_session_dir(session_id: str) -> str:
    """Create and return session directory path"""
    global _GLOBAL_SESSION_DIR, _GLOBAL_SESSION_ID
    sessions_base = get_path('sessions.base', absolute=True, create=True)
    session_dir = os.path.join(sessions_base, session_id)
    os.makedirs(session_dir, exist_ok=True)
    _GLOBAL_SESSION_DIR = session_dir
    _GLOBAL_SESSION_ID = session_id
    return session_dir


def get_current_session_dir() -> str:
    """Get the current session directory, creating a default if not set"""
    global _GLOBAL_SESSION_DIR, _GLOBAL_SESSION_ID
    if _GLOBAL_SESSION_DIR is None:
        session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        _GLOBAL_SESSION_DIR = create_session_dir(session_id)
    return _GLOBAL_SESSION_DIR


def get_current_session_id() -> str:
    """Get the current session ID"""
    global _GLOBAL_SESSION_ID
    if _GLOBAL_SESSION_ID is None:
        # Trigger session creation
        get_current_session_dir()
    return _GLOBAL_SESSION_ID


@tool
def omic_analysis_tool(
    disease: Optional[str] = None,
    cell_type: Optional[str] = None,
    organ: Optional[str] = None,
    label: str = "disease",
    control_cell_type: Optional[str] = None,
    disease_cell_label: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run a single-cell RNA-seq (scRNA-seq) cohort analysis: gene expression
    profiling, differential expression, and KEGG pathway enrichment.

    DATA TYPE: This tool operates on a COHORT of scRNA-seq data drawn from a
    metacell atlas (the OCA metacell release when configs/paths.yaml sets
    external.oca_release_root, otherwise OmniCellTOSG). Samples are metacells
    (aggregates of cells of one cell type; the result's `sample_unit` says how
    they were built), NOT single cells, donors or bulk RNA-seq libraries.
    Reports based on this tool's output MUST describe the analysis as
    single-cell at metacell level, not bulk.

    PROTOCOL (label="disease"): discovery and replication. The cohort is divided
    into two halves that share no person; genes are selected in the discovery
    half and confirmed in the replication half. Only replicated genes are
    returned as differentially expressed. A cohort that cannot be divided into
    two halves returns no analysis.

    Args:
        disease: Disease name to analyze. Examples: "lung adenocarcinoma",
            "Alzheimer disease", "breast cancer". For label="disease", if no
            disease has this exact name, no analysis is run and the result lists
            the closest disease names.
        cell_type: Cell type filter. Examples: "microglial cell", "astrocyte",
            "acinar cell". Required for label="disease": without it no analysis
            is run, and the result lists the cell types available for the
            disease and organ.
        organ: Organ filter (IMPORTANT for memory efficiency). Examples:
            "lung", "brain", "breast", "pancreas".
        label: Column used to define the two groups for differential expression.
            - "disease" (default): disease cells vs normal cells that pass the
              same cell-type (or `control_cell_type`) and organ filters. Both
              groups come only from datasets that hold disease and normal cells;
              the normal cells are not matched by protocol, age or sex. The DE
              model adjusts for source dataset and for chrY expression (male RNA
              share), not for age. Requires `disease` to be set. For some
              case-study cohorts no dataset holds both groups; the normal cells
              then come from other studies, the result's `control_source` is
              "other_datasets" and `control_note` says what that means.
            - "gender": female vs male within the queried subset (e.g. within
              a disease cohort or within an organ).
            - "cell_type": cell-type-stratified comparison.
        control_cell_type: Optional cell type of the normal (control) group when
            it differs from `cell_type`, e.g. tumour cells, which have no normal
            counterpart with the same name. Only for label="disease".
        disease_cell_label: Optional original (source-study) label that the
            disease cells must also carry, e.g. "Malignant epithelial cell".
            Only for label="disease".

    Returns:
        Dict with analysis results including top genes, enrichment data,
        plot paths, and provenance fields:
            - `data_type`: always "single-cell RNA-seq (scRNA-seq) cohort"
            - `sample_unit`: what `num_samples` counts (metacells)
            - `top_genes_by_fdr`: the differentially expressed genes with lowest FDR;
              for label="disease" the replicated genes (p < 0.05 in both halves,
              same direction) ranked by the replication half's p-value, with the
              replication half's fold change and p-value and the discovery half's
            - `discovery_replication`: for label="disease", how the two halves
              were formed (`route`), each half's studies, metacells and persons
              per group, the numbers of tested, discovery and replicated genes,
              and the correlation of the two halves' fold changes
            - `enrichment_top_terms`: significant Enrichr terms (adjusted p < 0.05)
              of the up- and down-regulated lists, per library; an empty list
              means no term of that library was significant
            - `qc_highest_mean_expression_genes`: most abundant genes, a check
              of cell identity, not a disease signal
            - `requested_label`: the label you requested
            - `actual_label`: the label actually used for the DE comparison
              (may differ if automatic fallback kicked in)
            - `label_fallback_message`: human-readable explanation when the
              requested label had <2 classes and a fallback was chosen
              (None when no fallback was needed)
            - `control_source`: "shared_datasets" (both groups from the same
              studies) or "other_datasets" (normal cells from other studies)
            - `control_note`: what "other_datasets" means for the result (None
              otherwise)
    """
    try:
        # Use the global session directory
        session_dir = get_current_session_dir()
        # Each cell-type run gets its own subfolder, so several OmicMiningAgent
        # tasks in one session (e.g. CASE_STUDY_COHORTS) do not overwrite each other.
        if cell_type:
            session_dir = os.path.join(session_dir, cohort_folder_name(cell_type, label))
        # Set in code from CASE_STUDY_COHORTS, never by the LLM, so they stay out of
        # prompts and tool arguments.
        keep_unknown_donor = (cell_type or "").lower() in case_study_keep_unknown_cell_types(disease)
        borrow_controls = (cell_type or "").lower() in case_study_flag_cell_types(disease, "borrow_controls")

        params = {
            "session_dir": session_dir,
            "enable_differential_expression": True,
            "enable_plotting": True,
            "label": label,
            "keep_unknown_donor": keep_unknown_donor,
        }
        if borrow_controls:
            params["borrow_controls"] = True

        if disease:
            params["disease"] = disease
        if cell_type:
            params["cell_type"] = cell_type
        if organ:
            params["organ"] = organ
        if control_cell_type:
            params["control_cell_type"] = control_cell_type
        if disease_cell_label:
            params["disease_cell_label"] = disease_cell_label

        if not disease and not cell_type:
            return {"success": False, "message": "Provide at least 'disease' or 'cell_type'"}

        # Pooling every cell type would mix disease effects with cell-type composition, so a
        # disease-vs-normal run needs a cell type and a database disease name, and the cell type
        # must meet the analysis minimum, which is what the lookup lists; otherwise return the
        # cell types or disease names to choose from instead. The lookup counts one cell type
        # for both groups within shared datasets, so a cohort with its own control cell type or
        # disease-cell label, or one allowed to borrow controls, is left to the sampler, which
        # enforces the same minimum.
        lookup = (_cell_type_lookup(disease, organ)
                  if (label or "disease").lower() == "disease" and disease else None)
        reason = None
        if lookup is not None:
            minimum = lookup["min_metacells"]
            listed = {name.lower() for name in lookup["cell_types"]["cell_type"]}
            if not lookup["disease_found"]:
                reason, problem = "disease_not_found", "the disease name was not found"
            elif not cell_type:
                reason, problem = ("cell_type_required",
                                   "a disease-vs-normal comparison needs one cell type, and none was given")
            elif (not (control_cell_type or disease_cell_label or borrow_controls)
                  and cell_type.lower() not in listed):
                reason, problem = ("cell_type_below_minimum",
                                   f'cell type "{cell_type}" does not have at least {minimum} disease and '
                                   f"{minimum} normal metacells from datasets that hold both groups, "
                                   f"the minimum for an analysis")
        if reason:
            return {
                "success": False,
                "reason": reason,
                "message": f"No analysis was run: {problem}.\n\n" + format_cell_types(lookup),
                "cell_type_options": {
                    "disease": lookup["disease_name"] or disease,
                    "organ": organ,
                    "cell_types": lookup["cell_types"]["cell_type"].tolist(),
                    "disease_candidates": lookup["disease_candidates"],
                },
            }

        result = _omic_workflow(**params)
        # Cohort diagnostics stay in the session files (cohort_diagnostics.json,
        # COHORT_DIAGNOSTICS.txt); no agent, prompt or report receives them.
        if isinstance(result, dict):
            result.pop("cohort_diagnostics", None)
            result.pop("cohort_verdict", None)
            # The most abundant genes only confirm the cell type; pass them under a name that says so
            names = result.pop("top_gene_names", None) or []
            values = result.pop("top_gene_values", None) or []
            result.pop("top_gene_indices", None)
            if names:
                result["qc_highest_mean_expression_genes"] = {
                    "note": ("Highest mean expression (CP10K) over both groups: a check that the intended "
                             "cell type was retrieved, not a disease signal or differential expression."),
                    "genes": [{"gene": g, "mean_cp10k": round(float(v), 1)} for g, v in zip(names, values)],
                }
        return result

    except Exception as e:
        import traceback
        return {
            "success": False,
            "message": f"Error in omic analysis: {str(e)}",
            "traceback": traceback.format_exc()
        }


def cohort_folder_name(cell_type: str, label: str = "disease") -> str:
    """omic_analysis_tool's subfolder of the session folder for one cell type's run."""
    slug = re.sub(r"[^a-z0-9]+", "_", cell_type.split(";")[0].lower()).strip("_")
    suffix = "" if label == "disease" else f"_{label}"
    return f"omic_{slug}{suffix}"


def _cell_type_lookup(disease: Optional[str], organ: Optional[str]) -> Dict[str, Any]:
    """available_cell_types for a disease and organ, counted the way omic_analysis_tool selects
    each cell type (keep_unknown_donor set from CASE_STUDY_COHORTS)."""
    # The configured metacell source: the OCA release when set, otherwise OmniCellTOSG
    release = oca_metacell_loader.release_root()
    if release:
        metadata = oca_metacell_loader.read_metadata(release, columns=LOOKUP_COLUMNS)
    else:
        metadata = read_lookup_metadata(os.path.join(
            get_path("external.omnicell_data_root", absolute=True), "cell_metadata_with_mappings.parquet"))
    return available_cell_types(metadata, disease, organ,
                                keep_unknown_donor=case_study_keep_unknown_cell_types(disease))


@tool
async def pubmed_search_tool(query: str) -> str:
    """
    Search PubMed for biomedical literature and research papers.
    Automatically detects gene names and performs dual searches for better coverage:
    1. Original query (e.g., "EGFR lung cancer")
    2. Gene-specific exact match search (e.g., "EGFR[Title/Abstract]")
    
    Returns FULL paper content without truncation for comprehensive analysis.
    Includes proper citations for referencing in reports.
    
    Args:
        query: Search query for PubMed
        
    Returns:
        Search results with FULL paper content and formatted citations
    """
    import re
    
    try:
        # Use the session ID to group papers from the same analysis session
        session_id = get_current_session_id()
        
        # Detect if query contains a gene name pattern (uppercase letters/numbers, 2-10 chars)
        # Common gene name patterns: EGFR, TP53, BRCA1, HER2, etc.
        gene_pattern = r'\b([A-Z][A-Z0-9]{1,9})\b'
        potential_genes = re.findall(gene_pattern, query)
        
        # Filter out common non-gene words
        non_gene_words = {'AND', 'OR', 'NOT', 'THE', 'FOR', 'WITH', 'FROM', 'INTO', 'THAT', 'THIS', 
                         'ARE', 'WAS', 'WERE', 'BEEN', 'HAVE', 'HAS', 'HAD', 'DOES', 'DID', 'WILL',
                         'DNA', 'RNA', 'PCR', 'USA', 'NHS', 'WHO', 'FDA', 'NIH', 'CDC'}
        genes = [g for g in potential_genes if g not in non_gene_words and len(g) >= 2]
        
        all_papers = []
        queries_run = []
        
        # First search: Original query
        print(f"[PubMed] Search 1: '{query}'")
        queries_run.append(query)
        papers1 = await query_medical_research_async(
            query=query,
            top_k=5,  # Reduced since we're doing multiple searches
            use_llm_processing=False,  # Disabled for speed
            max_concurrent=10,
            session_id=session_id
        )
        if isinstance(papers1, list):
            all_papers.extend(papers1)
        
        # Second search: Gene-specific exact match (if gene detected)
        if genes:
            gene = genes[0]  # Use first detected gene
            gene_query = f'"{gene}"[Title/Abstract]'
            print(f"[PubMed] Search 2 (gene exact match): '{gene_query}'")
            queries_run.append(gene_query)
            papers2 = await query_medical_research_async(
                query=gene_query,
                top_k=5,
                use_llm_processing=False,  # Disabled for speed
                max_concurrent=10,
                session_id=session_id
            )
            if isinstance(papers2, list):
                all_papers.extend(papers2)
        
        # Deduplicate papers by title - keep ALL papers (no content filtering)
        seen_titles = set()
        unique_papers = []
        for paper in all_papers:
            title = paper.get('title', '').lower().strip()
            if title and title not in seen_titles:
                seen_titles.add(title)
                unique_papers.append(paper)
        
        if not unique_papers:
            return f"No papers found for queries: {queries_run}"
        
        # Format the results with FULL content and citations
        result_lines = [
            f"# PubMed Search Results",
            f"**Queries executed:** {queries_run}",
            f"**Total unique papers found:** {len(unique_papers)}",
            "",
            "=" * 80,
            "",
            "## IMPORTANT: Include Citations in Reports",
            "When using information from these papers, always cite the source.",
            "",
            "=" * 80
        ]
        
        for i, paper in enumerate(unique_papers, 1):
            # Format authors
            authors = paper.get('authors', [])
            if isinstance(authors, list) and authors:
                if len(authors) > 3:
                    author_str = f"{authors[0]} et al."
                else:
                    author_str = ", ".join(str(a) for a in authors)
            else:
                author_str = "Unknown authors"
            
            # Get metadata
            doi = paper.get('doi', '')
            pmid = paper.get('pmid', '')
            journal = paper.get('journal', '')
            year = paper.get('year', paper.get('date', ''))
            title = paper.get('title', 'N/A')
            
            # Build citation
            citation_parts = [author_str]
            if year:
                citation_parts.append(f"({year})")
            citation_parts.append(f'"{title}"')
            if journal:
                citation_parts.append(journal)
            if doi:
                citation_parts.append(f"DOI: {doi}")
            elif pmid:
                citation_parts.append(f"PMID: {pmid}")
            citation = " ".join(citation_parts)
            
            result_lines.append(f"\n## Paper [{i}]")
            result_lines.append(f"**Title:** {title}")
            result_lines.append(f"**Authors:** {author_str}")
            
            meta = []
            if doi:
                meta.append(f"DOI: {doi}")
            if pmid:
                meta.append(f"PMID: {pmid}")
            if journal:
                meta.append(f"Journal: {journal}")
            if year:
                meta.append(f"Year: {year}")
            if meta:
                result_lines.append("**Metadata:** " + " | ".join(meta))
            
            result_lines.append(f"**Citation:** {citation}")
            
            # Add FULL LLM-processed content (NO truncation)
            llm_content = paper.get('llm_content') or paper.get('abstract') or ''
            if llm_content:
                result_lines.append(f"\n**Full Content:**\n{llm_content}")
            else:
                result_lines.append("\n**Content:** [Title only - paper content not yet extracted]")
            
            result_lines.append("\n" + "-" * 60)
        
        # Quick reference section
        result_lines.append("\n## Quick Reference - All Citations")
        for i, paper in enumerate(unique_papers, 1):
            authors = paper.get('authors', [])
            if isinstance(authors, list) and authors:
                author_str = f"{authors[0]} et al." if len(authors) > 3 else ", ".join(str(a) for a in authors)
            else:
                author_str = "Unknown"
            year = paper.get('year', paper.get('date', ''))
            doi = paper.get('doi', '')
            pmid = paper.get('pmid', '')
            ref = f"[{i}] {author_str}"
            if year:
                ref += f" ({year})"
            ref += f' "{paper.get("title", "N/A")}"'
            if doi:
                ref += f" DOI: {doi}"
            elif pmid:
                ref += f" PMID: {pmid}"
            result_lines.append(ref)
        
        return "\n".join(result_lines)
        
    except Exception as e:
        import traceback
        return f"Error searching PubMed: {str(e)}\n{traceback.format_exc()}"


# Create lite PubMed tool instance (no PDF download, just metadata + abstracts from NCBI)
# Configured to retrieve 20 papers (increased from default of 3)
_pubmed_api_wrapper = PubMedAPIWrapper(top_k_results=20, doc_content_chars_max=5000)
_pubmed_lite = PubmedQueryRun(api_wrapper=_pubmed_api_wrapper)

@tool
def pubmed_lite_tool(query: str) -> str:
    """
    [DEPRECATED - use pubmed_full_search_tool for full paper content]
    Lightweight PubMed search - returns abstracts and metadata only (NO PDF download).
    Much faster than pubmed_full_search_tool but doesn't provide full paper content.
    Use this only for quick lookups when speed is critical.
    Retrieves up to 20 papers per query.
    
    Args:
        query: Search query for PubMed
        
    Returns:
        Paper abstracts and metadata from PubMed
    """
    try:
        return _pubmed_lite.invoke(query)
    except Exception as e:
        return f"Error in lite PubMed search: {str(e)}"


@tool
async def pubmed_full_search_tool(query: str, num_papers: int = NUM_PAPERS_TO_DOWNLOAD) -> str:
    """
    Full PubMed search — downloads papers and extracts full text content from PDFs/XMLs.
    Returns comprehensive paper information with abstracts AND extracted full-text for
    thorough literature review. Each paper includes metadata, abstract, and extracted content.
    
    This is the PRIMARY literature search tool. Use this for any literature review task.
    Papers are cached globally so repeated queries are fast.
    
    Args:
        query: Search query for PubMed (e.g., "TREM2 Alzheimer's disease microglia",
               "EGFR lung cancer treatment", '"TP53"[Title/Abstract]'). Put OR-lists in
               parentheses: "(TREM2 OR TYROBP) AND Alzheimer's disease"
        num_papers: Number of papers to download and read (default and max set by
                    NUM_PAPERS_TO_DOWNLOAD in tools/pubmed_tools/get_papers_info_tools.py)

    Returns:
        Formatted results with paper metadata, abstracts, and extracted full-text content
    """
    try:
        session_id = get_current_session_id()
        num_papers = min(max(num_papers, 1), NUM_PAPERS_TO_DOWNLOAD)
        
        print(f"[PubMed Full] Searching and downloading {num_papers} papers for: '{query}'")
        search_stats = {}
        papers = await query_medical_research_async(
            query=query,
            top_k=num_papers,
            use_llm_processing=True,  # Per-paper LLM summary of the full PDF/XML text
            max_concurrent=10,
            session_id=session_id,
            stats_out=search_stats
        )

        if search_stats:
            t, tokens = search_stats["timing_seconds"], search_stats["llm"]["tokens_total"]
            print(f"[PubMed Full] {t['total']}s total ({t['search_and_download']}s search+download, "
                  f"{t['summarization']}s summarization), {tokens['total_token_count']:,} summarizer tokens")
            tracker = get_current_tracker()
            if tracker is not None:
                tracker.record_pubmed_call(query, search_stats)

        if isinstance(papers, str):
            return f"Error retrieving papers: {papers}"
        if not papers:
            return f"No papers found for query: '{query}'"
        
        # Format results with full content
        CONTENT_TRUNCATE = None  # chars of extracted text per paper in output
        
        lines = [
            f"# PubMed Full-Text Search Results",
            f"**Query:** {query}",
            f"**Papers retrieved with content:** {len(papers)}/{num_papers}",
            "",
            "=" * 80,
        ]
        
        for i, paper in enumerate(papers, 1):
            authors = paper.get('authors', [])
            if isinstance(authors, list) and authors:
                author_str = f"{authors[0]} et al." if len(authors) > 3 else ", ".join(str(a) for a in authors)
            else:
                author_str = "Unknown"
            
            doi = paper.get('doi', '')
            pmid = paper.get('pmid', '')
            journal = paper.get('journal', '')
            year = paper.get('year', paper.get('date', ''))
            title = paper.get('title', 'N/A')
            abstract = paper.get('abstract', '')
            content = paper.get('llm_content', '')
            
            # Citation
            citation = f"{author_str}"
            if year:
                citation += f" ({year})"
            citation += f' \"{title}\"'
            if journal:
                citation += f", {journal}"
            if doi:
                citation += f", DOI: {doi}"
            elif pmid:
                citation += f", PMID: {pmid}"
            
            lines.append(f"\n## [{i}] {title}")
            lines.append(f"**Citation:** {citation}")
            
            meta = []
            if doi:
                meta.append(f"DOI: {doi}")
            if pmid:
                meta.append(f"PMID: {pmid}")
            if journal:
                meta.append(f"Journal: {journal}")
            if year:
                meta.append(f"Year: {year}")
            if meta:
                lines.append(f"**{' | '.join(meta)}**")
            
            if abstract:
                lines.append(f"\n**Abstract:** {abstract}")
            
            if content:
                truncated = content[:CONTENT_TRUNCATE]
                if CONTENT_TRUNCATE is not None and len(content) > CONTENT_TRUNCATE:
                    truncated += f"\n... [truncated, {len(content)} chars total]"
                lines.append(f"\n**Extracted Content:**\n{truncated}")
            elif not abstract:
                lines.append("\n**Content:** [Paper downloaded but text extraction failed]")
            
            lines.append("\n" + "-" * 60)
        
        # Quick reference citations
        lines.append("\n## All Citations")
        for i, paper in enumerate(papers, 1):
            authors = paper.get('authors', [])
            if isinstance(authors, list) and authors:
                a = f"{authors[0]} et al." if len(authors) > 3 else ", ".join(str(a) for a in authors)
            else:
                a = "Unknown"
            y = paper.get('year', paper.get('date', ''))
            d = paper.get('doi', '')
            p = paper.get('pmid', '')
            ref = f'[{i}] {a} ({y}) \"{paper.get("title","N/A")}\"'
            if d:
                ref += f" DOI: {d}"
            elif p:
                ref += f" PMID: {p}"
            lines.append(ref)
        
        return "\n".join(lines)
        
    except Exception as e:
        import traceback
        return f"Error in full PubMed search: {str(e)}\n{traceback.format_exc()}"


@tool
async def google_search_tool_wrapper(query: str) -> str:
    """
    Perform a Google web search for general information and current research.
    
    Args:
        query: Search query
        
    Returns:
        Search results with summaries
    """
    try:
        result = await web_search_tool(query)
        return str(result)
    except Exception as e:
        return f"Error in Google search: {str(e)}"


@tool
async def curated_pubmed_tool(genes: Optional[List[str]] = None, disease: Optional[str] = None, max_papers_per_query: int = 5) -> str:
    """
    Curated PubMed retrieval optimized for gene-centric literature curation.
    Returns FULL paper content without truncation to enable comprehensive analysis.
    
    IMPORTANT: This tool returns complete paper information including:
    - Full citation details (DOI, PMID, authors, journal, year)
    - Complete LLM-processed content (NOT truncated)
    - All papers are returned without premature filtering
    
    The agent should read ALL returned content before deciding relevance.

    Args:
        genes: Optional list of gene symbols to search for (e.g., ['EGFR', 'TP53'])
        disease: Optional disease string to combine with gene searches (e.g., 'lung cancer')
        max_papers_per_query: number of papers to retrieve per query

    Returns:
        A comprehensive summary (string) containing ALL papers with FULL content and citations.
    """
    try:
        session_id = get_current_session_id()
        all_papers = []

        queries = []
        # If genes provided, run two searches per gene: gene+disease and gene exact match
        if genes:
            for gene in genes:
                if disease:
                    q1 = f"{gene} {disease}"
                    queries.append(q1)
                    papers1 = await query_medical_research_async(query=q1, top_k=max_papers_per_query, use_llm_processing=False, max_concurrent=6, session_id=session_id)
                    if isinstance(papers1, list):
                        all_papers.extend(papers1)

                # gene exact match
                q2 = f'"{gene}"[Title/Abstract]'
                queries.append(q2)
                papers2 = await query_medical_research_async(query=q2, top_k=max_papers_per_query, use_llm_processing=False, max_concurrent=6, session_id=session_id)
                if isinstance(papers2, list):
                    all_papers.extend(papers2)

        # If no genes provided, fallback to disease-level search
        if not genes and disease:
            queries.append(disease)
            papers = await query_medical_research_async(query=disease, top_k=max_papers_per_query, use_llm_processing=False, max_concurrent=6, session_id=session_id)
            if isinstance(papers, list):
                all_papers.extend(papers)

        # Deduplicate by DOI or title - but keep ALL papers (no content filtering)
        seen = set()
        curated = []
        for p in all_papers:
            # Create unique key from DOI, PMID, or title
            doi = p.get('doi', '')
            pmid = p.get('pmid', '')
            title = p.get('title', '').lower().strip()
            key = doi or pmid or title
            if not key:
                continue
            if key in seen:
                continue
            seen.add(key)
            
            # Build a COMPLETE entry - NO truncation
            # Format authors for citation
            authors = p.get('authors', [])
            if isinstance(authors, list) and authors:
                if len(authors) > 3:
                    author_str = f"{authors[0]} et al."
                else:
                    author_str = ", ".join(authors)
            else:
                author_str = "Unknown authors"
            
            entry = {
                'title': p.get('title', 'N/A'),
                'authors': author_str,
                'doi': doi,
                'pmid': pmid,
                'journal': p.get('journal', ''),
                'year': p.get('year', p.get('date', '')),
                'content': None,  # Full content, not summary
                'citation': None  # Formatted citation for reports
            }
            
            # Keep FULL content - NO truncation
            llm_content = p.get('llm_content') or p.get('abstract') or ''
            if llm_content:
                entry['content'] = llm_content  # Full content preserved
            
            # Generate formatted citation for use in reports
            citation_parts = []
            citation_parts.append(author_str)
            if entry['year']:
                citation_parts.append(f"({entry['year']})")
            citation_parts.append(f'"{entry["title"]}"')
            if entry['journal']:
                citation_parts.append(entry['journal'])
            if entry['doi']:
                citation_parts.append(f"DOI: {entry['doi']}")
            elif entry['pmid']:
                citation_parts.append(f"PMID: {entry['pmid']}")
            entry['citation'] = " ".join(citation_parts)
            
            curated.append(entry)

        # Format output with FULL content and citations
        lines = [
            f"# PubMed Literature Results",
            f"**Queries executed:** {queries}",
            f"**Total unique papers found:** {len(curated)}",
            "",
            "=" * 80,
            "",
            "## IMPORTANT: Citation Format for Reports",
            "When referencing findings in your report, use the citation provided for each paper.",
            "Example: 'EGFR mutations are associated with... (Smith et al., 2023, DOI: 10.1234/example)'",
            "",
            "=" * 80
        ]
        
        if not curated:
            lines.append("\nNo papers found for the provided genes/disease.")
            return "\n".join(lines)

        for i, e in enumerate(curated, 1):
            lines.append(f"\n## Paper [{i}]")
            lines.append(f"**Title:** {e['title']}")
            lines.append(f"**Authors:** {e['authors']}")
            
            # Metadata line
            meta = []
            if e['doi']:
                meta.append(f"DOI: {e['doi']}")
            if e['pmid']:
                meta.append(f"PMID: {e['pmid']}")
            if e['journal']:
                meta.append(f"Journal: {e['journal']}")
            if e['year']:
                meta.append(f"Year: {e['year']}")
            if meta:
                lines.append("**Metadata:** " + " | ".join(meta))
            
            # Citation for use in reports
            lines.append(f"**Citation:** {e['citation']}")
            
            # FULL content (not truncated)
            if e['content']:
                lines.append(f"\n**Full Content:**\n{e['content']}")
            else:
                lines.append("\n**Content:** [Paper downloaded but content not extracted - check PDF/XML directly]")
            
            lines.append("\n" + "-" * 60)

        # Add summary section for easy reference
        lines.append("\n## Quick Reference - All Citations")
        for i, e in enumerate(curated, 1):
            lines.append(f"[{i}] {e['citation']}")
        
        # Add structured DOI list for programmatic access by downstream agents
        all_dois = [e['doi'] for e in curated if e.get('doi')]
        all_pmids = [e['pmid'] for e in curated if e.get('pmid')]
        if all_dois or all_pmids:
            lines.append("\n## Structured Paper Identifiers (for programmatic use)")
            if all_dois:
                lines.append(f"DOIs: {all_dois}")
            if all_pmids:
                lines.append(f"PMIDs: {all_pmids}")

        return "\n".join(lines)
    except Exception as ex:
        import traceback
        return f"Error in curated_pubmed_tool: {str(ex)}\n{traceback.format_exc()}"


@tool
async def scientist_rag_tool(query: str, expert: str = "NeuroscienceExpert") -> str:
    """
    Query a domain expert's scientific knowledge base using RAG retrieval.
    Each expert's KB is built from a real researcher's publications (anonymized).
    
    Args:
        query: Query for the scientific knowledge base (use 3-5 words)
        expert: Which expert's KB to query. Options:
                GenomicsExpert, NeuroscienceExpert, LongevityBiostatsExpert, CancerExpert
        
    Returns:
        Retrieved scientific knowledge from the specified expert
    """
    try:
        result = await query_expert_kb(expert, query)
        return str(result)
    except Exception as e:
        return f"Error in scientist RAG: {str(e)}"


@tool
async def biomarker_kg_tool(query: str) -> str:
    """Read direct PrimeKG relationships. Supply exact uppercase gene symbols."""
    result = await primekg.BioMarkerKGAgent().execute(query)
    primekg.log_calls(get_current_session_dir(), result.get("tool_outputs", []))
    if not result["success"]:
        return "Error: " + result["error"]
    return result["result"]


# ==============================================================================
# AGENT DEFINITIONS
# ==============================================================================

# Model of the sub-agents (OmicMiningAgent, BioMarkerKGAgent, PubMedResearcher, GoogleSearcher,
# ScientistsAgent and its experts)
DEFAULT_MODEL = "gemini-3.8-flash"
# Model of the planner, replanner, reporter and report revision
LEAD_MODEL = "gemini-4-argon"
LEAD_REASONING_EFFORT = "high"
# langchain_google_genai 3.1 cannot send thinking_level (google-ai-generativelanguage, up to 0.12.1, has no
# such field), so the lead model goes through Gemini's OpenAI-compatible endpoint, which maps
# reasoning_effort onto the thinking level (checked 2026-10-25: "high" thinks, "low" and no setting do not)
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Output tokens per lead-model reply, thinking included. Gemini 4 stops a normal reply at 32,768 tokens and a
# streamed one at 65,536; longer output ("long decode") is not available on the OpenAI-compatible endpoint
# (Gemini API docs, long decode, read 2026-10-25).
LEAD_MAX_OUTPUT_TOKENS = 65536


def create_llm(model_name: str = DEFAULT_MODEL):
    """
    Create an LLM instance based on the model name.
    Supports Google Gemini models by default.
    
    Args:
        model_name: Name of the model to use
        
    Returns:
        LLM instance (type-agnostic)
    """
    # Pass the key explicitly: langchain_google_genai otherwise prefers GOOGLE_API_KEY
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return ChatGoogleGenerativeAI(model=model_name, temperature=0, google_api_key=api_key)


def _hold_back_usage(chunk: ChatGenerationChunk, last_usage):
    """Strip a streamed chunk's usage report; return the chunk and the latest report seen so far."""
    usage = getattr(chunk.message, "usage_metadata", None)
    if not usage:
        return chunk, last_usage
    message = chunk.message.model_copy(update={"usage_metadata": None})
    return ChatGenerationChunk(message=message, generation_info=chunk.generation_info), usage


class LastUsageChatOpenAI(ChatOpenAI):
    """
    ChatOpenAI for Gemini's OpenAI-compatible endpoint, which sends running usage totals with every
    streamed chunk. LangChain adds the chunks' usage together, so one streamed reply was recorded as
    54M input tokens for a prompt of about 50k (LUAD_20261025 report re-run, 2026-10-25). Each stream
    here carries only its last usage report, on a final empty chunk.
    """

    def _stream(self, *args, **kwargs):
        last_usage = None
        for chunk in super()._stream(*args, **kwargs):
            chunk, last_usage = _hold_back_usage(chunk, last_usage)
            yield chunk
        if last_usage:
            yield ChatGenerationChunk(message=AIMessageChunk(content="", usage_metadata=last_usage))

    async def _astream(self, *args, **kwargs):
        last_usage = None
        async for chunk in super()._astream(*args, **kwargs):
            chunk, last_usage = _hold_back_usage(chunk, last_usage)
            yield chunk
        if last_usage:
            yield ChatGenerationChunk(message=AIMessageChunk(content="", usage_metadata=last_usage))


def create_lead_llm(model_name: str = LEAD_MODEL, reasoning_effort: str = LEAD_REASONING_EFFORT):
    """Gemini model for planning and reporting, at the given thinking level (none | low | medium | high).
    Long replies go through stream_long_reply: only a streamed reply can use all of LEAD_MAX_OUTPUT_TOKENS."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return LastUsageChatOpenAI(model=model_name, base_url=GEMINI_OPENAI_BASE_URL, api_key=api_key,
                      temperature=0, reasoning_effort=reasoning_effort,
                      max_tokens=LEAD_MAX_OUTPUT_TOKENS, stream_usage=True)


# finish_reason of a reply that stopped at the output cap (OpenAI-compatible endpoint, native Gemini)
_CUT_OFF_FINISH_REASONS = {"length", "max_tokens"}

# Appended to a report whose reply stopped at the output cap, so the reader sees that its end is missing
REPORT_CUT_OFF_NOTE = ("\n\n---\n\n**This report is incomplete: the model reached its output limit "
                       "(thinking included), so everything after this point is missing.**\n")


async def stream_long_reply(llm, messages, label: str):
    """
    Get one long reply from llm through a stream, which on Gemini 4 raises the output cap from 32,768
    to 65,536 tokens. Returns (message, cut_off); cut_off is True when the reply stopped at the cap.
    If the stream fails, the call is repeated without streaming, which caps the reply at 32,768 tokens.
    """
    try:
        response = None
        async for chunk in llm.astream(messages):
            response = chunk if response is None else response + chunk
        if response is None:
            raise ValueError("the stream returned nothing")
    except Exception as e:
        print(f"⚠️ Streaming the {label} failed ({type(e).__name__}: {str(e)[:200]}); repeating the call "
              f"without streaming, which caps the reply at 32,768 tokens")
        response = await llm.ainvoke(messages)
    finish_reason = str((response.response_metadata or {}).get("finish_reason") or "").lower()
    cut_off = finish_reason in _CUT_OFF_FINISH_REASONS
    if cut_off:
        print(f"⚠️ The {label} stopped at the model's output cap (finish_reason {finish_reason}); its end is missing")
    return response, cut_off


# A reply that stops at the output cap is continued: the model is shown what it wrote, up to the last
# complete line, and asked for the rest. Each continuation has the full output cap again, so a report
# is complete after one continuation unless it is several times longer than any written so far; the
# limit only stops a reply that never ends. A reply that fits in one call is not affected.
MAX_CONTINUATIONS = 3
# How often the planner is asked again when its reply holds no task at all
MAX_EMPTY_PLAN_REPLIES = 2
CONTINUE_PROMPT = (
    "Your reply above stopped at the output limit before it was finished. Its last lines are:\n\n"
    "{tail}\n\n"
    "Continue the same document from the line after these. Write only the text that is still missing: "
    "do not repeat anything already written, do not start again, do not comment on the interruption, "
    "and keep the headings, numbering, tables and citation style already in use. Finish every "
    "remaining section."
)
_TAIL_LINES = 3


def _through_last_complete_line(text: str) -> str:
    """text without its last line, which a reply that hit the output cap may have left unfinished."""
    return text[:text.rfind("\n")] if "\n" in text else ""


def _tail_lines(text: str) -> List[str]:
    """The last non-empty lines of text (at most _TAIL_LINES), in order."""
    return [line for line in text.split("\n") if line.strip()][-_TAIL_LINES:]


def _join_continuation(kept: str, more: str) -> str:
    """kept, then more on a new line, without leading lines of `more` that repeat the end of `kept`."""
    tail = [line.strip() for line in _tail_lines(kept)]
    lines = more.strip("\n").split("\n")
    head = [i for i, line in enumerate(lines) if line.strip()][:len(tail)]
    for k in range(len(head), 0, -1):
        if [lines[i].strip() for i in head[:k]] == tail[-k:]:
            lines = lines[head[k - 1] + 1:]
            break
    return kept + "\n" + "\n".join(lines)


async def stream_complete_reply(llm, messages, label: str):
    """
    stream_long_reply, continued while the reply stops at the output cap, at most MAX_CONTINUATIONS
    times. Returns (text, cut_off, continuations); cut_off is True only if the text is still unfinished.
    """
    response, cut_off = await stream_long_reply(llm, messages, label)
    text = extract_text_from_llm_response(response.content)
    continuations = 0
    while cut_off and continuations < MAX_CONTINUATIONS:
        kept = _through_last_complete_line(text)
        if not kept.strip():
            break  # the cap was spent before any complete line was written: nothing to continue from
        continuations += 1
        print(f"↪️ Continuing the {label} after {len(kept):,} characters (continuation {continuations})")
        response, cut_off = await stream_long_reply(llm, list(messages) + [
            AIMessage(content=kept),
            HumanMessage(content=CONTINUE_PROMPT.format(tail="\n".join(_tail_lines(kept)))),
        ], f"{label}, continuation {continuations}")
        more = extract_text_from_llm_response(response.content)
        if not more.strip():
            text, cut_off = kept, True  # nothing came back: the end is still missing
            break
        text = _join_continuation(kept, more)
    return text, cut_off, continuations


# Tool outputs that carry no data: no hits, an unreachable service, or an error the tool reports as text
# (google_search_w3m reports an HTTP 403 as status "no_results"). Matched against the start of the output.
_NO_DATA_OUTPUT = re.compile(
    r'^(No papers found|No good PubMed Result|Error |Error:|Connection error to GRetriever|'
    r'Timeout connecting to GRetriever|GRetriever error|Tool execution error|Tool \S+ not found)'
    r'|^\{"query": .{0,500}?"status": "(no_results|error)"', re.S)


# omic_analysis_tool results that ran nothing and list the values to choose from instead
_OPTION_REASONS = {"cell_type_required", "disease_not_found", "cell_type_below_minimum"}


def _cell_type_options(tool_outputs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The reason and options of the last omic_analysis_tool call that ran nothing because no
    cell type was given, the disease was not found or the cell type is below the analysis
    minimum (None if there is no such call)."""
    for call in reversed(tool_outputs or []):
        out = call["output"]
        if (call["tool"] == "omic_analysis_tool" and isinstance(out, dict)
                and out.get("reason") in _OPTION_REASONS):
            return {"reason": out["reason"], **out["cell_type_options"]}
    return None


def _tool_output_has_data(output: Any) -> bool:
    """False for empty results, error messages and failure dicts (e.g. omic_analysis_tool success=False)."""
    if output is None or (isinstance(output, (str, list, dict)) and not output):
        return False
    if isinstance(output, dict):
        return output.get("success", True) is not False
    return not _NO_DATA_OUTPUT.search(str(output).lstrip())


class SubAgent:
    """Base class for specialized sub-agents"""
    
    def __init__(self, name: str, description: str, system_message: str, tools: List, llm=None, model_name: str = DEFAULT_MODEL):
        self.name = name
        self.description = description
        self.system_message = system_message
        self.tools = tools
        # Accept any LLM instance or create one
        self.llm = llm if llm is not None else create_llm(model_name)
        if tools:
            self.llm_with_tools = self.llm.bind_tools(tools)
            # Same tool declarations but calls disabled, for the closing answer once the tool budget is spent
            self.llm_no_tool_calls = self.llm.bind_tools(tools, tool_choice="none")
        else:
            self.llm_with_tools = self.llm
            self.llm_no_tool_calls = self.llm

    async def execute(self, task: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Execute a task and return results"""
        messages = [
            SystemMessage(content=self.system_message),
            HumanMessage(content=prompts.sub_agent_task_message(task, context))
        ]
        
        try:
            # Initial response
            response = await self.llm_with_tools.ainvoke(messages)
            messages.append(response)
            
            # Handle tool calls if present
            max_iterations = 5
            iteration = 0
            n_tool_calls = 0
            n_with_data = 0
            tool_errors = []
            # Raw tool return values (e.g. the omics result dict), for structured hand-off;
            # the executor removes them before the result is stored or passed on as context
            tool_outputs = []

            while response.tool_calls and iteration < max_iterations:
                # Execute tool calls
                tool_results = []
                for tool_call in response.tool_calls:
                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]

                    # Find and execute the tool
                    tool_result, tool_error = await self._execute_tool(tool_name, tool_args)
                    n_tool_calls += 1
                    if tool_error:
                        tool_errors.append(tool_error)
                    else:
                        tool_outputs.append({"tool": tool_name, "args": tool_args, "output": tool_result})
                        if _tool_output_has_data(tool_result):
                            n_with_data += 1
                    tool_results.append(ToolMessage(
                        content=str(tool_result),
                        tool_call_id=tool_call["id"]
                    ))

                messages.extend(tool_results)

                # Get next response
                response = await self.llm_with_tools.ainvoke(messages)
                messages.append(response)
                iteration += 1

            # Tool budget spent with calls still pending: the last message has no answer text.
            # Drop the unexecuted calls and ask for the answer from the tool results gathered so far.
            hit_tool_cap = bool(response.tool_calls)
            if hit_tool_cap:
                messages[-1] = HumanMessage(content=prompts.tool_cap_message(max_iterations))
                response = await self.llm_no_tool_calls.ainvoke(messages)
                messages.append(response)

            result_text = extract_text_from_llm_response(response.content)
            run_info = {"iterations": iteration, "tool_calls": n_tool_calls,
                        "tool_errors": len(tool_errors), "tool_calls_with_data": n_with_data,
                        "hit_tool_cap": hit_tool_cap, "tool_outputs": tool_outputs}

            # Report failure (which triggers retry/re-planning) instead of passing on an empty
            # answer or one written without any tool data (it could only come from model memory)
            if not result_text.strip():
                return {"success": False, "result": "", **run_info,
                        "error": f"{self.name} produced no answer after {iteration} tool rounds "
                                 f"({n_tool_calls} tool calls, {len(tool_errors)} failed)"}
            if n_tool_calls and n_with_data == 0:
                if tool_errors:
                    detail = f"first error: {tool_errors[0][:300]}"
                else:
                    detail = f"first output: {str(tool_outputs[0]['output'])[:300]}"
                return {"success": False, "result": result_text, **run_info,
                        "error": f"None of the {n_tool_calls} tool calls returned data "
                                 f"({len(tool_errors)} raised errors); {detail}"}

            return {"success": True, "result": result_text, **run_info}
            
        except Exception as e:
            import traceback
            return {
                "success": False,
                "error": str(e),
                "traceback": traceback.format_exc()
            }
    
    async def _execute_tool(self, tool_name: str, tool_args: Dict) -> tuple:
        """Execute a specific tool by name. Returns (result, error message or None)."""
        for tool in self.tools:
            if tool.name == tool_name:
                try:
                    # Always use ainvoke for consistency with async execution
                    return await tool.ainvoke(tool_args), None
                except Exception as e:
                    # Fallback to sync invoke if async fails
                    try:
                        return tool.invoke(tool_args), None
                    except Exception as e2:
                        # Report the async error: for async-only tools e2 is just "sync not supported"
                        msg = f"Tool execution error: {type(e).__name__}: {e}"
                        return msg, msg
        msg = f"Tool {tool_name} not found"
        return msg, msg


# ==============================================================================
# SCIENTIST EXPERT ROUTING SYSTEM
# ==============================================================================

# Pydantic model for structured routing decisions
class ExpertRouting(BaseModel):
    """Structured routing decision from the ScientistsAgent"""
    reasoning: str = Field(description="Brief reasoning for why these experts were selected")
    selected_experts: PyList[str] = Field(
        description="List of expert names to delegate to. Choose from: GenomicsExpert, NeuroscienceExpert, LongevityBiostatsExpert, CancerExpert"
    )
    expert_instructions: Dict[str, str] = Field(
        description="Specific instructions/sub-queries tailored for each selected expert"
    )


def _create_expert_rag_tool(expert_alias: str, description: str):
    """Factory: create a RAG tool bound to a specific expert's knowledge base."""

    @tool
    async def expert_kb_query(query: str) -> str:
        """Query a domain expert's scientific knowledge base."""
        try:
            panel = await asyncio.to_thread(panel_evidence.cached_panel)
            answer = panel.answer(query, expert_alias)
            return json.dumps(answer, ensure_ascii=False) if answer else "Error: no matching indexed paper"
        except Exception as e:
            return f"Error querying KB: {str(e)}"

    # Override tool metadata so each expert has a unique tool name
    expert_kb_query.name = f"query_{expert_alias.lower()}_kb"
    expert_kb_query.description = prompts.expert_kb_tool_description(expert_alias, description)
    return expert_kb_query


class ScientistsAgent(SubAgent):
    """
    A multi-expert scientist agent that delegates scientific tasks to specialized
    domain experts and synthesizes their perspectives.
    
    Acts as a senior PI: analyzes the incoming task, determines which expert(s)
    are best suited, delegates with tailored instructions, and aggregates their responses
    into a unified scientific analysis.
    
    Expert Panel:
    - GenomicsExpert: Gene regulation, variant interpretation, functional genomics
    - NeuroscienceExpert: Neurodegeneration, neuroinflammation, brain cell biology
    - LongevityBiostatsExpert: Aging biology, statistical rigor, epidemiology
    - CancerExpert: Tumor biology, oncogenesis, cancer therapeutics
    """
    
    ROUTER_SYSTEM_MESSAGE = prompts.SCIENTISTS_ROUTER_SYSTEM_MESSAGE
    
    # Map alias → system prompt (all four prompts remain defined even if the KB
    # is not built yet — prompts are cheap, KBs are expensive).
    _EXPERT_PROMPTS: Dict[str, str] = {
        "GenomicsExpert":          prompts.GENOMICS_EXPERT_PROMPT,
        "NeuroscienceExpert":      prompts.NEUROSCIENCE_EXPERT_PROMPT,
        "LongevityBiostatsExpert": prompts.LONGEVITY_BIOSTATS_EXPERT_PROMPT,
        "CancerExpert":            prompts.CANCER_EXPERT_PROMPT,
    }

    def __init__(self, tools: List = None, llm=None, model_name: str = DEFAULT_MODEL):
        super().__init__(
            name="ScientistsAgent",
            description=prompts.SCIENTISTS_AGENT_DESCRIPTION,
            system_message=self.ROUTER_SYSTEM_MESSAGE,  # will be patched below
            tools=tools or [],
            llm=llm,
            model_name=model_name
        )

        # The extractive tool uses indexed papers only. Never build a KB during an audit.
        rag_status = {e["alias"]: "built" for e in get_built_experts()}
        self.experts: Dict[str, SubAgent] = {}
        for alias, prompt in self._EXPERT_PROMPTS.items():
            cfg = next((e for e in get_available_experts() if e["alias"] == alias), None)
            domain_desc = cfg["description"] if cfg else alias

            expert_tools = []
            if alias in rag_status:
                expert_tools = [_create_expert_rag_tool(alias, domain_desc)]

            self.experts[alias] = SubAgent(
                name=alias,
                description=domain_desc,
                system_message=prompt,
                tools=expert_tools,
                llm=self.llm,
            )

        # --- Patch the router system message with RAG status per expert -------
        self.system_message = self._build_router_prompt(rag_status)
    
    def _build_router_prompt(self, rag_status: Dict[str, str]) -> str:
        """Generate the router system message dynamically.

        Args:
            rag_status: mapping alias → 'built' | 'pending' (absent = LLM-only)
        """
        return prompts.scientists_router_system_message(
            [(alias, rag_status.get(alias), expert.description) for alias, expert in self.experts.items()])

    async def _route_task(self, task: str, context: Dict[str, Any] = None) -> ExpertRouting:
        """
        Use the LLM to decide which expert(s) should handle the task.
        Returns a structured routing decision.
        """
        available_names = list(self.experts.keys())
        routing_prompt = prompts.expert_routing_prompt(task, context, available_names)
        try:
            structured_llm = self.llm.with_structured_output(ExpertRouting)
            routing = await structured_llm.ainvoke([
                SystemMessage(content=self.system_message),
                HumanMessage(content=routing_prompt)
            ])
            # Filter out any hallucinated expert names the LLM may produce
            routing.selected_experts = [
                e for e in routing.selected_experts if e in self.experts
            ]
            if not routing.selected_experts:
                routing.selected_experts = available_names
                routing.expert_instructions = {n: task for n in available_names}
            return routing
        except Exception as e:
            print(f"⚠️ Structured routing failed: {e}, falling back to all experts")
            return ExpertRouting(
                reasoning="Fallback: routing LLM failed, delegating to all experts",
                selected_experts=available_names,
                expert_instructions={name: task for name in available_names}
            )
    
    async def execute(self, task: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Override SubAgent.execute to implement routing logic:
        1. Route the task to the appropriate expert(s)
        2. Execute each selected expert in parallel
        3. Synthesize their outputs into a unified response
        """
        print(f"\n🧬 ScientistRouter: Analyzing task for expert delegation...")
        
        # Review saved hypotheses without invoking the router or a language model.
        if context and "saved_hypotheses" in context:
            return await self.review_saved(context["saved_hypotheses"], context)
        # Fixed 2026-12-21: the supplied patch read panel_evidence.FORMAT, which does not exist.
        task += report_evidence.FORMAT

        # Step 1: Route
        routing = await self._route_task(task, context)
        print(f"📋 Routing decision: {routing.reasoning}")
        print(f"👥 Selected experts: {routing.selected_experts}")
        
        # Step 2: Execute selected experts in parallel
        expert_results = {}
        expert_tasks = []
        
        for expert_name in routing.selected_experts:
            if expert_name not in self.experts:
                print(f"⚠️ Unknown expert: {expert_name}, skipping")
                continue
            
            expert = self.experts[expert_name]
            # Use tailored instructions if available, otherwise use original task
            expert_task = routing.expert_instructions.get(expert_name, task)
            if expert.tools:
                expert_task += ("\n" + panel_evidence.TASK + "\nUse the indexed-paper tool. Quote its DOI "
                                "and separate exact gene evidence from contextual similarity.")
            expert_tasks.append((expert_name, expert.execute(expert_task, context)))
        
        # Run all expert tasks concurrently
        if expert_tasks:
            results = await asyncio.gather(
                *[et[1] for et in expert_tasks],
                return_exceptions=True
            )
            for (expert_name, _), result in zip(expert_tasks, results):
                if isinstance(result, Exception):
                    print(f"❌ {expert_name} failed: {result}")
                    expert_results[expert_name] = {
                        "success": False,
                        "error": str(result)
                    }
                else:
                    status = "✅" if result.get("success") else "❌"
                    print(f"{status} {expert_name} completed")
                    expert_results[expert_name] = result
        
        # Step 3: Synthesize expert outputs
        synthesis = await self._synthesize_expert_outputs(task, context, routing, expert_results)

        if synthesis.get("success"):
            draft = await self.review_saved(synthesis["result"], context or {})
            if draft.get("checks"):
                synthesis["result"] += "\n\n" + draft["result"]
                synthesis["tool_outputs"] = draft["tool_outputs"]
            elif not draft["success"]:
                synthesis["result"] += "\n\nPanel review unavailable. " + draft["error"]
        return synthesis

    @staticmethod
    async def review_saved(markdown, context):
        return await asyncio.to_thread(panel_evidence.review_saved, markdown, context)

    async def _synthesize_expert_outputs(
        self,
        task: str,
        context: Dict[str, Any],
        routing: ExpertRouting,
        expert_results: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Synthesize outputs from multiple experts into a unified response.
        The router LLM acts as the PI, integrating perspectives.
        """
        # Build synthesis prompt
        expert_sections = []
        any_success = False
        for expert_name, result in expert_results.items():
            if result.get("success"):
                any_success = True
            expert_sections.append(prompts.expert_result_section(expert_name, result))
        
        if not any_success:
            return {
                "success": False,
                "error": "All expert sub-agents failed",
                "expert_results": expert_results
            }
        
        synthesis_prompt = prompts.pi_synthesis_prompt(task, expert_sections)
        
        try:
            response = await self.llm.ainvoke([
                SystemMessage(content=prompts.PI_SYNTHESIS_SYSTEM_MESSAGE),
                HumanMessage(content=synthesis_prompt)
            ])
            
            synthesized_text = extract_text_from_llm_response(response.content)
            
            return {
                "success": True,
                "result": synthesized_text,
                "routing": {
                    "reasoning": routing.reasoning,
                    "experts_used": routing.selected_experts
                },
                "expert_results": {
                    name: {
                        "success": r.get("success", False),
                        "summary": str(r.get("result", r.get("error", "")))[:500]
                    }
                    for name, r in expert_results.items()
                }
            }
        except Exception as e:
            # If synthesis fails, return concatenated expert results
            print(f"⚠️ Synthesis failed: {e}, returning raw expert outputs")
            combined = "\n\n".join(
                f"## {name}\n{r.get('result', r.get('error', 'No output'))}"
                for name, r in expert_results.items()
                if r.get("success")
            )
            return {
                "success": True,
                "result": combined,
                "routing": {
                    "reasoning": routing.reasoning,
                    "experts_used": routing.selected_experts
                },
                "synthesis_failed": True
            }


# ==============================================================================
# LANGGRAPH AGENT SYSTEM
# ==============================================================================

# Hard-coded case-study cohorts. When a query is about one of these diseases and
# names no cell type, the planner runs one OmicMiningAgent task per cell type, in
# this order. Names are the exact OmniCellTOSG v3 disease / organ / CMT_name strings.
# A plain string uses that cell type for both groups. A dict gives the cancer-cell
# cohorts' separate control cell type and, for PDAC, the original label of the
# disease cells, as chosen in case_study_handoff_20260923. v3 renamed three CMT names
# (same source-study labels): "type II pneumocyte;type II pneumocyte:proliferating" ->
# "pulmonary alveolar type 2 cell", "fibroblast;fibroblast:fibromyocyte" -> "fibroblast",
# "macrophage;macrophage:monocyte-derived;macrophage:1;macrophage:2;macrophage:3" ->
# "macrophage". With the earlier release's names (commit e7f18ea) all nine handoff cohorts
# reproduce with identical metacells, except the LUAD cancer-cell controls; v3 metacells differ.
CASE_STUDY_COHORTS = {
    "Alzheimer's Disease": {
        "organ": "brain",
        "cell_types": ["microglial cell", "astrocyte", "glutamatergic neuron"],
    },
    # v3: no dataset holds LUAD and normal metacells labelled "fibroblast"; "fibroblast of
    # lung" (44 vs 33) does. OCA release: no study gives a discovery and a replication half
    # with both groups for any of the three cell types, so borrow_controls lets the sampler
    # take the normal metacells from other studies (sample_discovery_replication).
    "lung adenocarcinoma": {
        "organ": "lung",
        "cell_types": [
            {"cell_type": "malignant cell",
             "control_cell_type": "pulmonary alveolar type 2 cell"},
            "fibroblast of lung",
            "macrophage",
        ],
        "borrow_controls": True,
    },
    # The PDAC disease metacells come from GSE202051, which recorded no donor IDs before v3
    # (v3: U1-U18). The fibroblast label covers the handoff's CAF cohort; normal pancreas calls its
    # fibroblasts "pancreatic stellate cell". No dataset holds both PDAC and normal metacells
    # of these cell types, so borrow_controls lets the sampler compare across datasets
    # (donor_sampling.sample_known_donor_cohort). omic_analysis_tool applies
    # keep_unknown_donor and borrow_controls itself; the planner prompt does not show them.
    "pancreatic ductal adenocarcinoma": {
        "organ": "pancreas",
        "cell_types": [
            {"cell_type": "epithelial cell", "disease_cell_label": "Malignant epithelial cell",
             "control_cell_type": "pancreatic ductal cell"},
            {"cell_type": "fibroblast", "control_cell_type": "pancreatic stellate cell"},
            "macrophage",
        ],
        "keep_unknown_donor": True,
        "borrow_controls": True,
    },
}


def cohort_cell_types(cohort: Dict[str, Any]) -> List[Dict[str, str]]:
    """A cohort's cell-type entries as dicts; a plain string means one cell type for both groups."""
    return [entry if isinstance(entry, dict) else {"cell_type": entry}
            for entry in cohort.get("cell_types", [])]


def case_study_flag_cell_types(disease: Optional[str], flag: str) -> set:
    """Lower-cased cell types whose CASE_STUDY_COHORTS flag is on: the listed cell types of the
    disease's entry when it sets the flag, otherwise none."""
    cohort = next((c for name, c in CASE_STUDY_COHORTS.items()
                   if disease and name.lower() == disease.strip().lower()), {})
    if not cohort.get(flag):
        return set()
    return {entry["cell_type"].lower() for entry in cohort_cell_types(cohort)}


def case_study_keep_unknown_cell_types(disease: Optional[str]) -> set:
    """Lower-cased cell types whose keep_unknown_donor is on."""
    return case_study_flag_cell_types(disease, "keep_unknown_donor")


# The case studies' sex-stratified stage (tools/omic_tools/run_sex_stratified.py, one stage per
# case-study disease; AD runs run_ad_sex_stratified.py unchanged): the disease effect in females and
# in males for the disease's three cohorts, a sex-by-disease interaction test, and the four-sector
# figure. Its models take 17-39 minutes per AD cohort, so the agent starts it in the background once
# the session's three cohorts are done (it reuses their omic_<cell type>/ folders) and the reporter
# waits for it.

# The volcano plot's dashed line, on the raw p-value: run_casestudy.R's --de-fdr default, the cut
# of the discovery and replication rule
VOLCANO_P = 0.05
# The sex-stratified figure's groups, in the order the reporter lists them
SEX_GROUP_KEYS = ("disease.female", "disease.male", "normal.female", "normal.male")


def sex_group_names(label: str) -> Dict[str, str]:
    """The four groups' names for a stage's disease label: "AD female", ..., "normal male"."""
    return {key: f"{label if status == 'disease' else status} {sex}"
            for key in SEX_GROUP_KEYS for status, sex in [key.split(".")]}


def _same_disease(name: Optional[str], other: str) -> bool:
    """Disease names that the omics workflow matches as one (case and a possessive "'s" ignored)."""
    return bool(name) and disease_key(pd.Series([name, other])).nunique() == 1


def sex_stage_for(omic_runs: List[Dict[str, Any]]) -> Optional[sex_stage.Stage]:
    """The sex stage of the case-study disease this session's omics runs analysed, if any."""
    for stage in sex_stage.STAGES:
        if any(run.get("label") == "disease" and _same_disease(run.get("disease"), stage.disease)
               for run in omic_runs):
            return stage
    return None


def sex_stage_ready(session_dir: str, omic_runs: List[Dict[str, Any]], stage: sex_stage.Stage) -> bool:
    """True when each cohort of the stage had a successful disease-vs-normal run in this session and its
    folder holds a finished discovery and replication analysis (both halves' inputs): the sex model is
    fitted to both halves together (run_ad_sex_stratified.whole_cohort_inputs)."""
    done = {(run.get("cell_type") or "").lower() for run in omic_runs
            if run.get("de_success") and run.get("label") == "disease"
            and _same_disease(run.get("disease"), stage.disease)}
    return all(cell_type in done and sex_stage.is_finished(
                   os.path.join(session_dir, cohort_folder_name(cell_type)), stage)
               for cell_type, _ in stage.cohorts)


def read_sex_stage_facts(session_dir: str, stage: sex_stage.Stage) -> Dict[str, Any]:
    """The stage's figure (relative to the session folder) and, per cohort, the numbers the reporter
    interprets: summary.json without its donor fields, and the figure's gene categories."""
    out_dir = os.path.join(session_dir, "sex_stratified")
    group_names = sex_group_names(stage.label)
    cohorts = []
    for cell_type, _ in stage.cohorts:
        folder = os.path.join(out_dir, ad_sex_stage.slug(cell_type))
        with open(os.path.join(folder, "summary.json"), encoding="utf-8") as handle:
            summary = json.load(handle)
        metacells = {group["group"]: group["metacells"] for group in summary["groups"]}
        categories = pd.read_csv(os.path.join(folder, "merged_de_categories.csv"))["category"].value_counts()
        # summary.json rounds to 4 decimals (an FDR of 4.9e-05 reads 0), so the strongest interactions
        # come from the full table, ordered as summary.json orders them
        interaction = pd.read_csv(os.path.join(folder, "sex_disease_interaction.csv")).sort_values(
            ["interaction_P", "Gene"], kind="stable").head(5)
        cohorts.append({
            "name": cell_type,
            "metacells": [(name, metacells[group]) for group, name in group_names.items() if group in metacells],
            # False where sex_stratified_de.R left the dataset term out: one dataset, or datasets
            # confounded with the status x sex groups (controls from other studies)
            "dataset_term": "dataset" in summary["model"],
            "genes": summary["genes"],
            "pearson_r": summary["pearson_r_female_male"],
            "counts": {category: int(n) for category, n in categories.items()},
            "one_sex_only": summary["one_sex_only"],
            "one_sex_same_sign": summary["one_sex_same_sign_in_other_sex"],
            "one_sex_interaction": summary["one_sex_interaction_FDR_below_cutoff"],
            "interaction_genes": summary["interaction_FDR_below_cutoff"],
            "top_interaction": [(row["Gene"], row["disease_in_female_logFC"], row["disease_in_male_logFC"],
                                 row["interaction_FDR"]) for _, row in interaction.iterrows()],
        })
    return {"figure": os.path.relpath(os.path.join(out_dir, f"{stage.out_name}.png"), session_dir),
            "fdr": summary["cutoffs"]["FDR"], "lfc": summary["cutoffs"]["abs_log2FC"], "cohorts": cohorts,
            "label": stage.label, "disease": stage.disease, "borrowed_controls": stage.borrowed_controls,
            # set only when the models were fitted with a detection filter (the same for every cohort)
            "min_detection": (summary.get("detection_filter") or {}).get("min_fraction")}


def read_volcano_facts(session_dir: str, omic_runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per disease-vs-normal omics run with a volcano plot: the plot (relative to the session folder) and
    the numbers it shows, from the casestudy_R/ tables run_casestudy.R wrote next to it."""
    facts = []
    for run in omic_runs:
        if run.get("label") != "disease" or not run.get("de_success") or not run.get("cell_type"):
            continue
        folder = os.path.join(session_dir, cohort_folder_name(run["cell_type"]), "casestudy_R")
        figure, table = (os.path.join(folder, f"DE_results_{name}") for name in ("volcano.png", "table.csv"))
        if not (os.path.exists(figure) and os.path.exists(table)):
            continue
        de = pd.read_csv(table)
        # logFC = log2(mean disease / mean normal): +-Inf when one group mean is 0. Such genes
        # count as up/down and are drawn at the axis edge; the fold-change summary uses finite values.
        significant = de.loc[de["P.Value"] < VOLCANO_P, "logFC"]
        finite = significant[significant.abs() < float("inf")]
        labeled_csv = os.path.join(folder, "DE_results_panel_A_labeled_genes.csv")
        labeled = pd.read_csv(labeled_csv) if os.path.exists(labeled_csv) else pd.DataFrame()
        # The plot labels at most 20 colored genes, the most significant per direction (up to 10 up),
        # drawn only from the disease's curated gene list when it has one
        label_list = VOLCANO_LABEL_GENES.get(disease_key(pd.Series([run.get("disease")])).iloc[0])
        label_rule = "the most significant per direction, at most 20"
        if run.get("discovery_replication"):
            label_rule += ", among replicated genes"
        if label_list is not None:
            databases = sorted({db for dbs in pd.read_csv(label_list, sep="\t")["databases"].dropna()
                                for db in dbs.split(";")})
            label_rule += f", among genes with {run.get('disease')} evidence in {', '.join(databases)}"
        facts.append({
            "name": run["cell_type"],
            # omic_analysis_discovery_replication draws the figures from the replication half
            "half": "replication" if run.get("discovery_replication") else None,
            "figure": os.path.relpath(figure, session_dir),
            "genes": len(de),
            "p": VOLCANO_P,
            "up": int((significant > 0).sum()),
            "down": int((significant < 0).sum()),
            "median_abs_log2fc": float(finite.abs().median()) if len(finite) else 0.0,
            "max_abs_log2fc": float(finite.abs().max()) if len(finite) else 0.0,
            "infinite_log2fc": int((de["logFC"].abs() == float("inf")).sum()),
            "label_rule": label_rule,
            "labeled": [(row["gene_symbol"], float(row["logFC"]), float(row["P.Value"]), str(row["status"]).lower())
                        for _, row in labeled.iterrows()],
        })
    return facts


def read_discovery_replication_facts(session_dir: str, omic_runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per discovery and replication run with its figure (discovery_replication_plot): the figure
    (relative to the session folder) and the numbers the reporter interprets, from the run's record."""
    facts = []
    for run in omic_runs:
        record = run.get("discovery_replication") or {}
        figure = record.get("figure")
        if not (figure and os.path.exists(figure)) or record.get("pearson_r_discovery_genes") is None:
            continue
        facts.append({
            "name": run.get("cell_type") or run.get("disease"),
            "figure": os.path.relpath(figure, session_dir),
            **{key: record.get(key) for key in (
                "p_value_threshold", "tested_genes", "discovery_genes", "discovery_genes_tested_in_replication",
                "same_direction", "opposite_direction_significant", "replicated_genes", "replicated_up",
                "replicated_down", "pearson_r_discovery_genes", "discovery_genes_plotted", "pearson_r_all_genes",
                "genes_plotted")},
        })
    return facts


class LangGraphOmniCellAgent:
    """
    LangGraph-based OmniCellAgent with planning, sub-agent execution, re-planning, and reporting.
    """
    
    def __init__(self, model_name: str = DEFAULT_MODEL, log_dir: str = None, session_id: str = None, llm=None,
                 lead_model_name: str = LEAD_MODEL, lead_llm=None, disabled_agents: Optional[List[str]] = None):
        """
        Initialize the LangGraph agent system.

        Args:
            model_name: LLM of the sub-agents (default: DEFAULT_MODEL)
            log_dir: Directory to save logs
            session_id: Unique session identifier
            llm: Optional pre-configured sub-agent LLM instance (any type)
            lead_model_name: LLM of the planner, replanner, reporter and report revision (default: LEAD_MODEL,
                at LEAD_REASONING_EFFORT)
            lead_llm: Optional pre-configured LLM instance for those steps
            disabled_agents: Sub-agents left out of the run (ablation study). The planner and replanner are
                not offered them, tasks assigned to them are dropped from the plan, and the reporter is not
                asked for the report steps built on them.
        """
        if log_dir is None:
            log_dir = get_path('logs.base', absolute=True, create=True)
        
        if session_id is None:
            session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        
        self.session_id = session_id
        self.log_dir = log_dir
        self.model_name = model_name
        self.lead_model_name = lead_model_name

        # Create the session directory and set it globally for tools
        self.session_dir = create_session_dir(self.session_id)
        
        print(f"🔧 Initializing LangGraph OmniCellAgent")
        print(f"📁 Session ID: {self.session_id}")
        print(f"📂 Session Directory: {self.session_dir}")
        
        # Initialize LLMs - accept any LLM instance or create one
        self.llm = llm if llm is not None else create_llm(model_name)
        self.lead_llm = lead_llm if lead_llm is not None else create_lead_llm(lead_model_name)
        print(f"🤖 Models: {model_name} (sub-agents), {lead_model_name} (planner, replanner, reporter)")

        # Token/time usage of this session, saved to <session_dir>/usage_log.json. The callback sits on
        # both LLM instances, so it sees every call (bind_tools / structured output too).
        self.usage_tracker = UsageTracker(self.session_id, model=model_name, lead_model=lead_model_name)
        self._usage_callback = LLMUsageCallback(self.usage_tracker)
        for model in [self.llm] + ([self.lead_llm] if self.lead_llm is not self.llm else []):
            existing_callbacks = model.callbacks
            if hasattr(existing_callbacks, "add_handler"):
                existing_callbacks.add_handler(self._usage_callback)
            else:
                model.callbacks = list(existing_callbacks or []) + [self._usage_callback]
        set_current_tracker(self.usage_tracker)

        # (stage, future) of the sex-stratified stage once started (see _start_sex_stage)
        self._sex_stage = None

        # Initialize sub-agents
        self._init_sub_agents()

        # Ablation: the disabled sub-agents are removed before the graph is built
        self.disabled_agents = sorted(set(disabled_agents or []))
        unknown = set(self.disabled_agents) - set(self.sub_agents)
        if unknown:
            raise ValueError(f"Unknown agents to disable: {', '.join(sorted(unknown))}; "
                             f"sub-agents are {', '.join(self.sub_agents)}")
        for name in self.disabled_agents:
            del self.sub_agents[name]
        if self.disabled_agents:
            print(f"🧪 Disabled for ablation: {', '.join(self.disabled_agents)}")

        # Build the graph
        self.graph = self._build_graph()
        
    def _init_sub_agents(self):
        """Initialize all sub-agents"""
        
        self.sub_agents = {
            "OmicMiningAgent": SubAgent(
                name="OmicMiningAgent",
                description=prompts.OMIC_MINING_AGENT_DESCRIPTION,
                system_message=prompts.OMIC_MINING_AGENT_SYSTEM_MESSAGE,
                tools=[omic_analysis_tool],
                llm=self.llm
            ),
            
            "PubMedResearcher": SubAgent(
                name="PubMedResearcher",
                description=prompts.PUBMED_RESEARCHER_DESCRIPTION,
                system_message=prompts.pubmed_researcher_system_message(NUM_PAPERS_TO_DOWNLOAD),
                tools=[pubmed_full_search_tool, pubmed_lite_tool],
                llm=self.llm
            ),
            
            "GoogleSearcher": SubAgent(
                name="GoogleSearcher",
                description=prompts.GOOGLE_SEARCHER_DESCRIPTION,
                system_message=SEARCH_AGENT_SYSTEM_MESSAGE_v1,
                tools=[google_search_tool_wrapper],
                llm=self.llm
            ),
            
            "ScientistsAgent": ScientistsAgent(
                llm=self.llm
            ),
            
            "BioMarkerKGAgent": primekg.BioMarkerKGAgent()
        }
    
    @staticmethod
    def _with_usage_label(label: str, node_fn):
        """Wrap a graph node so its LLM calls are attributed to `label` in the usage log."""
        async def labeled_node(state: AgentState) -> Dict[str, Any]:
            with usage_label(label):
                return await node_fn(state)
        return labeled_node

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state machine"""
        
        # Create the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes (LLM usage inside each node is attributed to the node name, or to the sub-agent
        # label set in _execution_node)
        workflow.add_node("planner", self._with_usage_label("planner", self._planning_node))
        workflow.add_node("executor", self._with_usage_label("executor", self._execution_node))
        workflow.add_node("replanner", self._with_usage_label("replanner", self._replanning_node))
        workflow.add_node("reporter", self._with_usage_label("reporter", self._reporting_node))
        
        # Add edges
        workflow.add_edge(START, "planner")
        workflow.add_conditional_edges(
            "planner",
            self._should_execute_or_report,
            {
                "execute": "executor",
                "report": "reporter"
            }
        )
        workflow.add_conditional_edges(
            "executor",
            self._should_continue_or_replan,
            {
                "continue": "executor",
                "replan": "replanner",
                "report": "reporter"
            }
        )
        workflow.add_conditional_edges(
            "replanner",
            self._after_replan,
            {
                "execute": "executor",
                "report": "reporter"
            }
        )
        workflow.add_edge("reporter", END)
        
        return workflow.compile()
    
    async def _planning_node(self, state: AgentState) -> Dict[str, Any]:
        """Create initial plan for the query using structured output"""
        print("\n📋 PLANNING PHASE")
        print("=" * 60)

        fixed_cohorts = prompts.fixed_cohorts_list(
            [(disease, c["organ"], cohort_cell_types(c)) for disease, c in CASE_STUDY_COHORTS.items()])
        planning_prompt = prompts.planner_prompt(state['query'], fixed_cohorts, tuple(self.sub_agents))

        if report_evidence.PANEL in self.sub_agents:
            planning_prompt += "\nScientistsAgent must finish the plan. " + panel_evidence.TASK
        if report_evidence.KG in self.sub_agents:
            planning_prompt += "\nBioMarkerKGAgent. " + report_evidence.KG_TASK

        # Try structured output first (more robust)
        try:
            structured_llm = self.lead_llm.with_structured_output(ResearchPlan)
            planner_messages = [
                SystemMessage(content=prompts.planner_system_message(tuple(self.sub_agents))),
                HumanMessage(content=planning_prompt)
            ]
            plan_result: ResearchPlan = await structured_llm.ainvoke(planner_messages)
            # A reply without a single task is not a plan. Seen once with gemini-4-carbon (2026-12-21,
            # LUAD): the run went on with the two evidence tasks alone, without any expression
            # analysis, and ended as a success. Ask again instead; a plan with tasks is never re-asked.
            empty_plan_replies = 0
            while not plan_result.tasks and empty_plan_replies < MAX_EMPTY_PLAN_REPLIES:
                empty_plan_replies += 1
                print(f"⚠️ The planner returned no tasks; asking again "
                      f"({empty_plan_replies} of {MAX_EMPTY_PLAN_REPLIES})")
                plan_result = await structured_llm.ainvoke(planner_messages)

            # Convert Pydantic model to SubTask list
            tasks = []
            for planned_task in plan_result.tasks:
                tasks.append(SubTask(
                    id=planned_task.id,
                    description=planned_task.description,
                    assigned_agent=planned_task.assigned_agent,
                    status="pending",
                    result=None,
                    error=None,
                    attempts=0
                ))
            tasks = self._drop_disabled_tasks(tasks)

            tasks = report_evidence.plan(tasks, self.sub_agents)
            print(f"📝 Created plan with {len(tasks)} tasks (structured output):")
            for task in tasks:
                print(f"   - {task['id']}: {task['description'][:50]}... ({task['assigned_agent']})")
            
            # Log the planning
            process_entry = {
                "phase": "planning",
                "timestamp": datetime.now().isoformat(),
                "analysis": plan_result.analysis,
                "tasks_created": len(tasks)
            }
            if empty_plan_replies:
                process_entry["empty_plan_replies"] = empty_plan_replies

            return {
                "plan": tasks,
                "current_task_index": 0,
                "status": "executing",
                "process_log": state.get("process_log", []) + [process_entry],
                "messages": [AIMessage(content=f"Plan created with {len(tasks)} tasks")]
            }

        except Exception as e:
            print(f"⚠️ Structured output failed: {e}, falling back to JSON parsing")
            
            # Fallback to JSON parsing
            try:
                response = await self.lead_llm.ainvoke([
                    SystemMessage(content=prompts.PLANNER_JSON_SYSTEM_MESSAGE),
                    HumanMessage(content=planning_prompt + prompts.PLANNER_JSON_FORMAT)
                ])
                
                content = extract_text_from_llm_response(response.content)
                
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0]
                elif "```" in content:
                    content = content.split("```")[1].split("```")[0]
                
                plan_data = json.loads(content)
            
                tasks = []
                for task in plan_data.get("tasks", []):
                    tasks.append(SubTask(
                        id=task["id"],
                        description=task["description"],
                        assigned_agent=task["assigned_agent"],
                        status="pending",
                        result=None,
                        error=None,
                        attempts=0
                    ))
                tasks = self._drop_disabled_tasks(tasks)

                tasks = report_evidence.plan(tasks, self.sub_agents)
                print(f"📝 Created plan with {len(tasks)} tasks (JSON fallback):")
                for task in tasks:
                    print(f"   - {task['id']}: {task['description'][:50]}... ({task['assigned_agent']})")
                
                # Log the planning
                process_entry = {
                    "phase": "planning",
                    "timestamp": datetime.now().isoformat(),
                    "analysis": plan_data.get("analysis", ""),
                    "tasks_created": len(tasks)
                }
                
                return {
                    "plan": tasks,
                    "current_task_index": 0,
                    "status": "executing",
                    "process_log": state.get("process_log", []) + [process_entry],
                    "messages": [AIMessage(content=f"Plan created with {len(tasks)} tasks")]
                }
                
            except (json.JSONDecodeError, KeyError) as json_err:
                print(f"⚠️ JSON parsing also failed: {json_err}")
                # Fall through to default plan below
        
        # Default 4-step workflow (used when both structured and JSON parsing fail)
        print("📝 Using default 4-step research plan")
        default_tasks = [
            SubTask(
                id=task_id,
                description=description,
                assigned_agent=agent_name,
                status="pending",
                result=None,
                error=None,
                attempts=0
            )
            for task_id, agent_name, description in prompts.default_plan(state['query'])
        ]
        default_tasks = self._drop_disabled_tasks(default_tasks)

        print(f"📝 Created default plan with {len(default_tasks)} tasks:")
        for task in default_tasks:
            print(f"   - {task['id']}: {task['description'][:50]}... ({task['assigned_agent']})")
        
        return {
            "plan": report_evidence.plan(default_tasks, self.sub_agents),
            "current_task_index": 0,
            "status": "executing",
            "process_log": state.get("process_log", []) + [{"phase": "planning", "fallback": "default_4step"}],
            "messages": [AIMessage(content="Created default 4-step workflow")]
        }

    def _drop_disabled_tasks(self, tasks: List[SubTask]) -> List[SubTask]:
        """Ablation: tasks assigned to a disabled agent leave the plan (they are not failures)."""
        dropped = [t for t in tasks if t["assigned_agent"] in self.disabled_agents]
        for task in dropped:
            print(f"🧪 Dropped {task['id']}: {task['assigned_agent']} is disabled")
        return [t for t in tasks if t["assigned_agent"] not in self.disabled_agents]

    @staticmethod
    def _log_task_output(task: SubTask, agent_name: str, result: Dict[str, Any],
                         tool_outputs: List[Dict[str, Any]], seconds: float) -> None:
        """Append a task's full answer and raw tool outputs to <session_dir>/task_outputs.jsonl, so a
        report's genes and citations can be traced to what the tools returned (the conversation log
        keeps only the first 1,000 characters of each answer)."""
        try:
            with open(os.path.join(get_current_session_dir(), "task_outputs.jsonl"), "a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "timestamp": datetime.now().isoformat(timespec="seconds"), "task_id": task["id"],
                    "agent": agent_name, "description": task["description"], "attempt": task["attempts"],
                    "seconds": round(seconds, 1), "success": result.get("success", False),
                    "result": result.get("result", result.get("error", "")),
                    "tool_outputs": [{"tool": c["tool"], "args": c["args"], "output": str(c["output"])}
                                     for c in tool_outputs],
                }, ensure_ascii=False, default=str) + "\n")
        except OSError as error:
            print(f"[Log] Could not save the task output: {error}")

    async def _execution_node(self, state: AgentState) -> Dict[str, Any]:
        """Execute the current task in the plan"""
        print("\n🔄 EXECUTION PHASE")
        print("=" * 60)
        
        plan = state["plan"]
        current_idx = state["current_task_index"]
        
        if current_idx >= len(plan):
            return {"status": "reporting"}
        
        current_task = plan[current_idx]
        agent_name = current_task["assigned_agent"]
        
        print(f"📌 Executing task {current_idx + 1}/{len(plan)}: {current_task['description'][:80]}...")
        print(f"   Agent: {agent_name}")
        
        # Update task status
        current_task["status"] = "in_progress"
        current_task["attempts"] += 1
        
        # An unknown agent name fails the task at once (no retry), so the replanner reassigns it;
        # running it on some other agent would pass that agent's output off as the task's result
        if agent_name not in self.sub_agents:
            print(f"❌ Unknown agent: {agent_name}")
            current_task["status"] = "failed"
            current_task["attempts"] = max(current_task["attempts"], 2)
            current_task["error"] = (f"Unknown agent '{agent_name}'; valid agents: "
                                     f"{', '.join(self.sub_agents)}")
            return {
                "plan": plan,
                "current_task_index": current_idx,
                "process_log": state.get("process_log", []) + [{
                    "phase": "execution", "timestamp": datetime.now().isoformat(),
                    "task_id": current_task["id"], "agent": agent_name, "success": False,
                    "result_summary": current_task["error"]}],
            }

        sub_agent = self.sub_agents[agent_name]
        
        # Prepare context from previous task results, including structured shared_data
        shared_data = state.get("shared_data", {})
        # Gene lists go in once (top_genes, annotated with cell type), not again inside shared_data
        # and each omics run record: the context is resent on every LLM call of the sub-agent
        context_shared = {k: v for k, v in shared_data.items() if k != "top_genes"}
        if "omic_runs" in context_shared:
            context_shared["omic_runs"] = [{k: v for k, v in r.items() if k != "top_genes"}
                                           for r in context_shared["omic_runs"]]
        context = {
            "query": state["query"],
            "session_id": state["session_id"],
            "previous_results": {k: {field: value for field, value in v.items() if field != "selected_edges"}
                                 for k, v in state.get("agent_outputs", {}).items()},
            # Structured data for programmatic access by downstream agents
            "shared_data": context_shared,
            "top_genes": shared_data.get("top_genes", []),  # Explicit gene list
            "paper_dois": shared_data.get("paper_dois", []),  # Explicit DOI list
        }
        
        # Execute the task
        task_start = time.perf_counter()
        with usage_label(agent_name):
            result = await sub_agent.execute(current_task["description"], context)
        task_seconds = time.perf_counter() - task_start
        self.usage_tracker.record_task(current_task["id"], agent_name, task_seconds,
                                       result.get("success", False))

        # Structured tool outputs are kept out of agent_outputs (they are passed to every later
        # agent as context); they are read here even if the task failed, since the tool data are real
        tool_outputs = result.pop("tool_outputs", [])
        if agent_name == report_evidence.KG:
            primekg.log_calls(get_current_session_dir(), tool_outputs)
        self._log_task_output(current_task, agent_name, result, tool_outputs, task_seconds)
        shared_data = self._extract_structured_data(
            agent_name, result, dict(state.get("shared_data", {})), tool_outputs)
        if agent_name == "OmicMiningAgent":
            self._start_sex_stage(shared_data.get("omic_runs", []))

        # Process result
        process_entry = {
            "phase": "execution",
            "timestamp": datetime.now().isoformat(),
            "task_id": current_task["id"],
            "agent": agent_name,
            "task_description": current_task["description"],
            "seconds": round(task_seconds, 2),
            "success": result.get("success", False),
            "result_summary": str(result.get("result", result.get("error", "")))[:500]
        }
        
        if result.get("success"):
            print(f"✅ Task completed successfully")
            current_task["status"] = "completed"
            current_task["result"] = result.get("result", "")
            
            # Store in agent outputs
            agent_outputs = state.get("agent_outputs", {})
            agent_outputs[current_task["id"]] = result

            return {
                "plan": plan,
                "current_task_index": current_idx + 1,
                "agent_outputs": agent_outputs,
                "shared_data": shared_data,
                "process_log": state.get("process_log", []) + [process_entry],
                "messages": [AIMessage(content=f"Task {current_task['id']} completed by {agent_name}")]
            }
        else:
            print(f"❌ Task failed: {result.get('error', 'Unknown error')}")
            current_task["status"] = "failed"
            current_task["error"] = result.get("error", "Unknown error")
            # No cell type was given, the disease was not found or the cell type is below the
            # analysis minimum: rerunning the task cannot help, so it goes straight to the
            # replanner, which receives the values to choose from
            options = _cell_type_options(tool_outputs) if agent_name == "OmicMiningAgent" else None
            if options is not None:
                current_task["cell_type_options"] = options
                current_task["attempts"] = max(current_task["attempts"], 2)
                current_task["error"] = {
                    "cell_type_required": "No cell type was given, so no analysis was run: a "
                                          "disease-vs-normal comparison needs one cell type",
                    "disease_not_found": "The disease name was not found, so no analysis was run",
                    "cell_type_below_minimum": "The cell type has too few metacells for an analysis, "
                                               "so no analysis was run",
                }[options["reason"]]

            return {
                "plan": plan,
                "current_task_index": current_idx,
                "shared_data": shared_data,
                "process_log": state.get("process_log", []) + [process_entry],
                "messages": [AIMessage(content=f"Task {current_task['id']} failed: {result.get('error', '')}")]
            }
    
    def _start_sex_stage(self, omic_runs: List[Dict[str, Any]]) -> None:
        """Start the sex-stratified stage of the session's case-study disease in a background thread,
        once per session, as soon as its three cohorts are done; the reporter waits for it
        (_finish_sex_stage)."""
        session_dir = get_current_session_dir()
        stage = sex_stage_for(omic_runs)
        if self._sex_stage is not None or stage is None or not sex_stage_ready(session_dir, omic_runs, stage):
            return
        print(f"🧬 Starting the {stage.label} sex-stratified models in the background")
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sex_stage")
        self._sex_stage = (stage, executor.submit(sex_stage.main, session_dir, stage))
        executor.shutdown(wait=False)

    async def _finish_sex_stage(self, session_dir: str) -> Optional[Dict[str, Any]]:
        """Wait for the sex-stratified stage if it was started. Returns its facts for the reporter,
        {"error": message, ...} if it failed, or None if it never started."""
        if self._sex_stage is None:
            return None
        stage, future = self._sex_stage
        start = time.perf_counter()
        if not future.done():
            print(f"⏳ Waiting for the {stage.label} sex-stratified models to finish")
        try:
            await asyncio.wrap_future(future)
            facts = read_sex_stage_facts(session_dir, stage)
        except Exception as error:
            print(f"⚠️ {stage.label} sex-stratified stage failed: {type(error).__name__}: {error}")
            return {"error": f"{type(error).__name__}: {str(error)[:300]}", "label": stage.label,
                    "disease": stage.disease}
        print(f"🧬 {stage.label} sex-stratified stage done (reporter waited {time.perf_counter() - start:.0f} s)")
        return facts

    def _extract_structured_data(self, agent_name: str, result: Dict[str, Any], shared_data: Dict[str, Any],
                                 tool_outputs: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Extract structured data from agent results for programmatic use by downstream agents.

        This enables cross-agent data sharing without relying on LLM parsing of free-text context.

        Args:
            agent_name: Name of the agent that produced the result
            result: The result dictionary from the agent
            shared_data: Current shared_data dictionary to update
            tool_outputs: Raw tool return values from SubAgent.execute ({"tool", "args", "output"})

        Returns:
            Updated shared_data dictionary
        """
        result_content = result.get("result", "")

        if agent_name == "OmicMiningAgent":
            # The agent's text answer is prose; the omics numbers come from the tool's result dict.
            # One record per cohort (CASE_STUDY_COHORTS runs one task per cell type).
            omic_runs = list(shared_data.get("omic_runs", []))
            for call in tool_outputs or []:
                out = call["output"]
                # A refused call ran nothing (it only listed cell types or disease names): not a
                # cohort; the failed task carries the refusal
                if (call["tool"] != "omic_analysis_tool" or not isinstance(out, dict)
                        or out.get("reason") in _OPTION_REASONS):
                    continue
                entities = out.get("extracted_entities") or {}
                run = {
                    "disease": entities.get("disease"),
                    "cell_type": entities.get("cell type"),
                    "control_cell_type": entities.get("control cell type"),
                    "disease_cell_label": entities.get("disease cell label"),
                    "organ": entities.get("organ"),
                    "label": out.get("actual_label"),
                    "contrast": out.get("contrast"),
                    "control_note": out.get("control_note"),
                    "discovery_replication": out.get("discovery_replication"),
                    "num_samples": out.get("num_samples"),
                    "de_success": out.get("de_success"),
                    "error": None if out.get("success", True) else out.get("message"),
                    "top_genes": (out.get("top_genes_by_fdr") or [])[:25],
                    "enrichment_top_terms": out.get("enrichment_top_terms") or {},
                }
                # A retried task replaces its earlier record for the same cohort
                fields = ("disease", "cell_type", "control_cell_type", "disease_cell_label",
                          "organ", "label")
                key = tuple(run[f] for f in fields)
                omic_runs = [r for r in omic_runs if tuple(r.get(f) for f in fields) != key]
                omic_runs.append(run)
                print(f"[SharedData] Omics run {run['cell_type'] or run['disease']}: "
                      f"{len(run['top_genes'])} top genes")
            if omic_runs:
                shared_data["omic_runs"] = omic_runs
                # Flat gene list for downstream agents: the top genes of every cohort, first occurrence kept
                seen, top_genes = set(), []
                for run in omic_runs:
                    for gene in run["top_genes"]:
                        if gene.get("gene_name") not in seen:
                            seen.add(gene.get("gene_name"))
                            top_genes.append({**gene, "cell_type": run["cell_type"]})
                shared_data["top_genes"] = top_genes
                shared_data["disease"] = omic_runs[-1]["disease"] or shared_data.get("disease", "")
                shared_data["cell_type"] = "; ".join(r["cell_type"] for r in omic_runs if r["cell_type"])

        elif agent_name == "PubMedResearcher":
            # Extract DOIs from PubMed results
            if isinstance(result_content, str):
                import re
                # Find all DOIs in the result
                doi_pattern = r'DOI:\s*(10\.\d{4,}/[^\s\)\]]+)'
                dois = re.findall(doi_pattern, result_content)
                if dois:
                    # Add to existing DOIs, avoiding duplicates
                    existing_dois = set(shared_data.get("paper_dois", []))
                    existing_dois.update(dois)
                    shared_data["paper_dois"] = list(existing_dois)
                    print(f"[SharedData] Stored {len(dois)} DOIs from PubMedResearcher (total: {len(shared_data['paper_dois'])})")
                
                # Also extract PMIDs
                pmid_pattern = r'PMID:\s*(\d+)'
                pmids = re.findall(pmid_pattern, result_content)
                if pmids:
                    existing_pmids = set(shared_data.get("paper_pmids", []))
                    existing_pmids.update(pmids)
                    shared_data["paper_pmids"] = list(existing_pmids)
        
        return shared_data
    
    async def _replanning_node(self, state: AgentState) -> Dict[str, Any]:
        """Re-plan when tasks fail"""
        print("\n🔄 RE-PLANNING PHASE")
        print("=" * 60)
        
        revision_count = state.get("plan_revision_count", 0) + 1
        max_revisions = state.get("max_plan_revisions", 2)
        
        if revision_count > max_revisions:
            print(f"⚠️ Max re-planning attempts ({max_revisions}) reached")
            return {
                "plan_revision_count": revision_count,
                "status": "reporting",
                "process_log": state.get("process_log", []) + [{
                    "phase": "replanning",
                    "timestamp": datetime.now().isoformat(),
                    "action": "max_revisions_reached"
                }]
            }
        
        # Failed tasks not yet replaced; those replaced in an earlier round stay in the plan (marked
        # "replaced") so the reporter can state which evidence is missing
        failed_tasks = [t for t in state["plan"] if t["status"] == "failed" and not t.get("replaced")]
        earlier_failed = [t for t in state["plan"] if t["status"] == "failed" and t.get("replaced")]
        completed_tasks = [t for t in state["plan"] if t["status"] == "completed"]
        # Tasks not yet run are kept as planned and run after the replacements
        pending_tasks = [t for t in state["plan"] if t["status"] == "pending"]
        replanning_prompt = prompts.replanner_prompt(
            state['query'], completed_tasks, failed_tasks, pending_tasks,
            [(name, getattr(agent, 'description', '')) for name, agent in self.sub_agents.items()])
        
        response = await self.lead_llm.ainvoke([
            SystemMessage(content=prompts.REPLANNER_SYSTEM_MESSAGE),
            HumanMessage(content=replanning_prompt)
        ])
        
        try:
            # Extract text from response using helper function
            content = extract_text_from_llm_response(response.content)
            
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                content = content.split("```")[1].split("```")[0]
            
            replan_data = json.loads(content)
            
            # Create new tasks (tasks naming an agent that does not exist are dropped)
            new_tasks = []
            dropped = []
            for task in replan_data.get("tasks", []):
                if task.get("assigned_agent") not in self.sub_agents:
                    dropped.append(task)
                    print(f"⚠️ Dropped replanned task {task.get('id')}: unknown agent {task.get('assigned_agent')}")
                    continue
                new_tasks.append(SubTask(
                    id=task["id"],
                    description=task["description"],
                    assigned_agent=task["assigned_agent"],
                    status="pending",
                    result=None,
                    error=None,
                    attempts=0
                ))
            
            # Done and failed tasks first (not run again), then the replacements, then the tasks not yet run
            for t in failed_tasks:
                t["replaced"] = True
            done = completed_tasks + earlier_failed + failed_tasks
            final_plan = done + new_tasks + pending_tasks

            print(f"📝 Revised plan with {len(new_tasks)} new tasks"
                  f" ({len(pending_tasks)} planned tasks kept, {len(dropped)} dropped)")

            return {
                "plan": final_plan,
                "current_task_index": len(done),
                "plan_revision_count": revision_count,
                "status": "executing",
                "process_log": state.get("process_log", []) + [{
                    "phase": "replanning",
                    "timestamp": datetime.now().isoformat(),
                    "revision_count": revision_count,
                    "reason": replan_data.get("revision_reason", ""),
                    "new_tasks_count": len(new_tasks),
                    "kept_pending_count": len(pending_tasks),
                    "dropped_unknown_agent": [t.get("assigned_agent") for t in dropped]
                }]
            }
            
        except json.JSONDecodeError:
            print("⚠️ Error parsing revised plan, proceeding to report")
            return {
                "plan_revision_count": revision_count,
                "status": "reporting"
            }
    
    async def _reporting_node(self, state: AgentState) -> Dict[str, Any]:
        """Generate comprehensive final report with citations"""
        print("\n📄 REPORTING PHASE")
        print("=" * 60)
        
        # Gather all results
        completed_tasks = [t for t in state["plan"] if t["status"] == "completed"]
        failed_tasks = [t for t in state["plan"] if t["status"] == "failed"]
        process_log = state.get("process_log", [])

        # Per-cell-type omics runs write to omic_<cell type>/ subfolders (see
        # omic_analysis_tool); list their figures so the report embeds real files.
        session_dir = get_current_session_dir()
        omic_figures = []
        for sub in sorted(d for d in os.listdir(session_dir) if d.startswith("omic_")):
            for root, _, files in sorted(os.walk(os.path.join(session_dir, sub))):
                omic_figures += [os.path.relpath(os.path.join(root, f), session_dir)
                                 for f in sorted(files) if f.endswith(".png")]
        # The sex-stratified stage, if it was started, and its figure
        sex_facts = await self._finish_sex_stage(session_dir)
        if sex_facts and not sex_facts.get("error"):
            omic_figures.append(sex_facts["figure"])
        omic_figure_section = prompts.omic_figures_section(omic_figures)

        # Per-cohort facts come from the omics tool's result dict (shared_data) and the cohort folders'
        # tables, not from the agents' prose, so the report states them as computed
        omic_runs = state.get("shared_data", {}).get("omic_runs", [])
        cohort_section = prompts.omic_cohorts_section(omic_runs)
        volcano_figure_section = prompts.volcano_section(read_volcano_facts(session_dir, omic_runs))
        replication_section = prompts.discovery_replication_section(
            read_discovery_replication_facts(session_dir, omic_runs))
        sex_section = prompts.sex_stratified_section(sex_facts)

        # Failed and never-run tasks: the report must say this evidence is missing instead of filling
        # the corresponding section from model knowledge
        not_run = [t for t in state["plan"] if t["status"] in ("pending", "in_progress")]
        missing_section = prompts.missing_tasks_section(failed_tasks, not_run)

        reporting_prompt = prompts.reporter_prompt(state['query'], completed_tasks, cohort_section,
                                                   missing_section, omic_figure_section,
                                                   volcano_figure_section, sex_section, replication_section,
                                                   agents=tuple(self.sub_agents))

        reporting_prompt = report_evidence.reporter_prompt(reporting_prompt, self.sub_agents)
        # A report that stops at the output cap is continued (stream_complete_reply), so its end
        # is missing only if it is still unfinished after MAX_CONTINUATIONS continuations
        report, cut_off, continuations = await stream_complete_reply(self.lead_llm, [
            SystemMessage(content=prompts.REPORTER_SYSTEM_MESSAGE),
            HumanMessage(content=reporting_prompt)
        ], "report")
        report = await asyncio.to_thread(report_evidence.finalize, report, state, session_dir, self.sub_agents)
        if cut_off:
            report += REPORT_CUT_OFF_NOTE

        # Save the report with appendix and generate PDF
        report_path = self._save_report(state["query"], report, state=state)
        
        print(f"📄 Report generated ({len(report)} characters)")
        if report_path:
            print(f"💾 Saved to: {report_path}")
        
        return {
            "final_report": report,
            "status": "completed",
            "process_log": process_log + [{
                "phase": "reporting",
                "timestamp": datetime.now().isoformat(),
                "report_length": len(report),
                "report_cut_off": cut_off,
                "report_continuations": continuations,
                "report_path": report_path
            }]
        }
    
    def _should_execute_or_report(self, state: AgentState) -> str:
        """Determine if we should execute tasks or go to reporting"""
        if not state.get("plan") or len(state["plan"]) == 0:
            return "report"
        return "execute"
    
    def _should_continue_or_replan(self, state: AgentState) -> str:
        """Determine next step after execution"""
        plan = state["plan"]
        current_idx = state["current_task_index"]
        
        # Check if all tasks are done
        if current_idx >= len(plan):
            return "report"
        
        # Check if current task failed
        current_task = plan[current_idx]
        if current_task["status"] == "failed":
            # Check if we should replan
            if current_task["attempts"] >= 2:
                return "replan"
            # Retry the task
            return "continue"
        
        # Continue to next task
        return "continue"
    
    def _after_replan(self, state: AgentState) -> str:
        """Determine next step after replanning"""
        if state.get("status") == "reporting":
            return "report"
        return "execute"

    @staticmethod
    def _appendix_table_cell(value: Any, max_chars: int = None) -> str:
        """Normalize appendix table text so pipe tables keep their shape."""
        text = " ".join(str(value if value is not None else "N/A").split())
        text = text.replace("|", "/")
        if max_chars and len(text) > max_chars:
            text = text[: max_chars - 3].rstrip() + "..."
        return text

    @staticmethod
    def _display_agent_name(agent_name: str) -> str:
        """Add break opportunities for long agent identifiers in PDF tables."""
        display_names = {
            "OmicMiningAgent": "Omic-Mining Agent",
            "BioMarkerKGAgent": "BioMarker-KG Agent",
            "PubMedResearcher": "PubMed Researcher",
            "GoogleSearcher": "Google Searcher",
            "ScientistsAgent": "Scientists Agent",
        }
        return display_names.get(agent_name, agent_name)

    def _format_execution_plan_table(self, plan: List[Dict[str, Any]]) -> str:
        """Render A2 using the same pipe-table style as the main report tables."""
        table = [
            "| Step | Task ID | Agent | Description | Status |\n",
            "| :--- | :--- | :--- | :--- | :--- |\n",
        ]
        for i, task in enumerate(plan, 1):
            table.append(
                "| {step} | {task_id} | {agent} | {description} | {status} |\n".format(
                    step=i,
                    task_id=self._appendix_table_cell(task.get("id", f"task_{i}")),
                    agent=self._appendix_table_cell(
                        self._display_agent_name(task.get("assigned_agent", "Unknown"))
                    ),
                    description=self._appendix_table_cell(
                        task.get("description", "N/A"),
                        max_chars=220,
                    ),
                    status=self._appendix_table_cell(task.get("status", "pending")),
                )
            )
        table.append("\n")
        return "".join(table)
    
    def _generate_appendix(self, state: AgentState) -> str:
        """Generate appendix section with state metadata and detailed outputs"""
        appendix_parts = []
        appendix_parts.append("\n\n---\n\n# Appendix\n")
        
        # A1: Session Information
        appendix_parts.append("## A1. Session Information\n\n")
        appendix_parts.append(f"- **Session ID**: `{state.get('session_id', 'N/A')}`\n")
        appendix_parts.append(f"- **Generated At**: {datetime.now().isoformat()}\n")
        appendix_parts.append(f"- **Query**: {state.get('query', 'N/A')}\n\n")
        
        # A2: Execution Plan
        plan = state.get("plan", [])
        if plan:
            appendix_parts.append("## A2. Execution Plan\n\n")
            appendix_parts.append(self._format_execution_plan_table(plan))
        
        # A3: Process Log
        process_log = state.get("process_log", [])
        if process_log:
            appendix_parts.append("## A3. Process Log\n\n")
            appendix_parts.append("```\n")
            for entry in process_log[-50:]:  # Last 50 entries to avoid too much
                appendix_parts.append(f"{entry}\n")
            appendix_parts.append("```\n\n")
        
        # A4: Shared Data Summary
        shared_data = state.get("shared_data", {})
        if shared_data:
            appendix_parts.append("## A4. Shared Data Summary\n\n")
            
            # Top genes, one block per omics run (from the tool's result dict)
            for run in shared_data.get("omic_runs", []):
                name = run.get("cell_type") or run.get("disease")
                appendix_parts.append(f"### Top Differentially Expressed Genes: {name}\n\n")

                if not run.get("top_genes"):
                    appendix_parts.append("No differential expression results.\n\n")
                    continue
                appendix_parts.append("| # | Gene | Log2FC | p-value | FDR | Direction |\n")
                appendix_parts.append("|---|------|--------|---------|-----|----------|\n")
                for i, gene in enumerate(run["top_genes"], 1):
                    log2fc = gene.get("log2_fold_change")
                    p_value, fdr = gene.get("p_value"), gene.get("FDR")
                    # Replicated genes carry limma's tested direction; otherwise the fold change's sign
                    direction = gene.get("direction") or (
                        "N/A" if log2fc is None else ("up" if log2fc > 0 else "down"))
                    log2fc = f"{log2fc:.3f}" if isinstance(log2fc, float) else "N/A"
                    p_value = f"{p_value:.2e}" if isinstance(p_value, float) else "N/A"
                    fdr = f"{fdr:.2e}" if isinstance(fdr, float) else "N/A"
                    appendix_parts.append(
                        f"| {i} | {gene.get('gene_name')} | {log2fc} | {p_value} | {fdr} | {direction} |\n")
                appendix_parts.append("\n")
                appendix_parts.append(f"### Enriched Terms (Enrichr, adjusted p < 0.05): {name}\n\n")
                appendix_parts.append(prompts.format_enrichment_terms(run.get("enrichment_top_terms")) + "\n")

            # Disease and cell type
            if shared_data.get("disease"):
                appendix_parts.append(f"**Disease Context**: {shared_data['disease']}\n\n")
            if shared_data.get("cell_type"):
                appendix_parts.append(f"**Cell Type**: {shared_data['cell_type']}\n\n")
            
            # Paper DOIs
            paper_dois = shared_data.get("paper_dois", [])
            if paper_dois:
                appendix_parts.append("### Literature References (DOIs)\n\n")
                for i, doi in enumerate(paper_dois[:20], 1):  # Top 20 DOIs
                    appendix_parts.append(f"{i}. `{doi}`\n")
                appendix_parts.append("\n")
            
            # Pathways
            pathways = shared_data.get("pathways", [])
            if pathways:
                appendix_parts.append("### Enriched Pathways\n\n")
                for i, pathway in enumerate(pathways[:20], 1):  # Top 20 pathways
                    appendix_parts.append(f"{i}. {pathway}\n")
                appendix_parts.append("\n")
        
        # A5: Agent Outputs Summary
        agent_outputs = state.get("agent_outputs", {})
        if agent_outputs:
            appendix_parts.append("## A5. Agent Outputs Summary\n\n")
            for agent_name, output in agent_outputs.items():
                appendix_parts.append(f"### {agent_name}\n\n")
                # Truncate long outputs but show more than in main report
                output_str = str(output)
                if len(output_str) > 3000:
                    appendix_parts.append(f"```\n{output_str[:3000]}...\n[Output truncated - {len(output_str)} chars total]\n```\n\n")
                else:
                    appendix_parts.append(f"```\n{output_str}\n```\n\n")
        
        return "".join(appendix_parts)
    
    def _compile_pdf(self, markdown_path: str) -> Optional[str]:
        """Compile the markdown report to PDF using available tools.

        Strategy 1 (preferred): pandoc + xelatex with Unicode fonts,
                                proper table/code formatting, page-breaks.
        Strategy 2 (fallback):  pandoc → HTML → wkhtmltopdf with CSS.
        Strategy 3 (last):      standalone HTML with water.css CDN.
        """
        tmp_md_path = None
        try:
            import subprocess
            import shutil
            import tempfile
            import textwrap
            import re

            pdf_path = markdown_path.replace('.md', '.pdf')
            html_path = markdown_path.replace('.md', '.html')
            session_dir = os.path.dirname(markdown_path)

            # Check available tools
            has_pandoc = shutil.which('pandoc')
            has_wkhtmltopdf = shutil.which('wkhtmltopdf')
            has_xelatex = shutil.which('xelatex')
            has_pdflatex = shutil.which('pdflatex')

            if not has_pandoc:
                print("⚠️ pandoc not found - skipping PDF generation")
                print("   Install with: sudo apt-get install pandoc")
                return None

            def cleanup(*paths):
                for path in paths:
                    if not path:
                        continue
                    try:
                        os.remove(path)
                    except OSError:
                        pass

            def preprocess_markdown(md_path: str) -> str:
                """Use the report-bundle preprocessing for agent-generated PDFs."""
                agent_display_names = {
                    "OmicMiningAgent": "Omic-Mining Agent",
                    "BioMarkerKGAgent": "BioMarker-KG Agent",
                    "PubMedResearcher": "PubMed Researcher",
                    "GoogleSearcher": "Google Searcher",
                    "ScientistsAgent": "Scientists Agent",
                }

                with open(md_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()

                out = []
                in_code_block = False

                for i, line in enumerate(lines):
                    stripped = line.rstrip()

                    if stripped.startswith("```"):
                        in_code_block = not in_code_block
                        out.append(line)
                        continue

                    if in_code_block:
                        if len(stripped) > 100:
                            broken = stripped
                            broken = re.sub(r"('\s*,\s*')", r"',\n'", broken)
                            broken = re.sub(r'("\s*,\s*")', r'",\n"', broken)
                            broken = re.sub(r"(},\s*{)", r"},\n{", broken)
                            broken = re.sub(r"(\],\s*\[)", r"],\n[", broken)
                            broken = re.sub(r"(:\s*True,)", r": True,\n", broken)
                            broken = re.sub(r"(:\s*False,)", r": False,\n", broken)
                            broken = re.sub(r"(\.\s+)([A-Z])", r".\n\2", broken)
                            if any(len(segment) > 90 for segment in broken.split("\n")):
                                new_broken = []
                                for segment in broken.split("\n"):
                                    if len(segment) > 90:
                                        words = segment.split(" ")
                                        current_line = []
                                        current_len = 0
                                        for word in words:
                                            if current_len + len(word) + 1 > 80 and current_line:
                                                new_broken.append(" ".join(current_line))
                                                current_line = [word]
                                                current_len = len(word)
                                            else:
                                                current_line.append(word)
                                                current_len += len(word) + 1
                                        if current_line:
                                            new_broken.append(" ".join(current_line))
                                    else:
                                        new_broken.append(segment)
                                broken = "\n".join(new_broken)
                            out.append(broken + "\n")
                        else:
                            out.append(line)
                        continue

                    is_table_row = stripped.startswith("|") and stripped.endswith("|")
                    is_image = stripped.startswith("![") and "](" in stripped

                    if is_image:
                        if out and out[-1].strip() != "":
                            out.append("\n")
                        out.append(line)
                        if i + 1 < len(lines) and lines[i + 1].strip() != "":
                            out.append("\n")
                        continue

                    if is_table_row:
                        for raw, display in agent_display_names.items():
                            stripped = stripped.replace(raw, display)
                        # A "|" inside inline math, as in $|\log_2\text{FC}|$, would end the table cell
                        # and leave an unmatched "$". Math is matched by pandoc's rule (no space inside
                        # either "$", no digit after the closing one), so currency such as "| $5M | $10M |"
                        # is left alone; \vert{} (not "\vert ") keeps a non-space before the closing "$"
                        stripped = re.sub(r"\$(?=[^\s$])[^$\n]*?(?<=[^\s$])\$(?!\d)",
                                          lambda math: re.sub(r"(?<!\\)\|", r"\\vert{}", math.group(0)),
                                          stripped)
                        padded_line = re.sub(r"\|([^|])", r"|  \1", stripped)
                        padded_line = re.sub(r"([^|])\|", r"\1  |", padded_line)
                        line = padded_line + "\n"
                        stripped = padded_line

                        if out and out[-1].strip() != "" and not (
                            out[-1].rstrip().startswith("|") and out[-1].rstrip().endswith("|")
                        ):
                            out.append("\n")
                    else:
                        if (
                            out
                            and out[-1].rstrip().startswith("|")
                            and out[-1].rstrip().endswith("|")
                            and stripped != ""
                        ):
                            out.append("\n")

                    out.append(line)

                return "".join(out)

            tmp_md_fd, tmp_md_path = tempfile.mkstemp(suffix='.md', prefix='oca_pp_', dir=session_dir)
            with os.fdopen(tmp_md_fd, 'w', encoding='utf-8') as f:
                f.write(preprocess_markdown(markdown_path))

            # ── Strategy 1: pandoc + xelatex with custom LaTeX header ──
            if has_xelatex:
                latex_header = r"""
% Fonts
\usepackage{fontspec}
\setmainfont{DejaVu Serif}
\setsansfont{DejaVu Sans}
\setmonofont[Scale=0.85]{DejaVu Sans Mono}

% Page layout
\usepackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\textit{OmniCellAgent Analysis Report}}
\fancyhead[R]{\small\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\fancyfoot{}

% Tables
\usepackage{makecell}
\usepackage{etoolbox}
\usepackage{array}
\usepackage{tabularx}
\renewcommand{\arraystretch}{1.5}
\AtBeginEnvironment{longtable}{\footnotesize\setlength{\tabcolsep}{10pt}}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}
\setlength{\arrayrulewidth}{0.4pt}
\AtBeginEnvironment{longtable}{%
  \setlength{\tabcolsep}{8pt}%
  \renewcommand{\arraystretch}{1.4}%
}
\newcommand{\thmark}{\rule[-0.5ex]{0.4pt}{2.5ex}}

% Images
\makeatletter
\def\maxwidth{\ifdim\Gin@nat@width>0.85\linewidth 0.85\linewidth\else\Gin@nat@width\fi}
\makeatother
\setkeys{Gin}{width=\maxwidth,keepaspectratio}
\usepackage{float}
\let\origfigure\figure
\let\endorigfigure\endfigure
\renewenvironment{figure}[1][htbp]{%
  \origfigure[H]%
  \centering
}{%
  \endorigfigure
}
% pandoc >= 3 wraps each image in \pandocbounded, which measures it inside a box where \par and
% center are not allowed (LaTeX Error: Not allowed in LR mode), so inside a box the image is
% set plainly and the spacing and centering go around \pandocbounded instead
\let\oldincludegraphics\includegraphics
\renewcommand{\includegraphics}[2][]{%
  \ifinner
    \oldincludegraphics[#1]{#2}%
  \else
    \par\vspace{12pt}%
    \begin{center}%
      \oldincludegraphics[#1]{#2}%
    \end{center}%
    \vspace{12pt}\par%
  \fi
}
\AtBeginDocument{%
  \ifdefined\pandocbounded
    \let\oldpandocbounded\pandocbounded
    \renewcommand*{\pandocbounded}[1]{%
      \par\vspace{12pt}%
      \begin{center}%
        \oldpandocbounded{#1}%
      \end{center}%
      \vspace{12pt}\par%
    }%
  \fi
}

% Code blocks
\usepackage{fvextra}
\fvset{breaklines,breakanywhere,fontsize=\scriptsize,breaksymbol=,breakanywheresymbolpre=,breakbeforesymbolpre=,breakaftersymbolpre=}
\DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,breakanywhere,commandchars=\\\{\},fontsize=\scriptsize}

% Section spacing
\usepackage{titlesec}
\titleformat{\section}{\Large\bfseries}{}{0em}{}[\vspace{4pt}\hrule\vspace{6pt}]
\titleformat{\subsection}{\large\bfseries}{}{0em}{}
\titleformat{\subsubsection}{\normalsize\bfseries}{}{0em}{}
\let\oldsection\section
\renewcommand{\section}{\clearpage\oldsection}
\PassOptionsToPackage{colorlinks=true,linkcolor=blue!60!black,urlcolor=blue!70!black}{hyperref}
\usepackage{microtype}
\usepackage{seqsplit}
"""
                header_fd, header_path = tempfile.mkstemp(suffix='.tex', prefix='oca_hdr_')
                with os.fdopen(header_fd, 'w') as f:
                    f.write(latex_header)

                cmd = [
                    'pandoc', tmp_md_path, '-o', pdf_path,
                    '--pdf-engine=xelatex',
                    '-H', header_path,
                    '-V', 'geometry:margin=0.9in',
                    '-V', 'fontsize=11pt',
                    '-V', 'documentclass=article',
                    '-V', 'papersize=letter',
                    '--toc', '--toc-depth=2',
                    '--highlight-style=tango',
                    '--resource-path', session_dir,
                    '--columns=72',
                ]
                result = subprocess.run(cmd, capture_output=True, text=True,
                                        cwd=session_dir, timeout=300)
                cleanup(header_path)

                if result.returncode == 0:
                    print(f"📄 PDF generated (xelatex): {pdf_path}")
                    cleanup(tmp_md_path)
                    return pdf_path
                print(f"⚠️ xelatex PDF failed, trying HTML method...")
                if result.stderr:
                    for line in result.stderr.strip().split("\n")[-8:]:
                        print(f"   {line}")

            # ── Strategy 2: Pandoc → HTML → wkhtmltopdf ─────────────────
            if has_wkhtmltopdf:
                css_content = textwrap.dedent("""\
                body {
                    font-family: "DejaVu Sans", "Noto Sans", "Segoe UI", Roboto, Arial, sans-serif;
                    font-size: 11pt;
                    line-height: 1.55;
                    color: #1a1a1a;
                    max-width: 100%;
                }
                h1 { font-size: 1.6em; border-bottom: 2px solid #2c3e50; padding-bottom: 6px; margin-top: 30px; }
                h2 { font-size: 1.3em; border-bottom: 1px solid #bdc3c7; padding-bottom: 4px; margin-top: 24px; }
                h3 { font-size: 1.1em; margin-top: 18px; }
                h1, h2, h3 { page-break-after: avoid; }
                p > img, figure, .figure {
                    display: block !important;
                    margin-left: auto !important;
                    margin-right: auto !important;
                    text-align: center !important;
                    max-width: 85% !important;
                    max-height: 550px !important;
                    height: auto !important;
                    width: auto !important;
                    page-break-inside: avoid;
                }
                figure { text-align: center; }
                figcaption { text-align: center; font-style: italic; margin-top: 8px; }
                table {
                    width: 100%;
                    border-collapse: collapse;
                    margin: 14px 0;
                    font-size: 9pt;
                    page-break-inside: avoid;
                    table-layout: auto;
                }
                th, td {
                    border: 1px solid #ccc;
                    padding: 6px 10px;
                    text-align: left;
                    vertical-align: top;
                    word-wrap: break-word;
                    overflow-wrap: break-word;
                    max-width: 200px;
                }
                th { background-color: #ecf0f1; font-weight: 600; white-space: nowrap; }
                tr:nth-child(even) { background-color: #f9f9f9; }
                pre, code {
                    font-family: "DejaVu Sans Mono", "Consolas", monospace;
                    font-size: 7.5pt;
                    background-color: #f5f5f5;
                    border-radius: 3px;
                }
                pre {
                    padding: 10px 12px;
                    overflow-x: hidden;
                    white-space: pre-wrap;
                    word-wrap: break-word;
                    word-break: break-all;
                    border: 1px solid #e0e0e0;
                    max-width: 100%;
                    line-height: 1.4;
                }
                code {
                    word-break: break-all;
                }
                blockquote { border-left: 3px solid #3498db; padding-left: 12px; color: #555; }
                hr { border: none; border-top: 1px solid #bbb; margin: 20px 0; }
                """)
                css_path = os.path.join(session_dir, '_report_style.css')
                with open(css_path, 'w') as f:
                    f.write(css_content)

                html_cmd = [
                    'pandoc', tmp_md_path, '-o', html_path,
                    '--standalone', '--self-contained',
                    '--toc', '--toc-depth=2', '--highlight-style=tango',
                    '--resource-path', session_dir, '-c', css_path, '--columns=72',
                ]
                result = subprocess.run(html_cmd, capture_output=True, text=True,
                                        cwd=session_dir, timeout=120)
                if result.returncode == 0:
                    pdf_cmd = [
                        'wkhtmltopdf', '--enable-local-file-access',
                        '--page-size', 'Letter',
                        '--margin-top', '18mm', '--margin-bottom', '18mm',
                        '--margin-left', '14mm', '--margin-right', '14mm',
                        '--footer-center', '[page]', '--footer-font-size', '9',
                        html_path, pdf_path,
                    ]
                    result2 = subprocess.run(pdf_cmd, capture_output=True, text=True,
                                             cwd=session_dir, timeout=180)
                    if result2.returncode == 0:
                        print(f"📄 PDF generated (wkhtmltopdf): {pdf_path}")
                        cleanup(html_path, css_path, tmp_md_path)
                        return pdf_path
                    else:
                        print(f"⚠️ wkhtmltopdf failed: {result2.stderr[:200] if result2.stderr else ''}")
                else:
                    print(f"⚠️ Pandoc HTML conversion failed: {result.stderr[:200] if result.stderr else ''}")

                cleanup(css_path, html_path)

            # ── Strategy 3: Standalone HTML (always works) ───────────────
            html_cmd = [
                'pandoc', tmp_md_path, '-o', html_path,
                '--standalone', '--toc', '--toc-depth=2',
                '--highlight-style=tango',
                '-V', 'title=OmniCellAgent Analysis Report',
                '--resource-path', session_dir,
                '--metadata', f'date={datetime.now().strftime("%Y-%m-%d")}',
                '-c', 'https://cdn.jsdelivr.net/npm/water.css@2/out/water.css',
            ]
            result = subprocess.run(html_cmd, capture_output=True, text=True,
                                    cwd=session_dir, timeout=60)
            if result.returncode == 0:
                print(f"📄 HTML report generated: {html_path}")
                print("   (PDF requires: wkhtmltopdf or texlive-xetex)")
                cleanup(tmp_md_path)
                return html_path

            print(f"⚠️ Could not generate PDF or HTML: {result.stderr[:300]}")
            cleanup(tmp_md_path)
            return None

        except subprocess.TimeoutExpired:
            print("⚠️ PDF generation timed out")
            try:
                os.remove(tmp_md_path)  # type: ignore[arg-type]
            except (OSError, TypeError):
                pass
            return None
        except Exception as e:
            print(f"⚠️ Error generating PDF: {e}")
            try:
                os.remove(tmp_md_path)  # type: ignore[arg-type]
            except (OSError, TypeError):
                pass
            return None
    
    def _save_report(self, query: str, report: str, state: AgentState = None) -> Optional[str]:
        """Save the report to a file with appendix, then compile to PDF"""
        try:
            sessions_base = get_path('sessions.base', absolute=True, create=True)
            session_dir = os.path.join(sessions_base, self.session_id)
            os.makedirs(session_dir, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_filename = f"report_{timestamp}.md"
            report_path = os.path.join(session_dir, report_filename)
            
            header = f"""---
title: OmniCellAgent Analysis Report (LangGraph)
session_id: {self.session_id}
generated_at: {datetime.now().isoformat()}
query: {query}
---

"""
            # Generate appendix from state if available
            appendix = ""
            if state:
                try:
                    appendix = self._generate_appendix(state)
                    print("📎 Appendix generated with state metadata")
                except Exception as e:
                    print(f"⚠️ Could not generate appendix: {e}")
            
            # Write full report with appendix
            full_report = header + report + appendix

            # Render any ```graph-spec``` blocks the reporter emitted into PNGs
            # under <session>/network_plots/ and rewrite the markdown to embed
            # those PNGs via standard ![](…) syntax so pandoc picks them up.
            try:
                from agent.network_renderer import render_specs_in_markdown
                full_report, generated = render_specs_in_markdown(
                    full_report, session_dir, relative_image_dir="network_plots"
                )
                if generated:
                    print(f"🖼  Rendered {len(generated)} drug-target network figure(s):")
                    for p in generated:
                        print(f"   - {p}")
            except Exception as exc:  # noqa: BLE001
                print(f"⚠️  network_renderer post-process failed: {exc}")

            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(full_report)

            print(f"📝 Markdown report saved: {report_path}")

            # Compile to PDF
            pdf_path = self._compile_pdf(report_path)
            if pdf_path and pdf_path.endswith(".pdf"):
                print(f"✅ Report available as both MD and PDF")
            elif pdf_path:
                print(f"⚠️ No PDF: report available as MD and HTML")

            return report_path
            
        except Exception as e:
            print(f"Error saving report: {e}")
            return None
    
    async def revise_report_from_feedback(self, original_report: str, feedback: str, query: str = "") -> dict:
        """
        Revise an existing report based on user feedback WITHOUT re-running the
        full analysis pipeline.  The revised report is saved as
        ``report_revised_<timestamp>.{md,pdf}`` so it never overwrites the
        original.

        Args:
            original_report: The full text of the original report (markdown).
            feedback: User-provided feedback / revision instructions.
            query: The original research question (for context in the header).

        Returns:
            dict with keys ``revised_report`` (str) and ``report_path`` (str|None).
        """
        print("\n📝 REPORT REVISION PHASE (feedback-driven)")
        print("=" * 60)

        revision_prompt = prompts.report_revision_prompt(original_report, feedback)

        with usage_label("revision"):
            revised_report, cut_off, _ = await stream_complete_reply(self.lead_llm, [
                SystemMessage(content=prompts.REPORT_REVISION_SYSTEM_MESSAGE),
                HumanMessage(content=revision_prompt),
            ], "revised report")
        self._save_usage_log(finish=False)

        if cut_off:
            revised_report += REPORT_CUT_OFF_NOTE

        # ── Save the revised report (never overwrite original) ──────────
        report_path = self._save_revised_report(query, revised_report, feedback)

        print(f"📄 Revised report generated ({len(revised_report)} characters)")
        if report_path:
            print(f"💾 Saved to: {report_path}")

        return {
            "revised_report": revised_report,
            "report_path": report_path,
        }

    def _save_revised_report(self, query: str, report: str, feedback: str = "") -> Optional[str]:
        """Save the revised report with a ``_revised`` suffix so the original is untouched."""
        try:
            sessions_base = get_path('sessions.base', absolute=True, create=True)
            session_dir = os.path.join(sessions_base, self.session_id)
            os.makedirs(session_dir, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_filename = f"report_revised_{timestamp}.md"
            report_path = os.path.join(session_dir, report_filename)

            header = f"""---
title: OmniCellAgent Analysis Report — REVISED
session_id: {self.session_id}
generated_at: {datetime.now().isoformat()}
query: {query}
revision_feedback: |
  {feedback[:500]}
---

"""
            full_report = header + report

            # Same network-renderer post-process as the first-run save path:
            # if the revised report still contains a ```graph-spec``` block,
            # render it into network_plots/ and rewrite the markdown.
            try:
                from agent.network_renderer import render_specs_in_markdown
                full_report, generated = render_specs_in_markdown(
                    full_report, session_dir, relative_image_dir="network_plots"
                )
                if generated:
                    print(f"🖼  Rendered {len(generated)} drug-target network figure(s) (revised):")
                    for p in generated:
                        print(f"   - {p}")
            except Exception as exc:  # noqa: BLE001
                print(f"⚠️  network_renderer post-process failed (revised): {exc}")

            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(full_report)

            print(f"📝 Revised markdown report saved: {report_path}")

            # Compile to PDF (reuses existing _compile_pdf which derives the
            # .pdf path from the .md path, so it will be report_revised_*.pdf)
            pdf_path = self._compile_pdf(report_path)
            if pdf_path and pdf_path.endswith(".pdf"):
                print(f"✅ Revised report available as both MD and PDF")
            elif pdf_path:
                print(f"⚠️ No PDF: revised report available as MD and HTML")

            return report_path

        except Exception as e:
            print(f"Error saving revised report: {e}")
            return None

    def _save_conversation_log(self, query: str, state: AgentState):
        """Save the full conversation log"""
        try:
            os.makedirs(self.log_dir, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"langgraph_log_{timestamp}.json"
            filepath = os.path.join(self.log_dir, filename)
            
            log_data = {
                "timestamp": datetime.now().isoformat(),
                "session_id": self.session_id,
                "query": query,
                "plan": state.get("plan", []),
                "process_log": state.get("process_log", []),
                "agent_outputs": {k: str(v)[:1000] for k, v in state.get("agent_outputs", {}).items()},
                "final_report": state.get("final_report", "")[:5000]
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(log_data, f, indent=2, ensure_ascii=False, default=str)
            
            print(f"💾 Log saved: {filepath}")
            
        except Exception as e:
            print(f"Error saving log: {e}")
    
    def _save_usage_log(self, finish: bool = True):
        """Write the session's token/time usage to <session_dir>/usage_log.json.

        finish=False keeps total_seconds of the run (used when a revision is appended afterwards)."""
        try:
            if finish or self.usage_tracker.total_seconds is None:
                self.usage_tracker.finish()
            filepath = os.path.join(self.session_dir, "usage_log.json")
            self.usage_tracker.save(filepath)
            s = self.usage_tracker.summary()
            print(f"📊 Usage: {s['total_seconds']}s, {s['total_tokens_all_llm_calls']:,} tokens "
                  f"(agents {s['agent_llm_tokens']['total_tokens']:,}, "
                  f"PubMed summaries {s['pubmed_full_text']['summarizer_tokens']['total_token_count']:,}) "
                  f"-> {filepath}")
        except Exception as e:
            print(f"Error saving usage log: {e}")

    async def run(self, query: str) -> str:
        """Run the agent system on a query"""
        print(f"\n🔬 Processing query: {query}")
        print("=" * 80)

        # Fresh usage record per run
        self.usage_tracker = UsageTracker(self.session_id, model=self.model_name, lead_model=self.lead_model_name)
        self.usage_tracker.query = query
        self._usage_callback.tracker = self.usage_tracker
        set_current_tracker(self.usage_tracker)

        # The run's configuration, so a session states which system produced it (ablation studies)
        try:
            with open(os.path.join(self.session_dir, "run_config.json"), "w", encoding="utf-8") as handle:
                json.dump({"started": datetime.now().isoformat(timespec="seconds"), "query": query,
                           "session_id": self.session_id, "model": self.model_name,
                           "lead_model": self.lead_model_name, "disabled_agents": self.disabled_agents,
                           "sub_agents": list(self.sub_agents)}, handle, indent=2)
        except OSError as error:
            print(f"[Run] Could not save run_config.json: {error}")

        # Initialize state
        initial_state: AgentState = {
            "query": query,
            "session_id": self.session_id,
            "plan": [],
            "current_task_index": 0,
            "plan_revision_count": 0,
            "max_plan_revisions": 2,
            "messages": [],
            "agent_outputs": {},
            "shared_data": {
                "omic_runs": [],      # One record per omic_analysis_tool run (OmicMiningAgent)
                "top_genes": [],      # Top genes across omic_runs, annotated with cell type
                "paper_dois": [],      # Populated by PubMed tools
                "pathways": [],        # Populated by KEGG analysis
                "disease": "",         # Extracted from query
                "cell_type": "",       # Extracted from query
            },
            "process_log": [],
            "final_report": None,
            "status": "planning"
        }
        
        # Run the graph (usage log is saved even if the run fails)
        try:
            # Each task attempt is one graph step; failed tasks are retried and re-planned (up to
            # max_plan_revisions), which can exceed LangGraph's default limit of 25 steps
            final_state = await self.graph.ainvoke(initial_state, config={"recursion_limit": 100})
        finally:
            self._save_usage_log()

        # Save logs
        self._save_conversation_log(query, final_state)
        
        print("\n" + "=" * 80)
        print("✅ ANALYSIS COMPLETE")
        print("=" * 80)
        
        return final_state.get("final_report", "No report generated")


async def main():
    """Main function to run the LangGraph agent system"""
    parser = argparse.ArgumentParser(description="LangGraph OmniCellAgent for Biomedical Research")
    parser.add_argument(
        "--query", 
        type=str, 
        default="What are the key dysfunctional signaling targets in microglia of Alzheimer's disease?",
        help="Query to process"
    )
    parser.add_argument(
        "--model", 
        type=str, 
        default=DEFAULT_MODEL,
        help=f"Model of the sub-agents (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--lead-model",
        type=str,
        default=LEAD_MODEL,
        help=f"Model of the planner, replanner and reporter, at {LEAD_REASONING_EFFORT} reasoning effort "
             f"(default: {LEAD_MODEL})"
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default=None,
        help="Session ID for this run"
    )
    parser.add_argument(
        "--disable-agents",
        nargs="+",
        default=[],
        choices=list(prompts.SUB_AGENT_NAMES),
        help="Sub-agents to leave out of the run (ablation study)"
    )

    args = parser.parse_args()

    agent = LangGraphOmniCellAgent(
        model_name=args.model,
        lead_model_name=args.lead_model,
        session_id=args.session_id,
        disabled_agents=args.disable_agents
    )
    
    report = await agent.run(args.query)
    
    print("\n📄 FINAL REPORT:")
    print("=" * 80)
    print(report)


if __name__ == "__main__":
    asyncio.run(main())
