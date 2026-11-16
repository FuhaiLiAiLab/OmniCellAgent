"""Tests for the omic workflow correctness and validity fixes.

Run from the repo root:
    /storage3/fs1/fuhai.li/Active/di.huang/cache/miniconda/omnicellagent/bin/python \
        -m pytest tools/omic_tools/test_omic_fixes.py -v
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
OMIC_DIR = os.path.abspath(os.path.join(HERE, ".."))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, OMIC_DIR)
sys.path.insert(0, REPO_ROOT)

FIXTURE_DIR = os.path.join(
    REPO_ROOT, "webapp", "sessions", "test_suite", "breast_cancer"
)

requires_fixture = pytest.mark.skipif(
    not os.path.exists(os.path.join(FIXTURE_DIR, "expression_gene.csv")),
    reason="breast_cancer test-suite fixture not present",
)


@pytest.fixture(scope="module")
def cohort():
    """Real 134-cell breast_cancer cohort: (X DataFrame, Y array, metadata)."""
    X = pd.read_csv(os.path.join(FIXTURE_DIR, "expression_gene.csv"), index_col=0)
    meta = pd.read_csv(os.path.join(FIXTURE_DIR, "labels.csv"))
    Y = (meta["disease_BMG_name"] != "normal").astype(int).values
    return X, Y, meta


@requires_fixture
def test_omic_analysis_accepts_gene_names_and_completes(cohort, tmp_path, monkeypatch):
    from omic_analysis_components import omic_analysis
    from omic_fetch_analysis_workflow import normalize_cp10k
    monkeypatch.setattr("omic_analysis_components.enrichr_analysis", lambda *a, **k: {})

    X, Y, _ = cohort
    gene_names = list(X.columns)
    data_dict = {
        "normal_omic_feature": normalize_cp10k(X[Y == 0].values),
        "disease_omic_feature": normalize_cp10k(X[Y == 1].values),
        "omic_label": Y,
    }
    result = omic_analysis(
        "test_contrast",
        data_dict,
        enable_plotting=False,
        session_dir=str(tmp_path),
        gene_names=gene_names,
    )
    assert isinstance(result, dict)
    de_dir = result["differential_expression_dir"]
    table = pd.read_csv(
        os.path.join(de_dir, "unpaired_differential_expression_results.csv")
    )
    native = pd.read_csv(tmp_path / "casestudy_R" / "DE_results_table.csv")
    assert set(table["Name"]) == set(native["Gene"])
    assert set(table["Name"]).issubset(gene_names)
    assert table["Name"].notna().all()


DATASET_ROOT = "/storage3/fs1/fuhai.li/Active/Shared/dataset/OmniCellTOSG_dataset"

requires_dataset = pytest.mark.skipif(
    not os.path.exists(os.path.join(DATASET_ROOT, "cell_metadata_with_mappings.parquet")),
    reason="OmniCellTOSG dataset not present",
)


@requires_dataset
def test_suggestions_come_from_the_queried_column():
    """Suggestions must be values that a query can actually match.

    'Alzheimer disease' lives in the raw `disease` column; queries filter
    `disease_BMG_name`, which holds only "Alzheimer's Disease".
    """
    from omic_fetch_analysis_workflow import get_suggestions

    meta = pd.read_parquet(
        os.path.join(DATASET_ROOT, "cell_metadata_with_mappings.parquet"),
        columns=["disease_BMG_name"],
    )
    queryable = set(meta["disease_BMG_name"].dropna().astype(str))

    message = get_suggestions({"disease": "Alzheimer disease"}, n_matches=5)

    assert "Alzheimer's Disease" in message
    # Every suggested value must exist in the column that is actually filtered.
    import ast
    suggested = message.split("-> try ", 1)[1].strip()
    for value in ast.literal_eval(suggested):
        assert value in queryable, f"suggested {value!r} is not in disease_BMG_name"


def test_normalize_cp10k_removes_pure_depth_artifact():
    """A group that differs only by 2x depth must show log2FC 0 after CP10K."""
    from omic_fetch_analysis_workflow import normalize_cp10k

    rng = np.random.default_rng(0)
    base = rng.poisson(5, size=(50, 200)).astype(float)
    X = np.vstack([base, base * 2.0])
    Y = np.array([0] * 50 + [1] * 50)
    eps = 1e-8

    def median_lfc(matrix):
        d = matrix[Y == 1].mean(axis=0)
        c = matrix[Y == 0].mean(axis=0)
        return float(np.median(np.log2((d + eps) / (c + eps))))

    assert median_lfc(X) == pytest.approx(1.0, abs=1e-6)
    normalized = normalize_cp10k(pd.DataFrame(X)).values
    assert median_lfc(normalized) == pytest.approx(0.0, abs=1e-6)


def test_normalize_cp10k_preserves_dataframe_columns():
    """Gene symbols must survive normalization; Task 1 depends on X.columns."""
    from omic_fetch_analysis_workflow import normalize_cp10k

    X = pd.DataFrame([[1.0, 3.0], [2.0, 2.0]], columns=["ARF5", "M6PR"])
    out = normalize_cp10k(X)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["ARF5", "M6PR"]
    assert out.values.sum(axis=1) == pytest.approx([1e4, 1e4])


def test_normalize_cp10k_handles_all_zero_cell():
    """An all-zero cell must not produce inf or nan."""
    from omic_fetch_analysis_workflow import normalize_cp10k

    X = pd.DataFrame([[0.0, 0.0], [1.0, 1.0]])
    out = normalize_cp10k(X).values
    assert np.isfinite(out).all()
    assert out[0].sum() == pytest.approx(0.0)


def test_priority_labels_collapse_to_class_zero():
    """Match the loader: every label-zero value becomes class 0, not 0/1/2."""
    from omic_fetch_analysis_workflow import _build_labels_from_metadata

    meta = pd.DataFrame({
        "disease_BMG_name": (
            ["normal"] * 5 + ["unknown"] * 2 + ["Unclassified"] * 2
            + ["Alzheimer's Disease"] * 4 + ["Glioma"] * 3
        )
    })
    priority = {"normal", "unclassified", "unknown"}
    Y, mapping, counts, valid = _build_labels_from_metadata(
        meta, "disease", {"disease": "disease_BMG_name"}, priority
    )
    assert mapping["normal"] == 0
    assert mapping["unknown"] == 0
    assert mapping["Unclassified"] == 0
    assert mapping["Alzheimer's Disease"] != 0
    assert mapping["Glioma"] != 0
    assert mapping["Alzheimer's Disease"] != mapping["Glioma"]
    assert counts[0] == 9


def test_select_contrast_picks_largest_non_reference_class():
    """microglia_brain shape: normal vs the dominant disease, not vs the rarest."""
    from omic_fetch_analysis_workflow import select_contrast

    Y = np.array([0] * 1000 + [1] * 10 + [2] * 393 + [3] * 25)
    mapping = {"normal": 0, "Unclassified": 1, "Alzheimer's Disease": 2, "ALS": 3}
    contrast = select_contrast(Y, mapping)
    assert contrast["ref_class"] == 0
    assert contrast["alt_class"] == 2
    assert contrast["alt_name"] == "Alzheimer's Disease"
    assert sorted(contrast["excluded"]) == [1, 3]


def test_select_contrast_returns_none_with_one_class():
    from omic_fetch_analysis_workflow import select_contrast

    assert select_contrast(np.zeros(10, dtype=int), {"normal": 0}) is None


def test_all_return_paths_have_matching_arity():
    """Line 336 returned 5 values while the caller unpacks 8."""
    import ast
    import inspect
    from omic_fetch_analysis_workflow import omic_fetch_with_new_loader

    source = inspect.getsource(omic_fetch_with_new_loader)
    tree = ast.parse(source)
    arities = {
        len(node.value.elts)
        for node in ast.walk(tree)
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple)
    }
    assert arities == {8}, f"inconsistent return arities: {sorted(arities)}"


def test_success_return_dict_exposes_contrast():
    """The contrast identity must be machine-readable, not just printed.

    Without this, a no-disease query (e.g. "microglia in brain") runs DE under
    comparison_name="comparison" and the caller has no way to learn which two
    classes were actually compared.
    """
    import ast
    import inspect
    from omic_fetch_analysis_workflow import omic_fetch_analysis_workflow

    source = inspect.getsource(omic_fetch_analysis_workflow)
    tree = ast.parse(source)
    success_dicts = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Dict)
        and any(
            isinstance(k, ast.Constant) and k.value == "comparison_name"
            for k in node.value.keys
        )
    ]
    assert len(success_dicts) == 1, "expected exactly one success return dict"
    keys = {k.value for k in success_dicts[0].keys if isinstance(k, ast.Constant)}
    assert "contrast" in keys


@requires_fixture
def test_breast_cancer_cohort_is_unreliable(cohort):
    """4 checks fail: protocol, dataset overlap, donor count, donor dominance."""
    from cohort_diagnostics import compute_cohort_diagnostics

    X, Y, meta = cohort
    lib = X.values.sum(axis=1)
    diag = compute_cohort_diagnostics(meta, Y == 0, Y == 1, lib_sizes=lib)

    assert diag["verdict"] == "unreliable"
    names = {c["check"] for c in diag["failed_checks"]}
    assert "protocol_balance" in names
    assert "dataset_overlap" in names
    assert "donor_count" in names
    assert "donor_dominance" in names


def test_balanced_cohort_is_ok():
    from cohort_diagnostics import compute_cohort_diagnostics

    n = 400
    meta = pd.DataFrame({
        "suspension_type": ["cell"] * n,
        "dataset_id": [f"ds{i % 12}" for i in range(n)],
        "donor_id": [f"donor{i % 40}" for i in range(n)],
    })
    # Block split, not row-interleaved: with a period-2 interleave, the even
    # moduli used for dataset_id (%12) and donor_id (%40) alias perfectly
    # with group parity (gcd(2, 12) = gcd(2, 40) = 2), so each group would
    # only ever see half the datasets/donors -- e.g. 0 of 12 datasets shared,
    # a spurious FAIL in a fixture meant to be genuinely comparable.
    is_ref = np.array([True] * (n // 2) + [False] * (n // 2))
    diag = compute_cohort_diagnostics(meta, is_ref, ~is_ref,
                                      lib_sizes=np.full(n, 1000.0))
    assert diag["verdict"] == "ok"
    assert diag["failed_checks"] == []


def test_unknown_donors_are_not_treated_as_one_donor():
    """35% of microglia_brain cells carry donor_id 'unknown'."""
    from cohort_diagnostics import compute_cohort_diagnostics

    n = 100
    meta = pd.DataFrame({
        "suspension_type": ["cell"] * n,
        "dataset_id": [f"ds{i % 6}" for i in range(n)],
        "donor_id": ["unknown"] * 40 + [f"donor{i % 30}" for i in range(60)],
    })
    is_ref = np.array([True, False] * 50)
    diag = compute_cohort_diagnostics(meta, is_ref, ~is_ref)
    names = {c["check"] for c in diag["failed_checks"]}
    assert "donor_usability" in names
    assert diag["checks"]["donor_usability"]["value"] == pytest.approx(0.40)


def _pdac_like_cohort():
    """Disease group without donor IDs, control group fully labelled (7 donors)."""
    meta = pd.DataFrame({
        "suspension_type": ["nucleus"] * 33 + ["cell"] * 16,
        "dataset_id": ["ds_a"] * 33 + ["ds_b"] * 16,
        "donor_id": ["unknown"] * 32 + ["d0"] + [f"c{i % 7}" for i in range(16)],
    })
    is_ref = np.array([False] * 33 + [True] * 16)
    return meta, is_ref


def test_kept_unknown_donors_are_not_reported_or_counted():
    from cohort_diagnostics import compute_cohort_diagnostics, format_diagnostics_text

    meta, is_ref = _pdac_like_cohort()
    diag = compute_cohort_diagnostics(meta, is_ref, ~is_ref, ref_name="normal",
                                      alt_name="disease", keep_unknown_donor=True)
    assert "donor_usability" not in diag["checks"]
    # The partly labelled disease group has an unknown number of donors: not counted.
    assert diag["checks"]["donor_count"]["counts"] == {"normal": 7}
    text = format_diagnostics_text(diag) + str(diag)
    assert "unusable" not in text and "usable donor" not in text
    assert "disease=" not in diag["checks"]["donor_count"]["detail"]


def test_kept_unknown_donors_skip_donor_checks_when_no_group_is_fully_labelled():
    from cohort_diagnostics import compute_cohort_diagnostics

    meta, is_ref = _pdac_like_cohort()
    meta.loc[is_ref, "donor_id"] = "unknown"
    diag = compute_cohort_diagnostics(meta, is_ref, ~is_ref, keep_unknown_donor=True)
    assert not {"donor_usability", "donor_count", "donor_dominance"} & set(diag["checks"])


def test_default_still_fails_unknown_donors_in_a_pdac_like_cohort():
    from cohort_diagnostics import compute_cohort_diagnostics

    meta, is_ref = _pdac_like_cohort()
    diag = compute_cohort_diagnostics(meta, is_ref, ~is_ref, ref_name="normal", alt_name="disease")
    assert diag["checks"]["donor_usability"]["status"] == "FAIL"
    assert diag["checks"]["donor_count"]["counts"] == {"normal": 7, "disease": 1}


def test_missing_columns_do_not_raise():
    from cohort_diagnostics import compute_cohort_diagnostics

    meta = pd.DataFrame({"irrelevant": range(10)})
    is_ref = np.array([True] * 5 + [False] * 5)
    diag = compute_cohort_diagnostics(meta, is_ref, ~is_ref)
    assert diag["verdict"] in {"ok", "caution", "unreliable"}
    assert isinstance(diag["failed_checks"], list)


def test_success_return_dict_exposes_cohort_diagnostics():
    """Task 6: top_genes_by_fdr reaches PubMed search and the PDF with no
    verdict attached unless cohort_diagnostics/cohort_verdict ride along in
    the same success return dict."""
    import ast
    import inspect
    from omic_fetch_analysis_workflow import omic_fetch_analysis_workflow

    source = inspect.getsource(omic_fetch_analysis_workflow)
    tree = ast.parse(source)
    success_dicts = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Dict)
        and any(
            isinstance(k, ast.Constant) and k.value == "comparison_name"
            for k in node.value.keys
        )
    ]
    assert len(success_dicts) == 1, "expected exactly one success return dict"
    keys = {k.value for k in success_dicts[0].keys if isinstance(k, ast.Constant)}
    assert "cohort_diagnostics" in keys
    assert "cohort_verdict" in keys


def test_format_diagnostics_text_lists_failures():
    from cohort_diagnostics import format_diagnostics_text

    diag = {
        "verdict": "unreliable",
        "groups": {
            "reference": {"name": "normal", "n_cells": 67},
            "alternate": {"name": "breast cancer", "n_cells": 67},
        },
        "failed_checks": [{"check": "donor_count", "detail": "donors per group: normal=45, breast cancer=5"}],
        "caution_checks": [],
    }
    text = format_diagnostics_text(diag)
    assert "UNRELIABLE" in text
    assert "donor_count" in text
    assert "normal (n=67)" in text
    assert "anti-conservative" in text


def test_de_tables_from_r_have_no_comment_header(tmp_path):
    """The R writer produces pandas-readable CSVs that start at the column header."""
    from omic_analysis_components import perform_unpaired_differential_expression

    rng = np.random.default_rng(0)
    n_genes, n_disease, n_control = 40, 6, 6
    disease_df = pd.DataFrame(
        rng.poisson(5, size=(n_genes, n_disease)).astype(float),
        columns=[f"ds_sample_{i}" for i in range(n_disease)],
    )
    disease_df.insert(0, "Name", [f"GENE{i}" for i in range(n_genes)])
    control_df = pd.DataFrame(
        rng.poisson(5, size=(n_genes, n_control)).astype(float),
        columns=[f"ns_sample_{i}" for i in range(n_control)],
    )
    control_df.insert(0, "Name", [f"GENE{i}" for i in range(n_genes)])

    for frame in (disease_df, control_df):
        values = frame.iloc[:, 1:]
        frame.iloc[:, 1:] = values * (10000 / values.sum(axis=0))

    perform_unpaired_differential_expression(
        disease_df=disease_df,
        normal_df=control_df,
        p_value_threshold=0.5,
        log2fc_threshold=0.0,
        sig_top_n=n_genes,
        n_jobs=-1,
        disease="test",
        de_output_dir=str(tmp_path),
    )

    out_path = os.path.join(str(tmp_path), "unpaired_differential_expression_results.csv")
    with open(out_path) as handle:
        assert next(handle).startswith('"Name",')

    reloaded = pd.read_csv(out_path)
    assert len(reloaded) == n_genes
    assert "Name" in reloaded.columns
    assert "FDR" in reloaded.columns


def test_save_dataframe_survives_non_utf8_locale_default(monkeypatch, tmp_path):
    """R's CSV export survives a C-locale child process."""
    import omic_analysis_components as oac

    monkeypatch.setenv("LC_ALL", "C")
    rng = np.random.default_rng(2)
    n_genes, n = 20, 4
    frames = []
    for prefix in ("ds", "ns"):
        matrix = rng.poisson(5, size=(n_genes, n)).astype(float)
        matrix *= 10000 / matrix.sum(axis=0)
        frame = pd.DataFrame(matrix, columns=[f"{prefix}_sample_{i}" for i in range(n)])
        frame.insert(0, "Name", [f"GENE{i}" for i in range(n_genes)])
        frames.append(frame)
    oac.perform_unpaired_differential_expression(
        disease_df=frames[0], normal_df=frames[1], p_value_threshold=0.5,
        sig_top_n=n_genes, disease="test", de_output_dir=str(tmp_path),
    )
    raw = (tmp_path / "unpaired_differential_expression_results.csv").read_bytes()
    assert b"\r\r\n" not in raw
    table = oac.read_de_results(tmp_path / "unpaired_differential_expression_results.csv")
    assert len(table) == n_genes


def test_diagnostics_failure_does_not_block_de():
    """Fix-round 1, Finding 1: diagnostics are advisory only. A failure inside
    compute_cohort_diagnostics or the cohort_diagnostics.json sidecar write
    must not prevent DE (the omic_analysis call) from running. They must live
    in their own try/except, separate from the try/except guarding
    omic_analysis, with a non-fatal fallback to cohort_diagnostics=None /
    diagnostics_text=""."""
    import ast
    import inspect
    from omic_fetch_analysis_workflow import omic_fetch_analysis_workflow

    source = inspect.getsource(omic_fetch_analysis_workflow)
    tree = ast.parse(source)

    def calls_name(node, name):
        return any(
            isinstance(n, ast.Call)
            and (
                (isinstance(n.func, ast.Name) and n.func.id == name)
                or (isinstance(n.func, ast.Attribute) and n.func.attr == name)
            )
            for n in ast.walk(node)
        )

    diagnostics_trys = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Try) and calls_name(node, "compute_cohort_diagnostics")
    ]
    assert len(diagnostics_trys) == 1, (
        "compute_cohort_diagnostics must be wrapped in exactly one try block"
    )
    diag_try = diagnostics_trys[0]

    assert not calls_name(diag_try, "omic_analysis"), (
        "the diagnostics try/except must be separate from the try/except guarding omic_analysis"
    )

    assert len(diag_try.handlers) == 1, "expected exactly one except handler"
    handler = diag_try.handlers[0]
    assert isinstance(handler.type, ast.Name) and handler.type.id == "Exception", (
        "must catch broadly with except Exception -- this is advisory code"
    )

    def assigned_names(stmts):
        names = set()
        for stmt in stmts:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Assign):
                    names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        return names

    fallback_names = assigned_names(handler.body)
    assert "cohort_diagnostics" in fallback_names, "handler must reset cohort_diagnostics"
    assert "diagnostics_text" in fallback_names, "handler must reset diagnostics_text"


def test_diagnostics_go_to_their_own_file_not_the_de_tables(tmp_path, monkeypatch):
    """The five DE tables start at their column header; the diagnostics text
    is written only to differential_expression/COHORT_DIAGNOSTICS.txt."""
    from omic_analysis_components import omic_analysis
    monkeypatch.setattr("omic_analysis_components.enrichr_analysis", lambda *a, **k: {})

    rng = np.random.default_rng(4)
    n_genes, n = 30, 5
    data_dict = {
        "normal_omic_feature": rng.poisson(5, size=(n, n_genes)).astype(float),
        "disease_omic_feature": rng.poisson(5, size=(n, n_genes)).astype(float),
        "omic_label": np.array([0] * n + [1] * n),
    }
    for key in ("normal_omic_feature", "disease_omic_feature"):
        matrix = data_dict[key]
        data_dict[key] = matrix * (10000 / matrix.sum(axis=1, keepdims=True))
    text = "COHORT DIAGNOSTICS: UNRELIABLE\n  FAIL    donor_count: donor keys per group: normal=1"

    result = omic_analysis("test_contrast", data_dict, enable_plotting=False,
                           session_dir=str(tmp_path), gene_names=[f"GENE{i}" for i in range(n_genes)],
                           diagnostics_text=text)

    de_dir = result["differential_expression_dir"]
    with open(os.path.join(de_dir, "COHORT_DIAGNOSTICS.txt"), encoding="utf-8") as handle:
        assert handle.read() == text + "\n"
    for name in ("unpaired_differential_expression_results.csv", "significant_genes_by_fdr.csv",
                 "significant_genes_by_fc.csv", "significant_upregulated_genes.csv",
                 "significant_downregulated_genes.csv"):
        with open(os.path.join(de_dir, name), encoding="utf-8") as handle:
            content = handle.read()
        assert content.startswith('"Name",'), name
        assert "COHORT DIAGNOSTICS" not in content and "donor" not in content, name


def test_cohort_diagnostics_write_failure_does_not_block_de(tmp_path, monkeypatch):
    """Fix 2: the COHORT_DIAGNOSTICS.txt write inside omic_analysis's body
    (omic_analysis_components.py) sat unguarded. A read-only directory or a
    full disk there would raise straight out of omic_analysis with no DE
    output at all -- the diagnostics machinery, meant only to annotate the
    DE table, taking the whole analysis down with it. The cohort validity
    gate must WARN and NEVER withhold.

    Forces the write to fail deterministically -- by pre-occupying its exact
    path with a directory, which makes open(path, "w") raise regardless of
    filesystem permissions or uid (no chmod/root-bypass concerns) -- and
    confirms omic_analysis still completes and the real DE table still gets
    written."""
    from omic_analysis_components import omic_analysis
    monkeypatch.setattr("omic_analysis_components.enrichr_analysis", lambda *a, **k: {})

    rng = np.random.default_rng(3)
    n_genes, n = 30, 5
    gene_names = [f"GENE{i}" for i in range(n_genes)]
    data_dict = {
        "normal_omic_feature": rng.poisson(5, size=(n, n_genes)).astype(float),
        "disease_omic_feature": rng.poisson(5, size=(n, n_genes)).astype(float),
        "omic_label": np.array([0] * n + [1] * n),
    }
    for key in ("normal_omic_feature", "disease_omic_feature"):
        matrix = data_dict[key]
        data_dict[key] = matrix * (10000 / matrix.sum(axis=1, keepdims=True))

    conflict_path = os.path.join(
        str(tmp_path), "differential_expression", "COHORT_DIAGNOSTICS.txt"
    )
    os.makedirs(conflict_path, exist_ok=True)  # guarantees open(path, "w") raises

    result = omic_analysis(
        "test_contrast",
        data_dict,
        enable_plotting=False,
        session_dir=str(tmp_path),
        gene_names=gene_names,
        diagnostics_text="COHORT DIAGNOSTICS: UNRELIABLE\n  contrast: normal (n=5) vs disease (n=5)",
    )

    assert isinstance(result, dict)
    de_dir = result["differential_expression_dir"]
    de_table = os.path.join(de_dir, "unpaired_differential_expression_results.csv")
    assert os.path.exists(de_table), "DE table must exist even though the diagnostics write failed"
    reloaded = pd.read_csv(de_table, comment="#")
    assert len(reloaded) == n_genes


def test_cohort_diagnostics_never_reach_agents_or_the_report():
    """Cohort diagnostics stay in the session files (cohort_diagnostics.json,
    COHORT_DIAGNOSTICS.txt). omic_analysis_tool strips them from the result it
    returns, so no LLM (omic agent, downstream agents, reporter) sees them, and
    no other part of the agent (hand-off, reporter prompt, appendix) reads them.

    Reads agent/langgraph_agent.py's source text directly instead of
    importing the module, since the module has heavy side-effecting imports
    (langgraph/langchain, API clients) unrelated to this check.
    """
    import ast

    agent_path = os.path.join(REPO_ROOT, "agent", "langgraph_agent.py")
    with open(agent_path) as handle:
        source = handle.read()
    tree = ast.parse(source)
    tool_fn = next(node for node in ast.walk(tree)
                   if isinstance(node, ast.FunctionDef) and node.name == "omic_analysis_tool")
    tool_source = ast.get_source_segment(source, tool_fn)
    assert '"cohort_diagnostics"' in tool_source and '"cohort_verdict"' in tool_source
    assert ".pop(" in tool_source, "omic_analysis_tool must strip the diagnostics from its result"

    rest = source.replace(tool_source, "")
    # The agent's prompts (hand-off, reporter prompt) live in agent/prompt.py
    with open(os.path.join(REPO_ROOT, "agent", "prompt.py")) as handle:
        rest += handle.read()
    for term in ("cohort_diagnostics", "cohort_verdict", "failed_checks", "caution_checks",
                 "Cohort Diagnostics"):
        assert term not in rest, f"{term!r} is still read outside omic_analysis_tool"


@requires_fixture
def test_top_genes_are_reported_as_symbols(cohort):
    """A bare integer index is not an interpretable result."""
    from omic_fetch_analysis_workflow import compute_top_genes, normalize_cp10k

    X, _, _ = cohort
    names = list(X.columns)
    idx, _values = compute_top_genes(normalize_cp10k(X).values, 20)
    symbols = [names[i] for i in idx]
    assert len(symbols) == 20
    assert all(isinstance(s, str) and s for s in symbols)
    # MALAT1 dominates both cohorts on this data.
    assert "MALAT1" in symbols


def test_suspension_type_is_an_optional_parameter():
    """Default None must preserve current fetch behaviour exactly."""
    import inspect
    from omic_fetch_analysis_workflow import (
        omic_fetch_analysis_workflow,
        omic_fetch_with_new_loader,
    )

    outer = inspect.signature(omic_fetch_analysis_workflow).parameters
    inner = inspect.signature(omic_fetch_with_new_loader).parameters
    assert "suspension_type" in outer
    assert outer["suspension_type"].default is None
    assert "suspension_type" in inner
    assert inner["suspension_type"].default is None


def test_num_features_reports_true_feature_width():
    """Regression guard: num_features must reflect the true feature count
    (41149 on the breast_cancer fixture), not len(top_gene_indices) (the
    fixed TOP_K_GENES=20 top-gene count).

    Fix 4 moved the X.shape[1] read into an `n_features` capture ahead of
    `del X` (see test_capture_feature_width_before_deleting_x for the
    executing version of that guard), so the return dict no longer reads
    X.shape[1] inline. This test checks the wiring instead: the dict's
    num_features entry must be that captured variable, not a fresh
    recomputation and not top_gene_indices -- and that variable must itself
    trace back to X.shape[1]."""
    import ast
    import inspect
    from omic_fetch_analysis_workflow import omic_fetch_analysis_workflow

    source = inspect.getsource(omic_fetch_analysis_workflow)
    tree = ast.parse(source)
    success_dicts = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Dict)
        and any(
            isinstance(k, ast.Constant) and k.value == "comparison_name"
            for k in node.value.keys
        )
    ]
    assert len(success_dicts) == 1, "expected exactly one success return dict"
    d = success_dicts[0]
    value_node = next(
        v for k, v in zip(d.keys, d.values)
        if isinstance(k, ast.Constant) and k.value == "num_features"
    )
    value_source = ast.get_source_segment(source, value_node)
    assert value_source is not None
    assert "top_gene_indices" not in value_source, (
        f"num_features must not be derived from top_gene_indices: {value_source!r}"
    )
    assert isinstance(value_node, ast.Name), (
        f"num_features should reference a variable captured earlier in the "
        f"function, not recompute inline: {value_source!r}"
    )
    feature_var = value_node.id

    assign_node = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == feature_var
    )
    assign_source = ast.get_source_segment(source, assign_node)
    assert "X.shape[1]" in assign_source, (
        f"{feature_var} must be computed from X.shape[1]: {assign_source!r}"
    )


def test_capture_feature_width_before_deleting_x():
    """Fix 4 (strictly-better fix for Task 9's UnboundLocalError): `del X`
    must not run until AFTER the feature width has been captured. Python
    makes a name local-but-unbound for a function's ENTIRE frame once any
    `del X` appears anywhere in it, so deleting X before capturing
    X.shape[1] raised UnboundLocalError on every cohort that reached the
    return statement -- AFTER DE had already succeeded, so the outer
    --run-tests except-Exception loop silently overwrote a good result with
    success=False, samples=0 (Task 9's real finding; see progress.md).

    Rather than statically checking the AST shape, this extracts the actual
    capture-then-delete statements from the live function source (not a
    hand-copied duplicate) and executes them. A future edit that puts `del
    X` back before the capture -- or otherwise reorders the two -- makes
    this test raise for real (a NameError, the module-level analogue of the
    UnboundLocalError Task 9 hit inside the real function frame), the same
    way the live run broke, rather than only tripping a shape check."""
    import ast
    import inspect
    import textwrap

    from omic_fetch_analysis_workflow import omic_fetch_analysis_workflow

    source = inspect.getsource(omic_fetch_analysis_workflow)
    tree = ast.parse(source)
    func_node = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "omic_fetch_analysis_workflow"
    )
    assign_node = next(
        node for node in ast.walk(func_node)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "n_features"
    )
    del_node = next(
        node for node in ast.walk(func_node)
        if isinstance(node, ast.Delete)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "X"
    )
    assert assign_node.lineno < del_node.lineno, (
        "n_features must be captured BEFORE `del X`, or the capture reads "
        "an already-deleted X"
    )

    lines = source.splitlines()
    snippet = textwrap.dedent(
        "\n".join(lines[assign_node.lineno - 1: del_node.end_lineno])
    )

    # Real X: capture must equal the true feature width, and X must end up
    # deleted -- the eager-free intent (freeing a ~658MB object right after
    # its last use, matching this function's own del-after-last-use pattern)
    # must survive alongside the bugfix.
    ns = {"X": np.zeros((5, 41149))}
    exec(compile(snippet, "<fix4-capture-then-delete>", "exec"), ns)
    assert ns["n_features"] == 41149
    assert "X" not in ns, "X must be deleted immediately after the capture"

    # X is None: an earlier guard in the function already returns before this
    # point whenever X is None, but the ternary's None-handling branch and
    # the unconditional `del X` after it must still hold up on their own.
    ns_none = {"X": None}
    exec(compile(snippet, "<fix4-capture-then-delete>", "exec"), ns_none)
    assert ns_none["n_features"] == 0
    assert "X" not in ns_none


def test_suspension_type_alone_does_not_satisfy_conditions_guard():
    """suspension_type is a co-constraint on an existing query, not a
    standalone filter -- unlike organ/disease/cell_type/tissue/gender, it does
    not pin down a biological subset by itself. Setting it alone (with no
    other extracted entity) must not satisfy the `if not conditions` guard,
    or a caller would silently fetch the entire metadata table restricted
    only by protocol for both arms of the DE comparison."""
    import ast
    import inspect
    from omic_fetch_analysis_workflow import omic_fetch_with_new_loader

    source = inspect.getsource(omic_fetch_with_new_loader)
    tree = ast.parse(source)

    def assigns_suspension_type_key(node):
        return any(
            isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Subscript)
            and isinstance(n.targets[0].value, ast.Name)
            and n.targets[0].value.id == "conditions"
            and isinstance(n.targets[0].slice, ast.Constant)
            and n.targets[0].slice.value == "suspension_type"
            for n in ast.walk(node)
        )

    guard_ifs = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.If) and assigns_suspension_type_key(node)
    ]
    assert len(guard_ifs) == 1, "expected exactly one suspension_type assignment guard"
    test_node = guard_ifs[0].test
    test_source = ast.get_source_segment(source, test_node)
    assert isinstance(test_node, ast.BoolOp) and isinstance(test_node.op, ast.And), (
        f"suspension_type guard must be a boolean AND, got: {test_source!r}"
    )
    operand_names = {n.id for n in test_node.values if isinstance(n, ast.Name)}
    assert "suspension_type" in operand_names, (
        f"guard must test suspension_type: {test_source!r}"
    )
    assert "conditions" in operand_names, (
        f"guard must also require a non-empty conditions dict: {test_source!r}"
    )
