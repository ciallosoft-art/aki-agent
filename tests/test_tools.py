"""Tool layer: workspace sandbox, the 18 migrated 作业2 tools, train_model, trusted-model loading."""
import json
import os
from pathlib import Path

import joblib
import pytest

from aki_agent.tools import modeling, registry
from aki_agent.tools.workspace import Workspace, WorkspaceError, sanitize_name

EXPECTED_TOOLS = {
    "list_files", "read_text", "profile_types", "preview_table", "viz_balance_ratio", "viz_feature_importance",
    "viz_feature_importance_subtasks", "viz_correlation", "viz_distribution_grid", "viz_grouped_box",
    "viz_regression_scatter", "viz_normality_tests", "viz_group_difference_tests", "missingness_matrix",
    "littles_mcar", "train_model", "viz_shap_bar", "viz_shap_beeswarm", "viz_shap_heatmap", "viz_shap_waterfall",
    "viz_shap_dependence",
}


def test_tool_catalogue_is_complete():
    names = [t.name for t in registry.TOOLS]
    assert len(names) == len(set(names)) == 21
    assert set(names) == EXPECTED_TOOLS
    assert all(t.description for t in registry.TOOLS)


# ------------------------------------------------------------------ sandbox
@pytest.mark.parametrize("bad", ["/etc/passwd", "C:/Windows/win.ini", "C:\\Windows\\win.ini", "../x.csv",
                                 "uploads/../../x.csv", "uploads/../..", "\\\\server\\share\\x.csv", ""])
def test_workspace_rejects_escapes(tmp_path, bad):
    ws = Workspace(tmp_path / "ws")
    with pytest.raises(WorkspaceError):
        ws.resolve(bad)


def test_workspace_rejects_symlink_escape(tmp_path):
    ws = Workspace(tmp_path / "ws")
    outside = tmp_path / "secret.csv"
    outside.write_text("a\n1\n")
    link = ws.root / "uploads" / "link.csv"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted on this system")
    with pytest.raises(WorkspaceError):
        ws.resolve("uploads/link.csv")
    assert "uploads/link.csv" not in [f["path"] for f in ws.list_files()]


def test_sanitize_name():
    assert sanitize_name("../../etc/passwd") == "etc_passwd"
    assert sanitize_name("相关性 图/1") == "相关性_图_1"
    assert sanitize_name("") == "result"


def test_list_files_hides_dotfiles(workspace):
    (workspace / ".pi-sessions").mkdir()
    (workspace / ".pi-sessions" / "s.jsonl").write_text("{}")
    (workspace / ".meta.json").write_text("{}")
    files = [f["path"] for f in registry.list_files()["files"]]
    assert files == ["uploads/aki.xlsx"]


# --------------------------------------------------------------- EDA tools
def _assert_outputs(result, workspace, tool):
    paths = [v for k, v in result.items() if k in ("figure", "table", "pdf", "svg")]
    assert paths, result
    for p in paths:
        assert not Path(p).is_absolute() and p.startswith(f"outputs/{tool}/"), p
        assert (workspace / p).is_file(), p


def test_eda_tools_write_into_outputs(tools, workspace):
    X = "uploads/aki.xlsx"
    cases = {
        "viz_balance_ratio": dict(target_path=X, y_col="y"),
        "viz_feature_importance": dict(X_path=X, y_col="y", top_n=5),
        "viz_correlation": dict(X_path=X, features="X_27,X_28,X_29"),
        "viz_distribution_grid": dict(X_path=X, features="X_27,X_28", max_features=2),
        "viz_grouped_box": dict(X_path=X, y_col="y", top_n=3),
        "viz_regression_scatter": dict(X_path=X, y_col="X_28", features="X_27,X_29", top_n=2),
        "viz_normality_tests": dict(X_path=X, features="X_27,X_28"),
        "viz_group_difference_tests": dict(X_path=X, y_col="y", features="X_27,X_9"),
    }
    for name, kw in cases.items():
        _assert_outputs(tools[name](**kw), workspace, name)


def test_profile_preview_missingness(tools, workspace):
    p = tools["preview_table"](data_path="uploads/aki.xlsx", n_preview=2)
    assert p["n_rows"] == 256 and p["n_cols"] == 47 and len(p["preview"]) == 2
    prof = tools["profile_types"](data_path="uploads/aki.xlsx", plot=True)
    assert len(prof["summary"]["columns_numeric"]) == 47
    m = tools["missingness_matrix"](data_path="uploads/aki.xlsx")
    assert m["summary"]["total_missing"] == 0
    assert tools["littles_mcar"](data_path="uploads/aki.xlsx")["tested"] is False
    json.dumps([p, prof, m])  # JSON-serialisable


def test_target_in_separate_file(tools, workspace):
    import pandas as pd
    df = pd.read_excel(workspace / "uploads" / "aki.xlsx")
    df.drop(columns=["y"]).to_csv(workspace / "uploads" / "X.csv", index=False)
    df[["y"]].to_csv(workspace / "uploads" / "y.csv", index=False)
    r = tools["viz_feature_importance"](X_path="uploads/X.csv", y_path="uploads/y.csv", top_n=3, name="sep")
    assert r["figure"] == "outputs/viz_feature_importance/sep.png"


def test_non_numeric_features_rejected(tools, workspace):
    import pandas as pd
    pd.DataFrame({"id": ["a", "b", "c", "d"], "x": [1, 2, 3, 4], "y": [0, 1, 0, 1]}).to_csv(
        workspace / "uploads" / "t.csv", index=False)
    with pytest.raises(ValueError, match="NUMERIC"):
        tools["viz_correlation"](X_path="uploads/t.csv")
    tools["viz_correlation"](X_path="uploads/t.csv", features="x,y")  # explicit numeric selection works


def test_read_text_limits(tools, workspace):
    (workspace / "uploads" / "n.md").write_text("# hi\n" * 100, encoding="utf-8")
    r = tools["read_text"](path="uploads/n.md", max_chars=10)
    assert r["truncated"] and len(r["text"]) == 10
    with pytest.raises(ValueError):
        tools["read_text"](path="uploads/aki.xlsx")


# ---------------------------------------------------------- model + SHAP
def test_train_model_and_shap(tools, workspace):
    meta = tools["train_model"](data_path="uploads/aki.xlsx", target="y", model="gbdt", name="m1")
    assert meta["name"] == "m1" and meta["n_rows"] == 256 and len(meta["features"]) == 46
    cv = meta["cv_metrics_out_of_fold"]
    assert 0.5 < cv["auroc"] <= 1 and 0 <= cv["brier"] <= 0.25
    cm = cv["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == 256
    assert (workspace / meta["model_file"]).is_file() and (workspace / meta["oof_predictions"]).is_file()
    for name, kw in {"viz_shap_bar": {}, "viz_shap_beeswarm": {}, "viz_shap_heatmap": {"max_samples": 60},
                     "viz_shap_waterfall": {"sample_index": 2}, "viz_shap_dependence": {"feature": "X_39"}}.items():
        r = tools[name](model="m1", **kw)
        assert r["figures"] and all((workspace / f).is_file() for f in r["figures"]), name
    assert tools["viz_shap_bar"](model="m1", cluster=True, name="clustered")["figures"]  # original 作业2 style
    lin = tools["train_model"](data_path="uploads/aki.xlsx", target="y", model="linear", name="m2", cv_folds=3)
    assert tools["viz_shap_beeswarm"](model=lin["name"], name="lin")["figures"]


def test_regression_model(tools, workspace):
    meta = tools["train_model"](data_path="uploads/aki.xlsx", target="X_28", features="X_27,X_29,X_30",
                                model="rf", task_type="regression", name="reg")
    assert {"r2", "mae", "rmse"} <= set(meta["cv_metrics_out_of_fold"])
    assert tools["viz_shap_bar"](model="reg")["figures"]


def test_untrusted_models_are_never_loaded(tools, workspace):
    ws = registry.ws()
    # 1) a file dropped into models/ but not registered
    joblib.dump({"not": "a model"}, workspace / "models" / "evil.joblib")
    with pytest.raises(WorkspaceError, match="not trained in this workspace"):
        modeling.load_trusted_model(ws, "evil")
    # 2) a registered model whose bytes were replaced afterwards
    tools["train_model"](data_path="uploads/aki.xlsx", target="y", name="good", cv_folds=3)
    joblib.dump({"tampered": True}, workspace / "models" / "good.joblib")
    with pytest.raises(WorkspaceError, match="modified"):
        tools["viz_shap_bar"](model="good")
    # 3) path-like model names
    with pytest.raises(WorkspaceError):
        modeling.load_trusted_model(ws, "../good")
