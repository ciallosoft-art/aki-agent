"""MCP stdio server, pi runtime arguments, and (if Node/pi are installed) a real pi end-to-end run."""
import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from aki_agent import pi_runtime as R
from conftest import DATA, ROOT, node_and_pi_available


def test_mcp_server_over_stdio(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    (tmp_path / "uploads").mkdir()
    shutil.copy(DATA, tmp_path / "uploads" / "aki.xlsx")

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "aki_agent.mcp_server", "--workspace",
                                                                     str(tmp_path)], cwd=str(ROOT))
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                ok = await s.call_tool("preview_table", {"data_path": "uploads/aki.xlsx", "n_preview": 1})
                bad = await s.call_tool("preview_table", {"data_path": "../outside.csv"})
                return names, ok, bad

    names, ok, bad = asyncio.run(go())
    assert len(names) == 21 and "train_model" in names
    assert not ok.isError and json.loads(ok.content[0].text)["n_rows"] == 256
    assert bad.isError and "not allowed" in bad.content[0].text


def test_session_args_lock_down_pi(tmp_path, monkeypatch):
    monkeypatch.setenv("AKI_AGENT_HOME", str(tmp_path / "home"))
    home = R.ensure_agent_home()
    args = R.session_args(tmp_path, model="p/m", session_dir=tmp_path / "s")
    joined = " ".join(args)
    assert "--tools mcp__aki__*" in joined                     # only our MCP tools are declared
    assert "--no-approve" in args and "--no-context-files" in args
    assert "--no-extensions --extension builtin:mcp" in joined
    assert "--no-skills" in args and "--no-prompt-templates" in args
    settings = json.loads((home / "settings.json").read_text(encoding="utf-8"))
    assert settings["defaultTools"] == [] and settings["enableAnalytics"] is False
    mcp = json.loads((home / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]["aki"]
    assert mcp["exposure"] == "direct" and mcp["cwd"] == "." and mcp["args"] == ["-m", "aki_agent.mcp_server"]
    assert {p.name for p in (home / "skills").iterdir()} == {"aki-workflow", "data-exploration", "shap-interpretation-viz"}


def test_user_model_choice_survives_refresh(tmp_path, monkeypatch):
    monkeypatch.setenv("AKI_AGENT_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(R, "available_models", lambda home=None: {("openai-codex", "gpt-x")})
    with pytest.raises(ValueError, match="not available"):
        R.set_default_model("openai-codex/<模型ID>")          # placeholders / unknown models are rejected
    R.set_default_model("openai-codex/gpt-x:high")
    R.ensure_agent_home()
    s = R.read_settings()
    assert (s["defaultProvider"], s["defaultModel"], s["defaultThinkingLevel"]) == ("openai-codex", "gpt-x", "high")
    assert s["defaultTools"] == []


@pytest.mark.skipif(not node_and_pi_available(), reason="Node >= 22.19 and `npm ci` (pi runtime) required")
def test_real_pi_end_to_end_with_fake_llm(tmp_path, monkeypatch):
    """aki -p -> real pi -> scripted LLM -> MCP tools -> answer; the model sees only mcp__aki__* tools."""
    import fake_llm
    srv, port = fake_llm.start()
    try:
        home = tmp_path / "home"
        monkeypatch.setenv("AKI_AGENT_HOME", str(home))
        log = tmp_path / "llm.jsonl"
        monkeypatch.setenv("FAKE_LLM_LOG", str(log))
        R.ensure_agent_home()
        (home / "models.json").write_text(json.dumps(fake_llm.models_json(port)), encoding="utf-8")
        ws = tmp_path / "ws"
        (ws / "uploads").mkdir(parents=True)
        shutil.copy(DATA, ws / "uploads" / "aki.xlsx")
        out = subprocess.run([sys.executable, "-m", "aki_agent.cli", "-w", str(ws), "-m", "fake/fake-model",
                              "-p", "看看数据"], capture_output=True, text=True, encoding="utf-8", timeout=240,
                             stdin=subprocess.DEVNULL)
        assert out.returncode == 0, out.stderr[-2000:]
        assert fake_llm.DONE_MARK in out.stdout and "tools=2" in out.stdout
        first = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
        declared = {t["function"]["name"] for t in first["tools"]}
        assert declared and all(n.startswith("mcp__aki__") for n in declared) and len(declared) == 21
    finally:
        srv.shutdown()


def test_numeric_settings_tolerate_trailing_comments(monkeypatch):
    """systemd EnvironmentFile keeps '# ...' in values; that must not crash the server."""
    from aki_agent.config import env_int
    from aki_agent.web.rpc_bridge import PiManager
    monkeypatch.setenv("AKI_MAX_PI", "4                  # concurrent agent processes")
    monkeypatch.setenv("AKI_PI_IDLE_SECONDS", "900")
    assert env_int("AKI_MAX_PI", 3) == 3
    m = PiManager()
    assert m.max_active == 4 and m.idle_seconds == 900.0


def test_env_example_has_no_inline_comments():
    for line in (ROOT / "deploy" / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            assert "#" not in line, line


def test_pi_cli_found_next_to_virtualenv(tmp_path, monkeypatch):
    """README layout: repo at /opt/aki-agent with node_modules/ and .venv/; aki run from another directory."""
    repo = tmp_path / "opt-aki-agent"
    cli = repo / R.PI_CLI_REL
    cli.parent.mkdir(parents=True)
    cli.write_text("// pi")
    (repo / ".venv").mkdir()
    elsewhere = tmp_path / "home"
    elsewhere.mkdir()
    for var in ("AKI_PI_CLI", "AKI_HOME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(R, "PACKAGE_DIR", tmp_path / "site-packages" / "aki_agent")
    monkeypatch.setattr(sys, "prefix", str(repo / ".venv"))
    monkeypatch.chdir(elsewhere)
    assert R.find_pi_cli() == cli.resolve()


@pytest.mark.skipif(not node_and_pi_available(), reason="Node >= 22.19 and `npm ci` (pi runtime) required")
def test_real_pi_expands_command_sent_with_upload_note(tmp_path, monkeypatch):
    """Web path (PiSession -> pi --mode rpc): '/eda ...' as the first message after an upload must still
    reach the model as the expanded template, with the upload note included."""
    import fake_llm
    from aki_agent.web.app import with_upload_note
    from aki_agent.web.rpc_bridge import PiManager
    srv, port = fake_llm.start()
    try:
        home = tmp_path / "home"
        monkeypatch.setenv("AKI_AGENT_HOME", str(home))
        log = tmp_path / "llm.jsonl"
        monkeypatch.setenv("FAKE_LLM_LOG", str(log))
        R.ensure_agent_home()
        (home / "models.json").write_text(json.dumps(fake_llm.models_json(port)), encoding="utf-8")
        ws = tmp_path / "ws"
        (ws / "uploads").mkdir(parents=True)
        shutil.copy(DATA, ws / "uploads" / "aki.xlsx")

        async def go():
            mgr = PiManager(model="fake/fake-model")
            try:
                s = await mgr.ensure_started("s1", ws)
                q = s.subscribe()
                await s.prompt("/eda aki.xlsx y", with_upload_note("/eda aki.xlsx y", ["uploads/aki.xlsx"]))
                while (await asyncio.wait_for(q.get(), timeout=180)).get("kind") != "idle":
                    pass
            finally:
                await mgr.shutdown()

        asyncio.run(go())
        first = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
        content = [m for m in first["messages"] if m.get("role") == "user"][-1]["content"]
        text = content if isinstance(content, str) else "".join(p.get("text", "") for p in content)
        assert "探索性数据分析" in text and "/eda" not in text      # template expanded
        assert "用户已上传以下文件：uploads/aki.xlsx" in text         # and the model still learns about the upload
    finally:
        srv.shutdown()


def test_serve_limits_graceful_shutdown(tmp_path, monkeypatch):
    """Open SSE streams never end on their own: without a limit a restart hangs until systemd kills it (90 s)."""
    import uvicorn
    from aki_agent import cli
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: seen.update(kw))
    monkeypatch.setenv("AKI_AGENT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AKI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("AKI_HOST", raising=False)
    assert cli.main(["serve", "--data-dir", str(tmp_path / "data")]) == 0
    assert 0 < seen["timeout_graceful_shutdown"] <= 10
