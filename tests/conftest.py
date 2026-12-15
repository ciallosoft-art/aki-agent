import json
import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
DATA = TESTS / "data" / "aki.xlsx"
sys.path.insert(0, str(TESTS))


@pytest.fixture
def workspace(tmp_path):
    """A workspace with aki.xlsx uploaded, registered as the tools' workspace."""
    from aki_agent.tools import registry
    ws = tmp_path / "ws"
    (ws / "uploads").mkdir(parents=True)
    shutil.copy(DATA, ws / "uploads" / "aki.xlsx")
    registry.set_workspace(ws)
    return ws


@pytest.fixture
def tools(workspace):
    from aki_agent.tools import registry
    return {t.name: t.fn for t in registry.TOOLS}


@pytest.fixture
def fake_pi_env(tmp_path, monkeypatch):
    """Route all pi invocations to tests/fake_pi.py and isolate the agent dir."""
    monkeypatch.setenv("AKI_PI_COMMAND", json.dumps([sys.executable, str(TESTS / "fake_pi.py")]))
    monkeypatch.setenv("AKI_AGENT_HOME", str(tmp_path / "agent_home"))
    return tmp_path


def node_and_pi_available() -> bool:
    from aki_agent import pi_runtime as R
    if os.environ.get("AKI_PI_COMMAND"):
        return False
    try:
        R.find_pi_cli()
        return R.node_version(R.find_node()) >= R.MIN_NODE
    except Exception:
        return False
