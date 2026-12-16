"""Locate Node/pi and build locked-down pi command lines (cf. feynman src/pi/runtime.ts).

pi owns everything LLM-related: provider login (incl. ChatGPT/Codex subscription OAuth),
model selection, the agent loop, the terminal UI and the JSONL RPC protocol. aki only:
* keeps a separate agent directory (default ~/.aki-agent/agent) so the user's own pi setup is
  untouched — auth.json, settings.json, mcp.json, skills/ and prompts/ live there;
* refreshes our system prompt, skills, prompt templates and the MCP server entry on every launch;
* restricts the model to our MCP tools: no read/bash/edit/write, no other extensions, no
  project-local config or context files from the (possibly user-uploaded) workspace.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULTS_DIR = PACKAGE_DIR / "agent_home"
PI_CLI_REL = Path("node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js")
MIN_NODE = (22, 19, 0)
MCP_SERVER = "aki"
TOOL_ALLOWLIST = f"mcp__{MCP_SERVER}__*"
DEFAULT_PROVIDER = "openai-codex"
ENFORCED_SETTINGS = {"defaultTools": [], "enableAnalytics": False}


class RuntimeNotFound(RuntimeError):
    pass


# ----------------------------------------------------------------------------- locations

def agent_home() -> Path:
    return Path(os.environ.get("AKI_AGENT_HOME") or (Path.home() / ".aki-agent" / "agent")).expanduser()


def find_node() -> str:
    node = os.environ.get("AKI_NODE") or shutil.which("node")
    if not node:
        raise RuntimeNotFound("Node.js not found. Install Node >= 22.19 or set AKI_NODE=/path/to/node")
    return node


def node_version(node: str) -> tuple[int, int, int]:
    out = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=20).stdout.strip()
    m = re.match(r"v?(\d+)\.(\d+)\.(\d+)", out)
    if not m:
        raise RuntimeNotFound(f"cannot parse node version: {out!r}")
    return tuple(int(x) for x in m.groups())


def find_pi_cli() -> Path:
    """Locate pi's cli.js. Order: $AKI_PI_CLI, $AKI_HOME, the source checkout (editable install),
    the directory containing the virtualenv (README layout: /opt/aki-agent/.venv -> /opt/aki-agent),
    then the current directory."""
    candidates = []
    if os.environ.get("AKI_PI_CLI"):
        candidates.append(Path(os.environ["AKI_PI_CLI"]))
    if os.environ.get("AKI_HOME"):
        candidates.append(Path(os.environ["AKI_HOME"]) / PI_CLI_REL)
    candidates += [PACKAGE_DIR.parent / PI_CLI_REL, Path(sys.prefix).parent / PI_CLI_REL, Path.cwd() / PI_CLI_REL]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise RuntimeNotFound("pi runtime not found. Run `npm ci` in the aki-agent repository (installs "
                          "@earendil-works/pi-coding-agent) or set AKI_PI_CLI=/path/to/pi/dist/bundle/cli.js")


def pi_base_command() -> list[str]:
    """[node, cli.js] — or AKI_PI_COMMAND (JSON list or shell string), used by tests to inject a fake pi."""
    override = os.environ.get("AKI_PI_COMMAND")
    if override:
        return json.loads(override) if override.lstrip().startswith("[") else shlex.split(override)
    return [find_node(), str(find_pi_cli())]


# ----------------------------------------------------------------------------- agent dir

def mcp_config(python: str | None = None) -> dict:
    return {"mcpServers": {MCP_SERVER: {
        "command": python or sys.executable,
        "args": ["-m", "aki_agent.mcp_server"],
        "cwd": ".",
        "env": {"AKI_WORKSPACE": "${AKI_WORKSPACE}", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
        "exposure": "direct",
        "timeout": 600,
        "description": "AKI tabular-data analysis tools: file listing, EDA plots/tests, train_model, SHAP plots",
    }}}


def ensure_agent_home(home: Path | None = None) -> Path:
    """Create/refresh the agent dir. User choices (model, provider, auth) are preserved."""
    home = Path(home or agent_home())
    home.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(home, 0o700)
    except OSError:
        pass
    shutil.copyfile(DEFAULTS_DIR / "SYSTEM.md", home / "SYSTEM.md")
    for sub in ("skills", "prompts"):
        if (home / sub).exists():
            shutil.rmtree(home / sub)
        shutil.copytree(DEFAULTS_DIR / sub, home / sub)
    settings_path = home / "settings.json"
    settings = json.loads((DEFAULTS_DIR / "settings.json").read_text(encoding="utf-8"))
    if settings_path.exists():
        try:
            settings.update(json.loads(settings_path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            pass
    settings.update(ENFORCED_SETTINGS)
    settings_path.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    (home / "mcp.json").write_text(json.dumps(mcp_config(), ensure_ascii=False, indent=2), encoding="utf-8")
    return home


def read_settings(home: Path | None = None) -> dict:
    p = Path(home or agent_home()) / "settings.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def available_models(home: Path | None = None) -> set[tuple[str, str]]:
    """(provider, model) pairs usable with the stored credentials (`pi --list-models`)."""
    out = subprocess.run(admin_command("--list-models", home=home), capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=120)
    pairs = set()
    for line in out.stdout.splitlines()[1:]:
        cols = line.split()
        if len(cols) >= 2:
            pairs.add((cols[0], cols[1]))
    return pairs


def set_default_model(spec: str, home: Path | None = None) -> dict:
    """spec = 'provider/model[:thinking]'"""
    if "/" not in spec:
        raise ValueError("use provider/model, e.g. openai-codex/gpt-5.1-codex")
    provider, model = spec.split("/", 1)
    thinking = None
    if ":" in model:
        model, thinking = model.rsplit(":", 1)
    home = ensure_agent_home(home)
    available = available_models(home)
    if (provider, model) not in available:
        choices = ", ".join(f"{p}/{m}" for p, m in sorted(available)) or "none — run `aki login` first"
        raise ValueError(f"model {provider}/{model} is not available with your credentials. Available: {choices}")
    settings = read_settings(home)
    settings.update({"defaultProvider": provider, "defaultModel": model})
    if thinking:
        settings["defaultThinkingLevel"] = thinking
    (home / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding="utf-8")
    return settings


# ----------------------------------------------------------------------------- commands

def session_args(workspace: Path, *, model: str | None = None, session_dir: Path | None = None,
                 home: Path | None = None) -> list[str]:
    home = Path(home or agent_home())
    args = [
        "--agent-dir", str(home),
        "--system-prompt", str(home / "SYSTEM.md"),
        "--tools", TOOL_ALLOWLIST,
        "--no-approve", "--no-context-files",
        "--no-extensions", "--extension", "builtin:mcp",
        "--no-skills", "--skill", str(home / "skills"),
        "--no-prompt-templates", "--prompt-template", str(home / "prompts"),
    ]
    if session_dir:
        args += ["--session-dir", str(session_dir)]
    if model:
        args += ["--model", model]
    return args


def pi_env(workspace: Path, home: Path | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update({"AKI_WORKSPACE": str(Path(workspace).resolve()),
                "PI_CODING_AGENT_DIR": str(Path(home or agent_home())),
                "PI_SKIP_VERSION_CHECK": "1"})
    return env


def session_command(workspace: Path, mode: str | None = None, **kw) -> list[str]:
    cmd = pi_base_command() + session_args(Path(workspace), **kw)
    if mode:
        cmd += ["--mode", mode]
    return cmd


def admin_command(*args: str, home: Path | None = None) -> list[str]:
    """pi subcommands (auth, mcp, --list-models) against the aki agent dir."""
    return pi_base_command() + ["--agent-dir", str(Path(home or agent_home())), *args]
