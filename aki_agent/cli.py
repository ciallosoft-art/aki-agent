"""`aki` command-line entry point (thin wrapper over pi, cf. feynman's CLI).

    aki [-w DIR] [-m PROVIDER/MODEL] [-c] [MESSAGE...]   interactive terminal agent (pi TUI)
    aki -p "PROMPT" [-w DIR]                              one-shot: print the answer and exit
    aki login [PROVIDER] [--no-browser] [--api-key]       sign in (default: openai-codex = ChatGPT/Codex plan)
    aki logout [PROVIDER]
    aki model list [SEARCH] | aki model set PROVIDER/MODEL[:THINKING] | aki model show
    aki setup                                             create/refresh ~/.aki-agent/agent
    aki doctor                                            check Node, pi, Python deps, login, MCP tools
    aki serve [--host H] [--port P] [--data-dir DIR]      start the web UI (needs AKI_WEB_TOKEN)
    aki mcp [--workspace DIR]                             run the analysis tools as an MCP stdio server
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from . import __version__
from . import pi_runtime as R
from .config import env_int

SUBCOMMANDS = {"login", "logout", "model", "setup", "doctor", "serve", "mcp"}


def _run(cmd: list[str], **kw) -> int:
    try:
        return subprocess.call(cmd, **kw)
    except KeyboardInterrupt:
        return 130


# ----------------------------------------------------------------------------- chat

def cmd_chat(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="aki", description="AKI analysis agent (pi runtime). "
                                 "Subcommands: " + ", ".join(sorted(SUBCOMMANDS)))
    ap.add_argument("-w", "--workspace", default=".", help="workspace directory (default: current directory)")
    ap.add_argument("-m", "--model", help="provider/model[:thinking], e.g. openai-codex/gpt-5.1-codex")
    ap.add_argument("-c", "--continue", dest="cont", action="store_true", help="continue the last session")
    ap.add_argument("-p", "--print", dest="prompt", help="one-shot prompt: print the answer and exit")
    ap.add_argument("--version", action="version", version=f"aki-agent {__version__}")
    ap.add_argument("messages", nargs="*", help="initial message(s) for the interactive session")
    a = ap.parse_args(argv)
    ws = Path(a.workspace).resolve()
    if not ws.is_dir():
        print(f"workspace not found: {ws}", file=sys.stderr)
        return 2
    from .tools.workspace import Workspace
    Workspace(ws)  # creates uploads/ outputs/ models/
    R.ensure_agent_home()
    cmd = R.session_command(ws, model=a.model, session_dir=ws / ".aki-sessions")
    if a.cont:
        cmd.append("--continue")
    if a.prompt:
        cmd += ["-p", "--", a.prompt]
    elif a.messages:
        cmd += ["--", *a.messages]
    return _run(cmd, cwd=ws, env=R.pi_env(ws))


# ----------------------------------------------------------------------------- auth / model

def cmd_login(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="aki login", description="Sign in to an LLM provider (stored in the aki agent dir).")
    ap.add_argument("provider", nargs="?", default=R.DEFAULT_PROVIDER,
                    help="openai-codex (ChatGPT/Codex plan, default), openai, anthropic, deepseek, ...")
    ap.add_argument("--no-browser", action="store_true", help="device code / paste the redirect URL (servers, SSH)")
    ap.add_argument("--api-key", action="store_true", help="save an API key instead of signing in with an account")
    a = ap.parse_args(argv)
    R.ensure_agent_home()
    args = ["auth", "login", a.provider]
    if a.api_key:
        args.append("--api-key")
    if a.no_browser:
        args.append("--no-browser")
    rc = _run(R.admin_command(*args))
    if rc == 0 and not R.read_settings().get("defaultProvider"):
        print(f"\nTip: choose a default model with `aki model list` and `aki model set {a.provider}/<model>`.")
    return rc


def cmd_logout(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="aki logout")
    ap.add_argument("provider", nargs="?", default=R.DEFAULT_PROVIDER)
    a = ap.parse_args(argv)
    return _run(R.admin_command("auth", "logout", a.provider))


def cmd_model(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="aki model")
    sub = ap.add_subparsers(dest="action", required=True)
    ls = sub.add_parser("list", help="list models available with your credentials")
    ls.add_argument("search", nargs="?", default="")
    st = sub.add_parser("set", help="set the default model: provider/model[:thinking]")
    st.add_argument("spec")
    sub.add_parser("show", help="show the configured default model")
    a = ap.parse_args(argv)
    R.ensure_agent_home()
    if a.action == "list":
        return _run(R.admin_command("--list-models", *([a.search] if a.search else [])))
    if a.action == "set":
        try:
            s = R.set_default_model(a.spec)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(f"default model: {s['defaultProvider']}/{s['defaultModel']} (thinking: {s.get('defaultThinkingLevel')})")
        return 0
    s = R.read_settings()
    print(json.dumps({k: s.get(k) for k in ("defaultProvider", "defaultModel", "defaultThinkingLevel")}, indent=2))
    return 0


# ----------------------------------------------------------------------------- setup / doctor

def cmd_setup(argv: list[str]) -> int:
    home = R.ensure_agent_home()
    print(f"agent dir ready: {home}")
    print("next: `aki login` (ChatGPT/Codex plan) or `aki login <provider> --api-key`, then `aki` or `aki serve`.")
    return 0


def doctor_report() -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []
    py_ok = sys.version_info >= (3, 11)
    checks.append(("python", py_ok, sys.version.split()[0] + ("" if py_ok else " (need >= 3.11)")))
    for mod in ("pandas", "sklearn", "shap", "matplotlib", "mcp", "fastapi", "uvicorn"):
        try:
            m = importlib.import_module(mod)
            checks.append((f"python:{mod}", True, getattr(m, "__version__", "ok")))
        except Exception as e:  # noqa: BLE001
            checks.append((f"python:{mod}", False, str(e)))
    try:
        node = R.find_node()
        v = R.node_version(node)
        checks.append(("node", v >= R.MIN_NODE, ".".join(map(str, v)) + ("" if v >= R.MIN_NODE else " (need >= 22.19)")))
    except Exception as e:  # noqa: BLE001
        checks.append(("node", False, str(e)))
    try:
        cmd = R.pi_base_command()
        out = subprocess.run(cmd + ["--version"], capture_output=True, text=True, timeout=60)
        checks.append(("pi", out.returncode == 0, (out.stdout or out.stderr).strip()[-80:]))
    except Exception as e:  # noqa: BLE001
        checks.append(("pi", False, str(e)))
        return checks
    home = R.ensure_agent_home()
    checks.append(("agent dir", True, str(home)))
    s = R.read_settings(home)
    provider = s.get("defaultProvider") or R.DEFAULT_PROVIDER
    out = subprocess.run(R.admin_command("auth", "check", "--provider", provider, "--json"),
                         capture_output=True, text=True, timeout=120)
    detail = (out.stdout or out.stderr).strip().replace("\n", " ")[:200]
    checks.append((f"login ({provider})", out.returncode == 0, detail or "not signed in — run `aki login`"))
    if s.get("defaultModel"):
        spec = f"{s.get('defaultProvider')}/{s.get('defaultModel')}"
        ok = (s.get("defaultProvider"), s.get("defaultModel")) in R.available_models(home)
        checks.append(("default model", ok, spec if ok else f"{spec} is not available — see `aki model list`"))
    else:
        checks.append(("default model", True, "not set — pi uses its default for the provider"))
    with tempfile.TemporaryDirectory() as tmp:
        out = subprocess.run(R.admin_command("mcp", "list"), cwd=tmp, env=R.pi_env(Path(tmp)),
                             capture_output=True, text=True, timeout=180)
        first = next((ln for ln in out.stdout.splitlines() if ln.startswith(R.MCP_SERVER + ":")), "")
        checks.append(("mcp tools", out.returncode == 0 and "connected" in first, first or out.stderr.strip()[-200:]))
    return checks


def cmd_doctor(argv: list[str]) -> int:
    ok_all = True
    for name, ok, detail in doctor_report():
        ok_all &= ok
        print(f"[{'OK' if ok else '!!'}] {name:20s} {detail}")
    return 0 if ok_all else 1


# ----------------------------------------------------------------------------- serve / mcp

def cmd_serve(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="aki serve")
    ap.add_argument("--host", default=os.environ.get("AKI_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=env_int("AKI_PORT", 8000))
    ap.add_argument("--data-dir", default=os.environ.get("AKI_DATA_DIR", "./data"))
    a = ap.parse_args(argv)
    os.environ["AKI_DATA_DIR"] = str(Path(a.data_dir).resolve())
    if not os.environ.get("AKI_WEB_TOKEN") and a.host not in ("127.0.0.1", "localhost", "::1"):
        print("refusing to listen on a public interface without AKI_WEB_TOKEN (shared access token)", file=sys.stderr)
        return 2
    R.ensure_agent_home()
    import uvicorn
    # An open browser tab keeps an SSE stream that never ends by itself; without a limit, stopping the
    # server waits for it until the service manager kills the process (systemd: 90 s).
    uvicorn.run("aki_agent.web.app:create_app", factory=True, host=a.host, port=a.port,
                proxy_headers=True, forwarded_allow_ips=os.environ.get("AKI_FORWARDED_ALLOW_IPS", "127.0.0.1"),
                timeout_graceful_shutdown=5)
    return 0


def cmd_mcp(argv: list[str]) -> int:
    from .mcp_server import main as mcp_main
    mcp_main(argv)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in SUBCOMMANDS:
        handler = globals()[f"cmd_{argv[0]}"]
        try:
            return handler(argv[1:])
        except R.RuntimeNotFound as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    try:
        return cmd_chat(argv)
    except R.RuntimeNotFound as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
