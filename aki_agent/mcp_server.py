"""MCP stdio server "aki": exposes the 21 analysis tools of aki_agent.tools.registry.

pi starts it per session (see agent_home/mcp.json) with the session directory as cwd and
AKI_WORKSPACE set; tools only see that workspace. It can also be used by other MCP
clients, e.g. the Codex CLI:

    codex mcp add aki -- python -m aki_agent.mcp_server --workspace /path/to/data
"""
from __future__ import annotations

import argparse
import logging
import os
import warnings

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from .tools import registry

INSTRUCTIONS = """Tabular-data analysis tools (EDA, model training, SHAP) for the AKI agent.
All paths are RELATIVE to the session workspace:
  uploads/  datasets supplied by the user
  outputs/  figures and tables written by the tools (outputs/<tool>/...)
  models/   models trained by train_model (the only models SHAP tools accept)
Start with list_files and preview_table. Feature columns must be numeric."""


def build_server(workspace: str | None = None) -> FastMCP:
    registry.set_workspace(workspace or os.environ.get("AKI_WORKSPACE") or os.getcwd())
    server = FastMCP("aki", instructions=INSTRUCTIONS, log_level="WARNING")
    for spec in registry.TOOLS:
        server.add_tool(spec.fn, name=spec.name, description=spec.description,
                        annotations=ToolAnnotations(readOnlyHint=spec.read_only, destructiveHint=False,
                                                    idempotentHint=False, openWorldHint=False))
    return server


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="aki-mcp", description="AKI analysis tools as an MCP stdio server")
    ap.add_argument("--workspace", help="workspace directory (default: $AKI_WORKSPACE or cwd)")
    args = ap.parse_args(argv)
    # stdout carries the MCP protocol; library warnings go to stderr and are noisy -> silence them.
    warnings.filterwarnings("ignore")
    logging.getLogger("matplotlib").setLevel(logging.ERROR)
    build_server(args.workspace).run(transport="stdio")


if __name__ == "__main__":
    main()
