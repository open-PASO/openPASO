"""
openPASO — MCP Server

Connects any LLM to multiple open-source FEM codes via the Model Context Protocol.
Supported backends (catalog ships 9, runtime depends on local installs):
4C Multiphysics, FEniCSx (dolfinx), deal.II, NGSolve, scikit-fem, Kratos
Multiphysics, DUNE-fem, FEBio, SPARTA. Call `discover(query='list')` after start-up
for the current availability and per-backend install hints.
"""

import os
import sys
import logging

# Old and new spellings of this project's variables are the same variable.
# This runs before the guard below, which reads one of them.
from core.env_compat import install_aliases as _install_env_aliases
_install_env_aliases()

# THE SANDBOX SWITCH IS READ HERE, AT START (core.sandbox, security rule 1): OPENPASO_SANDBOX=off in the server's
# environment is the operator's one way to run model code without bubblewrap; nothing a tool receives changes it.
import core.sandbox as _sandbox  # noqa: E402,F401

# ── PROTECT THE PROTOCOL CHANNEL BEFORE ANYTHING ELSE IS IMPORTED ──────────
# Over stdio transport, file descriptor 1 IS the JSON-RPC stream. Libraries
# this server loads write banners to that descriptor from C code — importing
# KratosMultiphysics prints its ASCII logo — and one such banner, emitted
# while `rediscover_backends` probed installs mid-session, corrupted the
# stream ("Invalid JSON: input ' |  / ...'") and killed the client's whole
# session. Python-level capture cannot stop a C-level write, so the guard is
# at descriptor level: keep a private duplicate of the real channel for the
# protocol, and point fd 1 at stderr so anything naive lands in the log
# instead of the wire. sys.stdout is rebound to the duplicate, so a script that
# imports this module still prints to its standard output; when the process
# starts to serve, main() takes the channel for the transport alone and makes
# sys.stdout the log too (core.tool_boundary: a library's print() inside a tool
# call went into the JSON-RPC stream through this very rebinding).
if os.environ.get("OPENPASO_NO_FD_GUARD") != "1":       # escape hatch for tests
    _real_stdout_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = os.fdopen(_real_stdout_fd, "w", buffering=1)

import faulthandler
import signal
# A hung tool call can be inspected: `kill -USR1 <pid>` writes every thread's stack to stderr, never the protocol.
if hasattr(signal, "SIGUSR1") and hasattr(faulthandler, "register"):
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)

from mcp.server.fastmcp import FastMCP

# OFA_DISABLE_PITFALLS=1 → knowledge surfaces strip pitfall-DB content
# (per-backend pitfalls incl. Signal: anchors, post-mortems, cross-backend
# collation catalog); implemented in tools/consolidated.py. It only ever makes
# openPASO weaker, so it cannot inflate a result.
#
# There was an OFA_DISABLE_CRITIC toggle here that stripped the critic
# paragraph. The critic requirement is no longer a paragraph an agent may
# choose to follow — the server holds the review record and checks it — so the
# toggle is gone along with the runtime bypass it paired with.

# The instructions text (and the critic block it leads with) live in
# core.instructions so that a harness which must put the same text in
# front of a model imports it rather than carrying a drifting copy.
from core.instructions import INSTRUCTIONS, _CRITIC_BLOCK, instructions_for  # noqa: E402,F401

# OPENPASO_TOOL_SET names which tools this process offers (core.tool_sets). The
# default, full, offers every registered tool with INSTRUCTIONS unchanged; a
# smaller set gets its own instructions and loses every other tool right after
# registration. An unknown or ambiguous value stops the server here.
from core.tool_sets import (DEFAULT_TOOL_SET, restrict_registered_tools,  # noqa: E402
                            selected_tool_set)
TOOL_SET = selected_tool_set()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stderr)],
)
logger = logging.getLogger("openpaso")

mcp = FastMCP(
    "openPASO",
    instructions=instructions_for(TOOL_SET),
)

# Register consolidated tools (12 tools)
from tools.consolidated import register_consolidated_tools
register_consolidated_tools(mcp)
if TOOL_SET != DEFAULT_TOOL_SET:
    import asyncio
    _offered_before = {t.name for t in asyncio.run(mcp.list_tools())}
    _removed = restrict_registered_tools(mcp, TOOL_SET, _offered_before)
    logger.info("tool set %s: %d tools offered, %d removed (%s)", TOOL_SET,
                len(_offered_before) - len(_removed), len(_removed), ", ".join(_removed))

# AN EXIT INSIDE A TOOL'S BODY IS THAT CALL'S ERROR, NOT THE SERVER'S END (core.tool_boundary, part 2 of its rule):
# around every tool this process offers, after the tool set is fixed
from core.tool_boundary import guard_tool_bodies as _guard_tool_bodies  # noqa: E402
_guard_tool_bodies(mcp)

# EVERY RESULT SAYS HOW ITS PROCESSES RAN (core.sandbox): the sandbox, its writable folders and each read-only bind,
# or that the operator turned the sandbox off
_sandbox.report_tool_results(mcp)

# Load all backends
from core.registry import load_all_backends
load_all_backends()


def main():
    logger.info("Starting openPASO MCP server")
    try:
        # NOTHING A TOOL'S BODY PRINTS REACHES THE PROTOCOL CHANNEL (core.tool_boundary, part 1 of its rule): the
        # transport gets a private stream of the channel, and sys.stdout is the log while the server serves
        from core.tool_boundary import serve_stdio, take_protocol_channel
        try:
            _channel = take_protocol_channel()
        except (AttributeError, OSError, ValueError):
            mcp.run(transport="stdio")              # sys.stdout is no file of the process: the transport's default
        else:
            import anyio
            anyio.run(serve_stdio, mcp, _channel)
    finally:
        # Persist session journal on shutdown
        try:
            from core.session_journal import get_journal
            from pathlib import Path
            journal = get_journal()
            if journal.events:
                from core.session_journal import live_session_dir
                sessions_dir = live_session_dir()
                path = journal.save(sessions_dir)
                logger.info(f"Session journal saved: {path} ({len(journal.events)} events)")
        except Exception as e:
            logger.warning(f"Could not save session journal: {e}")


if __name__ == "__main__":
    main()
