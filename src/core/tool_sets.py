"""Which of the server's tools one process offers: the OPENPASO_TOOL_SET option.

``full``, the default, offers every tool the server registers, exactly as it did before this
option existed: the option is read and nothing else happens. The two smaller sets offer:

* ``knowledge`` -- the tools that serve knowledge and templates and write files from them
  (knowledge, examples, discover, prepare_simulation, developer, prepare_coupling, fill_hole,
  write_participant_contract, write_fourc_deck) and three neutral utilities (generate_mesh,
  probe_field, visualize). The setup checks built into those writers stay with them.
* ``knowledge_checks`` -- the same, plus the checks that read files the agent has written
  (audit_results, check_input) and the two retired doors verify_pde_consistency and
  verify_interface_flux, which run no check of their own and point to the catalogue (decision D5,
  7 Nov 2026: one set of checks).

Neither smaller set offers a tool that runs a solver, couples codes, re-runs a mesh study,
records a critic review, reads the session log, transfers a field, or sets up or reloads
the install.

The variable is read under all three spellings this project uses (OPENPASO_, OPENPASO_, OFA_;
see core.env_compat). An unknown value, or two spellings that disagree, stops the server at
start-up instead of serving a set nobody asked for.

server.py removes every other tool right after registration, and core.instructions serves
the instructions written for the set.
"""
from __future__ import annotations

import os
from typing import Mapping

from core.env_compat import _twins

TOOL_SET_VARIABLE = "OPENPASO_TOOL_SET"
# Every spelling, from the one module that keeps all of them (core.env_compat).
TOOL_SET_SPELLINGS = (TOOL_SET_VARIABLE, *_twins(TOOL_SET_VARIABLE))
DEFAULT_TOOL_SET = "full"

KNOWLEDGE_TOOLS = frozenset({
    # knowledge and templates
    "knowledge", "examples", "discover", "prepare_simulation", "developer",
    # the coupled setup: the contracts, their holes, and the writers that fill them
    "prepare_coupling", "fill_hole", "write_participant_contract", "write_fourc_deck",
    # neutral utilities
    "generate_mesh", "probe_field", "visualize",
})

CHECK_TOOLS = frozenset({
    "verify_pde_consistency", "verify_interface_flux", "audit_results", "check_input",
})

# None means: every registered tool.
TOOL_SETS = {
    "full": None,
    "knowledge": KNOWLEDGE_TOOLS,
    "knowledge_checks": KNOWLEDGE_TOOLS | CHECK_TOOLS,
}


class ToolSetError(RuntimeError):
    """The requested tool set is unknown, ambiguous, or not what the server registers."""


def selected_tool_set(environ: Mapping[str, str] | None = None) -> str:
    """The tool set named in the environment; ``full`` when no spelling of the variable is set."""
    env = os.environ if environ is None else environ
    given = {name: env[name] for name in TOOL_SET_SPELLINGS if name in env}
    if not given:
        return DEFAULT_TOOL_SET
    values = set(given.values())
    if len(values) > 1:
        raise ToolSetError(
            "the tool set is named twice with different values: "
            + ", ".join(f"{k}={v!r}" for k, v in sorted(given.items()))
            + ". Set one value under every spelling, or only " + TOOL_SET_VARIABLE + ".")
    value = values.pop()
    if value not in TOOL_SETS:
        raise ToolSetError(
            f"{TOOL_SET_VARIABLE}={value!r} is not a tool set; it is one of "
            + ", ".join(TOOL_SETS) + ".")
    return value


def restrict_registered_tools(mcp, tool_set: str, registered: set[str]) -> list[str]:
    """Remove from `mcp` every registered tool outside `tool_set`; return the names removed.

    `registered` is the set of names the server registered. ``full`` removes nothing. A smaller
    set must find every one of its names registered, or nothing is removed and ToolSetError is
    raised: a renamed tool must stop the server, not leave a hole in the set.
    """
    if tool_set not in TOOL_SETS:
        raise ToolSetError(f"{tool_set!r} is not a tool set; it is one of " + ", ".join(TOOL_SETS) + ".")
    keep = TOOL_SETS[tool_set]
    if keep is None:
        return []
    missing = keep - set(registered)
    if missing:
        raise ToolSetError(
            f"tool set {tool_set!r} names tools the server does not register: "
            + ", ".join(sorted(missing)))
    removed = sorted(set(registered) - keep)
    for name in removed:
        mcp.remove_tool(name)
    return removed
