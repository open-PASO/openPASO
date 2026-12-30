"""A PERSON CONFIRMS EACH RUN OF MODEL CODE, WHEN THE OPERATOR ASKS FOR IT (security rule 5).

critic_approved is a marker of the critic workflow, set by the model itself: it approves nothing. The boundary around
model code is the sandbox (core.sandbox), and MCP clients show each tool call. An operator who also wants a person to
confirm every run that executes model code starts the server with OPENPASO_CONFIRM_RUNS=1. Each run tool then asks
through MCP elicitation (Context.elicit), showing what will run -- the tool, the solver, the work folder, the sandbox
and the text of the script or input -- and runs only on an explicit yes. It refuses when the client cannot ask (no
elicitation capability, no request context) or the person declines or cancels. The default is off.

Like OPENPASO_SANDBOX, the switch is read once, when the server imports this module; the model reaches no variable of
the server's environment.
"""
from __future__ import annotations

import contextvars
import os

from pydantic import BaseModel, Field

SWITCH = "OPENPASO_CONFIRM_RUNS"
_AT_START = (os.environ.get(SWITCH) or "").strip().lower() in ("1", "true", "yes", "on")
# A yes holds for the rest of the tool call that asked: couple_levels asks once and runs couple for each level.
_CONFIRMED: contextvars.ContextVar = contextvars.ContextVar("openpaso_run_confirmed", default=False)
# how much of each script or input the question shows; the rest is named by its length
_SHOWN = 6000


def required() -> bool:
    """True when the operator started the server with OPENPASO_CONFIRM_RUNS=1."""
    return _AT_START


class RunConfirmation(BaseModel):
    """The one answer the question asks for."""
    run: bool = Field(description="Run this code now (inside the sandbox)?")


def _client_can_ask(ctx) -> bool:
    try:
        from mcp import types
        return bool(ctx.session.check_client_capability(
            types.ClientCapabilities(elicitation=types.ElicitationCapability())))
    except Exception:                                          # noqa: BLE001 -- no session, no capability: it cannot
        return False


def question(tool: str, solver: str, work_dir, items, np: int = 1) -> str:
    """The text the person reads: what will run, where, and how."""
    from core import sandbox
    st = sandbox.status()
    how = ("inside the bubblewrap sandbox (no network, filesystem read-only except the work folder)"
           if st.get("sandbox") == "bubblewrap" else "WITHOUT a sandbox (OPENPASO_SANDBOX=off)"
           if st.get("sandbox") == "off" else "nowhere: no sandbox is available")
    lines = [f"openPASO is about to run code the AI model wrote ({tool}).",
             f"Solver: {solver or '-'}   MPI ranks: {np}",
             f"Work folder: {work_dir}",
             f"It runs {how}.", ""]
    for name, text in items:
        text = text if isinstance(text, str) else str(text)
        cut = "" if len(text) <= _SHOWN else f"\n[... {len(text) - _SHOWN} more characters not shown]"
        lines += [f"--- {name} ({len(text)} characters) ---", text[:_SHOWN] + cut, ""]
    lines.append("Run it?")
    return "\n".join(lines)


async def confirm_run(ctx, tool: str, solver: str, work_dir, items, np: int = 1) -> str:
    """"" when the run may go ahead (no confirmation required, or the person said yes); otherwise why it is refused."""
    if not required() or _CONFIRMED.get():
        return ""
    head = "OPENPASO_CONFIRM_RUNS=1: a person confirms each run of model code, and this run was not confirmed: "
    if ctx is None or not _client_can_ask(ctx):
        return head + ("the client cannot ask (it offers no MCP elicitation), so openPASO refuses the run. Use a "
                       "client that supports elicitation, or the operator starts the server without "
                       "OPENPASO_CONFIRM_RUNS.")
    try:
        answer = await ctx.elicit(message=question(tool, solver, work_dir, items, np), schema=RunConfirmation)
    except Exception as exc:                                   # noqa: BLE001
        return head + f"the question could not be asked ({type(exc).__name__}: {exc})."
    if getattr(answer, "action", "") == "accept" and getattr(getattr(answer, "data", None), "run", False) is True:
        _CONFIRMED.set(True)
        return ""
    if getattr(answer, "action", "") == "accept":
        return head + "the person answered no."
    return head + f"the person {'declined' if getattr(answer, 'action', '') == 'decline' else 'cancelled'}."
