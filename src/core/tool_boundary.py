"""THE BOUNDARY BETWEEN A TOOL'S BODY AND THE SERVER THAT RUNS IT.

A tool's body calls libraries, and a library does two things that are harmless in a script and fatal in a server
that speaks its protocol over standard output:

  * it PRINTS. Standard output is the JSON-RPC stream, so a printed line is a broken message to the client (measured:
    "Invalid JSON ... input_value='XDMF reader: Only supports one grid right now.'", meshio's reason for refusing a
    file, printed inside a tool call).
  * it EXITS. sys.exit() raises SystemExit, which is no Exception: the handler of a tool call catches Exception, so an
    exit passes through it and ends the server, and the client reads "Connection closed" on that call and on every
    later one.

ONE RULE FOR EVERY TOOL, in two parts:
  1. Nothing a tool's body does writes to the protocol channel. While the server serves, the channel is a private
     stream that the transport alone holds, and sys.stdout is the log (take_protocol_channel and serve_stdio, which
     server.py's main() calls; file descriptor 1 is the log from the import of server.py on, for the libraries' C
     code). A script that imports the server's modules without serving keeps its standard output.
  2. An exit inside a tool's body ends that call with an ordinary error, and the server goes on (guard_tool_bodies).
     The error carries the exit's own argument and the last lines the body printed, which is where a library that
     exits has put its reason.
"""
from __future__ import annotations

import contextvars
import functools
import inspect
import io
import os
import sys

# what the tool call in progress has printed to sys.stdout, its last pieces (PrintedToTheLog; one list per call)
_PRINTED: contextvars.ContextVar = contextvars.ContextVar("openpaso_printed_by_the_tool_call", default=None)
_PRINTED_KEEP = 40                # pieces of printed text a call keeps (a print() is one or two pieces)
_PRINTED_SAID = 600               # characters of them an error carries: a reason, not a console


class PrintedToTheLog(io.TextIOWrapper):
    """sys.stdout of the serving server: a text stream on the log (standard error), which also keeps, for the tool
    call in progress, the last pieces it was asked to write."""

    def write(self, s):
        kept = _PRINTED.get()
        if kept is not None and isinstance(s, str) and s:
            kept.append(s)
            del kept[:-_PRINTED_KEEP]
        return super().write(s)


def take_protocol_channel():
    """PART 1, when the process starts to serve over standard output: the stream the transport would take
    (sys.stdout) is given up for a private descriptor of the same channel, which is returned as a binary stream and
    is the transport's alone. From here on sys.stdout is the log (a text stream on standard error), and so is the
    descriptor the old stream stood on, so that whoever kept that stream writes to the log too. (Descriptor 1 itself
    is left as the process set it up: server.py points it at standard error when it is imported, for the C code of
    the libraries, unless its guard is switched off.) Raises OSError, ValueError or AttributeError where sys.stdout
    is no file of the process."""
    out = sys.stdout
    out.flush()
    fd = out.fileno()
    channel = os.fdopen(os.dup(fd), "wb")
    if fd != 1:
        os.dup2(2, fd)
    sys.stdout = PrintedToTheLog(open(2, "wb", closefd=False), line_buffering=True)
    return channel


async def serve_stdio(mcp, protocol_out) -> None:
    """FastMCP's stdio transport (mcp.run(transport="stdio"), FastMCP.run_stdio_async's own lines) with its writer on
    `protocol_out`, the private stream of take_protocol_channel: given no stream, the transport takes sys.stdout,
    which is the log."""
    import anyio
    from mcp.server.stdio import stdio_server
    out = anyio.wrap_file(io.TextIOWrapper(protocol_out, encoding="utf-8"))
    async with stdio_server(stdout=out) as (read_stream, write_stream):
        await mcp._mcp_server.run(read_stream, write_stream, mcp._mcp_server.create_initialization_options())


class ToolBodyExited(RuntimeError):
    """A tool's body called sys.exit(): the call's error, in place of the end of the server."""


def _exit_error(exc: SystemExit, printed) -> ToolBodyExited:
    code = exc.code
    said = " ".join("".join(printed or []).split())
    if len(said) > _PRINTED_SAID:
        said = "... " + said[-_PRINTED_SAID:]
    how = (f"sys.exit({code!r})" if isinstance(code, (int, type(None))) else f"sys.exit with the message {str(code)!r}")
    return ToolBodyExited(
        f"a library this tool called ended with {how} in place of an error; the call ends here and the server goes on"
        + (f". What it printed before: {said}" if said else ""))


def exit_is_an_error(fn):
    """`fn` (a tool's body, sync or async) with an exit inside it turned into ToolBodyExited."""
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def body(*args, **kwargs):
            token = _PRINTED.set([])
            try:
                return await fn(*args, **kwargs)
            except SystemExit as exc:
                raise _exit_error(exc, _PRINTED.get()) from None
            finally:
                _PRINTED.reset(token)
    else:
        @functools.wraps(fn)
        def body(*args, **kwargs):
            token = _PRINTED.set([])
            try:
                return fn(*args, **kwargs)
            except SystemExit as exc:
                raise _exit_error(exc, _PRINTED.get()) from None
            finally:
                _PRINTED.reset(token)
    body.__openpaso_guarded__ = True
    return body


def guard_tool_bodies(mcp) -> int:
    """Put exit_is_an_error around the body of every tool registered with `mcp`; how many it wrapped. A tool keeps its
    name, description, parameters and kind (sync, async): the wrapper carries the body's own signature."""
    n = 0
    for tool in mcp._tool_manager._tools.values():           # FastMCP's registry: a tool's body is its `fn`
        if getattr(tool.fn, "__openpaso_guarded__", False):
            continue
        tool.fn = exit_is_an_error(tool.fn)
        n += 1
    return n
