"""THE ONE WAY THIS PROCESS READS A FILE WITH MESHIO, AND WHICH FILES IT HANDS TO VTK.

meshio answers a file it cannot read by PRINTING the reason to standard output and CALLING sys.exit(1)
(meshio._helpers.read; measured on meshio 5.3.5 with an XDMF file that holds two grids, which is what dolfinx writes
when a mesh and a function go into one file: "XDMF reader: Only supports one grid right now."). In a script that is
an error message and an end. In a server it is neither: SystemExit is no Exception, so a caller that catches
Exception lets it through and the process ends; and a caller that catches it still let the reason go to standard
output, where no reply carried it.

read() is meshio.read() for this process: it returns the mesh, or raises MeshioCannotRead (a ValueError) that says
the file and meshio's own reason. An exception meshio raises itself is passed on as it is.

AND AN XDMF FILE IS NEVER HANDED TO VTK'S READER HERE (vtk_may_read). VTK's XDMF reader ends the process with a
segmentation fault on the XDMF that dolfinx writes (its XInclude), which nothing in the process can catch. Measured:
after a FEniCSx run that wrote its mesh and its field into one XDMF file, meshio refused the file (two grids), the
reader fell back to VTK, and the server was gone; its client read "Connection closed". A file's own readers are
meshio for XDMF, and meshio then VTK for VTK's own formats.
"""
from __future__ import annotations

import contextlib
import io
import threading
from pathlib import Path

_XDMF_SUFFIXES = (".xdmf", ".xmf")
# one read at a time swaps standard output and puts it back (contextlib.redirect_stdout is the process's, not a
# thread's): two reads at once would each put back what the other had set
_LOCK = threading.Lock()


class MeshioCannotRead(ValueError):
    """meshio cannot read a file: the file's name and meshio's own reason (`reason`, alone)."""

    def __init__(self, name: str, reason: str):
        super().__init__(f"{name}: meshio cannot read this file ({reason})")
        self.reason = reason


def vtk_may_read(path) -> bool:
    """Whether VTK's reader (pyvista) may be given the file in this process: not an XDMF file."""
    return Path(path).suffix.lower() not in _XDMF_SUFFIXES


def read(path):
    """meshio.read(path), or MeshioCannotRead where meshio answers the file by printing its reason and exiting."""
    import meshio
    said = io.StringIO()
    try:
        with _LOCK, contextlib.redirect_stdout(said):
            return meshio.read(str(path))
    except SystemExit:
        raise MeshioCannotRead(Path(path).name, " ".join(said.getvalue().split()) or "it gave no reason") from None
