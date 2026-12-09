# `probe_field`

**Writes the values of a result file's field at your points to a CSV, using the file's own cells.**

Group: Run.

## Parameters

| Parameter | Type | Required | Default |
|---|---|---|---|
| `source` | string | yes |  |
| `points` | string or array | yes |  |
| `output` | string | yes |  |
| `columns` | string or array | yes |  |
| `coords` | string or array | yes |  |
| `overwrite` | boolean | no | `False` |

## What the model reads

The text below is the tool's own description, exactly as the AI model receives it.

??? note "Show the full description"

    ```text
    Evaluate the field held by a solver output file at YOUR points, with that file's own cells,
    and write the values to a CSV at `output`.
    
    `source`: a mesh file your solver wrote, WITH its cells and nodal (point) data, in a format
    meshio reads (VTU, VTK, XDMF, Gmsh MSH, ...); a node list without cells is refused, because
    the values between nodes are defined by the cells. `points`: your points, as a list of
    coordinate lists or the path of a CSV of them. `coords`: the names of your coordinate columns
    in axis order (as many as the points have coordinates; a points CSV with a header is read by
    these names). `columns`: the output columns in order: a name from `coords` writes that
    coordinate exactly as you gave it; `<array>` writes the file's point-data array of that name;
    `<name>=<array>` writes it under another name; `<array>[<i>]` takes component i of a vector
    array. `output`: an absolute path inside your working directory; an existing file is
    replaced only with overwrite=True.
    
    Each point is evaluated in the cell of the file that contains it, with that cell's own
    linear shape functions and nodal values (line, triangle, tetra: barycentric; quad,
    hexahedron: the bilinear / trilinear map inverted). Linear cells only. Refused, with nothing
    written: a point outside every cell by more than 1e-9 of the cell's size (it is named;
    nothing is extrapolated), a non-finite value, two cells that disagree at a shared point, a
    missing array, an array stored per cell, a cell type with other than linear shape functions.
    The reply says what was evaluated, counts the points that lay outside a cell by at most 1e-9
    of its size (they are evaluated at the cell point their reference coordinates are clamped to;
    your coordinates are written unchanged), and gives the file's sha256.
    ```
