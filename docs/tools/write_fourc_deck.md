# `write_fourc_deck`

**Writes your 4C input deck from its sections as a 4C YAML file, checked against the installed 4C's own grammar.**

Group: Run.

## Parameters

| Parameter | Type | Required | Default |
|---|---|---|---|
| `path` | string | yes |  |
| `sections` | string or object or array | yes |  |
| `overwrite` | boolean | no | `False` |

## What the model reads

The text below is the tool's own description, exactly as the AI model receives it.

??? note "Show the full description"

    ```text
    Write YOUR 4C deck, composed as sections, as a checked 4C YAML file at `path`.
    
    `sections`: your deck as a JSON object (or a list of [name, content] pairs) in 4C's own
    structure, section name -> content, exactly the keys and values you chose, e.g.
        {"<SECTION NAME>": {"<KEY>": <value>, ...},
         "<CONDITION SECTION>": [{"E": <id>, "NUMDOF": <n>, "ONOFF": [...], ...}],
         "<LEGACY SECTION>": ["<line>", ...]}
    Nothing is added but one first-line comment naming the writer and the grammar version.
    Checked against the installed 4C's own grammar (`4C -p`), every defect in one reply,
    nothing written when there is one: unknown sections and keys, missing required keys,
    value types as 4C reads them, a section given twice, ONOFF/VAL/FUNCT lengths against
    NUMDOF, FUNCT ids without their section, condition ids the topology does not define,
    element and topology lines, and `**` in a function.
    
    `path` is an absolute path inside your working directory ending in .yaml or .yml; an
    existing file is replaced only with overwrite=True. In a participant script, run by couple or
    couple_levels or from the folder of a participant contract openPASO wrote (that folder holds
    the participant library), the same builder is importable: from openpaso_fourc_deck import
    build_deck, box_mesh, DeckError; build_deck returns the text and writes no file, and box_mesh
    gives a box of QUAD4/HEX8 (degree 1) or QUAD9/HEX27 (degree 2) cells whose sets a condition can name.
    ```
