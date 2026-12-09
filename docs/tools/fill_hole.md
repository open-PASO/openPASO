# `fill_hole`

**Puts your code into one marked hole of a written participant script, and changes nothing else.**

Group: Two solvers on one problem.

## Parameters

| Parameter | Type | Required | Default |
|---|---|---|---|
| `path` | string | yes |  |
| `hole` | integer | yes |  |
| `code` | string | yes |  |

## What the model reads

The text below is the tool's own description, exactly as the AI model receives it.

??? note "Show the full description"

    ```text
    Put YOUR code in ONE marked hole of a written participant contract, and change nothing else.
    
            path: the participant script write_participant_contract (or prepare_coupling) wrote -- or, for
              deal.II, the program .cc written beside it. Absolute, inside your working directory.
            hole: the hole's number as the writer's map numbers it (1 = the first hole in the file).
            code: the hole's own code only, at any indentation: it is re-indented to the hole's.
    
            Each call replaces that hole's whole body -- a second call on the same hole replaces the
            first one's code -- and keeps the hole's banner above it. The served lines around it are
            not touched, and code that carries served lines of the contract is refused: a repair costs
            the hole's size, not the file's. The reply gives the lines the hole now spans, whether the
            file still compiles, whether its served blocks are intact, and which holes are still empty.
    ```
