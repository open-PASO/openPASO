# `verify_pde_consistency`

**Checks that the computed field actually satisfies the equation it claims to solve.**

Group: Check the answer.

## Parameters

| Parameter | Type | Required | Default |
|---|---|---|---|
| `solution_files` | string | yes |  |
| `source_term` | string | yes |  |
| `coefficient` | string | no | `'1.0'` |
| `domain` | string | no | `'[[0,1],[0,1]]'` |
| `equation` | string | no | `''` |
| `reaction` | string | no | `'0.0'` |

## What the model reads

The text below is the tool's own description, exactly as the AI model receives it.

??? note "Show the full description"

    ```text
    RETIRED (one set of checks): runs no check of its own. Whether a field satisfies the equation a result
            declares is the catalogue's weak-form check, for every declared equation and for one code and several:
            declare the problem in config.json, write each level's field_level<k>.csv with its cells_level<k>.json, and
            run couple_levels (your one code as its only participant, or several) or audit_results(work_dir). The
            arguments are accepted and not read.
    ```
