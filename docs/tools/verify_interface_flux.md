# `verify_interface_flux`

**For two coupled solvers: checks that what leaves one side arrives at the other.**

Group: Check the answer.

## Parameters

| Parameter | Type | Required | Default |
|---|---|---|---|
| `interface_files` | string | yes |  |
| `solution_files` | string | no | `''` |
| `interface_axis` | integer | no | `0` |
| `tol` | number or null | no | `None` |

## What the model reads

The text below is the tool's own description, exactly as the AI model receives it.

??? note "Show the full description"

    ```text
    RETIRED (one set of checks): runs no check of its own. The interface check of a coupled result -- the two
            sides' traces agree and their outward fluxes cancel, falling with the mesh at least at their formal rates
            less tau_p, above each level's floor, and each side's reported trace and flux its own field's -- is the
            catalogue's, with the coupling tolerance the result's config.json declares: couple_levels runs it on every
            level, and audit_results(work_dir) runs it on the interface files you deliver and on the sides' own fields.
            The arguments are accepted and not read.
    ```
