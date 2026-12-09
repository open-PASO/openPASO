# `coupled_solve`

**A ready-made coupled setup for common pairs of physics.**

Group: Two solvers on one problem.

## Parameters

| Parameter | Type | Required | Default |
|---|---|---|---|
| `problem` | string | no | `'heat_dd'` |
| `solver_a` | string | no | `'fenics'` |
| `solver_b` | string | no | `'fourc'` |
| `nx` | integer | no | `32` |
| `ny` | integer | no | `32` |
| `max_iter` | integer | no | `20` |
| `tol` | number or null | no | `None` |
| `relaxation` | number | no | `1.0` |
| `params` | string | no | `'{}'` |
| `critic_approved` | boolean | no | `False` |

## What the model reads

The text below is the tool's own description, exactly as the AI model receives it.

??? note "Show the full description"

    ```text
    RETIRED: runs nothing and returns one sentence that points to `couple`.
    
            Every coupling goes through `couple` (and `couple_levels` over the mesh levels), each side's script
            written from its code's served participant contract (prepare_coupling, write_participant_contract).
            The parameters are kept so that a call still gets that answer; none of them is read.
    ```
