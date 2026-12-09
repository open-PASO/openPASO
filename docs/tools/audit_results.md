# `audit_results`

**Reads the result files and names anything missing, inconsistent or suspicious.**

Group: Check the answer.

## Parameters

| Parameter | Type | Required | Default |
|---|---|---|---|
| `work_dir` | string | yes |  |
| `claimed_order` | number | no | `0.0` |

## What the model reads

The text below is the tool's own description, exactly as the AI model receives it.

??? note "Show the full description"

    ```text
    Check your OWN result files for the failures that most often sink a
            result set — BEFORE you hand it in. Uses only files you produced; no
            reference solution is involved, so a clean audit means every check that
            judges a result ran on your own files and none found a defect, not that
            the result is correct.
    
            What it catches, with openPASO's checks (the same checks
            couple_levels applies):
    
              * ZERO FIELD - your finest solution is exactly zero everywhere. On a
                driven problem check that the source/load reaches the solve (a
                defined function no condition references, a load curve never
                activated, boundary values all zero).
              * CONVERGENCE - the one rate rule: the change of your field between
                levels falls at every refinement, at an observed order of at least
                the formal order of the element your config.json declares (degree
                k: k + 1 for field values) less tau_p = 0.4. It is one-sided: a
                higher order passes. Usual causes of a failure: element degree
                below what the task states, volumetric locking, a first-order
                integrator behind a spatial study, a solver tolerance the finer
                levels sit on.
              * ORDER MISMATCH - the observed order of your levels is below the
                order you are about to claim less tau_p.
              * Each side's computed field (one code: its one side) against its
                own config (its equation, its boundary data), and on a coupled
                run the two sides' fields against the interface conditions.
              * THE HAND-IN - each per-level file of point values you hand in
                against your field_level<k>.csv, read by its own cells at the
                file's points (the weighted L2 statistic, with the weights you
                declare for them): a file whose values depart from it by more
                than the files' printing and a product-form evaluation allow
                fails, naming the file, the statistic, its floor and its largest
                single departure.
              * NOT CHECKED - where the convergence, equation, boundary or hand-in
                check could not run, the reply says so and leads with the missing
                inputs (the dumps and their cells, the weights file, the
                declarations); it is not clean then.
              * THE LABEL - once every check ran, the catalogue's label of these
                files (VERIFIED or NOT VERIFIED, with why), the same rule and the
                same checks couple_levels applies, with the critic review this
                server holds for the result's scripts.
    
            Call it on the directory holding your per-level outputs (it reads
            your summary file and your per-level field files), pass the
            convergence order you intend to claim, and treat any finding as a
            reason to look BEFORE handing in - each one names where to look.
    
            Args:
                work_dir: directory containing your results (searched recursively)
                claimed_order: the convergence order your result set will claim
                    (0 = no order claim, order checks are skipped)
    ```
