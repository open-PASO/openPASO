# `run_with_generator`

**Writes an input file from a template and runs a compiled solver (4C, deal.II, Kratos, FEBio, SPARTA).**

Group: Run.

## Parameters

| Parameter | Type | Required | Default |
|---|---|---|---|
| `solver` | string | yes |  |
| `generator_script` | string | yes |  |
| `job_name` | string | no | `''` |
| `np` | integer | no | `1` |
| `critic_approved` | boolean | no | `False` |
| `critic_token` | string | no | `''` |
| `verify_pde` | string | no | `''` |

## What the model reads

The text below is the tool's own description, exactly as the AI model receives it.

??? note "Show the full description"

    ```text
    Run a generator script that creates an input file, then execute the solver.
    
            Use this for solvers that need a COMPILED binary or separate input files:
            - 4C: generator creates .4C.yaml + mesh, then 4C binary runs on them
            - deal.II: generator creates main.cpp, then cmake + make + ./fem_solve
            - Kratos (with real binary): generator creates ProjectParameters.json +
              .mdpa + MainKratos.py, then Kratos Python runs MainKratos.py
    
            DO NOT use this for:
            - FEniCS, NGSolve, scikit-fem, DUNE-fem: use run_simulation() instead
            - Kratos manual-assembly scripts (numpy/scipy): use run_simulation()
              since those are standalone Python scripts, not input-file generators
    
            The generator script runs in openPASO's own Python, inside openPASO's sandbox
            (no network, the filesystem read-only except the job's work folder, the user's
            home hidden); the solver then runs in the same sandbox. With
            OPENPASO_CONFIRM_RUNS=1 set by the operator, a person confirms the run first.
            The generator must produce an
            input file matching one of: *.4C.yaml, *.yaml, input.*, solve.py,
            MainKratos.py
    
            Args:
                solver: Backend name (fourc, dealii, kratos)
                generator_script: Python script that creates the input file
                job_name: Optional job directory name
                np: MPI processes (default 1)
                critic_approved: a marker of the critic workflow, recorded with the run;
                    it approves nothing and changes neither whether nor how the code runs.
                    The result's label comes from openPASO's own record: without a critic
                    review of THIS generator_script on record the run reads NOT VERIFIED
                    (submit_critic_review puts one on record).
                critic_token: optional token from submit_critic_review; makes the
                    review single-use and binds it to this job.
                verify_pde: retired (one set of checks): accepted; it runs no check, and
                    the reply's residual_check says where the check is. The
                    catalogue judges the equation a result declares, over its levels:
                    declare the problem in config.json, write each level's
                    field_level<k>.csv with its cells_level<k>.json, and run
                    couple_levels or audit_results.
    ```
