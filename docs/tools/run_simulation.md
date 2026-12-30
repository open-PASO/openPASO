# `run_simulation`

**Runs a Python-based solver script (FEniCSx, NGSolve, scikit-fem, DUNE-fem).**

Group: Run.

## Parameters

| Parameter | Type | Required | Default |
|---|---|---|---|
| `solver` | string | yes |  |
| `input_content` | string | no | `''` |
| `job_name` | string | no | `''` |
| `np` | integer | no | `1` |
| `critic_approved` | boolean | no | `False` |
| `critic_token` | string | no | `''` |
| `verify_pde` | string | no | `''` |
| `input_path` | string | no | `''` |

## What the model reads

The text below is the tool's own description, exactly as the AI model receives it.

??? note "Show the full description"

    ```text
    Run a simulation directly with input content.
    
            Use this for Python-based solvers (FEniCS, NGSolve, scikit-fem, DUNE-fem)
            where the input IS a Python script. The tool routes through the correct
            Python environment automatically (e.g., conda env for FEniCS).
    
            For 4C/deal.II/Kratos where a separate input file must be generated
            first, use run_with_generator() instead.
    
            Args:
                solver: Backend name (best for: fenics, ngsolve, skfem, dune)
                input_content: The input content (Python script / YAML / C++ / XML)
                input_path: instead of input_content, the absolute path of an input file already on disk (a script you
                    wrote in your working directory): it is read and run as if its text were passed as input_content
                job_name: Optional job name
                np: MPI processes
                critic_approved: a marker of the critic workflow, recorded with the run;
                    it approves nothing and changes neither whether nor how the input runs
                    (it runs inside openPASO's sandbox: no network, the filesystem read-only
                    except the job's work folder; with OPENPASO_CONFIRM_RUNS=1 set by the
                    operator a person confirms the run first). The result's label comes from
                    openPASO's own record: without a critic review of THIS input_content on
                    record the run reads NOT VERIFIED (submit_critic_review puts one on record).
                critic_token: optional token from submit_critic_review; makes the
                    review single-use and binds it to this job.
                verify_pde: retired (one set of checks): accepted; it runs no check, and
                    the reply's residual_check says where the check is. The
                    catalogue judges the equation a result declares, over its levels:
                    declare the problem in config.json, write each level's
                    field_level<k>.csv with its cells_level<k>.json, and run
                    couple_levels or audit_results.
    ```
