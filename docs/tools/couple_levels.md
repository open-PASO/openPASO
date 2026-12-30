# `couple_levels`

**Does the same on several mesh sizes, so the accuracy of the coupled answer can be measured.**

Group: Two solvers on one problem.

## Parameters

| Parameter | Type | Required | Default |
|---|---|---|---|
| `participants` | array or string | yes |  |
| `levels` | array or string or null | no | `None` |
| `critic_approved` | boolean | no | `False` |
| `max_iter` | integer | no | `0` |
| `tol` | number or null | no | `None` |
| `accelerator` | string | no | `'anderson'` |
| `theta` | number | no | `0.5` |
| `probe` | boolean | no | `True` |
| `history_dir` | string | no | `''` |
| `history_pattern` | string | no | `''` |
| `monolithic` | object or string | no | `''` |
| `window` | integer | no | `5` |
| `wall_clock` | number | no | `0.0` |

## What the model reads

The text below is the tool's own description, exactly as the AI model receives it.

??? note "Show the full description"

    ```text
    EVERY PRESCRIBED MESH LEVEL IN ONE CALL -- the same partitioned coupling as
            `couple`, run once per level of a task's mesh sequence.
            `monolithic` (optional): the un-split reference solve of `couple`, with {k} where the level number goes in its
            command or work_dir; run at every level, the coupled and the un-split answers' difference must fall at the
            field's formal order (the convergence rule) over the levels.
    
            Measured: couplings that were proven at level 1 (both codes ran, the
            iteration converged) never reached level 3, because every level cost the
            agent ten more tool calls -- edit both config.json files, call couple, save
            the history, write the deliverables -- and the wall clock ran out. This
            call does the per-level plumbing itself:
    
              * `levels` is a list (native, like `participants`), one entry per level, with
                each side's mesh keys under that side's NAME, e.g. (your task's own numbers go here)
                    [{"level": 1, "A": {"nx": <nA>, "ny": <mA>},  "B": {"nx": <nB>, "ny": <mB>}},
                     {"level": 2, "A": {"nx": <2*nA>, "ny": <2*mA>}, "B": {"nx": <2*nB>, "ny": <2*mB>}},
                     {"level": 3, "A": {"nx": <4*nA>, "ny": <4*mA>}, "B": {"nx": <4*nB>, "ny": <4*mB>}}]
                where the keys under each participant's NAME, plus "level", are
                handed to that participant's PROCESS in the environment variable
                OPENPASO_CONFIG_JSON (a JSON object; OPENPASO_LEVEL carries the level
                alone). openPASO writes NO file into your directories: most served
                contracts merge OPENPASO_CONFIG_JSON over their own ./config.json, and
                any script must read it the same way
                (json.loads(os.environ.get("OPENPASO_CONFIG_JSON", "{}")) merged over
                its config) or be run with one couple() call per level instead; a
                level that hands keys to a script that never reads them is refused
                before anything runs. Halve h per
                level as the task prescribes, i.e. double every cell count; a
                transient side's step count travels the same way ("n_steps", which
                the served transient contracts read), so both sides change it
                together;
              * each level starts from the previous level's converged interface
                state (the driver's warm start), which is why the levels must run in
                the same work directories;
              * each level writes its measured iteration history to
                <history_dir>/<history_pattern with {k} = the level> -- `history_pattern`
                is REQUIRED: the per-level history file name YOUR TASK prescribes, with
                "{k}" where the level number goes; there is no default name -- and keeps
                each side's solver console
                as participant_output_level<k>.log next to its exports.json;
              * the reply carries, per level, one verdict line, its first finding and
                the paths of the files it left (each side's per-level dumps and
                console beside its exports.json, and the history). It stops at the
                first level that does not converge; fix that level and call again
                from it (the earlier levels' files stay).
    
            Everything `couple` checks is checked here too (it IS couple, per level). It iterates to the
            "coupling_tol" the sides' config.json declare (leave tol out; a tol passed must be that number).
            ONE PARTICIPANT (one code, no partner) is the same call without the
            coupling: it runs once per level with the same keys, writes no history
            (history_pattern is not needed), and its field_level<k>.csv and
            config.json are judged by the same checks and label as each side here.
            `history_dir` defaults to the task's working directory. THE CRITIC REVIEW
            IS THE ONE `couple` TAKES: submit_critic_review(solver='couple', findings=...,
            coupling_args={"participants": <the same list>, "max_iter": ..., "tol": ...,
            "accelerator": ..., "theta": ..., "probe": ...}) -- an object, with the values
            passed here; openPASO looks that review up for every level (critic_approved is a marker of the
            workflow and approves nothing). Every level's processes run inside openPASO's sandbox (no network, each
            participant's work folder the one writable place); with OPENPASO_CONFIRM_RUNS=1 set by the operator, a
            person confirms the run once, before the first level.
    ```
