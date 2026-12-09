# `prepare_coupling`

**Prepares the sides of a coupled problem in one call: each side's participant script and a config.json naming every key it reads.**

Group: Two solvers on one problem.

## Parameters

| Parameter | Type | Required | Default |
|---|---|---|---|
| `sides` | array or string | yes |  |

## What the model reads

The text below is the tool's own description, exactly as the AI model receives it.

??? note "Show the full description"

    ```text
    ONE CALL PREPARES THE SIDES IT IS GIVEN, ONE OR SEVERAL -- call it first.
    
            sides: a list, one object per side, e.g.
                [{"name": "A", "solver": "<code>", "role": "dirichlet", "work_dir": "side_A",
                  "physics": "<'' or the physics word: thermoelastic, elasticity, transient, 3d, fsi_fluid, fsi_solid>"},
                 {"name": "B", "solver": "<code>", "role": "neumann", "work_dir": "side_B", "physics": ...}]
              work_dir is absolute, or relative to your working directory; it is created.
    
            For each side it writes the served participant CONTRACT for that code, role and physics, where one
            is served for it, to <work_dir>/participant_<name>.py (the same file write_participant_contract writes), and a
            <work_dir>/config.json naming every key that contract reads, each value a <...>
            placeholder: until the placeholders are replaced by the task's data the script stops at its
            config read, so nothing runs on a default. Where your working directory holds the side's
            problem file, problem_<name>.json, it is copied beside that config.json, which states its
            every key unchanged first; the placeholders are then only your own declarations. Values that
            are not task data are filled in (the level, the side's role and partner, a 4C binary, the
            model a code solves: "kinematics" for FEBio's solid elements). It returns, per side, its brief:
            the side's task, for the context that writes its script. A coupled side's brief goes verbatim
            to spawn_subagent(role='worker', task=...), its last block the side's data copied from your
            task; the brief of the one side of a problem without a coupling is yours. It also returns the
            participants list for couple_levels / couple. It writes no physics: the mesh, the form, the
            material, the source and the solve stay the side's, in the contract's holes. The sides are the
            session's (its problem files, with the sides you name). A side without a partner gets no
            role, no partner and no interface keys, and its hand-in list; where no served contract solves
            its problem, its config.json is written in your working directory and its script comes from
            the code's template (prepare_simulation). A side that is prepared already keeps its
            config.json, and the reply says where it is.
    ```
