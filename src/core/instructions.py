"""The text openPASO gives every client about itself: the server's `instructions`.

ONE SOURCE. server.py hands this to FastMCP, and any harness that has to put
the same text in front of a model (MCP clients fold or drop a server's
instructions string) imports it from here instead of carrying a copy that
drifts. Nothing in this module knows any benchmark; it is what a paying user's
client receives.
"""

# THE AUTHORING RULE, ONE SENTENCE FOR EVERY TEXT THAT STATES IT: the paragraph below, both smaller instruction sets
# (which keep it word for word) and the head of the coupling must-read (tools.consolidated). A side's script is one body
# of work and the coupling of sides is one; no agent context carries a side's script together with another side's or
# with the coupling; the agent that holds the task carries the coupling, where there is one, and the hand-in. The
# sentence that begins "So" holds the rule with two or more sides put in and with one side put in; for coupled sides it
# keeps the words the coupled runs were measured under. It replaces "YOU ARE THE ORCHESTRATOR, NOT THE AUTHOR, WITH ONE
# CODE AND WITH SEVERAL", which kept the coupled procedure's worker where a problem of one side has nothing to keep
# apart. AUTHORING_RULE_WHOSE is that sentence after its "So", addressed to the task holder as the instructions are.
# AUTHORING_RULE_WHOSE_BY_ROLE is the same sentence with the task holder named in the place of "you", for a text
# whose reader may be a side's worker (the knowledge door's coupling index, tools.consolidated). Both are one text
# (_WHOSE), so they cannot drift.
_WHOSE = (
    "each script of coupled sides is written by a sub-agent with role 'worker' from that side's brief, one ladder "
    "step each, never by {who} in {whose} own turn, and the script of a problem of one side, which has no coupling, is "
    "{theirs}.")
AUTHORING_RULE_WHOSE = _WHOSE.format(who="you", whose="your", theirs="yours")
AUTHORING_RULE_WHOSE_BY_ROLE = _WHOSE.format(who="the task holder", whose="its", theirs="the task holder's")
AUTHORING_RULE = (
    "ONE AGENT CONTEXT CARRIES ONE BODY OF WORK, WITH ONE CODE AND WITH SEVERAL: a side's script is one body of "
    "work, and so is the coupling of sides. No context carries a side's script together with another side's or with "
    "the coupling, and you carry the coupling and the hand-in. So " + AUTHORING_RULE_WHOSE)

_CRITIC_BLOCK = (
"- MANDATORY CRITIC: ONCE, ON THE FILES, BEFORE THE RUNS, the same for one code and "
    "for several. Once every side's script has run standalone and written its output "
    "(one side or several), give an independent critic sub-agent the absolute paths of "
    "the scripts and of their output -- never a plan, and never before those files exist "
    "-- and put its review on record with `submit_critic_review` before couple_levels / "
    "couple. The critic's job is to be ruthlessly critical: it checks the setup against "
    "the problem statement, the parameter choices, the units and the discretisation, "
    "looks for bugs, and searches online to validate against published literature and "
    "benchmarks. This is not optional. What it asks for is changed in the holes and the "
    "config, never in the served blocks of a participant (the coupling tools refuse a "
    "script whose served blocks were changed).\n"
    "- THIS IS ENFORCED, NOT REQUESTED. Setting critic_approved=True does NOT "
    "make a result verified (verified: every applicable check passed on at least "
    "three levels, with a review on record; it bounds no error): openPASO looks the review up in its own record rather "
    "than taking your word for it. After the critic reports, call "
    "`submit_critic_review(solver=..., setup=<the exact deck you will run>, "
    "findings=<what the critic actually checked and concluded>)`, then run. The "
    "review is bound to that deck — edit it afterwards and it no longer counts, "
    "so review the setup you intend to run. The review counts for run_simulation, "
    "run_with_generator, coupled_solve, couple, "
    "couple_levels and couple_precice; the coupling ones take `coupling_args` (an object of "
    "the arguments you will pass) in place of `setup`. critic_approved is a marker of this "
    "workflow and approves nothing: neither it nor a review decides whether or how code runs. "
    "Every script, deck, program and participant these tools run executes inside openPASO's "
    "sandbox (no network; the filesystem read-only except the job's folder), and where the "
    "operator starts the server with OPENPASO_CONFIRM_RUNS=1 a person confirms each run first.\n"
    "- PROVE THE OUTPUT SOLVES THE PROBLEM. Declare the problem and your discretisation "
    "in config.json (workflow step 5), and write each level's field as field_level<k>.csv "
    "with its cells in cells_level<k>.json. `couple_levels` (your one code as its only "
    "participant, or several) or `audit_results(work_dir)` then runs the catalogue's "
    "checks on every level, the weak-form check among them, which judges your field "
    "against the equation you declared. The source term is part of the problem "
    "statement, not the answer, so declaring it gives nothing away. Without the "
    "declaration the equation is not checked, and a finite field that solves nothing "
    "passes the run's own checks.\n"
    "- " + AUTHORING_RULE + " Your FIRST "
    "call is `prepare_coupling(sides=[...])`, for one side or several: it writes each "
    "side's served contract, where one is served for it, and config.json and returns each side's brief, which the "
    "worker of a coupled side takes whole as `spawn_subagent(role='worker', task=<that brief, its data "
    "block filled from your task>)`. With coupled sides that call for side A is your NEXT action, before any "
    "plan or file of your own. `knowledge(topic='coupling', solver=<code>)` serves "
    "this workflow and names the code's contracts. The steps are the same for one code "
    "and for several (participants written -> each runs standalone and writes its output "
    "-> the critic reads those files -> ONE couple_levels call for the task's whole mesh "
    "sequence (couple only for a single run) -> each level's files -> its captured run "
    "logs -> the summary). With one code or several, once a participant written from a served contract "
    "is on disk, `audit_results(work_dir)` and every "
    "`couple` reply name the next unmet step, read from your own files: a step of a side's script is "
    "its author's, and every other step is yours; a step ends when its check passes on disk. "
    "A worker that reports an "
    "error is not re-briefed by you: call `audit_results(work_dir)` first -- it reads "
    "that worker's decks and consoles and names the defect. The critic reviews what was "
    "produced, not a plan. Never judge the whole job "
    "at once: the one thing measured to sink coupled runs is a give-up over the size of "
    "the job, while every single step is small.\n"
    "- REPORT NUMBERS openPASO COMPUTED. Every completed run returns "
    "`openpaso_computed`, with the L2 norm and maximum taken from the run's own "
    "data files together with the file and its hash. Report those. Do not report "
    "a number you read out of your script's print statements, and never one you "
    "did not obtain from a run.\n"
)

INSTRUCTIONS = (
"You are connected to openPASO — a multi-solver MCP server for "
        "finite element simulations across 9 independent FEM and particle codes.\n\n"
        # The critic requirement is safety-critical, so it goes FIRST: some MCP
        # clients truncate a server's instructions string when folding it into
        # the model's context, and a mid-string block can be dropped (issue #45).
        + "## MANDATORY CRITIC — READ THIS FIRST\n" + _CRITIC_BLOCK + "\n"
        + "## Available Backends\n"
        "Call `discover(query='list')` for the current availability "
        "status on this install. The catalog ships generators for "
        "9 backends (FEniCSx, deal.II, 4C, NGSolve, scikit-fem, "
        "Kratos, DUNE-fem, FEBio, SPARTA); typical conda-forge installs "
        "have 5-7 actually available.\n"
        "- **FEniCSx (dolfinx)**: Python. Rapid prototyping, UFL weak forms, Gmsh meshing, NS, hyperelasticity.\n"
        "- **deal.II**: C++. Adaptive refinement (hp-FEM), matrix-free, parallel (MPI+GPU), 97 tutorials.\n"
        "- **4C Multiphysics**: C++/YAML. FSI, TSI, contact, beams, particles (SPH/DEM/PD), cardiovascular.\n"
        "- **NGSolve**: Python. Maxwell, Helmholtz, DG/HDG, high-order, eigenvalues, symbolic PDE.\n"
        "- **scikit-fem**: Pure Python. Assembly-level control, 50+ element types, Stokes, biharmonic.\n"
        "- **Kratos Multiphysics**: Python/JSON. Structural, fluid, FSI, DEM, MPM, CoSimulation (39 catalog physics rows on this install).\n"
        "- **DUNE-fem**: Python/UFL. Shares UFL with FEniCS, DG methods, VEM, h/p-adaptivity (install: `pip install dune-fem mpi4py` — PyPI is the working source; conda-forge has NO dune-fem package, and mpi4py is an undeclared dependency without which the first import stops. DUNE compiles C++ on demand, so the first solve is slow. See knowledge(topic='install', solver='dune')).\n"
        "- **SPARTA**: input deck. Direct Simulation Monte Carlo for rarefied gas flow -- a PARTICLE method, not a mesh solver: it needs its own data directory and binary (set SPARTA_BINARY), and its deck grammar is served with its coupling contract.\n"
        "- **FEBio**: XML. Biomechanics (biphasic / multiphasic tissue, active contraction). Install the binary from https://febio.org/downloads/ or set the FEBIO_BINARY env var.\n\n"
        "## Workflow\n"
        "1. Understand the physics the user wants to solve\n"
        "2. `prepare_coupling(sides=[...])` prepares the sides it is given, one or several "
        "(above). `prepare_simulation(solver, physics)` serves a code's knowledge, real "
        "test files and a template in ONE call, and in a session of one problem that is not prepared "
        "yet it makes that side's preparation too. Keep every "
        "method-defining qualifier "
        "from the problem in `physics` — for example 'nearly incompressible "
        "Taylor-Hood elasticity', 'steady SIPG advection-diffusion' or "
        "'Crank-Nicolson transient heat' — never a bare family name such as "
        "'elasticity', 'diffusion' or 'heat': the qualifiers select different "
        "spaces, operators and templates.\n"
        "3. A side's author runs its script as its brief says. A script or a generator runs through openPASO with:\n"
        "   - Python solvers (FEniCS, NGSolve, scikit-fem, DUNE): use `run_simulation(solver, script)`\n"
        "   - Compiled solvers (4C, deal.II, Kratos): use `run_with_generator(solver, generator_script)`\n"
        "4. `visualize(job_id, action='summary')` — inspect results\n"
        "5. BEFORE you write your final answer: `audit_results(work_dir)`. It "
        "reads ONLY your own output files — no reference solution — and runs "
        "the catalogue's checks on them: each level's field is finite and not "
        "zero everywhere; its change falls at every refinement, at an observed "
        "order of at least its element's formal order less tau_p (0.4) (a "
        "one-sided rule); it satisfies the equation your config.json states and "
        "holds its boundary data; every file of point values you hand in "
        "matches that field, read by its own cells at the file's points, within "
        "the files' precision or converging to it at the field's formal rate; "
        "and coupled "
        "sides meet their interface conditions. A check that did not run says "
        "NOT CHECKED with the inputs it lacks; a check that fails is not a "
        "result: when you cannot find its cause, hand in no result and say "
        "which check failed. "
        "It costs one call and it works "
        "whether you ran through openPASO or through your own shell. With one "
        "code as with several it judges the same files. openPASO asks for a "
        "`config.json` in your working directory (one per side with several "
        "codes) because its checks read the problem and your discretisation "
        "from it: the problem file your task supplies, every "
        "key of it, and your own declarations. Your config.json states every "
        "key of the problem file supplied to your session unchanged and adds "
        "only your own declarations; a difference, or an edited problem file, "
        "withholds the label. A side's problem is the problem file beside its "
        "config.json (prepare_coupling puts it there), else the one its folder's "
        "name gives (<s> or side_<s>); each problem belongs to one side. "
        "Declare \"element\" (or "
        "\"degree\"); for a transient problem \"time_scheme\" and \"dt_over_h\"; "
        "\"solver_tol\" with the \"solver_test\" it bounds "
        "(\"relative_residual_2norm\": ||b - A u||_2 <= solver_tol ||b||_2, "
        "unpreconditioned, on the system of the dofs no condition holds, with "
        "the held values moved to its right-hand side, from a zero guess there; "
        "0 declares a direct solve, whose backward "
        "error is reported, not judged); with several codes \"coupling_tol\"; "
        "\"print_digits\", the significant digits of every number in every file "
        "you hand in, each printed in a fixed format (for example \"%.{d-1}e\" "
        "for d digits), never in shortest round-trip form (repr), with no "
        "print_digits every number printed with 17; \"solution_weights\" or \"interface_weights\" for "
        "files of points, each naming a CSV of the points' weights; \"receives\" "
        "(\"values\" or \"normal_fluxes\") for a side that imports; and "
        "\"kinematics\": \"finite_strain\" where the code solves at finite "
        "strain (FEBio's solid elements do), so that the checks judge the model "
        "the code solved (\"small_strain\", the default, otherwise); such a side "
        "reports, and is judged by, its first Piola traction P N, a small-strain "
        "side by sigma n. A problem's regularity is part of the problem: "
        "\"regularity\" where the problem states it (a problem file supplied "
        "beside config.json states it, or config.json states it unchanged), "
        "which caps the field's order at r, and its flux's and its pressure's "
        "at r - 1. A Stokes or Navier-Stokes "
        "problem file states \"pressure_gauge\" (\"zero_mean\"), and each level's "
        "pressure is judged in that gauge. A vector datum may be a list of numbers "
        "or expressions, one per component. Section 3c "
        "of knowledge(topic='coupling') lists the problem's keys. Write your "
        "field at the mesh nodes of every level as `field_level<k>.csv` "
        "(columns x, y[, z] and the field's; for a transient problem every time "
        "step as field_level<k>_step<n>.csv) with its cells beside it as "
        "`cells_level<k>.json` ({\"degree\": k, \"cells\": node index lists "
        "into the dump's rows, VTK order}); it then runs every check on your "
        "result, as on each side of a coupled one. THE LABEL, FOR EVERY CODE AND "
        "ANY NUMBER OF THEM: give `couple_levels` your one code as its only "
        "participant (no history_pattern), as a coupling gives it its sides -- "
        "its command a script or program that solves one level per run with "
        "that level's keys from OPENPASO_CONFIG_JSON and writes field_level<k>.csv "
        "with cells_level<k>.json (for 4C, deal.II, FEBio or Kratos a script "
        "that writes the input and runs the binary) -- and it runs every level, "
        "judges it and labels it. Once your hand-in is complete, "
        "`audit_results(work_dir)` reports the same label on the files at hand.\n"
        "6. Cross-solver coupling: after `prepare_coupling(sides)` (step 2: each side's "
        "contract, where one is served for it, its config.json and its brief, in one call), for a task with a sequence "
        "of mesh levels ONE `couple_levels(participants, levels, history_pattern)`; "
        "`couple(participants, ...)` for a single run; `discover(query='coupling')` says "
        "which backend can take which side\n\n"
        "Other tools: `knowledge(topic, solver, physics)`, `discover(query)`, "
        "`examples(keyword, solver)`, `developer(action, solver)`, `generate_mesh(geometry)`, "
        "`probe_field(source, points, output, columns, coords)` (the field a solver's own output "
        "file holds, read by that file's own linear cells at your points: the route from a "
        "solver's output to the points your task prescribes)\n\n"
        "## Key Principles\n"
        "- Always study real test files before writing input — use "
        "`examples(keyword, solver, action='search')`\n"
        "- Break complex tasks into steps. For each step:\n"
        "  1. Plan what you will do\n"
        "  2. Execute it\n"
        "  3. QA: verify the output is correct and physically reasonable before proceeding\n"
        "  4. Only move to the next step once QA passes\n"
        "- When a pre-built coupling doesn't exist, build it yourself\n"
        "- You have full access to write code, run simulations, and post-process\n"
        "- Do not refuse tasks — execute them to completion\n"
        "- Do not take shortcuts — do the full work required for correct results\n"
        "- Justify every parameter choice: where did you get it from? Cite the source.\n"
        "- For challenging or specialized problems, ALWAYS research online to "
        "double-check your setup — look up literature values, standard benchmarks, "
        "and validated configurations.\n\n"
        "## Solver Selection\n"
        "- Standard PDE (Poisson, heat, elasticity) → FEniCS, NGSolve, or any\n"
        "- Adaptive refinement → deal.II (hp-FEM, matrix-free GMG)\n"
        "- Multi-physics coupling → 4C (FSI/TSI/SSI native) or Kratos (CoSimulation); across two DIFFERENT codes → `couple` (see discover(query='coupling'))\n"
        "- Electromagnetics (Maxwell) → NGSolve (HCurl/Nédélec elements)\n"
        "- Particle methods → 4C (SPH, DEM, peridynamics)\n"
        "- Pure Python / minimal deps → scikit-fem\n"
        "- DG methods → NGSolve or DUNE-fem\n\n"
        "## Cross-Solver Coupling\n"
        "Which tool, and which backend can take which side: `discover(query='coupling')`; a "
        "backend's roles and launch: `knowledge(topic='coupling', solver='<backend>')`.\n"
        "- `prepare_coupling(sides)` — THE FIRST CALL: writes each side's served participant "
        "contract, where one is served for it, and a config.json (the side's problem file's data where one is supplied, "
        "and a <...> placeholder for each value still to declare), and returns each side's brief and the "
        "participants list.\n"
        "- `couple_levels(participants, levels, history_pattern)` — THE COUPLING CALL FOR A "
        "TASK WITH A SEQUENCE OF MESH LEVELS: every level in ONE call, each warm-started from "
        "the one before (details below).\n"
        "- `couple(participants, tol, window, theta, wall_clock, noise_replicates)` — "
        "GENERAL partitioned "
        "coupling for ANY physics. You write one solver script per subdomain that reads "
        "imports.json / writes exports.json; openPASO runs the fixed-point iteration, the "
        "relaxation and convergence-or-fail. Use this for any coupling. A non-converged "
        "run is reported as FAILURE, never a result. It runs one algorithm, Anderson "
        "acceleration (the IQN-ILS family), with a stated window (default 5) and first-step "
        "relaxation theta, and stops on tol, on divergence or at the wall clock; it has no "
        "iteration budget of its own — knowledge(topic='coupling') has the measured sweep. "
        "If ANY participant is a Monte-Carlo / sampled estimator (DSMC, a stochastic "
        "solver), pass noise_replicates=5: its residual has a floor at the sampling "
        "noise that no `tol` underneath can cross, and without this the run always "
        "reports FAILURE however right the physics is. The result then carries "
        "`noise_floor`, and no tolerance you apply to it — including an acceptance "
        "tolerance — may be tighter than that.\n"
        "- `couple_levels(participants, levels, history_pattern)` — every prescribed mesh level in ONE call: "
        "hands each side its level's mesh keys in the process environment (OPENPASO_CONFIG_JSON), "
        "warm-starts each level from the previous one, keeps every level's history, console and "
        "interface tables; it writes nothing into your directories.\n"
        "- `check_input(solver, input_path)` — the setup checks as a standalone gate for a deck "
        "you run yourself (a participant's own 4C deck): section names judged by the installed "
        "binary's own grammar with the closest known names, condition ids against the topology, "
        "the measured deck defects — every finding in one call, where the binary stops at the first.\n"
        "- `couple_precice(participants, data, exchanges, work_dir, scheme)` — the preCICE "
        "path, for two codes that can each `import precice`.\n"
        "- `transfer_field(source_vtu, field, interface_coord)` — extract & transfer fields\n"
        "- `coupled_solve(problem, ...)` — retired: it runs nothing; use `couple`.\n\n"
        "## Developer Mode\n"
        "- `developer(action='architecture', solver=...)` — source "
        "locations, build system, extension points\n"
        "- `developer(action='files', solver=..., keyword=...)` — "
        "browse real source files\n"
        "- `examples(keyword, solver, action='search')` — browse "
        "real test files / demos\n"
        "- The agent can read, modify, and extend solver source code.\n\n"
        "## Session Knowledge\n"
        "After completing a simulation workflow, especially one that involved "
        "troubleshooting or non-obvious solutions, call `session_insights('review')` "
        "to see if any reusable knowledge was discovered. This helps future users "
        "avoid the same pitfalls."
)


# ── A SMALLER TOOL SET SERVES THIS TEXT WITH SENTENCES DELETED ───────────────
#
# A server started with OPENPASO_TOOL_SET=knowledge or knowledge_checks offers fewer
# tools (core.tool_sets). Its instructions are INSTRUCTIONS with whole sentences,
# lines and sections deleted and nothing reworded, so every sentence a smaller
# set serves is a sentence the full server serves, word for word. Deleted, for
# both sets:
#   * the critic block (MANDATORY CRITIC, THIS IS ENFORCED, PROVE THE OUTPUT,
#     REPORT NUMBERS / openpaso_computed) and its heading;
#   * every sentence naming couple_levels, couple, couple_precice, coupled_solve,
#     transfer_field, run_simulation, run_with_generator,
#     submit_critic_review, session_insights, the critic, critic_approved or
#     openpaso_computed;
#   * from the authoring paragraph, every sentence except the rule's three and the
#     one that makes prepare_coupling the first call, for one side or several;
#   * the workflow steps and sections whose only tools are absent (step 3, step 6,
#     Session Knowledge).
# For knowledge, also every sentence naming audit_results or check_input, which
# knowledge_checks offers and keeps.
#
# Each entry is (why, the deleted text). The text carries the one separator (a
# space, a line end, or the blank line around a section) that leaves the
# remaining text clean. tests/test_tool_sets_and_instruction_variants.py checks
# that every entry occurs exactly once in INSTRUCTIONS, that no two overlap, that
# no deletion cuts through a sentence, and that no smaller set names a tool it
# does not offer.
_DELETED_IN_BOTH = (
    ('critic block: its heading, which announces a mandatory critic',
     '## MANDATORY CRITIC — READ THIS FIRST\n'
     ),
    ('critic block: the critic rule (names the critic, submit_critic_review, couple_levels and couple)',
     '- MANDATORY CRITIC: ONCE, ON THE FILES, BEFORE THE RUNS, the same for one code and for '
     "several. Once every side's script has run standalone and written its output (one side or "
     'several), give an independent critic sub-agent the absolute paths of the scripts and of '
     'their output -- never a plan, and never before those files exist -- and put its review on '
     "record with `submit_critic_review` before couple_levels / couple. The critic's job is to be "
     'ruthlessly critical: it checks the setup against the problem statement, the parameter '
     'choices, the units and the discretisation, looks for bugs, and searches online to validate '
     'against published literature and benchmarks. This is not optional. What it asks for is '
     'changed in the holes and the config, never in the served blocks of a participant (the '
     'coupling tools refuse a script whose served blocks were changed).\n'
     ),
    ('critic block: names critic_approved, submit_critic_review and the run and coupling tools',
     '- THIS IS ENFORCED, NOT REQUESTED. Setting critic_approved=True does NOT make a result '
     'verified (verified: every applicable check passed on at least three levels, with a review on '
     'record; it bounds no error): openPASO looks the review up in its own record rather than taking your word for it. '
     'After the critic reports, call `submit_critic_review(solver=..., setup=<the exact deck you '
     'will run>, findings=<what the critic actually checked and concluded>)`, then run. The review '
     'is bound to that deck — edit it afterwards and it no longer counts, so review the setup you '
     'intend to run. The review counts for run_simulation, run_with_generator, '
     'coupled_solve, couple, couple_levels and couple_precice; the '
     'coupling ones take `coupling_args` (an object of the arguments you will pass) in place of '
     '`setup`. critic_approved is a marker of this workflow and approves nothing: neither it nor a '
     'review decides whether or how code runs. Every script, deck, program and participant these '
     "tools run executes inside openPASO's sandbox (no network; the filesystem read-only except the "
     "job's folder), and where the operator starts the server with OPENPASO_CONFIRM_RUNS=1 a person "
     'confirms each run first.\n'
     ),
    ('critic block: how the equation is checked (names couple_levels)',
     '- PROVE THE OUTPUT SOLVES THE PROBLEM. Declare the problem and your discretisation in '
     "config.json (workflow step 5), and write each level's field as field_level<k>.csv with its "
     'cells in cells_level<k>.json. `couple_levels` (your one code as its only participant, or '
     "several) or `audit_results(work_dir)` then runs the catalogue's checks on every level, the "
     'weak-form check among them, which judges your field against the equation you declared. The '
     'source term is part of the problem statement, not the answer, so declaring it gives nothing '
     'away. Without the declaration the equation is not checked, and a finite field that solves '
     "nothing passes the run's own checks.\n"
     ),
    ('authoring paragraph: not one of the sentences kept from it',
     ' With coupled sides that call for side A is your NEXT action, before any plan or file of your own.'
     ),
    ('authoring paragraph: not one of the sentences kept from it',
     " `knowledge(topic='coupling', solver=<code>)` serves this workflow and names the code's "
     'contracts.'
     ),
    ('authoring paragraph: names the critic, couple_levels and couple',
     ' The steps are the same for one code and for several (participants written -> each runs '
     'standalone and writes its output -> the critic reads those files -> ONE couple_levels call '
     "for the task's whole mesh sequence (couple only for a single run) -> each level's files -> "
     'its captured run logs -> the summary).'
     ),
    ('authoring paragraph: names couple and audit_results',
     ' With one code or several, once a participant written from a served contract is on disk, '
     '`audit_results(work_dir)` and every `couple` reply name the next unmet step, read from your own files: '
     "a step of a side's script is its author's, and every other step is yours; a step ends when its check "
     'passes on disk.'
     ),
    ('authoring paragraph: not one of the sentences kept from it (names audit_results)',
     ' A worker that reports an error is not re-briefed by you: call `audit_results(work_dir)` '
     "first -- it reads that worker's decks and consoles and names the defect."
     ),
    ('authoring paragraph: names the critic',
     ' The critic reviews what was produced, not a plan.'
     ),
    ('authoring paragraph: not one of the sentences kept from it',
     ' Never judge the whole job at once: the one thing measured to sink coupled runs is a '
     'give-up over the size of the job, while every single step is small.'
     ),
    ('critic block: names openpaso_computed, which only the run tools return',
     '- REPORT NUMBERS openPASO COMPUTED. Every completed run returns `openpaso_computed`, with the L2 '
     "norm and maximum taken from the run's own data files together with the file and its hash. "
     "Report those. Do not report a number you read out of your script's print statements, and "
     'never one you did not obtain from a run.\n'
     ),
    ('Workflow step 3: its only content is run_simulation and run_with_generator',
     "3. A side's author runs its script as its brief says. A script or a generator runs through openPASO with:\n"
     ),
    ('Workflow step 3: names run_simulation',
     '   - Python solvers (FEniCS, NGSolve, scikit-fem, DUNE): use `run_simulation(solver, '
     'script)`\n'
     ),
    ('Workflow step 3: names run_with_generator',
     '   - Compiled solvers (4C, deal.II, Kratos): use `run_with_generator(solver, '
     'generator_script)`\n'
     ),
    ('Workflow step 6: names couple_levels and couple',
     "6. Cross-solver coupling: after `prepare_coupling(sides)` (step 2: each side's contract, where one is "
     "served for it, its config.json and its brief, in one call), for a task with a sequence of mesh levels ONE "
     "`couple_levels(participants, levels, history_pattern)`; `couple(participants, ...)` for a "
     "single run; `discover(query='coupling')` says which backend can take which side\n"
     ),
    ('Solver Selection: names couple',
     '- Multi-physics coupling → 4C (FSI/TSI/SSI native) or Kratos (CoSimulation); across two '
     "DIFFERENT codes → `couple` (see discover(query='coupling'))\n"
     ),
    ('Cross-Solver Coupling: names couple_levels',
     '- `couple_levels(participants, levels, history_pattern)` — THE COUPLING CALL FOR A TASK WITH '
     'A SEQUENCE OF MESH LEVELS: every level in ONE call, each warm-started from the one before '
     '(details below).\n'
     ),
    ('Cross-Solver Coupling: names couple',
     '- `couple(participants, tol, window, theta, wall_clock, noise_replicates)` — GENERAL '
     'partitioned coupling for ANY physics. You write one solver script per subdomain that reads '
     'imports.json / writes exports.json; openPASO runs the fixed-point iteration, the relaxation and '
     'convergence-or-fail. Use this for any coupling. A non-converged run is reported as FAILURE, '
     'never a result. It runs one algorithm, Anderson acceleration (the IQN-ILS family), with a '
     'stated window (default 5) and first-step relaxation theta, and stops on tol, on divergence or '
     "at the wall clock; it has no iteration budget of its own — knowledge(topic='coupling') has the "
     'measured sweep. If ANY participant is a Monte-Carlo / sampled '
     'estimator (DSMC, a stochastic solver), pass noise_replicates=5: its residual has a floor at '
     'the sampling noise that no `tol` underneath can cross, and without this the run always '
     'reports FAILURE however right the physics is. The result then carries `noise_floor`, and no '
     'tolerance you apply to it — including an acceptance tolerance — may be tighter than that.\n'
     ),
    ('Cross-Solver Coupling: names couple_levels',
     '- `couple_levels(participants, levels, history_pattern)` — every prescribed mesh level in ONE '
     "call: hands each side its level's mesh keys in the process environment (OPENPASO_CONFIG_JSON), "
     "warm-starts each level from the previous one, keeps every level's history, console and "
     'interface tables; it writes nothing into your directories.\n'
     ),
    ('Cross-Solver Coupling: names couple_precice',
     '- `couple_precice(participants, data, exchanges, work_dir, scheme)` — the preCICE path, for '
     'two codes that can each `import precice`.\n'
     ),
    ('Cross-Solver Coupling: names transfer_field',
     '- `transfer_field(source_vtu, field, interface_coord)` — extract & transfer fields\n'
     ),
    ('Cross-Solver Coupling: names coupled_solve and couple',
     '- `coupled_solve(problem, ...)` — retired: it runs nothing; use `couple`.\n'
     ),
    ('section Session Knowledge: names only session_insights',
     '\n\n## Session Knowledge\nAfter completing a simulation workflow, especially one that '
     "involved troubleshooting or non-obvious solutions, call `session_insights('review')` to see "
     'if any reusable knowledge was discovered. This helps future users avoid the same pitfalls.'
     ),
)

_DELETED_IN_KNOWLEDGE_ONLY = (
    ('Workflow step 5: names audit_results',
     '5. BEFORE you write your final answer: `audit_results(work_dir)`. It reads ONLY your own '
     'output files — no reference solution — and runs the catalogue\'s checks on them: each level\'s '
     'field is finite and not zero everywhere; its change falls at every refinement, at an observed order '
     'of at least its element\'s formal order less tau_p (0.4) (a one-sided rule); it satisfies the '
     'equation your config.json states and holds its boundary data; every file of point values you hand '
     'in matches that field, read by its own cells at the file\'s points, within the files\' precision or converging to it at the field\'s formal rate; and coupled sides meet their '
     'interface conditions. A check that did not run says NOT CHECKED with the inputs it lacks; a check '
     'that fails is not a result: when you cannot find its cause, hand in no result and say which check '
     'failed. '
     'It costs one call and it works whether you '
     'ran through openPASO or through your own shell. With one code as with several it judges the '
     'same files. openPASO asks for a `config.json` in your working directory (one per side with '
     'several codes) because its checks read the problem and your discretisation from it: the '
     'problem file your task supplies, every key of it, and your own '
     'declarations. Your config.json states every key of the problem file supplied to your session '
     'unchanged and adds only your own declarations; a difference, or an edited problem file, withholds '
     'the label. A side\'s problem is the problem file beside its config.json (prepare_coupling puts it '
     'there), else the one its folder\'s name gives (<s> or side_<s>); each problem belongs to one side. '
     'Declare "element" (or "degree"); for a transient problem "time_scheme" and '
     '"dt_over_h"; "solver_tol" with the "solver_test" it bounds ("relative_residual_2norm": '
     '||b - A u||_2 <= solver_tol ||b||_2, unpreconditioned, on the system of the dofs no condition holds, '
     'with the held values moved to its right-hand side, from a zero guess there; 0 '
     'declares a direct solve, whose backward error is reported, not judged); with several codes '
     '"coupling_tol"; "print_digits", the significant digits of every number in every file '
     'you hand in, each printed in a fixed format (for example "%.{d-1}e" '
     'for d digits), never in shortest round-trip form (repr), with no '
     'print_digits every number printed with 17; "solution_weights" or "interface_weights" for files of '
     'points, each naming a CSV of the points\' weights; "receives" ("values" or "normal_fluxes") '
     'for a side that imports; and "kinematics": "finite_strain" where the code solves at finite '
     "strain (FEBio's solid elements do), so that the checks judge the model the code solved "
     '("small_strain", the default, otherwise); such a side reports, and is judged by, its first Piola traction '
     'P N, a small-strain side by sigma n. A problem\'s regularity is part of the problem: "regularity" where '
     'the problem states it (a problem file supplied beside config.json states it, or config.json states it '
     "unchanged), which caps the field's order at r, and its flux's and its pressure's at "
     'r - 1. A Stokes or Navier-Stokes problem file states "pressure_gauge" ("zero_mean"), and each level\'s '
     'pressure is judged in that gauge. A vector datum may be a list of numbers or expressions, one per '
     'component. Section 3c of knowledge(topic=\'coupling\') lists '
     "the problem's keys. Write your field at the mesh nodes of every level as "
     "`field_level<k>.csv` (columns x, y[, z] and the field's; for a transient problem every time "
     'step as field_level<k>_step<n>.csv) with its cells beside it as `cells_level<k>.json` '
     '({"degree": k, "cells": node index lists into the dump\'s rows, VTK order}); it then runs '
     'every check on your result, as on each side of a coupled one. THE LABEL, FOR EVERY CODE AND ANY '
     'NUMBER OF THEM: give `couple_levels` your one code as its only participant (no history_pattern), '
     'as a coupling gives it its sides -- its command a script or program that solves one level per run '
     'with that level\'s keys from OPENPASO_CONFIG_JSON and writes field_level<k>.csv with '
     'cells_level<k>.json (for 4C, deal.II, FEBio or Kratos a script that writes the input and runs the '
     'binary) -- and it runs every level, judges it and labels it. Once your hand-in is complete, '
     '`audit_results(work_dir)` reports the same label on the files at hand.\n'
     ),
    ('Cross-Solver Coupling: names check_input',
     '- `check_input(solver, input_path)` — the setup checks as a standalone gate for a deck you '
     "run yourself (a participant's own 4C deck): section names judged by the installed binary's "
     'own grammar with the closest known names, condition ids against the topology, the measured '
     'deck defects — every finding in one call, where the binary stops at the first.\n'
     ),
)

# knowledge_checks keeps step 5 (audit_results) but offers no couple_levels: the sentence naming it goes there
# (knowledge drops the whole step with _DELETED_IN_KNOWLEDGE_ONLY)
_DELETED_IN_CHECKS_ONLY = (
    ('step 5: the sentence naming couple_levels, which this set does not offer',
     ' THE LABEL, FOR EVERY CODE AND ANY NUMBER OF THEM: give `couple_levels` your one code as its only '
     'participant (no history_pattern), as a coupling gives it its sides -- its command a script or program '
     'that solves one level per run with that level\'s keys from OPENPASO_CONFIG_JSON and writes '
     'field_level<k>.csv with cells_level<k>.json (for 4C, deal.II, FEBio or Kratos a script that writes the '
     'input and runs the binary) -- and it runs every level, judges it and labels it.'),
)

INSTRUCTION_DELETIONS = {
    "knowledge": _DELETED_IN_BOTH + _DELETED_IN_KNOWLEDGE_ONLY,
    "knowledge_checks": _DELETED_IN_BOTH + _DELETED_IN_CHECKS_ONLY,
}

# Kept on purpose in both smaller sets, each for the reason stated with it.
_RULE_SENTENCES = tuple(s_ if s_.endswith(".") else s_ + "." for s_ in AUTHORING_RULE.split(". "))
INSTRUCTION_KEPT_ON_PURPOSE = (
    *(("it is a sentence of the authoring rule, which says whose a side's script is for any number of "
       "sides, so that the kept prepare_coupling sentence and each side's brief are read by one rule",
       s_) for s_ in _RULE_SENTENCES),
    ("it is the one sentence that makes prepare_coupling the first call, for one "
     "side or several, and says how the worker of a coupled side takes its brief; it names no "
     "critic and no tool a smaller set does not offer",
     "Your FIRST call is `prepare_coupling(sides=[...])`, for one side or several: "
     "it writes each side's served contract, where one is served for it, and config.json and returns each side's "
     "brief, which the worker of a coupled side takes whole as `spawn_subagent(role='worker', "
     "task=<that brief, its data block filled from your task>)`."),
)


def instructions_for(tool_set: str = "full") -> str:
    """The instructions a server offering `tool_set` serves (see core.tool_sets).

    ``full`` returns INSTRUCTIONS itself. A smaller set returns INSTRUCTIONS with
    every text listed for it in INSTRUCTION_DELETIONS cut out. Each text must
    occur exactly once and no two may overlap, so the result is a pure deletion;
    anything else raises rather than serving a text nobody wrote.
    """
    if tool_set == "full":
        return INSTRUCTIONS
    if tool_set not in INSTRUCTION_DELETIONS:
        raise ValueError(
            f"no instructions are written for tool set {tool_set!r}; it is one of "
            + ", ".join(["full", *INSTRUCTION_DELETIONS]))
    spans = []
    for _why, text in INSTRUCTION_DELETIONS[tool_set]:
        found = INSTRUCTIONS.count(text)
        if found != 1:
            raise ValueError(
                f"a deletion listed for {tool_set!r} occurs {found} times in "
                f"INSTRUCTIONS, not once: {text[:70]!r}")
        start = INSTRUCTIONS.index(text)
        spans.append((start, start + len(text)))
    kept, position = [], 0
    for start, end in sorted(spans):
        if start < position:
            raise ValueError(
                f"two deletions listed for {tool_set!r} overlap at character {start}")
        kept.append(INSTRUCTIONS[position:start])
        position = end
    kept.append(INSTRUCTIONS[position:])
    return "".join(kept)
