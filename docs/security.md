# Security

openPASO lets an AI model write and run simulation code. The model's words can be steered by text it reads (a shared
file, a web page, a document with hidden instructions: prompt injection), so everything the model writes is treated
as untrusted. This page states what the server does about it, the two settings an operator has, and every place
where a tool argument reaches a process, an evaluation, a read or a write. Report a vulnerability as
[SECURITY.md](https://github.com/open-PASO/openPASO/blob/main/SECURITY.md) describes.

## What protects the user

**The sandbox.** Every process openPASO starts for the model runs under
[bubblewrap](https://github.com/containers/bubblewrap) on Linux (`src/core/sandbox.py`): a generator script, a
`run_simulation` script, deck or program, each coupling participant, a monolithic reference solve, the import checks
of `fill_hole`, a source build and the smoke tests.

- The filesystem is read-only. The job's own work folder is the one writable place (a source build also gets its
  source tree).
- The user's home is hidden behind an empty, read-only tmpfs, and so are `/home`, `/root`, `/media`, `/mnt` and
  `/run` (which holds the D-Bus session bus and agent sockets). `/tmp` and `/var/tmp` are private to the sandbox and
  vanish with it; the process gets its own home there.
- What a backend needs from the hidden folders is bound back read-only, and each bind is derived, never listed: the
  interpreter a backend's finder discovered and what that interpreter reports as its prefix and import path, the
  solver binary with its install folder and its ELF library run path, the deal.II tree, openPASO's own package and
  data, the participant library copy, and the search paths of the server's own environment (`PATH`,
  `LD_LIBRARY_PATH`, `PYTHONPATH`). A path the model supplies never becomes a bind. Every bind is named, with its
  reason, in the result of the tool call that started the process (a `sandbox` key in a JSON result, a closing
  `SANDBOX:` line in a text result).
- There is no network: a private network namespace with loopback only, so a single-host MPI run still works. The
  participants of one preCICE coupling run together in one sandbox, because they meet over loopback.
- The process has its own PID namespace, no capabilities and no controlling terminal, and dies with the server.
- Its environment is an allowlist of the server's variables (locale, `PATH`, library and Python paths, thread and MPI
  settings, the backends' own `FENICS_*`, `DUNE_*`, `FOURC_*` ... variables) plus the variables the backend or the
  coupling participant sets itself. A name holding TOKEN, SECRET, PASSWORD, CREDENTIAL, API KEY or AUTH never passes.
- The existing time limits stay.

Where bubblewrap is missing or cannot create its namespaces, or on a platform other than Linux, openPASO refuses to
run model-written code and says why and how to install bubblewrap (`apt install bubblewrap`, `dnf install
bubblewrap`, `pacman -S bubblewrap`, `zypper install bubblewrap`).

**Expressions are read, never run.** An expression the model passes (a source term, a coefficient, an exact solution,
a residual term, a value in a `config.json`) is read by one AST reader (`src/core/safe_expr.py`) that admits only
numbers, names, arithmetic and calls of a stated list of math functions, bounded in length, size, depth and integer
powers. It builds the sympy object or the number without `eval`, `exec`, `sympify`, `parse_expr`, `lambdify` or an
import of model text; the catalogue's own expressions read exactly as before, and the numeric functions that replace
`lambdify` give its values to the last bit.

**Paths stay under their roots.** Every path a tool takes from the model is resolved, symbolic links followed, and
must lie under the roots that tool may use (`src/core/path_rules.py`). Writes go under the output roots only:
`OPENPASO_OUTPUT_DIR`, `OPENPASO_COUPLING_DIR`, `OPENPASO_MESH_DIR`, `OPENPASO_BENCHMARK_DIR` (each defaulting to its
folder in the install) and the session's working directory when the operator declares one (`OPENPASO_CELL_WORKDIR`).
Reads come from those, from openPASO's own package, data and state folder, and from the solver source and test trees
openPASO knows. Anything else is refused with the reason. A job's folder (`job_name`) lies strictly below the output
root.

**Installation and fetching use the fixed catalogue.** `setup_backend` runs only the pip and conda commands of its
own route catalogue for a backend in it; sources are cloned only from the repository URLs of the source catalogue;
no text of the model becomes a package name, URL, git argument or shell word. A build of a source tree runs in the
sandbox (without network); fetching runs outside it, from the fixed list only.

**critic_approved approves nothing.** It is a marker of the critic workflow, set by the model and recorded with the
run. A result's label comes from openPASO's own record of a critic review; neither the flag nor the review decides
whether or how code runs.

## The operator's two settings

Both are read once, when the server starts; no tool argument reaches them.

| Setting | Effect |
|---|---|
| `OPENPASO_SANDBOX=off` | Turns the sandbox off: model code runs as the user, with the user's files, network and environment. Every result then says that its processes ran without a sandbox. Use it only where the model's input is trusted. |
| `OPENPASO_CONFIRM_RUNS=1` | Before each run of model code (`run_simulation`, `run_with_generator`, `couple`, `couple_levels` once for all levels, `couple_precice`), the tool asks a person through MCP elicitation, showing the tool, the solver, the work folder, the sandbox and the text that will run. It runs only on a yes, and refuses when the client cannot ask or the person declines. Off by default: the sandbox is the boundary, and clients show each tool call. |

## What changes for users

- Model code needs bubblewrap on Linux (or the operator's `OPENPASO_SANDBOX=off`).
- A tool writes only under the output roots. Until 1.4.0 the whole home directory was allowed when no session
  directory was declared; set `OPENPASO_OUTPUT_DIR` (or `OPENPASO_CELL_WORKDIR`) to the folder you work in.
- A run sees no network: a script that downloads data or packages while it runs fails. A source build that downloads
  during the build fails too.
- A run starts with an empty home: caches a backend fills while it runs (FEniCSx's form compiler, DUNE-fem's dune-py,
  matplotlib's font list) start empty each run and vanish with it. DUNE-fem builds its dune-py afresh in every run,
  which adds minutes to the first solve of each run. Packages installed with `pip install --user` are not on the
  sandboxed interpreter's path.
- The sandbox has a minimal `/dev` (null, zero, random, urandom, tty, shm): GPU devices are not visible to a run.
- A solver binary, a deal.II tree or a source repository inside an output root is not used: openPASO does not run
  what a model could have written there. Keep the installs outside the output folders.
- An expression in a problem file or a tool argument is read with the stated math functions only (sin, cos, tan,
  their inverses and hyperbolic forms, exp, log, sqrt, cbrt, abs, sign, floor, ceiling, min, max, erf, erfc,
  Heaviside, and pi, E); attribute access, strings and other functions are refused.

## Audit: every tool, each path from its arguments, and its fix

"Process" is a process started with the argument's content, "eval" an evaluation in the server, "read" and "write"
a file access at a path the argument names.

| Tool | Arguments that reach | Path | Fix |
|---|---|---|---|
| `run_with_generator` | `generator_script` | process: openPASO's Python runs it | sandbox; refused without one; person's confirmation if the operator asks |
| | `solver` | process: the solver on the generated input | sandbox (each backend's run) |
| | `job_name` | write: `<output>/<job_name>` | resolved strictly below the output root |
| `run_simulation` | `input_content`, `input_path` | process: the backend's interpreter, solver or compiler (deal.II cmake, make, program; 4C solver and post_processor) | sandbox for all nine backends; refused without one; confirmation |
| | `input_path` | read | read roots |
| | `job_name` | write | strictly below the output root |
| `couple` | `participants[].command` | process each iteration (and the interface probe) | sandbox per participant |
| | `participants[].work_dir` | write | output roots (and the task tree when declared) |
| | `monolithic.command`, `monolithic.work_dir` | process, write | sandbox; output roots |
| | `history_path` | write | output roots |
| | config data (`pde_sources`, sides' `config.json`) | eval | AST reader |
| `couple_levels` | `participants`, `levels` | process per level (and `couple` per level) | sandbox; one confirmation for all levels |
| | `participants[].work_dir` | write | output roots |
| `couple_precice` | `participants[].command`, `extra_env` | process | all participants in one sandbox (loopback only); `extra_env` a JSON object of strings, passed into it |
| | `work_dir` | write | output roots |
| `coupled_solve` | all | none (retired, runs nothing) | none needed |
| `prepare_coupling` | `sides[].work_dir` | write: contracts and `config.json` | output roots |
| `write_participant_contract` | `path` | write | output roots (the home-directory fallback removed) |
| `fill_hole` | `path` | read, write | output roots |
| | `code` | process: import checks of the filled code in the side's interpreter | sandbox; module and name checked as identifiers; `importlib` in place of `exec` |
| `check_input` | `input_path` | read | read roots |
| | `input_content` | eval: deck functions, material conversions | AST reader; integer powers bounded in the deck checks' own walkers |
| `audit_results`, `couple_levels`, `check_input` (the 4C deck check) | a side's `config.json` `"fourc_bin"`, `"fourc_ld"` (and a `config.json` in the server's working folder, read by the participant library's deck builder) | process: `<binary> -p` with that library path, to read 4C's grammar | in the server, `4C -p` runs in the sandbox (a planted program or library ran as the user before) |
| `audit_results` | `work_dir` | read | read roots |
| | the result's `config.json` data | eval | AST reader |
| `visualize` | `work_dir` | read | read roots |
| | `field` | write: `plot_<field>.png` | output roots, the final file path checked |
| `transfer_field` | `source_vtu` | read | read roots |
| | `output_path`, `field_name` | write | output roots, the final file path checked |
| `probe_field` | `source`, `points` | read | read roots |
| | `output` | write | output roots |
| `generate_mesh` | `output_dir`, `geometry` | write | output roots, the final file path checked |
| | `params` | gmsh in the server, numbers only | unchanged |
| `write_fourc_deck` | `path` | write | output roots (the home-directory fallback removed) |
| `session_insights` | `path` | read | read roots |
| `submit_critic_review` | `setup`, `coupling_args` | read: files the setup names, hashed for the review digest | a path outside the read roots is recorded as not read, without a look at it |
| `developer` | `solver`, `keyword` | read: a file listing | `solver` must name a backend folder (it could climb out before); `keyword` already confined |
| `setup_backend` | `solver`, `route` | process: pip or conda; clone and build | commands only from the fixed route catalogue (outside the sandbox: they need the network); clone only from the fixed URLs; the build in the sandbox; smoke tests in the sandbox |
| `rediscover_backends` | `confirm` | process: discovery probes with fixed content | fixed content; they find the paths the binds derive from. A binary, deal.II tree or source repository that lies in an output root (a folder the model writes) is never run, configured or read by git outside the sandbox, even where a variable names it (before, a planted file there could be run by a finder) |
| `discover`, `setup_backend`, every run tool | (none directly) | process: the availability probes of the backends | the same guard on what the probes run |
| `discover`, `knowledge`, `examples`, `prepare_simulation`, `reload_catalog` | names and keywords | read: openPASO's knowledge and the known test trees (a keyword is a substring filter, not a path) | none needed |
| `verify_pde_consistency`, `verify_interface_flux` | all | none (retired, arguments not read) | none needed |

The tools of `tools.simulation`, `tools.workflows`, `tools.developer`, `tools.visualization` and
`tools.examples_search` are not registered by the server; their dangerous paths got the same rules all the same
(the legacy `run_with_generator` and `run_simulation` run in the sandbox with a confined job folder;
`read_solver_test_file` stays in its test tree).

### Processes with fixed content of openPASO's own

These start outside the sandbox, on paths openPASO discovered, with text of openPASO's own, and each is named in
`tests/test_security_structure.py`: the discovery, availability and version probes of the backends (they find the
paths the sandbox's binds are derived from), bubblewrap's own self-test and the interpreter probe of the sandbox,
`4C -p` in the participant library when it runs inside a sandboxed participant already (in the server it goes
through the sandbox), git metadata of openPASO's own repository and of discovered source trees, the pip and conda commands of the
setup catalogue and the clone of a catalogue URL (both need the network), the operator's command line (`openpaso`
CLI), and the shell-command import probe, which asks only an interpreter openPASO discovered (never one a command
activates) for a fixed module, from the root folder.

### Residual risks, stated

- A path is checked, then used: a process running at the same moment could swap a component of a path inside its
  own work folder for a link between the check and the use.
- Result files the model's process wrote are parsed in the server (VTU, XDMF, CSV, JSON readers); a parser defect in
  one of those libraries is outside this fix.
- With `OPENPASO_SANDBOX=off` nothing here protects the user.
