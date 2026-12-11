# Follow-up evaluation: held-out problem types and more AI models

This branch holds a follow-up study (master thesis) to the paper "openPASO: an open platform for agentic simulation
that can bridge between codes". The design below is a draft of December 2026; the list of held-out problem types is
still to be agreed with the supervisors. This branch is not merged into `main`.

## What the study measures
openPASO release 1.4.0 ([10.5281/zenodo.25021607](https://doi.org/10.5281/zenodo.25021607)), the version the paper
evaluated and the base of this branch, is tested unchanged: every AI model runs every problem once with and once without
openPASO. There are no development runs, so openPASO's own code stays as released; only the evaluation instrument (task
builder, grader, evaluation software) is extended. Three questions:
1. Does the gain with openPASO carry over to many more AI models, frontier models of several series included?
2. Does it carry over to problem types that openPASO was never developed on?
3. Does it depend on the sampling temperature (temperature ablation)?

## Protocol: the paper's, unchanged
As in the paper's evaluation (archive: [10.5281/zenodo.25021649](https://doi.org/10.5281/zenodo.25021649)):
manufactured solutions drawn from a committed secret and sealed until grading; the same grader (evidence of execution
from the evaluation software's record; five outcomes; observed order of at least p_theory - 0.4 between the two finest
meshes; error falling at every refinement; relative error on the finest mesh below 0.05; agreement of both sides over
the whole interface for multi-code problems); every task text names the code(s), prescribes element, meshes and output
files, and states the grading rules with their numbers, the same with and without openPASO; 90 minutes per run; lost runs
repeated on the same instance with a new seed; three instances per problem type; a cluster bootstrap over problem types,
an exact sign-permutation test and Holm's correction.

## Problems: 62 types
- **Development types (22):** the paper's S1-S16 and C1-C6, on fresh instances.
- **Held-out types (40):** never used in openPASO's development. Each is a sibling of a paper type that changes one
  axis beyond the source term, so that a drop in the rate can be traced to that axis: B boundary conditions,
  A anisotropy or material, F combination of fields, G geometry or dimension, T time dependence, O a new operator term.
  Their manufactured solutions do not vanish on the boundary; the boundary data (Dirichlet values, fluxes, tractions,
  Robin data, a prescribed mean) are derived from them and stated in the task text. The multi-code types use only code
  pairings that did not occur in development; H40 couples three codes.

| ID | Code(s) | Sibling of | Axis | Change |
|---|---|---|---|---|
| H1 | FEniCSx | S1 | B | nonlinear diffusion, non-zero Dirichlet on two edges, Robin on the other two |
| H2 | FEniCSx | S2 | B | nearly incompressible solid, clamped on three edges, traction on the fourth |
| H3 | FEniCSx | S1 | G | nonlinear diffusion on an L-shaped domain |
| H4 | FEniCSx | C1 | F | steady thermoelasticity (temperature and displacement) in one code |
| H5 | deal.II | S3 | A | diffusion with a full tensor whose principal axes rotate in space |
| H6 | deal.II | S4 | B | 3-D elasticity, clamped bottom, tractions on the other faces |
| H7 | deal.II | S3 | T | transient diffusion with time-dependent Dirichlet data |
| H8 | deal.II | S3 | G | diffusion on a ring, Dirichlet inside, Robin on the outer circle |
| H9 | 4C | S5 | B | transient heat, time-dependent heat flux on one edge, non-zero Dirichlet elsewhere |
| H10 | 4C | S6 | B | nearly incompressible solid with traction on one edge |
| H11 | 4C | C1 | F | steady thermoelasticity in 4C alone (one code, two fields) |
| H12 | 4C | S5 | G | transient heat in a 3-D box |
| H13 | NGSolve | S7 | B | anisotropic diffusion with flux data on the whole boundary and a prescribed mean value |
| H14 | NGSolve | S8 | B | Navier-Stokes: inflow profile, no-slip walls, outflow traction |
| H15 | NGSolve | S7 | G | anisotropic diffusion on a ring, curved quadratic elements |
| H16 | NGSolve | S7 | O | Helmholtz-type equation (-div grad u - k^2 u = f) with a Robin boundary |
| H17 | scikit-fem | S9 | B | Stokes: inflow, no-slip walls, outflow traction |
| H18 | scikit-fem | S10 | B | plate with two clamped and two simply supported edges (prescribed moment) |
| H19 | scikit-fem | S15 | A | plane-strain elasticity of a rotated orthotropic material |
| H20 | scikit-fem | S9 | T | transient Stokes from rest with time-dependent inflow |
| H21 | Kratos | S11 | B | 3-D elastic box with traction on one face |
| H22 | Kratos | S12 | B | diffusion in a disk with a Robin (convective) boundary |
| H23 | Kratos | S12 | T | transient heat conduction on a rectangle |
| H24 | Kratos | S14 | O | convection-diffusion with a variable, divergence-free velocity field |
| H25 | DUNE-fem | S13 | A | rotated full anisotropy (off-diagonal terms) and a Robin edge |
| H26 | DUNE-fem | S14 | B | DG advection-diffusion: Dirichlet inflow, flux outflow, variable velocity |
| H27 | DUNE-fem | S13 | F | two species with linear cross-reaction, one code |
| H28 | DUNE-fem | S13 | G | orthotropic diffusion in a 3-D box |
| H29 | FEBio | S15 | B | traction on one edge, non-zero displacement on another |
| H30 | FEBio | S15 | A | orthotropic elastic material |
| H31 | FEBio | S16 | T | viscoelastic solid under a traction ramped in time |
| H32 | FEBio | S15 | F | biphasic (solid and pore pressure), small strain |
| H33 | FEniCSx <-> NGSolve | C2 | T | transient two-material heat conduction |
| H34 | deal.II <-> DUNE-fem | C2 | G | two-material conduction in 3-D |
| H35 | 4C <-> FEBio | C6 | new code | two-material plane-strain elasticity with FEBio in a coupling |
| H36 | Kratos <-> scikit-fem | C5 | B | two-material conduction, non-zero outer Dirichlet and a flux edge |
| H37 | NGSolve <-> DUNE-fem | C4 | A | conduction across two materials with rotated full tensors |
| H38 | FEniCSx <-> Kratos | C1 | F+B | thermoelasticity with traction on the outer boundary |
| H39 | deal.II <-> 4C | C3 | B | reaction-diffusion coupled to diffusion, Robin outer boundary |
| H40 | Kratos / FEniCSx / DUNE-fem | C2 | n = 3 | three-material conduction strip, three codes, two interfaces |

## AI models (14, through OpenRouter)
| Series | Models |
|---|---|
| Claude | claude-haiku-5.5, claude-sonnet-5.5, claude-opus-5.5, claude-fable-5.2 |
| OpenAI | gpt-6-luna, gpt-6.2-sol, gpt-6.2-astra |
| Qwen (the paper's) | qwen3.5-27b, qwen3.5-122b-a10b, qwen3.5-397b-a17b |
| Google | gemini-4-carbon |
| DeepSeek | deepseek-v4.1-flash |
| Z.ai | glm-5.4 |
| Moonshot | kimi-k3.1-pro |

The provider of each model is pinned and recorded. Prompt caching is used wherever the provider offers it, the same in
both conditions.

## Sampling settings and temperature ablation
The Claude and OpenAI models accept no temperature. One rule for every model and both conditions: the sampling settings
that its vendor recommends (set explicitly where the model accepts them), the reasoning budget capped at 4,000 tokens per
reply as in the paper wherever the interface allows it, helper agents as the main agent, every value recorded in the
run's ledger.

The temperature ablation is part of the study and fixed before the runs, with and without openPASO alike:
- (a) Link to the paper: the three Qwen3.5 models also at temperature 0.2, the paper's value, on the first instance of
  every problem type (62 types x 2 conditions = 124 runs per model), compared on the same instances with their runs at
  the vendor's setting.
- (b) Temperature sweep: DeepSeek V4.1 Flash, the least expensive model that accepts a temperature, on the full design
  (372 runs) at each of the temperatures 0, 0.6 and 1.0, beside its run at the vendor's setting.
Both report the rate with and without openPASO and the gain per temperature, with the statistics of the main study.

## Running in stages
The models run in stages, cheapest first, so that a provider outage or an exhausted credit stops one stage, not the
study: (0) pilot; (1) claude-haiku-5.5, gpt-6-luna, deepseek-v4.1-flash and the three Qwen3.5 models, with the
temperature ablation; (2)
claude-sonnet-5.5, gpt-6.2-sol, gemini-4-carbon, glm-5.4, kimi-k3.1-pro; (3) claude-opus-5.5, claude-fable-5.2,
gpt-6.2-astra. Before each stage the remaining credit is checked against the stage's projected cost. During the runs the
share of input tokens read from the provider's cache, the cost per model against its ceiling, and provider errors are
watched; a model whose cache share drops or whose cost reaches its ceiling is paused and reported, and its lost runs are
repeated under the paper's rule.

## Work packages
1. Held-out definitions written, agreed and sealed (hash committed) before anything runs; task builder extended to
   solutions that do not vanish on the boundary and to the three-code strip; the source-term check extended to the
   boundary data; the grader generalized to three subdomains without changing any rule.
2. Evaluation software for the new providers (caching, reasoning settings, models without a temperature), the same in
   both conditions.
3. Pilot: one instance per type with two inexpensive models, and a token and cache probe of every other model on five
   types; pilot instances are discarded; only the instrument may change, never openPASO; then the instrument is frozen.
4. Evaluation in the stages above, the temperature ablation in stage 1; grading; release of the secrets.
5. Analysis: per model and condition as in the paper; the gain on held-out against development types; per axis; per
   series; the gain per temperature; costs.
6. Writing.

## Rules of this branch
- openPASO's own code (`src/`) stays at release 1.4.0; changes to the evaluation software are the same in both
  conditions and recorded.
- No API key, secret, sealed solution or held-out instance is ever committed; sealed material stays outside the
  repository until it is released after grading.
