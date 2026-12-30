# Security policy

## Reporting a vulnerability

Please report a vulnerability privately, through GitHub's private vulnerability reporting: open the
[Security tab of open-PASO/openPASO](https://github.com/open-PASO/openPASO/security) and choose **Report a
vulnerability**. Do not open a public issue, pull request or discussion for it.

Say which version you looked at, what an attacker can do, and how to reproduce it (a tool call, a file, the steps).
The maintainers confirm the report, work out the fix in a private fork, publish a GitHub security advisory with the
fixed release, and credit you there if you wish. Fixes go into the latest release.

## Threat model

openPASO is an MCP server: an AI client calls its tools, and the tools let the model write and run simulation code.

- **Trusted:** the operator, who installs openPASO, starts the server and sets its environment; the installed solvers
  and the files openPASO ships.
- **Untrusted:** everything the AI model writes. Its words can be steered by text it reads (prompt injection: a
  shared input file, a web page, a document with hidden instructions), so every tool argument is treated as an
  attacker's: scripts, decks, programs, coupling participants, expressions, paths and names.
- **Protected:** the user's files and credentials (the home directory), the network, the user's environment
  variables (tokens, keys), and the machine beyond the job's own folder, now and later (no write that runs code
  afterwards, such as `~/.bashrc` or a module on a Python path).
- **Not protected:** the correctness of a result against a model that wants to deceive (a model's own run can print
  anything; openPASO's checks and labels judge what the files show), the CPU, memory and disk a run uses inside its
  limits, and defects of the kernel, of bubblewrap or of the libraries that parse result files.

## What the server does

- **Sandbox.** Every process openPASO starts for the model runs under bubblewrap on Linux: read-only filesystem with
  the job's work folder the one writable place, the home hidden (what a backend needs from it bound back read-only,
  each bind derived from the backend paths openPASO discovered and named in the tool's result), no network (loopback
  only), its own PID namespace, an environment built from an allowlist plus the backend's own variables, and the
  existing time limits. Without bubblewrap, or on a platform other than Linux, openPASO refuses to run model code and
  says how to install bubblewrap.
- **Expressions** the model passes are read by an AST reader that admits numbers, names, arithmetic and a stated list
  of math functions; nothing the model writes is evaluated as code in the server.
- **Paths** a tool takes from the model must lie under the roots that tool may use: writes under the output roots
  only, reads also from openPASO's own data and the solver trees it knows.
- **Installation and fetching** take packages, URLs and repositories only from openPASO's fixed catalogue; builds of
  a source run in the sandbox.
- **critic_approved** is a marker of the critic workflow and approves nothing.

[docs/security.md](docs/security.md) has the details and the audit of every tool.

## The operator's settings

Both are read once, when the server starts; the model reaches neither.

- `OPENPASO_SANDBOX=off` turns the sandbox off. Model code then runs as the user, and every result says that it ran
  without a sandbox. Use it only where the model's input is trusted.
- `OPENPASO_CONFIRM_RUNS=1` makes each tool that runs model code ask a person first, through MCP elicitation, showing
  what will run. The run goes ahead only on a yes; a client that cannot ask, or a person who declines, stops it.
