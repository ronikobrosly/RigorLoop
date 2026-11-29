# Security Policy

## Supported versions

Only the latest release on PyPI is supported with fixes.

## Reporting a vulnerability

Please report vulnerabilities privately via GitHub security advisories:
**Security → Report a vulnerability** on this repository. Do not open a public
issue for anything exploitable.

## Things you should know before running RigorLoop

RigorLoop **executes generated code**. Candidate solutions produced by agents
run as subprocesses on your machine with your user's permissions. The
built-in mitigations are guardrails against runaway or careless code, **not a
security boundary**:

- each candidate script runs from a copy in a fresh, empty temporary
  directory (its working directory), never from inside the run directory
  that holds the dev/validation/test split files;
- Python runs in isolated mode (`-I`: no `PYTHONPATH`, no user site-packages,
  no script-directory imports) with UTF-8 forced;
- the environment is reduced to `PATH`, `HOME`/`TMPDIR` (pointing at the temp
  directory) and locale variables — no API keys, tokens, or project paths
  from your shell are passed through;
- a hard timeout kills the script's whole process group (including anything
  it spawned), and anything still running when the script exits is killed too;
- stdout is capped in bytes while the script runs, and stdin is a file, so a
  script can neither flood memory nor deadlock the harness.

What these do **not** stop: a script can still read and write any file your
user can (including, if it searches the filesystem for them, your examples
file and run directories), open network connections, and use as much CPU and
memory as the OS allows until the timeout. If your threat model includes
actively malicious generated code, run RigorLoop inside a container or VM.
OS-level sandboxing is on the roadmap.

`custom_python` checks are **your** code and are trusted: they run with your
full environment, with the project directory as their working directory.

### Agent calls

Agents are invoked as `claude -p` with tools disabled, an explicit system
prompt that replaces Claude Code's default, `--no-session-persistence`,
`--strict-mcp-config` (no MCP servers), and an empty temporary working
directory, so project-level `CLAUDE.md` files and settings are never loaded.
User-level Claude Code configuration can still apply; API-key users can set
`agents.extra_args = ["--bare"]` for a fully minimal context.

RigorLoop sends your task description and **dev-split** example content to the
configured model via the `claude` CLI (validation/test examples are
additionally embedded, one at a time, in evaluation calls for skill/guidance
artifacts and LLM-judge checks). Do not put data in your examples file that
must not leave your machine.
