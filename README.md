# Agentic SWE

[![CI](https://github.com/ZHiwen-chen-uk/agentic-swe/actions/workflows/ci.yml/badge.svg)](https://github.com/ZHiwen-chen-uk/agentic-swe/actions/workflows/ci.yml)

[中文说明](README.zh-CN.md)

A multi-agent system that plans, writes, tests and reviews changes to Python repositories. Each agent has one job and limited write access, and a change is accepted only when tests and static checks pass. An agent saying "done" does not count as evidence.

You can watch a run, pause it, give the agents a hint or approve a decision from a local dashboard.

> **Status:** 1.1a, a preview release. There is no official SWE-bench score yet. The dashboard, changelog and design documents are in Chinese.

## How it works

```mermaid
flowchart TD
    U["You / dashboard"] -->|"task, approvals, hints"| A["Architect<br/>splits the task, defines interfaces"]
    A --> V{"Plan checks<br/>dependencies, paths, can it be verified?"}
    V -->|"fails"| A
    V --> CR["Critic<br/>looks for counterexamples"]
    CR -->|"objection"| R["Architect<br/>accepts or rebuts"]
    R -->|"disputed"| J["Arbiter<br/>one neutral ruling"]
    CR -->|"no objection"| C
    R -->|"resolved"| C
    J -->|"settled"| C
    subgraph Loop["Repeated for each step, with a limit"]
        C["Coder<br/>product code only"] --> T["Tester<br/>test files only"]
        T --> G["Gate<br/>pytest, Ruff, mypy, pyright, test integrity"]
        G -->|"extracted errors"| C
    end
    G -->|"passes"| D["Final review and full test run"]
    D --> L["Librarian<br/>saves lessons for later runs"]
```

Small tasks skip most of this. Each task gets a difficulty level first:

| Level | Typical task | What runs |
| --- | --- | --- |
| L0 | Small fix in one file | Coder and gate. The Tester is skipped only if existing tests pass and no public signature changed |
| L1 | Simple change | Short plan, Coder, Tester, gate |
| L2 | Change across modules | Full plan and Critic review. Final review for risky or public-facing steps |
| L3 | High-risk or core change | Strongest models, Arbiter check and final review of every step. Unresolved plan problems go to you |

A task can move up a level while it runs, but never down.

## What real runs taught me

Most of the design came from runs that went wrong. The [changelog](CHANGELOG.md) records the cause of each batch of fixes.

**The reviewers cost more than the coder.** Across the first nine runs ($17.22 in total), planning and plan debate took 57.8% of the spend. Writing code and tests took 11.3%. The Critic could block a plan alone, and the Architect had been told to address every objection, so it accepted requests that nobody had made. Now an objection needs a location and a counterexample, the Architect can rebut it, and a neutral Arbiter rules once. The effect on cost has not been measured yet.

**Some plans could never pass.** One plan required `pyright` to pass, but the gate did not run it on that project. The code was finished, yet the final review kept rejecting it for missing evidence. Plans are now checked for this before any code is written.

**23 of 66 fixes had the same cause.** Task state was being changed directly in about 50 places. Those changes now go through [one pure transition function](src/agentic_swe/orchestrator/lifecycle.py). Its tests cover all 193,596 combinations of state and event, and another test fails if any other code writes those fields. The work also exposed three recovery inconsistencies.

## Main features

- **Separate write access.** The Coder cannot edit tests and the Tester cannot edit product code. Once a test is locked, new tests can be added but existing ones need approval to change.
- **Loop protection.** Runs stop on repeated errors, back-and-forth changes, step limits, time limits or budget. Useful work is kept so that you can resume.
- **Parallel work.** Independent steps can run in separate Git worktrees, followed by a full test run after merging.
- **Any mix of models.** Each role can use a different model from OpenAI, Anthropic, Gemini or a local Ollama or vLLM server, with retries and fallbacks.
- **Cost tracking.** Tokens, time and cost are recorded for every call and grouped by stage.
- **Controlled installs.** Dependencies the project already declares are installed when missing. Anything else needs your approval.
- **Safety checks.** Edits outside an agent's allowed files are reverted, API keys are not passed to agent commands, and secrets are masked in logs. Docker is optional.

## Quick start

You need Python 3.12 or later and Git. `ripgrep`, Docker and `uv` (for SWE-bench) are optional. The project being edited can use its own Python environment.

```bash
git clone https://github.com/ZHiwen-chen-uk/agentic-swe.git
cd agentic-swe
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,providers]"
cp .env.example .env             # Windows cmd: copy .env.example .env
```

1. Add at least one API key to `.env`.
2. Change the workspace paths in `.env`. The defaults are Windows paths on drive D.
3. Choose models and prices in `models.yaml`, or later in the dashboard.

Then start the dashboard at http://127.0.0.1:8765:

```bash
agentic-swe-dashboard
```

`agentic-swe-app` opens it in a desktop window instead. For multi-language code maps and the native window, also run `pip install -e ".[repomap,desktop]"`.

> [!WARNING]
> A normal run creates a Git baseline in the target project, so commit or stash your own changes first. Keep the dashboard on your own machine: do not expose port 8765 to the internet. For a cloud setup, see the [deployment guide](deploy/CLOUD_DEPLOY.md).

## Use it with other AI tools (MCP)

**As a server**, it lets tools such as Claude Code, Codex or Cursor pick up an unfinished run:

```bash
agentic-swe-mcp --default-workspace /path/to/your/project
```

| Tool | Use |
| --- | --- |
| `swe_get_handoff_context` | Get progress, the failing step, its errors and where the unfinished work is |
| `swe_query_knowledge` | Search project notes, past problems and the code map |
| `swe_run_verification_gate` | Run the same checks on code edited elsewhere |
| `swe_control_pipeline` | Check status, start, retry or guide a run |

**As a client**, it can give chosen roles access to outside tools and documents. Copy `mcp_servers.example.yaml` to `mcp_servers.yaml` to set this up.

## SWE-bench

The adapter runs SWE-bench tasks without supervision and writes predictions in the official format:

```bash
python -m agentic_swe.eval.swebench run --out runs/swebench --limit 10 --model <alias from models.yaml>
python -m agentic_swe.eval.swebench report --out runs/swebench --results <official report.json>
```

- Each repository is rebuilt with a single commit and no remote, so the agents cannot look up the real fix. Hidden test fields are not loaded.
- Common network commands are blocked, and every blocked attempt is logged.
- Each task has a budget of $1 by default. `--model` puts every role on one model, for a fair comparison with a single agent.
- Scoring is done separately with the official `sb-cli` or SWE-bench harness.

## Development

```bash
pytest
ruff check src tests
mypy
```

CI runs linting and type checks on Ubuntu, and the full test suite on Ubuntu and Windows.

```
src/agentic_swe/
├── agents/         Architect, Coder, Tester, Critic, Librarian
├── orchestrator/   pipelines, state machine, gate, arbiter, worktrees
├── core/           model routing, cost, loop protection, events
├── knowledge/      code map, search, project notes
├── tools/          command execution, Docker, dependencies, secret masking
├── mcp/            MCP server and client
├── dashboard/      local web dashboard
├── eval/           SWE-bench adapter and local evaluation
└── cloud/          Google Cloud Storage sync
```

More detail: [architecture](docs/ARCHITECTURE_v2.md) and [debate and difficulty levels](docs/TOPOLOGY_PLAN.md), both in Chinese.

## Known limits

- Automatic dependency installs work for Python only.
- The command and test checks reduce risk, but they are not a security sandbox for untrusted code.
- The main pipeline class is still about 4,000 lines and needs to be split.
