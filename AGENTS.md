# AGENTS.md

Guide for AI coding agents in kornia-slam. Claude Code loads it through `CLAUDE.md`. Other agents:
read [CLAUDE.md](CLAUDE.md) too, for code conventions, build commands and architecture.

Before you change code, read [ARCHITECTURE.md](ARCHITECTURE.md): it names the module that owns each block.

Rules come from [AI_POLICY.md](AI_POLICY.md) (org-wide), [CONTRIBUTING.md](CONTRIBUTING.md) (how to
take and land work) and [ROADMAP.md](ROADMAP.md) (direction). If this file disagrees with them,
they win.

## Before you start

- You work for a named human submitter. They verify, explain and answer for what you produce.
  Do not open pull requests, issues or comments that they did not ask for.
- Find work in issues labelled `agent-ready` and `help wanted`, with no assignee, that nothing
  blocks (`label:"help wanted" label:agent-ready no:assignee -is:blocked`).
  Work on one only once your submitter is assigned (it then carries `status:in-progress`).
  Never take an issue labelled `good first issue`.
- Check assignees, comments and linked pull requests. If the issue is assigned to someone else, stop.
- Your submitter asks on the issue to be assigned, with a short plan ([rubric](https://github.com/kornia/.github/blob/main/CONTRIBUTING.md#ask-to-be-assigned)), and a
  core maintainer or their agent assigns it to them. Never assign an issue yourself (only a core
  maintainer's own agent assigns, under AI_POLICY.md section 6). Then open a draft pull request with `Closes #N`
  within 7 days. A pull request opened before the assignment is closed automatically. One agent
  per issue.

## While you work

- Stay inside the issue's scope. Comment on the issue and wait for a maintainer before you change
  a default or shipped config, break a public API, add a dependency, or promote or delete an
  opt-in knob. Open a new issue for anything else you find.
- Reuse kornia-rs and this workspace before writing new code (CLAUDE.md, Core Principles).
- Keep code comments, doc comments and log strings generic: no sequence names, scores from our
  runs, PR or issue history, or experiment labels. Evidence goes in PR descriptions and
  experiment logs; test fixtures describe their values generically.

## Before you ask for review

- Run the local gate in CONTRIBUTING.md (fmt, clippy, tests, docs, link check) and report what
  passed, what failed and what you did not run.
- For changes that can affect accuracy or runtime, run the issue's dataset A/B
  (`scripts/eval/README.md`) against the base branch and paste the numbers.
- Run `python3 scripts/eval/plan.py --base origin/main` (add `--defaults-change` when default
  output may move), run the plan it prints, and paste `scripts/eval/verdict.py`'s `## Dataset A/B`
  section into the pull-request body. The self-review in
  [`.claude/skills/dataset-self-review/SKILL.md`](.claude/skills/dataset-self-review/SKILL.md)
  covers what the plan cannot see from paths, such as a changed default or an uncovered caller.
- Fill in `.github/pull_request_template.md`, including the AI disclosure. Say honestly what the
  human did; if they only asked for the task, say so. On `risk:high` work, follow the model rule in
  `AI_POLICY.md` section 2.
- Commits: Conventional Commits with a scope, plus `Assisted-by: <agent>:<model>` (a tool-added
  `Co-Authored-By:` AI trailer also counts).
- End any pull request body, issue, comment or review you post with
  `Posted on behalf of @<github-handle> by <Agent> (<model>).`

## Review guidelines

For agents asked to review a pull request (Copilot, Codex, Claude):

- Check the issue's acceptance criteria, each met or explained.
- Defaults bit-identical, or the change and its numbers stated.
- Tests for new behaviour; a regression test for a fix.
- Nothing beyond the issue's scope; CLAUDE.md conventions.
- Do not speculate about whether AI was used. Your review is advisory; a human maintainer approves.
