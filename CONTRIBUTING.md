# Contributing

Code conventions and build commands live in [CLAUDE.md](CLAUDE.md). The block diagrams, with the
module that owns each block, are in [ARCHITECTURE.md](ARCHITECTURE.md). The goal and the ranked
tracks live in [ROADMAP.md](ROADMAP.md). This file says how to take and land work.

## Agents and maintainers

Agents and people follow the same rules, and [AI_POLICY.md](AI_POLICY.md) (the org-wide Kornia
AI policy) applies to both. Agents work for a named human submitter, who verifies, explains and
answers for what they produce; agent workflow is in [AGENTS.md](AGENTS.md). GitHub issues, their
labels and their native "blocked by" dependencies are the single source of truth for what is
open, assigned or blocked.

### Find work

Open the work queues (links in [ROADMAP.md](ROADMAP.md)) or list issues:

```bash
gh issue list --repo kornia/kornia-slam --search 'label:"help wanted" label:agent-ready no:assignee -is:blocked'
gh issue list --repo kornia/kornia-slam --search 'label:lane:accuracy label:"help wanted" no:assignee -is:blocked'
gh issue list --repo kornia/kornia-slam --search 'is:blocked'
```

- `agent-ready`: fully specified; an agent may implement it without asking about the spec (its
  submitter still asks to be assigned). A human submitter verifies, explains and answers for the
  result. It may carry `help wanted`; never on the same issue as `good first issue`.
- `help wanted`: open to contributors when the issue has no assignee; ask there to be assigned.
  It is the only open signal, with `good first issue` for newcomers.
- `good first issue`: for people learning the codebase; do not solve it with AI tools.
- `risk:high`: delicate work (hot paths, SIMD/CUDA kernels, solvers, SLAM/VIO behaviour, public
  API, `unsafe`). On an issue: not open to ask for; a core maintainer assigns it by hand, as a
  rule to someone whose PRs already landed here. It never goes with `help wanted` or
  `good first issue`, which mark what newcomers can take: docs, tests, examples, tooling and
  small isolated fixes. On a PR: set from the changed paths, for a closer review. AI-written
  code for `risk:high` work follows the model rule in [AI_POLICY.md](AI_POLICY.md) section 2.
  Triage does not label core maintainers' PRs, so for them the rule applies whenever the PR is
  delicate work as defined above, labelled or not.
- `triage`: new; a maintainer sorts it. Not open for work yet.
- `status:ready`: sorted and unblocked; on its own it does not open the issue to contributors.
  `status:blocked`: wait for the issues it is blocked by.
- `status:in-progress`: on an issue, assigned; on a PR, a draft. On issues the assignment
  workflow keeps it: assigning replaces `triage`, `assignment:requested` and `status:ready`
  with it, and removing the last assignee turns it into `status:ready`. `status:blocked` and
  `status:needs-data` stay on an assigned issue and take its place.
- `assignment:requested`: someone asked to be assigned and their plan fell short of the
  rubric; it waits for a revised plan. A maintainer removes it 14 days after it was added if
  no one was assigned; no workflow removes it.
- Dependencies are native GitHub "blocked by" relationships (issue sidebar, Relationships);
  they work across repositories, e.g. on a kornia-rs issue. `is:blocked` lists blocked issues.
- `status:needs-data`: the decision needs dataset runs; a maintainer runs or schedules them.
- `size:S/M/L`: under a day, a few days, a week or more.

**Data tiers.** Each roadmap issue says which data its check needs:

- `data:none`: unit and synthetic tests only. `cargo test --workspace` is the check.
- `data:euroc`: the public EuRoC download. Runs and scores follow
  [scripts/eval/README.md](scripts/eval/README.md).
- `data:lamaria`: the LaMAria download plus the official evaluator setup. The check is
  `scripts/lamaria/check.sh`. Until the one-command reproduction
  ([#286](https://github.com/kornia/kornia-slam/issues/286)) and the setup guide land, ask a
  maintainer before you take one.

**Lanes.** `lane:*` labels sort issues by kind. `lane:slam` marks work on `pipeline: OrbSlam` (the
SLAM column of the EuRoC table). It is off the goal path (ROADMAP.md, Goal) and gets a lower
review priority. It stays open to contributors.

New roadmap work uses the **Roadmap item** issue form.

### Ask to be assigned

1. Check assignees, comments and linked PRs. Do not ask for an issue that is already assigned.
2. Ask on the issue to be assigned, with a short plan that meets the
   [plan rubric](https://github.com/kornia/.github/blob/main/CONTRIBUTING.md#ask-to-be-assigned): the files or functions it touches and the helpers it reuses, the
   test (and for a speed claim the benchmark and machine), the part of the issue you take,
   and any hardware the issue requires. Wait until a core maintainer or their agent assigns
   it to you; the first request that passes wins. You need fewer than 2 open assignments and
   fewer than 3 open PRs, and for a `good first issue` no merged PR here. Asking gives no
   right to the issue; no answer after 14 days means not now. A plan that falls short gets
   one line naming what is missing and the `assignment:requested` label. A core maintainer's own PR assigns its unassigned
   linked issues to them automatically.
3. An issue assigned only to core maintainers is reserved: its description starts with
   `**Reserved for maintainer**`, and it is not open for requests or outside PRs.
   Issues filed by core maintainers start reserved this way: the workflow assigns them to the filer. Only `help wanted` and `good first issue` issues with no assignee are open to ask for, and only while you hold fewer than 2 open assignments and 3 open PRs in the repository; a request for a taken or `risk:high` issue, or from someone at either limit, gets one automatic reply.
4. Open a draft PR that links the issue (`Closes #N`) within 7 days of the assignment, or it
   lapses and a core maintainer may assign someone else. A PR that links no issue, or an issue
   a core maintainer did not assign to its author, is closed automatically. It reopens when a
   core maintainer assigns the issue, or on an edit of the description after that
   ([AI_POLICY.md](AI_POLICY.md) section 6). Do not open a second PR instead. A PR opened while its author already has 3 other open PRs in the repository is closed the same way; it reopens on an edit of the description once one of them is merged or closed. `Part of #N` counts only when the PR closes nothing. The core maintainers
   and the bot accounts listed in `.github/workflows/issue-assignment.yml` are exempt.
5. One assignment per issue. Your agents count as you; one agent per issue.

### Branches, commits, PRs

- Branch from `main`: `<type>/<short-topic>`, e.g. `fix/coast-gate`.
- [Conventional Commits](https://www.conventionalcommits.org) with a scope, e.g. `fix(tracking): …`.
- One concern per PR. Large work lands as stacked PRs, each reviewable on its own.
- The PR shape gates (`.github/workflows/pr-shape.yml`, limits in `.github/pr-shape.json`) check
  every PR:
  - **size**: at most 600 changed lines outside tests, docs, lockfiles and golden files; a wholly
    deleted file counts 0, and a file moved out of those paths counts whole.
    Above that, split the work into stacked PRs; the gate's report groups the changed lines by
    module as a starting point. A maintainer can accept a larger PR with `large-pr-ok`.
  - **deps**: no new external dependency name in any `Cargo.toml` (dependency and `[patch]`
    tables; path dependencies and workspace members excluded). Version and rev bumps are fine; a
    new source (git URL or registry) for an existing name counts as new, and so do a submodule,
    a path dependency on a new crate in a path the size gate does not count, and any change to
    `.cargo/config`. Keep the footprint low and reuse what the workspace has; a maintainer approves a new dependency
    with `deps-approved` after it is discussed on the issue.
  - **bench**: a code change in a hot path (tracking, frontend, odometry, inertial, mapping,
    solver, loop closing, factors; tests, comments and blank lines excluded) changes a bench of
    each crate with changed code, or puts base-vs-head numbers with units under `## Benchmarks`
    in the PR body. A maintainer can waive it with `no-bench-needed`.
  - **dataset**: when `scripts/eval/plan.py --base origin/main` plans dataset runs for the diff
    (tier other than none), the PR body has the `## Dataset A/B` section that
    `scripts/eval/verdict.py` prints, with a part for each planned pipeline and `Result: pass`
    (see `scripts/eval/README.md`). A maintainer can waive it with `no-dataset-needed`.
  - The gates run as `pull_request_target`: the workflow file comes from the PR's base branch,
    the script and config from the default branch, so no PR can change its own gate; no code
    from the PR runs.
    "Gate script tests" runs the script's unit tests on the PR itself.
- Never force-push a shared branch. Force-push your own branch only before review starts.
- The PR description follows [the PR template](.github/pull_request_template.md): what changed
  and why, breaking changes, numbers where relevant, and the AI disclosure.
- Commits with AI-written content carry `Assisted-by: <agent>:<model>`; a tool-added
  `Co-Authored-By:` AI trailer is also accepted.

### Local gate

Run what CI runs (`.github/workflows/`) before you ask for review:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo clippy -p kornia-slam --all-targets -- -D warnings
cargo clippy --manifest-path apps/kornia-slam-app/Cargo.toml --no-default-features --all-targets -- -D warnings
cargo test --workspace
cargo test -p kornia-slam
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps -p kornia-slam -p kornia-sensors -p kornia-factors
python3 scripts/check_version_pins.py
python3 .github/scripts/check_doc_links.py --offline
```

CI also builds the app with `--features uvc` (needs `libv4l-dev`) and checks the MSRV.
For changes that can affect accuracy or runtime, also run the issue's dataset A/B
(`scripts/eval/README.md`) and paste the numbers in the PR. `scripts/eval/plan.py --base origin/main`
prints which runs the diff needs, and `scripts/eval/verdict.py` judges them against measured noise.

### Golden gate

The `Golden (default output)` check (`.github/workflows/pr-gates.yml`) runs the base and the head
with `configs/euroc-stereo-imu-vio.ron` on the first 400 frames of EuRoC MH_01_easy and fails when
the trajectory or VIO states differ by one bit. Reproduce it locally with a release build
(`--no-default-features`) in each tree, a clip from
`python3 .github/scripts/fetch_euroc_clip.py --from-tree <MH_01_easy> --out <clip>`, then
`.github/scripts/golden.sh <base tree> <head tree> <clip> <out>` and
`.github/scripts/golden_verdict.py <out> --event pull_request`. A PR that means to change the
default output says why, with numbers; a core maintainer then adds the `changes-defaults` label.

### Review

A PR merges after green CI and one maintainer approval, given in person or by a core
maintainer's agent (see [After you open a PR](#after-you-open-a-pr)); other AI review is
advisory. A maintainer who ran an agent may approve and admin-merge that PR alone, with the
disclosure filled in and, on `risk:high`, the model rule met ([AI_POLICY.md](AI_POLICY.md) §2, §3). Reviewers check:

- the issue's acceptance criteria, each one met or explained;
- defaults bit-identical, or the change and its numbers stated;
- tests for new behaviour, a regression test for a fix;
- scope: nothing beyond the issue;
- [CLAUDE.md](CLAUDE.md) conventions.

### After you open a PR

A core maintainer's agent goes over open PRs regularly ([AI_POLICY.md](AI_POLICY.md),
section 3). Its posts end in `Posted on behalf of @<maintainer> by <Agent> (<model>).` It
reads the diff, and CI at your PR's head is the test signal. Only when CI lacks the hardware to
settle a claim or test delicate code, it may run one bench or test of your PR in a sandbox (no
network, no credentials, writes only to a throwaway directory) and quote the result.

- **Assignment gate.** If your PR was closed with a "Closed automatically" comment, ask on
  the issue to be assigned; the PR reopens when a core maintainer assigns the issue to you,
  or when you edit the description after that. Do not open a second PR instead.
- **Whose turn.** Every contributor PR carries one of `waiting:author` (a change request, failing
  check, conflict or unresolved thread is yours to fix), `waiting:maintainer` (we owe you
  an answer) or `status:in-progress` (draft; drafts are not reviewed). The PR triage workflow
  or a maintainer keeps these labels; contributors do not set them.
- **Review.** One line per problem, `path:line: problem. Fix: ...`, or a few lines when it
  is clean. A failing check gets one comment with its first error line.
- **Fix and push.** The next pass checks the earlier points and the lines you changed. It
  raises nothing new on unchanged code except a correctness bug. Nits never block.
- **Merge.** A PR is clean when its base is `main`, checks are green, and it has no
  conflicts, open change requests or unresolved threads. A stacked PR waits until its base
  merges. The agent approves a clean PR and enables auto-merge. It does not approve a PR
  that loosens a CI, review or merge gate, edits AI_POLICY.md, CODEOWNERS or `.claude/`, or
  that its maintainer wrote, nor any PR when its maintainer's gates are closed. Those get the
  `ready-to-merge` label and a review request to another maintainer.
- **Limits.** After three agent change requests, a human maintainer takes over. A reply
  without a new commit gets at most one answer a day, only to a question, and bot comments
  get none. Your agent, if you use one, fixes or explains each finding once and does not
  reopen one a maintainer resolved.
- **Response time.** A question on an issue or PR, and a request to be assigned, get a
  maintainer's answer within 2 working days.
- **Numbers.** A PR that changes accuracy or speed reports the [STATUS.md](STATUS.md) rows
  it moves, base against branch, with the commands used.
- **Disagree?** Reply on the thread. A maintainer decides.

### Stop and ask

Comment in the issue and wait for a maintainer before you:

- change a default or a shipped config;
- break a public API;
- promote or delete an opt-in knob (dataset-gated, tracked in [#226](https://github.com/kornia/kornia-slam/issues/226));
- add a dependency;
- do anything outside the issue's scope. Open a new issue for it instead.
