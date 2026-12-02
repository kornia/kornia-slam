# Contributing

Code conventions, build commands and architecture live in [CLAUDE.md](CLAUDE.md).
Direction and lanes live in [ROADMAP.md](ROADMAP.md). This file says how to take and land work.

## Agents and maintainers

Agents and people follow the same rules. GitHub issues and their labels are the
single source of truth for what is open, claimed or blocked.

### Find work

Open the work queues (links in [ROADMAP.md](ROADMAP.md)) or list issues:

```bash
gh issue list --repo kornia/kornia-slam --label agent-ready --label status:ready
gh issue list --repo kornia/kornia-slam --label lane:accuracy --label status:ready
```

- `agent-ready`: fully specified; take it without asking.
- `status:ready`: nothing blocks it. `status:blocked`: wait for the `Blocked by: #N` issues.
- `status:needs-data`: the decision needs dataset runs; a maintainer runs or schedules them.
- `size:S/M/L`: under a day, a few days, a week or more.

New roadmap work uses the **Roadmap item** issue form.

### Claim

1. Assign yourself and comment "taking this" with a one-line plan.
2. Open a draft PR early that links the issue (`Closes #N`).
3. One claim per person or agent at a time per issue. Do not take an assigned issue.
4. No progress for 7 days: unassign yourself and comment what you learned. Others may then take it.

### Branches, commits, PRs

- Branch from `main`: `<type>/<short-topic>`, e.g. `fix/coast-gate`.
- [Conventional Commits](https://www.conventionalcommits.org) with a scope, e.g. `fix(tracking): …`.
- One concern per PR. Large work lands as stacked PRs, each reviewable on its own.
- Never force-push a shared branch. Force-push your own branch only before review starts.
- The PR description states what changed and why, breaking changes, and numbers where relevant.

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
(`scripts/eval/README.md`) and paste the numbers in the PR.

### Review

A PR merges after one maintainer approval and green CI. Reviewers check:

- the issue's acceptance criteria, each one met or explained;
- defaults bit-identical, or the change and its numbers stated;
- tests for new behaviour, a regression test for a fix;
- scope: nothing beyond the issue;
- [CLAUDE.md](CLAUDE.md) conventions.

### Stop and ask

Comment in the issue and wait for a maintainer before you:

- change a default or a shipped config;
- break a public API;
- promote or delete an opt-in knob (dataset-gated, tracked in [#226](https://github.com/kornia/kornia-slam/issues/226));
- add a dependency;
- do anything outside the issue's scope. Open a new issue for it instead.
