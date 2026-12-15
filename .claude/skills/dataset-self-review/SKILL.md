---
name: dataset-self-review
description: Decide which dataset checks a kornia-slam change needs before review, run them against the merge base, and write the `## Dataset A/B` section. Use before asking for review on any change to crates/, apps/, configs/, scripts/lamaria/ or the dependencies. Covers what path matching in scripts/eval/plan.py cannot see.
---

# Dataset self-review

`scripts/eval/plan.py` maps changed paths to pipelines through `scripts/eval/impact.toml`. A path
does not say whether default output moves, or which binary reaches the changed code. This review
adds that judgement. Do it after the local gate passes and before you ask for review.

## 1. Read the plan

```bash
python3 scripts/eval/plan.py --base origin/main
```

Write down the tier (none, bit-identity, full-ab), the pipelines, and any unmapped files.
Tier none and no unmapped file: stop here. The PR needs no `## Dataset A/B` section.

## 2. Check what the paths cannot show

Answer each question from the diff. Write each answer in one line, for the PR body.

1. **Does default output move?** Look for changes to `Default` impls, `#[serde(default = ...)]`
   functions, constants that a default reads, the shipped presets in `configs/`, and the order of
   floating-point work (a parallel reduction, a new iteration order over a `HashMap`, a reordered
   sum). Ask whether output under the shipped presets can move, not only whether such a line
   changed: a new field whose default keeps today's behaviour moves nothing (item 2). A changed
   value or a changed order of floating-point work moves output, even in a refactor. If output
   can move:
   - rerun `plan.py` with `--defaults-change`;
   - the PR needs the `changes-defaults` label;
   - AGENTS.md asks you to comment on the issue and wait for a maintainer first.
2. **Is a new knob off by default?** Check that no preset in `configs/` and no script under
   `scripts/` turns it on. If the knob stays off, bit-identity is the right tier for the defaults.
   Evidence that the knob helps is a separate A/B with the knob on. That A/B goes in the PR body
   as evidence, not in the gate section.
3. **Does a binary the rule missed reach the changed code?** Find the callers of each changed
   function (`grep -rn` the name across `crates/` and `apps/`). The offline chain is
   `session-build`, `offline-ba` and `densify`. If the code reaches it, add `lamaria-offline`. If
   it reaches the VIO or SLAM runtime, add `vio` or `slam`. Run the added pipeline at the plan's
   tier, from its commands in `plan.py --defaults-change` output, or by hand from `impact.toml`.
4. **Did the Python front stages change?** A change under `scripts/lamaria/sd_ref/` means base and
   head cannot share the front outputs (the `note` in `impact.toml`). Run the front stages in each
   arm, and run the base arm with the base worktree's `$BASE/scripts/lamaria/reproduce.sh`, which
   resolves `sd_ref` next to itself.
5. **Did a dependency move?** A `Cargo.lock` change, the kornia-rs pin above all, moves every
   pipeline. Compare each band's `measured_on` with the new pin. After the change merges, the
   bands need re-measuring; say so in the PR body.
6. **Are there unmapped files?** `plan.py` plans nothing for them. For each one that a pipeline
   can reach, add an `impact.toml` rule in the same PR and rerun `plan.py`, so the plan lists that
   pipeline's commands. For a file no pipeline reaches, state the reason in the PR body.
7. **Is the change for speed only?** Defaults must stay bit-identical, so bit-identity is the
   tier. The timing evidence goes under `## Benchmarks` (the bench gate), not in the A/B.

The plan's tier is a floor. Raise it when an answer says so. Never lower it by hand: ask a
maintainer for the `no-dataset-needed` label instead, and never add a waiver label yourself.

## 3. Run the plan

- Build the base from the merge base, the same way as the head. Set `BASE` to a new path outside
  the checkout first, because the printed commands use it:

  ```bash
  BASE=$(mktemp -d)/base
  git worktree add --detach "$BASE" "$(git merge-base origin/main HEAD)"
  ```

  Then run a release build in both trees.
  Never compare with STATUS.md rows: they can be stale.
- Run the commands that `plan.py` prints. Respect the machine: at most 4 SLAM runs at a time,
  `-j2` builds, 2 cores per run.
- Bit-identity on EuRoC uses the golden fingerprint (`.github/scripts/golden.sh` and
  `golden_verdict.py`). Bit-identity on LaMAria compares the `offline_ba` cost line and the CP
  score of one control.

## 4. Judge the result

```bash
python3 scripts/eval/verdict.py --tier <tier> --ab <pipeline> <pipeline>-base.* <pipeline>-head.*
```

- **Fail at bit-identity:** read the verdict column first. `missing` or `no score` means a run is
  absent or crashed: fix the run, the defaults are not shown to have moved. `differs` means the
  defaults moved: either find the cause and fix it, or rerun the pipeline at full-ab with
  `--defaults-change` and follow item 1 of step 2.
- **Fail at full-ab:** a row moved outside its band. Do not widen the band and do not rerun until
  the row passes. Find the mechanism: which stage first differs between the arms, and why.
- **Pass, but every row moves the same way:** say so in the PR body. A shared shift inside the
  bands can still be real.
- A missing sequence or a crashed run fails the row. Report it, do not drop it.

## 5. Write the PR body

- Paste one `verdict.py` section per pipeline under `## Dataset A/B`. Each part is
  `### <pipeline> (<tier>)` and ends with `Result: pass`. Write the golden part by hand from the
  `golden_verdict.py` output (see `scripts/eval/README.md`).
- Below the section, add the answers from step 2, and list what you did not run and why.
- The PR shape gate (`pr_shape.py --check dataset`) checks that every planned pipeline has a part
  at a tier at least as high as the plan's.
