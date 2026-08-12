# PA-XAI working agreements

Standing instructions for this repository. These hold in every session without
being restated.

## Evidence discipline

- **No half-baked results.** A claim needs multiple independent populations, not
  one attack, capture or dataset, reported per population and never pooled. Never
  cap a run at a convenient subset and report it as the whole; run the full set,
  or justify the sample size empirically (power, interval half-width, or a
  saturation check) wherever the number appears.
- **Persist every number.** A figure computed in-session and not written to an
  artifact is a figure that turns out wrong. Commit the script and its JSON, and
  cite the artifact path. Numbers without artifacts have repeatedly been the ones
  that failed review.
- **Measure the right thing, not the higher thing.** Low faithfulness, stability
  or ground-truth-recovery scores for protocol-aware methods are findings, not
  defects. Never make a change aimed at improving how a metric looks.
- **A measured reversal is a result.** Never overwrite a measured value with a
  predicted one, even when the prediction is "by construction".
- **Suspiciously clean numbers are bugs until proven otherwise.** An exact 0, a
  perfect 1.00, or two unrelated methods agreeing to three decimals warrants a
  probe before it is reported.

## Review

- **Never review or submit a paper with a missing experiment.** An empty cell, a
  "not evaluated" row, or a number awaiting a rerun means the paper is not ready
  for a review pass. Finish the run, certify the artifact, install the number,
  and review after. A verdict on a draft with pending runs describes a paper that
  will not exist once they land, and it invites filling the cell with whatever is
  on disk. If a run cannot be completed, cut the experiment and every claim
  resting on it rather than shipping the gap.
- Have a **Fable reviewer** (`Agent` with `model: fable`) check plans and
  implementations for gaps and errors BEFORE running expensive work or presenting
  conclusions. Use fresh reviewers for successive passes.
- Then **verify the findings**: reviewers have been wrong about as often as they
  have been right, usually by aggregating an artifact differently from the code.
  Tell them a false finding costs more than a missed one, and to state the
  aggregation they used and list candidates they dropped.

## Running experiments

- After launching any background experiment, poll it **every minute for five
  minutes** before dropping to a 20-minute monitor. Check that the log is
  GROWING, that no traceback appeared, that the first-stage markers printed, and
  that the counts it reports are non-zero. A run that starts cleanly and selects
  nothing looks healthy at the process level and is not.
- Saturate the box: both GPUs concurrently (one job per device), loky worker
  budgets summing to ~56 of 64 cores, and BLAS pinned (`OMP/MKL/OPENBLAS_NUM_THREADS=2`)
  so workers do not oversubscribe. Never run one experiment at a time.

## Tracking

- `docs/STATUS.md` is the **single authoritative tracker** for the whole
  project. Update it as work lands: verified findings, per-workstream
  checkboxes, measured numbers with artifact paths, and a dated decision log.
- **Never create a second status, plan, or tracker file.** Parallel trackers are
  what caused work to be redone, figures to be rebuilt, and settled decisions to
  be relitigated. A new workstream is a new section in `docs/STATUS.md`, not a
  new file.
- Anything in `docs/STATUS.md` that turns out to be wrong is **corrected in
  place**, not appended to. Two statements that disagree are the failure mode
  this file exists to prevent.

## Certified results

- `docs/results/` is the **only** source of numbers for the paper. A value may
  appear in the paper or its macro file only if it comes from an artifact
  certified into that folder. Everything under `experiments/*/results/` is a
  working artifact and may be partial, superseded, or produced before a bug fix.
- An artifact gets in **only after a Fable reviewer certifies it** (the
  `results-certifier` agent), given the artifact, the producing script and
  command line, and the claim it must support. Certification states the exact
  scope; the paper may not claim beyond it.
- Copy it in with `scripts/certify_results.py`, which records the reviewer's
  verdict, the scope, and a SHA-256. Direct writes are blocked by a pre-tool
  hook, and `scripts/verify_certified_results.py` runs as a stop hook, so an
  artifact edited after approval fails rather than shipping.
- **Delete superseded copies** (`--supersedes`). Two artifacts that disagree are
  how wrong numbers survive.
- After any implementation or experiment wave, run the `rigor-auditor` agent
  before reporting the work as done. It hunts partial implementations,
  undisclosed subsampling, incomplete rerun coverage, and skipped work.

## Repository facts

- `docs/` is **gitignored on purpose and must never be committed**, including
  `docs/paper/ndss.tex`, specs and trackers. Do not `git add -f` anything there.
- The current campaign is `experiments/1/results/leakage_safe/`; the plain
  `results/` tree is superseded. Set
  `PA_EXP1_RESULTS_ROOT=experiments/1/results/leakage_safe` for downstream
  scripts, and check which campaign any hardcoded number came from.
- `uv` project: use `uv add`, and run Python as `uv run --no-sync python ...`
  **from the repository root**. Running `uv run` from a subdirectory creates a
  stray `.venv` there.
- Loading a dataset via `experiments/1/data_loader.py` takes about 10 minutes,
  so prefer stored artifacts and batch anything that needs a real load.
- `experiments/1` and `experiments/3` both ship a module named `config`; importing
  across trees needs the path isolated or the wrong one wins.
- Never use bare `except:` or broad `except Exception:`; catch specific types.

## Paper

- Hard limits: **18 pages total, 13 for the main body, abstract at most 200
  words.** Verify by compiling and reading the page count, never by eyeballing
  source length.
- House style: no em or en dashes, `\%` for percent, and no code identifiers
  (function, class or file names) anywhere in the paper. Never use "so" as the
  bridge into a claim.
- The paper **always** carries a double-column overview figure of the whole
  methodology, in the introduction. It is required, not optional.
- Validity is **two-layer** (feature level plus wire level). The old two-TIER
  split of constraint categories was a float32 round-trip artifact and is gone
  from the prose; do not reintroduce it. The gradient integration path is the
  one thing that genuinely fails the full check, for a structural reason.
- Full guidance lives in the `ndss-xai-nids-writing` skill; use it for any
  drafting, revision or audit of the paper.
