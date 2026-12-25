# Frozen recourse model and replay for 704 scenarios

The final recourse model estimates the change in schedule loss and the risk of a large loss on high-priority jobs. The experiment retained the static insertion and exchange policy for total loss. This release preserves the fitted estimates and decision thresholds used in the separate learned-policy comparison.

[frozen_model.json](https://github.com/ReviveCoding/replanforge/releases/download/weights-recourse-v1/frozen_model.json) · [SHA256SUMS](https://github.com/ReviveCoding/replanforge/releases/download/weights-recourse-v1/SHA256SUMS)

From the download directory, run `sha256sum --ignore-missing -c SHA256SUMS` on Linux to check the files you downloaded.

## Score one schedule change

Use the [project environment](README.md#reproduce-the-primary-comparison) with Python 3.12. From the repository root, place the downloaded JSON beside `infer_recourse.py` and run the following commands.

```bash
python infer_recourse.py --example > candidate.json
python infer_recourse.py --weights frozen_model.json --input candidate.json
```

The example prints a zero-filled schema. For a real candidate, supply the displaced job's weight (1 or 2) and the feature mapping `x` produced by [the original candidate builder](records/learned/trial_core.py). The first three estimates concern total loss, the focal weight-one job and its peers. The last two give the estimated probability of a weight-four loss increase of at least 24 points and its probability-weighted burden.

## Reproduce the recorded decisions

Download the [v0.1.1 evidence archive](https://github.com/ReviveCoding/replanforge/releases/download/v0.1.1/replanforge-evidence-v0.1.1.tar.gz). The identically hashed archive on the model release also works. Pass its actual filename to the scorer.

```bash
python infer_recourse.py --weights frozen_model.json --replay replanforge-evidence-v0.1.1.tar.gz
python reference/restore_evidence.py replanforge-evidence-v0.1.1.tar.gz
python reference/check_results.py records --verify
```

The first command reads the archive directly, checks its SHA-256 and replays the recorded solver returns. It compares 532 decisions and five outputs for each of 818 candidate changes across 704 scenarios. No new solver timings enter this replay. The remaining commands restore the historical tables and check 39 reported contrasts across six studies.

In the standard common-clock sample of 576 scenarios, mean 42-second loss was 407.15 for learned recourse and 407.19 for static selection. The separate 640-scenario insertion and exchange result in the README uses a different cohort.
