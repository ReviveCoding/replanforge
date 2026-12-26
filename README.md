# ReplanForge

ReplanForge studies when to change a production schedule while the factory continues to run. A three-machine discrete-event simulator models arrivals, breakdowns, repairs, limited operators, material shortages, rework and batch shipments. An optimizer can return after the state has changed. The simulator checks the proposed schedule against the live queues, then tracks each original order through shipment.

## Results

Across 640 paired synthetic scenarios, adding insertion and exchange for a displaced job reduced mean operating loss at 42 seconds from 447.80 to 441.29 points. The paired difference was −6.51 points, with a multiplicity-adjusted 99.17% interval of [−10.66, −2.42]. Each arm saw the same 320 seeds at moderate load and 320 at heavy load. Of 366 additional moves, 355 occurred at heavy load.

A separate forward trial on 1,000 standard scenarios compared a capacity-aware policy with the static reference. The 42-second loss difference was +0.42 points (95% interval [−1.17, +1.95]). The registered worker-dispatch trial has 72 planned pairs across three loads. Its checkpoint count at this release is 0/72. The historical effects above come from earlier cohorts.

## Learned recourse weights

The final recourse model estimates the change in schedule loss and the risk of a large loss on high-priority jobs.

[frozen_model.json](https://github.com/ReviveCoding/replanforge/releases/download/weights-recourse-v1/frozen_model.json) · [Inference and evaluation](WEIGHTS.md) · [Release notes and checksums](https://github.com/ReviveCoding/replanforge/releases/tag/weights-recourse-v1)

## Reproduce the primary comparison

Use Linux or WSL 2 with CPython 3.12.14. From a GitHub account with repository access, clone the project and enter its root. On WSL, keep the checkout in the Linux filesystem to preserve executable bits and fast local file access.

```bash
gh repo clone ReviveCoding/replanforge
cd replanforge
```

The dependencies are pinned in `requirements.txt`. The solver uses SciPy's HiGHS interface. The schedules and input data are synthetic.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/integrity.py
./g7.sh runtime-check
python reference/check_displaced.py
python -m unittest discover -s tests -v
```

The comparison reads the 640 paired rows in `reference/displaced_jobs.csv`. It checks the seed registry, gives both loads equal weight, repeats the registered 30,000 bootstrap draws and compares the result with the archived estimates. The test suite covers event ordering, solver returns during breakdowns, batching, dispatch decisions, independent replay, missing observations and interrupted writes.

### Isolate a failed integration check

To reproduce a failed write or retry in [the integration suite](tests/test_integrated.py), run just the storage cases from the same environment.

```bash
python -m unittest discover -s tests -p test_integrated.py -k StoreTest -v
```

Replace `StoreTest` with `PlanTest` for fingerprints and splits, `ArithmeticTest` for cohort weights and missing observations, `PhysicalTest` for event order and repair decisions, `FieldTest` for worker movement or `IntegrationBoundaryTest` for thresholds, paired receipts and orchestration.

## Reproduce the six historical studies

The v0.1.1 release includes `replanforge-evidence-v0.1.1.tar.gz`. It contains historical episode rows, paired outcomes, recorded solver decisions and event traces. The repository contains the source, design files, fitted parameters and expected statistics. From the repository root, download the archive and run the following commands in the activated environment. For an offline machine, transfer the same archive and pass its local path to the restore command.

```bash
gh release download v0.1.1 --repo ReviveCoding/replanforge --pattern 'replanforge-evidence-*.tar.gz'
python reference/restore_evidence.py replanforge-evidence-v0.1.1.tar.gz
python reference/check_results.py records --verify
```

The restore command checks the release SHA-256 before installing 5,053 files under `records/`. Repeated restores accept identical files and reject conflicts. Git ignores restored observations and continues to track the reference tables and fitted parameters. The full check rebuilds historical summaries and compares the published point estimate and both interval endpoints for 39 contrasts. Research designs, cohort sizes, uncertainty calculations and negative findings are documented in [Historical studies](docs/historical-studies.md).

## Worker dispatch and follow-up protocols

```bash
./g7.sh check
python -m integrated plan D1
python -m campaign.prepare plan
./g7.sh status
```

The reference assigns the last free operator to the runnable head with the earliest release. The candidate can instead serve a higher-priority head with a strictly earlier due date and no longer nominal processing time. Both policies retain workers during repair. The primary endpoint is paired loss through actual shipment, with weighted tardiness and a flow-time charge of 0.05 per unit of time.

For checkpoint publication, set `G7_RESULTS_ROOT` and `G7_MIRROR_ROOT` to writable directories on independently identified filesystems. Two directories on the same filesystem fail the storage check. Run `./g7.sh storage-check` and `./g7.sh restart-check` after setting both paths. The latter interrupts a fixed-response pair after the first write. A second process restores the mirror, and `python -m campaign.audit_receipts fixed` independently replays both arms. This rehearsal contributes zero observations to the registered trial. For a fresh measured campaign, install the historical evidence, confirm the timing host and run `python -m campaign.admitted registered`. Its continuation is `python -m campaign.admitted followups`.

The follow-up designs cover operator movement during repair, interactions with dispatch, candidate expansion and shipment scoring, intervention deferral, skill placement, and chronological field replay. The field analysis requires a separately provided operational ledger. See the [experiment design](design/G7_ReplanForge_Integrated_Experiment_Design_KO.md) and the [registered settings](design/campaign_20261128/campaign.json).

## Technical report

[PDF, 8 pages](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)
