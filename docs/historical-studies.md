# Manufacturing rescheduling studies

The six historical studies use synthetic manufacturing scenarios. Their source is in the records directory. The release evidence archive contains their episode rows, solver decisions and recorded events. Run the historical check described in the README to reproduce the comparisons below.

## Project scope, data and experimental units

The original design joined the event simulator, solver duration, live plan application and operating loss on one clock. Its four planned experiments were fixed scopes (E1), state-dependent scopes (E2), compute-budget allocation (E3) and operating-condition extensions (E4). The pair, displaced-job, learned-policy and prospective capacity studies grew out of the finding that promoting urgent work displaced other orders. The manufacturing simulator was built for this project. Earlier power-grid unit commitment and EV optimization were background research. All numerical results below come from the manufacturing experiments.

A scenario, also called a tape in the code, is one generated order stream plus the machines' life and repair draws. A path is one policy executed against that scenario. A call is one scheduled planning opportunity. A conditional future is one new continuation from a previously observed state. A rework visit belongs to an original order. These distinctions determine the denominators, paired comparisons and bootstrap units.

### Baseline order and failure generator

The authoritative generator is `records/scope/plant.py`, function `generate`, configured by `records/scope/protocol.json`. Times are in seconds. The zero-based order ID follows generation order. In the base cell each order has a release time, a due time, one priority weight and a three-element processing-time vector. A zero processing time encodes machine ineligibility.

| Quantity | Exact rule |
| --- | --- |
| Initial batch and arrivals | Moderate starts with 5 orders and a Poisson rate of 0.82/s. Heavy starts with 8 and a rate of 1.45/s. Initial orders all have release 0. Sample exponential interarrivals until the next release exceeds 38 s. |
| Machine eligibility | Draw uniformly from {0,1}, {0,2}, {1,2}, {0,1,2}. For each order draw a base time uniform on [1.35, 2.80]. For each eligible machine, multiply by an independent uniform [0.80, 1.32] and round to five decimals. |
| Weights and due dates | Draw weight 1, 2 or 4 with probabilities 0.5, 0.3 and 0.2. Due time equals release + fastest eligible time × uniform [1.25, 3.10] + uniform [0.20, 2.00]. |
| Failure exposure | The first time to failure is uniform [4, 11] productive seconds. Each following life is uniform [8, 17]. Repair is uniform [1.5, 4.8] wall-clock seconds. The base generator records 16 life and 16 repair values per machine. Age advances only while actively processing. It resets at repair. |
| Independent random streams | For seed s, let salt be 100,000 for heavy and 0 for moderate. Python random.Random seeds are 1,000,000 + salt + s for arrivals and 2,000,000 + salt + s for order attributes. Machine m uses 3,000,000 + salt + 8s + m for wear and 4,000,000 + salt + 8s + m for repairs. |

All arms in a paired comparison receive the same exogenous order and exposure draws. Their utilization can differ, so the same productive-life threshold can be reached at different clock times. Keep the original generator and random draw order to reproduce bit-for-bit tapes.

### Transition and stress conditions

Use `records/learned/scenarios.py` or `records/forward/engine/scenarios.py`, function `make`. Transition starts with seven initial orders. Generate a 1.45/s stream with seed s + 300,000, then thin one side of the change point at 19 s with retention probability 0.82/1.45 using seed 790,000 + s. Even seeds start at the lower rate, odd seeds end at it. Renumber retained orders. All seven opening jobs remain.

Both stress regimes start from a heavy tape generated with seed s + 400,000. The focal machine index is s modulo 3.

| Condition | Intervention in the generator |
| --- | --- |
| Urgent arrivals | For releases in [19,32] whose order ID has the same parity as s, set weight to 4 and eligibility to the focal machine only. Use its processing time when present, otherwise the original fastest time. Set due = release + 1.3 × that time. |
| Failure and return from repair | For the focal machine set the first two productive lives to 7 and 5 s and the first two repairs to 5 and 7 s. For orders released before 23 s whose ID modulo 4 equals s modulo 4, set weight 4. Allow the focal machine at the original fastest time and its cyclic successor at 1.35 times this time. Set due = release + 2.2 × fastest time. |

### Cohorts and seed registry

Bounds are inclusive. In the early experiments, the same integer seed at two loads produces two load-specific scenarios. Stages that reuse archived tapes for development or diagnostic branching are identified explicitly.

| Study | Cohort | Seeds and sampling |
| --- | --- | --- |
| E1 fixed scope | 24 development and 40 independent evaluation scenarios | Moderate and heavy each use 101–112 for development and 701–720 for evaluation. The evaluation also has instantaneous-return diagnostic paths. |
| E2 adaptive scope | 64 development paths and 128 independent scenarios | 2101–2132 and 6101–6164 at each load. Five sampled calls per development path give 320 states and 960 branches. An additional fixed-policy timing run occurs on every fourth evaluation seed, for 32 repeats. |
| Adjacent-pair policy | 128 independent scenarios, six arms, 32 extra fixed-policy repeats | 9101–9164 at each of the two loads. An earlier high-load diagnostic used 8101–8196. Its archival status is given under [Reproduction limits and next research decision](#reproduction-limits-and-next-research-decision). |
| Displaced-job policy | 640 independent scenarios, four main arms and four additional comparisons on 128 of them | 10101–10420 at each load. Every fifth seed beginning at 10101 enters the additional comparisons. Four main arms see the same 31,651 orders. |
| Learned choice and guards | 704 independent scenarios, 12 principal arms | Moderate 50001–50192, transition 52001–52192, heavy 54001–54192, urgent 56001–56064 and repair 58001–58064. All have common-clock comparisons. Independently timed paths use the first 48 of each standard load and first 16 of each stress load, 176 scenarios total. |
| Conditional pilot | 48 archival simple-policy states from the preceding trial | 6 moderate, 18 transition and 24 heavy, one state per tape. Exact (load, seed, call) and pre-call records are in `records/forward/data/anchors.json.gz`. Each state has draws 0–15. |
| Prospective standard trial | 1,000 fresh paired scenarios, four independently timed arms | Moderate 710001–710100, transition 720001–720400, heavy 730001–730500. Keep one-third weight per load. |
| Prospective stress | 64 per stress load | Urgent 740001–740064 and repair 750001–750064, reported independently of the 1,000. |
| E3 budget | 32 per standard load, 96 total | 760001–760032, 761001–761032 and 762001–762032 in moderate, transition, heavy order. |
| E4 shop | 24 per standard load, 72 total | 770001–770024, 771001–771024 and 772001–772024. Five separate one-factor changes reuse the first eight per load, giving 24 shared scenarios. |
| Matched-action control | 192 fresh paired scenarios | Moderate 780001–780032, transition 781001–781064, heavy 782001–782096. |
| Identical-policy A/A | 48 fresh paired scenarios | First 16 seeds at each of 790001, 791001 and 792001. A and B are randomly ordered execution labels. |

## Simulator, scheduling and return-time semantics

Each machine has one active visit, an ordered waiting queue, elapsed service, wear age and a repair state. Active work stays on its machine during a failure. Service already delivered is preserved. When the machine fails, its waiting reservations are invalidated. The recovery process routes each displaced waiting order to the available, eligible machine that would finish it earliest if appended. Ties go to the smaller machine index. If no destination is available, the order enters the holding area and is retried after repair. Newly released orders use the same append rule.

The planning times are 1.5 + 3k seconds for k = 0,…,13. A single solver can be outstanding. At the next event time the base simulator updates productive work, handles completions and failures, ends repairs, reroutes invalid reservations, retries held jobs, admits arrivals and dispatches. It then handles the pending solver return before issuing any new call due at that time. A call due while the preceding one remains pending is logged as busy. A return after 42 s cannot alter the closed-period result. See `records/scope/plant.py` and `records/displaced/event_driver.py` for the exact tie ordering, including machine-index order.

The planner observes current queues, currently operating machines, observed work, standard process times and recently disturbed jobs. Snapshot creation, model construction, the solver, decoding and applicable policy selection take measured wall time. In measured conditions one real second delays the callback by one simulated second. Atomic validation at the return event is timed separately. The common-clock diagnostics synchronize return schedules across arms. E1 also includes a zero-return-delay diagnostic. Keep the timing conditions separate when comparing results.

### Scope and MILP

At each call, the minimal scope freezes every waiting order. The affected scope unlocks currently waiting orders newly placed or mandatorily moved since the last call, plus the immediate neighbor on each side in their current queues. Full scope unlocks all waiting orders on available machines. Active tasks and machine eligibility remain fixed.

In `records/scope/optimizer.py`, `optimize` builds a sparse slot-assignment MILP. At snapshot time t let p(j,m) be the eligible standard process time, L(m) the known remaining service of a currently active job, and d(j) its due time. The implementation uses the following variables and constraints.

| Model element | Reimplementation detail |
| --- | --- |
| Assignment | Binary x(j,m,k) assigns waiting job j to slot k on an available eligible machine. Each job is assigned exactly once. Each slot has at most one job. The occupancy of each slot cannot exceed that of its predecessor, so empty slots form a suffix. |
| Frozen positions | A fixed job must occupy its original machine and ordinal. For each machine the number of modeled slots is its number of frozen jobs plus the number of movable jobs eligible there. |
| Time propagation | Completion offset of the first slot is L(m) + the duration assigned there. Later slots add their assigned duration to the preceding slot's completion offset. Job offset C(j) is bounded below by the time of its selected slot using big M. M = maximum active lag + sum of each queued job's maximum eligible duration + 1. |
| Objective | Minimize the sum over queued jobs of w(j) × T(j) + 0.05 × C(j), with T(j) ≥ t + C(j) − d(j) and T(j) ≥ 0. C(j) is measured from the snapshot. The realized 42-second operating loss is defined separately under [Outcomes and statistical analysis](#outcomes-and-statistical-analysis). |
| Solver and decoding | SciPy milp, HiGHS presolve on, relative MIP gap 0, random seed 17, one thread, internal limit 0.065 s. Inspect optimal and time-limit statuses for an integer candidate. All assignment values must be finite and within 0.00001 of an integer. Check contiguous slots, feasibility and the decoded objective. The queue gain tolerance is 0.00000001. |

A feasible time-limited incumbent may be useful. On return, remove already-started movable work, check the target machine is still up and the remaining work still belongs to its expected source. Merge editable work around frozen live slots, including new arrivals. Reject conflicts, missing or duplicated work, and proposals that fail to improve the current feasible queue objective. Mandatory moves caused by a failure, discretionary changes made by the base optimizer and optional displaced-job relief are distinct counters. In the measured affected-scope trace for heavy seed 720, call 7 issued at 22.500000 s. Machine 2 failed at 22.504057 s. The candidate returned at 22.570128 s and required jobs 38 and 39 to use that machine. The live validator recorded `destination_down` for both and returned `stale_rejected`. This example can be recovered from `records/scope/results/traces.jsonl.gz` by filtering on load, seed, scope and measured timing. The movement and timing fields are listed in section 7.

## Policies, training and selection

### Fixed scope and the adaptive tree

Development selected the fixed scope with the smallest equally weighted mean measured loss. A tie within 0.00000001 follows minimal, affected, full order. The adaptive study cloned five preselected calls per development episode, one from each call-index range 0–2, 3–5, 6–8, 9–11 and 12–13. It evaluated all three scopes from identical pre-call states. Branches stop at min(request + 9 s, 42 s). Subsequent calls use affected scope. Labels accumulate new weighted lateness and flow cost from the request to the common end, then add the end-of-window unfinished penalty.

The depth-two tree minimizes a sum of loss differences in points. For each development state, subtract the affected-scope branch loss from the candidate branch loss, multiply by the number of calls in that state's sampling stratum and sum over states. A fixed seed of 30247 permutes the unique numeric seeds before assigning them to folds in round-robin order. Inputs are waiting job count, available machine count, affected fraction of waiting jobs and minimum current queue slack. Empty-set fraction and slack are zero. Seven candidate feature quantiles run from 0.125 to 0.875 in steps of 0.125 using nearest observed values. A leaf needs 24 states from eight scenarios. Calls are weighted by their sampling-stratum size. Five folds group all calls and both loads with the same numeric seed. The final frozen tree chooses minimal if at most two machines are up and the affected fraction is at most 0.8. Otherwise in that branch it chooses full. With three machines it chooses affected if minimum slack is at most −9.780089538381251 s, otherwise full. Exact tree, features, folds and training hashes are in `records/adaptive/results/`.

### Adjacent swap and relief for the displaced job

1. Keep an improving affected-scope MILP proposal. If no such proposal is available, enumerate same-queue adjacent pairs with both jobs in the original affected scope and at least one weight-4 job.
2. Require positive gain in the original unbounded queue objective, in weighted tardiness for weight-4 jobs and in projected finite-horizon loss. Rank qualifying pairs by larger finite gain, earlier start of the first slot, larger raw gain, smaller machine ID and smaller slot index. Submit at most one pair. The optional forecast arm draws four conditional futures, compares swap with hold through 42 s without elective recourse and vetoes a negative aggregate gain. Ties pass.
3. If the first job of the chosen pair was displaced and has weight below 4, try inserting it at any slot on an eligible, available second machine. Alternatively try exchanging it with one movable job on that machine that can run on the original machine. Keep all other frozen positions. Compare against the simple swap using projected total finite-horizon loss, combined weight-1/2 loss, weight-4 finite loss and uncensored weighted weight-4 tardiness. The first two must fall strictly and the latter two must not increase beyond the numerical tolerance. The candidate must also beat the original queue objective.
4. Rank eligible relief moves by projected total, lower-priority combined loss, action string, destination index and slot. On return, validate the compound and original simple plans against the same live state. Check that the proposed relocation still survives, then recheck all four projected conditions against the live simple outcome. Apply the compound plan when it passes. The simple plan or the current queue is retained when the compound plan fails.

`records/pair/policies.py` implements the adjacent fallback and forecast. `records/displaced/relief_policy.py` implements generation, checks and live application. The adjacent-swap precursor appears as `fixed_pair` in the pair study and `simple` in the displaced study. The incumbent that adds displaced-job relief appears as `combined` in the displaced study and `static` in the learned and forward trials. Keeping those names straight is essential for the 1.45% claim.

### Model for selecting, deferring and protecting classes

Training uses recorded simple-policy states from the 640-scenario precursor. The 228 eligible load–seed tapes, with 220 distinct numeric seeds, supply 397 decision states, 527 type-representative candidates and 94 additional candidates aimed at protecting other weight-1 orders. Development reconstructed 1,818 previously unrecorded off-path MILP decisions. For an action label, change one decision, return to the simple policy at later calls, and compare the realized 42-second loss with the simple path at the same return schedule. Future job outcomes are labels. Inference uses only the observed state.

| Component | Fit or decision rule |
| --- | --- |
| Total recourse | StandardScaler then ridge regression, alpha 30, fitted on type representatives. The target is realized total loss change minus projected total change. Add the fitted residual back to the projected value. |
| Weight-1 protection | Two separate ridge regressions estimate residual harm to the displaced weight-1 order and to other weight-1 orders. The focal fit uses rows whose displaced job has weight 1. Other-weight-1 features include projected positive increases, maximum increase, affected peer count and focal slack. |
| Weight-4 protection | The severe label is a weight-4 loss increase of at least 24 points versus simple. Use scaled logistic regression with C = 0.2 and maximum 1,000 iterations. Fit ridge on severe rows to estimate excess over 24. The burden estimate is predicted probability × (24 + nonnegative predicted excess). A second classifier using the basic features provides a risk comparator. |
| Inputs | The basic 18 columns include move type, availability of both candidates, displaced weight-2 indicator, projected total and high-priority differences, time remaining, machines up, workloads, destination wear, waiting work, high-priority congestion and interactions. The low-class model adds six focal/peer features. The high-class model adds eleven urgency, failure, repair, flexibility, age and slack features. Exact feature names, order and computation are in `records/learned/trial_core.py` under FEATS, LOW, HIGH and features. Every numeric coefficient is in `records/learned/frozen_model.json`. |
| Cross-validation and thresholds | GroupKFold with five folds, shuffle on and random state 7851, grouping on numeric seed. Fit the scaler and coefficients inside each training fold. Freeze the final fit on all development rows. The weight-1 guard requires predicted focal plus peer change ≤ 0 and peer change ≤ 7.812760695636601. Weight-4 guard requires probability ≤ 0.27251382722967277 and burden ≤ 17.334757815834116. The latter cutoffs and peer cutoff use out-of-fold 80th percentiles. |
| Policy arms | `simple`, `insert`, `static`, `static_w1`, `static_w4`, `static_both`, `learned`, `learned_w1`, `learned_w4`, `learned_both`, `random`, `rank_only`. A learned arm chooses the permitted candidate with the smallest predicted change in total 42 s loss (candidate minus simple). It takes an additional routing action only if that change is negative. Rank-only applies a representative when available. Weight-1 guards can consider the extra peer-protection candidate. Matched-frequency random controls use the availability of candidate families. |

The fitted coefficient vectors use these feature orders. The linear predictor in the released JSON has already absorbed the scaler into the intercept and coefficients. Apply it directly to the values generated by the feature code.

| Vector | Columns in stored order |
| --- | --- |
| FEATS | is_insert, both, weight2, projected_total, projected_high, time_left, up_n, work_dest, work_src, work_delta, shadow, w4_dest, w4_max_finish, w1_proj, dest_age, total_wait, ins_shadow, ins_proj |
| LOW | All FEATS, followed by focal_proj, peer_proj, peer_positive, peer_max, peer_n, focal_slack |
| HIGH | All FEATS, followed by urgent_mean, urgent_max, urgent_pos, fail_mean, fail_max, fail_pos, repair_mean, dest_flex, age_max, high_slack, high_wait |

### Forward capacity rule and conditional futures

The prospective rule considers the seven nonempty subsets of the three machines and horizons of 3 and 6 s. For each candidate plan compute the remaining nominal workload per machine and its spare processing time at each horizon. Expected urgent work is the current arrival rate × admissible future time before 38 s × estimated urgent share × 2.1 s. The urgent share is (2 + observed weight-4 orders)/(10 + all observed orders). Eligible-machine mask counts are initialized with two observations for each baseline eligibility set and updated from observed weight-4 orders. For each subset, allocate demand that can run only inside that subset among currently up machines, subtract its spare time and truncate at zero. Take the largest shortage over subsets and average it over the two horizons. In a transition, update rising-versus-falling arrival-rate odds from observed counts before and after 19 s with equal prior probabilities. The exact handling of down machines and phase probabilities is in `records/forward/base.py`.

Add four times the candidate's change in this pressure, relative to the simple plan, to its projected total-loss change. Among one representative per feasible family choose the smallest adjusted score. Hold if the best score is nonnegative. A hold returns the base proposal, which can still apply the adjacent swap. It skips the additional insertion or exchange. Score-based deferral checks only the incumbent's chosen representative with the historical total-recourse model. The standard random control holds or executes the same incumbent candidate using development action probabilities 101/154 for insert-only, 101/113 for exchange-only and 116/130 when both are offered. A separate 192-scenario control matches capacity's keep, hold and switch frequencies by offered family and incumbent family.

Pilot anchors were chosen from the older simple-policy paths using observable family availability, a fixed hash order and at most one state per scenario. For each anchor, independently regenerate 16 futures shared by the candidate actions. Preserve all past orders, queues, active service, accumulated age and elapsed repair time. Draw remaining productive life and repair duration conditional on that observed history. One immediate decision is changed. Subsequent calls use the incumbent and every return is delayed by 75 ms. Hash seeds use the first eight bytes of SHA-256 of slash-joined identifiers, interpreted as an unsigned big-endian integer. The code fixes the exact strings and argument order. Draws 0–7 select the nominee and 8–15 check it. Nominate capacity only when its first-half equally weighted loss change is below both zero and the score policy's result. Otherwise nominate score. The published nominee is capacity.

## Outcomes and statistical analysis

For horizon H = 42, let r, d and w denote the original order's release, due time and weight. Let e equal its completion time if it finished by H and H otherwise. Let U be 1 if unfinished at H. Each order contributes

$$
w\max(0,e-d)+0.05(e-r)+6wU.
$$

Sum over all admitted original orders. Unfinished orders accrue actual observed lateness and flow to H as well as the terminal charge. To obtain clearance loss, end elective calls at H, continue the factual queues with mandatory recovery and finish all orders. Use actual completion (shipment in the extended shop), remove the terminal charge and sum the realized weighted lateness and flow. The MILP itself scores queued jobs at the snapshot. A lower predicted objective is an eligibility criterion and does not guarantee lower realized loss.

| Metric | Aggregation and comparator |
| --- | --- |
| Total, per-class and lower-class loss | Sum within each complete scenario and policy, then form paired test-minus-reference differences within load. Lower-class loss adds weights 1 and 2. More negative is favorable. Record completions, WIP and throughput separately. |
| Weight-1 clearance tardiness per job | Within each load divide the sum of actual weight-1 order tardiness through completion by the number of original admitted weight-1 orders. Average the load-specific ratios. Each admitted order contributes once to its load-specific denominator. |
| Severe relative harm in the learned study | On each tape record whether the tested arm's weight-4 loss exceeds the simple adjacent-swap arm's by at least 24 points. The rate contrast between two arms is in percentage points. The relative tail averages the worst 5% of these differences from simple. |
| Absolute weight-4 upper-tail loss in the forward study | For each arm separately, take the largest 5% by probability mass of the equal-load mixture of absolute weight-4 scenario losses. Give the boundary observation fractional mass. Subtract the two arm-specific tail means for the contrast. |
| Moves and computation | Record submitted and applied extra relief actions separately from all discretionary machine changes and mandatory reroutes. Record solver wall time, process CPU time, end-to-end compute plus atomic validation, solver-limit hits and feasibility at return. |

The unit of inference is a complete scenario, or an anchor state in the conditional pilot. Pair arms on the scenario key before resampling within load. Calls from one scenario share the same downstream trajectory. Percent reductions compare aggregate means. Absolute score levels change with seed cohort, load mixture and physical assumptions. The within-cohort contrast identifies the intervention being tested.

| Stage | Planned comparison and inference |
| --- | --- |
| Fixed scope | Develop on 24, report descriptive paired percentile intervals on independent 40, 10,000 draws, NumPy seed 56701. Fixed selection uses development data. |
| Adaptive scope | Adaptive minus affected for full-episode 42 s loss. Resample within the two loads, 10,000 draws, seed 624871. Adopt only when the upper 95% bound is below zero and the checks pass. |
| Pair | Five predeclared contrasts, 20,000 draws, configuration seed 739142, two-sided 99% Bonferroni intervals. The comparisons include fixed-pair versus fixed and forecast versus fixed-pair. |
| Displaced | Three routing arms versus simple on two co-primary losses. Six two-sided Bonferroni intervals, each 99.1667%, 30,000 draws, configuration seed 846213. Both upper endpoints must fall below zero for an arm to meet both objectives. |
| Learned | Four predeclared common-clock contrasts on the 576 standard tapes, 20,000 stratified draws, seed 440018, 98.75% Bonferroni intervals. A separate 5,000-draw calculation checks the four conclusions. New stress loads, timed subsets, ablations and several risk metrics are secondary. |
| Forward | One prespecified primary comparison. Average the three load-specific mean paired differences with weights 1/3 each. Percentile 95% interval, 10,000 draws, NumPy default_rng seed 12395. The 100/400/500 allocation targeted an approximate 2.91-point detectable difference at 80% power using earlier paired variability. Estimated primary SE on these data is 0.79 points. No per-class noninferiority margin was fixed. |

The prospective bootstrap takes matched row indices, computes the difference of arm means inside each load and then averages the three differences. Numeric seed order is used inside each load. The final code processes 200 replicates per block. Secondary bootstrap draw counts are stored per row in `records/forward/tables/measured_contrasts.csv`. Stress outcomes are outside the primary estimate. The primary confidence interval excludes a mean improvement of 3 points. It includes both smaller benefits and harm.

## Results by experiment

### How the incumbent developed

| Experiment | Observations | Result |
| --- | --- | --- |
| Fixed scope | Independent 40, equally weighted moderate and heavy | Mean 42 s loss was 521.35 minimal, 482.50 affected, 477.41 full. Against minimal, reductions were 7.45% [3.53%, 11.23%] and 8.43% [4.78%, 12.29%]. Full minus affected was −5.08 points [−25.89, +12.44]. Affected applied a revised plan on 190 calls versus 126 for full and consumed less elapsed computation. |
| Depth-two adaptive scope | New 128 | Fixed 422.48, tree 433.27. Difference +10.79 [+4.41, +17.63], including +22.06 points in heavy load. Computation fell 15.4%. Weighted lateness and unfinished penalties rose. In the later separate 128-scenario pair study, adaptive minus fixed was −0.96 [−7.13, +5.19]. |
| Adjacent fallback | New 128 | Fixed 480.61, fixed with fallback 471.97. Difference −8.65 points, adjusted 99% [−16.69, −0.50]. Clearance loss fell from 603.18 to 591.47. The gain included −13.91 points for weight 4 and +5.26 points for weights 1 and 2 combined. Pair-only averaged 495.58. |
| Four-draw forecast veto | Same 128 | Forecast plus fallback averaged 464.71. Relative to fallback alone, the adjusted 99% interval for −7.26 was [−15.12, +0.08]. At the same return times, loss with the veto minus loss with the veto removed was −0.01 [−2.15, +1.60]. Expressed as the effect of removing the veto, the difference was +0.01 [−1.60, +2.15]. The subtraction is defined in `records/pair/isolate_veto.py`. |

### Displaced-job relief

The new routing decision preserved every base optimization and the simple fallback. With six comparisons adjusted jointly, both insertion-only and combined routing met the two loss objectives. The observed direct difference between combined and insertion-only was −2.27 points [−5.27, +0.74].

| Additional move vs simple | 42 s total difference, points [99.17%] | Weight-1/2 difference, points [99.17%] |
| --- | --- | --- |
| Insert | −4.24 [−8.40, −0.28] | −2.99 [−5.61, −0.36] |
| Exchange | −3.58 [−7.57, +0.33] | −0.88 [−3.33, +1.50] |
| Combined | −6.51 [−10.66, −2.42] | −3.32 [−5.90, −0.74] |

Combined reduced clearance loss from 541.96 to 535.07 points. Of 366 extra moves applied, 355 occurred in heavy load. The 42 s total contrast was −12.66 in heavy and −0.37 in moderate. Weight-2 loss fell by 3.62 points. Weight-1 loss changed by +0.30 [−1.02, +1.64]. Among 911 reference fallback opportunities, only insertion qualified in 154, only exchange in 113, both in 130 and neither in 514. When both qualified, the selected representative beat the other in 52 states, tied in 26 and lost in 52. A common-clock full-path analysis also favored combined over simple, −3.84 [−6.40, −1.36]. On the designated 128-scenario subset, the direct comparison against the original fixed affected policy was 502.47 to 485.71 at 42 s (−3.34%) and 633.45 to 614.11 at clearance (−3.05%). Stage-specific percentages cannot be added across cohorts.

### Learned policy and priority guards

| Prespecified endpoint on standard 576 | Estimate and simultaneous 98.75% interval |
| --- | --- |
| Learned choice vs existing combined routing, 42 s total | 407.15 vs 407.19, −0.045 points [−1.55, +1.43] |
| Learned choice vs insertion-only, 42 s total | 407.15 vs 409.73, −2.58 points [−4.91, −0.30] |
| Both guards added to learned choice, weight-1 clearance tardiness | 4.967 to 4.918 s/order, −0.049 [−0.101, +0.001] |
| Adding both guards to learned choice, severe weight-4 harm rate (each arm's events defined relative to simple) | 45/576 to 18/576, −4.69 percentage points [−7.12, −2.60] |

Both guards increased mean total loss from 407.15 to 410.19. The protected policy took 98 relief actions for 18 severe cases. Its historical-frequency random control took 99 for 16. Its relative worst-5% harm fell from 90.60 to 52.50, while absolute weight-4 tail loss rose from 616.18 to 626.61. On the independently timed standard subset of 144, learned minus combined total loss was +1.15 [−5.08, +7.48]. The new risk probes improved development AUC from 0.634 to 0.674, but on 572 fresh standard candidates AUC went from 0.581 to 0.572 and Brier score from 0.147 to 0.150. In the 101 severe candidate outcomes, orders arriving after the choice accounted for 57.28 of 69.90 mean extra weight-4 points.

Across the 368 eligible reference states, if the realized future were known, selecting the better action family could gain 3.24 points per opportunity relative to static. Additionally allowing hold could gain another 8.06. Those are one-decision hindsight bounds. The runnable calculation groups `records/learned/analysis/candidate_outcomes.csv` by load, seed and call, uses the two type representatives when available and compares the observed static selection, the best representative and the best representative-or-hold.

### Prospective pilot and trial

The 48 anchors produced 768 conditional futures and 1,776 state–future–action outcomes. Selection-half differences against static were −0.251 for capacity and −0.186 for score. On held-out futures they were −0.44 [−1.08, 0.00] and −1.15 [−2.71, +0.34]. Capacity changed the incumbent's choice in 4/48 states and score in 12/48. The best action agreed across the two halves in 28/48. Perfect short binary signals for urgent arrival, repair completion or imminent wear changed validation loss by +0.06, −0.06 or −0.13 points. All three 95% intervals crossed zero. These signals were supplied only in a diagnostic.

| Independent prospective group | Scenarios | Static loss | Capacity minus static, points [95%] |
| --- | ---: | ---: | --- |
| Standard, equally weighted | 1,000 | 429.11 | +0.42 [−1.17, +1.95] |
| Moderate | 100 | 60.57 | −1.25 [−2.51, −0.13] |
| Transition | 400 | 361.99 | +2.26 [−0.21, +4.86] |
| Heavy | 500 | 864.76 | +0.25 [−3.41, +3.86] |
| Urgent stress | 64 | 1,228.09 | +3.09 [−6.48, +12.05] |
| Failure/repair stress | 64 | 1,390.13 | +3.02 [−12.88, +18.36] |

The standard equal-load estimate was the single prespecified primary comparison. The five load-specific intervals in the table are nominal 95% intervals from secondary comparisons.

In the standard population, score deferral and random deferral changed 42 s total loss by +0.41 [−1.10, +1.91] and +0.94 [−0.76, +2.63], respectively. Clearance was 497.82 static vs 498.45 capacity, +0.63 [−1.47, +2.72]. Weight-1 clearance tardiness changed by −0.022 s/order [−0.052, +0.006]. Weight-4 absolute tail loss changed from 657.09 to 665.24, +8.16 [−5.55, +22.85]. Raw scenario counts were 320 improvements, 349 ties and 331 deteriorations. Counts use one vote per observed scenario. The primary mean gives equal total weight to each load.

Same-state reconstruction found actual changes to the proposed action on 50 of 1,034 eligible capacity-path calls (4.84%), or 0.36% of all 14,000 calls. For 582 eligible calls all candidate pressure adjustments were zero. The changes comprised 26 holds and 24 switches in distinct scenarios. By load the changed/offered counts were 1/6, 21/297 and 28/731. In moderate load, 94/100 scenarios had no extra opportunity in either independently timed path, yet those scenarios accounted for 89.4% of the observed aggregate reduction. The subgroup difference therefore cannot be attributed to the choice rule alone. In the separate matched-frequency comparison (192), capacity averaged 408.58 vs 406.82 for random, difference +1.77 [−2.46, +6.17].

| Measurement or sensitivity check | Reproduced interpretation |
| --- | --- |
| Identical policy run twice on 48 tapes | The published report's wording for +5.25 [−1.61, +12.44] mislabeled a randomized B-minus-A contrast as chronological. Reading the recorded execution order gives second minus first −8.33. A 20,000-draw within-load bootstrap with seed 20261126 gives [−15.51, −1.89]. The average absolute difference was 13.00, p90 43.67 and 17/48 pairs were unchanged. Giving the two execution orders equal weight within each load in the 1,000-scenario trial yields +0.41 [−1.13, +1.97]. The logs do not identify a cause of the order difference. |
| Movement price | The primary objective prices elapsed operating consequences and has no separate per-move fee. Capacity reduced extra relief from 0.715 to 0.686 per scenario. All discretionary machine reassignments changed from 5.899 to 5.916. If each extra relief action costs 20 points, capacity minus static is −0.16 [−1.84, +1.54]. Score minus static is −2.11 [−3.79, −0.41], while random deferral also saves 1.74 points on average. Score increases weight-1 clearance tardiness by 0.041 s [0.010, 0.073]. Capacity's observed break-even price is 14.45 points per extra action. No field movement cost was observed. |

### E3. Allocation of the computation budget

Use seven consecutive pairs of calls, each with a combined internal limit of 130 ms, totaling 910 ms per episode. The fixed arm uses 65/65. The adaptive arm gives the first call 95 ms when at least seven jobs wait and at least two machines are up, otherwise 35 ms. The second gets the remainder. The random arm randomizes the first allocation. The forward primary did not meet its adoption criterion, so all three budget arms used static routing. The design code switches the common routing to the nominee if a fresh primary upper bound is below zero.

On 96 independent scenarios, the fixed, adaptive and randomized 42 s means were 418.02, 419.24 and 420.70. Adaptive minus fixed was +1.22 [−4.83, +7.55]. Clearance was +4.54 [−3.55, +12.87]. Weight-1 clearance tardiness increased by 0.165 s [0.009, 0.346]. Actual CPU time changed by +8.6 ms [−39.4, +61.9]. Equal time-limit sums allow different actual consumption because a solve may end early.

### E4. Processing variability, rework, batches and resources

Across 72 new scenarios, hold the original orders, due times and weights fixed. `records/forward/shop.py` constructs the additional process, and `records/forward/ablations.py` runs the one-factor changes.

| Physical extension | Exact rules |
| --- | --- |
| Hidden duration | For each order/visit and machine, multiply nominal time by exp(0.20 Z − 0.20²/2), with Z a standard normal from the keyed local RNG. The policy sees nominal service and observed progress. The base level uses nominal durations. |
| Rework | A keyed first-pass probability of 0.12 produces at most one rework visit. Its ID is n + original ID, its nominal times are 45% of the original and it inherits original weight and due date. A processing visit has its own multiplicative draw. |
| Input and output batches | Release to the cell at the next 2-second boundary, capped at 38. Successful visits enter a single packing queue. Start with three ready orders or after the oldest waits 1.5 s. Pack at most three in arrival order. Packing time is 0.35 + 0.12 × batch size. Shipment occurs when packing finishes. |
| Labor and inventory | The constrained cell has a pool of two operators. Each active visit occupies one operator until that visit finishes, including time paused for a breakdown. The three-operator comparison changes this limit to three. Each start claims one unit of material indexed by original ID modulo 3. Start with three units of each type, replenish each type by one every 4 s, cap at four. |
| Buffers and dispatch | Three waiting slots per machine, excluding its active visit. Excess work waits at the entrance, considered by release and ID for a compatible open slot. With limited labor choose the available machine with the earliest released feasible queue head. Break ties by machine index. Live plans must fit queue capacity. |
| Accounting | Track original order release to final shipment even when input was delayed or the order needed two visits. The eligibility set, original customer denominators and loss weights remain comparable across variants. |

| Cumulative condition on the same 72 order streams | Static 42 s mean loss | Mean last shipment, s | Capacity minus static at 42 s [95%] |
| --- | ---: | ---: | --- |
| Base cell | 430.41 | 52.24 | −5.32 [−11.90, +0.11] |
| Variable processing | 443.18 | 53.31 | −1.09 [−7.10, +5.29] |
| Add rework and input/packing batches | 630.96 | 57.08 | +2.07 [−4.99, +9.58] |
| Add labor, material and buffer limits | 1,185.51 | 75.52 | −2.52 [−12.29, +6.78] |

| One factor changed on the designated 24 | 42 s loss difference | Clearance loss difference [95%] | Last shipment difference, s |
| --- | ---: | --- | ---: |
| Add rework only to variable processing | +83.67 | +109.78 [+69.45, +149.64] | +1.91 |
| Add batches only to variable processing | +104.25 | +109.83 [+85.02, +133.68] | +1.98 |
| Increase operators from two to three under full constraints | −291.93 | −487.45 [−582.80, −396.81] | −3.13 |
| Remove material shortage | −10.23 | −45.40 [−86.38, −6.75] | −0.74 |
| Relax machine input buffers | −17.74 | −2.87 [−75.27, +70.40] | +4.32 |

Increasing staffing improved 42 s loss on all 24 and clearance on 23/24. Clearance fell by 29.84% on this subset. This was a synthetic capacity change of one operator. Reassigning the same two operators during a repair and measuring real staffing cost are future experiments. In all-constrained standard shop paths, mean external backlog was 575.35 order-seconds, labor wait 66.34 machine-seconds and material wait 7.99 machine-seconds. These quantities can overlap and have different units.

## Reproduction limits and next research decision

The independent confirmations concern this simulator and its published operating assumptions. The deterministic audit replays the earlier recorded decisions and charged times. A newly executed MILP can hit the same internal limit with a different feasible incumbent. Actual return time can also change which physical events happen before application. Record host, package versions, solver/core count and whether return times were synchronized. The A/A control quantifies this source of variation on the reference host.

Two exploratory historical statements have less recoverable evidence than the six released studies. They are preserved so an independent reader can identify their provenance.

| Earlier exploratory result | What can be checked |
| --- | --- |
| Mean first-target swap gain of 4.43 points, heavy-load seeds 8101–8196 | The pair study narrative records the value and subsequent protocols preserve the seed range. The original pilot's per-call decisions, timing records and standalone runner were not found in the six evidence packages. The 128-scenario full-policy comparison, its synchronized veto study and the 184 common-state candidate checks are runnable. |
| Three additional historical rules on the same 704 scenarios | The earlier project summary records 2,112 exploratory paths and standard 42 s means of 407.04 for scoring the incumbent candidate, 407.06 for scoring both family representatives and 407.34 for frequency-matched random deferral. Clearance means were 467.14, 467.21 and 466.88. The exact trial driver and per-path records for this extra comparison were not located. These are historical figures, separate from the fully archived 2,112 independently measured arm rows in the twelve-policy trial. |

The results support keeping affected-scope MILP, adjacent fallback, displaced-job insertion/exchange and the fixed 65 ms budget as the research reference. Among the five individual shop changes on 24 scenarios, raising the operator limit from two to three produced the largest reduction in clearance loss. Both settings keep an operator assigned throughout repair, so the effect of releasing that operator during repair is still unmeasured. The next informative test would keep the same two operators and the same incoming orders while comparing continued assignment with release/reassignment during repair. Field validation needs linked original order release, due, priority, qualified machines, start and finish times, outage and repair events, worker assignments and releases, materials, queued work, rework, packing and final shipments. Actual move costs and acceptable class-specific harm limits are needed for an operational adoption decision.

