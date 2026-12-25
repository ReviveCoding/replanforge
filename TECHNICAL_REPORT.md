# Rescheduling the job displaced by an urgent order

Technical report · replanforge

A priority swap helps the urgent order but leaves another job farther from service. ReplanForge tests whether moving that displaced job to a second machine improves the loss of the whole schedule by the end of a 42-second simulated period.

## A proposal can expire

The three-machine simulator continues to admit orders, process jobs, fail and repair machines while the solver runs. On return, work may already have started or a destination may be down. The simulator checks the live queue, preserves frozen slots and rejects duplications or conflicts. A proposal returned after the horizon earns no credit.

The extended policy can insert the displaced job on another eligible machine or exchange it with movable work there. Relative to the simple swap, it requires lower projected total loss and lower combined loss for weight-one and weight-two jobs. It also protects the weight-four outcomes. This makes the effect of relief distinguishable from moving work after a breakdown.

## Matched simulation

| Contrast | Pairs | Loss difference | Interval |
| --- | ---: | ---: | ---: |
| Insertion and exchange versus reference | 640 | −6.51 | 99.17% adjusted [−10.66, −2.42] |
| Forward capacity policy versus static | 1,000 | +0.42 | 95% [−1.17, 1.95] |

The first comparison gives equal weight to 320 moderate and 320 heavy scenarios. Mean loss fell from 447.80 to 441.29. Heavy load accounted for 355 of the 366 additional moves. This concentration describes where the policy acted. It cannot determine how much benefit each load contributed without the corresponding losses.

## Replay

Run `python reference/check_displaced.py` to validate the 640 paired records, registry and 30,000 bootstrap draws. Keep the prospective capacity trial distinct from the earlier scheduling contrast. The separate worker-dispatch study had zero of 72 pairs completed at this snapshot. All cost units are simulated.

## Source record

- [Project documentation at 077adb91e](https://github.com/ReviveCoding/replanforge/blob/077adb91e45881ca1ba6c29fe9119f1af109b3cf/README.md)
- [reference/check_displaced.py](https://github.com/ReviveCoding/replanforge/blob/077adb91e45881ca1ba6c29fe9119f1af109b3cf/reference/check_displaced.py)
- [reference/displaced_jobs.csv](https://github.com/ReviveCoding/replanforge/blob/077adb91e45881ca1ba6c29fe9119f1af109b3cf/reference/displaced_jobs.csv)
- [docs/historical-studies.md](https://github.com/ReviveCoding/replanforge/blob/077adb91e45881ca1ba6c29fe9119f1af109b3cf/docs/historical-studies.md)
- [reference/expected/report_contrasts.csv](https://github.com/ReviveCoding/replanforge/blob/077adb91e45881ca1ba6c29fe9119f1af109b3cf/reference/expected/report_contrasts.csv)
