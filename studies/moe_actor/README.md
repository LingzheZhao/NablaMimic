# StableMimic's MoE actor and the training length in recovery training

**Question.** The tracking cost of a condition is its tracking error over the 34 commanded clips minus that of
tracking-only (the same training with recovery training switched off) at the same seed and training length. Does
StableMimic's mixture-of-experts (MoE) actor, trained with its mixing losses, lower the tracking cost of recovery
training relative to a single actor network, while the trained policy still gets up from lying starts (the question
on the MoE actor)? Is the tracking cost a matter of training length (the question on training length)?

**Answer.**

- MoE recovery does not lower the tracking cost relative to single-network recovery: its tracking cost is higher by
  0.0053 m at seed 0 and by 0.0063 m at seed 1. It keeps getting up: 99 of the 100 placed lying starts get up at both
  seeds, as with single-network recovery (the rule asks for at least 94).
- MoE recovery with full-width experts (added after results) does not lower the tracking cost either: the tracking cost
  of single-network recovery minus its own is -0.0003 m (seed 0) and 0.0008 m (seed 1), both below the rule's 0.001 m.
  Two trainings of single-network recovery at seed 1 differ by 0.0010 m, so a difference of about 0.001 m in either
  direction is not excluded.
- The tracking cost is a matter of training length: single-network recovery at 6,000 updates, twice the declared 3,000,
  has a tracking cost of 0.440 times (seed 0) and 0.434 times (seed 1) its tracking cost at 3,000 updates; the rule asks
  for 0.5 times or less.
- Exploratory: at four times the training length (12,000 updates) the tracking cost of single-network recovery is 0.0023
  m (seed 0) and 0.0030 m (seed 1) at the final checkpoints on the NVIDIA GeForce RTX 4090, against 0.0041 m and 0.0033
  m at twice the length. Read every 1,000 updates on an RTX 3090, the tracking cost is 0.0020 m and 0.0033 m at 9,000
  updates and 0.0028 m and 0.0030 m at 12,000; over these updates the learning rate and the largest step of the action
  target keep decaying.
- Of the 22 trainings (19 completed, 3 failed), six had updates with an action regression loss above 0.005: the first
  training of MoE recovery at seed 1, both trainings of MoE recovery with full-width experts, and the three failed
  trainings of MoE recovery, which ended on non-finite values.
- At both seeds, single-network recovery without the termination penalty (added after results) completes all six get-up
  clips that recovery training does not use as commands, and none of its first-row trials ends in a get-up window. With
  the penalty, single-network recovery completes six (seed 0) and five (seed 1) of them, and one first-row trial (seed
  1) ends in a get-up window (table 1).

The base conditions are tracking-only (no recovery training), single-network recovery (recovery training with one
actor network) and MoE recovery (recovery training with the MoE actor); the conditions table adds four that each change
one of these in one factor. A reduction is the tracking cost of single-network recovery minus the tracking cost of the
condition it is compared with. The study trains the conditions below with `nablamimic.torch_train`, rolls out each
final checkpoint with `nablamimic.engine_rollouts` on the scene of this repository's pair study
[studies/recovery/README.md](../recovery/README.md), and reads them with `studies/recovery/readings.py` and
`groups.py`. That page's "control" and "recovery" conditions are called tracking-only and single-network recovery
here, as in this study's declaration. The declaration was written before the first training; the Declaration section
below reproduces the conditions, readings and rules that this page reads, and lists every later change to them with
whether it came before or after results had been read. Values marked *StableMimic* are StableMimic's (arXiv
2608.02385v1, Section III and the table in the section "Implementation Details"); the rest is this study's choice.

## Declaration

### Conditions

| Condition | What it changes, against which args | Seeds | Declared before the trainings, or added after |
| --- | --- | --- | --- |
| tracking-only | `configs/absolute.args`, no added option | 0, 1 | declared |
| single-network recovery | `configs/recovery.args`: tracking-only plus the recovery options | 0, 1 | declared |
| MoE recovery | single-network recovery plus `--actor-moe`; a first and a second training of each seed | 0, 1; a first and a second training at each seed (the second at seed 1 did not complete) | first trainings declared; second trainings added after the first trainings |
| MoE recovery with full-width experts | MoE recovery with each expert's hidden widths equal to the single network's decoder's: `--actor-moe-expert-hidden 2048 1024 512 256` | 0, 1 | added after the tracking error of MoE recovery had been read |
| tracking-only and single-network recovery at twice the training length | the two conditions above with `--iters 6000` in place of 3,000; every schedule option unchanged | 0, 1 | declared |
| tracking-only and single-network recovery at four times the training length | the same with `--iters 12000 --ckpt-every 500`; no rule | 0, 1 | added after the rule on training length had been read |
| single-network recovery without the termination penalty | `configs/recovery.args` plus `--term-penalty 0 0.08 0.10`, against `2 0.08 0.10` of the recipe | 0, 1 | added after results: trainings with a failure penalty during recovery on BlinkMimic 2 had ended early (below) |

The conditions of one comparison are trained from one code revision and on one card model. Every training uses
`--execution compile-graph --matmul-precision nets_tf32` and is read at its final checkpoint (the
`actor_ema` weights, the running average of the actor's weights). MoE recovery is trained twice per seed because the
mixing network was renamed in the code and in the stored checkpoints after the first trainings; the second training
runs from the renamed revision with design, options, seeds and card model unchanged. BlinkMimic 2 is the other trainer
on which the same declaration was studied; it is in the [BlinkMimic 2 fork](https://github.com/LingzheZhao/blinkmimic2)
and not part of this repository, and its study of the MoE actor is
[`studies/moe_actor`](https://github.com/LingzheZhao/blinkmimic2/blob/moe-actor-study/studies/moe_actor/README.md)
there. Single-network recovery without the termination penalty reads a competing explanation named by the BlinkMimic 2
fork's [pair study](https://github.com/LingzheZhao/blinkmimic2/blob/recovery-pair-study/studies/recovery_pair/README.md)
for what ends first-row trials on get-up clips: NablaMimic trains with a termination penalty that reads the hidden
reference during recovery, whereas BlinkMimic 2's recovery training has its counterpart, the failure penalty, switched
off.

**The MoE actor** ([RECOVERY.md](../../RECOVERY.md), "Mixture-of-experts (MoE) actor") has a motion encoder shared by
two experts, a tracking expert and a recovery expert, and a mixing network (StableMimic's "gate") whose softmax gives
the two mixing weights; the action is the sum of the experts' actions weighted by them.

- *StableMimic:* two experts on the same command-conditioned input, a 29-dimensional action; a mixing network on
  proprioception only; a mixing target by regime (tracking, recovery, or a smooth change over StableMimic's 1.5-s
  "transition", this repository's blend, which is 75 controls at 50 Hz; a control is one 0.02 s policy step); a
  recovery start at 0.8 or more of the command's pelvis height keeps the tracking target; mixing loss weights 0.1
  (cross-entropy), 0.01 (consistency), 0.01 (expert alignment on blend controls); "transition 4.0", read as weight 4
  of blend rows in the cross-entropy.
- *This study:* the change of the mixing target over the blend is linear over those 75 controls; each expert's hidden
  widths are 1024, 512, 256, 128 (half of the single network's decoder, 2048, 1024, 512, 256) in MoE recovery and
  2048, 1024, 512, 256 with full-width experts; the mixing network has hidden widths 256 and 128 and reads the
  proprioception history (10 controls of 93 values), not the command; the softmax temperature is 1; the 0.8 comparison
  is made once, at the reset. Actor parameters: single network 8,903,485; MoE 7,798,748 (each expert 1,685,021, mixing
  network 271,490); MoE with full-width experts 13,921,244 (each expert 4,746,269).

### Readings

R (placed starts that get up), J (placed starts that rejoin their command), F (twins that fall), C (clips completed, of
the 40 clips of the motion library), E (aligned body-position error in metres), the placed starts, the twins and the
first-row trials are those of the [pair study](../recovery/README.md#readings). This page adds the following.

- **Tracking error** over the 34 commanded clips (and the six command-excluded clips): the mean of each clip's E in
  metres, from the first-row trials (`studies/recovery/groups.py`, `clip_group`). **Tracking cost:** a condition's
  tracking error minus tracking-only's at the same seed and training length (`comparison_rules`).
- **Ends per get-up window:** a get-up window is the rows 50 before to 50 after the end of at least 25 consecutive low
  rows (`get_up_windows`). A first-row trial enters a window unless it ended before the window's first control, and
  ends in it when its first terminating control lies inside it. `groups.py`, `window_ends`.
- **Cost at equal tracking exposure:** a window row is one environment's row in the window of one update
  ([RECOVERY.md](../../RECOVERY.md), "Records"). The tracking window rows of a recovery checkpoint
  (`recovery_tracking_window_rows_total` in its `log.jsonl` row) divided by the 262,144 window rows of a tracking-only
  update, all in tracking (4096 environments times a horizon of 64), give a matched tracking-only update. The cost at
  equal exposure is the recovery checkpoint's tracking error over the 34 commanded clips minus that of the nearest
  tracking-only checkpoint with first-row rollouts. It was computed by hand from the logs and the course rollouts'
  readings; the computation is not part of this repository. Table 4 holds the two tracking errors of each row, whose
  difference is the cost at equal exposure; the matched update also needs the trainings' `log.jsonl`.
- **Updates with a large action regression loss:** updates of `log.jsonl` whose `regression_loss` exceeds 0.005. The
  threshold was chosen after the first divergence was seen.
- **Expert size:** the largest absolute entry of an expert's 29-entry action, replayed on the CPU along recorded
  rollouts by a program that is not part of this repository (tracking controls: twins and first rows; recovery
  controls: placed starts before they get up). The same replays give the recovery-expert mixing weights on these
  controls in table 7. Redoing them needs the checkpoints at 3,000 updates of the first trainings of MoE recovery and
  the rollout records of their placed starts, twins and first rows.

### Decision rules

The rules this page reads, quoted from the study's declaration:

> **The MoE actor ([the question on the MoE actor]).** On one trainer, MoE recovery **lowers the tracking cost** if
> the tracking cost of single-network recovery minus that of MoE recovery is at least 0.003 m at both seeds. It **does
> not lower it** if that difference is below 0.001 m at both seeds. Otherwise the reading is **undecided** and a third
> seed (seed 2) is trained; the rule is then applied with "at all three seeds" in place of "at both seeds", and a
> reading that is still neither is reported as undecided. MoE recovery **keeps getting up** if its R is at least the R
> of single-network recovery minus 5 at both seeds, and **does not keep getting up** otherwise. The answer to [the
> question on the MoE actor] on a trainer is yes if MoE recovery lowers the tracking cost and keeps getting up, and no
> if it does not lower the tracking cost; if it lowers the tracking cost and does not keep getting up, both readings
> are reported and the answer is no. MoE recovery has a first and a second training at each seed [...]: the rules are
> read once on the first trainings of the two seeds and once on the second trainings. Where the two readings differ,
> the reading is undecided; where one of the two lacks a seed because a training failed [...], the rules are read on
> the other alone. The same rules apply to MoE recovery with full-width experts.

> **Training length ([the question on training length]).** The tracking cost **is a matter of training length** if
> the cost of single-network recovery at twice the training length is at most 0.5 times its cost at the declared
> length at both seeds, and **is not** if it is above 0.8 times at both seeds. Otherwise the reading is **undecided**.
> Each cost is taken against the tracking-only condition of the same length.

Changes to the declaration, each with its reason and with whether it came before or after results had been read:

- **Wording and phrases made definite.** The declaration's first wording named questions, conditions and readings by
  earlier working names; they were replaced by the papers' terms and by descriptive names, with no change of
  condition, reading, threshold or rule. The pelvis heights that the 0.8 rule compares and when it compares them, the
  mixing network's input and the decoder's widths were written out. The declaration does not say whether results had
  been read when the working names were replaced or when these items were written out. The outcome "undecided" of the
  training-length rule and the MoE rule's third seed and answer were settled after the first readings of the MoE actor
  on NablaMimic, by the stricter reading.
- **MoE recovery with full-width experts added, after results.** The tracking cost of MoE recovery was above
  single-network recovery's at both seeds while its mixing weights followed the regimes; this condition separates
  halved capacity from the mixture.
- **MoE recovery trained twice.** Both trainings of each seed are reported with their revisions, and the rules are
  read on each. This followed the first trainings; the declaration does not say whether their readings had been seen
  when it was added.
- **Trainings that end on non-finite values, after the first such end** (second training, seed 0, update 448). Such a
  training is reported as failed and trained once more at the same seed and revision; a second such end is not
  retried. A failed training has no reading; the rules are read on the completed ones. Updates with an action
  regression loss above 0.005 are reported without a rule.
- **Termination-penalty counterpart added, after results on BlinkMimic 2:** three trainings there with a failure
  penalty during recovery had ended before iteration 600 (BlinkMimic 2 counts its training in iterations, NablaMimic
  in updates), as the BlinkMimic 2 fork's
  [world-model study](https://github.com/LingzheZhao/blinkmimic2/blob/world-model-study/studies/world_model/README.md)
  reports.
- **Four times the training length added, after results.** The rule on training length had read "a matter of training
  length" (0.44 and 0.43 times). No rule is declared: a levelling-off late in a training is not separable from the
  schedules, which decay until update 16,000.
- **Trainings repeated at one seed.** This was noted after results on BlinkMimic 2 had been read: the conditions on
  the world model's width and link inputs of its
  [world-model study](https://github.com/LingzheZhao/blinkmimic2/blob/world-model-study/studies/world_model/README.md),
  and the seed 2 trainings of tracking-only and single-network recovery of its
  [MoE actor study](https://github.com/LingzheZhao/blinkmimic2/blob/moe-actor-study/studies/moe_actor/README.md).
  Single-network recovery at seed 1 differs by 0.0010 m between its two trainings with identical arguments and
  different revisions. "Does not lower" for MoE recovery with full-width experts stands as the rule's outcome, with the
  caveat that it does not exclude a difference of about 0.001 m in either direction. The other two outcomes rest on
  differences of 0.004 m and more: the reductions of MoE recovery are -0.0053 m and -0.0063 m, and the costs of
  single-network recovery at 3,000 and 6,000 updates differ by 0.0053 m and 0.0043 m.

## Commands, in order

Run from the repository root in the provisioned trainer environment; `LAFAN1_G1_DIR`, `MENAGERIE_DIR` and
`MOTION_CACHE_DIR` are the pair study's; `RUNS` and `STUDY` are output root folders of your choice. The steps ran at the
revisions that "Revisions and cards" in Results gives for each; the commands are written for this branch's code, and
the last column of that table says how each revision's code differs from it.

1. **Trainings**, one NVIDIA GeForce RTX 4090 with 48 GB each; a failed training is run again at its seed and revision.
   They ran at c1c2f392d06b (tracking-only, single-network recovery, the first trainings of MoE recovery, the
   twice-length trainings and single-network recovery without the termination penalty), at 3b219f44f854 (the second
   trainings of MoE recovery and MoE recovery with full-width experts; `--actor-moe-expert-hidden` does not exist at
   c1c2f392d06b) and at 5e1f7a97208c (the four-times-length trainings).

   ```bash
   COMMON="--execution compile-graph --matmul-precision nets_tf32 --save-wall-minutes 6001 --no-full-state-at-end"
   for seed in 0 1; do
     python -m nablamimic.torch_train --config configs/absolute.args --seed $seed --iters 3000 --ckpt-every 250 $COMMON --out $RUNS/tracking_only_seed$seed
     python -m nablamimic.torch_train --config configs/recovery.args --seed $seed --iters 3000 --ckpt-every 250 $COMMON --out $RUNS/single_network_recovery_seed$seed
     python -m nablamimic.torch_train --config configs/recovery.args --actor-moe --seed $seed --iters 3000 --ckpt-every 250 $COMMON --out $RUNS/moe_recovery_seed$seed
     python -m nablamimic.torch_train --config configs/recovery.args --actor-moe --actor-moe-expert-hidden 2048 1024 512 256 --seed $seed --iters 3000 --ckpt-every 250 $COMMON --out $RUNS/moe_recovery_full_width_seed$seed
     python -m nablamimic.torch_train --config configs/absolute.args --seed $seed --iters 6000 --ckpt-every 250 $COMMON --out $RUNS/tracking_only_twice_length_seed$seed
     python -m nablamimic.torch_train --config configs/recovery.args --seed $seed --iters 6000 --ckpt-every 250 $COMMON --out $RUNS/single_network_recovery_twice_length_seed$seed
     python -m nablamimic.torch_train --config configs/recovery.args --term-penalty 0 0.08 0.10 --seed $seed --iters 3000 --ckpt-every 250 $COMMON --out $RUNS/single_network_recovery_without_termination_penalty_seed$seed
     python -m nablamimic.torch_train --config configs/absolute.args --seed $seed --iters 12000 --ckpt-every 500 $COMMON --out $RUNS/tracking_only_four_times_length_seed$seed
     python -m nablamimic.torch_train --config configs/recovery.args --seed $seed --iters 12000 --ckpt-every 500 $COMMON --out $RUNS/single_network_recovery_four_times_length_seed$seed
   done
   ```

2. **The scene**, not run again: a byte copy of the pair study's, written by `python studies/recovery/scene.py --pair
   studies/recovery/pair.json --out $STUDY/scene`.
3. **Final-checkpoint rollouts**, three per training, on the RTX 4090 48 GB of its training, with
   `nablamimic.engine_rollouts` of the revision that trained it (`ITER`: the last update):

   ```bash
   python -m nablamimic.engine_rollouts --run $RUN --iter $ITER --scene $STUDY/scene/placed.json --termination nonfinite --controls 1000 --out $STUDY/rollouts/$NAME-$ITER-placed
   python -m nablamimic.engine_rollouts --run $RUN --iter $ITER --scene $STUDY/scene/twins.json --termination nonfinite --controls 1000 --out $STUDY/rollouts/$NAME-$ITER-twins
   python -m nablamimic.engine_rollouts --run $RUN --iter $ITER --scene $STUDY/scene/first_rows.json --termination recipe --controls 13654 --out $STUDY/rollouts/$NAME-$ITER-first-rows
   ```

4. **Course rollouts**, the third command only, on one RTX 3090 (24 GB): the twice-length trainings at every 250
   updates from 3,000 to 6,000; the four-times-length trainings at every 500 updates from 6,000 to 12,000;
   and, for table 4, the twice-length tracking-only trainings at 2,000 and 2,250 updates. Their tracking error over the
   34 commanded clips and their commanded clips completed (tables 3 and 4) were read by a program that is not part of
   this repository, which applies `first_row_reading` of `studies/recovery/readings_core.py` to the first-row rollouts
   alone (`readings.py` also needs placed starts and twins).
5. **Readings**, on the CPU, with `readings.py` of the revision that trained the checkpoint and `groups.py`:

   ```bash
   python studies/recovery/readings.py --pair studies/recovery/pair.json --scene $STUDY/scene --placed $STUDY/rollouts/$SAVE-placed --twins $STUDY/rollouts/$SAVE-twins --first-rows $STUDY/rollouts/$SAVE-first-rows --out $STUDY/readings/$SAVE
   python studies/recovery/groups.py --scene $STUDY/scene --save tracking-only:0=$STUDY/readings/$SAVE ... --out $STUDY/clip-groups
   ```

   `groups.py` ran at 3b219f44f854 for the trainings of c1c2f392d06b, the second trainings and the full-width
   trainings, and at 5e1f7a97208c for the four-times-length trainings. `groups.py` has no four-times-length
   conditions: the four-times-length saves were read in a run of their own under the names of the 3,000-update
   conditions, so that the tracking cost it gives for single-network recovery is taken against tracking-only at 12,000
   updates:

   ```bash
   python studies/recovery/groups.py --scene $STUDY/scene --save tracking-only:0=$STUDY/readings/$SAVE ... --save single-network-recovery:1=$STUDY/readings/$SAVE --out $STUDY/four-times-length-groups
   ```

## What the study does not show

- **Two seeds.** It cannot carry small differences or any statement beyond its two seeds; no rule reading was
  undecided, so no third seed was trained.
- **A wider single network.** StableMimic compares its MoE actor with a wider single network; no condition trains one.
- **Post-fall measures.** The scene has no pushes, so StableMimic's push-to-fall measures are not read. Limb and joint
  measures were read, by a program that is not part of this repository, on the placed starts of the four trainings at
  3,000 updates (single-network recovery and the first trainings of MoE recovery, both seeds; 3 s each) and are not
  reported otherwise: 95th-percentile limb speed 2.14 to 2.25 m/s, limb path 6.0 to 6.4 m, joint speed 2.48 to 2.53
  rad/s.

## Results

**Revisions and cards.**

The trainings and readings ran while the code was being written, at the revisions below. These revisions, apart from
9245b4e0a477 and 7604830cb368 of the pair study, are not in this branch's history, which holds the final code in a few
commits. The last column says, from a diff restricted to the code that the row's commands execute, how each revision
differs from this branch's code.

| Revision that ran | What it trained, computed or read | How its code differs from this branch's, in the code those commands execute |
| --- | --- | --- |
| c1c2f392d06b | first trainings of tracking-only, single-network recovery and MoE recovery; both at twice the length; single-network recovery without the termination penalty; their rollouts and `readings.py` readings; course rollouts to 6,000 updates; expert-size replays | The MoE actor's functions, the mixing network's key in the stored actor, the 0.8 rule's state key, the window outputs, the MoE log columns and some error messages had other names or texts, so this branch's `engine_rollouts` cannot read the MoE checkpoints of these first trainings, whose rollouts and expert-size replays (their rows of tables 1, 2 and 7) can be redone only at this revision. `--actor-moe-expert-hidden` and the two checks of its widths did not exist, so `config.json` lacks its key, and the experts had this branch's default widths and initialization. A log value that was not finite ended the training, where this branch writes it as null; the trainings that completed here logged none, so no cited result depends on it. |
| 3b219f44f854 | second trainings of MoE recovery (with the failed ones of table 6) and MoE recovery with full-width experts, their rollouts and readings; `groups.py` for the trainings of c1c2f392d06b and of this revision | Only the training log differs: a log value that was not finite ended the training, where this branch's trainer writes it as null and goes on. That ended the second training of MoE recovery at seed 1 at update 513 and its rerun at update 483 (table 6); with this branch's code these two trainings would not end there. `groups.py`, the networks, the environment, `engine_rollouts` and `readings.py` are as in this branch. |
| 9245b4e0a477 | the pair study's single-network recovery at seed 1, read here only for the comparison under "What the results do not show" | Comments and docstrings differ, and this branch's `torch_train.py` builds the same environment through `build_environment`. This branch adds the MoE options: `config.json` gains the keys `actor_moe` and `actor_moe_expert_hidden`, their checks pass with the options off, and the MoE code paths are not taken. This branch writes a log value that is not finite as null; the training completed, so the cited 0.0357 m does not depend on it. |
| 7604830cb368 | the pair study's rollouts and readings of that training, which give its 0.0357 m ([studies/recovery/README.md](../recovery/README.md)) | `engine_rollouts.py`, `readings.py` and `readings_core.py` are as in this branch. This branch adds the MoE code paths to the networks, the environment, `recovery.py` and the environment builder of `torch_train.py`; a single-network checkpoint does not take them, so the cited 0.0357 m does not depend on them. |
| 5e1f7a97208c | the four-times-length trainings, their final-checkpoint and course rollouts (6,000 to 12,000 updates), `readings.py` and `groups.py` | none |

Every training and final-checkpoint rollout ran on one NVIDIA GeForce RTX 4090 with 48 GB; the course rollouts ran on
one NVIDIA GeForce RTX 3090 with 24 GB. A checkpoint reads differently on the two: the tracking error over the 34
commanded clips of eight checkpoints (both conditions at 6,000 and 12,000 updates, both seeds) differs by 0.00004 m or
less in seven and by 0.00043 m in tracking-only at four times the length, seed 0 (0.02384 on the RTX 4090, 0.02341 on
the RTX 3090); numbers from the two card models are not compared without saying so. The declaration asks for one code
revision per comparison: the comparisons of the first trainings and of the twice-length trainings ran at one revision,
those of the second trainings, of full-width experts and of four times the length at two. Three trainings failed (table
6); MoE recovery has no second training at seed 1. The four-times-length trainings ran at a later revision,
5e1f7a97208c, which includes every change from c1c2f392d06b to 3b219f44f854 and the null-writing log row. In a
tracking-only or single-network training these change only what is written: `config.json` holds the key of
`--actor-moe-expert-hidden`, and a log value that is not finite is written as null instead of ending the training; the
logs of the four-times-length trainings hold no value so replaced. A separate numpy-only program, not part of this
repository, recomputed the clip-group readings and the rules for the 15 final checkpoints of table 1 other than the
four-times-length ones, from their rollout records; table 1 holds the values it was compared with. The largest
differences from this study are 5.8e-11 m in the tracking error over the commanded clips, 1.8e-10 m over the excluded
clips, and 0 in clips completed, R, J and F; the rules read the same. It did not recompute the ends per get-up window or
the four-times-length checkpoints.

**Final checkpoints.** Table 1 gives each final checkpoint: tracking error over the 34 commanded clips (m), clips
completed, R, J, F, C, excluded clips completed and their tracking error (m), and first-row trial ends in get-up
windows over windows entered. The last column counts, for first-row trials of three clip groups (the five get-up
clips that give the hidden reference, fallAndGetUp1_subject4, and the commanded clips with a get-up window), the
get-up windows in which a trial ended, over the windows it entered.

| Condition | Seed | Tracking error (m) | Commanded completed (of 34) | R | J | F | C | Excluded completed (of 6) | Excluded tracking error (m) | Ends in get-up windows / windows entered: hidden clips; fallAndGetUp1_subject4; commanded clips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tracking-only | 0 | 0.0271 | 34 | 36 | 36 | 0 | 40 | 6 | 0.0391 | 0/92, 0/19, 0/44 |
| tracking-only | 1 | 0.0271 | 34 | 34 | 31 | 0 | 40 | 6 | 0.0388 | 0/92, 0/19, 0/44 |
| single-network recovery | 0 | 0.0364 | 33 | 99 | 99 | 0 | 39 | 6 | 0.0517 | 0/92, 0/19, 0/39 |
| single-network recovery | 1 | 0.0347 | 34 | 99 | 98 | 1 | 39 | 5 | 0.0530 | 1/81, 0/19, 0/44 |
| MoE recovery, first training | 0 | 0.0417 | 33 | 99 | 98 | 1 | 37 | 4 | 0.0632 | 2/78, 0/19, 0/42 |
| MoE recovery, first training | 1 | 0.0410 | 33 | 99 | 98 | 1 | 37 | 4 | 0.0618 | 2/75, 0/19, 0/40 |
| MoE recovery, second training | 0 | 0.0418 | 33 | 99 | 98 | 1 | 37 | 4 | 0.0626 | 1/65, 0/19, 0/39 |
| MoE recovery with full-width experts (added after results) | 0 | 0.0368 | 31 | 99 | 99 | 0 | 36 | 5 | 0.0522 | 0/91, 0/19, 1/38 |
| MoE recovery with full-width experts (added after results) | 1 | 0.0339 | 33 | 99 | 98 | 0 | 38 | 5 | 0.0502 | 1/82, 0/19, 0/44 |
| tracking-only, twice the length | 0 | 0.0247 | 34 | 53 | 50 | 0 | 40 | 6 | 0.0354 | 0/92, 0/19, 0/44 |
| tracking-only, twice the length | 1 | 0.0258 | 34 | 44 | 41 | 0 | 40 | 6 | 0.0358 | 0/92, 0/19, 0/44 |
| single-network recovery, twice the length | 0 | 0.0288 | 34 | 99 | 99 | 0 | 40 | 6 | 0.0405 | 0/92, 0/19, 0/44 |
| single-network recovery, twice the length | 1 | 0.0291 | 34 | 99 | 99 | 0 | 40 | 6 | 0.0427 | 0/92, 0/19, 0/44 |
| single-network recovery without the termination penalty (added after results) | 0 | 0.0357 | 33 | 98 | 96 | 2 | 39 | 6 | 0.0491 | 0/92, 0/19, 0/43 |
| single-network recovery without the termination penalty (added after results) | 1 | 0.0361 | 32 | 97 | 97 | 0 | 38 | 6 | 0.0488 | 0/92, 0/19, 0/38 |
| tracking-only, four times the length (exploratory) | 0 | 0.0238 | 34 | 54 | 51 | 0 | 40 | 6 | 0.0328 | 0/92, 0/19, 0/44 |
| tracking-only, four times the length (exploratory) | 1 | 0.0231 | 34 | 39 | 38 | 0 | 40 | 6 | 0.0327 | 0/92, 0/19, 0/44 |
| single-network recovery, four times the length (exploratory) | 0 | 0.0262 | 34 | 99 | 99 | 0 | 40 | 6 | 0.0376 | 0/92, 0/19, 0/44 |
| single-network recovery, four times the length (exploratory) | 1 | 0.0261 | 34 | 99 | 99 | 0 | 40 | 6 | 0.0370 | 0/92, 0/19, 0/44 |

**Rule readings.** Table 2 gives the tracking cost of each condition (m) against tracking-only of the same seed and
training length, and the reduction or ratio a rule reads (differences before rounding).

| Reading | Seed 0 | Seed 1 |
| --- | --- | --- |
| tracking cost, single-network recovery | 0.0094 | 0.0077 |
| tracking cost / reduction, MoE recovery, first training | 0.0147 / -0.0053 | 0.0140 / -0.0063 |
| tracking cost / reduction, MoE recovery, second training | 0.0147 / -0.0053 | no training completed |
| tracking cost / reduction, MoE recovery with full-width experts (added after results) | 0.0097 / -0.0003 | 0.0069 / 0.0008 |
| tracking cost / ratio to the cost at 3,000 updates, single-network recovery at twice the length | 0.0041 / 0.440 | 0.0033 / 0.434 |
| tracking cost, single-network recovery without the termination penalty (added after results; no rule) | 0.0086 | 0.0091 |
| tracking cost, single-network recovery at four times the length (exploratory; against tracking-only at 12,000 updates) | 0.0023 | 0.0030 |

**Outcome: the MoE actor.** MoE recovery was trained twice at each seed. On the first trainings its tracking cost is
higher than single-network recovery's, so the reduction is -0.0053 m (seed 0) and -0.0063 m (seed 1), below the rule's
0.001 m at both seeds: MoE recovery **does not lower** the tracking cost. Its R is 99 at both seeds, above the rule's
bound of 94 (the 99 of single-network recovery minus 5): it **keeps getting up**. The second trainings lack seed 1
because that training failed twice, so the rules are read on the first trainings alone; the second training at seed 0
agrees, with a reduction of -0.0053 m. The answer to the question whether the MoE actor lowers the tracking cost while
the policy still gets up is therefore no on NablaMimic.

**Outcome: MoE recovery with full-width experts** (added after results). The tracking cost of single-network recovery
minus that of MoE recovery with full-width experts is -0.0003 m (seed 0) and 0.0008 m (seed 1), below 0.001 m at both
seeds, so MoE recovery with full-width experts **does not lower** the tracking cost; its R is 99 at both seeds, so it
**keeps getting up**. Two trainings of single-network recovery at seed 1 differed by 0.0010 m (first bullet under "What
the results do not show"), so this does not exclude a difference of about 0.001 m in either direction. Under the rule
that decides the MoE actor's answer, the answer for MoE recovery with full-width experts is also no.

**Outcome: training length.** The tracking cost of single-network recovery at twice the training length (6,000
updates) is 0.440 times (seed 0) and 0.434 times (seed 1) its cost at 3,000 updates, each cost taken against
tracking-only of the same length. Both ratios are at most 0.5, so the tracking cost **is a matter of training length**.

**Exploratory (added after results).** Table 3 gives the course of the cost on first-row rollouts along the trainings,
at every 1,000 updates (it was read every 250 updates up to 6,000 and every 500 from there), on the RTX 3090 (m):
single-network recovery / tracking-only / cost, with clips completed in brackets where below 34. The rows from 3,000 to
6,000 updates are checkpoints of the twice-length trainings, those from 6,000 to 12,000 of the four-times-length
trainings, so 6,000 updates appears for both. The 3,000-update row is a checkpoint along the twice-length trainings, not
the final checkpoint of the 3,000-update trainings of table 2.

| Update | Trainings | Seed 0 | Seed 1 |
| --- | --- | --- | --- |
| 3,000 | twice the length | 0.0366 (33) / 0.0270 / 0.0096 | 0.0350 (33) / 0.0277 / 0.0073 |
| 4,000 | twice the length | 0.0321 / 0.0260 / 0.0061 | 0.0326 / 0.0264 / 0.0062 |
| 5,000 | twice the length | 0.0296 / 0.0252 / 0.0044 | 0.0307 / 0.0259 / 0.0048 |
| 6,000 | twice the length | 0.0288 / 0.0247 / 0.0041 | 0.0292 / 0.0258 / 0.0033 |
| 6,000 | four times the length | 0.0293 (33) / 0.0250 / 0.0043 | 0.0288 (33) / 0.0251 / 0.0037 |
| 7,000 | four times the length | 0.0277 / 0.0249 / 0.0028 | 0.0280 / 0.0247 / 0.0033 |
| 8,000 | four times the length | 0.0269 / 0.0246 / 0.0023 | 0.0272 / 0.0240 / 0.0032 |
| 9,000 | four times the length | 0.0265 / 0.0245 / 0.0020 | 0.0268 / 0.0235 / 0.0033 |
| 10,000 | four times the length | 0.0261 / 0.0243 / 0.0018 | 0.0265 / 0.0234 / 0.0031 |
| 11,000 | four times the length | 0.0261 / 0.0239 / 0.0022 | 0.0265 / 0.0232 / 0.0033 |
| 12,000 | four times the length | 0.0262 / 0.0234 (33) / 0.0028 | 0.0261 / 0.0231 / 0.0030 |

At 12,000 updates the RTX 4090 gives costs of 0.0023 m and 0.0030 m (table 2), the RTX 3090 0.0028 m and 0.0030 m;
tracking-only at seed 0 completes 33 clips there, 34 on the RTX 4090.

**Exploratory (added after results).** Table 4 gives, per recovery checkpoint and seed, the tracking-only update that
matches the checkpoint's tracking exposure, the tracking-only checkpoint used, the two tracking errors over the 34
commanded clips (m), and the cost at equal tracking exposure beside the cost at equal updates (m). The recovery
checkpoints are single-network recovery at twice the length (3,000 and 6,000 updates) and at four times the length
(12,000 updates), read on the RTX 3090.

| Recovery checkpoint | Seed | Matched tracking-only update | Tracking-only checkpoint used | Single-network recovery (m) | Tracking-only (m) | Cost at equal exposure (m) | Cost at equal updates (m) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single-network recovery, twice the length, update 3,000 | 0 | 1999 | 2000 | 0.0366 | 0.0288 | 0.0078 | 0.0096 |
| single-network recovery, twice the length, update 6,000 | 0 | 4282 | 4250 | 0.0288 | 0.0258 | 0.0030 | 0.0041 |
| single-network recovery, four times the length, update 12,000 | 0 | 8831 | 9000 | 0.0262 | 0.0245 | 0.0017 | 0.0028 |
| single-network recovery, twice the length, update 3,000 | 1 | 2012 | 2000 | 0.0350 | 0.0296 | 0.0054 | 0.0073 |
| single-network recovery, twice the length, update 6,000 | 1 | 4283 | 4250 | 0.0292 | 0.0261 | 0.0030 | 0.0033 |
| single-network recovery, four times the length, update 12,000 | 1 | 8835 | 9000 | 0.0261 | 0.0235 | 0.0026 | 0.0030 |

The cost at equal updates exceeds the cost at equal exposure by 0.0003 m to 0.0019 m over the six rows, and the cost at
equal exposure at 12,000 updates is 0.0017 m at seed 0 and 0.0026 m at seed 1.

**Exploratory (added after results).** The schedules (`torch_nets.lr_schedule`, `torch_nets.action_delta`; none depends
on `--iters`) stand at 3,000, 6,000, 9,000 and 12,000 updates at learning-rate factors 0.928, 0.727, 0.466 and 0.233
and target steps 0.0282, 0.0235, 0.0175 and 0.0121 rad (0.941, 0.784, 0.582 and 0.403 of the start). The levelling-off
after about 9,000 updates (table 3) cannot be told apart from the schedules' effect.

**Exploratory (added after results).** Table 5 gives per condition, seed 0 / seed 1, the seconds per update (mean
`iteration_s` after update 100), the RTX 4090's peak memory (torch allocated / reserved, GiB; device, MiB), the actor's
trained parameters, and the updates with an action regression loss above 0.005 (count; first to last, peak).

| Condition | Seconds per update | Torch peak (GiB) | Device peak (MiB) | Actor parameters | Updates with loss above 0.005 |
| --- | --- | --- | --- | --- | --- |
| tracking-only (3,000 / 6,000 / 12,000 updates) | 0.429 / 0.436; 0.429 / 0.433; 0.432 / 0.433 | 31.81 / 38.19 | 39710 to 39712 | 8,903,485 | none at any length |
| single-network recovery (3,000 / 6,000 / 12,000 updates) | 0.440 / 0.436; 0.449 / 0.437; 0.450 / 0.437 | 31.91 / 38.28 (seed 1 at 3,000: 38.37) | 39812 / 39812 (seed 1 at 3,000: 39904) | 8,903,485 | none at any length |
| single-network recovery without the termination penalty (added after results) | 0.441 / 0.439 | 31.91 / 38.28 (seed 1: 38.37) | 39812 / 39904 | 8,903,485 | 0 / 0 |
| MoE recovery, first training; second training, seed 0 | 0.439 / 0.435; 0.443 | 32.37 / 38.88 | 40450 / 40450 | 7,798,748 | 0 / 7 (151–183, peak 0.173 at update 165); second training, seed 0: 0 |
| MoE recovery with full-width experts (added after results) | 0.545 / 0.568 | 36.15 / 43.82 | 45504 / 45504 | 13,921,244 | 1 (update 94, peak 0.00568) / 1 (update 74, peak 0.011) |

Table 5 shows that the MoE actor takes about as long per update as the single network (0.435 to 0.443 s against
0.436 to 0.450 s), the full-width experts 0.55 to 0.57 s, and that only trainings with the MoE actor have updates with
a large action regression loss. Table 6 gives the three failed trainings (seed 0's was run again and completed).

| Failed training of MoE recovery | Ended at update | What ended it | Updates with loss above 0.005 | Last row: regression loss, critic loss, reward mean, termination share |
| --- | --- | --- | --- | --- |
| second training, seed 0 | 448 | the trainer's check of the losses (non-finite critic loss) | 216 (120–447, peak 4.87e+11 at update 444) | 3.14e+11, 1.06e+31, -2.96e+13, 0.0074 |
| second training, seed 1 | 513 | a NaN in a logged value, which the log writer refuses | 415 (96–512, peak 5.59e+06 at update 511) | 6.2e+04, 1.94e+18, -1.59e+07, 0.0075 |
| second training, seed 1, trained once more at the same seed and revision | 483 | a NaN in a logged column, not known; the checked quantities were in their usual range at the last row | 2 (91–232, peak 0.0091 at update 232) | 0.000949, 0.474, 0.228, 0.0023 |

The study ran 22 trainings, 19 completed and 3 failed. Six had updates with an action regression loss above 0.005: the
first training of MoE recovery at seed 1, both trainings of MoE recovery with full-width experts, and the three failed
trainings of MoE recovery.

**Exploratory (added after results).** Table 7 gives, at 3,000 updates, the mean recovery-expert mixing weight over the
window rows of each regime ("kept": recovery window rows of episodes kept on the tracking target), the mixing
cross-entropy, and, for the first trainings, expert sizes (largest absolute entry of the action) and recovery-expert
mixing weight as median / 99th percentile on 160,000 tracking and 12,409 / 12,481 recovery controls.

| Training | Tracking | Recovery | Blend | Kept | Mixing cross-entropy | Size on tracking controls: tracking expert; recovery expert | Size on recovery controls: tracking expert; recovery expert | Recovery-expert mixing weight (median / 99th percentile) on tracking controls; on recovery controls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MoE recovery, first training, seed 0 | 0.059 | 0.941 | 0.355 | 0.614 | 0.240 | 2.68 / 4.75; 2.67 / 4.74 | 3.85 / 6.70; 4.33 / 6.73 | 0.054 / 0.332; 0.999 / 1.000 |
| MoE recovery, first training, seed 1 | 0.067 | 0.954 | 0.392 | 0.593 | 0.247 | 2.81 / 4.76; 2.80 / 4.69 | 3.65 / 6.05; 3.99 / 6.80 | 0.052 / 0.367; 0.998 / 1.000 |
| MoE recovery, second training, seed 0 | 0.067 | 0.946 | 0.337 | 0.450 | 0.246 | | | |
| MoE recovery with full-width experts (added after results), seed 0 | 0.059 | 0.962 | 0.373 | 0.750 | 0.222 | | | |
| MoE recovery with full-width experts (added after results), seed 1 | 0.059 | 0.958 | 0.374 | 0.779 | 0.218 | | | |

Table 7 shows that the mixing weight follows the regimes: about 0.06 on tracking window rows and 0.94 to 0.96 on
recovery window rows, but 0.45 to 0.78 on kept window rows, whose target is the tracking expert. On tracking controls
the experts' actions are of similar size (median 2.67 to 2.81); on recovery controls the recovery expert's is larger
(3.99 to 4.33 against 3.65 to 3.85); sizes were read for the first trainings only.

**Exploratory (added after results).** Single-network recovery without the termination penalty completes all six
excluded clips at both seeds and has no first-row trial ending in a get-up window (table 1). Single-network recovery
with the penalty completes six (seed 0) and five (seed 1) of the excluded clips and has one first-row trial ending in a
get-up window, at seed 1.

**What the results do not show.**

- Single-network recovery at seed 1 reads 0.0347 m here and 0.0357 m in the pair study, with the same seed and arguments
  at different revisions. Trainings with equal settings are not bit-equal. No two trainings at one revision with equal
  settings were made. So the outcome "does not lower" for MoE recovery with full-width experts does not exclude a
  difference of about 0.001 m in either direction.
- The tracking-only checkpoint used in table 4 is the nearest one with first-row rollouts, not the checkpoint at the
  exact matched update (1 to 169 updates away).
- The expert sizes replay recorded states of the 3,000-update policy. Actions and setpoints are not logged, so the
  cause of the divergences is not read.
