# Recovery from placed lying starts: a pair of trainings

**Question.** Does recovery training from placed lying starts against a hidden get-up reference
([RECOVERY.md](../../RECOVERY.md)) give a PyTorch-trainer policy that gets up from placed lying starts and rejoins its
command? Does that policy keep tracking the 40 LAFAN1 clips, against the same recipe without recovery? The recipe is
the tracking recipe of `configs/base/ours.args` ([RECOVERY.md](../../RECOVERY.md)); `configs/absolute.args` runs it on
NablaEngine with absolute actions.

The study trains a control and a recovery policy at two seeds with `nablamimic.torch_train`, rolls out each save with
`nablamimic.engine_rollouts` and reads the rollouts. The declaration is [pair.json](pair.json). Its margins, classes
and the conditions of outcome rows 2 to 12 were fixed before the trainings; its wall-time and unreadable rules changed
before any save was read (see Results). Every program reads it through `declaration.py`, which refuses a declaration
with other top-level keys. It is JSON because the trainer's environment has no YAML reader.

Values marked *StableMimic* are those of StableMimic (arXiv 2608.02385v1, Section IV-A). Every rollout also follows
that section's evaluation in deterministic actions at 50 Hz with randomisation and observation noise off, and the placed
starts and twins follow it in 100 trials that are the same for every policy. The recovery options are those of
`configs/recovery.args`, which gives the source of each. The alignment in the body-position error E is BeyondMimic's
(Liao et al. 2025, arXiv:2508.08241v4, Supplementary Text S1, "Anchor"). The rest is this study's choice: the scene's
rows and draws, the fall rule's use for the command, the get-up and rejoin rules, the twin, C and E, the margins and the
outcome order.

## Declaration

### Trainings and saves

| | |
| --- | --- |
| Conditions | control (`configs/absolute.args`) and recovery (`configs/recovery.args`: the control plus the seven recovery options) |
| Seeds | 0 and 1. Each training initialises its networks from its seed, so the two conditions of a seed start from equal weights |
| Length | 3,000 updates with a numbered checkpoint every 250 updates, and no wall-time limit (`--hours` unset) |
| Execution | the trainer's defaults: a compiled window with CUDA graphs (`--execution compile-graph`) and TF32 network matrix products (`--matmul-precision nets_tf32`) |
| Card | chosen at launch; the two trainings of a seed share the card model, source revision, image and engine, as `config.json` records them |
| Saves | `actor_ema` of the numbered checkpoint `ckpt/it_NNNNNN.pkl` at 1,500 and 3,000 updates, rolled out with deterministic actions. A training gives two saves and the pair eight |

Each save is read on its own; nothing is pooled across saves or seeds. The unit of repetition is the seed, two per
condition. The two saves of one training are not repetitions.

### Scene

`scene.py` writes the scene files of `engine_rollouts` on the 40-clip library of the trainings (`--clips all`).

- **Placed lying starts.** 100 trials, the same at every save.
  - *Body rows* are evenly spaced over the start rows of `configs/recovery.args`.
  - *Command rows* are evenly spaced over the rows outside its command-excluded clips whose next 1,000 rows are upright
    and lie before their clip's last row. A 20 s rollout therefore meets neither a clip end nor a low command.
  - *Evenly spaced* means the rounded points of a float64 linspace over the row indices.
  - *Placement.* The body is placed as a recovery start of training is placed, from unit uniforms in [-1, 1). One torch
    CPU generator with seed 7 draws them in this order: position [100, 3], rotation [100, 3], velocity [100, 6] and
    joints [100, 29]. The same generator then draws a permutation that pairs the command rows with the body rows, so a
    get-up recording and a command clip are not paired by library order.
- **Twins.** 100 trials at the same command rows, each started at its command row alone.
- **First rows.** One trial at the first row of each of the 40 clips.

Every trial starts through the training reset, which holds the joints within the soft joint range. Every rollout runs on
NablaEngine with domain randomisation and observation noise off ([ROLLOUTS.md](../../ROLLOUTS.md), "Environment and
policy"). Placed starts and twins run 1,000 controls (20 s) under `--termination nonfinite`, so only a non-finite state
ends a trial. First rows run under `--termination recipe` for the longest clip's rows minus one, which `scene.py`
prints. Each clip is read over its own rows minus one.

### Readings

`readings.py` reads one save from its three rollouts and the library. It builds plain arrays from the records and
calls `readings_core.py`, which holds every rule below on those arrays with numpy alone; rollouts of any trainer can be
read by building these arrays from its records. The state after control i is paired with the command's bodies at the
row the command reached at that control, the row the recipe's reward and termination compare it with. The tracked
bodies are the 14 of the record; the pelvis carries the fall rule and the heading frame, and the torso is the anchor of
the body-position error E.

- **Support.** A trial is read from control 0 for at most 20 s (*StableMimic*'s horizon). It ends earlier at a
  numerical failure (a non-finite state or an invalid pelvis orientation), at a control without an available state, or
  at a command row that is neither the previous control's row plus one nor that row held at its clip's last row; each
  of these controls lies outside the support. It also ends at the command's arrival at its clip's last row and at the
  trial's end; these controls lie inside.
- **Fall rule** (*StableMimic*): the pelvis is below 0.50 m or tilted beyond 60 degrees.
  - A command is upright when its pelvis is above 0.50 m and within 60 degrees of upright.
  - A placed start falls at control 0 when the state after control 0 meets the fall rule. Otherwise the trial is
    `placed_start_outside_fall_rule` and counts as not got up.
  - Any other fall counts at a control with an upright command where the body meets the fall rule and the control
    before it has an upright command with the body outside the fall rule, so a twin's fall never counts at control 0;
    after a counted fall, the next counts only once that fall's get-up is confirmed. A body in the fall rule where no
    fall counts is listed, not counted, when its command is upright and every earlier counted fall's get-up is already
    confirmed; otherwise it is neither listed nor counted.
- **Get-up.** The body gets up at the first control after a fall that starts a hold of 0.5 s (26 consecutive controls,
  all within the support) at each of which the body is outside the fall rule, with its pelvis at least 0.8 of that
  control's command pelvis height and within 30 degrees of upright.
- **Rejoin.**
  - The error of a control is the per-control form of *StableMimic*'s body-position error: the mean distance between
    body and command over all 14 tracked bodies, each side relative to its own pelvis and turned into its own pelvis
    yaw frame, so the pelvis enters at a distance of zero. The per-control mean, the unit (metres) and the 14 tracked
    bodies are this study's choice.
  - The excess of this error over the twin's at the same control is averaged over a trailing 1.0 s (50 controls), and
    only over controls at or after the get-up: the first average is at the get-up control plus 49, so the earliest
    rejoin is 0.98 s after the get-up. An average is read only where the excess is defined at all 50 controls.
  - A trial rejoins at the first control of the first run of averages of at most 0.05 m (signed: a negative average
    counts) that lasts 2.0 s (101 consecutive controls) and whose 101st control lies before any later fall's onset and
    where the twin is still usable. Its time to rejoin, like its time to get up, counts from the fall's onset.
  - The twin is usable up to the first of these controls: its first control in the fall rule under an upright command,
    the end of its support, and the first control whose command row differs from the trial's.
  - The rejoin is unavailable when the trial has not rejoined and its twin stops being usable before the trial falls
    again or its support ends, or when the excess is undefined where a hold could lie.

| Quantity of a save | Definition |
| --- | --- |
| R | placed starts that get up, over all 100 (*StableMimic* keeps every trial in the denominator). Trials outside the fall rule at placement and trials with a numerical failure count as not got up |
| J | placed starts that rejoin, over all 100 |
| J over R | rejoined trials over the trials that got up and whose rejoin was readable; unavailable when no such trial exists. The count of unavailable rejoins and rejoined over every trial that got up stand beside it |
| F | twins with a counted fall, over all 100 |
| C | clips of the 40 completed: no termination ends the clip within its rows minus one, and its command advances by one row per control |
| C_getup | whether each of the five hidden get-up clips is completed |
| E | body-position error in metres. The command's bodies are moved under the body's torso by BeyondMimic's alignment: turned about z by the yaw of the body torso's rotation times the inverse of the command torso's (not the difference of the two torsos' yaws) and shifted so that the command's torso lies at the body torso's planar position, at the command torso's height. The alignment is applied to all 14 bodies, the torso included. E is the distance per body averaged over the bodies, over each clip's controls before the control that first terminates it, then over the 40 clips |

Beside these, each save gives every trial's time to get up and to rejoin; every trial's pelvis yaw between body and
command at placement, with its status (the yaw follows the trainer's reset, is wrapped into [-pi, pi) and enters no
reading); the largest contact and constraint-row counts and the trials whose engine capacity was exceeded; and the
world-frame body error of the first rows.

**Exposure.** `exposure.py` gives the tracking window rows of each training at 1,500 and 3,000 updates from
`log.jsonl` ([RECOVERY.md](../../RECOVERY.md), "Records"): `recovery_tracking_window_rows_total` for a recovery
training, the updates times `num_envs` times `horizon` for a control training. Beside them it gives the yaw at the
switches back to the command up to each save (weighted by the switches) and, for each recovery save, the first control
update that reaches its tracking rows. No outcome row reads the matched update.

**First log rows.** The first 100 rows of each recovery training's `log.jsonl` are read by hand, with no automatic stop,
for `recovery_window_row_share_recovery` (far above 0.5 means recovery episodes outlast tracking episodes),
`recovery_stops`, `recovery_switches`, `engine_diagnostics`, and `recovery_tracking_reward_mean` against the control's
`reward_mean` at the same update.

### Classes, margins and outcomes

Each seed's recovery save at 3,000 updates is classed as:

- *near_zero* when R ≤ 5;
- *gets_up* when R ≥ 50 and R ≥ the larger control R at 3,000 plus 20;
- *some* otherwise.

Tracking is *within* against a control save of the same seed when the recovery save at 3,000 meets all three of:

- C ≥ the control's C − max(2, |C0 − C1|);
- E ≤ the control's E + max(0.005 m, |E0 − E1|);
- F ≤ the control's F + 2.

Here C0, C1, E0 and E1 are C and E of the control seeds 0 and 1 at that control save. The other margins are
`rejoins_J_over_R` 0.5, `still_rising` max(|R0 − R1| of the recovery seeds at 3,000, 5) and `control_within` 10.

The outcome is the first of these rows that holds; `pair.json` gives each row's meaning and what it sends forward.

1. **run_stopped**: a training ends before 3,000 updates by an engine capacity overflow. This row
   is decided from the trainings' ends before any save is read.
2. **split_seeds**: one seed is gets_up and the other near_zero.
3. **control_within**: at each seed the control's R at 3,000 is above 5 and within 10 of the recovery R.
4. **precondition_unmet**: no seed is gets_up, and the control completes none of the five hidden get-up clips at 1,500
   or at 3,000 at either seed.
5. **still_rising**: a seed that is not gets_up has R at 3,000 minus R at 1,500 above still_rising.
6. **no_get_up**: both seeds are near_zero.
7. **some_get_up**: no seed is gets_up.
8. **gets_up_without_rejoining**: both seeds are gets_up, and J over R is below 0.5 at either seed.
9. **gets_up_and_tracks**: both seeds are gets_up, J over R is at least 0.5 at both, and tracking is within against the
   control at 3,000 at both seeds.
10. **tracking_cost_at_exposure**: as row 9, but at both seeds tracking is outside against the control at 3,000 and
    within against the control at 1,500.
11. **tracking_worse**: as row 9, but at both seeds tracking is outside against both control saves.
12. **no_call**: any other case.

An unavailable J over R is neither below nor at its margin, so a row that needs its value at that seed does not hold.

A training ends by its 3,000 updates, by a capacity overflow (a `FAILED.json` whose invalid counters include a contact
or constraint-row overflow, whatever other counters it names), or otherwise. The trainer ends a run
on any non-zero non-finite counter; such a run ends otherwise.

**Unreadable.** No outcome is given, and the reasons are written instead, when any of these holds:

- a declared save has no reading, or its E is unavailable because a clip has no body-position error;
- a training's `config.json` names another seed, other updates or another checkpoint interval than declared, a
  wall-time limit, or recovery options that do not fit its condition;
- the two trainings of a seed have `config.json` files that differ outside the recovery options, `out`, `config` and
  the location of the compiled engine library (`engine.path`, `engine.artifact`). This covers the card, the source
  revision, the image, the engine's identity (`engine.key`, `engine.sources_sha256`, `engine.consts_sha256`) and
  capacities, the torch version and the library inputs;
- a training ended otherwise.

`readings.py` refuses a rollout record that is incomplete; that belongs to another scene, termination, control count,
weights or checkpoint; whose command or body rows are not its scene file's; or that uses another library. That save
then has no reading.

## Commands, in order

Run from the repository root of one committed revision, in the provisioned trainer environment. `RUNS` and `STUDY` are
output roots that do not exist yet, and every program writes to an output directory that must not exist. The library
variables `LAFAN1_G1_DIR`, `MOTION_CACHE_DIR` and `MENAGERIE_DIR` stay the same for every step; `scene.py`,
`engine_rollouts` and `readings.py` compare them with each other.

1. **The four trainings**, one card each. The rollouts read the numbered checkpoints, so no export is needed.

   ```bash
   for seed in 0 1; do
     python -m nablamimic.torch_train --config configs/absolute.args --seed $seed --iters 3000 --ckpt-every 250 \
         --out $RUNS/control_s$seed
     python -m nablamimic.torch_train --config configs/recovery.args --seed $seed --iters 3000 --ckpt-every 250 \
         --out $RUNS/recovery_s$seed
   done
   ```

2. **The scene.** The program prints `first_row_controls`, the control count of the first-row rollouts.

   ```bash
   python studies/recovery/scene.py --pair studies/recovery/pair.json --out $STUDY/scene
   ```

3. **The rollouts**, three per save, one card each.

   ```bash
   FIRST_ROW_CONTROLS=$(python -c "import json; print(json.load(open('$STUDY/scene/scene.json'))['first_row_controls'])")
   for run in control_s0 recovery_s0 control_s1 recovery_s1; do
     for iter in 1500 3000; do
       python -m nablamimic.engine_rollouts --run $RUNS/$run --iter $iter --scene $STUDY/scene/placed.json \
           --termination nonfinite --controls 1000 --out $STUDY/rollouts/$run-$iter-placed
       python -m nablamimic.engine_rollouts --run $RUNS/$run --iter $iter --scene $STUDY/scene/twins.json \
           --termination nonfinite --controls 1000 --out $STUDY/rollouts/$run-$iter-twins
       python -m nablamimic.engine_rollouts --run $RUNS/$run --iter $iter --scene $STUDY/scene/first_rows.json \
           --termination recipe --controls $FIRST_ROW_CONTROLS --out $STUDY/rollouts/$run-$iter-first-rows
     done
   done
   ```

4. **The readings**, on the CPU.

   ```bash
   for save in {control,recovery}_s{0,1}-{1500,3000}; do
     python studies/recovery/readings.py --pair studies/recovery/pair.json --scene $STUDY/scene \
         --placed $STUDY/rollouts/$save-placed --twins $STUDY/rollouts/$save-twins \
         --first-rows $STUDY/rollouts/$save-first-rows --out $STUDY/readings/$save
   done
   ```

5. **The exposure.**

   ```bash
   TRAININGS="--training control:0=$RUNS/control_s0 --training recovery:0=$RUNS/recovery_s0
              --training control:1=$RUNS/control_s1 --training recovery:1=$RUNS/recovery_s1"
   python studies/recovery/exposure.py --pair studies/recovery/pair.json $TRAININGS --out $STUDY/exposure
   ```

6. **The outcome.**

   ```bash
   python studies/recovery/outcome.py --pair studies/recovery/pair.json $TRAININGS \
       $(for save in {control,recovery}_s{0,1}-{1500,3000}; do echo --save $STUDY/readings/$save; done) \
       --out $STUDY/outcome
   ```

The tests, `tests/test_recovery_scene.py`, `tests/test_recovery_readings.py` and `tests/test_recovery_outcome.py`, run
on the CPU on generated libraries, records and logs.

`groups.py` reads clip groups from the readings of saves: the tracking error and completion over the 34 commanded
clips and over the six command-excluded clips, and trial ends per reference get-up window; it also gives the comparison
rules of the mixture-of-experts (MoE) actor (RECOVERY.md) and of twice the training length. Its docstring defines each.
On this study's saves at 3,000 updates it gives a tracking error over the commanded clips of 0.0268 / 0.0272 m
(control, seed 0 / seed 1) and 0.0362 / 0.0357 m (recovery), all six excluded clips completed, and 0 ends in 92 (hidden
clips), 19 (fallAndGetUp1_subject4) and 43 / 44 (commanded clips) entered get-up windows of the recovery saves.
`tests/test_recovery_groups.py` covers it.

## What the study does not show

- **Small differences.** It cannot carry small differences, or any statement beyond its two seeds.
- **A validation.** It is not a validation of getting up. The placed starts are drawn from the recovery training's own
  start rows, and the five hidden get-up clips are tracking commands in both conditions.
- **Other interference.** It cannot separate interference beyond the lower tracking exposure of recovery training and
  the step budget that tracking and recovery rows share.
- **Pushes, contact and speed.** It covers no pushes or falls during execution, and no contact, since the readings are
  kinematic. It makes no speed comparison.
- **Heading and position.** Rejoining is a posture reading against the twin, not a reading of heading or world
  position.

## Results

**Conditions.** The trainings ran at revision 9245b4e0a477; the scene, rollouts, readings, exposure and outcome ran at
7604830cb368. In the training path the two differ in comments, docstrings and documents, and in `torch_train.py`, where
7604830cb368 builds the same environment through `build_environment`. The trainings ran step 1's command with
`--save-wall-minutes 6001 --no-full-state-at-end` added; 6,001 minutes is longer than any training, so no save fell on a
wall-clock deadline. Every training and rollout ran on one NVIDIA GeForce RTX 4090 with 48 GB, on NablaEngine with 96
contacts and 416 constraint rows per environment; the largest counts in a rollout of the eight saves are 35 contacts and
140 constraint rows. Every training completed its 3,000 updates; no training, rollout or reading failed or was skipped.

Before the trainings, `pair.json` also set a 4 h wall-time limit, counted a training ended by it as stopped, and
required the two trainings of a seed to have equal engine records. The trainings ran without a wall-time limit, and the
engine library's location (`engine.path`, `engine.artifact`) differs by job, so under those rules the pair would have
been unreadable. After the trainings began and before any save was rolled out or read, the limit was removed and the
location exempted. The margins, the classes and the conditions of outcome rows 2 to 12 did not change.

| Save | Get up of 100 (R) | Rejoin of 100 (J) | Rejoined over got up (readable) | Twins that fall (F) | Clips completed of 40 (C) | Body-position error E (m) |
| --- | --- | --- | --- | --- | --- | --- |
| control, seed 0, 1,500 | 23 | 22 | 22 / 23 | 0 | 39 | 0.0344 |
| control, seed 0, 3,000 | 31 | 30 | 30 / 31 | 0 | 40 | 0.0286 |
| control, seed 1, 1,500 | 23 | 23 | 23 / 23 | 0 | 37 | 0.0363 |
| control, seed 1, 3,000 | 32 | 31 | 31 / 32 | 0 | 40 | 0.0291 |
| recovery, seed 0, 1,500 | 99 | 98 | 98 / 98 | 1 | 38 | 0.0541 |
| recovery, seed 0, 3,000 | 99 | 98 | 98 / 99 | 0 | 39 | 0.0387 |
| recovery, seed 1, 1,500 | 99 | 98 | 98 / 98 | 2 | 38 | 0.0522 |
| recovery, seed 1, 3,000 | 99 | 99 | 99 / 99 | 0 | 40 | 0.0382 |

Placed start 99 (the last; trials are numbered from 0) is outside the fall rule at placement at every save and counts
as not got up. At each recovery save of 1,500 updates one rejoin is unavailable because its twin fell. Every save at
3,000 updates completes all five hidden get-up clips; at 1,500 the control of seed 0 misses fallAndGetUp1_subject1, and
the recovery saves miss fallAndGetUp1_subject1 (seed 0) and fallAndGetUp3_subject1 (seed 1). No result of the reading
by hand of the first log rows is given here. Differences below are taken before rounding.

**Outcome: `tracking_cost_at_exposure`** (row 10; rows 1 to 9 do not hold). Both seeds are gets_up (R 99 against 50
and 52), and J over R is 98 / 99 (seed 0) and 99 / 99 (seed 1). Against both control saves of its seed, the recovery
save at 3,000 is within on C and F, so E decides:

- seed 0: E is 0.0101 m above the control at 3,000, outside the 0.005 m margin by 0.0051 m, and 0.0043 m above the
  control at 1,500, within by 0.0007 m;
- seed 1: 0.0091 m above the control at 3,000, outside by 0.0041 m, and 0.0020 m above the control at 1,500, within by
  0.0030 m.

E reads each clip over its controls before the control that first terminates it, so where the completed clips differ the
clips are read over different spans. At seed 0 the recovery save completes 39 (all but jumps1_subject2), the control 40
at 3,000 and 39 at 1,500 (all but fallAndGetUp1_subject1); at seed 1 the recovery save completes 40, the control 40 at
3,000 and 37 at 1,500.

The control at 1,500 updates, the save the recovery policy is within against, has fewer tracking window rows than the
recovery save: 393,216,000, against 525,203,062 (seed 0) and 522,291,905 (seed 1) at the recovery save of 3,000, which
the control reaches at updates 2,004 (seed 0) and 1,993 (seed 1). The control at 3,000 has 786,432,000. The row
therefore does not show a comparison at equal tracking exposure. `pair.json` reads it as consistent with a cost of
tracking exposure; the comparison also differs by twice the updates and by the place on the learning-rate and
target-change schedules, so it does not isolate exposure.

**Saves at every 250 updates (exploratory).** These saves were rolled out on the same scene files and read by the same
programs at revision 7604830cb368, after the eight declared saves; none of their 120 rollouts and 40 readings failed.
The control at 2,000 updates (524,288,000 tracking window rows) completes 40 clips at E 0.0319 m (seed 0) and 39 at
0.0321 m (seed 1); the recovery save at 3,000 is 0.0068 m (seed 0) and 0.0061 m (seed 1) above it. This comparison is
at about equal tracking exposure, but not at equal updates or schedule place, and its completed clips differ (39
against 40 at seed 0, 40 against 39 at seed 1).

Two criteria were fixed before these saves were read: a control tracks at the first save with C ≥ 38 (a fixed count)
and E ≤ 0.0341 m (the larger control E at 3,000 plus 0.005 m); a recovery policy gets up at the first save with
R ≥ 50, R ≥ 52 (the larger control R at 3,000 plus 20) and J over R ≥ 0.5. Each training is read against its own
condition's criterion; the two criteria are not compared across conditions.

The times below are those of timing trainings: the pair's training commands and seeds run again for the times, from
empty compile caches, each on one NVIDIA GeForce RTX 4090 with 48 GB at a 450 W power limit, four at once on a host with
two 64-core CPUs beside other jobs; their saves are not rolled out or read. The pair's own trainings ran on a card of
the same model under a lower power limit, and their times are not used. The criterion is met at the given updates in
the pair's own training; the seconds are those at which the timing training of the same condition and seed wrote that
checkpoint, counted from the launch of the training command to the checkpoint's file time. The trainer's own total
(below) starts about 20 s later, after the program has loaded the library and built its environment and networks.

| Training | Own criterion first met | R / C / E (m) at 250 | at 500 | at 1,000 | at 2,000 | at 3,000 |
| --- | --- | --- | --- | --- | --- | --- |
| control, seed 0 | tracks at 1,750 updates, 908 s (C 39, E 0.0331 m) | 9 / 21 / 0.0808 | 17 / 32 / 0.0547 | 25 / 37 / 0.0414 | 21 / 40 / 0.0319 | 31 / 40 / 0.0286 |
| control, seed 1 | tracks at 1,750 updates, 904 s (C 38, E 0.0332 m) | 10 / 20 / 0.0720 | 11 / 31 / 0.0561 | 17 / 38 / 0.0401 | 24 / 39 / 0.0321 | 32 / 40 / 0.0291 |
| recovery, seed 0 | gets up at 500 updates, 367 s (R 97, J over R 92 / 93) | 7 / 10 / 0.1321 | 97 / 25 / 0.1093 | 99 / 35 / 0.0729 | 99 / 39 / 0.0464 | 99 / 39 / 0.0387 |
| recovery, seed 1 | gets up at 500 updates, 366 s (R 97, J over R 94 / 96) | 4 / 1 / 0.1359 | 97 / 25 / 0.1060 | 99 / 29 / 0.0726 | 99 / 40 / 0.0445 | 99 / 40 / 0.0382 |

**Training time** of the timing trainings (`terminal.json`: `total_s`, `setup.seconds` and `training_s`):

| Training | Total (s) | Set-up (s) | Training (s) |
| --- | --- | --- | --- |
| control, seed 0 | 1,436.6 | 114.5 | 1,321.3 |
| control, seed 1 | 1,432.5 | 119.1 | 1,312.9 |
| recovery, seed 0 | 1,440.4 | 124.7 | 1,315.2 |
| recovery, seed 1 | 1,482.1 | 121.8 | 1,359.8 |

The totals of the four timing trainings sum to 5,791.6 s.

**What the results do not show.** Beyond "What the study does not show" above (two seeds per condition, placed starts
drawn from the rows recovery training starts from, no pushes):

- No row compares E at equal tracking exposure, and only seed 1's comparison with its control at 3,000 is between
  saves that complete the same clips. The control at 2,000 updates is at about equal exposure but not at equal updates
  or schedule place.
- The saves at every 250 updates and the two criteria are exploratory for the outcome.
- The times hold for one card, the RTX 4090 with 48 GB at 450 W, from empty compile caches, with four timing trainings
  at once on one host, one card each, beside other jobs.
