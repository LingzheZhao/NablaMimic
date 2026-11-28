"""Clip-group readings of saves of recovery trainings: tracking over the 34 commanded clips and the six command-excluded
clips, and trial ends per reference get-up window, from readings.py's save_readings.json; and the comparison rules of
the mixture-of-experts (MoE) actor (RECOVERY.md, "Mixture-of-experts (MoE) actor") and of twice the training length.
The output keys of the clip groups are those of the BlinkMimic 2 fork's studies/recovery_pair/groups.py
(https://github.com/LingzheZhao/blinkmimic2, branch recovery-clip-group-readings), so that the two trainers' readings
can be set side by side.

  python studies/recovery/groups.py --scene SCENE --save CONDITION:SEED=READINGS [...] --out OUT

SCENE is the output of scene.py (scene.json gives the clips with their first and last rows and the recovery settings
with the hidden and command-excluded clips); READINGS is a readings.py output directory (save_readings.json) of the
final save of a training of CONDITION (one of CONDITIONS) at seed 0 or 1. The library, located by LAFAN1_G1_DIR,
MOTION_CACHE_DIR and MENAGERIE_DIR (equal to the scene's), gives the reference rows' pelvis height and tilt. OUT must
not exist; the program writes groups.json and prints a summary.

Definitions, per save, from the first-row rollouts (one trial per clip from its first row, read over the clip's rows
minus one up to its first termination; control k targets the clip's first row + k + 1):

- The **commanded** clips are those outside scene.json's ``command_excluded_clips``; the **excluded** clips are those
  clips (the five hidden clips and fallAndGetUp1_subject4). E_m over a group is the mean of its clips' aligned
  body-position errors, the tracking error (``aligned_body_error_m`` of save_readings.json); ``completed`` counts the
  group's completed clips.
- A reference row is **low** when its pelvis is below 0.50 m or the world z of its pelvis up axis is below 0.5
  (RECOVERY.md). A **low span** is a maximal run of at least 25 low rows inside a clip. A **get-up window** is rows
  [e - 50, e + 50] around a span's last row e, kept inside the clip: in the controls of a first-row trial,
  [max(e - 50 - first - 1, 0), min(e + 50 - first - 1, last - first - 1)].
- A trial **enters** a window unless it ended before the window's first control; it **ends in** the window when its
  end control (the first terminating control) lies inside it. Overlapping windows count separately.
- Groups of the ends: the hidden clips, the excluded clips that are not hidden and the commanded clips with at least
  one window.

Comparison rules, each at seeds 0 and 1, declared before the trainings they read; the tracking cost of a condition is
its tracking error over the commanded clips minus the tracking-only condition's at the same seed and training length:

- The MoE recovery lowers the tracking cost when the single-network recovery's cost minus the MoE recovery's is at
  least 0.003 m at both seeds, does not lower it when that difference is below 0.001 m at both, and is undecided
  otherwise. It keeps getting up when its R is at least the single-network recovery's R minus 5 at both. The same rule
  is applied to the MoE recovery with full-width experts (``--actor-moe-expert-hidden 2048 1024 512 256``), a
  condition added after the first readings of the other conditions were seen.
- At twice the training length the single-network recovery's cost is a matter of training length when it is at most
  0.5 of its cost at the declared length at both seeds, is not when it is above 0.8 at both, and is undecided
  otherwise.
A rule whose saves are missing is not given.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

CONDITIONS = ("tracking-only", "single-network-recovery", "moe-recovery", "tracking-only-twice-length",
              "single-network-recovery-twice-length", "single-network-recovery-without-termination-penalty",
              "moe-recovery-full-width-experts")
SEEDS = (0, 1)
LOW_HEIGHT, LOW_UP_Z = 0.50, 0.5
MIN_SPAN_ROWS, HALF_WINDOW_ROWS = 25, 50
LOWERS_M, DOES_NOT_LOWER_M, GETS_UP_MARGIN = 0.003, 0.001, 5
LENGTH_FRACTION, NOT_LENGTH_FRACTION = 0.5, 0.8
END_GROUPS = ("hidden", "excluded_not_hidden", "commanded_with_get_ups")


def low_rows(height, up_z, low_height=LOW_HEIGHT, low_up_z=LOW_UP_Z):
    """Rows whose pelvis is below ``low_height`` or whose up-axis z is below ``low_up_z``."""
    return (np.asarray(height) < low_height) | (np.asarray(up_z) < low_up_z)


def low_spans(low, min_rows=MIN_SPAN_ROWS):
    """(first, last) indices of the maximal runs of True in ``low`` of at least ``min_rows`` entries."""
    low = np.asarray(low, dtype=bool)
    edges = np.diff(np.concatenate(([0], low.astype(np.int8), [0])))
    starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0] - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s + 1 >= min_rows]


def get_up_windows(low_clip, first, last, half=HALF_WINDOW_ROWS, min_rows=MIN_SPAN_ROWS):
    """The get-up windows of one clip of rows ``first``..``last`` (``low_clip`` its low flags): per low span, its first
    and last row and the window's first and last control of a trial started at the clip's first row."""
    out = []
    for s, e in low_spans(low_clip, min_rows):
        span_first, span_last = first + s, first + e
        c0 = max(span_last - half - first - 1, 0)
        c1 = min(span_last + half - first - 1, last - first - 1)
        out.append(dict(span_first_row=span_first, span_last_row=span_last, window_controls=[c0, c1]))
    return out


def window_ends(end, windows):
    """(windows entered, windows ended in) by a trial whose first terminating control is ``end`` (None: no end)."""
    entered = ended = 0
    for w in windows:
        c0, c1 = w["window_controls"]
        if end is None or end >= c0:
            entered += 1
            ended += int(end is not None and c0 <= end <= c1)
    return entered, ended


def clip_group(clips, names):
    """E_m (mean of the clips' tracking errors; None if a clip has none) and completion over the clips ``names`` of the
    first-row readings ``clips`` (save_readings.json first_rows.clips)."""
    by = {c["clip"]: c for c in clips}
    errors = [by[n]["aligned_body_error_m"] for n in names]
    e = None if any(x is None for x in errors) else float(np.mean(errors))
    return dict(clips=len(names), completed=int(sum(bool(by[n]["completed"]) for n in names)), E_m=e)


def read_save(scene, low, readings):
    """The clip-group readings of one save. ``scene`` is scene.json; ``low`` the low flag of every library row;
    ``readings`` save_readings.json."""
    clips = scene["clips"]
    names = [c["clip"] for c in clips]
    excluded = list(scene["recovery_settings"]["command_excluded_clips"])
    hidden = list(scene["recovery_settings"]["hidden_clips"])
    if not set(hidden) <= set(excluded):
        raise ValueError("the hidden clips must be command-excluded clips")
    commanded = [n for n in names if n not in excluded]
    rc = readings["first_rows"]["clips"]
    if [c["clip"] for c in rc] != names:
        raise ValueError("save_readings.json's first-row clips are not scene.json's")
    windows = {c["clip"]: get_up_windows(low[c["first_row"]:c["last_row"] + 1], c["first_row"], c["last_row"])
               for c in clips}
    group_of = {n: ("hidden" if n in hidden else "excluded_not_hidden" if n in excluded
                    else "commanded_with_get_ups" if windows[n] else None) for n in names}
    ends = {g: dict(ended_in_window=0, windows_entered=0) for g in END_GROUPS}
    trials = []
    for c in rc:
        end = c["first_termination"]
        entered, ended = window_ends(end, windows[c["clip"]])
        g = group_of[c["clip"]]
        if g is not None:
            ends[g]["windows_entered"] += entered
            ends[g]["ended_in_window"] += ended
        trials.append(dict(clip=c["clip"], group=g, end_control=end, windows=len(windows[c["clip"]]),
                           windows_entered=entered, ended_in_window=ended))
    q = readings
    return dict(save=q["save"], R=q["R"]["numerator"], J=q["J"]["numerator"], F=q["F"]["numerator"],
                C=q["first_rows"]["C"]["completed"], E_m=q["first_rows"]["E_m"]["value"],
                commanded=clip_group(rc, commanded), excluded=clip_group(rc, excluded),
                excluded_completed_clips=[n for n in excluded if next(x for x in rc if x["clip"] == n)["completed"]],
                commanded_not_completed_clips=[n for n in commanded
                                               if not next(x for x in rc if x["clip"] == n)["completed"]],
                ends_per_window=ends, trials=trials), windows


def comparison_rules(saves):
    """The comparison rules (module docstring) from {(condition, seed): read_save output}; a rule whose saves are
    missing or whose tracking error is unavailable is None."""
    def error(condition, seed):
        save = saves.get((condition, seed))
        return None if save is None else save["commanded"]["E_m"]

    def cost(condition, seed):
        reference = "tracking-only-twice-length" if condition.endswith("twice-length") else "tracking-only"
        a, c = error(condition, seed), error(reference, seed)
        return None if a is None or c is None else a - c
    costs = {condition: {str(seed): cost(condition, seed) for seed in SEEDS}
             for condition in CONDITIONS if not condition.startswith("tracking-only")}
    out = dict(tracking_cost_m=costs)
    single = costs["single-network-recovery"]
    for condition in ("moe-recovery", "moe-recovery-full-width-experts"):
        moe = costs[condition]
        key = condition.replace("-", "_") + "_lowers_tracking_cost"
        differences = [None if single[str(s)] is None or moe[str(s)] is None else single[str(s)] - moe[str(s)]
                       for s in SEEDS]
        if None in differences:
            out[key] = None
            continue
        result = ("lowers" if all(d >= LOWERS_M for d in differences) else
                  "does not lower" if all(d < DOES_NOT_LOWER_M for d in differences) else "undecided")
        getting_up = [saves[(condition, s)]["R"] >= saves[("single-network-recovery", s)]["R"] - GETS_UP_MARGIN
                      for s in SEEDS]
        out[key] = dict(single_network_cost_minus_moe_cost_m=differences, result=result,
                        keeps_getting_up=all(getting_up), keeps_getting_up_by_seed=getting_up)
    longer = costs["single-network-recovery-twice-length"]
    pairs = [None if longer[str(s)] is None or single[str(s)] is None else (longer[str(s)], single[str(s)])
             for s in SEEDS]
    if None in pairs:
        out["tracking_cost_at_twice_the_training_length"] = None
    else:
        result = ("a matter of training length" if all(a <= LENGTH_FRACTION * b for a, b in pairs) else
                  "not a matter of training length" if all(a > NOT_LENGTH_FRACTION * b for a, b in pairs)
                  else "undecided")
        out["tracking_cost_at_twice_the_training_length"] = dict(
            cost_twice_length_over_cost=[a / b if b else None for a, b in pairs], result=result)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scene", type=Path, required=True, help="output directory of scene.py")
    parser.add_argument("--save", action="append", required=True, metavar="CONDITION:SEED=READINGS",
                        help="readings.py output of the final save of a training")
    parser.add_argument("--out", type=Path, required=True, help="output directory; it must not exist")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise ValueError(f"{args.out} exists")
    scene = json.loads((args.scene/"scene.json").read_text())
    from nablamimic.engine_rollouts import LIBRARY_INPUTS
    inputs = {key: os.environ.get(key) for key in LIBRARY_INPUTS}
    if inputs != scene["library_inputs"]:
        raise ValueError(f"the library inputs {inputs} are not the scene's {scene['library_inputs']}")
    import torch
    from nablamimic.env import BM_BODIES
    from nablamimic.motion import all_clip_names, load_library
    from nablamimic.recovery import pelvis_up_z
    library = load_library(all_clip_names(), bodies=BM_BODIES)
    clips = scene["clips"]
    if (list(library.names) != [c["clip"] for c in clips]
            or [int(row) for row in library.starts] != [c["first_row"] for c in clips]):
        raise ValueError("the library's clips are not the scene's")
    qpos = np.asarray(library.qpos, np.float64)
    low = low_rows(qpos[:, 2], pelvis_up_z(torch.as_tensor(qpos[:, 3:7])).numpy())
    saves, out, windows = {}, dict(definitions=__doc__.split("Definitions")[1].strip(),
                                   scene=str(args.scene.resolve()), saves={}), None
    for item in args.save:
        name, directory = item.split("=", 1)
        condition, seed = name.rsplit(":", 1)
        key = condition, int(seed)
        if condition not in CONDITIONS or key[1] not in SEEDS or key in saves:
            raise ValueError(f"--save {item}: a condition of {CONDITIONS} at seed 0 or 1, each once")
        reading = json.loads((Path(directory)/"save_readings.json").read_text())
        saves[key], windows = read_save(scene, low, reading)
        out["saves"][name] = dict(readings=str(Path(directory).resolve()), **saves[key])
    out["windows"] = {n: w for n, w in windows.items() if w}
    out["comparison_rules"] = comparison_rules(saves)
    args.out.mkdir(parents=True)
    with (args.out/"groups.json").open("x") as handle:
        handle.write(json.dumps(out, indent=1, allow_nan=False) + "\n")
    for name, s in out["saves"].items():
        print(json.dumps(dict(save=name, R=s["R"], J=s["J"], C=s["C"], E_m=s["E_m"], commanded=s["commanded"],
                              excluded=s["excluded"], ends=s["ends_per_window"])))
    print(json.dumps(out["comparison_rules"]))


if __name__ == "__main__":
    main()
