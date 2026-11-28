"""The clip-group reader of recovery trainings (studies/recovery/groups.py) on hand-built rows and first-row readings;
no library or GPU."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("recovery_groups", ROOT/"studies/recovery/groups.py")
GROUPS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GROUPS)


def clip(name, controls, termination=None, error=0.03):
    """A clip of a first-row reading (readings_core.first_row_reading) read over ``controls`` controls."""
    return dict(clip=name, controls=controls, support_controls=controls if termination is None else termination,
                first_termination=termination, available_controls=controls if termination is None else termination + 1,
                rows_advance_by_one=True, completed=termination is None, aligned_body_error_m=error)


class WindowTest(unittest.TestCase):
    def test_low_rows_read_the_pelvis_height_and_tilt(self):
        self.assertEqual(GROUPS.low_rows([0.3, 0.6, 0.6, 0.49], [1.0, 1.0, 0.4, 0.9]).tolist(),
                         [True, False, True, True])

    def test_a_window_surrounds_the_last_row_of_a_low_span_inside_its_clip(self):
        # A clip of rows 100-299 with low rows 110-139 (30 rows), 200-219 (20 rows, too short) and 270-299 (up to its
        # last row).
        low = np.zeros(200, bool)
        low[10:40] = low[100:120] = low[170:200] = True
        windows = GROUPS.get_up_windows(low, 100, 299)
        self.assertEqual(windows, [dict(span_first_row=110, span_last_row=139, window_controls=[0, 88]),
                                   dict(span_first_row=270, span_last_row=299, window_controls=[148, 198])])
        # Exactly 25 low rows make a span; 24 do not.
        low = np.zeros(100, bool)
        low[10:35] = True
        self.assertEqual(len(GROUPS.get_up_windows(low, 0, 99)), 1)
        low[34] = False
        self.assertEqual(GROUPS.get_up_windows(low, 0, 99), [])

    def test_a_trial_enters_the_windows_it_reaches_and_ends_in_the_window_of_its_end(self):
        windows = [dict(window_controls=[10, 60]), dict(window_controls=[50, 99]), dict(window_controls=[120, 170])]
        self.assertEqual(GROUPS.window_ends(None, windows), (3, 0))
        self.assertEqual(GROUPS.window_ends(55, windows), (2, 2))
        self.assertEqual(GROUPS.window_ends(5, windows), (0, 0))


class GroupsTest(unittest.TestCase):
    NAMES = ["getup_h", "getup_x", "walk", "dance", "jump"]

    def scene(self):
        clips = [dict(clip=name, first_row=100*i, last_row=100*i+99) for i, name in enumerate(self.NAMES)]
        return dict(clips=clips, recovery_settings=dict(hidden_clips=["getup_h"],
                                                        command_excluded_clips=["getup_h", "getup_x"]))

    def reading(self, **clips):
        base = {name: clip(name, 99, error=0.01*(i+1)) for i, name in enumerate(self.NAMES)}
        base.update(clips)
        return dict(save=dict(checkpoint="it_003000.pkl"), R=dict(numerator=99), J=dict(numerator=98),
                    F=dict(numerator=1), first_rows=dict(C=dict(completed=38), E_m=dict(value=0.03),
                                                         clips=[base[name] for name in self.NAMES]))

    def test_groups_errors_completion_and_ends_per_window(self):
        # Low spans: getup_h rows 10-39 and 50-79 (two windows), getup_x rows 120-149, jump rows 430-459.
        low = np.zeros(500, bool)
        low[10:40] = low[50:80] = low[120:150] = low[430:460] = True
        reading = self.reading(getup_h=clip("getup_h", 99, termination=55, error=0.01),
                               jump=clip("jump", 99, termination=10, error=0.05))
        result, windows = GROUPS.read_save(self.scene(), low, reading)
        self.assertEqual((result["commanded"]["clips"], result["commanded"]["completed"]), (3, 2))
        self.assertAlmostEqual(result["commanded"]["E_m"], (0.03+0.04+0.05)/3)
        self.assertAlmostEqual(result["excluded"]["E_m"], (0.01+0.02)/2)
        self.assertEqual((result["excluded"]["completed"], result["excluded_completed_clips"]), (1, ["getup_x"]))
        self.assertEqual(result["commanded_not_completed_clips"], ["jump"])
        # getup_h's windows are controls [0, 88] and [28, 98]; it ends at control 55, inside both.
        self.assertEqual(windows["getup_h"][1]["window_controls"], [28, 98])
        ends = result["ends_per_window"]
        self.assertEqual(ends["hidden"], dict(ended_in_window=2, windows_entered=2))
        self.assertEqual(ends["excluded_not_hidden"], dict(ended_in_window=0, windows_entered=1))
        # jump's window starts at control 8; the trial ends at control 10, inside it.
        self.assertEqual(ends["commanded_with_get_ups"], dict(ended_in_window=1, windows_entered=1))
        self.assertEqual([t["group"] for t in result["trials"]],
                         ["hidden", "excluded_not_hidden", None, None, "commanded_with_get_ups"])
        unavailable = self.reading(walk=dict(clip("walk", 99), aligned_body_error_m=None))
        self.assertIsNone(GROUPS.read_save(self.scene(), low, unavailable)[0]["commanded"]["E_m"])
        scene = self.scene()
        scene["recovery_settings"]["hidden_clips"] = ["walk"]
        with self.assertRaisesRegex(ValueError, "hidden"):
            GROUPS.read_save(scene, low, reading)


class ComparisonRulesTest(unittest.TestCase):
    @staticmethod
    def saves(errors, r=None):
        """{(condition, seed): {commanded: {E_m}, R}} from errors by condition and seed and optional R."""
        r = r or {}
        return {(condition, seed): dict(commanded=dict(E_m=values[seed]), R=r.get(condition, (99, 99))[seed])
                for condition, values in errors.items() for seed in (0, 1)}

    def test_the_moe_and_training_length_rules(self):
        base = {"tracking-only": (0.027, 0.027), "single-network-recovery": (0.036, 0.036),
                "tracking-only-twice-length": (0.025, 0.025)}
        for moe, result in (((0.032, 0.0329), "lowers"), ((0.0355, 0.0361), "does not lower"),
                                   ((0.032, 0.0355), "undecided")):
            with self.subTest(moe=moe):
                out = GROUPS.comparison_rules(self.saves({**base, "moe-recovery": moe,
                                                          "single-network-recovery-twice-length": (0.029, 0.029)}))
                self.assertEqual(out["moe_recovery_lowers_tracking_cost"]["result"], result)
        # The single-network recovery's cost is 0.009 m; at twice the length 0.004 (at most half), 0.008 (above 0.8 of
        # it) or one of each.
        for longer, result in (((0.029, 0.0294), "a matter of training length"),
                               ((0.033, 0.0335), "not a matter of training length"), ((0.029, 0.033), "undecided")):
            with self.subTest(longer=longer):
                out = GROUPS.comparison_rules(self.saves({**base, "moe-recovery": (0.03, 0.03),
                                                          "single-network-recovery-twice-length": longer}))
                self.assertEqual(out["tracking_cost_at_twice_the_training_length"]["result"], result)
        out = GROUPS.comparison_rules(self.saves({**base, "moe-recovery": (0.03, 0.03)},
                                                 r={"single-network-recovery": (99, 98),
                                                    "moe-recovery": (94, 92)}))
        rule = out["moe_recovery_lowers_tracking_cost"]
        self.assertEqual((rule["keeps_getting_up"], rule["keeps_getting_up_by_seed"]), (False, [True, False]))
        self.assertIsNone(out["tracking_cost_at_twice_the_training_length"])
        self.assertAlmostEqual(out["tracking_cost_m"]["moe-recovery"]["0"], 0.003)
        self.assertIsNone(GROUPS.comparison_rules(self.saves(base))["moe_recovery_lowers_tracking_cost"])
        out = GROUPS.comparison_rules(self.saves({**base, "moe-recovery": (0.0355, 0.0361),
                                                  "moe-recovery-full-width-experts": (0.032, 0.0329)}))
        self.assertEqual((out["moe_recovery_lowers_tracking_cost"]["result"],
                          out["moe_recovery_full_width_experts_lowers_tracking_cost"]["result"]),
                         ("does not lower", "lowers"))
        self.assertIsNone(out["tracking_cost_at_twice_the_training_length"])


if __name__ == "__main__":
    unittest.main()
