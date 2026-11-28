"""The mixture-of-experts (MoE) actor (torch_train --actor-moe, RECOVERY.md "Mixture-of-experts (MoE) actor"), its
mixing network (StableMimic's "gate") and mixing losses, on small networks and the synthetic get-up library of
test_recovery.py; no assets, simulator, GPU or stored outputs.

The trainer's wiring (the views of the window's outputs the captured regression reads, the log row, compiled execution,
CUDA-graph capture and the memory of a full-size run) needs CUDA and is left to a smoke training."""

import importlib.util
import json
import math
import pickle
import sys
import tempfile
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
import unittest

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch backend is not installed")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_engine_rollouts as rollout_tests  # noqa: E402
from test_recovery import (BASE_COMPACT_KEYS, BASE_OUTPUT_KEYS, BASE_STATE_KEYS, CONFIGS, GET_UP_LAST,  # noqa: E402
                           RECOVERY_KEYS, WALK, HeldBody, kinematics, pose, recovery_start, reference, settings, step)
from nablamimic import engine_rollouts as rollouts  # noqa: E402
from nablamimic import torch_nets as nets  # noqa: E402
from nablamimic.params import read_params  # noqa: E402
from nablamimic.recovery import BLEND, RECOVERY, TRACKING, mixing_target  # noqa: E402
from nablamimic.torch_env import MIXING_TARGET_KEYS, TorchTrackingEnv, select_reset  # noqa: E402
from nablamimic.torch_train import (ResetSampler, TorchTrainer, build_parser, consistency_pairs,  # noqa: E402
                                    moe_metrics,
                                    moe_actor_init, moe_regression_loss, make_control_body, make_window,
                                    validate_args)

RECOVERY_OUTPUT_KEYS = {"regime", "switched", "stop", "switch_yaw", "clip_end", "limit"}
GOAL_DIM, HIST_DIM, NU = 686, 930, 29


def mlp(generator, sizes, scale=0.1):
    return [(scale*torch.randn(a, b, generator=generator), scale*torch.randn(b, generator=generator))
            for a, b in zip(sizes, sizes[1:])]


def moe_test_actor(seed=0, latent=2, hidden=(5,), mixing_hidden=(3,)):
    """A small MoE actor at the trainer's input widths."""
    generator = torch.Generator().manual_seed(seed)
    width = latent+HIST_DIM+6
    return dict(enc=mlp(generator, [GOAL_DIM-6, 4, latent]),
                dec=dict(tracking=mlp(generator, [width, *hidden, NU]), recovery=mlp(generator, [width, *hidden, NU]),
                         mixing=mlp(generator, [HIST_DIM, *mixing_hidden, 2])),
                anchor_dec=torch.zeros(6))


def single_actor(seed=0, latent=2):
    generator = torch.Generator().manual_seed(seed)
    return dict(enc=mlp(generator, [GOAL_DIM-6, 4, latent]), dec=mlp(generator, [latent+HIST_DIM+6, 5, NU]),
                anchor_dec=torch.zeros(6))


def inputs(count, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(count, HIST_DIM, generator=generator), torch.randn(count, GOAL_DIM, generator=generator)


def by_hand(actor, history, goal):
    """The MoE actor's action, the experts' actions and the mixing network's recovery weight written out."""
    latent = torch.tanh(nets.mlp_apply(actor["enc"], goal[:, :-6]))
    x = torch.cat((latent, history, goal[:, -6:]), -1)
    tracking, recovering = nets.mlp_apply(actor["dec"]["tracking"], x), nets.mlp_apply(actor["dec"]["recovery"], x)
    logits = nets.mlp_apply(actor["dec"]["mixing"], history)
    w = torch.exp(logits)/torch.exp(logits).sum(-1, keepdim=True)
    return w[:, :1]*tracking+w[:, 1:]*recovering, tracking, recovering, w[:, 1]


def moe_environment(script=None, noise=False, ratio=nets.MOE_HOLD_HEIGHT_RATIO, **changes):
    return TorchTrackingEnv.from_reference(reference(noise=noise), device="cpu", step_fn=HeldBody(script),
                                           kinematics_fn=kinematics, recovery=settings(**changes),
                                           tracking_target_height_ratio=ratio)


def moe_following(start_row):
    """An environment of the MoE actor and a recovery start whose body follows the hidden rows exactly
    (test_recovery.following)."""
    holder = {}

    def script(call):
        return pose(holder["env"], [min(start_row+call+1, GET_UP_LAST)])
    env = holder["env"] = moe_environment(script)
    return env, recovery_start(env, [start_row], [40])


def window_runner(env, actor, horizon):
    """make_window with ``actor`` and a zero critic (test_recovery.window_runner)."""
    critic = [(torch.zeros(env.critic_dim, 1), torch.zeros(1))]
    normalizer = (torch.zeros(env.critic_dim), torch.ones(env.critic_dim))

    def encode(parameters, frame, reset_frame):
        def sequence(f):
            frames = torch.minimum(f[None]+torch.arange(horizon)[:, None], env.ref_last[f][None])
            return nets.actor_encode(parameters, env.goal_ref(frames.flatten())).reshape(horizon, f.shape[0], -1)
        return sequence(frame), sequence(reset_frame)
    window = make_window(env, actor, critic, normalizer, horizon, .99, make_control_body(env, .99, 500, 3, None),
                         encode)

    def run(start, reset):
        n = start["frame"].shape[0]
        action_noise = torch.zeros((horizon, n, env.nu))
        return window(start, reset, action_noise, torch.zeros((2, horizon, n, 93)), torch.zeros((horizon, n, 6)),
                      torch.zeros_like(action_noise, requires_grad=True), torch.zeros(2, requires_grad=True))
    return run


def count(tree):
    return sum(leaf.numel() for leaf in nets.tree_leaves(tree))


class MoEActorTest(unittest.TestCase):
    def test_the_action_is_the_mixing_weighted_sum_of_the_experts(self):
        actor = moe_test_actor()
        history, goal = inputs(6)
        expected, tracking, recovering, weight = by_hand(actor, history, goal)
        torch.testing.assert_close(nets.actor_apply(actor, history, goal), expected)
        parts = nets.moe_actor_parts(actor, history, goal)
        torch.testing.assert_close(parts[0], tracking)
        torch.testing.assert_close(parts[1], recovering)
        torch.testing.assert_close(nets.mix_experts(*parts)[1], weight)
        self.assertTrue(nets.is_moe(actor) and not nets.is_moe(single_actor()))
        with self.assertRaisesRegex(ValueError, "anchor"):
            nets.actor_apply({key: value for key, value in actor.items() if key != "anchor_dec"}, history,
                             goal[:, :-6])

    def test_the_mixing_network_reads_the_history_alone(self):
        actor = moe_test_actor()
        history, goal = inputs(6)
        other_goal = goal+torch.randn(goal.shape, generator=torch.Generator().manual_seed(9))
        weight = nets.mix_experts(*nets.moe_actor_parts(actor, history, goal))[1]
        # Another goal, its future rows and its anchor orientation alike, moves the action but not the mixing network.
        self.assertTrue(torch.equal(nets.mix_experts(*nets.moe_actor_parts(actor, history, other_goal))[1], weight))
        self.assertFalse(torch.allclose(nets.actor_apply(actor, history, other_goal),
                                        nets.actor_apply(actor, history, goal)))
        goal = goal.clone().requires_grad_(True)
        history = history.clone().requires_grad_(True)
        mixing_weight = nets.mix_experts(*nets.moe_actor_parts(actor, history, goal))[1].sum()
        on_history, on_goal = torch.autograd.grad(mixing_weight, (history, goal), allow_unused=True)
        self.assertTrue(on_goal is None or not on_goal.any())
        self.assertTrue(bool(on_history.abs().sum() > 0))

    def test_parameter_counts_at_the_trainer_widths(self):
        """The real widths: goal 686 (680 to the encoder), history 930, anchor 6, latent 32, 29 actions. The anchor
        marker is not trained and not counted."""
        generator = torch.Generator().manual_seed(0)
        encoder = mlp(generator, [GOAL_DIM-6, *nets.ACTOR_HIDDEN, nets.ACTOR_LATENT])
        width = nets.ACTOR_LATENT+HIST_DIM+6
        single = dict(enc=encoder, dec=mlp(generator, [width, *nets.ACTOR_HIDDEN, NU]))
        moe_actor = dict(enc=encoder, dec=dict(
            tracking=mlp(generator, [width, *nets.MOE_EXPERT_HIDDEN, NU]),
            recovery=mlp(generator, [width, *nets.MOE_EXPERT_HIDDEN, NU]),
            mixing=mlp(generator, [HIST_DIM, *nets.MOE_MIXING_HIDDEN, 2])))
        self.assertEqual(count(single["enc"]), 4_157_216)
        self.assertEqual(count(single["dec"]), 4_746_269)
        self.assertEqual(count(moe_actor["dec"]["tracking"]), 1_685_021)
        self.assertEqual(count(moe_actor["dec"]["mixing"]), 271_490)
        self.assertEqual((count(single), count(moe_actor)), (8_903_485, 7_798_748))

    def test_full_width_experts_have_the_single_decoder_s_widths(self):
        import jax
        env = SimpleNamespace(goal_dim=GOAL_DIM, hist_dim=HIST_DIM, nu=NU)
        key = jax.random.PRNGKey(3)
        half = nets.tree_from_jax(moe_actor_init(key, env))
        declared = nets.tree_from_jax(moe_actor_init(key, env, nets.MOE_EXPERT_HIDDEN))
        for a, b in zip(nets.tree_leaves(half), nets.tree_leaves(declared)):
            self.assertTrue(torch.equal(a, b))
        full = nets.tree_from_jax(moe_actor_init(key, env, nets.ACTOR_HIDDEN))
        for name in nets.MOE_EXPERTS:
            self.assertEqual([w.shape for w, _ in full["dec"][name]],
                             [(968, 2048), (2048, 1024), (1024, 512), (512, 256), (256, 29)])
            self.assertEqual(count(full["dec"][name]), 4_746_269)
        for a, b in zip(nets.tree_leaves(half["enc"]), nets.tree_leaves(full["enc"])):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(count({key: full[key] for key in ("enc", "dec")}), 13_921_244)
        history, goal = inputs(8)
        self.assertEqual(nets.actor_apply(full, history, goal).shape, (8, NU))

    def test_the_initial_moe_actor_shares_the_single_actor_s_encoder_and_starts_near_equal_weights(self):
        import jax
        from nablamimic import nets as jax_nets
        env = SimpleNamespace(goal_dim=GOAL_DIM, hist_dim=HIST_DIM, nu=NU)
        key = jax.random.PRNGKey(3)
        single = nets.tree_from_jax(jax_nets.actor_init(key, env, anchor_to_decoder=6))
        moe_actor = nets.tree_from_jax(moe_actor_init(key, env))
        self.assertEqual(set(moe_actor), {"enc", "dec", "anchor_dec"})
        self.assertEqual(set(moe_actor["dec"]), set(nets.MOE_EXPERTS) | {"mixing"})
        for a, b in zip(nets.tree_leaves(single["enc"]), nets.tree_leaves(moe_actor["enc"])):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(count(moe_actor["dec"]), 3_641_532)
        widths = [[w.shape for w, _ in moe_actor["dec"][name]] for name in ("tracking", "recovery", "mixing")]
        self.assertEqual(widths[0], [(968, 1024), (1024, 512), (512, 256), (256, 128), (128, 29)])
        self.assertEqual(widths[1], widths[0])
        self.assertEqual(widths[2], [(930, 256), (256, 128), (128, 2)])
        self.assertFalse(torch.equal(moe_actor["dec"]["tracking"][0][0], moe_actor["dec"]["recovery"][0][0]))
        history, goal = inputs(64)
        weight = nets.mix_experts(*nets.moe_actor_parts(moe_actor, history, goal))[1]
        self.assertLess(float((weight-0.5).abs().max()), 0.05)


class MixingTargetTest(unittest.TestCase):
    def test_the_target_follows_the_regime_and_the_blend_and_the_hold(self):
        recovering = torch.tensor([False, True, False, False, False, True, False])
        left = torch.tensor([0, 0, 75, 38, 1, 0, 30], dtype=torch.int32)
        hold = torch.tensor([False, False, False, False, False, True, True])
        target = mixing_target(recovering, left, hold, 75)
        self.assertEqual(target.dtype, torch.float32)
        torch.testing.assert_close(target, torch.tensor([0, 1, 74/75, 37/75, 0, 0, 0], dtype=torch.float32))

    def test_a_recovery_start_with_the_pelvis_at_0_8_of_the_command_s_keeps_the_tracking_target(self):
        env = moe_environment()
        # Lying (0.2 m) and risen (0.55 m) get-up rows against the walk's 0.78 m: below 0.624 m. A walk row as the body
        # row of a recovery start (0.78 m) and an ordinary reset.
        state = env.reset(torch.tensor([WALK+40, WALK+40, WALK+40, WALK+50]),
                          body_frame=torch.tensor([3, 35, WALK+5, WALK+50]))
        self.assertEqual(state["recovering"].tolist(), [True, True, True, False])
        self.assertEqual(state["keeps_tracking_target"].tolist(), [False, False, True, False])
        # The rule reads the placed pelvis: just above 0.8 of the command's height it holds, just below it does not.
        for height, held in ((0.8*0.78+1e-5, True), (0.8*0.78-1e-3, False)):
            with self.subTest(height=height):
                prepared = reference()
                prepared.ref_qpos[35, 2] = height
                env = TorchTrackingEnv.from_reference(prepared, device="cpu", step_fn=HeldBody(),
                                                      kinematics_fn=kinematics, recovery=settings(),
                                                      tracking_target_height_ratio=0.8)
                start = env.reset(torch.tensor([WALK+40]), body_frame=torch.tensor([35]))
                expected = bool(start["qpos"][0, 2] >= 0.8*env.ref_qpos[WALK+40, 2])
                self.assertEqual(expected, held)
                self.assertEqual(start["keeps_tracking_target"].tolist(), [held])

    def test_a_window_s_targets_run_through_recovery_the_blend_and_tracking(self):
        env, state = moe_following(30)
        records = window_runner(env, moe_test_actor(), 90)(state, env.reset(torch.tensor([WALK+9])))[3]
        self.assertFalse(records["done"].any())
        self.assertEqual(records["regime"][:, 0].tolist(), [RECOVERY]*9+[BLEND]*75+[TRACKING]*6)
        expected = [1.0]*9+[(left-1)/75 for left in range(75, 0, -1)]+[0.0]*6
        torch.testing.assert_close(records["mixing_target"][:, 0], torch.tensor(expected), rtol=0, atol=1e-7)
        self.assertEqual(records["mixing_weight_recovery_expert"].shape, (90, 1))
        weights = records["mixing_weight_recovery_expert"]
        self.assertTrue(bool(((weights > 0) & (weights < 1)).all()))

    def test_a_held_episode_keeps_the_tracking_target_while_it_recovers(self):
        env = moe_environment()
        state = env.reset(torch.tensor([WALK+40, WALK+40]), body_frame=torch.tensor([WALK+5, 3]))
        records = window_runner(env, moe_test_actor(), 4)(state, state)[3]
        self.assertTrue(bool((records["regime"] == RECOVERY).all()))
        self.assertEqual(records["mixing_target"][:, 0].tolist(), [0.0]*4)
        self.assertEqual(records["mixing_target"][:, 1].tolist(), [1.0]*4)

    def test_the_hold_flag_rides_through_compact_restore_selection_and_steps(self):
        env = moe_environment()
        state = env.reset(torch.tensor([WALK+40, WALK+41]), body_frame=torch.tensor([WALK+5, 3]))
        self.assertEqual(tuple(env.compact(state)), BASE_COMPACT_KEYS+RECOVERY_KEYS+MIXING_TARGET_KEYS)
        restored = env.restore({key: value.clone() for key, value in env.compact(state).items()})
        self.assertEqual(tuple(restored), BASE_STATE_KEYS+RECOVERY_KEYS+MIXING_TARGET_KEYS)
        self.assertEqual(restored["keeps_tracking_target"].tolist(), [True, False])
        self.assertEqual(step(env, restored)["keeps_tracking_target"].tolist(), [True, False])
        other = env.reset(torch.tensor([WALK+7]*2))
        chosen = select_reset(torch.tensor([True, False]), other, restored)
        self.assertEqual(chosen["keeps_tracking_target"].tolist(), [False, False])
        self.assertEqual(chosen["keeps_tracking_target"].dtype, torch.bool)
        with self.assertRaisesRegex(ValueError, "recovery setting"):
            TorchTrackingEnv.from_reference(reference(), device="cpu", step_fn=HeldBody(), kinematics_fn=kinematics,
                                            tracking_target_height_ratio=0.8)


class OffPathTest(unittest.TestCase):
    def test_without_the_option_the_keys_draws_and_outputs_are_the_recovery_setting_s(self):
        plain, moe_actor = (TorchTrackingEnv.from_reference(reference(noise=True), device="cpu", step_fn=HeldBody(),
                                                        kinematics_fn=kinematics, recovery=settings(),
                                                        tracking_target_height_ratio=ratio) for ratio in (None, 0.8))
        self.assertIsNone(plain.tracking_target_height_ratio)
        self.assertEqual(plain.compact_keys, BASE_COMPACT_KEYS+RECOVERY_KEYS)
        self.assertEqual(plain.state_keys, BASE_STATE_KEYS+RECOVERY_KEYS)
        states, rng = [], []
        for env in (plain, moe_actor):
            sampler = ResetSampler(env, 500, .99)
            torch.manual_seed(5)
            states.append(sampler.sample(256))
            rng.append(torch.get_rng_state())
        # The hold rule makes no draw, and the states agree on every other key.
        self.assertTrue(torch.equal(rng[0], rng[1]))
        self.assertEqual(tuple(states[0]), BASE_STATE_KEYS+RECOVERY_KEYS)
        for key in states[0]:
            self.assertTrue(torch.equal(states[0][key], states[1][key]), key)
        records = window_runner(plain, single_actor(), 3)(states[0], states[0])[3]
        self.assertEqual(set(records), BASE_OUTPUT_KEYS | RECOVERY_OUTPUT_KEYS)

    def test_the_option_defaults_off_and_is_refused_without_the_recovery_options(self):
        def parsed(name, *extra):
            args = build_parser().parse_args(read_params(CONFIGS/name)+["--out", "unused", *extra])
            return args
        for name in ("absolute.args", "recovery.args"):
            self.assertFalse(parsed(name).actor_moe)
        validate_args(parsed("recovery.args", "--actor-moe"))
        with self.assertRaisesRegex(ValueError, "recovery options"):
            validate_args(parsed("absolute.args", "--actor-moe"))
        with self.assertRaisesRegex(ValueError, "initial-checkpoint"):
            validate_args(Namespace(**{**vars(parsed("recovery.args", "--actor-moe")),
                                       "initial_checkpoint": Path("x.pkl")}))

    def test_the_expert_widths_default_to_half_the_decoder_s_and_need_the_moe_actor(self):
        def parsed(*extra):
            return build_parser().parse_args(read_params(CONFIGS/"recovery.args")+["--out", "unused", *extra])
        self.assertEqual(parsed().actor_moe_expert_hidden, [1024, 512, 256, 128])
        self.assertEqual(tuple(parsed().actor_moe_expert_hidden), nets.MOE_EXPERT_HIDDEN)
        full = parsed("--actor-moe", "--actor-moe-expert-hidden", "2048", "1024", "512", "256")
        validate_args(full)
        self.assertEqual(full.actor_moe_expert_hidden, list(nets.ACTOR_HIDDEN))
        validate_args(parsed("--actor-moe-expert-hidden", "1024", "512", "256", "128"))
        with self.assertRaisesRegex(ValueError, "refused without it"):
            validate_args(parsed("--actor-moe-expert-hidden", "2048", "1024", "512", "256"))
        with self.assertRaisesRegex(ValueError, "positive widths"):
            validate_args(parsed("--actor-moe", "--actor-moe-expert-hidden", "1024", "0"))


class MixingLossTest(unittest.TestCase):
    def test_the_three_losses_on_hand_built_rows(self):
        logits = torch.tensor([[0.0, 0.0], [math.log(3.0), 0.0], [0.0, math.log(3.0)]])
        next_logits = torch.tensor([[0.0, math.log(3.0)], [0.0, 0.0], [0.0, 0.0]])
        target = torch.tensor([1.0, 0.0, 0.5])
        blend = torch.tensor([False, False, True])
        pairs = torch.tensor([True, True, False])
        tracking = torch.zeros((3, 2))
        recovering = torch.tensor([[1.0, 1.0], [2.0, 0.0], [1.0, 3.0]])
        cross_entropy, consistency, alignment = nets.mixing_losses(tracking, recovering, logits, next_logits, target,
                                                                 pairs, blend)
        # Recovery weights: 1/2, 1/4, 3/4; next 3/4, 1/2. Row 3 is a blend row of weight 4.
        rows = [-math.log(0.5), -math.log(0.75), -(0.5*math.log(0.25)+0.5*math.log(0.75))]
        self.assertAlmostEqual(cross_entropy.item(), (rows[0]+rows[1]+4*rows[2])/6, places=6)
        self.assertAlmostEqual(consistency.item(), ((0.5-0.75)**2+(0.25-0.5)**2)/2, places=6)
        self.assertAlmostEqual(alignment.item(), (1.0+9.0)/2, places=6)
        none = torch.zeros(3, dtype=torch.bool)
        values = nets.mixing_losses(tracking, recovering, logits, next_logits, target, none, none)
        self.assertEqual((values[1].item(), values[2].item()), (0.0, 0.0))
        self.assertAlmostEqual(values[0].item(), sum(rows)/3, places=6)

    def test_consistency_pairs_continue_the_episode_in_the_same_regime(self):
        # Three controls of two environments, flattened as control * 2 + environment.
        regime = torch.tensor([RECOVERY, TRACKING, RECOVERY, TRACKING, BLEND, TRACKING], dtype=torch.int8)
        done = torch.tensor([False, True, False, False, False, False])
        following, pairs = consistency_pairs(torch.arange(6), regime, done, 2)
        self.assertEqual(following.tolist(), [2, 3, 4, 5, 5, 5])
        self.assertEqual(pairs.tolist(), [True, False, False, True, False, False])

    def test_gradients_reach_the_parts_each_loss_reads(self):
        actor = moe_test_actor()
        history, goal = inputs(8)
        next_history = inputs(8, seed=4)[0]
        target = torch.tensor([0., 1., 1., .5, .2, 0., 1., 0.])
        blend = torch.tensor([False, False, False, True, True, False, False, False])
        pairs = torch.tensor([True]*6+[False]*2)
        targets, weights, scale = torch.randn(8, NU), torch.ones(8), torch.full((NU,), 0.3)

        def gradients(term):
            def loss(parameters):
                full = nets.with_actor_parameters(actor, parameters)
                tracking, recovering, logits = nets.moe_actor_parts(full, history, goal)
                next_logits = nets.mixing_logits(full["dec"]["mixing"], next_history)
                losses = nets.mixing_losses(tracking, recovering, logits, next_logits, target, pairs, blend)
                if term == "mse":
                    return nets.weighted_action_mse(nets.mix_experts(tracking, recovering, logits)[0], targets,
                                                    weights, scale)
                return losses[("cross_entropy", "consistency", "alignment").index(term)]
            found = torch.func.grad(loss)(nets.actor_trainable(actor))
            return {part: float(sum(leaf.abs().sum() for leaf in nets.tree_leaves(tree)))
                    for part, tree in (("enc", found["enc"]), *found["dec"].items())}
        for term in ("cross_entropy", "consistency"):
            reached = gradients(term)
            self.assertGreater(reached.pop("mixing"), 0, term)
            self.assertEqual(reached, dict(enc=0.0, tracking=0.0, recovery=0.0), term)
        reached = gradients("alignment")
        self.assertEqual(reached["mixing"], 0.0)
        self.assertTrue(all(reached[part] > 0 for part in ("enc", "tracking", "recovery")))
        self.assertTrue(all(value > 0 for value in gradients("mse").values()))

    def test_the_moe_regression_objective_and_its_compiled_step(self):
        actor = moe_test_actor()
        history, goal = inputs(8)
        next_history = inputs(8, seed=4)[0]
        target = torch.tensor([0., 1., 1., .5, .2, 0., 1., 0.])
        blend = torch.tensor([False, False, False, True, True, False, False, False])
        pairs = torch.tensor([True]*6+[False]*2)
        targets, weights, scale = torch.randn(8, NU), torch.ones(8), torch.full((NU,), 0.3)
        total, terms = moe_regression_loss(actor, history, goal, next_history, targets, weights, scale, target,
                                             pairs, blend)
        action, tracking, recovering, _ = by_hand(actor, history, goal)
        mse = nets.weighted_action_mse(action, targets, weights, scale)
        losses = nets.mixing_losses(tracking, recovering, *(nets.moe_actor_parts(actor, history, goal)[2],
                                  nets.mixing_logits(actor["dec"]["mixing"], next_history)), target, pairs, blend)
        torch.testing.assert_close(terms, torch.stack((mse, *losses)))
        torch.testing.assert_close(total, mse+0.1*losses[0]+0.01*losses[1]+0.01*losses[2])

        def update(parameters, state):
            def loss(values):
                return moe_regression_loss(nets.with_actor_parameters(actor, values), history, goal, next_history,
                                             targets, weights, scale, target, pairs, blend)
            gradients, (value, aux) = torch.func.grad_and_value(loss, has_aux=True)(parameters)
            lr = nets.lr_schedule(state["count"], 6e-4, warmup_steps=100, decay_steps=16000, steps_per_update=8)
            return nets.adam_step(parameters, gradients, state, lr), value, aux
        parameters = nets.actor_trainable(actor)
        state = nets.adam_init(parameters)
        eager = update(parameters, state)
        traced = torch.compile(update, backend="eager", fullgraph=True)(parameters, state)
        torch.testing.assert_close(traced, eager, rtol=0, atol=0)
        compiled = torch.compile(update, backend="inductor", fullgraph=True, dynamic=False,
                                 options={"triton.cudagraphs": False})(parameters, state)
        torch.testing.assert_close(compiled, eager, rtol=2e-5, atol=2e-6)


class MoELogTest(unittest.TestCase):
    def test_the_log_columns_by_regime_and_the_loss_means(self):
        regime = torch.tensor([[TRACKING, RECOVERY, RECOVERY], [TRACKING, BLEND, RECOVERY]], dtype=torch.int8)
        mixing_weight = torch.tensor([[0.1, 0.9, 0.2], [0.3, 0.5, 0.7]])
        target = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.6, 1.0]])
        terms = torch.tensor([[1.0, 0.5, 0.2, 2.0, 0.5, 0.1], [3.0, 0.7, 0.4, 4.0, 1.5, 0.3]])
        metrics = moe_metrics(dict(regime=regime, mixing_weight_recovery_expert=mixing_weight, mixing_target=target),
                              terms)
        self.assertAlmostEqual(metrics["mixing_weight_recovery_expert_tracking"], 0.2)
        self.assertAlmostEqual(metrics["mixing_weight_recovery_expert_recovery"], 0.6)
        self.assertAlmostEqual(metrics["mixing_weight_recovery_expert_blend"], 0.5)
        self.assertAlmostEqual(metrics["mixing_weight_recovery_expert_held"], 0.2)
        self.assertAlmostEqual(metrics["moe_held_row_share"], 1/6)
        self.assertAlmostEqual(metrics["moe_action_mse"], 2.0)
        self.assertAlmostEqual(metrics["mixing_cross_entropy"], 0.6)
        self.assertAlmostEqual(metrics["mixing_consistency"], 0.3)
        self.assertAlmostEqual(metrics["expert_alignment"], 3.0)
        self.assertAlmostEqual(metrics["moe_regression_objective"], 2.0+0.06+0.003+0.03)
        self.assertAlmostEqual(metrics["moe_actor_grad_norm"], 1.0)
        self.assertAlmostEqual(metrics["mixing_network_gradient_norm_before_clip"], 0.2)
        self.assertEqual(metrics["moe_clipped_minibatch_share"], 0.5)
        json.dumps(metrics, allow_nan=False)
        tracking_only = moe_metrics(dict(regime=torch.zeros((2, 3), dtype=torch.int8),
                                         mixing_weight_recovery_expert=mixing_weight,
                                         mixing_target=torch.zeros((2, 3))), terms)
        self.assertEqual([tracking_only[f"mixing_weight_recovery_expert_{name}"]
                          for name in ("recovery", "blend", "held")],
                         [None, None, None])
        json.dumps(tracking_only, allow_nan=False)


class ConsumersTest(unittest.TestCase):
    def test_the_average_of_an_moe_actor_follows_the_recipe_s_rule(self):
        actor = moe_test_actor()
        average, updates = nets.init_actor_ema(actor)
        later = nets.tree_map(lambda value: value+0.25, actor)
        averaged, updates = nets.update_actor_ema(average, later, updates, decay=.999, warmup=True)
        beta = 1/10
        expected = nets.tree_map(lambda old, new: beta*old+(1-beta)*new, actor, later)
        for a, b in zip(nets.tree_leaves(averaged), nets.tree_leaves(expected)):
            torch.testing.assert_close(a, b)
        self.assertEqual(int(updates), 1)
        compiled = torch.compile(nets.update_actor_ema, backend="inductor", fullgraph=True, dynamic=False,
                                 options={"triton.cudagraphs": False})
        for a, b in zip(nets.tree_leaves(compiled(average, later, torch.tensor(0, dtype=torch.int32), .999,
                                                  True)[0]), nets.tree_leaves(expected)):
            torch.testing.assert_close(a, b)

    def test_a_numbered_checkpoint_round_trip_gives_the_same_policy(self):
        actor, average = moe_test_actor(), moe_test_actor(seed=2)
        fake = SimpleNamespace(completed_updates=3, n=2, h=4, actor=actor, critic=[torch.zeros(1)], ema=average,
                               ema_count=torch.tensor(3), cnorm=(torch.zeros(1), torch.ones(1)),
                               sampler=SimpleNamespace(bin_q=torch.ones((2, 1))),
                               args=SimpleNamespace(actor_ema=.999, execution="compile-graph"))
        history, goal = inputs(5)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"ckpt").mkdir()
            with open(TorchTrainer.save(fake, root, 1.5, full=False), "rb") as handle:
                checkpoint = pickle.load(handle)
        for key, original in (("actor", actor), ("actor_ema", average)):
            self.assertIsInstance(checkpoint[key]["dec"]["mixing"][0][0], np.ndarray)
            loaded = nets.tree_from_jax(checkpoint[key])
            self.assertTrue(torch.equal(nets.actor_apply(loaded, history, goal),
                                        nets.actor_apply(original, history, goal)), key)

    def test_rollouts_run_an_moe_actor_as_the_trainer_acts(self):
        actor = moe_test_actor()
        env, _ = rollout_tests.rollout_environment()
        trials = [rollout_tests.walk(10), rollout_tests.walk(40, body_row=rollout_tests.SWAY+5)]
        records = rollouts.rollout(env, actor, rollouts.trial_inputs({"trials": trials}, env, 3), "nonfinite")
        env, _ = rollout_tests.rollout_environment()
        uniforms = {name: torch.zeros((2, size)) for name, size in rollouts.UNIFORMS.items()}
        state = env.reset(torch.tensor([rollout_tests.WALK+10, rollout_tests.WALK+40]), uniforms,
                          body_frame=torch.tensor([rollout_tests.WALK+10, rollout_tests.SWAY+5]))
        for control in range(3):
            history, goal = env.policy_obs(state)
            state = env.step(state, by_hand(actor, history, goal)[0])
            self.assertFalse(bool(records["done"][control].any()))
            np.testing.assert_allclose(records["qpos"][control], state["qpos"].numpy(), rtol=1e-5, atol=1e-6)

    def test_the_exporter_refuses_the_moe_test_actor(self):
        from nablamimic import export_bm_policy as ebp
        actor = nets.tree_map(lambda value: value.numpy(), moe_test_actor())
        for cfg in (dict(actor_moe=True, anchor_to_decoder=True, actor_obs_norm=False),
                    dict(anchor_to_decoder=True, actor_obs_norm=False)):
            with self.subTest(cfg=cfg), self.assertRaisesRegex(ValueError, "mixture-of-experts"):
                ebp.actor_arrays(actor, cfg, NU)


if __name__ == "__main__":
    unittest.main()
