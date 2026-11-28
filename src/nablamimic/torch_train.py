"""Current NablaMimic recipe in Torch, using the same native NablaEngine.

Compilation covers the differentiable control body and functional optimizer
updates. Explicit CUDA graphs capture the complete window/backward, collector,
regression and critic work. No compile/capture error silently selects eager mode.
Random samples are explicit graph inputs and are generated outside captures.
"""
import argparse
import dataclasses
import json
import math
import os
from pathlib import Path
import pickle
import random
import signal
import sys
import time

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np
import torch

from . import recovery
from . import torch_nets as nets
from .torch_env import TorchTrackingEnv, select_reset


def finite_or_null(value):
    """``value`` with every non-finite float, at any depth of dicts, lists and tuples, replaced by None (JSON null).
    The log row passes through it: a diagnostic column that the trainer does not check (for example the share of the
    action cotangent removed by the per-row clip, which is NaN when a row's cotangent norm is infinite) is written as
    null instead of ending the training. The checked quantities stop the trainer in TorchTrainer.update before."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: finite_or_null(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_or_null(item) for item in value]
    return value


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_matmul_precision():
    """Read the actual process-wide backend policy without running device work."""
    return dict(float32_matmul_precision=torch.get_float32_matmul_precision(),
                cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)


def configure_matmul_precision(mode):
    """Set network matmul policy before compilation or CUDA graph capture."""
    if mode not in ('nets_tf32', 'highest'):
        raise ValueError(f'Unsupported matmul precision: {mode}')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = mode == 'nets_tf32'
    torch.backends.cudnn.allow_tf32 = False
    return read_matmul_precision()


def validate_initial_checkpoint(checkpoint, env):
    """Validate the current official JAX numbered checkpoint at update zero.

    This imports only initial actor/critic weights, not a training continuation.
    No alternate metadata layout or historical checkpoint format is accepted.
    """
    required = {'actor', 'critic', 'cnorm', 'st_a', 'st_c', 'st_r', 'bin_q', 'iter', 'wall_s', 'env_steps'}
    optional = {'actor_ema'}
    if not isinstance(checkpoint, dict) or not required <= checkpoint.keys() or checkpoint.keys() - required - optional:
        raise ValueError('Expected the current official action-target checkpoint schema')
    if any(type(checkpoint[key]) is not int or checkpoint[key] != 0 for key in ('iter', 'env_steps')):
        raise ValueError('Initial checkpoint must have iter=0 and env_steps=0')
    if type(checkpoint['wall_s']) not in (int, float) or not math.isfinite(checkpoint['wall_s']) or checkpoint['wall_s'] < 0:
        raise ValueError('Initial checkpoint wall_s must be finite and nonnegative')
    actor = checkpoint['actor']
    if not isinstance(actor, dict) or set(actor) != {'enc', 'dec', 'anchor_dec'} or np.shape(actor['anchor_dec']) != (6,):
        raise ValueError('Initial checkpoint must contain the current anchor-decoder actor')
    for name in ('actor', 'critic', 'cnorm'):
        values = nets.tree_leaves(checkpoint[name])
        if not values or any(np.asarray(value).dtype != np.float32 or not np.isfinite(value).all() for value in values):
            raise ValueError('Initial actor, critic and normalizer must contain finite float32 arrays')
    def check_mlp(parameters, sizes):
        if len(parameters) != len(sizes) - 1 or any(
                len(layer) != 2 or np.shape(layer[0]) != (sizes[i], sizes[i+1]) or
                np.shape(layer[1]) != (sizes[i+1],) for i, layer in enumerate(parameters)):
            raise ValueError('Initial checkpoint network dimensions differ from the current Torch recipe')
    check_mlp(actor['enc'], [env.goal_dim - 6, *nets.ACTOR_HIDDEN, nets.ACTOR_LATENT])
    check_mlp(actor['dec'], [nets.ACTOR_LATENT + env.hist_dim + 6, *nets.ACTOR_HIDDEN, env.nu])
    check_mlp(checkpoint['critic'], [env.critic_dim, *nets.CRITIC_HIDDEN, 1])
    mean, variance = checkpoint['cnorm']
    if np.shape(mean) != (env.critic_dim,) or np.shape(variance) != (env.critic_dim,) or not np.all(mean == 0) or not np.all(variance == 1):
        raise ValueError('Initial checkpoint normalizer is not the official zero-update state')
    if 'actor_ema' in checkpoint:
        if not isinstance(checkpoint['actor_ema'], dict) or set(checkpoint['actor_ema']) != set(actor):
            raise ValueError('Initial actor_ema layout differs from its live actor')
        averaged = nets.tree_leaves(checkpoint['actor_ema'])
        live = nets.tree_leaves(actor)
        if len(averaged) != len(live) or any(not np.array_equal(a, b) for a, b in zip(averaged, live)):
            raise ValueError('Initial official actor_ema must equal its live actor')
    return checkpoint


def clone_tree(tree):
    return nets.tree_map(lambda x: x.detach().clone(), tree)


def as_numpy(tree):
    return nets.tree_map(lambda x: x.detach().cpu().numpy(), tree)


def state_where(done, reset, state):
    return select_reset(done, reset, state)


def make_control_body(env, gamma, max_episode_steps, act_clip, term_penalty, *, enc_hoist=True):
    """One differentiable control step; all objective accumulators stay tensors."""
    def body(actor, critic, cnorm, state, reset, acc, discount, total, reset_age,
             latent, reset_latents, action_noise, proprio_noise, goal_noise, delta, probe):
        history, goal = env.policy_obs(state, goal_noise)
        mixing_weight = None
        if enc_hoist:
            index = torch.clamp_min(reset_age, 0).to(torch.int64)
            reset_z = reset_latents[index, torch.arange(index.shape[0], device=index.device)]
            z = torch.where((reset_age >= 0)[:, None], reset_z, latent)
            if nets.is_moe(actor):
                policy_action, mixing_weight = nets.actor_decode_with_mixing_weight(actor, z, history, goal[:, -6:])
            else:
                policy_action = nets.actor_decode(actor, z, history, goal[:, -6:])
        elif nets.is_moe(actor):
            policy_action, mixing_weight = nets.mix_experts(*nets.moe_actor_parts(actor, history, goal))
        else:
            policy_action = nets.actor_apply(actor, history, goal)
        action = policy_action + action_noise
        if act_clip is not None:
            action = nets.clip_rows_to_median(action, act_clip, probe)
        action = action + delta
        stepped = env.step(state, action, proprio_noise)
        reward, terms = env.reward(stepped, action, state['prev_a'], prev=state)
        if term_penalty is not None:
            weight, height_start, tilt_start = term_penalty
            hazard = env.hazard_features(stepped)
            zero = torch.zeros((), device=reward.device, dtype=reward.dtype)
            penalty = -weight * .02 * (
                (torch.maximum(env.cfg.term_height-hazard[:, 0]-height_start, zero) /
                 (env.cfg.term_height-height_start)) ** 2 +
                (torch.maximum(env.cfg.term_tilt-hazard[:, 2]-tilt_start, zero) /
                 (env.cfg.term_tilt-tilt_start)) ** 2)
            reward = reward + penalty
            terms = {**terms, 'term_pen': penalty}
        terminated = env.terminated(stepped)
        done = terminated | env.clip_ended(stepped) | (stepped['ep'] >= max_episode_steps)
        cobs = env.critic_obs(stepped)
        value = nets.critic_apply(critic, nets.normalize(cnorm, cobs))[:, 0]
        reward = torch.where(torch.isfinite(reward), reward, 0.0)
        value = torch.where(torch.isfinite(value), value, 0.0)
        next_acc = acc + discount * reward
        next_discount = discount * gamma
        total = total + torch.where(done, next_acc + next_discount * value * (~terminated), 0.0)
        next_state = state_where(done, reset, stepped)
        reset_age = torch.where(done, 0, torch.where(reset_age >= 0, reset_age + 1, -1))
        outputs = dict(cobs=cobs.detach(), cobs_pre=env.critic_obs(state).detach(),
                       r=reward.detach(), term=terminated, done=done, v2=value.detach(),
                       frame=stepped['frame'], terms={k: v.detach() for k, v in terms.items()},
                       hist=history.detach().to(torch.bfloat16), goal=goal.detach().to(torch.bfloat16),
                       a_pi=policy_action.detach())
        if env.recovery is not None:
            outputs.update(env.recovery_outputs(state, stepped), clip_end=env.clip_ended(stepped),
                           limit=stepped['ep'] >= max_episode_steps)
        if env.tracking_target_height_ratio is not None:
            # The mixing target of the mixture-of-experts (MoE) actor for this control: the target weight of the
            # recovery expert, which the mixing network (StableMimic's "gate") is trained towards (RECOVERY.md).
            outputs['mixing_target'] = recovery.mixing_target(state['recovering'], state['blend_left'],
                                                              state['keeps_tracking_target'],
                                                              env.recovery.blend_controls)
        if mixing_weight is not None:
            outputs['mixing_weight_recovery_expert'] = mixing_weight.detach()
        return (next_state, torch.where(done, 0.0, next_acc),
                torch.where(done, 1.0, next_discount), total, reset_age), outputs
    return body


def make_window(env, actor, critic, cnorm, horizon, gamma, body, encode):
    """Eager host orchestration around compiled body calls, captured as one graph."""
    def window(start, reset, action_noise, proprio_noise, goal_noise, delta, probe):
        continuous_latents, reset_latents = encode(actor, start['frame'], reset['frame'])
        n = start['frame'].shape[0]
        zero = torch.zeros(n, device=start['qpos'].device)
        carry = (start, zero, torch.ones_like(zero), zero,
                 torch.full((n,), -1, dtype=torch.int32, device=zero.device))
        records = []
        for t in range(horizon):
            carry, row = body(actor, critic, cnorm, carry[0], reset, *carry[1:],
                              continuous_latents[t], reset_latents,
                              action_noise[t], torch.where((carry[4] >= 0)[:, None],
                                  proprio_noise[1, torch.clamp_min(carry[4], 0).to(torch.int64),
                                                torch.arange(n, device=zero.device)],
                                  proprio_noise[0, t]), goal_noise[t], delta[t], probe)
            records.append(row)
        state, acc, discount, total, _ = carry
        last_value = nets.critic_apply(critic, nets.normalize(cnorm, env.critic_obs(state)))[:, 0]
        objective = -(total + acc + discount * torch.where(torch.isfinite(last_value), last_value, 0.0)).mean()
        gradients, clip_statistics = torch.autograd.grad(objective, (delta, probe))
        outputs = nets.tree_map(lambda *rows: torch.stack(rows), *records)
        return objective.detach(), gradients.detach(), clip_statistics.detach()/horizon, outputs
    return window


class ResetSampler:
    """SuperMimic bin mixture, with explicit Torch random streams."""
    def __init__(self, env, max_episode_steps, gamma, uniform_over='bins'):
        self.env = env
        self.bin_index = torch.arange(env.n_frames, device=env.device, dtype=torch.int64) // 50
        self.n_bins = (env.n_frames + 49) // 50
        self.valid = env.valid.to(torch.float32)
        self.bin_count = torch.zeros(self.n_bins, device=env.device).scatter_add_(0, self.bin_index, self.valid)
        nonempty = (self.bin_count > 0).to(torch.float32)
        self.bin_q = torch.stack((torch.ones_like(nonempty), nonempty/nonempty.sum()))
        self.g_max = env.max_reward * (1-gamma**max_episode_steps)/(1-gamma)
        self.uniform_over = uniform_over
        self.probs = self.frame_probabilities()

    def bin_weights(self, stat):
        weights = torch.where(self.bin_count > 0,
                              torch.softmax(torch.where(self.bin_count > 0, -25*stat, -1e9), dim=0), 0.0)
        return weights / weights.sum()

    def frame_probabilities(self):
        def per_frame(weights):
            return torch.where(self.valid > 0, weights[self.bin_index] /
                               torch.clamp_min(self.bin_count[self.bin_index], 1), 0.0)
        if self.uniform_over == 'bins':
            nonempty = (self.bin_count > 0).to(torch.float32)
            uniform = per_frame(nonempty/nonempty.sum())
        else:
            uniform = self.valid/self.valid.sum()
        return .5*uniform + .4*per_frame(self.bin_weights(self.bin_q[0])) + .1*per_frame(self.bin_q[1]/self.bin_q[1].sum())

    def sample(self, count):
        """Resets at bin-sampled rows. With the recovery setting a share of them, drawn after the rows and the reset
        noise (share uniforms, start rows, command rows), place the body at a start row with the same noise and start
        the command at a command row."""
        with torch.no_grad():
            frames = torch.multinomial(self.probs, count, replacement=True).to(torch.int32)
            noise = self.env.sample_reset_noise(count)
            settings, env = self.env.recovery, self.env
            if settings is None:
                return env.reset(frames, noise)
            chosen = torch.rand(count, device=env.device) < settings.share
            start = env.start_frames[torch.randint(env.start_frames.shape[0], (count,), device=env.device)]
            command = env.command_frames[torch.randint(env.command_frames.shape[0], (count,), device=env.device)]
            return env.reset(torch.where(chosen, command, frames), noise, body_frame=torch.where(chosen, start, frames))

    def update(self, outs, targets, cnorm):
        normalizer = nets.update_normalizer(cnorm, outs['cobs'].reshape(-1, self.env.critic_dim))
        bins = self.bin_index[outs['frame'].reshape(-1).to(torch.int64)]
        values, ones = (targets/self.g_max).reshape(-1), torch.ones_like(targets).reshape(-1)
        if self.env.recovery is not None:
            # Recovery and blend transitions leave the bins of the command rows as they are.
            kept = (outs['regime'] == recovery.TRACKING).reshape(-1)
            values, ones = torch.where(kept, values, 0.0), torch.where(kept, ones, 0.0)
        sums = torch.zeros_like(self.bin_count).scatter_add(0, bins, values)
        counts = torch.zeros_like(self.bin_count).scatter_add(0, bins, ones)
        stat = torch.where(counts > 0, .9*self.bin_q[0] + .1*sums/torch.clamp_min(counts, 1), self.bin_q[0])
        past = .995*self.bin_q[1] + .005*self.bin_weights(stat)
        nets.copy_tree_(cnorm, normalizer)
        self.bin_q.copy_(torch.stack((stat, past)))
        self.probs.copy_(self.frame_probabilities())


def recovery_metrics(outs, max_reward, tracking_rows_before):
    """The log columns of one window's outputs with the recovery setting (RECOVERY.md). Shares and counts are over
    the window's rows (controls x environments) by the regime each control started in; a column without rows to
    average is None."""
    regime = outs['regime']
    tracking, recovering, blending = (regime == value for value in (recovery.TRACKING, recovery.RECOVERY,
                                                                     recovery.BLEND))
    rows = regime.numel()
    yaw = outs['switch_yaw'][outs['switched']].to(torch.float64).cpu()
    reward = outs['r'][tracking].to(torch.float64)
    return dict(
        recovery_window_row_share_tracking=int(tracking.sum())/rows,
        recovery_window_row_share_recovery=int(recovering.sum())/rows,
        recovery_window_row_share_blend=int(blending.sum())/rows,
        recovery_tracking_window_rows_total=tracking_rows_before+int(tracking.sum()),
        recovery_switches=int(outs['switched'].sum()), recovery_stops=int(outs['stop'].sum()),
        recovery_switch_yaw_mean_rad=float(yaw.mean()) if yaw.numel() else None,
        recovery_switch_yaw_p90_rad=float(torch.quantile(yaw, .9)) if yaw.numel() else None,
        recovery_clip_ends=int((outs['clip_end'] & recovering).sum()),
        recovery_episode_limits=int((outs['limit'] & recovering).sum()),
        recovery_terminations_in_blend=int((outs['term'] & blending).sum()),
        recovery_tracking_reward_mean=float(reward.mean()/max_reward) if reward.numel() else None)


def consistency_pairs(indices, regime, done, num_envs):
    """For regression rows ``indices`` of a window flattened as control * num_envs + environment: the row of the next
    control of the same environment (clamped inside the window) and whether the pair is a consistency pair: the next
    control lies in the window, continues the episode (the row's control is not done) and starts in the same regime."""
    rows = regime.shape[0]
    following = indices + num_envs
    nxt = torch.clamp_max(following, rows - 1)
    return nxt, (following < rows) & ~done[indices] & (regime[nxt] == regime[indices])


def moe_regression_loss(actor, history, goal, next_history, targets, weights, action_scale, mixing_target, pairs,
                        blend):
    """The MoE actor's regression objective: the recipe's weighted action MSE plus the mixing cross-entropy, the mixing
    consistency and the expert alignment with their weights (torch_nets.mixing_losses). Returns the objective and the
    stack (action MSE, mixing cross-entropy, mixing consistency, expert alignment) of the unweighted terms."""
    tracking, recovering, logits = nets.moe_actor_parts(actor, history, goal)
    action, _ = nets.mix_experts(tracking, recovering, logits)
    mse = nets.weighted_action_mse(action, targets, weights, action_scale)
    next_logits = nets.mixing_logits(actor['dec']['mixing'], next_history)
    cross_entropy, consistency, alignment = nets.mixing_losses(tracking, recovering, logits, next_logits,
                                                               mixing_target, pairs, blend)
    total = (mse + nets.MOE_MIXING_CROSS_ENTROPY * cross_entropy + nets.MOE_MIXING_CONSISTENCY * consistency
             + nets.MOE_EXPERT_ALIGNMENT * alignment)
    return total, torch.stack((mse, cross_entropy, consistency, alignment)).detach()


def moe_metrics(outs, terms):
    """The MoE actor's log columns of one update (RECOVERY.md): the mean mixing weight of the recovery expert over the
    window's rows by the regime each control started in, and over the recovery rows of episodes held on the tracking
    target by the 0.8 rule (None without rows); the share of the window's rows so held; the means over the update's
    regression minibatches of the action MSE, the mixing cross-entropy, the mixing consistency and the expert alignment
    (unweighted) and of the regression objective; and, from ``terms``' columns 4 and 5, the means of the actor
    gradient's global norm before the optimizer's clip at 1.0 and of the mixing network's part of it, and the share of
    minibatches whose gradient the clip scaled down."""
    regime, target = outs['regime'], outs['mixing_target']
    mixing_weight = outs['mixing_weight_recovery_expert'].to(torch.float64)
    held = (regime == recovery.RECOVERY) & (target == 0)

    def mean(mask):
        return float(mixing_weight[mask].mean()) if bool(mask.any()) else None
    terms = terms.to(torch.float64).cpu()
    total = (terms[:, 0] + nets.MOE_MIXING_CROSS_ENTROPY*terms[:, 1] + nets.MOE_MIXING_CONSISTENCY*terms[:, 2]
             + nets.MOE_EXPERT_ALIGNMENT*terms[:, 3])
    mse, cross_entropy, consistency, alignment, norm, mixing_norm = (float(value) for value in terms.mean(0))
    return dict(mixing_weight_recovery_expert_tracking=mean(regime == recovery.TRACKING),
                mixing_weight_recovery_expert_recovery=mean(regime == recovery.RECOVERY),
                mixing_weight_recovery_expert_blend=mean(regime == recovery.BLEND),
                mixing_weight_recovery_expert_held=mean(held),
                moe_held_row_share=int(held.sum())/regime.numel(), moe_action_mse=mse,
                mixing_cross_entropy=cross_entropy, mixing_consistency=consistency,
                expert_alignment=alignment, moe_regression_objective=float(total.mean()),
                moe_actor_grad_norm=norm, mixing_network_gradient_norm_before_clip=mixing_norm,
                moe_clipped_minibatch_share=float((terms[:, 4] >= 1.0).to(torch.float64).mean()))


class TorchTrainer:
    """Fixed current-paper workload; graph-owned storage is never replaced."""
    def __init__(self, env, actor, critic, args):
        from .torch_execution import compile_fullgraph, CudaGraphCall
        self.env, self.actor, self.critic, self.args = env, actor, critic, args
        self.device = env.device
        self.n, self.nc, self.h = args.num_envs, args.collect_envs or args.num_envs, args.horizon
        self.m = self.n*self.h
        self.actor_params = nets.actor_trainable(actor)
        self.moe = nets.is_moe(actor)
        if self.moe != (env.tracking_target_height_ratio is not None):
            raise ValueError('The MoE actor and the environment with the tracking-target height rule go together')
        self.actor_opt, self.critic_opt = nets.adam_init(self.actor_params), nets.adam_init(critic)
        self.ema, self.ema_count = nets.init_actor_ema(actor)
        self.cnorm = (torch.zeros(env.critic_dim, device=self.device), torch.ones(env.critic_dim, device=self.device))
        self.sampler = ResetSampler(env, args.max_episode_steps, args.gamma, args.uniform_over)
        self.collector = self.sampler.sample(self.nc)
        self.collector['ep'].copy_(torch.randint(args.max_episode_steps, (self.nc,), device=self.device, dtype=torch.int32))
        self.replay_size = args.replay_steps*self.nc
        compact = env.compact(self.collector)
        self.replay = {k: torch.empty((self.replay_size, *v.shape[1:]), dtype=v.dtype, device=v.device)
                       for k, v in compact.items()}
        self.replay_ptr = torch.tensor([self.nc % self.replay_size, self.nc], device=self.device, dtype=torch.int64)
        self.outer_step = torch.zeros((), device=self.device, dtype=torch.int32)
        self.total_collector_steps = 0
        self.completed_updates = 0
        self.tracking_window_rows = 0
        self.col_accumulator = 0.0
        self.graphs = {}
        self.setup_record = {}
        self._initial = dict(actor=clone_tree(actor), critic=clone_tree(critic), collector=clone_tree(self.collector),
                             cnorm=clone_tree(self.cnorm), bin_q=self.sampler.bin_q.clone(),
                             rng=torch.cuda.get_rng_state(), cpu_rng=torch.get_rng_state())
        self.reset_setup_state()
        # The pinned Engine lazily constructs its autograd class on the first
        # differentiable step. Register it through the public API before Dynamo
        # traces the control body; one forward needs no backward or RNG draw.
        with torch.enable_grad():
            env.step({key: value[:1] for key, value in self.collector.items()},
                     torch.zeros((1, env.nu), device=self.device, requires_grad=True),
                     torch.zeros((1, 93), device=self.device))

        def encode(actor_, frames, reset_frames):
            offsets = torch.arange(self.h, device=self.device)[:, None]
            def sequence(frame):
                f = torch.minimum(frame[None]+offsets, env.ref_last[frame][None])
                return nets.actor_encode(actor_, env.goal_ref(f.reshape(-1))).reshape(self.h, self.n, -1)
            return sequence(frames), sequence(reset_frames)

        body = make_control_body(env, args.gamma, args.max_episode_steps, args.act_cot_clip,
                                 tuple(args.term_penalty), enc_hoist=True)
        self.body = compile_fullgraph(body) if args.execution != 'eager' else body
        self.encode = compile_fullgraph(encode) if args.execution != 'eager' else encode
        self.window = make_window(env, actor, critic, self.cnorm, self.h, args.gamma, self.body, self.encode)
        self.target_fn = lambda a, g: nets.action_targets(
            a, g, env.action_scale, args.action_target[2], args.act_cot_clip,
            outer_step=self.outer_step, decay_steps=args.lr_decay_steps,
            delta_floor=args.action_target_delta_floor)
        self.target_fn = compile_fullgraph(self.target_fn) if args.execution != 'eager' else self.target_fn
        self.td = lambda r, term, done, value: nets.td_lambda(r, term, done, value, args.gamma, args.lam)
        self.td = compile_fullgraph(self.td) if args.execution != 'eager' else self.td

        start, reset, action_noise, proprio, goal, delta, probe = self.window_inputs()
        setup_started = time.monotonic()
        def progress(stage):
            write_json(Path(args.out)/'setup-progress.json', dict(
                stage=stage, elapsed_s=time.monotonic()-setup_started,
                execution=args.execution, graphs={key: value.record for key, value in self.graphs.items()}))
            print('Torch setup: '+stage, flush=True)
        progress('window')
        if args.execution == 'compile-graph':
            self.graphs['window'] = CudaGraphCall(self.window, (start, reset, action_noise, proprio, goal, delta, probe),
                                                 restore=self.reset_setup_state, compile_function=False)
            result = self.graphs['window'](start, reset, action_noise, proprio, goal, delta, probe)
        else:
            result = self.window(start, reset, action_noise, proprio, goal, delta, probe)
        self.window_outputs = result
        self.training_data = result[3]
        progress('action and critic targets')
        targets = self.target_fn(self.training_data['a_pi'], result[1])
        self.target_data = clone_tree(targets)
        self.critic_targets = self.td(self.training_data['r'], self.training_data['term'], self.training_data['done'], self.training_data['v2']).detach()
        # A captured update reads these stable buffers; subsequent windows copy in-place.
        self.reg_hist = self.training_data['hist'].reshape(self.m, env.hist_dim)
        self.reg_goal = self.training_data['goal'].reshape(self.m, env.goal_dim)
        self.reg_targets = self.target_data['targets'].reshape(self.m, env.nu)
        self.reg_weights = self.target_data['weights'].reshape(self.m)
        self.critic_inputs = self.training_data['cobs_pre'].reshape(self.m, env.critic_dim)
        self.critic_y = self.critic_targets.reshape(self.m)
        if self.moe:
            # Views of the window's outputs, which every window rewrites in place, as the regression rows above.
            self.reg_regime = self.training_data['regime'].reshape(self.m)
            self.reg_done = self.training_data['done'].reshape(self.m)
            self.reg_mixing_target = self.training_data['mixing_target'].reshape(self.m)
        self._build_update_functions(compile_fullgraph)
        sample_indices = torch.randint(self.m, (args.regression_batch,), device=self.device)
        critic_indices = torch.randperm(self.m, device=self.device).reshape(args.critic_minibatches, -1)[0]
        for name, fn, inputs in (
            ('regression', self.regression, (sample_indices,)),
            ('critic', self.critic_update, (critic_indices,)),
            ('collector', self.collect, self.collector_inputs()),
            ('statistics', self.statistics, ())):
            progress(name)
            if args.execution == 'compile-graph':
                self.graphs[name] = CudaGraphCall(fn, inputs, restore=self.reset_setup_state, compile_function=False)
            else:
                fn(*inputs)
        self.reset_setup_state()
        torch.cuda.synchronize()
        self.setup_record = dict(seconds=time.monotonic()-setup_started, execution=args.execution,
                                 compilation_scope='per-control differentiable body, encoder, targets, TD, optimizers, collector transition, statistics; collector commits are separate captured kernels',
                                 graph_scope=f'complete {self.h}-step forward/backward and separate reusable update/collector/statistics graphs',
                                 graphs={name: graph.record for name, graph in self.graphs.items()},
                                 peak_allocated_bytes=torch.cuda.max_memory_allocated())
        progress('ready')

    def reset_setup_state(self):
        """Undo all warmup/capture mutations; no simulated setup enters training."""
        with torch.no_grad():
            nets.copy_tree_(self.actor, self._initial['actor'])
            nets.copy_tree_(self.critic, self._initial['critic'])
            nets.copy_tree_(self.ema, self._initial['actor'])
            for optimizer in (self.actor_opt, self.critic_opt):
                nets.tree_map(lambda x: x.zero_(), optimizer)
            self.ema_count.zero_(); self.outer_step.zero_()
            nets.copy_tree_(self.cnorm, self._initial['cnorm'])
            self.sampler.bin_q.copy_(self._initial['bin_q'])
            self.sampler.probs.copy_(self.sampler.frame_probabilities())
            nets.copy_tree_(self.collector, self._initial['collector'])
            for key, value in self.env.compact(self.collector).items():
                self.replay[key].reshape(self.args.replay_steps, self.nc, *value.shape[1:]).copy_(value.unsqueeze(0))
            self.replay_ptr.copy_(torch.tensor([self.nc % self.replay_size, self.nc], device=self.device))
        torch.cuda.set_rng_state(self._initial['rng'])
        torch.set_rng_state(self._initial['cpu_rng'])

    def window_inputs(self):
        filled = min(self.nc*(1+self.total_collector_steps), self.replay_size)
        indices = torch.randint(filled, (self.n,), device=self.device)
        with torch.no_grad():
            start = self.env.restore({k: v.index_select(0, indices) for k, v in self.replay.items()})
            reset = self.sampler.sample(self.n)
            action_noise = self.args.act_noise*torch.randn((self.h, self.n, self.env.nu), device=self.device)
            noise = self.env.sample_observation_noise(self.h*self.n)
            reset_proprio = 2*torch.rand((self.h, self.n, 93), device=self.device)-1
        delta = torch.zeros_like(action_noise, requires_grad=True)
        probe = torch.zeros(2, device=self.device, requires_grad=True)
        proprio = torch.stack((noise['proprio'].reshape(self.h, self.n, -1), reset_proprio))
        return start, reset, action_noise, proprio, noise['goal'].reshape(self.h, self.n, -1), delta, probe

    def collector_inputs(self):
        noise = self.env.sample_observation_noise(self.nc)
        return self.sampler.sample(self.nc), self.args.collect_noise*torch.randn((self.nc, self.env.nu), device=self.device), noise['proprio'], noise['goal']

    def _build_update_functions(self, compile_fullgraph):
        args, env = self.args, self.env
        def regression(indices):
            h = self.reg_hist[indices].to(torch.float32)
            g = self.reg_goal[indices].to(torch.float32)
            y, w = self.reg_targets[indices], self.reg_weights[indices]
            def loss(parameters):
                actor = nets.with_actor_parameters(self.actor, parameters)
                return nets.weighted_action_mse(nets.actor_apply(actor, h, g), y, w, env.action_scale)
            gradients, value = torch.func.grad_and_value(loss)(self.actor_params)
            lr = nets.lr_schedule(self.actor_opt['count'], args.action_target_lr,
                warmup_steps=args.lr_warmup_steps, decay_steps=args.lr_decay_steps,
                decay_to=args.lr_decay_to, steps_per_update=int(args.action_target[0]))
            params, optimizer, norm = nets.adam_step(self.actor_params, gradients, self.actor_opt, lr)
            nets.copy_tree_(self.actor_params, params); nets.copy_tree_(self.actor_opt, optimizer)
            return value, norm, lr
        def moe_regression(indices):
            h = self.reg_hist[indices].to(torch.float32)
            g = self.reg_goal[indices].to(torch.float32)
            y, w = self.reg_targets[indices], self.reg_weights[indices]
            following, pairs = consistency_pairs(indices, self.reg_regime, self.reg_done, self.n)
            h_next = self.reg_hist[following].to(torch.float32)
            target, blend = self.reg_mixing_target[indices], self.reg_regime[indices] == recovery.BLEND
            def loss(parameters):
                actor = nets.with_actor_parameters(self.actor, parameters)
                return moe_regression_loss(actor, h, g, h_next, y, w, env.action_scale, target, pairs, blend)
            gradients, (value, terms) = torch.func.grad_and_value(loss, has_aux=True)(self.actor_params)
            lr = nets.lr_schedule(self.actor_opt['count'], args.action_target_lr,
                warmup_steps=args.lr_warmup_steps, decay_steps=args.lr_decay_steps,
                decay_to=args.lr_decay_to, steps_per_update=int(args.action_target[0]))
            params, optimizer, norm = nets.adam_step(self.actor_params, gradients, self.actor_opt, lr)
            nets.copy_tree_(self.actor_params, params); nets.copy_tree_(self.actor_opt, optimizer)
            mixing_norm = torch.sqrt(sum((g ** 2).sum() for g in nets.tree_leaves(gradients['dec']['mixing'])))
            return value, norm, lr, torch.cat((terms, torch.stack((norm, mixing_norm)).detach()))
        def critic_update(indices):
            x = nets.normalize(self.cnorm, self.critic_inputs[indices])
            y = self.critic_y[indices]
            def loss(parameters):
                prediction = nets.critic_apply(parameters, x)[:, 0]
                return ((prediction-y)**2).mean()
            gradients, value = torch.func.grad_and_value(loss)(self.critic)
            lr = nets.lr_schedule(self.critic_opt['count'], args.lr,
                warmup_steps=args.lr_warmup_steps, decay_steps=args.lr_decay_steps,
                decay_to=args.lr_decay_to, steps_per_update=args.critic_epochs*args.critic_minibatches)
            params, optimizer, norm = nets.adam_step(self.critic, gradients, self.critic_opt, lr,
                                                    b2=.999, element_clip=None)
            nets.copy_tree_(self.critic, params); nets.copy_tree_(self.critic_opt, optimizer)
            return value, norm, lr
        def collector_transition(collector, reset, action_noise, proprio_noise, goal_noise):
            with torch.no_grad():
                history, goal = env.policy_obs(collector, goal_noise)
                action = nets.actor_apply(self.actor, history, goal)+action_noise
                stepped = env.step(collector, action, proprio_noise)
                term = env.terminated(stepped)
                done = term | env.clip_ended(stepped) | (stepped['ep'] >= args.max_episode_steps)
                return state_where(done, reset, stepped), term.to(torch.float32).mean()

        self.collector_transition = (compile_fullgraph(collector_transition)
                                     if args.execution != 'eager' else collector_transition)

        def collect(reset, action_noise, proprio_noise, goal_noise):
            # Materialize the complete next state before mutating collector or
            # replay storage. Compiling transition and copy-back together lets
            # Inductor fuse the shifted history read with its overlapping write,
            # producing a cross-block race. This boundary preserves the copy
            # contract; CUDA capture still records all commit kernels below.
            with torch.no_grad():
                state, termination_rate = self.collector_transition(
                    self.collector, reset, action_noise, proprio_noise, goal_noise)
                position = (self.replay_ptr[0] + torch.arange(self.nc, device=self.device)) % self.replay_size
                for key, value in env.compact(state).items():
                    self.replay[key].index_copy_(0, position, value)
                nets.copy_tree_(self.collector, state)
                self.replay_ptr.copy_(torch.stack(((self.replay_ptr[0]+self.nc) % self.replay_size,
                                                    torch.clamp_max(self.replay_ptr[1]+self.nc, self.replay_size))))
                return termination_rate
        def statistics():
            with torch.no_grad():
                self.sampler.update(self.training_data, self.critic_targets, self.cnorm)
                if args.actor_ema > 0:
                    average, count = nets.update_actor_ema(self.ema, self.actor, self.ema_count,
                                                         args.actor_ema, args.actor_ema_warmup)
                    nets.copy_tree_(self.ema, average); self.ema_count.copy_(count)
                self.outer_step.add_(1)
                return self.ema_count.clone()
        self.collect = collect
        for name, function in dict(regression=moe_regression if self.moe else regression,
                                   critic_update=critic_update, statistics=statistics).items():
            setattr(self, name, compile_fullgraph(function) if args.execution != 'eager' else function)

    def update(self):
        started = time.monotonic()
        self.col_accumulator += 1/self.args.utd
        collector_steps = int(self.col_accumulator)
        self.col_accumulator -= collector_steps
        collector_term = []
        for _ in range(collector_steps):
            function = self.graphs.get('collector', self.collect)
            collector_term.append(function(*self.collector_inputs()).clone())
            self.total_collector_steps += 1
        result = self.graphs.get('window', self.window)(*self.window_inputs())
        if self.args.execution != 'compile-graph':
            nets.copy_tree_(self.training_data, result[3])
        target = self.target_fn(self.training_data['a_pi'], result[1])
        nets.copy_tree_(self.target_data, target)
        targets = self.td(self.training_data['r'], self.training_data['term'], self.training_data['done'], self.training_data['v2'])
        self.critic_targets.copy_(targets)
        actor_losses, critic_losses, mixing_terms = [], [], []
        for _ in range(int(self.args.action_target[0])):
            indices = torch.randint(self.m, (self.args.regression_batch,), device=self.device)
            regressed = self.graphs.get('regression', self.regression)(indices)
            if self.moe:
                # The regression_loss column stays the action MSE; the objective with the mixing losses is logged apart.
                actor_losses.append(regressed[3][0].clone()); mixing_terms.append(regressed[3].clone())
            else:
                actor_losses.append(regressed[0].clone())
        # EMA depends only on actor updates, so its statistics-call placement after
        # critic fitting is numerically identical and never feeds training weights.
        for _ in range(self.args.critic_epochs):
            permutation = torch.randperm(self.m, device=self.device).reshape(self.args.critic_minibatches, -1)
            for indices in permutation:
                critic_losses.append(self.graphs.get('critic', self.critic_update)(indices)[0].clone())
        self.graphs.get('statistics', self.statistics)()
        self.completed_updates += 1
        torch.cuda.synchronize()
        from nablaengine import torch_ffi
        diagnostics = torch_ffi.read_diagnostics(reset=True)
        invalid = {key: int(value) for key, value in diagnostics.items() if key in (
            'fwd_unsupported_worlds', 'fwd_contact_overflow_worlds', 'fwd_row_overflow_worlds',
            'nonfinite_rows', 'nonfinite_qpos_rows', 'nonfinite_qvel_rows', 'nonfinite_ctrl_rows',
            'nonfinite_cotangent_rows', 'replay_mismatch_worlds') and value}
        metrics = dict(completed_updates=self.completed_updates, iteration_s=time.monotonic()-started,
            actor_loss=float(result[0]), regression_loss=float(torch.stack(actor_losses).mean()),
            critic_loss=float(torch.stack(critic_losses).mean()),
            reward_mean=float(self.training_data['r'].mean()/self.env.max_reward),
            termination_rate=float(self.training_data['term'].float().mean()),
            collector_termination_rate=float(torch.stack(collector_term).mean()),
            ema_updates=int(self.ema_count), actor_optimizer_steps=int(self.actor_opt['count']),
            critic_optimizer_steps=int(self.critic_opt['count']), engine_diagnostics=diagnostics,
            clip_stats=result[2].detach().cpu().tolist(), target_stats=self.target_data['at_clip'].cpu().tolist(),
            memory=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
                        peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
        if self.env.recovery is not None:
            metrics.update(recovery_metrics(self.training_data, self.env.max_reward, self.tracking_window_rows))
            self.tracking_window_rows = metrics['recovery_tracking_window_rows_total']
        if self.moe:
            metrics.update(moe_metrics(self.training_data, torch.stack(mixing_terms)))
        expected_ema = self.completed_updates if self.args.actor_ema > 0 else 0
        if expected_ema != metrics['ema_updates'] or metrics['actor_optimizer_steps'] != self.completed_updates*int(self.args.action_target[0]) or metrics['critic_optimizer_steps'] != self.completed_updates*self.args.critic_epochs*self.args.critic_minibatches:
            raise RuntimeError('Training/EMA/optimizer counters disagree')
        if invalid or not all(math.isfinite(metrics[key]) for key in ('actor_loss','regression_loss','critic_loss','reward_mean')):
            raise RuntimeError('Invalid training condition: '+json.dumps(dict(invalid=invalid,metrics=metrics)))
        return metrics

    def save(self, output, elapsed, *, full=False):
        iteration = self.completed_updates
        checkpoint = dict(actor=as_numpy(self.actor), critic=as_numpy(self.critic),
            **({'actor_ema': as_numpy(self.ema)} if self.args.actor_ema > 0 else {}),
            cnorm=as_numpy(self.cnorm), bin_q=as_numpy(self.sampler.bin_q), iter=iteration,
            completed_updates=iteration, ema_updates=int(self.ema_count),
            wall_s=elapsed, env_steps=iteration*self.n*self.h,
            training_framework='torch', execution=self.args.execution)
        destination = output/'ckpt'/f'it_{iteration:06d}.pkl'
        if not destination.exists():
            temporary = destination.with_suffix('.tmp')
            with temporary.open('wb') as handle: pickle.dump(checkpoint,handle)
            temporary.replace(destination)
        if full:
            state = dict(format='nablamimic_torch_training_v1', completed_updates=iteration, wall_s=elapsed,
                actor=self.actor, critic=self.critic, ema=self.ema, ema_count=self.ema_count,
                actor_optimizer=self.actor_opt, critic_optimizer=self.critic_opt, cnorm=self.cnorm,
                bin_q=self.sampler.bin_q, probabilities=self.sampler.probs, collector=self.collector,
                replay=self.replay, replay_ptr=self.replay_ptr, outer_step=self.outer_step,
                total_collector_steps=self.total_collector_steps, col_accumulator=self.col_accumulator,
                cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                numpy_rng=np.random.get_state(), python_rng=random.getstate(), resolved_config=vars(self.args))
            destination = output/f'training_state_it{iteration:06d}.pt'
            if destination.exists():raise FileExistsError(destination)
            temporary=destination.with_suffix('.tmp');torch.save(state,temporary);temporary.replace(destination)
        return str(destination)


def build_parser():
    from .train import build_parser as donor_parser
    parser = donor_parser()
    parser.prog = 'python -m nablamimic.torch_train'
    parser.description = __doc__
    parser.add_argument('--matmul-precision', choices=('nets_tf32', 'highest'), default='nets_tf32',
                        help='nets_tf32: permit TF32 network matrix multiplies; highest: FP32 with TF32 disabled')
    parser.add_argument('--execution',choices=('eager','compile','compile-graph'),default='compile-graph')
    parser.add_argument('--regression-batch',type=int,default=16384)
    parser.add_argument('--initial-checkpoint',type=Path,help='Current official numbered JAX checkpoint with iter=0 and env_steps=0; imports initial weights only')
    parser.add_argument('--save-wall-minutes',type=float,nargs='+',default=[8,20,60,90,180])
    parser.add_argument('--full-state-at-end',action=argparse.BooleanOptionalAction,default=True)
    # Recovery training from placed lying starts against a hidden get-up reference (RECOVERY.md): all or none.
    parser.add_argument('--recovery-share', type=float,
                        help='probability that a reset draw is a recovery start')
    parser.add_argument('--recovery-hidden-clips', nargs='+', metavar='CLIP',
                        help='clips whose low rows are recovery starts and whose rows are the hidden reference')
    parser.add_argument('--recovery-command-excluded-clips', nargs='+', metavar='CLIP',
                        help='clips that never give the command row of a recovery start')
    parser.add_argument('--recovery-low-pelvis', type=float, nargs=2, metavar=('HEIGHT', 'UPZ'),
                        help='a reference row is low below this pelvis height (m) or pelvis up-axis world z')
    parser.add_argument('--recovery-rows', type=int, nargs=3,
                        metavar=('UPRIGHT_RUN', 'LONGEST_SPAN', 'COMMAND_UPRIGHT'),
                        help='upright rows that end a get-up; most rows from a start row to its get-up end; upright '
                             'rows a command row needs ahead')
    parser.add_argument('--recovery-reward-scale', type=float,
                        help='factor on the six tracking terms while the hidden row is followed')
    parser.add_argument('--recovery-controls', type=int, nargs=2, metavar=('STOP', 'BLEND'),
                        help='consecutive controls of target error that stop a recovery episode; controls of the '
                             'blend back to the command')
    # StableMimic's mixture of experts (MoE) with a mixing network on the proprioception history and its mixing losses
    # (RECOVERY.md "Mixture-of-experts (MoE) actor"); needs the recovery options.
    parser.add_argument('--actor-moe', action='store_true',
                        help='two half-width expert decoders blended by a mixing network on the proprioception '
                             'history, trained with the mixing losses on the window rows\' regimes')
    parser.add_argument('--actor-moe-expert-hidden', type=int, nargs='+', metavar='WIDTH',
                        default=list(nets.MOE_EXPERT_HIDDEN),
                        help='hidden widths of each expert of --actor-moe (default: the single decoder\'s halved, '
                             '1024 512 256 128)')
    return parser


def validate_args(args):
    if args.physics!='engine' or args.mask_after_done or not args.no_remat:
        raise ValueError('Torch path implements the unmasked, no-rematerialization Engine recipe')
    if not math.isfinite(args.actor_ema) or not 0 <= args.actor_ema <= 1:
        raise ValueError('actor-ema must be a finite decay between zero (disabled) and one')
    if args.motion_lib or args.shac_strict or args.actor_obs_norm or args.v_bound or args.clip_end_boot!='next':
        raise ValueError('Unsupported recipe variant')
    if not args.anchor_to_decoder or args.enc_hoist!='on' or not args.critic_pre_state:
        raise ValueError('Current-paper anchor/encoder-hoist/pre-state-critic settings required')
    if not args.action_target or args.action_target[:2]!=[8.,1.] or args.replay_steps<=0 or args.reset_sampling!='supermimic':
        raise ValueError('Eight regression steps, one target window and replay with SuperMimic resets required')
    if args.resume:
        raise ValueError('Torch resumed execution is not validated yet; full terminal state is saved but fresh runs are required')
    if args.num_envs<1 or args.horizon<1 or args.regression_batch<1 or args.num_envs*args.horizon%args.critic_minibatches:
        raise ValueError('Invalid fixed batch dimensions')
    if not 0 < args.utd <= 1:
        raise ValueError('This collector requires at least one step per outer update (0 < utd <= 1)')
    if args.term_penalty is None or len(args.term_penalty)!=3:
        raise ValueError('Three termination-penalty parameters required')
    if recovery.settings_from_args(args) is not None and args.residual_action:
        raise ValueError('The recovery options are implemented on the absolute action base; --residual-action is '
                         'refused with them')
    if args.actor_moe and recovery.settings_from_args(args) is None:
        raise ValueError('--actor-moe needs the recovery options: the mixing target is the regime of each window row')
    if args.actor_moe and args.initial_checkpoint:
        raise ValueError('--actor-moe is refused with --initial-checkpoint, which imports the single-decoder actor')
    widths = args.actor_moe_expert_hidden
    if not widths or any(width < 1 for width in widths):
        raise ValueError(f'--actor-moe-expert-hidden {widths}: positive widths required')
    if not args.actor_moe and list(widths) != list(nets.MOE_EXPERT_HIDDEN):
        raise ValueError('--actor-moe-expert-hidden sets the experts of --actor-moe and is refused without it')


def build_environment(args, recovery_settings=None, step_fn=None, tracking_target_height_ratio=None, **conditions):
    """The environment of a run with the parsed arguments ``args``: the motion library of ``--clips`` (the complete
    40-clip library for 'all'), the run's EnvConfig with the EnvConfig fields given as keyword arguments
    (``conditions``) changed, the recovery setting, the MoE actor's hold ratio (None without the MoE actor) and
    the engine step ``step_fn`` (NablaEngine's ``torch_ffi.step`` when None)."""
    from .env import BM_BODIES, EnvConfig
    from .motion import all_clip_names, load_library
    names = all_clip_names() if args.clips == ['all'] else args.clips
    if args.clips == ['all'] and len(names) != 40:
        raise ValueError('Expected the complete 40-clip library')
    library = load_library(names, bodies=BM_BODIES)
    config = EnvConfig(solver_iterations=args.solver_iterations, residual_action=args.residual_action,
                       action_rate_space=args.action_rate_space, **conditions)
    return TorchTrackingEnv(library, config, step_fn=step_fn, recovery=recovery_settings,
                            tracking_target_height_ratio=tracking_target_height_ratio)


def moe_actor_init(key, env, expert_hidden=nets.MOE_EXPERT_HIDDEN):
    """The MoE actor's initial weights (JAX arrays) from the seed's actor key: the encoder and the anchor marker of
    nets.actor_init (equal to the single-decoder actor's at the same key); the decoder key split in three for the
    tracking expert, the recovery expert (hidden widths ``expert_hidden``) and the mixing network, each initialized as
    the single decoder is (orthogonal, gain sqrt(2), zero biases, last layer scaled by 0.01), so the mixing weights
    start near equal."""
    import jax
    from . import nets as jax_nets
    actor = jax_nets.actor_init(key, env, anchor_to_decoder=6)
    _, decoder_key = jax.random.split(key)
    tracking_key, recovery_key, mixing_key = jax.random.split(decoder_key, 3)
    width = jax_nets.ACTOR_LATENT + env.hist_dim + 6
    actor['dec'] = dict(
        tracking=jax_nets.mlp_init(tracking_key, [width, *expert_hidden, env.nu], out_scale=0.01),
        recovery=jax_nets.mlp_init(recovery_key, [width, *expert_hidden, env.nu], out_scale=0.01),
        mixing=jax_nets.mlp_init(mixing_key, [env.hist_dim, *nets.MOE_MIXING_HIDDEN, 2], out_scale=0.01))
    return actor


def main(argv=None):
    from .params import resolve_params,git_state
    from .train import FIXED
    from nablaengine import torch_ffi
    resolved, info = resolve_params(sys.argv[1:] if argv is None else argv)
    args=build_parser().parse_args(resolved);validate_args(args)
    output=Path(args.out)
    if output.exists() and any(output.iterdir()):raise ValueError('Fresh output root required')
    (output/'ckpt').mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Exactly one provisioned CUDA device required')
    torch.set_num_threads(8)
    precision=configure_matmul_precision(args.matmul_precision)
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    code=os.environ.get('NABLA_SOURCE_REVISION') or git_state()[0]
    if not code:raise ValueError('Declared committed source revision required')
    config={**vars(args),**FIXED,'training_framework':'torch','git_commit':code,'devices':1,'processes':1,
            'matmul_precision':args.matmul_precision,'observed_precision':precision,
            'gpu':torch.cuda.get_device_name(0),'torch_version':torch.__version__,'torch_cuda':torch.version.cuda,
            'random_stream':'Torch default CPU/CUDA generators; same seed label does not imply the JAX random stream',
            'clock':'training_s excludes setup/compilation/capture and the terminal save; includes per-update RNG, diagnostics, logging and in-loop weight saves; total_s includes trainer setup and terminal save, without an isolated serialization timer'}
    config['initial_checkpoint']=str(args.initial_checkpoint) if args.initial_checkpoint else None
    config['inputs']={key:os.environ.get(key) for key in ('LAFAN1_G1_DIR','MOTION_CACHE_DIR','MENAGERIE_DIR')}
    config['declared_environment']=os.environ.get('NABLA_VERIFIED_IMAGE_REFERENCE')
    write_json(output/'config.json',config)
    recovery_settings=recovery.settings_from_args(args)
    env=build_environment(args,recovery_settings,
        tracking_target_height_ratio=nets.MOE_HOLD_HEIGHT_RATIO if args.actor_moe else None)
    if recovery_settings is not None:
        write_json(output/'recovery.json',dict(settings=dataclasses.asdict(recovery_settings),
            rows=env.recovery_counts,
            hidden_row_readers='the training reward, the termination penalty, the recovery stop and the critic',
            command_row_readers="the actor's goal and anchor orientation, the action base, the encoder latents, the "
                                "clip end, the reset bins and the recipe's height and tilt termination outside "
                                'recovery'))
    engine=torch_ffi.init(model=env.m,foot_pairs=np.asarray(env.foot_pairs),device=env.device)
    config['engine']=engine;write_json(output/'config.json',config)
    if args.initial_checkpoint:
        with args.initial_checkpoint.open('rb') as handle:initial=pickle.load(handle)
        validate_initial_checkpoint(initial, env)
        actor=nets.tree_from_jax(initial['actor'],env.device)
        critic=nets.tree_from_jax(initial['critic'],env.device)
    else:
        import jax
        from . import nets as jax_nets
        key,ka,kc=jax.random.split(jax.random.PRNGKey(args.seed),3)
        actor=nets.tree_from_jax(moe_actor_init(ka,env,tuple(args.actor_moe_expert_hidden)) if args.actor_moe else
                                 jax_nets.actor_init(ka,env,anchor_to_decoder=6),env.device)
        critic=nets.tree_from_jax(jax_nets.mlp_init(kc,[env.critic_dim,*jax_nets.CRITIC_HIDDEN,1]),env.device)
    started=time.monotonic()
    try:
        trainer=TorchTrainer(env,actor,critic,args)
        setup_precision=read_matmul_precision()
        if setup_precision!=precision:
            raise RuntimeError(f'Matmul precision changed during setup: {precision} -> {setup_precision}')
    except BaseException as error:
        write_json(output/'FAILED.json',dict(stage='setup',error=repr(error),
            setup_s=time.monotonic()-started,completed_updates=0))
        raise
    trainer.setup_record['observed_precision']=setup_precision
    write_json(output/'execution.json',trainer.setup_record)
    torch_ffi.read_diagnostics(reset=True)
    training_started=time.monotonic();trainer.save(output,0.)
    stop_requested=False
    def stop(_signal,_frame):
        nonlocal stop_requested
        stop_requested=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    deadlines=sorted(set(60*x for x in args.save_wall_minutes));next_deadline=0
    status='failed'
    try:
        with (output/'log.jsonl').open('x') as log:
            for _ in range(args.iters):
                metrics=trainer.update();elapsed=time.monotonic()-training_started
                metrics['wall_s']=elapsed
                row=finite_or_null(metrics)
                log.write(json.dumps(row,allow_nan=False)+'\n');log.flush()
                if trainer.completed_updates%10==0 or trainer.completed_updates<=2:print(json.dumps(row),flush=True)
                due=next_deadline<len(deadlines) and elapsed>=deadlines[next_deadline]
                if trainer.completed_updates%args.ckpt_every==0 or due:
                    trainer.save(output,elapsed)
                    while next_deadline<len(deadlines) and elapsed>=deadlines[next_deadline]:next_deadline+=1
                if stop_requested or (args.hours is not None and elapsed>=args.hours*3600):break
        elapsed=time.monotonic()-training_started
        terminal_precision=read_matmul_precision()
        if terminal_precision!=precision:
            raise RuntimeError(f'Matmul precision changed during training: {precision} -> {terminal_precision}')
        checkpoint=trainer.save(output,elapsed,full=args.full_state_at_end)
        status='interrupted' if stop_requested else 'completed'
        write_json(output/'terminal.json',dict(status=status,completed_updates=trainer.completed_updates,
            training_s=elapsed,total_s=time.monotonic()-started,checkpoint=checkpoint,
            observed_precision=terminal_precision,
            setup=trainer.setup_record,graphs={k:v.record for k,v in trainer.graphs.items()}))
        if not stop_requested:(output/'DONE').write_text('completed\n')
    except BaseException as error:
        write_json(output/'FAILED.json',dict(error=repr(error),completed_updates=trainer.completed_updates,
            training_s=time.monotonic()-training_started))
        raise


if __name__=='__main__':main()
