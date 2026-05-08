"""Runner for MAPPO-based MACA-Basic.

This runner keeps MAPPO actor/critic training intact and only replaces the
advantage fed to actors with a k-level mixed variant inspired by MACA.
"""

import copy
import numpy as np
import torch
import torch.nn.functional as F

from harl.runners.on_policy_ma_runner import OnPolicyMARunner

try:
    import cma
except Exception:  # pragma: no cover - optional dependency
    cma = None


class OnPolicyMACABasicRunner(OnPolicyMARunner):
    """Runner for MACA-Basic.

    Key idea:
    - Critic remains MAPPO VCritic.
    - Actor advantages are replaced by k-level mixed advantages:
      A_mix = w_ind * A_ind + w_jnt * A_jnt + w_cor * A_cor.

    Important:
    - If maca_basic_psi == [1, 0, 0] (ind-only), training falls back to the
      exact MAPPO train path (super().train()).
    """

    def __init__(self, args, algo_args, env_args):
        super().__init__(args, algo_args, env_args)

        # Canonical order: [ind, jnt, cor].
        self.maca_basic_psi = np.array(
            self.algo_args["algo"].get("maca_basic_psi", [1.0, 0.0, 0.0]),
            dtype=np.float32,
        )
        psi_order = self.algo_args["algo"].get("maca_basic_psi_order", "ind_jnt_cor")
        if psi_order == "jnt_ind_cor":
            # Backward compatibility for earlier experimental order.
            self.maca_basic_psi = np.array(
                [self.maca_basic_psi[1], self.maca_basic_psi[0], self.maca_basic_psi[2]],
                dtype=np.float32,
            )
        psi_sum = float(self.maca_basic_psi.sum())
        if abs(psi_sum - 1.0) > 1e-6:
            raise ValueError(f"maca_basic_psi must sum to 1.0, got {psi_sum}")

        sigma_mode = self.algo_args["algo"].get("maca_basic_sigma_mode", "inverse_n")
        if sigma_mode == "inverse_n":
            self.maca_basic_corr_threshold = 1.0 / float(self.num_agents)
        else:
            thr = self.algo_args["algo"].get("maca_basic_corr_threshold", None)
            if thr is None:
                self.maca_basic_corr_threshold = 1.0 / float(self.num_agents)
            else:
                self.maca_basic_corr_threshold = float(thr)
        self.maca_basic_corr_builder = str(
            self.algo_args["algo"].get("maca_basic_corr_builder", "attention")
        ).lower()
        if self.maca_basic_corr_builder not in ("attention", "cosine"):
            raise ValueError(
                "maca_basic_corr_builder must be one of ['attention', 'cosine']"
            )
        self.maca_basic_psi_mode = str(
            self.algo_args["algo"].get("maca_basic_psi_mode", "fixed")
        ).lower()
        if self.maca_basic_psi_mode not in ("fixed", "cmaes", "meta"):
            raise ValueError("maca_basic_psi_mode must be one of ['fixed', 'cmaes', 'meta']")

        self.maca_basic_cmaes_sigma0 = float(
            self.algo_args["algo"].get("maca_basic_cmaes_sigma0", 0.1)
        )
        self.maca_basic_cmaes_popsize = int(
            self.algo_args["algo"].get("maca_basic_cmaes_popsize", 4)
        )
        self.maca_basic_cmaes_eval_episodes = int(
            self.algo_args["algo"].get("maca_basic_cmaes_eval_episodes", 1)
        )
        self.maca_basic_cmaes_every = int(
            self.algo_args["algo"].get("maca_basic_cmaes_every", 1)
        )
        self.maca_basic_cmaes_deterministic = bool(
            self.algo_args["algo"].get("maca_basic_cmaes_deterministic", False)
        )

        self._cma_es = None
        self._maca_basic_train_calls = 0
        self._last_cma_info = {
            "maca_basic_cmaes_enabled": 0.0,
            "maca_basic_cmaes_improve": 0.0,
            "maca_basic_cmaes_reward_before": 0.0,
            "maca_basic_cmaes_reward_after": 0.0,
        }
        self.maca_basic_meta_lr = float(
            self.algo_args["algo"].get("maca_basic_meta_lr", 0.01)
        )
        self.maca_basic_meta_every = int(
            self.algo_args["algo"].get("maca_basic_meta_every", 5)
        )
        self.maca_basic_meta_ent_coef = float(
            self.algo_args["algo"].get("maca_basic_meta_ent_coef", 0.0)
        )
        eta0 = torch.log(
            torch.tensor(
                np.clip(self.maca_basic_psi, 1e-8, 1.0),
                dtype=torch.float32,
                device=self.device,
            )
        )
        self._meta_eta = torch.nn.Parameter(eta0.clone().detach())
        self._meta_optimizer = torch.optim.Adam([self._meta_eta], lr=self.maca_basic_meta_lr)
        self._last_meta_info = {
            "maca_basic_meta_enabled": 0.0,
            "maca_basic_meta_obj": 0.0,
            "maca_basic_meta_entropy": 0.0,
            "maca_basic_meta_eta_norm": 0.0,
            "maca_basic_meta_updated": 0.0,
        }

    def _compute_raw_advantages(self):
        """Compute MAPPO raw advantages.

        Returns:
            advantages: EP -> (T, N, 1), FP -> (T, N, A, 1)
        """
        if self.value_normalizer is not None:
            advantages = self.critic_buffer.returns[:-1] - self.value_normalizer.denormalize(
                self.critic_buffer.value_preds[:-1]
            )
        else:
            advantages = self.critic_buffer.returns[:-1] - self.critic_buffer.value_preds[:-1]
        return advantages.astype(np.float32)

    def _as_agent_advantages(self, advantages):
        """Convert raw advantages to per-agent tensor (T, N, A, 1)."""
        if self.state_type == "EP":
            return np.repeat(advantages[:, :, None, :], self.num_agents, axis=2).astype(np.float32)
        return advantages.astype(np.float32)

    def _compute_corr_mask(self):
        """Build CorrSet mask from local observations.

        Returns:
            corr_mask: (T, N, A, A) bool tensor.
        """
        obs_agents = [self.actor_buffer[i].obs[:-1] for i in range(self.num_agents)]
        # (T, N, A, O)
        obs = np.stack(obs_agents, axis=2).astype(np.float32)
        t, n, a, o = obs.shape
        x = torch.from_numpy(obs).to(device=self.device, dtype=torch.float32).reshape(t * n, a, o)
        x = F.normalize(x, dim=-1, eps=1e-6)

        if self.maca_basic_corr_builder == "attention":
            # MACA-like attention rollout with one attention layer.
            attn_logits = torch.bmm(x, x.transpose(1, 2)) / float(np.sqrt(o))
            attn = torch.softmax(attn_logits, dim=-1)
            eye = torch.eye(a, device=attn.device, dtype=torch.float32).unsqueeze(0).repeat(t * n, 1, 1)
            attn_aug = attn + eye
            attn_rollout = attn_aug / attn_aug.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            score = attn_rollout
        else:
            sim = torch.bmm(x, x.transpose(1, 2))
            # map cosine [-1, 1] to [0, 1]
            score = (sim + 1.0) * 0.5

        corr_mask = score >= self.maca_basic_corr_threshold
        eye = torch.eye(a, device=score.device, dtype=torch.bool).unsqueeze(0).repeat(t * n, 1, 1)
        corr_mask = (corr_mask | eye).reshape(t, n, a, a)
        return corr_mask.detach().cpu().numpy()

    def _compute_k_level_components(self, base_adv):
        """Compute A_ind, A_jnt, A_cor components from base advantages.

        Args:
            base_adv: (T, N, A, 1)
        Returns:
            a_ind: (T, N, A, 1)
            a_jnt: (T, N, A, 1)
            a_cor: (T, N, A, 1)
            corr_size: float
        """
        a_jnt = np.mean(base_adv, axis=2, keepdims=True)
        a_jnt = np.repeat(a_jnt, self.num_agents, axis=2)
        a_ind = base_adv

        corr_mask = self._compute_corr_mask()  # (T, N, A, A)
        # broadcast base advantages over target agent i dimension:
        # (T,N,A,1) -> (T,N,A,A,1), where axis=3 corresponds to source j.
        src_adv = np.repeat(base_adv[:, :, None, :, :], self.num_agents, axis=2)
        mask = corr_mask[..., None].astype(np.float32)
        cor_sum = (src_adv * mask).sum(axis=3)
        cor_cnt = np.clip(mask.sum(axis=3), 1.0, None)
        a_cor = cor_sum / cor_cnt

        corr_size = float(corr_mask.astype(np.float32).sum(axis=-1).mean())
        return a_ind, a_jnt, a_cor, corr_size

    @staticmethod
    def _compose_advantages(a_ind, a_jnt, a_cor, psi):
        """Compose k-level mixed advantages from components."""
        return psi[0] * a_ind + psi[1] * a_jnt + psi[2] * a_cor

    @staticmethod
    def _eta_to_psi(eta_vec):
        """Map unconstrained vector to simplex using softmax."""
        eta = np.asarray(eta_vec, dtype=np.float32)
        eta = eta - np.max(eta)
        exp_eta = np.exp(eta)
        return exp_eta / np.clip(np.sum(exp_eta), 1e-8, None)

    def _meta_get_psi(self):
        """Get current psi from meta-parameter eta."""
        with torch.no_grad():
            psi_t = torch.softmax(self._meta_eta, dim=0)
        return psi_t.detach().cpu().numpy().astype(np.float32)

    def _compute_post_update_ratios(self):
        """Compute post-update importance ratios for each (t, env, agent)."""
        ratios = []
        with torch.no_grad():
            for agent_id in range(self.num_agents):
                buf = self.actor_buffer[agent_id]
                obs = buf.obs[:-1].reshape(-1, *buf.obs.shape[2:])
                rnn_states = buf.rnn_states[:-1].reshape(-1, *buf.rnn_states.shape[2:])
                actions = buf.actions.reshape(-1, buf.actions.shape[-1])
                masks = buf.masks[:-1].reshape(-1, 1)
                active_masks = buf.active_masks[:-1].reshape(-1, 1)
                old_action_log_probs = buf.action_log_probs.reshape(
                    -1, buf.action_log_probs.shape[-1]
                )
                if buf.available_actions is not None:
                    available_actions = buf.available_actions[:-1].reshape(
                        -1, buf.available_actions.shape[-1]
                    )
                else:
                    available_actions = None

                new_action_log_probs, _, _ = self.actor[agent_id].evaluate_actions(
                    obs,
                    rnn_states,
                    actions,
                    masks,
                    available_actions,
                    active_masks,
                )
                old_t = torch.as_tensor(
                    old_action_log_probs, dtype=torch.float32, device=self.device
                )
                imp_weights = getattr(torch, self.action_aggregation)(
                    torch.exp(new_action_log_probs - old_t),
                    dim=-1,
                    keepdim=True,
                )
                t = self.algo_args["train"]["episode_length"]
                n = self.algo_args["train"]["n_rollout_threads"]
                ratios.append(imp_weights.reshape(t, n, 1, 1))

        return torch.cat(ratios, dim=2)  # (T, N, A, 1)

    def _meta_update_eta(self, a_ind, a_jnt, a_cor):
        """Two-timescale meta update for eta using post-update PPO surrogate."""
        self._last_meta_info = {
            "maca_basic_meta_enabled": 0.0,
            "maca_basic_meta_obj": 0.0,
            "maca_basic_meta_entropy": 0.0,
            "maca_basic_meta_eta_norm": 0.0,
            "maca_basic_meta_updated": 0.0,
        }
        if self.maca_basic_psi_mode != "meta":
            return
        self._last_meta_info["maca_basic_meta_enabled"] = 1.0
        if self._maca_basic_train_calls % self.maca_basic_meta_every != 0:
            return

        ratios = self._compute_post_update_ratios().detach()
        active_masks_collector = [
            self.actor_buffer[i].active_masks[:-1] for i in range(self.num_agents)
        ]
        active_masks_np = np.stack(active_masks_collector, axis=2).astype(np.float32)
        active_masks_t = torch.as_tensor(
            active_masks_np, dtype=torch.float32, device=self.device
        )

        a_ind_t = torch.as_tensor(a_ind, dtype=torch.float32, device=self.device)
        a_jnt_t = torch.as_tensor(a_jnt, dtype=torch.float32, device=self.device)
        a_cor_t = torch.as_tensor(a_cor, dtype=torch.float32, device=self.device)

        psi_t = torch.softmax(self._meta_eta, dim=0)
        mixed_adv = psi_t[0] * a_ind_t + psi_t[1] * a_jnt_t + psi_t[2] * a_cor_t

        denom = active_masks_t.sum().clamp(min=1.0)
        mean_adv = (mixed_adv * active_masks_t).sum() / denom
        var_adv = (((mixed_adv - mean_adv) ** 2) * active_masks_t).sum() / denom
        norm_adv = (mixed_adv - mean_adv) / torch.sqrt(var_adv + 1e-5)

        ratios_clip = torch.clamp(ratios, 1.0 - self.actor[0].clip_param, 1.0 + self.actor[0].clip_param)
        surr1 = ratios * norm_adv
        surr2 = ratios_clip * norm_adv
        surr = torch.minimum(surr1, surr2)
        meta_obj = (surr * active_masks_t).sum() / denom

        ent = -(psi_t * torch.log(psi_t.clamp(min=1e-8))).sum()
        loss = -meta_obj - self.maca_basic_meta_ent_coef * ent

        self._meta_optimizer.zero_grad()
        loss.backward()
        self._meta_optimizer.step()

        new_psi = torch.softmax(self._meta_eta, dim=0).detach().cpu().numpy().astype(np.float32)
        self.maca_basic_psi = new_psi
        self._last_meta_info["maca_basic_meta_obj"] = float(meta_obj.item())
        self._last_meta_info["maca_basic_meta_entropy"] = float(ent.item())
        self._last_meta_info["maca_basic_meta_eta_norm"] = float(self._meta_eta.detach().norm().item())
        self._last_meta_info["maca_basic_meta_updated"] = 1.0

    def _train_with_state_type(self, advantages, state_type):
        """Run MAPPO actor update with explicit state_type route."""
        actor_train_infos = []
        if self.share_param:
            actor_train_info = self.actor[0].share_param_train(
                self.actor_buffer, advantages.copy(), self.num_agents, state_type
            )
            for _ in torch.randperm(self.num_agents):
                actor_train_infos.append(actor_train_info)
        else:
            for agent_id in range(self.num_agents):
                if state_type == "EP":
                    actor_train_info = self.actor[agent_id].train(
                        self.actor_buffer[agent_id], advantages.copy(), "EP"
                    )
                else:
                    actor_train_info = self.actor[agent_id].train(
                        self.actor_buffer[agent_id],
                        advantages[:, :, agent_id].copy(),
                        "FP",
                    )
                actor_train_infos.append(actor_train_info)
        return actor_train_infos

    def _prepare_adv_for_actor_update(self, mixed_adv, psi):
        """Prepare advantages and route for actor updates."""
        if self.state_type == "FP":
            active_masks_collector = [self.actor_buffer[i].active_masks for i in range(self.num_agents)]
            active_masks_array = np.stack(active_masks_collector, axis=2)
            adv_copy = mixed_adv.copy()
            adv_copy[active_masks_array[:-1] == 0.0] = np.nan
            mean_adv = np.nanmean(adv_copy)
            std_adv = np.nanstd(adv_copy)
            mixed_adv = (mixed_adv - mean_adv) / (std_adv + 1e-5)
            return mixed_adv, "FP"

        # EP case
        if abs(float(psi[2])) < 1e-8:
            # Agent-invariant case keeps MAPPO EP path and EP-side normalization.
            return mixed_adv[:, :, 0, :], "EP"

        # Correlated term makes per-agent advantages different; use FP path.
        active_masks_collector = [self.actor_buffer[i].active_masks for i in range(self.num_agents)]
        active_masks_array = np.stack(active_masks_collector, axis=2)
        adv_copy = mixed_adv.copy()
        adv_copy[active_masks_array[:-1] == 0.0] = np.nan
        mean_adv = np.nanmean(adv_copy)
        std_adv = np.nanstd(adv_copy)
        mixed_adv = (mixed_adv - mean_adv) / (std_adv + 1e-5)
        return mixed_adv, "FP"

    def _virtual_actor_update(self, advantages, state_type):
        """Run one actor training phase virtually (for CMA-ES scoring)."""
        if self.share_param:
            self.actor[0].share_param_train(
                self.actor_buffer, advantages.copy(), self.num_agents, state_type
            )
        else:
            for agent_id in range(self.num_agents):
                if state_type == "EP":
                    self.actor[agent_id].train(
                        self.actor_buffer[agent_id], advantages.copy(), "EP"
                    )
                else:
                    self.actor[agent_id].train(
                        self.actor_buffer[agent_id],
                        advantages[:, :, agent_id].copy(),
                        "FP",
                    )

    def _save_actor_states(self):
        """Save actor and optimizer states for virtual updates."""
        if self.share_param:
            return {
                "actor": copy.deepcopy(self.actor[0].actor.state_dict()),
                "opt": copy.deepcopy(self.actor[0].actor_optimizer.state_dict()),
            }
        return {
            "actor": [copy.deepcopy(self.actor[i].actor.state_dict()) for i in range(self.num_agents)],
            "opt": [
                copy.deepcopy(self.actor[i].actor_optimizer.state_dict())
                for i in range(self.num_agents)
            ],
        }

    def _restore_actor_states(self, snapshot):
        """Restore actor and optimizer states after virtual updates."""
        if self.share_param:
            self.actor[0].actor.load_state_dict(snapshot["actor"])
            self.actor[0].actor_optimizer.load_state_dict(snapshot["opt"])
            for i in range(1, self.num_agents):
                self.actor[i] = self.actor[0]
            return
        for i in range(self.num_agents):
            self.actor[i].actor.load_state_dict(snapshot["actor"][i])
            self.actor[i].actor_optimizer.load_state_dict(snapshot["opt"][i])

    @torch.no_grad()
    def _estimate_policy_return(self, eval_episodes=1, deterministic=False):
        """Estimate current policy return for CMA-ES scoring."""
        if self.eval_envs is None:
            raise RuntimeError(
                "maca_basic_psi_mode=cmaes requires eval envs. "
                "Please set --use_eval True."
            )
        envs = self.eval_envs
        n_threads = self.algo_args["eval"]["n_eval_rollout_threads"]

        obs, _, available_actions = envs.reset()
        eval_rnn_states = np.zeros(
            (n_threads, self.num_agents, self.recurrent_n, self.actor_rnn_hidden_size),
            dtype=np.float32,
        )
        eval_masks = np.ones((n_threads, self.num_agents, 1), dtype=np.float32)
        episode_rewards = np.zeros(n_threads, dtype=np.float32)
        finished_rewards = []

        while len(finished_rewards) < eval_episodes:
            eval_actions_collector = []
            for agent_id in range(self.num_agents):
                eval_actions, temp_rnn_state = self.actor[agent_id].act(
                    obs[:, agent_id],
                    eval_rnn_states[:, agent_id],
                    eval_masks[:, agent_id],
                    available_actions[:, agent_id] if available_actions[0] is not None else None,
                    deterministic=deterministic,
                )
                eval_rnn_states[:, agent_id] = temp_rnn_state.detach().cpu().numpy()
                eval_actions_collector.append(eval_actions.detach().cpu().numpy())

            eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)
            obs, _, rewards, dones, _, available_actions = envs.step(eval_actions)
            rewards = np.array(rewards)
            if rewards.ndim == 3:
                team_rewards = rewards[:, 0, 0]
            else:
                team_rewards = rewards[:, 0]
            episode_rewards += team_rewards

            dones_env = np.all(dones, axis=1)
            eval_rnn_states[dones_env == True] = np.zeros(
                (
                    (dones_env == True).sum(),
                    self.num_agents,
                    self.recurrent_n,
                    self.actor_rnn_hidden_size,
                ),
                dtype=np.float32,
            )
            eval_masks = np.ones((n_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[dones_env == True] = 0.0

            for t in range(n_threads):
                if dones_env[t]:
                    finished_rewards.append(float(episode_rewards[t]))
                    episode_rewards[t] = 0.0
                    if len(finished_rewards) >= eval_episodes:
                        break

        return float(np.mean(finished_rewards))

    def _maybe_run_cmaes(self, a_ind, a_jnt, a_cor):
        """Optionally update psi using CMA-ES and return the psi to use."""
        self._last_cma_info = {
            "maca_basic_cmaes_enabled": 0.0,
            "maca_basic_cmaes_improve": 0.0,
            "maca_basic_cmaes_reward_before": 0.0,
            "maca_basic_cmaes_reward_after": 0.0,
        }
        if self.maca_basic_psi_mode != "cmaes":
            return self.maca_basic_psi.copy()
        if self._maca_basic_train_calls % self.maca_basic_cmaes_every != 0:
            return self.maca_basic_psi.copy()
        if cma is None:
            raise ImportError("maca_basic_psi_mode=cmaes but python package `cma` is not installed.")

        self._last_cma_info["maca_basic_cmaes_enabled"] = 1.0
        if self._cma_es is None:
            eta0 = np.log(np.clip(self.maca_basic_psi, 1e-8, 1.0)).astype(np.float32)
            self._cma_es = cma.CMAEvolutionStrategy(
                eta0,
                self.maca_basic_cmaes_sigma0,
                {"popsize": self.maca_basic_cmaes_popsize, "verbose": -9, "verb_disp": 0},
            )

        actor_snapshot = self._save_actor_states()
        r_before = self._estimate_policy_return(
            eval_episodes=self.maca_basic_cmaes_eval_episodes,
            deterministic=self.maca_basic_cmaes_deterministic,
        )

        candidates = self._cma_es.ask()
        fitnesses = []
        for eta_np in candidates:
            psi = self._eta_to_psi(eta_np)
            mixed_adv = self._compose_advantages(a_ind, a_jnt, a_cor, psi)
            adv_for_update, update_state_type = self._prepare_adv_for_actor_update(
                mixed_adv.copy(), psi
            )

            self._restore_actor_states(actor_snapshot)
            self._virtual_actor_update(adv_for_update, update_state_type)
            r_after = self._estimate_policy_return(
                eval_episodes=self.maca_basic_cmaes_eval_episodes,
                deterministic=self.maca_basic_cmaes_deterministic,
            )
            fitnesses.append(-(r_after - r_before))

        self._cma_es.tell(candidates, fitnesses)
        best_eta = self._cma_es.result.xbest
        if best_eta is None:
            best_eta = candidates[int(np.argmin(np.array(fitnesses)))]
        best_psi = self._eta_to_psi(best_eta)

        self.maca_basic_psi = best_psi.astype(np.float32)
        self._restore_actor_states(actor_snapshot)

        self._last_cma_info["maca_basic_cmaes_reward_before"] = float(r_before)
        self._last_cma_info["maca_basic_cmaes_reward_after"] = float(
            r_before - float(np.min(np.array(fitnesses)))
        )
        self._last_cma_info["maca_basic_cmaes_improve"] = (
            self._last_cma_info["maca_basic_cmaes_reward_after"] - r_before
        )
        return self.maca_basic_psi.copy()

    def train(self):
        """Training procedure for MACA-Basic."""
        self._maca_basic_train_calls += 1
        self._last_cma_info = {
            "maca_basic_cmaes_enabled": 0.0,
            "maca_basic_cmaes_improve": 0.0,
            "maca_basic_cmaes_reward_before": 0.0,
            "maca_basic_cmaes_reward_after": 0.0,
        }
        self._last_meta_info = {
            "maca_basic_meta_enabled": 0.0,
            "maca_basic_meta_obj": 0.0,
            "maca_basic_meta_entropy": 0.0,
            "maca_basic_meta_eta_norm": 0.0,
            "maca_basic_meta_updated": 0.0,
        }

        # Exact MAPPO path for ind-only setting.
        if (
            self.maca_basic_psi_mode == "fixed"
            and np.allclose(
                self.maca_basic_psi, np.array([1.0, 0.0, 0.0], dtype=np.float32), atol=1e-8
            )
        ):
            actor_train_infos, critic_train_info = super().train()
            critic_train_info["maca_basic_corr_size"] = 0.0
            critic_train_info["maca_basic_w_ind"] = float(self.maca_basic_psi[0])
            critic_train_info["maca_basic_w_jnt"] = float(self.maca_basic_psi[1])
            critic_train_info["maca_basic_w_cor"] = float(self.maca_basic_psi[2])
            critic_train_info["maca_basic_corr_builder"] = (
                1.0 if self.maca_basic_corr_builder == "attention" else 0.0
            )
            critic_train_info["maca_basic_psi_mode"] = 0.0
            critic_train_info.update(self._last_cma_info)
            critic_train_info.update(self._last_meta_info)
            return actor_train_infos, critic_train_info

        raw_adv = self._compute_raw_advantages()
        base_adv = self._as_agent_advantages(raw_adv)
        a_ind, a_jnt, a_cor, corr_size = self._compute_k_level_components(base_adv)
        if self.maca_basic_psi_mode == "cmaes":
            psi = self._maybe_run_cmaes(a_ind, a_jnt, a_cor)
        elif self.maca_basic_psi_mode == "meta":
            psi = self._meta_get_psi()
        else:
            psi = self.maca_basic_psi.copy()
        mixed_adv = self._compose_advantages(a_ind, a_jnt, a_cor, psi)
        adv_for_update, update_state_type = self._prepare_adv_for_actor_update(mixed_adv, psi)
        actor_train_infos = self._train_with_state_type(adv_for_update, update_state_type)
        self._meta_update_eta(a_ind, a_jnt, a_cor)

        # Critic update remains MAPPO VCritic.
        critic_train_info = self.critic.train(self.critic_buffer, self.value_normalizer)
        critic_train_info["maca_basic_corr_size"] = float(corr_size)
        psi_log = self.maca_basic_psi.copy()
        critic_train_info["maca_basic_w_ind"] = float(psi_log[0])
        critic_train_info["maca_basic_w_jnt"] = float(psi_log[1])
        critic_train_info["maca_basic_w_cor"] = float(psi_log[2])
        critic_train_info["maca_basic_corr_builder"] = (
            1.0 if self.maca_basic_corr_builder == "attention" else 0.0
        )
        psi_mode_map = {"fixed": 0.0, "cmaes": 1.0, "meta": 2.0}
        critic_train_info["maca_basic_psi_mode"] = psi_mode_map[self.maca_basic_psi_mode]
        critic_train_info.update(self._last_cma_info)
        critic_train_info.update(self._last_meta_info)

        return actor_train_infos, critic_train_info
