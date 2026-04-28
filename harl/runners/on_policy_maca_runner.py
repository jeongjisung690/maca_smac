"""Runner for on-policy MACA."""

import copy
import numpy as np
import torch
import torch.nn.functional as F

from harl.algorithms.critics.maca_critic import MACACritic
from harl.runners.on_policy_base_runner import OnPolicyBaseRunner
from harl.utils.envs_tools import check

try:
    import cma
except Exception:  # pragma: no cover - optional dependency
    cma = None


class OnPolicyMACARunner(OnPolicyBaseRunner):
    """Runner for MACA.

    Actor update follows MAPPO-style PPO updates, while advantages are computed by MACA critic.
    """

    def __init__(self, args, algo_args, env_args):
        super().__init__(args, algo_args, env_args)

        # Initial implementation targets discrete-action cooperative tasks.
        for action_space in self.envs.action_space:
            if action_space.__class__.__name__ != "Discrete":
                raise NotImplementedError("MACA initial implementation supports Discrete actions only.")

        obs_space0 = self.envs.observation_space[0]
        action_dim = self.envs.action_space[0].n
        for aid in range(1, self.num_agents):
            assert self.envs.observation_space[aid] == obs_space0, "MACA expects homogeneous observation spaces."
            assert self.envs.action_space[aid].n == action_dim, "MACA expects homogeneous discrete action spaces."

        critic_args = {**self.algo_args["model"], **self.algo_args["algo"]}
        self.critic = MACACritic(
            critic_args,
            obs_space0,
            self.num_agents,
            action_dim,
            device=self.device,
        )
        self.maca_warmup_epochs = int(self.algo_args["algo"].get("maca_warmup_epochs", 0))
        self._maca_train_calls = 0
        self._actor_base_lrs = [actor.lr for actor in self.actor]
        self._critic_base_lr = self.critic.critic_lr
        self.maca_use_cmaes = bool(self.algo_args["algo"].get("maca_use_cmaes", False))
        self.maca_cmaes_sigma0 = float(self.algo_args["algo"].get("maca_cmaes_sigma0", 0.1))
        self.maca_cmaes_popsize = int(self.algo_args["algo"].get("maca_cmaes_popsize", 4))
        self.maca_cmaes_eval_episodes = int(
            self.algo_args["algo"].get("maca_cmaes_eval_episodes", 1)
        )
        self.maca_cmaes_every = int(self.algo_args["algo"].get("maca_cmaes_every", 1))
        self.maca_cmaes_deterministic = bool(
            self.algo_args["algo"].get("maca_cmaes_deterministic", False)
        )
        self._cma_es = None
        self._cma_baseline_return = None

        # MACA critic does not use ValueNorm in this initial implementation.
        self.value_normalizer = None

    def _apply_warmup_lr(self):
        """Apply linear LR warmup for MACA."""
        if self.maca_warmup_epochs <= 0:
            return
        if self._maca_train_calls > self.maca_warmup_epochs:
            return

        scale = float(self._maca_train_calls) / float(self.maca_warmup_epochs)
        for agent_id in range(self.num_agents):
            target_lr = self._actor_base_lrs[agent_id] * scale
            for param_group in self.actor[agent_id].actor_optimizer.param_groups:
                param_group["lr"] = target_lr
        critic_lr = self._critic_base_lr * scale
        for param_group in self.critic.critic_optimizer.param_groups:
            param_group["lr"] = critic_lr

    @torch.no_grad()
    def _get_policy_probs(self):
        """Get policy probabilities for all (t, env, agent)."""
        probs_per_agent = []
        episode_length = self.algo_args["train"]["episode_length"]
        n_threads = self.algo_args["train"]["n_rollout_threads"]
        for agent_id in range(self.num_agents):
            policy_model = self.actor[agent_id].actor
            obs = self.actor_buffer[agent_id].obs
            rnn_states = self.actor_buffer[agent_id].rnn_states
            masks = self.actor_buffer[agent_id].masks
            avail = self.actor_buffer[agent_id].available_actions
            probs_list = []

            for t in range(episode_length + 1):
                obs_t = check(obs[t]).to(device=self.device, dtype=torch.float32)
                rnn_t = check(rnn_states[t]).to(device=self.device, dtype=torch.float32)
                mask_t = check(masks[t]).to(device=self.device, dtype=torch.float32)

                features = policy_model.base(obs_t)
                if policy_model.use_naive_recurrent_policy or policy_model.use_recurrent_policy:
                    features, _ = policy_model.rnn(features, rnn_t, mask_t)

                if avail is not None:
                    avail_t = check(avail[t]).to(device=self.device, dtype=torch.float32)
                else:
                    avail_t = None

                dist = policy_model.act.action_out(features, avail_t)
                probs_list.append(dist.probs)

            probs = torch.stack(probs_list, dim=0).reshape(episode_length + 1, n_threads, -1)
            probs_per_agent.append(probs)

        # (A, T+1, N, D) -> (T+1, N, A, D)
        probs = torch.stack(probs_per_agent, dim=2)
        return probs

    @torch.no_grad()
    def _prepare_maca_tensors(self, policy_probs=None):
        """Prepare tensors for MACA advantage/critic updates."""
        if policy_probs is None:
            policy_probs = self._get_policy_probs()  # (T+1, N, A, D)

        obs_agents = []
        actions_agents = []
        active_masks_agents = []
        for agent_id in range(self.num_agents):
            obs_agents.append(torch.from_numpy(self.actor_buffer[agent_id].obs))
            actions_agents.append(torch.from_numpy(self.actor_buffer[agent_id].actions))
            active_masks_agents.append(torch.from_numpy(self.actor_buffer[agent_id].active_masks[:-1]))

        obs = torch.stack(obs_agents, dim=2).to(device=self.device, dtype=torch.float32)  # (T+1, N, A, O)
        actions = torch.stack(actions_agents, dim=2).to(device=self.device, dtype=torch.float32)  # (T, N, A, 1)
        active_masks = torch.stack(active_masks_agents, dim=2).to(device=self.device, dtype=torch.float32)  # (T, N, A, 1)

        action_idx = actions.long().squeeze(-1)  # (T, N, A)
        action_onehot = F.one_hot(action_idx, num_classes=policy_probs.shape[-1]).float()  # (T, N, A, D)
        next_action_idx = torch.zeros_like(action_idx)
        next_action_idx[:-1] = action_idx[1:]
        next_action_idx[-1] = policy_probs[-1].argmax(dim=-1)
        next_action_onehot = F.one_hot(next_action_idx, num_classes=policy_probs.shape[-1]).float()

        # Rewards/masks from critic buffer (EP/FP compatible)
        rewards = torch.from_numpy(self.critic_buffer.rewards).to(device=self.device, dtype=torch.float32)
        masks = torch.from_numpy(self.critic_buffer.masks[1:]).to(device=self.device, dtype=torch.float32)
        if rewards.dim() == 4:
            rewards = rewards[:, :, 0, :]  # FP -> use team reward of first agent
        if masks.dim() == 4:
            masks = masks[:, :, 0, :]

        # Flatten transitions t in [0, T-1]
        obs_flat = obs[:-1].reshape(-1, self.num_agents, obs.shape[-1])
        next_obs_flat = obs[1:].reshape(-1, self.num_agents, obs.shape[-1])
        action_onehot_flat = action_onehot.reshape(-1, self.num_agents, action_onehot.shape[-1])
        policy_probs_flat = policy_probs[:-1].reshape(-1, self.num_agents, policy_probs.shape[-1])
        next_action_onehot_flat = next_action_onehot.reshape(-1, self.num_agents, action_onehot.shape[-1])
        rewards_flat = rewards.reshape(-1, 1)
        masks_flat = masks.reshape(-1, 1)

        return {
            "obs": obs,
            "obs_flat": obs_flat,
            "next_obs_flat": next_obs_flat,
            "action_onehot_flat": action_onehot_flat,
            "policy_probs_flat": policy_probs_flat,
            "next_action_onehot_flat": next_action_onehot_flat,
            "rewards_flat": rewards_flat,
            "masks_flat": masks_flat,
            "active_masks": active_masks,
        }

    @torch.no_grad()
    def _compute_maca_advantages(self, data, eta_vec=None):
        """Compute normalized MACA advantages per agent."""
        adv_flat, adv_info = self.critic.compute_maca_advantages(
            data["obs_flat"],
            data["action_onehot_flat"],
            data["policy_probs_flat"],
            eta_vec=eta_vec,
        )  # (B, A, 1)

        t = self.algo_args["train"]["episode_length"]
        n = self.algo_args["train"]["n_rollout_threads"]
        advantages = adv_flat.reshape(t, n, self.num_agents, 1)

        # Global normalization over alive agents.
        adv_np = advantages.detach().cpu().numpy()
        active_np = data["active_masks"].cpu().numpy()
        adv_np[active_np == 0.0] = np.nan
        mean_adv = np.nanmean(adv_np)
        std_adv = np.nanstd(adv_np)
        norm_adv = (advantages - mean_adv) / (std_adv + 1e-5)

        return norm_adv, adv_info

    def _save_actor_states(self):
        """Save actor/optimizer states for virtual updates."""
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
        """Restore actor/optimizer states after virtual updates."""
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
        """Estimate policy return for current actors.

        This is used by CMA-ES to score theta_{n+1} - theta_n improvements.
        """
        envs = self.eval_envs if self.eval_envs is not None else self.envs
        n_threads = (
            self.algo_args["eval"]["n_eval_rollout_threads"]
            if self.eval_envs is not None
            else self.algo_args["train"]["n_rollout_threads"]
        )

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

    def _virtual_actor_update(self, advantages):
        """Run actor updates once using provided advantages (in-place)."""
        if self.share_param:
            self.actor[0].share_param_train(
                self.actor_buffer,
                advantages.detach().cpu().numpy(),
                self.num_agents,
                "FP",
            )
        else:
            for agent_id in range(self.num_agents):
                agent_adv = advantages[:, :, agent_id].detach().cpu().numpy()
                self.actor[agent_id].train(
                    self.actor_buffer[agent_id],
                    agent_adv,
                    "FP",
                )

    def _maybe_run_cmaes(self, data):
        """Update eta parameters via CMA-ES and set best eta to critic."""
        if not self.maca_use_cmaes:
            return
        if self._maca_train_calls % self.maca_cmaes_every != 0:
            return
        if cma is None:
            raise ImportError("maca_use_cmaes=True but python package `cma` is not installed.")

        if self._cma_es is None:
            eta0 = self.critic.get_eta_vector().detach().cpu().numpy()
            self._cma_es = cma.CMAEvolutionStrategy(
                eta0,
                self.maca_cmaes_sigma0,
                {"popsize": self.maca_cmaes_popsize, "verbose": -9, "verb_disp": 0},
            )

        actor_snapshot = self._save_actor_states()
        r_before = self._estimate_policy_return(
            eval_episodes=self.maca_cmaes_eval_episodes,
            deterministic=self.maca_cmaes_deterministic,
        )

        candidates = self._cma_es.ask()
        fitnesses = []
        for eta_np in candidates:
            eta_t = torch.tensor(eta_np, dtype=torch.float32, device=self.device)
            self._restore_actor_states(actor_snapshot)
            advantages, _ = self._compute_maca_advantages(data, eta_vec=eta_t)
            self._virtual_actor_update(advantages)
            r_after = self._estimate_policy_return(
                eval_episodes=self.maca_cmaes_eval_episodes,
                deterministic=self.maca_cmaes_deterministic,
            )
            fitnesses.append(-(r_after - r_before))

        self._cma_es.tell(candidates, fitnesses)
        best_eta = self._cma_es.result.xbest
        if best_eta is None:
            best_eta = candidates[int(np.argmin(np.array(fitnesses)))]
        self.critic.set_eta_vector(torch.tensor(best_eta, dtype=torch.float32, device=self.device))
        self._restore_actor_states(actor_snapshot)

    def compute(self):
        """MACA handles value updates in train(); no return computation needed."""
        return

    def train(self):
        """Train MACA actor and critic."""
        self._maca_train_calls += 1
        self._apply_warmup_lr()
        actor_train_infos = []

        policy_probs = self._get_policy_probs()
        data = self._prepare_maca_tensors(policy_probs=policy_probs)
        self._maybe_run_cmaes(data)
        advantages, adv_info = self._compute_maca_advantages(data)

        # Actor update per agent with MACA advantages.
        if self.share_param:
            shared_actor_info = self.actor[0].share_param_train(
                self.actor_buffer,
                advantages.detach().cpu().numpy(),
                self.num_agents,
                "FP",
            )
            for _ in range(self.num_agents):
                actor_train_infos.append(shared_actor_info)
        else:
            for agent_id in range(self.num_agents):
                agent_adv = advantages[:, :, agent_id].detach().cpu().numpy()
                actor_train_info = self.actor[agent_id].train(
                    self.actor_buffer[agent_id],
                    agent_adv,
                    "FP",  # use provided normalized advantages as-is
                )
                actor_train_infos.append(actor_train_info)

        critic_train_info = self.critic.train(
            {
                "obs": data["obs_flat"],
                "action_onehot": data["action_onehot_flat"],
                "policy_probs": data["policy_probs_flat"],
                "rewards": data["rewards_flat"],
                "masks": data["masks_flat"],
                "next_obs": data["next_obs_flat"],
                "next_action_onehot": data["next_action_onehot_flat"],
            }
        )

        critic_train_info.update(adv_info)
        return actor_train_infos, critic_train_info
