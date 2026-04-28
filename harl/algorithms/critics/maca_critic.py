"""MACA critic implementation."""

import numpy as np
import torch
import torch.nn as nn

from harl.models.value_function_models.maca_net import MACANet
from harl.utils.envs_tools import check
from harl.utils.models_tools import get_grad_norm, update_linear_schedule


class MACACritic:
    """Transformer critic for MACA.

    This class learns Q(s,a) and multi-level baselines used by MACA advantages.
    """

    def __init__(self, args, obs_space, num_agents, action_dim, device=torch.device("cpu")):
        self.args = args
        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)

        self.num_agents = num_agents
        self.action_dim = action_dim

        self.gamma = args["gamma"]
        self.critic_epoch = args["critic_epoch"]
        self.critic_num_mini_batch = args["critic_num_mini_batch"]
        self.v_loss_coef = args.get("maca_v_loss_coef", args["value_loss_coef"])
        self.q_loss_coef = args.get("maca_q_loss_coef", 1.0)
        self.max_grad_norm = args["max_grad_norm"]
        self.use_max_grad_norm = args["use_max_grad_norm"]

        self.critic_lr = args["critic_lr"]
        self.opti_eps = args["opti_eps"]
        self.weight_decay = args["weight_decay"]
        self.betas = tuple(args.get("betas", [0.9, 0.999]))

        sigma_mode = args.get("maca_sigma_mode", "")
        if sigma_mode == "inverse_n":
            self.maca_corr_threshold = 1.0 / float(num_agents)
        else:
            corr_threshold = args.get("maca_corr_threshold", None)
            if isinstance(corr_threshold, str) and corr_threshold == "1/n":
                self.maca_corr_threshold = 1.0 / float(num_agents)
            elif corr_threshold is None:
                self.maca_corr_threshold = 1.0 / float(num_agents)
            else:
                self.maca_corr_threshold = float(corr_threshold)
        self.maca_use_cmaes = bool(args.get("maca_use_cmaes", False))
        self.maca_psi = torch.tensor(args["maca_psi"], dtype=torch.float32, device=device)
        psi_sum = torch.sum(self.maca_psi).item()
        if abs(psi_sum - 1.0) > 1e-6:
            raise ValueError(f"maca_psi must sum to 1.0, got {psi_sum}")

        obs_dim = obs_space.shape[0]
        self.critic = MACANet(args, obs_dim, num_agents, action_dim, device)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=self.critic_lr,
            eps=self.opti_eps,
            betas=self.betas,
            weight_decay=self.weight_decay,
        )

    def eta_dim(self):
        return self.critic.eta_dim()

    def get_eta_vector(self):
        return self.critic.get_eta_vector()

    def set_eta_vector(self, eta_vec):
        self.critic.set_eta_vector(eta_vec)

    def lr_decay(self, episode, episodes):
        """Linear LR decay."""
        update_linear_schedule(self.critic_optimizer, episode, episodes, self.critic_lr)

    @torch.no_grad()
    def get_values(self, cent_obs, rnn_states_critic, masks):
        """Compatibility function for HARL base runner.

        MACA does not use rollout-time scalar V estimates, so we return zeros.
        """
        cent_obs = check(cent_obs).to(**self.tpdv)
        zeros = torch.zeros((cent_obs.shape[0], 1), dtype=torch.float32, device=self.device)
        return zeros, check(rnn_states_critic).to(**self.tpdv)

    @staticmethod
    def _attention_rollout(attn_list):
        """Compute attention rollout (Abnar & Zuidema, 2020).

        Args:
            attn_list: list of tensors [(B, H, A, A), ...]
        Returns:
            rollout: (B, A, A)
        """
        batch_size, _, n_agent, _ = attn_list[0].shape
        rollout = torch.eye(n_agent, device=attn_list[0].device).unsqueeze(0).repeat(batch_size, 1, 1)

        for attn in attn_list:
            attn_mean = attn.mean(dim=1)
            attn_aug = attn_mean + torch.eye(n_agent, device=attn_mean.device).unsqueeze(0)
            attn_aug = attn_aug / attn_aug.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            rollout = torch.bmm(attn_aug, rollout)

        return rollout

    def _build_corr_mask(self, attn_rollout):
        """Build CorrSet masks from attention rollout.

        Returns mask with shape (B, A, A), where mask[b, i, j] indicates j in C_i.
        """
        corr_mask = attn_rollout >= self.maca_corr_threshold
        batch_size, n_agent, _ = corr_mask.shape
        eye = torch.eye(n_agent, device=corr_mask.device).unsqueeze(0).repeat(batch_size, 1, 1).bool()
        corr_mask = corr_mask | eye
        return corr_mask

    def _build_baselines(self, z_s, action_onehot, policy_probs, corr_mask):
        """Build b_jnt, b_ind, b_cor and q_taken.

        Args:
            z_s: (B, E)
            action_onehot: (B, A, D)
            policy_probs: (B, A, D)
            corr_mask: (B, A, A)
        """
        batch_size, n_agent, _ = action_onehot.shape

        q_taken = self.critic.q_from_state_action_dist(z_s, action_onehot)
        b_jnt = self.critic.q_from_state_action_dist(z_s, policy_probs)

        # Individual baseline: only agent i marginalized.
        ind_action_dist = action_onehot.unsqueeze(1).repeat(1, n_agent, 1, 1)
        idx = torch.arange(n_agent, device=action_onehot.device)
        ind_action_dist[:, idx, idx, :] = policy_probs[:, idx, :]
        b_ind = self.critic.q_from_state_action_dist(
            z_s.unsqueeze(1).repeat(1, n_agent, 1).reshape(batch_size * n_agent, -1),
            ind_action_dist.reshape(batch_size * n_agent, n_agent, self.action_dim),
        ).reshape(batch_size, n_agent, 1)

        # CorrSet baseline: agents in C_i marginalized.
        cor_action_dist = action_onehot.unsqueeze(1).repeat(1, n_agent, 1, 1)
        policy_expand = policy_probs.unsqueeze(1).repeat(1, n_agent, 1, 1)
        cor_action_dist = torch.where(corr_mask.unsqueeze(-1), policy_expand, cor_action_dist)
        b_cor = self.critic.q_from_state_action_dist(
            z_s.unsqueeze(1).repeat(1, n_agent, 1).reshape(batch_size * n_agent, -1),
            cor_action_dist.reshape(batch_size * n_agent, n_agent, self.action_dim),
        ).reshape(batch_size, n_agent, 1)

        return q_taken, b_jnt, b_ind, b_cor

    def compute_maca_advantages(self, obs, action_onehot, policy_probs, eta_vec=None):
        """Compute MACA advantages.

        Args:
            obs: (B, A, O)
            action_onehot: (B, A, D)
            policy_probs: (B, A, D)
        Returns:
            advantages: (B, A, 1)
            extra: dict for logging
        """
        z_s, attn_list = self.critic.encode(obs)
        attn_rollout = self._attention_rollout(attn_list)
        corr_mask = self._build_corr_mask(attn_rollout)

        q_taken, b_jnt, b_ind, b_cor = self._build_baselines(
            z_s, action_onehot, policy_probs, corr_mask
        )

        if self.maca_use_cmaes:
            psi = self.critic.compute_psi(z_s, eta_vec=eta_vec)  # (B, 3)
        else:
            psi = self.maca_psi.unsqueeze(0).repeat(z_s.shape[0], 1)

        b_maca = (
            psi[:, 0].view(-1, 1, 1) * b_jnt.unsqueeze(1)
            + psi[:, 1].view(-1, 1, 1) * b_ind
            + psi[:, 2].view(-1, 1, 1) * b_cor
        )
        adv = q_taken.unsqueeze(1) - b_maca

        corr_size = corr_mask.float().sum(dim=-1).mean()
        extra = {
            "q_taken": q_taken.mean().item(),
            "b_jnt": b_jnt.mean().item(),
            "b_ind": b_ind.mean().item(),
            "b_cor": b_cor.mean().item(),
            "corr_size": corr_size.item(),
            "psi_jnt": psi[:, 0].mean().item(),
            "psi_ind": psi[:, 1].mean().item(),
            "psi_cor": psi[:, 2].mean().item(),
        }
        return adv, extra

    def update(self, sample):
        """Update critic from mini-batch."""
        obs, action_onehot, policy_probs, rewards, masks, next_obs, next_action_onehot = sample

        obs = check(obs).to(**self.tpdv)
        action_onehot = check(action_onehot).to(**self.tpdv)
        policy_probs = check(policy_probs).to(**self.tpdv)
        rewards = check(rewards).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        next_obs = check(next_obs).to(**self.tpdv)
        next_action_onehot = check(next_action_onehot).to(**self.tpdv)

        z_s, attn_list = self.critic.encode(obs)
        attn_rollout = self._attention_rollout(attn_list)
        corr_mask = self._build_corr_mask(attn_rollout)

        q_taken, b_jnt, _, _ = self._build_baselines(z_s, action_onehot, policy_probs, corr_mask)

        with torch.no_grad():
            z_s_next, _ = self.critic.encode(next_obs)
            q_next = self.critic.q_from_state_action_dist(z_s_next, next_action_onehot)
            target = rewards + self.gamma * masks * q_next

        q_loss = ((q_taken - target) ** 2).mean()
        v_loss = ((b_jnt - target) ** 2).mean()
        loss = self.q_loss_coef * q_loss + self.v_loss_coef * v_loss

        self.critic_optimizer.zero_grad()
        loss.backward()

        if self.use_max_grad_norm:
            critic_grad_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        else:
            critic_grad_norm = get_grad_norm(self.critic.parameters())

        self.critic_optimizer.step()

        info = {
            "critic_loss": loss.item(),
            "q_loss": q_loss.item(),
            "v_loss": v_loss.item(),
            "q_loss_coef": float(self.q_loss_coef),
            "v_loss_coef": float(self.v_loss_coef),
            "critic_grad_norm": float(critic_grad_norm),
        }
        return info

    def train(self, data):
        """Train critic from rollout tensors.

        Args:
            data: dict with flattened tensors.
        Returns:
            train_info dict.
        """
        batch_size = data["obs"].shape[0]
        mini_batch_size = max(1, batch_size // self.critic_num_mini_batch)

        train_info = {
            "critic_loss": 0.0,
            "q_loss": 0.0,
            "v_loss": 0.0,
            "critic_grad_norm": 0.0,
        }

        num_updates = 0
        for _ in range(self.critic_epoch):
            perm = torch.randperm(batch_size, device=self.device)
            for start in range(0, batch_size, mini_batch_size):
                end = min(start + mini_batch_size, batch_size)
                idx = perm[start:end]
                if idx.numel() == 0:
                    continue

                sample = (
                    data["obs"][idx],
                    data["action_onehot"][idx],
                    data["policy_probs"][idx],
                    data["rewards"][idx],
                    data["masks"][idx],
                    data["next_obs"][idx],
                    data["next_action_onehot"][idx],
                )
                info = self.update(sample)
                for k in train_info:
                    train_info[k] += info[k]
                num_updates += 1

        if num_updates > 0:
            for k in train_info:
                train_info[k] /= num_updates

        return train_info

    def prep_training(self):
        self.critic.train()

    def prep_rollout(self):
        self.critic.eval()
