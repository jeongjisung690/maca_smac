"""MACA transformer-based critic network.

This module implements a lightweight transformer encoder inspired by:
- PKU-MARL/Multi-Agent-Transformer
- karpathy/nanoGPT
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from harl.utils.models_tools import get_init_method, init


def _get_activation(name):
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported MACA activation: {name}")


class MACASelfAttention(nn.Module):
    """Multi-head self-attention that can return attention maps."""

    def __init__(self, embd_dim, num_heads, initialization_method, bias=True):
        super().__init__()
        assert embd_dim % num_heads == 0
        self.embd_dim = embd_dim
        self.num_heads = num_heads
        self.head_dim = embd_dim // num_heads
        init_method = get_init_method(initialization_method)

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        self.key = init_(nn.Linear(embd_dim, embd_dim, bias=bias))
        self.query = init_(nn.Linear(embd_dim, embd_dim, bias=bias))
        self.value = init_(nn.Linear(embd_dim, embd_dim, bias=bias))
        self.proj = init_(nn.Linear(embd_dim, embd_dim, bias=bias))

    def forward(self, x):
        batch_size, n_agent, _ = x.shape
        k = self.key(x).view(batch_size, n_agent, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.query(x).view(batch_size, n_agent, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(batch_size, n_agent, self.num_heads, self.head_dim).transpose(1, 2)

        attn_logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(attn_logits, dim=-1)

        y = attn @ v
        y = y.transpose(1, 2).contiguous().view(batch_size, n_agent, self.embd_dim)
        y = self.proj(y)
        return y, attn


class MACAEncodeBlock(nn.Module):
    """Transformer encoder block that exposes attention maps."""

    def __init__(self, embd_dim, num_heads, initialization_method, activation_fn="gelu", bias=True):
        super().__init__()
        self.ln_1 = nn.LayerNorm(embd_dim)
        self.ln_2 = nn.LayerNorm(embd_dim)
        self.attn = MACASelfAttention(embd_dim, num_heads, initialization_method, bias=bias)

        init_method = get_init_method(initialization_method)
        gain = nn.init.calculate_gain("relu")

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)

        self.mlp_fc1 = init_(nn.Linear(embd_dim, embd_dim, bias=bias))
        self.mlp_act = _get_activation(activation_fn)
        self.mlp_fc2 = init(nn.Linear(embd_dim, embd_dim, bias=bias), init_method, lambda x: nn.init.constant_(x, 0))

    def forward(self, x):
        attn_out, attn = self.attn(x)
        x = self.ln_1(x + attn_out)
        x = self.ln_2(x + self.mlp_fc2(self.mlp_act(self.mlp_fc1(x))))
        return x, attn


class MACANet(nn.Module):
    """Transformer-based Q approximator for MACA."""

    def __init__(self, args, obs_dim, n_agent, action_dim, device=torch.device("cpu")):
        super().__init__()
        self.n_agent = n_agent
        self.action_dim = action_dim
        self.obs_dim = obs_dim
        self.tpdv = dict(dtype=torch.float32, device=device)

        self.embd_dim = args["maca_n_embd"]
        self.n_block = args["maca_n_block"]
        self.n_head = args["maca_n_head"]
        self.zs_dim = args.get("maca_zs_dim", self.embd_dim)
        self.critic_hidden_sizes = args.get("critic_hidden_sizes", args.get("hidden_sizes", [64, 64, 64]))
        self.maca_activation_fn = args.get("maca_activation_fn", "gelu")
        self.maca_bias = args.get("maca_bias", True)
        self.maca_weight_init = args.get("maca_weight_init", "default")
        initialization_method = args["initialization_method"]

        init_method = get_init_method(initialization_method)
        gain = nn.init.calculate_gain("relu")

        def init_activate(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)

        def init_linear(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        self.obs_encoder = nn.Sequential(
            nn.LayerNorm(obs_dim),
            init_activate(nn.Linear(obs_dim, self.embd_dim, bias=self.maca_bias)),
            _get_activation(self.maca_activation_fn),
        )
        self.pre_ln = nn.LayerNorm(self.embd_dim)
        self.blocks = nn.ModuleList(
            [
                MACAEncodeBlock(
                    self.embd_dim,
                    self.n_head,
                    initialization_method,
                    activation_fn=self.maca_activation_fn,
                    bias=self.maca_bias,
                )
                for _ in range(self.n_block)
            ]
        )

        state_mlp_layers = []
        in_dim = self.embd_dim
        for hidden_dim in self.critic_hidden_sizes:
            state_mlp_layers.extend(
                [
                    init_activate(nn.Linear(in_dim, hidden_dim, bias=self.maca_bias)),
                    _get_activation(self.maca_activation_fn),
                    nn.LayerNorm(hidden_dim),
                ]
            )
            in_dim = hidden_dim
        state_mlp_layers.extend(
            [
                init_activate(nn.Linear(in_dim, self.zs_dim, bias=self.maca_bias)),
                _get_activation(self.maca_activation_fn),
                nn.LayerNorm(self.zs_dim),
            ]
        )
        self.state_head = nn.Sequential(*state_mlp_layers)
        self.psi_head = init_linear(nn.Linear(self.zs_dim, 3, bias=True))
        # Q head for Q(s, a_taken) TD learning.
        self.q_head = init_linear(
            nn.Linear(self.zs_dim + self.n_agent * self.action_dim, 1, bias=self.maca_bias)
        )
        # Baseline head for counterfactual Lin(z_s, pi_bar^G) estimation.
        self.b_head = init_linear(
            nn.Linear(self.zs_dim + self.n_agent * self.action_dim, 1, bias=self.maca_bias)
        )

        if self.maca_weight_init.lower() == "tfixup":
            self._apply_tfixup_init()

        self.to(device)

    def _apply_tfixup_init(self):
        """Apply T-Fixup-style initialization for encoder blocks.

        We use Xavier init, then scale residual branch weights by 0.67 * L^(-1/4)
        for encoder attention/MLP, where L is the number of encoder layers.
        """
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

        scale = 0.67 * (float(self.n_block) ** (-0.25))
        for block in self.blocks:
            block.attn.value.weight.data.mul_(scale)
            block.attn.proj.weight.data.mul_(scale)
            block.mlp_fc1.weight.data.mul_(scale)
            block.mlp_fc2.weight.data.mul_(scale)

    def encode(self, obs):
        """Encode per-agent observations."""
        obs = obs.to(**self.tpdv)
        x = self.obs_encoder(obs)
        x = self.pre_ln(x)

        attn_list = []
        for block in self.blocks:
            x, attn = block(x)
            attn_list.append(attn)

        z_s = self.state_head(x.mean(dim=1))
        return z_s, attn_list

    def q_from_state_action_dist(self, z_s, action_dist):
        """Compute Q from encoded state and per-agent action distributions."""
        action_flat = action_dist.reshape(action_dist.shape[0], -1)
        q_in = torch.cat([z_s, action_flat], dim=-1)
        q = self.q_head(q_in)
        return q

    def b_from_state_action_dist(self, z_s, action_dist):
        """Compute counterfactual baseline from encoded state and action distributions."""
        action_flat = action_dist.reshape(action_dist.shape[0], -1)
        b_in = torch.cat([z_s, action_flat], dim=-1)
        b = self.b_head(b_in)
        return b

    def eta_dim(self):
        """Get dimension of eta parameters used by CMA-ES."""
        return self.psi_head.weight.numel() + self.psi_head.bias.numel()

    def get_eta_vector(self):
        """Flatten psi-head parameters into eta vector."""
        return torch.cat(
            [
                self.psi_head.weight.detach().reshape(-1),
                self.psi_head.bias.detach().reshape(-1),
            ],
            dim=0,
        )

    def set_eta_vector(self, eta_vec):
        """Set psi-head parameters from a flattened eta vector."""
        eta_vec = eta_vec.to(**self.tpdv)
        weight_numel = self.psi_head.weight.numel()
        weight_flat = eta_vec[:weight_numel]
        bias_flat = eta_vec[weight_numel : weight_numel + self.psi_head.bias.numel()]
        self.psi_head.weight.data.copy_(weight_flat.view_as(self.psi_head.weight))
        self.psi_head.bias.data.copy_(bias_flat.view_as(self.psi_head.bias))

    def compute_psi(self, z_s, eta_vec=None):
        """Compute state-dependent mixture coefficients psi.

        Args:
            z_s: (batch, zs_dim)
            eta_vec: optional flattened eta vector to override current psi_head params.
        Returns:
            psi: (batch, 3), rows sum to 1.
        """
        if eta_vec is None:
            logits = self.psi_head(z_s)
        else:
            eta_vec = eta_vec.to(**self.tpdv)
            weight_numel = self.psi_head.weight.numel()
            weight = eta_vec[:weight_numel].view_as(self.psi_head.weight)
            bias = eta_vec[weight_numel : weight_numel + self.psi_head.bias.numel()].view_as(
                self.psi_head.bias
            )
            logits = F.linear(z_s, weight, bias)
        return F.softmax(logits, dim=-1)

    def forward(self, obs, action_dist):
        z_s, attn_list = self.encode(obs)
        q = self.q_from_state_action_dist(z_s, action_dist)
        return q, attn_list
