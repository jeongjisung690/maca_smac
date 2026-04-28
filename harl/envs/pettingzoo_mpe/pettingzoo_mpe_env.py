import copy
import importlib
import logging
import numpy as np
import supersuit as ss

logging.basicConfig()
logging.getLogger().setLevel(logging.ERROR)


class PettingZooMPEEnv:
    def __init__(self, args):
        self.args = copy.deepcopy(args)
        self.scenario = args["scenario"]
        del self.args["scenario"]
        self.discrete = True
        if (
            "continuous_actions" in self.args
            and self.args["continuous_actions"] == True
        ):
            self.discrete = False
        if "max_cycles" in self.args:
            self.max_cycles = self.args["max_cycles"]
            self.args["max_cycles"] += 1
        else:
            self.max_cycles = 25
            self.args["max_cycles"] = 26
        self.cur_step = 0
        self.module, self.scenario = self._import_scenario_module(self.scenario)
        self.env = ss.pad_action_space_v0(
            ss.pad_observations_v0(self.module.parallel_env(**self.args))
        )
        self.env.reset()
        self.n_agents = self.env.num_agents
        self.agents = self.env.agents
        self.share_observation_space = self.repeat(self.env.state_space)
        self.observation_space = self.unwrap(self.env.observation_spaces)
        self.action_space = self.unwrap(self.env.action_spaces)
        self._seed = 0

    def step(self, actions):
        """
        return local_obs, global_state, rewards, dones, infos, available_actions
        """
        if self.discrete:
            step_result = self.env.step(self.wrap(actions.flatten()))
        else:
            step_result = self.env.step(self.wrap(actions))
        # PettingZoo parallel API:
        # old: obs, rewards, dones, infos
        # new: obs, rewards, terminations, truncations, infos
        if len(step_result) == 4:
            obs, rew, dones, info = step_result
            term = dones
            trunc = {agent: False for agent in self.agents}
        else:
            obs, rew, term, trunc, info = step_result
        self.cur_step += 1
        if self.cur_step == self.max_cycles:
            trunc = {agent: True for agent in self.agents}
            for agent in self.agents:
                info[agent]["bad_transition"] = True
        dones = {agent: term[agent] or trunc[agent] for agent in self.agents}
        s_obs = self.repeat(self.env.state())
        total_reward = sum([rew[agent] for agent in self.agents])
        rewards = [[total_reward]] * self.n_agents
        return (
            self.unwrap(obs),
            s_obs,
            rewards,
            self.unwrap(dones),
            self.unwrap(info),
            self.get_avail_actions(),
        )

    def reset(self):
        """Returns initial observations and states"""
        self._seed += 1
        self.cur_step = 0
        reset_result = self.env.reset(seed=self._seed)
        # Newer PettingZoo parallel API returns (obs_dict, info_dict).
        obs_dict = reset_result[0] if isinstance(reset_result, tuple) else reset_result
        obs = self.unwrap(obs_dict)
        s_obs = self.repeat(self.env.state())
        return obs, s_obs, self.get_avail_actions()

    def get_avail_actions(self):
        if self.discrete:
            avail_actions = []
            for agent_id in range(self.n_agents):
                avail_agent = self.get_avail_agent_actions(agent_id)
                avail_actions.append(avail_agent)
            return avail_actions
        else:
            return None

    def get_avail_agent_actions(self, agent_id):
        """Returns the available actions for agent_id"""
        return [1] * self.action_space[agent_id].n

    def render(self):
        self.env.render()

    def close(self):
        self.env.close()

    def seed(self, seed):
        self._seed = seed

    def wrap(self, l):
        d = {}
        for i, agent in enumerate(self.agents):
            d[agent] = l[i]
        return d

    def unwrap(self, d):
        l = []
        for agent in self.agents:
            l.append(d[agent])
        return l

    def repeat(self, a):
        return [a for _ in range(self.n_agents)]

    @staticmethod
    def _import_scenario_module(scenario):
        # Try the user-specified scenario first, then compatibility aliases.
        alias_pairs = {
            "simple_v2": "simple_v3",
            "simple_spread_v2": "simple_spread_v3",
            "simple_reference_v2": "simple_reference_v3",
            "simple_speaker_listener_v3": "simple_speaker_listener_v4",
        }
        reverse_alias_pairs = {v: k for k, v in alias_pairs.items()}

        candidates = [scenario]
        if scenario in alias_pairs:
            candidates.append(alias_pairs[scenario])
        if scenario in reverse_alias_pairs:
            candidates.append(reverse_alias_pairs[scenario])

        for cand in candidates:
            try:
                return importlib.import_module("pettingzoo.mpe." + cand), cand
            except ModuleNotFoundError:
                pass
            try:
                # PettingZoo>=1.24 moved MPE to the standalone `mpe2` package.
                return importlib.import_module("mpe2." + cand), cand
            except ModuleNotFoundError:
                pass

        raise ModuleNotFoundError(
            f"Cannot import MPE scenario from candidates={candidates} "
            "in either pettingzoo.mpe or mpe2."
        )
