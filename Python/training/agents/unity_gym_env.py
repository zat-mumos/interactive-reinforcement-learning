from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.base_env import ActionTuple

# Order matches the AddObservation() in PepperAgent.WriteGroundTruth().
# Only works for Baseline (autonomous reward)
# for Keyboard/VR runs every field below will be -1
GROUNDTRUTH_FIELDS = [
    "npc_task_id",
    "correct_action",                   # int - PepperController.AgentAction that would be rewarded
    "distance",
    "wrist_height_true",                # noiseless version of the value fed to the policy
    "wrist_to_core_true",               # noiseless version of the value fed to the policy
    "pepper_state",                     # int - PepperController.PepperState
    "npc_state",                       # int - NPCController.NPCState
    "episode",
]


class PepperGreetingGymEnv(gym.Env):
    """
    Gymnasium wrapper around the 'PepperGreeting' Unity behavior.
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
            self,
            unity_build_path: Optional[str] = None,
            worker_id: int = 0,
            time_scale: float = 20.0,
            no_graphics: bool = False,
            seed: int = 0,
            behavior_name: Optional[str] = None,
            timeout_wait: int = 180,
            render_mode: Optional[str] = None,
    ):
        # render_mode is stored (per the Gymnasium convention) even though
        # Unity renders itself / runs headless
        assert render_mode is None or render_mode == "rgb_array"
        self.render_mode = render_mode

        self._engine_channel = EngineConfigurationChannel()
        self._engine_channel.set_configuration_parameters(
            time_scale=time_scale,
            target_frame_rate=60,
            capture_frame_rate=60,
        )
        self._env_params_channel = EnvironmentParametersChannel()
        self._env_params_channel.set_float_parameter("npc_seed", float(seed))

        self._env = UnityEnvironment(
            file_name=unity_build_path,
            side_channels=[self._engine_channel, self._env_params_channel],
            no_graphics=no_graphics,
            worker_id=worker_id,
            timeout_wait=timeout_wait,
        )
        self._env.reset()

        self._behavior_name = behavior_name or list(self._env.behavior_specs.keys())[0]
        spec = self._env.behavior_specs[self._behavior_name]

        # Observation space: the agent's single vector observation (obs[0]).
        # Unaffected by the ground-truth sensor (obs[1]) or the screenshot
        # sensor (obs[2], only present in the scene when render_mode ==
        # "rgb_array" is expected
        #
        # IMPORTANT: ML-Agents sorts ALL sensors alphabetically by sensor name
        obs_shape = spec.observation_specs[0].shape
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float32
        )

        # Action space: assumes a single discrete branch, matching
        # train.py's ActionTuple().add_discrete(np.array([[action]]))
        n_actions = spec.action_spec.discrete_branches[0]
        self.action_space = spaces.Discrete(n_actions)

        self._current_obs = None
        self._last_frame = None

    def _get_obs(self, decision_steps):
        # Convert a Unity DecisionSteps batch into a Gymnasium observation
        return decision_steps.obs[0][0].astype(np.float32)

    def _get_groundtruth(self, steps):
        # obs[1] is the second sensor (GroundTruthSensorComponent). It's written
        # in the same CollectObservations pass as obs[0], so it's guaranteed to
        # correspond to this exact observation
        # Only meaningful for Baseline runs; other modes will be all -1.

        if len(steps.obs) < 2:
            return None
        raw = steps.obs[1][0]
        return dict(zip(GROUNDTRUTH_FIELDS, raw.tolist()))

    def _get_frame(self, steps):

        if self.render_mode != "rgb_array" or len(steps.obs) < 3:
            return None
        raw = steps.obs[2][0]                  # float32 in [0, 1], axis order not guaranteed
        if raw.ndim == 3 and raw.shape[0] in (1, 3, 4) and raw.shape[0] != raw.shape[-1]:
            raw = np.transpose(raw, (1, 2, 0))  # channel-first -> channel-last
        return (raw * 255).astype(np.uint8)

    def _get_info(self, steps):
        info = {}

        gt = self._get_groundtruth(steps)
        if gt is not None:
            info["groundtruth"] = gt

        frame = self._get_frame(steps)
        if frame is not None:
            info["screenshot"] = frame
            self._last_frame = frame

        return info

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._env_params_channel.set_float_parameter("npc_seed", float(seed))

        self._env.reset()
        decision_steps, _ = self._env.get_steps(self._behavior_name)
        if len(decision_steps) == 0:
            raise RuntimeError("No agents found after reset().")

        self._current_obs = self._get_obs(decision_steps)
        info = self._get_info(decision_steps)
        return self._current_obs, info

    def step(self, action):
        action_tuple = ActionTuple()
        action_tuple.add_discrete(np.array([[action]]))
        self._env.set_actions(self._behavior_name, action_tuple)
        self._env.step()

        decision_steps, terminal_steps = self._env.get_steps(self._behavior_name)

        if len(terminal_steps) > 0:
            reward = float(terminal_steps.reward[0])
            terminated = True
            truncated = False
            # Unity gives no "next" observation once an episode ends;
            observation = self._current_obs
            info = self._get_info(terminal_steps)
        else:
            reward = float(decision_steps.reward[0])
            terminated = False
            truncated = False
            observation = self._get_obs(decision_steps)
            self._current_obs = observation
            info = self._get_info(decision_steps)

        return observation, reward, terminated, truncated, info

    def render(self):
        # Returns whatever screenshot came back with the most recent
        # step()/reset() call - only populated when render_mode == "rgb_array".
        if self.render_mode != "rgb_array":
            return None
        return self._last_frame

    def close(self):
        self._env.close()


# Register the environment so it can be created with gym.make()
gym.register(
    id="pepper_greeting/PepperGreeting-v0",
    entry_point=PepperGreetingGymEnv,
)