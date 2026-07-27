import io
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from PIL import Image

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.base_env import ActionTuple
from Python.training.agents.screenshot_side_channel import ScreenshotSideChannel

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

        # On-demand screenshots - adds zero overhead unless requested.
        self._screenshot_channel = ScreenshotSideChannel()

        self._env = UnityEnvironment(
            file_name=unity_build_path,
            side_channels=[self._engine_channel, self._env_params_channel, self._screenshot_channel],
            no_graphics=no_graphics,
            worker_id=worker_id,
            timeout_wait=timeout_wait,
        )
        self._env.reset()

        self._behavior_name = behavior_name or list(self._env.behavior_specs.keys())[0]
        spec = self._env.behavior_specs[self._behavior_name]

        # Observation space: the agent's single vector observation (obs[0]).
        # Unaffected by the ground-truth sensor, which lives at obs[1].
        obs_shape = spec.observation_specs[0].shape
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float32
        )

        # Action space: assumes a single discrete branch, matching
        # train.py's ActionTuple().add_discrete(np.array([[action]]))
        n_actions = spec.action_spec.discrete_branches[0]
        self.action_space = spaces.Discrete(n_actions)

        self._current_obs = None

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

    def _get_info(self, steps):
        gt = self._get_groundtruth(steps)
        return {"groundtruth": gt} if gt is not None else {}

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

    def request_screenshot(self):
        # Queue a screenshot request. Call this before the next step()/reset()
        # the request is only sent/answered during that exchange
        self._screenshot_channel.request_screenshot()

    def render(self):
        # Returns the most recently received screenshot as an (H, W, 3)
        if self.render_mode != "rgb_array":
            return None

        png_bytes = self._screenshot_channel.get_screenshot_bytes()
        if png_bytes is None:
            return None

        image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        return np.array(image, dtype=np.uint8)

    def close(self):
        self._env.close()


# Register the environment so it can be created with gym.make()
gym.register(
    id="pepper_greeting/PepperGreeting-v0",
    entry_point=PepperGreetingGymEnv,
)
