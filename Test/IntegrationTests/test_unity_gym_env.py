import os

import numpy as np
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from PIL import Image
from Python.training.agents import unity_gym_env

IMAGE_DIR = "test_images"
os.makedirs(IMAGE_DIR, exist_ok=True)


def save_frame(frame, step):
    if frame is None:
        return
    # Some ML-Agents versions return channel-first (C, H, W).
    if frame.ndim == 3 and frame.shape[0] in (1, 3, 4) and frame.shape[0] != frame.shape[-1]:
        frame = np.transpose(frame, (1, 2, 0))
    Image.fromarray(frame).save(os.path.join(IMAGE_DIR, f"frame_{step:04d}.png"))


def main():
    print("Waiting for Unity Editor - press Play now ...")
    env = gym.make("pepper_greeting/PepperGreeting-v0", render_mode="rgb_array", worker_id=0, no_graphics=False)

    # Manual rollout: proves the interface works end-to-end
    # (reset -> step -> reset on done) against a real, live Unity session.
    # Screenshots now arrive automatically with every reset()/step() call via
    # info["screenshot"] (the CameraSensorComponent on PepperAgent, captured
    # in the same sensor pass as the vector obs/groundtruth)
    obs, info = env.reset(seed=42)
    print(f"Initial obs shape: {obs.shape}")
    print(f"Initial groundtruth: {info.get('groundtruth')}")
    save_frame(info.get("screenshot"), 0)

    for step in range(1, 21):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        save_frame(info.get("screenshot"), step)
        print(f"action={action} reward={reward:.3f} terminated={terminated}")
        print(f"obs={obs[0:5]}")
        print(f"groundtruth={info.get('groundtruth')}")  # all -1s unless CommManager is set to Baseline
        if terminated or truncated:
            obs, info = env.reset()
    print(f"Manual rollout OK. Frames saved to '{IMAGE_DIR}/'.\n")

    # render() still works too - it just returns the frame cached from the
    # most recent reset()/step() call, same one that landed in info["screenshot"].
    assert env.render() is not None, "render() should return the last screenshot"

    try:
        check_env(env)
        print("Environment passes all checks!")
    except Exception as e:
        print(f"Environment has issues: {e}")

    env.close()


if __name__ == "__main__":
    main()