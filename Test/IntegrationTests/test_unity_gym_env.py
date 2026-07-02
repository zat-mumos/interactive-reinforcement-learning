import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from Python.training.agents import unity_gym_env

def main():
    print("Waiting for Unity Editor - press Play now ...")
    env = gym.make("pepper_greeting/PepperGreeting-v0", worker_id=0, no_graphics=False)

    # Manual rollout: proves the interface works end-to-end
    # (reset -> step -> reset on done) against a real, live Unity session.
    obs, info = env.reset(seed=42)
    print(f"Initial obs shape: {obs.shape}")
    for _ in range(20):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"action={action} reward={reward:.3f} terminated={terminated}")
        if terminated or truncated:
            obs, info = env.reset()
    print("Manual rollout OK.\n")

    try:
        check_env(env)
        print("Environment passes all checks!")
    except Exception as e:
        print(f"Environment has issues: {e}")

    env.close()


if __name__ == "__main__":
    main()