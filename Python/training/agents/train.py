import torch
import numpy as np
import os
import time
from datetime import datetime
from collections import deque
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.base_env import ActionTuple
from multiprocessing import Pool, cpu_count
import multiprocessing
import sys

from utils import (
    load_config, find_config_files, AccuracyTracker,
    save_rewards_to_file, save_accuracy_to_file,
    load_rewards_from_csv, load_accuracy_from_csv,
    plot_training_results, plot_accuracy, plot_all_runs_comparison,
    REWARD_POSITIVE_THRESHOLD, REWARD_NEGATIVE_THRESHOLD,
)


ALGORITHMS = {
    'ppo': lambda: __import__('algorithms.ppo', fromlist=['PPOAgent']).PPOAgent
}

# ALGORITHMS = {
#     'ppo': lambda: __import__('algorithms.ppo', fromlist=['PPOAgent']).PPOAgent,
#     'a2c': lambda: __import__('algorithms.a2c', fromlist=['A2CAgent']).A2CAgent,
#     'dqn': lambda: __import__('algorithms.dqn', fromlist=['DQNAgent']).DQNAgent,
# }


MAX_PARALLEL = 5  # ← change this to whatever you want

WORKER_START_DELAY = 5  # seconds between each worker launch

def set_global_seeds(seed):
    import random
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True # Forces deterministic algorithms
    torch.backends.cudnn.benchmark = False

def train_worker(args):
    """Wrapper so each process gets a unique worker_id for its Unity port."""
    #config_file, worker_id, shared_steps, total_max_steps, lock = args
    config_file, worker_id = args
    delay = worker_id * WORKER_START_DELAY
    if delay > 0:
        time.sleep(delay)
    # return train(config_file, worker_id, shared_steps, total_max_steps, lock)
    return train(config_file, worker_id)


#def train(config_path, worker_id, shared_steps, total_max_steps, lock):

def train(config_path = "../../configs/config1", worker_id = 0):
    UNITY_BUILD_PATH = "../../../Data/Build/InteractiveRL.exe"
    # UNITY_BUILD_PATH = None

    RESUME_FROM = None
    RESUME_CSV = None
    RESUME_ACCURACY_CSV = None
    # RESUME_FROM         = "training_logs/run_.../ppo_model_final.pt"
    # RESUME_CSV          = "training_logs/run_.../rewards_final.csv"
    # RESUME_ACCURACY_CSV = "training_logs/run_.../accuracy_final.csv"

    cfg = load_config(config_path)
    run_seed = cfg.get('reproducibility', {}).get('seed', 41)
    set_global_seeds(run_seed)
    behavior_cfg = cfg['behaviors']['PepperGreeting']
    hp = behavior_cfg['hyperparameters']
    env_cfg = cfg['env_settings']
    engine_cfg = cfg['engine_settings']

    max_total_steps = behavior_cfg['max_steps']
    ROLLOUT_STEPS = behavior_cfg['rollout_steps']
    ENTROPY_END = hp['entropy_end']

    # Connect to Unity
    channel = EngineConfigurationChannel()
    channel.set_configuration_parameters(
        time_scale=engine_cfg['time_scale'],
        target_frame_rate=-1,
        capture_frame_rate=60,
    )
    env_params_channel = EnvironmentParametersChannel()
    env_params_channel.set_float_parameter("npc_seed", float(run_seed))

    env = UnityEnvironment(
        file_name=UNITY_BUILD_PATH,
        side_channels=[channel, env_params_channel],
        no_graphics=True,
        worker_id=worker_id,
        base_port=5005,
        timeout_wait=180
    )

    env.reset()
    behavior_name = list(env.behavior_specs.keys())[0]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # default to ppo if not set (any algorithm can be added in the dictionary on top of the code)
    algo_name = cfg.get('algorithm', 'ppo')
    AgentClass = ALGORITHMS[algo_name]()
    agent = AgentClass(cfg, device=device)

    tracker = AccuracyTracker()

    # Resume
    step_offset = 0
    episode_offset = 0
    prior_rewards = []

    if RESUME_FROM and os.path.exists(RESUME_FROM):
        print(f"Loading checkpoint: {RESUME_FROM}")
        loaded_steps, loaded_episodes = agent.load(RESUME_FROM)
        print(f"  Entropy restored: {agent.entropy_coef:.4f}")
        # Use checkpoint offsets only when no CSV is provided
        if not RESUME_CSV:
            step_offset = loaded_steps
            episode_offset = loaded_episodes
            print(f"  Offsets from checkpoint: steps={step_offset}, episodes={episode_offset}")
    elif RESUME_FROM:
        print(f"WARNING: checkpoint not found at '{RESUME_FROM}' - starting fresh.")

    if RESUME_CSV:
        prior_rewards, step_offset, episode_offset = load_rewards_from_csv(RESUME_CSV)
        print(f"  Resuming from episode {episode_offset}, step {step_offset}")

    if RESUME_FROM is None:
        agent.entropy_coef = hp['entropy_start']

    ENTROPY_START = agent.entropy_coef

    # Output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_label = "resumed" if RESUME_FROM else "fresh"
    config_name = os.path.splitext(config_path.split("\\")[-1].split("/")[-1])[0]  # strip .yaml, works on both / and \
    output_dir = f"training_logs/run_seed{run_seed}_{config_name}_{run_label}_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)

    # Redirect each run's stdout to its own log file inside
    log_file = open(os.path.join(output_dir, f'{config_name}_logs.log'), 'w')
    sys.stdout = log_file

    with open(os.path.join(output_dir, 'run_info.txt'), 'w') as f:
        f.write(f"Run started      : {timestamp}\n")
        f.write(f"Device           : {device}\n")
        f.write(f"Config file      : {config_path}\n")
        f.write(f"Resumed model    : {RESUME_FROM or 'scratch'}\n")
        f.write(f"Resumed CSV      : {RESUME_CSV or 'none'}\n")
        f.write(f"Step offset      : {step_offset}\n")
        f.write(f"Episode offset   : {episode_offset}\n")
        f.write(f"Max steps (run)  : {max_total_steps}\n")
        f.write(f"Entropy start    : {ENTROPY_START:.4f}\n")
        f.write(f"Accuracy method  : reward-based "
                f"(pos>{REWARD_POSITIVE_THRESHOLD}, neg<{REWARD_NEGATIVE_THRESHOLD})\n")

    print(f"\nTraining on {device} | logs -> {output_dir}")
    print(f"Config: {config_path}")
    print(f"Episodes : {episode_offset} -> ...")
    print(f"Steps    : {step_offset} -> {step_offset + max_total_steps}\n")

    all_rewards = list(prior_rewards)
    this_run_rewards = []
    accuracy_history = load_accuracy_from_csv(RESUME_ACCURACY_CSV) if RESUME_ACCURACY_CSV else []
    episode_rewards_buffer = deque(maxlen=100)
    for _s, r in prior_rewards[-100:]:
        episode_rewards_buffer.append(r)

    total_steps = step_offset
    episode_count = episode_offset
    episode_reward = 0.0
    rollout_step = 0
    next_value = 0.0

    env.reset()
    decision_steps, terminal_steps = env.get_steps(behavior_name)
    if len(decision_steps) == 0:
        print("No agents found after reset!")
        env.close()
        return

    current_obs = decision_steps.obs[0][0]
    episode_step_count = 0

    try:
        while total_steps < step_offset + max_total_steps:

            while rollout_step < ROLLOUT_STEPS:
                action, value, log_prob = agent.act(current_obs)

                action_tuple = ActionTuple()
                action_tuple.add_discrete(np.array([[action]]))
                env.set_actions(behavior_name, action_tuple)
                env.step()

                decision_steps, terminal_steps = env.get_steps(behavior_name)

                # Determine if episode ended and get reward for THIS action
                if len(terminal_steps) > 0:
                    reward = terminal_steps.reward[0]
                    done = True
                    next_value = 0.0  # terminal state has no future value
                    agent.store_transition(current_obs, action, reward, value, log_prob, done)
                    tracker.record(reward)
                    episode_reward += reward

                    # Store episode results
                    all_rewards.append((total_steps, episode_reward))
                    this_run_rewards.append(episode_reward)
                    episode_rewards_buffer.append(episode_reward)
                    avg100 = np.mean(episode_rewards_buffer)

                    ep_acc = tracker.episode_accuracy()
                    ep_correct, ep_wrong = tracker.episode_counts()
                    accuracy_history.append((total_steps, ep_acc, ep_correct, ep_wrong))
                    tracker.reset_episode()

                    acc_display = f"{ep_acc * 100:.1f}%" if ep_acc is not None else "N/A"
                    lt_acc = tracker.lifetime_accuracy()
                    lt_display = f"{lt_acc * 100:.1f}%" if lt_acc is not None else "N/A"

                    print(f"Episode {episode_count:5d} | "
                          f"Steps: {total_steps:7d} | "
                          f"Reward: {episode_reward:7.3f} | "
                          f"Avg(100): {avg100:7.3f} | "
                          f"Entropy: {agent.entropy_coef:.4f} | "
                          f"Acc: {acc_display} ({ep_correct}+ {ep_wrong}-) | "
                          f"Lifetime: {lt_display}")

                    episode_count += 1
                    episode_step_count = 0

                    env.reset()
                    decision_steps, _ = env.get_steps(behavior_name)

                    # raise instead of silently feeding a zero obs
                    if len(decision_steps) == 0:
                        raise RuntimeError(
                            f"No agents found after mid-rollout reset at step {total_steps}. "
                            "Cannot continue with a fake zero observation."
                        )
                    current_obs = decision_steps.obs[0][0]
                    episode_reward = 0.0

                else:
                    reward = decision_steps.reward[0]
                    done = False
                    next_obs = decision_steps.obs[0][0]
                    next_value = agent.get_value(next_obs)  # bootstrap value for non-terminal
                    agent.store_transition(current_obs, action, reward, value, log_prob, done)
                    tracker.record(reward)
                    episode_reward += reward
                    current_obs = next_obs

                total_steps += 1
                rollout_step += 1
                episode_step_count += 1

                # use recent counts only, reset after display
                if total_steps % 500 == 0:
                    total_acts = agent.action_counts_recent.sum()
                    if total_acts > 0:
                        dist_str = " | ".join(
                            f"A{i}:{100 * c / total_acts:.0f}%"
                            for i, c in enumerate(agent.action_counts_recent)
                        )
                        print(f"  [Step {total_steps}] Action dist (last 500): {dist_str}")
                    agent.action_counts_recent[:] = 0  # reset window

                if total_steps >= step_offset + max_total_steps:
                    break
                # with lock:
                #     shared_steps.value += 1
                #     # Only print every 1000 total shared steps to avoid IO lag
                #     if shared_steps.value % 1000 == 0:
                #         percent = (shared_steps.value / total_max_steps) * 100
                #         # Use a normal print (new line) instead of \r
                #         sys.__stdout__.write(
                #             f"RL Training in Progress: [{shared_steps.value}/{total_max_steps}] {percent:.2f}%\n")
                #         sys.__stdout__.flush()

            # Algorithm update — next_value is always fresh here:
            # if last step was terminal -> next_value = 0.0  (set above, correct)
            # if last step was non-terminal -> next_value = get_value(next_obs) (set above)
            agent.update(next_value)
            rollout_step = 0

            # Entropy decay
            run_progress = (total_steps - step_offset) / max_total_steps
            agent.entropy_coef = ENTROPY_START + run_progress * (ENTROPY_END - ENTROPY_START)

            # Periodic checkpoint
            if episode_count % 100 == 0 and episode_count != episode_offset:
                save_rewards_to_file(all_rewards,
                                     os.path.join(output_dir, 'rewards.csv'),
                                     total_steps=total_steps)
                save_accuracy_to_file(accuracy_history,
                                      os.path.join(output_dir, 'accuracy.csv'))
                print(f"  Checkpoint saved.")

    except KeyboardInterrupt:
        print("\nTraining interrupted.")
    except Exception as e:
        import traceback
        print(f"\nTraining error: {e}")
        traceback.print_exc()
    finally:
        env.close()

        final_model = os.path.join(output_dir, 'model_final.pt')
        agent.save(final_model, total_steps=total_steps, episode_count=episode_count)
        print(f"Final model -> {final_model}")

        save_rewards_to_file(all_rewards,
                             os.path.join(output_dir, 'rewards_final.csv'),
                             total_steps=total_steps)
        save_accuracy_to_file(accuracy_history,
                              os.path.join(output_dir, 'accuracy_final.csv'))

        lt_correct, lt_wrong = tracker.lifetime_counts()
        lt_acc = tracker.lifetime_accuracy()
        if lt_acc is not None:
            bar = '#' * int(lt_acc * 30) + '.' * (30 - int(lt_acc * 30))
            print(f"\n --- Lifetime Accuracy --------------------------")
            print(f"  {bar}  {lt_acc * 100:.1f}%")
            print(f"  Correct: {lt_correct}  |  Wrong: {lt_wrong}  |  "
                  f"Total scored: {lt_correct + lt_wrong}")
            print(f"------------------------------------------")

        net = behavior_cfg['network_settings']
        hyperparams = {
            'obs_size': env_cfg['obs_size'],
            'act_size': env_cfg['act_size'],
            'hidden_size': net['hidden_units'],
            'learning_rate': hp['learning_rate'],
            'gamma': agent.gamma,
            'tau (GAE λ)': agent.tau,
            'clip_param': agent.clip_param,
            'ppo_epoch': agent.ppo_epoch,
            'num_mini_batch': agent.num_mini_batch,
            'rollout_steps': ROLLOUT_STEPS,
            'value_loss_coef': agent.value_loss_coef,
            'entropy_start': ENTROPY_START,
            'entropy_end': ENTROPY_END,
            'max_grad_norm': agent.max_grad_norm,
            'max_steps': max_total_steps,
            'device': str(device),
        }

        plot_training_results(all_rewards,
                              save_path=os.path.join(output_dir, 'training_plot_final.png'),
                              hyperparams=hyperparams)
        plot_accuracy(accuracy_history,
                      save_path=os.path.join(output_dir, 'accuracy_plot_final.png'))

        print("\n" + "=" * 55)
        print("TRAINING SUMMARY")
        print("=" * 55)
        print(f"Config file      : {config_path}")
        print(f"Steps this run   : {total_steps - step_offset}")
        print(f"Steps total      : {total_steps}")
        print(f"Episodes this run: {episode_count - episode_offset}")
        print(f"Episodes total   : {episode_count}")
        if this_run_rewards:
            print(f"Best  (this run) : {max(this_run_rewards):.3f}")
            print(f"Worst (this run) : {min(this_run_rewards):.3f}")
            print(f"Avg   (this run) : {np.mean(this_run_rewards):.3f}")
        if all_rewards:
            _all_r = [r for _, r in all_rewards]
            print(f"Best  (all time) : {max(_all_r):.3f}")
            print(f"Avg   (all time) : {np.mean(_all_r):.3f}")
        print(f"Last 100 avg     : {np.mean(list(episode_rewards_buffer)):.3f}")
        print(f"Output dir       : {output_dir}")
        print("=" * 55)


        sys.stdout = sys.__stdout__
        log_file.flush()
        log_file.close()

        return {
            'label': os.path.splitext(os.path.basename(config_path))[0],
            'rewards': all_rewards,
            'accuracy_history': accuracy_history,
        }

if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')  # required on Windows
    config_files = find_config_files('../../configs')

    if not config_files:
        print("No config files found in configs/ directory!")
        exit(1)

    print("\n" + "=" * 70)
    print("MULTI-CONFIG TRAINING")
    print("=" * 70)
    print(f"Found {len(config_files)} config files:")
    for i, cf in enumerate(config_files, 1):
        print(f"  {i}. {cf}")
    print(f"Running up to {MAX_PARALLEL} configs in parallel")
    print("=" * 70 + "\n")

    # Calculate total steps across all configs
    # total_max_steps = 0
    # for cf in config_files:
    #     c = load_config(cf)
    #     total_max_steps += c['behaviors']['PepperGreeting']['max_steps']

    # Create shared memory variables
    # manager = multiprocessing.Manager()
    # shared_steps = manager.Value('i', 0)  # 'i' for integer
    # lock = manager.Lock()  # Prevents processes from writing at the exact same time

    # Pair each config with a unique worker_id (0–4 for first batch, etc.)
    # worker_id stays in range [0, MAX_PARALLEL) so ports never clash
    # indexed_configs = [
    #     (cf, i, shared_steps, total_max_steps, lock)
    #     for i, cf in enumerate(config_files)
    # ]
    indexed_configs = [
        (cf, i)
        for i, cf in enumerate(config_files)
    ]

    all_run_results = []
    with Pool(processes=MAX_PARALLEL) as pool:
        results = pool.map(train_worker, indexed_configs)
        all_run_results = [r for r in results if r is not None]

    if len(all_run_results) > 1:
        comparison_dir = 'training_logs'
        os.makedirs(comparison_dir, exist_ok=True)
        print(f"\n{'=' * 55}")
        print("Generating comparison plots across all configs...")
        plot_all_runs_comparison(all_run_results, save_dir=comparison_dir)