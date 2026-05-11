import yaml
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
from datetime import datetime

REWARD_POSITIVE_THRESHOLD = 0.0
REWARD_NEGATIVE_THRESHOLD = -0.05


def get_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# Config
def load_config(path='config.yaml'):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def find_config_files(config_dir='configs'):
    config_path = Path(config_dir)
    if not config_path.exists():
        print(f"Config directory not found: {config_dir}")
        return []
    return sorted(str(f) for f in config_path.glob('*.yaml'))


# Accuracy tracker
class AccuracyTracker:
    """
    Derives accuracy purely from the reward signal.
      reward > POSITIVE_THRESHOLD  -> correct
      reward < NEGATIVE_THRESHOLD  -> wrong
      anything in between          -> ignored (living penalty etc.)
    """

    def __init__(self):
        self._total_correct = 0
        self._total_wrong = 0
        self._ep_correct = 0
        self._ep_wrong = 0

    def record(self, reward: float) -> None:
        if reward > REWARD_POSITIVE_THRESHOLD:
            self._ep_correct += 1
            self._total_correct += 1
        elif reward < REWARD_NEGATIVE_THRESHOLD:
            self._ep_wrong += 1
            self._total_wrong += 1

    def episode_accuracy(self) -> float | None:
        total = self._ep_correct + self._ep_wrong
        return self._ep_correct / total if total > 0 else None

    def episode_counts(self) -> tuple[int, int]:
        return self._ep_correct, self._ep_wrong

    def lifetime_accuracy(self) -> float | None:
        total = self._total_correct + self._total_wrong
        return self._total_correct / total if total > 0 else None

    def lifetime_counts(self) -> tuple[int, int]:
        return self._total_correct, self._total_wrong

    def reset_episode(self) -> None:
        self._ep_correct = 0
        self._ep_wrong = 0


# CSV helpers
def save_rewards_to_file(all_rewards, filepath, total_steps=0):
    """
    all_rewards: list of (step, reward) tuples.
    """
    with open(filepath, 'w') as f:
        f.write("Step,Reward,Cumulative Reward\n")
        cumulative = 0
        for step, r in all_rewards:
            cumulative += r
            f.write(f"{step},{r:.4f},{cumulative:.4f}\n")

    meta_path = filepath + ".meta"
    with open(meta_path, 'w') as f:
        f.write(f"total_steps={total_steps}\n")
        f.write(f"total_episodes={len(all_rewards)}\n")

    print(f"Rewards saved -> {filepath}  (episodes={len(all_rewards)}, steps={total_steps})")


def save_accuracy_to_file(accuracy_history, filepath):
    """
    accuracy_history: list of (step, acc, correct, wrong) tuples.
    """
    if not accuracy_history:
        return
    with open(filepath, 'w') as f:
        f.write("Step,Accuracy,Correct,Wrong\n")
        for step, acc, correct, wrong in accuracy_history:
            acc_str = f"{acc:.4f}" if acc is not None else "N/A"
            f.write(f"{step},{acc_str},{correct},{wrong}\n")
    print(f"Accuracy saved -> {filepath}  (episodes={len(accuracy_history)})")


def load_rewards_from_csv(filepath):
    """
    Returns:
        rewards     : list of (step, reward) tuples
        total_steps : int from .meta file
        total_eps   : int (number of rows)
    """
    rewards = []
    if not os.path.exists(filepath):
        print(f"No CSV at {filepath} — starting fresh.")
        return rewards, 0, 0

    with open(filepath, 'r') as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 2:
                try:
                    rewards.append((int(parts[0]), float(parts[1])))
                except ValueError:
                    pass

    total_steps = 0
    meta_path = filepath + ".meta"
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            for line in f:
                k, _, v = line.strip().partition('=')
                if k == 'total_steps':
                    total_steps = int(v)
    else:
        print("  No .meta file — step count starts from 0.")

    print(f"Loaded {len(rewards)} episodes from {filepath}  (steps: {total_steps})")
    return rewards, total_steps, len(rewards)


def load_accuracy_from_csv(filepath):
    """
    Returns list of (step, acc, correct, wrong) tuples.
    """
    history = []
    if not os.path.exists(filepath):
        print(f"No accuracy CSV at {filepath} — starting fresh.")
        return history

    with open(filepath, 'r') as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 4:
                try:
                    acc = None if parts[1] == 'N/A' else float(parts[1])
                    history.append((int(parts[0]), acc, int(parts[2]), int(parts[3])))
                except ValueError:
                    pass

    print(f"Loaded {len(history)} accuracy episodes from {filepath}")
    return history


def plot_training_results(all_rewards, save_path=None, hyperparams=None):
    """
    all_rewards: list of (step, reward) tuples.
    X-axis is training step.
    """
    if not all_rewards:
        print("No data to plot!")
        return

    if save_path:
        dir_name = os.path.dirname(save_path)
        base_name = os.path.splitext(os.path.basename(save_path))[0]
        timestamp = get_timestamp()
        save_path = os.path.join(dir_name,
                                 f"{base_name}_{timestamp}.png") if dir_name else f"{base_name}_{timestamp}.png"

    steps = [s for s, _ in all_rewards]
    rewards = [r for _, r in all_rewards]
    cumulative = np.cumsum(rewards)
    window = min(100, len(rewards))
    moving_avg = [np.mean(rewards[max(0, i - window + 1): i + 1])
                  for i in range(len(rewards))]

    if hyperparams:
        fig = plt.figure(figsize=(14, 7))
        gs = fig.add_gridspec(2, 2, height_ratios=[5, 1.6], hspace=0.55, wspace=0.3)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax_info = fig.add_subplot(gs[1, :])
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(steps, cumulative, 'b-', linewidth=2)
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Cumulative Reward')
    ax1.set_title('Cumulative Reward vs Steps')
    ax1.grid(True, alpha=0.3)

    ax2.plot(steps, rewards, 'g-', alpha=0.4, linewidth=1, label='Episode Reward')
    ax2.plot(steps, moving_avg, 'r-', linewidth=2, label=f'Moving Avg ({window} eps)')
    ax2.axhline(0, color='k', linewidth=0.5, linestyle='--')
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Reward')
    ax2.set_title('Reward vs Steps')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    if hyperparams:
        ax_info.axis('off')
        keys = list(hyperparams.keys())
        values = [str(v) for v in hyperparams.values()]
        mid = (len(keys) + 1) // 2
        col1_k, col1_v = keys[:mid], values[:mid]
        col2_k, col2_v = keys[mid:], values[mid:]
        while len(col2_k) < len(col1_k):
            col2_k.append('')
            col2_v.append('')
        cell_text = [[f"{k}  =  {v}" if k else "" for k, v in zip(col1_k, col1_v)],
                     [f"{k}  =  {v}" if k else "" for k, v in zip(col2_k, col2_v)]]
        cell_text = list(map(list, zip(*cell_text)))
        tbl = ax_info.table(cellText=cell_text, colWidths=[0.48, 0.48], loc='center',
                            cellLoc='left')
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.5)
        tbl.scale(1, 1.5)
        for (row, col), cell in tbl.get_celld().items():
            cell.set_edgecolor('#cccccc')
            cell.set_facecolor('#f5f5f5' if row % 2 == 0 else '#ffffff')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved -> {save_path}")
    plt.close()


def plot_accuracy(accuracy_history, save_path=None):
    """
    accuracy_history: list of (step, acc, correct, wrong) tuples.
    X-axis is training step.
    """
    scored = [(step, acc) for step, acc, _, _ in accuracy_history if acc is not None]
    if not scored:
        print("No accuracy data to plot.")
        return

    if save_path:
        dir_name = os.path.dirname(save_path)
        base_name = os.path.splitext(os.path.basename(save_path))[0]
        timestamp = get_timestamp()
        save_path = os.path.join(dir_name,
                                 f"{base_name}_{timestamp}.png") if dir_name else f"{base_name}_{timestamp}.png"

    steps = [s for s, _ in scored]
    accuracies = [a for _, a in scored]
    window = min(50, len(accuracies))
    moving_avg = [np.mean(accuracies[max(0, i - window + 1): i + 1])
                  for i in range(len(accuracies))]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(steps, accuracies, 'b-', alpha=0.3, linewidth=1, label='Episode Accuracy')
    ax.plot(steps, moving_avg, 'r-', linewidth=2, label=f'Moving Avg ({window} eps)')
    ax.axhline(1.0, color='k', linewidth=0.5, linestyle='--', alpha=0.4)
    ax.set_xlabel('Step')
    ax.set_ylabel('Accuracy')
    ax.set_title('Action Accuracy over Steps\n'
                 '(based on reward signal: positive = correct, negative = wrong)')
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Accuracy plot saved -> {save_path}")
    plt.close()


def plot_all_runs_comparison(run_results, save_dir='training_logs'):
    """
    run_results: list of dicts with keys 'label', 'rewards' (list of (step, reward)),
                 'accuracy_history' (list of (step, acc, correct, wrong)).
    """
    if not run_results:
        return

    timestamp = get_timestamp()
    colors = plt.cm.tab10.colors

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('All Configs — Comparison', fontsize=14, fontweight='bold')

    for i, run in enumerate(run_results):
        color = colors[i % len(colors)]
        rewards_data = run['rewards']
        label = run['label']
        if not rewards_data:
            continue
        steps = [s for s, _ in rewards_data]
        rewards = [r for _, r in rewards_data]
        window = min(100, len(rewards))
        moving_avg = [np.mean(rewards[max(0, j - window + 1): j + 1])
                      for j in range(len(rewards))]
        ax1.plot(steps, np.cumsum(rewards), color=color, linewidth=1.5, label=label)
        ax2.plot(steps, moving_avg, color=color, linewidth=1.5,
                 label=f'{label} (avg{window})')

    ax1.set_xlabel('Step')
    ax1.set_ylabel('Cumulative Reward')
    ax1.set_title('Cumulative Reward')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.axhline(0, color='k', linewidth=0.5, linestyle='--')
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Reward (moving avg)')
    ax2.set_title('Smoothed Episode Reward')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.join(save_dir, 'plots'), exist_ok=True)
    path = os.path.join(save_dir, 'plots', f'comparison_rewards_{timestamp}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"Comparison reward plot saved -> {path}")
    plt.close()

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.suptitle('All Configs — Accuracy Comparison', fontsize=14, fontweight='bold')

    for i, run in enumerate(run_results):
        color = colors[i % len(colors)]
        acc_history = run['accuracy_history']
        label = run['label']
        scored = [(step, acc) for step, acc, _, _ in acc_history if acc is not None]
        if not scored:
            continue
        steps = [s for s, _ in scored]
        accuracies = [a for _, a in scored]
        window = min(50, len(accuracies))
        moving_avg = [np.mean(accuracies[max(0, j - window + 1): j + 1])
                      for j in range(len(accuracies))]
        ax.plot(steps, accuracies, color=color, alpha=0.2, linewidth=1)
        ax.plot(steps, moving_avg, color=color, linewidth=2, label=label)

    ax.axhline(1.0, color='k', linewidth=0.5, linestyle='--', alpha=0.4)
    ax.set_xlabel('Step')
    ax.set_ylabel('Accuracy')
    ax.set_title('Action Accuracy (solid = moving avg, faint = raw)')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, 'plots', f'comparison_accuracy_{timestamp}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"Comparison accuracy plot saved -> {path}")
    plt.close()