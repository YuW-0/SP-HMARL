import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # Device and GPU configuration.
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.font_manager as fm
import random
from collections import deque
import time
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def project_path(*parts):
    return os.path.join(PROJECT_ROOT, *parts)

"""
 Double DQN (DDQN) for Network Assistant Selection
===================================================

Algorithm features:
-  Double DQN: addresses Q-value overestimation
-  Experience replay: improves sample efficiency
-  Target network: improves training stability
-  NA-count-independent architecture: supports any number of NAs

Core improvements:
1. Use the policy network to select actions
2. Use the target network to evaluate Q-values
3. Avoid overestimation caused by maximization bias

Applicable scenario: selection optimization for a fixed NA set
"""

# Implementation note.
start_time = time.time()
start_datetime = datetime.now()
print(f"Program start time: {start_datetime.strftime('%Y-%m-%d %H:%M:%S')}")

def set_all_seeds(seed=42):
    """
    Set all random seeds for reproducible results
    """
    print(f" Set random seed: {seed}")

    # Python built-in random module
    random.seed(seed)

    # NumPy random seed
    np.random.seed(seed)

    # PyTorch random seed
    torch.manual_seed(seed)

    # Set CUDA random seeds when CUDA is available
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # multi-GPU case

    # Ensure deterministic CUDA operations(may affect performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print("random seed setup complete,training will be more stable")

# Seed selection configuration
# Commonly useful seed recommendations:
# Selection logic.
# Implementation note.
# Implementation note.
# Implementation note.
# Implementation note.
# Implementation note.

RANDOM_SEED = 42  # Change this value to try a different seed

print(f"Current seed: {RANDOM_SEED}")
print("Seed suggestions: 42(classic), 123(simple), 2024(year-based), 88(strong), 666(reinforcement learning), 1337(deep learning)")

# Set the global random seed
set_all_seeds(RANDOM_SEED)

# GPU support check
print("GPU support check:")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"Current GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"CUDA version: {torch.version.cuda}")
else:
    print("Training will use CPU")

# Font configuration.
print(" Configuring fonts...")

font_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "font"))
if os.path.isdir(font_dir):
    font_files = [f for f in os.listdir(font_dir) if f.lower().endswith(".ttf")]
    if font_files:
        print(f" found custom font files: {len(font_files)},start loading...")
    loaded_custom_font = False
    for font_file in font_files:
        font_path = os.path.join(font_dir, font_file)
        try:
            fm.fontManager.addfont(font_path)
            loaded_custom_font = True
        except Exception as exc:
            print(f"Failed to load font {font_file}: {exc}")
else:
    print(f"font directory not found: {font_dir}")

# Font configuration.
if 'loaded_custom_font' in locals() and loaded_custom_font:
    plt.rcParams['font.family'] = ['Arial', 'DejaVu Sans', 'Liberation Sans', 'sans-serif']
else:
    plt.rcParams['font.family'] = ['DejaVu Sans', 'Liberation Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False  # Render minus signs correctly
plt.rcParams['font.size'] = 10

print(f"Using fonts: {plt.rcParams['font.family'][:2]}")
print("Font configuration complete")

def format_duration(seconds):
    """
    Format elapsed time for display
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millisecs = int((seconds % 1) * 1000)

    if hours > 0:
        return f"{hours}h{minutes}m{secs}s"
    elif minutes > 0:
        return f"{minutes}m{secs}s"
    else:
        return f"{secs}.{millisecs:03d}s"

# NA-count-independent DQN architecture - based on feature-only learning
# New architecture advantages:
# Training-loop detail.
# Implementation note.
# Parameter handling.
# 4. interpretability:each NA Q-value is based only on its own features
class QNetwork(nn.Module):
    def __init__(self, n_features, n_na):  # remove default parameters
        super().__init__()
        # NA feature encoder - map each NA feature vector to a fixed dimension
        self.na_encoder = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.LeakyReLU(0.01),  # use LeakyReLU to avoid dying ReLU
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.01),  # use LeakyReLU
            nn.Dropout(0.2),
            nn.Linear(32, 16)  # encode each NA as 16 dimensions
        )

        # Q-value predictor - evaluate each NA independently
        self.q_predictor = nn.Sequential(
            nn.Linear(16, 32),
            nn.LeakyReLU(0.01),  # use LeakyReLU
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.LeakyReLU(0.01),  # use LeakyReLU
            nn.Linear(16, 1)  # output a single Q-value
        )

        # initialize network weights
        self._init_weights()

    def _init_weights(self):
        """initialize network weights so outputs differ"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # initialize with Xavier normal distribution
                nn.init.xavier_normal_(module.weight, gain=1.0)
                if module.bias is not None:
                    # use small random values for bias terms
                    nn.init.uniform_(module.bias, -0.1, 0.1)

    def forward(self, x):
        batch_size = x.size(0)
        n_na = x.size(1)
        # flatten all NA features
        x_flat = x.view(batch_size * n_na, -1)  # [batch*n_na, n_features]
        # encode each NA feature vector independently
        na_embeddings = self.na_encoder(x_flat)  # [batch*n_na, 16]
        # predict each NA Q-value independently
        q_values_flat = self.q_predictor(na_embeddings)  # [batch*n_na, 1]
        # reshape back to batch format
        q_values = q_values_flat.view(batch_size, n_na)  # [batch, n_na]
        return q_values

class DQNAgent:
    def __init__(self, n_features, n_na, lr, gamma,  # remove all default parameters
                 epsilon_start, epsilon_end,  # remove all default parameters
                 decay_steps, memory_size, batch_size, target_update,  # remove all default parameters
                 min_memory_size, update_frequency, total_episodes):  # remove all default parameters
        # prefer GPU when selecting the device
        if torch.cuda.is_available():
            self.device = torch.device("cuda:0")
            print(f" Double DQN Agent using device: {self.device} ({torch.cuda.get_device_name(0)})")
            print(f" GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            self.device = torch.device("cpu")
            print(f" Double DQN Agent using device: {self.device}")
        print(" Using an NA-count-independent network architecture - supports any number ofNA")
        print(" Algorithm upgrade: Double DQN (DDQN) - solves the Q-value overestimation issue")
        print(f" Optimization configuration: Replay Buffer={memory_size}, Batch Size={batch_size}, Min Memory={min_memory_size}")

        self.n_na = n_na
        self.n_features = n_features
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end   = epsilon_end
        self.decay_steps   = decay_steps
        self.total_episodes = total_episodes  # Training-loop detail.
        self.step_count    = 0
        self.epsilon       = epsilon_start
        self.batch_size = batch_size
        self.memory = deque(maxlen=memory_size)
        self.min_memory_size = min_memory_size  # Training-loop detail.
        self.update_frequency = update_frequency  # Training-loop detail.
        self.step_counter = 0  # Implementation note.

        # Implementation note.
        self.policy_net = QNetwork(n_features, n_na).to(self.device)
        self.target_net = QNetwork(n_features, n_na).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        # use the AdamW optimizer with AMSGrad enabled
        self.optimizer = torch.optim.AdamW(
            self.policy_net.parameters(),
            lr=lr,
            weight_decay=1e-4,  # L2 regularization to reduce overfitting
            amsgrad=True  # enable AMSGrad to improve convergence stability
        )
        print(f"Optimizer: AdamW (weight_decay=1e-4, amsgrad=True)")
        print(f"   Advantages: better generalization + stable convergence")
        print(f"   Features: decoupled weight decay + AMSGradprevents oscillation")

        # add a cosine annealing learning-rate scheduler with warm-up
        self.initial_lr = lr
        self.final_lr = lr * 0.1  # final learning rate is 10% of the initial value
        self.total_episodes = total_episodes
        print(f" Learning-rate schedule: Cosine Annealing with Warm-up {self.final_lr:.6f} -> {lr:.6f} -> {self.final_lr:.6f}")
        print(f"   first 5%: Warm-uplinearly increases to the maximum learning rate")
        print(f"   remaining 95%: Cosinecosine decay to the minimum learning rate")
        print(f"   Advantages: avoid overly fast early learning+smooth late-stage convergence")
        print(f"   Formula: lr = min_lr + (max_lr - min_lr) * (1 + cos(pi * progress)) / 2")

        self.target_update = target_update
        self.learn_step = 0

        # add loss tracking
        self.loss_history = []
        self.loss_steps = []

        # add learning-rate tracking
        self.lr_history = []

        # add epsilon tracking
        self.epsilon_history = []

        # add policy-analysis tracking
        self.policy_entropy_history = []  # track policy entropy
        self.action_distribution_history = []  # track action distribution
        self.na_selection_frequency = np.zeros(n_na)  # track how often each NA is selected

    def select_action(self, state, initial_reputations=None, available_mask=None, record_policy=False):
        """
        Reputation update.

        Args:
            state: shape (n_na, 4) - current state (reputation, success_rate, signature_delay, hunger)
            Reputation update.
            available_mask: shape (n_na,) - available-NA mask,Nonemeans all NAs are available
            record_policy: bool - whether to record policy-analysis data

        Returns:
            int: selected single NA index
        """
        current_n_na = int(np.asarray(state).shape[0])

        # if initial reputation is not provided,use current reputation as a fallback
        if initial_reputations is None:
            reputations = state[:, 0]  # Reputation update.
        else:
            reputations = initial_reputations

        # set the available-NA mask
        if available_mask is None:
            available_mask = np.ones(current_n_na, dtype=bool)
        else:
            available_mask = np.asarray(available_mask, dtype=bool)
            if available_mask.shape != (current_n_na,):
                raise ValueError(
                    f"available_mask shape mismatch: expected {(current_n_na,)}, "
                    f"got {available_mask.shape}"
                )

        available_indices = np.where(available_mask)[0]

        if len(available_indices) == 0:
            return 0  # if no NA is available, select 0 by default

        # Q-value analysis.
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)  # [1, n_na, 4]

        with torch.no_grad():
            q_values = self.policy_net(state_tensor).squeeze(0).cpu()  # [n_na]

        # consider only Q-values for available NAs
        masked_q_values = q_values.clone()
        masked_q_values[~torch.from_numpy(available_mask)] = float('-inf')  # set unavailable NAs to negative infinity

        # compute the softmax policy distribution(for entropy calculation)
        valid_q_values = q_values[available_mask]
        if len(valid_q_values) > 1:
            policy_probs = F.softmax(valid_q_values, dim=0).numpy()
            # compute policy entropy
            policy_entropy = -np.sum(policy_probs * np.log(policy_probs + 1e-8))
        else:
            policy_entropy = 0.0
            policy_probs = np.array([1.0])

        # Implementation note.
        if record_policy:
            self.policy_entropy_history.append(policy_entropy)
            # record the full action distribution(including unavailable NAs)
            full_policy_dist = np.zeros(current_n_na)
            full_policy_dist[available_indices] = policy_probs
            self.action_distribution_history.append(full_policy_dist.copy())

        # select action
        if np.random.rand() < self.epsilon:
            # random-selection policy:randomly choose one available NA
            action = np.random.choice(available_indices)
        else:
            # greedy Q-value-based selection policy
            action = masked_q_values.argmax().item()

        # update NA selection frequency
        if record_policy:
            self.na_selection_frequency[action] += 1

        return action

    def update_epsilon_by_episode(self, current_episode):
        """Episode-wise epsilon decay with a low late-stage floor."""
        # Slow down epsilon decay to keep exploration longer.
        decay_rate = 0.97
        min_epsilon = self.epsilon_end
        base_decay = self.epsilon_start * (decay_rate ** current_episode)
        self.epsilon = max(min_epsilon, base_decay)

    def update_learning_rate(self, current_episode):
        """
        Cosine Annealing with Warm-up learning-rate scheduler
        Implementation note.
        Implementation note.
        """
        if current_episode >= self.total_episodes:
            progress = 1.0
        else:
            progress = current_episode / self.total_episodes

        # set the warm-up ratio
        warmup_ratio = 0.05  # use warm-up for the first 5%

        if progress <= warmup_ratio:
            # warm-up phase:linearly increase to the maximum learning rate
            warmup_progress = progress / warmup_ratio
            current_lr = self.final_lr + (self.initial_lr - self.final_lr) * warmup_progress
        else:
            # cosine annealing phase
            cosine_progress = (progress - warmup_ratio) / (1.0 - warmup_ratio)
            import math
            cosine_factor = (1 + math.cos(math.pi * cosine_progress)) / 2
            current_lr = self.final_lr + (self.initial_lr - self.final_lr) * cosine_factor

        # ensure the learning rate does not fall below the minimum
        current_lr = max(current_lr, self.final_lr)

        # update the optimizer learning rate
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = current_lr

        return current_lr

    def make_final_selection(self, state, initial_reputations):
        """
        use the trained DQN network for final selection,consistent with the training process

        Args:
            state: shape (n_na, 4) - current state (reputation, success_rate, signature_delay, hunger)
            Reputation update.

        Returns:
            Q-value analysis.
        """
        # use repeated selection to obtain a combination
        selected_nas = self.make_multiple_selections(state, initial_reputations, 5, 'balanced')

        # compute all NA Q-values for analysis
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            all_q_values = self.policy_net(state_tensor).squeeze(0).cpu().numpy()

        # group information
        low_rep_mask = initial_reputations < 6600
        high_rep_mask = initial_reputations >= 6600
        low_rep_indices = np.where(low_rep_mask)[0]
        high_rep_indices = np.where(high_rep_mask)[0]

        # random selection as a baseline
        random_selected = []
        if len(low_rep_indices) > 0:
            num_low_select = min(2, len(low_rep_indices))
            random_low = np.random.choice(low_rep_indices, num_low_select, replace=False)
            random_selected.extend(random_low)
        if len(high_rep_indices) > 0:
            num_high_select = min(3, len(high_rep_indices))
            random_high = np.random.choice(high_rep_indices, num_high_select, replace=False)
            random_selected.extend(random_high)

        return {
            'dqn_selected': selected_nas,
            'random_selected': random_selected,
            'all_q_values': all_q_values,
            'low_rep_indices': low_rep_indices,
            'high_rep_indices': high_rep_indices
        }

    def export_na_selection_parameters(self, state, initial_reputations, env=None, output_file=None):
        """
        export all NA parameters at the final model selection to a file

        Args:
            state: shape (n_na, 4) - current state (reputation, success_rate, signature_delay, hunger)
            initial_reputations: shape (n_na,) - initial reputation value
            Delay-related calculation.
            output_file: str - output file path,use the default path when None

        Returns:
            str: path to the exported file
        """
        if output_file is None:
            output_file = project_path('v2_DRL_DPKI', 'na_selection_parameters.csv')

        current_n_na = int(np.asarray(state).shape[0])

        # Q-value analysis.
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            all_q_values = self.policy_net(state_tensor).squeeze(0).cpu().numpy()

        # Selection logic.
        selection_result = self.make_final_selection(state, initial_reputations)
        selected_nas = selection_result['dqn_selected']

        # get weighted success rate and weighted delay grade(if an environment object is provided)
        weighted_success_rates = []
        weighted_delay_levels = []
        if env is not None:
            for i in range(current_n_na):
                window_summary = env.get_na_window_summary(i)
                weighted_success_rates.append(window_summary['weighted_success_rate'])
                weighted_delay_levels.append(window_summary['weighted_delay_grade'])
        else:
            # if no environment object is provided,use current state values
            weighted_success_rates = state[:, 1].tolist()  # success_rate
            weighted_delay_levels = [0] * current_n_na  # default value

        # prepare export data
        export_data = []
        for i in range(current_n_na):
            na_data = {
                'NA_Index': i,
                'Q_Value': all_q_values[i],
                'Current_Reputation': state[i, 0],  # reputation
                'Success_Rate': state[i, 1],        # success_rate
                'Signature_Delay': env.signature_delay[i] if env is not None else state[i, 2],  # use the raw delay-grade value
                'Hunger_Level': state[i, 3],        # hunger
                'Weighted_Success_Rate': weighted_success_rates[i],
                'Weighted_Delay_Grade': weighted_delay_levels[i],
                'Initial_Reputation': initial_reputations[i],
                'Reputation_Group': 'High' if initial_reputations[i] >= 6600 else 'Low',
                'Selected_by_DQN': i in selected_nas,
                'Selection_Rank': selected_nas.index(i) + 1 if i in selected_nas else None
            }
            export_data.append(na_data)

        # sort by Q-value descending
        export_data.sort(key=lambda x: x['Q_Value'], reverse=True)

        # add Q-value rank
        for rank, na_data in enumerate(export_data, 1):
            na_data['Q_Value_Rank'] = rank

        # convert to DataFrame and save
        df = pd.DataFrame(export_data)
        df.to_csv(output_file, index=False, float_format='%.6f')

        print(f"\nNAselection parameters exported to: {output_file}")
        print(f"   - Total NA count: {len(df)}")
        print(f"   - NAs selected by DQN: {len([x for x in export_data if x['Selected_by_DQN']])}")
        print(f"   - High-reputation NA count: {len([x for x in export_data if x['Reputation_Group'] == 'High'])}")
        print(f"   - Low-reputation NA count: {len([x for x in export_data if x['Reputation_Group'] == 'Low'])}")
        print(f"   - Q-value range: {df['Q_Value'].min():.6f} ~ {df['Q_Value'].max():.6f}")

        return output_file

    def store(self, s, a, r, s_, done):
        """
        store experience; now supports single-NA actions

        Args:
            s: shape (n_na, 4) - current state (reputation, success_rate, signature_delay, hunger)
            Implementation note.
            Reward calculation details.
            Delay-related calculation.
            Implementation note.
        """
        self.memory.append((s.copy(), int(a), r, s_.copy(), done))

    def update(self, global_step=None):
        # Training-loop detail.
        if len(self.memory) < self.min_memory_size:
            return None  # Training-loop detail.

        if len(self.memory) < self.batch_size:
            return None  # Implementation note.

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # Implementation note.
        states = torch.FloatTensor(np.array(states)).to(self.device)  # [batch_size, n_na, n_features]
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)  # [batch_size, n_na, n_features]
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)  # [batch_size, 1]
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)  # [batch_size, 1]
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)  # [batch_size, 1]

        # Q-value analysis.
        current_q_values = self.policy_net(states)  # [batch_size, n_na]
        current_q = current_q_values.gather(1, actions)  # [batch_size, 1]

        # Q-value analysis.
        with torch.no_grad():
            # DDQNCore improvements:Use the policy network to select actions,Use the target network to evaluate Q-values
            # Selection logic.
            next_actions = self.policy_net(next_states).max(1, keepdim=True)[1]  # [batch_size, 1]

            # Q-value analysis.
            next_q_values = self.target_net(next_states)  # [batch_size, n_na]
            next_q = next_q_values.gather(1, next_actions)  # [batch_size, 1]

            target = rewards + self.gamma * next_q * (1 - dones)

        # Implementation note.
        loss = F.mse_loss(current_q, target)

        # Training-loop detail.
        self.loss_history.append(loss.item())
        if global_step is not None:
            self.loss_steps.append(global_step)
        else:
            self.loss_steps.append(self.learn_step)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Implementation note.
        self.learn_step += 1
        if self.learn_step % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return loss.item()  # Implementation note.

    def maybe_update(self, global_step=None):
        """
        Training-loop detail.

        Returns:
            Training-loop detail.
        """
        self.step_counter += 1

        # Validation check.
        if (self.step_counter % self.update_frequency == 0 and
            len(self.memory) >= self.min_memory_size):

            # Training-loop detail.
            batch_losses = []
            training_batches = max(2, self.update_frequency)  # Training-loop detail.

            for _ in range(training_batches):
                loss = self.update(global_step=global_step)
                if loss is not None:
                    batch_losses.append(loss)

            return batch_losses if batch_losses else None

        return None

    def clear_replay_buffer(self):
        self.memory.clear()
        self.step_counter = 0

    def switch_na_scale(self, n_na):
        n_na = int(n_na)
        if n_na <= 0:
            raise ValueError("n_na must be positive")
        self.n_na = n_na
        self.na_selection_frequency = np.zeros(n_na)

    def debug_q_values(self, state, initial_reputations):
        # Q-value analysis.
        with torch.no_grad():
            q_values = self.policy_net(torch.FloatTensor(state).unsqueeze(0).to(self.device)).squeeze().cpu()

        print(f"Q-value statistics: min={q_values.min():.4f}, max={q_values.max():.4f}, "
              f"std={q_values.std():.4f}")

        # Q-value analysis.
        if q_values.std() < 0.1:
            print("warning:Q-value differences are too small,the network may not have learned useful information")

        # Q-value analysis.
        low_rep_mask = initial_reputations < 6600
        high_rep_mask = initial_reputations >= 6600

        if np.any(low_rep_mask) and np.any(high_rep_mask):
            low_q_mean = q_values[low_rep_mask].mean()
            high_q_mean = q_values[high_rep_mask].mean()
            print(f"low-reputation group average Q-value: {low_q_mean:.4f}, high-reputation group average Q-value: {high_q_mean:.4f}")
            print(f"Q-value learning direction: {'correct' if high_q_mean > low_q_mean else 'wrong'}")

        return q_values

    def make_multiple_selections(self, state, initial_reputations, num_selections=5, strategy='balanced'):
        """
        Implementation note.

        Args:
            state: shape (n_na, 4) - current state (reputation, success_rate, signature_delay, hunger)
            initial_reputations: shape (n_na,) - initial reputation value
            Selection logic.
            Selection logic.

        Returns:
            Implementation note.
        """
        original_epsilon = self.epsilon
        self.epsilon = 0  # Implementation note.

        current_n_na = int(np.asarray(state).shape[0])
        selected_nas = []
        available_mask = np.ones(current_n_na, dtype=bool)

        if strategy == 'balanced':
            # Reputation update.
            low_rep_indices = np.where(initial_reputations < 6600)[0]
            high_rep_indices = np.where(initial_reputations >= 6600)[0]

            # Reputation update.
            target_low = min(2, len(low_rep_indices), num_selections)
            target_high = min(num_selections - target_low, len(high_rep_indices))

            # Reputation update.
            low_mask = np.zeros(current_n_na, dtype=bool)
            low_mask[low_rep_indices] = True

            for _ in range(target_low):
                if np.any(low_mask):
                    selected_na = self.select_action(state, initial_reputations, low_mask)
                    selected_nas.append(selected_na)
                    low_mask[selected_na] = False
                    available_mask[selected_na] = False

            # Reputation update.
            high_mask = np.zeros(current_n_na, dtype=bool)
            high_mask[high_rep_indices] = True
            high_mask &= available_mask  # Selection logic.

            for _ in range(target_high):
                if np.any(high_mask):
                    selected_na = self.select_action(state, initial_reputations, high_mask)
                    selected_nas.append(selected_na)
                    high_mask[selected_na] = False
                    available_mask[selected_na] = False

            # Selection logic.
            remaining_needed = num_selections - len(selected_nas)
            for _ in range(remaining_needed):
                if np.any(available_mask):
                    selected_na = self.select_action(state, initial_reputations, available_mask)
                    selected_nas.append(selected_na)
                    available_mask[selected_na] = False

        elif strategy == 'top_q':
            # Q-value analysis.
            for _ in range(min(num_selections, current_n_na)):
                if np.any(available_mask):
                    selected_na = self.select_action(state, initial_reputations, available_mask)
                    selected_nas.append(selected_na)
                    available_mask[selected_na] = False

        elif strategy == 'by_group':
            # Reputation update.
            # Implementation note.
            low_rep_indices = np.where(initial_reputations < 6600)[0]
            high_rep_indices = np.where(initial_reputations >= 6600)[0]

            # Reputation update.
            low_mask = np.zeros(current_n_na, dtype=bool)
            low_mask[low_rep_indices] = True

            while len(selected_nas) < num_selections and np.any(low_mask):
                selected_na = self.select_action(state, initial_reputations, low_mask)
                selected_nas.append(selected_na)
                low_mask[selected_na] = False
                available_mask[selected_na] = False

            # Reputation update.
            high_mask = np.zeros(current_n_na, dtype=bool)
            high_mask[high_rep_indices] = True
            high_mask &= available_mask

            while len(selected_nas) < num_selections and np.any(high_mask):
                selected_na = self.select_action(state, initial_reputations, high_mask)
                selected_nas.append(selected_na)
                high_mask[selected_na] = False
                available_mask[selected_na] = False

        self.epsilon = original_epsilon
        return selected_nas[:num_selections]

DEFAULT_ADVERSARIAL_CONFIG = {
    'clean_episode_prob': 0.30,
    'curriculum': [
        {'threshold': 0.30, 'ratios': [0.0, 0.0, 0.05, 0.10]},
        {'threshold': 0.70, 'ratios': [0.0, 0.10, 0.15, 0.20]},
        {'threshold': 1.00, 'ratios': [0.0, 0.15, 0.25, 0.35]},
    ],
    'attack_types': ['TMA', 'ME', 'OSA', 'OOA'],
    'attack_params': {
        'TMA': {'t_honest_range': (20, 80), 'p_bad': 0.1},
        'ME':  {'decay_per_step': 0.01, 'p_floor': 0.0},
        'OSA': {'period': 20, 'low_p': 0.0},
        'OOA': {'low_p': 0.0},
    },
}


class Environment:
    def __init__(self, n_na, use_fixed_nas, enable_random_fluctuation, window_size=20,
                 enable_adversarial_training=False, adversarial_config=None):
        self.n_na = n_na
        self.use_fixed_nas = use_fixed_nas
        # Randomness and reproducibility settings.
        self.enable_random_fluctuation = enable_random_fluctuation
        if enable_random_fluctuation:
            print(" random fluctuation mode enabled: success rate,hunger,delay and other values will change dynamically")
        else:
            print(" fixed mode: all parameters stay at baseline values,no random fluctuation")

        self.enable_adversarial_training = bool(enable_adversarial_training)
        self.adversarial_config = adversarial_config if adversarial_config is not None else DEFAULT_ADVERSARIAL_CONFIG
        self._adv_active = False
        self._adv_progress = 0.0
        self._adv_is_malicious = np.zeros(n_na, dtype=bool)
        self._adv_attack_type = [None] * n_na
        self._adv_attack_params = [None] * n_na
        if self.enable_adversarial_training:
            print(" adversarial training enabled: trainingmessage TMA/ME/OSA/OOA attack behavior")

        # Load-balancing hunger update.
        self.hunger_growth_scale = 10.0
        self.hunger_growth_log_base = 11.0

        # Sliding-window update.
        self.window_pack_interval = 5  # Implementation note.
        self.window_queue_size = window_size  # Implementation note.
        self.na_window_queues = {}  # Sliding-window update.
        self.current_step_count = 0  # Implementation note.
        self.na_current_pack = {}  # Transaction handling.
        self.na_stain_scores = {}  # Sliding-window update.

        for na_id in range(n_na):
            self.na_window_queues[na_id] = deque(maxlen=window_size)  # Transaction handling.
            self.na_current_pack[na_id] = {
                'transactions': [],
                'success_count': 0,
                'total_count': 0,
                'reputation_changes': [],
                'start_step': 0,
                'end_step': 0
            }
            self.na_stain_scores[na_id] = 0.0
        print(f" Sliding-window queue configuration: each NA maintains an independent queue,every {self.window_pack_interval} stepspack once,queue capacity{window_size}(with stain memory)")

        if use_fixed_nas:
            # Training-loop detail.
            print(f" training with a more complex NA set (total {n_na} NAs)")
            print(" Design principle:each reputation group contains multiple NA types,forms a contrastive learning environment")

            # Randomness and reproducibility settings.
            # Randomness and reproducibility settings.

            # Reputation update.
            quarter = n_na // 4
            remaining = n_na % 4

            # Implementation note.
            group_sizes = [quarter] * 4
            for i in range(remaining):
                group_sizes[i] += 1

            print(f"NA grouping strategy: very low reputation group{group_sizes[0]}, low reputation group{group_sizes[1]}, high reputation group{group_sizes[2]}, very high reputation group{group_sizes[3]}")

            # Reputation update.
            very_low_rep = np.random.uniform(3300, 4500, group_sizes[0])  # Reputation update.
            low_rep = np.random.uniform(4500, 6600, group_sizes[1])  # Reputation update.
            high_rep = np.random.uniform(6600, 8200, group_sizes[2])  # Reputation update.
            very_high_rep = np.random.uniform(8200, 9800, group_sizes[3])  # Reputation update.

            self.fixed_initial_reputation = np.concatenate([very_low_rep, low_rep, high_rep, very_high_rep])

            # Malicious-node handling.
            success_rates_list = []
            malicious_flags_list = []  # Malicious-node handling.
            malicious_types_list = []  # Malicious-node handling.

            # Malicious-node handling.
            # Delay-related calculation.
            # Malicious-node handling.
            # Success-rate handling.
            # Success-rate handling.

            # Malicious-node handling.
            # Malicious-node handling.
            vl_count_low = int(group_sizes[0] * 0.3)
            vl_count_med = int(group_sizes[0] * 0.25)
            vl_count_high = int(group_sizes[0] * 0.15)
            vl_count_malicious = group_sizes[0] - vl_count_low - vl_count_med - vl_count_high

            vl_sr_low = np.random.uniform(0.25, 0.45, vl_count_low)  # Implementation note.
            vl_sr_med = np.random.uniform(0.55, 0.70, vl_count_med)  # Implementation note.
            vl_sr_high = np.random.uniform(0.75, 0.90, vl_count_high)  # Implementation note.

            # Malicious-node handling.
            vl_mal_type1 = max(1, vl_count_malicious // 2)  # Delay-related calculation.
            vl_mal_type4 = vl_count_malicious - vl_mal_type1  # Success-rate handling.

            vl_sr_mal_type1 = np.random.uniform(0.65, 0.80, vl_mal_type1)  # Success-rate handling.
            vl_sr_mal_type4 = np.random.uniform(0.05, 0.30, vl_mal_type4)  # Success-rate handling.

            vl_sr_malicious = np.concatenate([vl_sr_mal_type1, vl_sr_mal_type4])
            vl_malicious_types = np.concatenate([
                np.full(vl_mal_type1, 1), np.full(vl_mal_type4, 4)
            ])

            vl_success_rates = np.concatenate([vl_sr_low, vl_sr_med, vl_sr_high, vl_sr_malicious])
            vl_malicious_flags = np.concatenate([
                np.zeros(vl_count_low + vl_count_med + vl_count_high, dtype=bool),
                np.ones(vl_count_malicious, dtype=bool)
            ])
            vl_all_malicious_types = np.concatenate([
                np.zeros(vl_count_low + vl_count_med + vl_count_high, dtype=int),
                vl_malicious_types
            ])

            # Randomness and reproducibility settings.
            shuffle_indices = np.random.permutation(len(vl_success_rates))
            vl_success_rates = vl_success_rates[shuffle_indices]
            vl_malicious_flags = vl_malicious_flags[shuffle_indices]
            vl_all_malicious_types = vl_all_malicious_types[shuffle_indices]

            success_rates_list.append(vl_success_rates)
            malicious_flags_list.append(vl_malicious_flags)
            malicious_types_list.append(vl_all_malicious_types)

            # Malicious-node handling.
            # Malicious-node handling.
            l_count_low = int(group_sizes[1] * 0.25)
            l_count_med = int(group_sizes[1] * 0.30)
            l_count_high = int(group_sizes[1] * 0.20)
            l_count_malicious = group_sizes[1] - l_count_low - l_count_med - l_count_high

            l_sr_low = np.random.uniform(0.35, 0.55, l_count_low)  # Implementation note.
            l_sr_med = np.random.uniform(0.60, 0.75, l_count_med)  # Implementation note.
            l_sr_high = np.random.uniform(0.80, 0.95, l_count_high)  # Implementation note.

            # Malicious-node handling.
            l_mal_type1 = max(1, l_count_malicious // 2)  # Delay-related calculation.
            l_mal_type4 = l_count_malicious - l_mal_type1  # Reputation update.

            l_sr_mal_type1 = np.random.uniform(0.75, 0.90, l_mal_type1)  # Success-rate handling.
            l_sr_mal_type4 = np.random.uniform(0.15, 0.40, l_mal_type4)  # Success-rate handling.

            l_sr_malicious = np.concatenate([l_sr_mal_type1, l_sr_mal_type4])
            l_malicious_types = np.concatenate([
                np.full(l_mal_type1, 1), np.full(l_mal_type4, 4)
            ])

            l_success_rates = np.concatenate([l_sr_low, l_sr_med, l_sr_high, l_sr_malicious])
            l_malicious_flags = np.concatenate([
                np.zeros(l_count_low + l_count_med + l_count_high, dtype=bool),
                np.ones(l_count_malicious, dtype=bool)
            ])
            l_all_malicious_types = np.concatenate([
                np.zeros(l_count_low + l_count_med + l_count_high, dtype=int),
                l_malicious_types
            ])

            shuffle_indices = np.random.permutation(len(l_success_rates))
            l_success_rates = l_success_rates[shuffle_indices]
            l_malicious_flags = l_malicious_flags[shuffle_indices]
            l_all_malicious_types = l_all_malicious_types[shuffle_indices]

            success_rates_list.append(l_success_rates)
            malicious_flags_list.append(l_malicious_flags)
            malicious_types_list.append(l_all_malicious_types)

            # Malicious-node handling.
            # Malicious-node handling.
            h_count_high = int(group_sizes[2] * 0.45)
            h_count_med = int(group_sizes[2] * 0.25)
            h_count_low = int(group_sizes[2] * 0.10)
            h_count_malicious = group_sizes[2] - h_count_high - h_count_med - h_count_low

            h_sr_high = np.random.uniform(0.75, 0.90, h_count_high)  # Implementation note.
            h_sr_med = np.random.uniform(0.60, 0.75, h_count_med)  # Implementation note.
            h_sr_low = np.random.uniform(0.40, 0.60, h_count_low)  # Implementation note.

            # Malicious-node handling.
            # Delay-related calculation.
            h_mal_type1 = h_count_malicious  # Implementation note.

            h_sr_mal_type1 = np.random.uniform(0.82, 0.95, h_mal_type1)  # Success-rate handling.

            h_sr_malicious = h_sr_mal_type1
            h_malicious_types = np.full(h_mal_type1, 1)  # Implementation note.

            h_success_rates = np.concatenate([h_sr_high, h_sr_med, h_sr_low, h_sr_malicious])
            h_malicious_flags = np.concatenate([
                np.zeros(h_count_high + h_count_med + h_count_low, dtype=bool),
                np.ones(h_count_malicious, dtype=bool)
            ])
            h_all_malicious_types = np.concatenate([
                np.zeros(h_count_high + h_count_med + h_count_low, dtype=int),
                h_malicious_types
            ])

            shuffle_indices = np.random.permutation(len(h_success_rates))
            h_success_rates = h_success_rates[shuffle_indices]
            h_malicious_flags = h_malicious_flags[shuffle_indices]
            h_all_malicious_types = h_all_malicious_types[shuffle_indices]

            success_rates_list.append(h_success_rates)
            malicious_flags_list.append(h_malicious_flags)
            malicious_types_list.append(h_all_malicious_types)

            # Malicious-node handling.
            # Malicious-node handling.
            vh_count_very_high = int(group_sizes[3] * 0.55)
            vh_count_high = int(group_sizes[3] * 0.25)
            vh_count_med = int(group_sizes[3] * 0.05)
            vh_count_malicious = group_sizes[3] - vh_count_very_high - vh_count_high - vh_count_med

            vh_sr_very_high = np.random.uniform(0.85, 0.98, vh_count_very_high)  # Implementation note.
            vh_sr_high = np.random.uniform(0.75, 0.85, vh_count_high)  # Implementation note.
            vh_sr_med = np.random.uniform(0.65, 0.75, vh_count_med)  # Implementation note.

            # Malicious-node handling.
            # Delay-related calculation.
            vh_mal_type1 = vh_count_malicious  # Implementation note.

            vh_sr_mal_type1 = np.random.uniform(0.90, 0.98, vh_mal_type1)  # Success-rate handling.

            vh_sr_malicious = vh_sr_mal_type1
            vh_malicious_types = np.full(vh_mal_type1, 1)  # Implementation note.

            vh_success_rates = np.concatenate([vh_sr_very_high, vh_sr_high, vh_sr_med, vh_sr_malicious])
            vh_malicious_flags = np.concatenate([
                np.zeros(vh_count_very_high + vh_count_high + vh_count_med, dtype=bool),
                np.ones(vh_count_malicious, dtype=bool)
            ])
            vh_all_malicious_types = np.concatenate([
                np.zeros(vh_count_very_high + vh_count_high + vh_count_med, dtype=int),
                vh_malicious_types
            ])

            shuffle_indices = np.random.permutation(len(vh_success_rates))
            vh_success_rates = vh_success_rates[shuffle_indices]
            vh_malicious_flags = vh_malicious_flags[shuffle_indices]
            vh_all_malicious_types = vh_all_malicious_types[shuffle_indices]

            success_rates_list.append(vh_success_rates)
            malicious_flags_list.append(vh_malicious_flags)
            malicious_types_list.append(vh_all_malicious_types)

            # Implementation note.
            self.fixed_initial_success_rate = np.concatenate(success_rates_list)
            self.fixed_malicious_flags = np.concatenate(malicious_flags_list)  # Malicious-node handling.
            self.fixed_malicious_types = np.concatenate(malicious_types_list)  # Malicious-node handling.

            # Malicious-node handling.


            # Delay-related calculation.
            delay_list = []

            for group_idx, group_size in enumerate(group_sizes):
                malicious_mask = malicious_flags_list[group_idx]
                malicious_types = malicious_types_list[group_idx]
                normal_mask = ~malicious_mask

                # Delay-related calculation.
                if group_idx == 0:  # Reputation update.
                    normal_delay = np.random.uniform(0.3, 0.8, np.sum(normal_mask))
                elif group_idx == 1:  # Reputation update.
                    normal_delay = np.random.uniform(0.25, 0.65, np.sum(normal_mask))
                elif group_idx == 2:  # Reputation update.
                    normal_delay = np.random.uniform(0.15, 0.5, np.sum(normal_mask))
                else:  # Reputation update.
                    normal_delay = np.random.uniform(0.1, 0.4, np.sum(normal_mask))

                # Delay-related calculation.
                malicious_delay = np.zeros(np.sum(malicious_mask))
                mal_indices = np.where(malicious_mask)[0]

                for i, mal_idx in enumerate(mal_indices):
                    mal_type = malicious_types[mal_idx]

                    if mal_type == 1:  # Delay-related calculation.
                        # Delay-related calculation.
                        if group_idx == 0:
                            malicious_delay[i] = np.random.uniform(0.7, 1.0)  # Delay-related calculation.
                        elif group_idx == 1:
                            malicious_delay[i] = np.random.uniform(0.6, 0.9)  # Delay-related calculation.
                        elif group_idx == 2:
                            malicious_delay[i] = np.random.uniform(0.5, 0.8)  # Delay-related calculation.
                        else:
                            malicious_delay[i] = np.random.uniform(0.4, 0.7)  # Implementation note.

                    else:  # Success-rate handling.
                        # Delay-related calculation.
                        if group_idx == 0:
                            malicious_delay[i] = np.random.uniform(0.6, 0.95)  # Delay-related calculation.
                        elif group_idx == 1:
                            malicious_delay[i] = np.random.uniform(0.55, 0.9)  # Delay-related calculation.
                        # Reputation update.

                # Delay-related calculation.
                group_delay = np.zeros(group_size)
                group_delay[normal_mask] = normal_delay
                group_delay[malicious_mask] = malicious_delay
                delay_list.append(group_delay)

            self.fixed_initial_signature_delay = np.concatenate(delay_list)

            # Randomness and reproducibility settings.
            self.fixed_initial_hunger = np.random.uniform(0.0, 0.5, n_na)

            # Success-rate handling.
            self.fixed_initial_total_tx = np.random.randint(20, 80, n_na)
            self.fixed_initial_success_count = (self.fixed_initial_success_rate * self.fixed_initial_total_tx).astype(int)

            # Delay-related calculation.
            self.ideal_delay_grade = 0.0  # Delay-related calculation.
            self.max_acceptable_delay_grade = 1.0  # Delay-related calculation.

            # Randomness and reproducibility settings.

            print(" Complex NA set feature preview (containsfine-grained malicious NA types):")
            print("Index\tinitial reputation\tsuccess rate\tsignature delay grade\thunger\tdelay grade\treputation group\t\tability type\t\tmalicious type")

            # Reputation update.
            def get_reputation_group(rep):
                if rep < 4500:
                    return "very low reputation group"
                elif rep < 6600:
                    return "low reputation group"
                elif rep < 8200:
                    return "high reputation group"
                else:
                    return "very high reputation group"

            # Malicious-node handling.
            def get_malicious_type_desc(mal_type):
                if mal_type == 1:
                    return "high success rate+high delay"
                elif mal_type == 4:
                    return "traditional low success rate"
                else:
                    return "normal"

            # Malicious-node handling.
            def get_ability_type(rep, success_rate, is_malicious, mal_type):
                if is_malicious:
                    if rep < 4500:
                        return f"obvious malicious(T{mal_type})"
                    elif rep < 6600:
                        return f"low-level malicious(T{mal_type})"
                    elif rep < 8200:
                        return f"mid-level malicious(T{mal_type})"
                    else:
                        return f"high-level malicious(T{mal_type})"

                # Implementation note.
                if rep < 4500:  # Reputation update.
                    if success_rate >= 0.75:
                        return "hidden strong performer"
                    elif success_rate >= 0.55:
                        return "medium capability"
                    else:
                        return "true low capability"
                elif rep < 6600:  # Reputation update.
                    if success_rate >= 0.80:
                        return "potential performer"
                    elif success_rate >= 0.60:
                        return "medium capability"
                    else:
                        return "medium-low capability"
                elif rep < 8200:  # Reputation update.
                    if success_rate >= 0.75:
                        return "high capability"
                    elif success_rate >= 0.60:
                        return "medium capability"
                    else:
                        return "unexpected low capability"
                else:  # Reputation update.
                    if success_rate >= 0.85:
                        return "very high capability"
                    elif success_rate >= 0.75:
                        return "high capability"
                    else:
                        return "medium capability"

            for i in range(n_na):
                rep = self.fixed_initial_reputation[i]
                success_rate = self.fixed_initial_success_rate[i]

                delay = self.fixed_initial_signature_delay[i]
                delay_level = self.calculate_delay_performance(delay)
                is_malicious = self.fixed_malicious_flags[i]
                mal_type = self.fixed_malicious_types[i] if is_malicious else 0

                group = get_reputation_group(rep)
                ability_type = get_ability_type(rep, success_rate, is_malicious, mal_type)
                malicious_type_desc = get_malicious_type_desc(mal_type)

                print(f"{i}\t{rep:.1f}\t\t{success_rate:.3f}\t{delay:.1f}\t\t{self.fixed_initial_hunger[i]:.1%}\t\t{delay_level:.3f}\t\t{group}\t{ability_type}\t{malicious_type_desc}")

            # Malicious-node handling.
            very_low_indices = np.where(self.fixed_initial_reputation < 4500)[0]
            low_indices = np.where((self.fixed_initial_reputation >= 4500) & (self.fixed_initial_reputation < 6600))[0]
            high_indices = np.where((self.fixed_initial_reputation >= 6600) & (self.fixed_initial_reputation < 8200))[0]
            very_high_indices = np.where(self.fixed_initial_reputation >= 8200)[0]

            print(f"\nFine-grained NA distribution statistics (malicious NA type analysis):")

            # Malicious-node handling.
            def count_malicious_types(indices):
                type_counts = {1: 0, 2: 0, 3: 0, 4: 0}
                for i in indices:
                    if self.fixed_malicious_flags[i]:
                        mal_type = self.fixed_malicious_types[i]
                        type_counts[mal_type] += 1
                return type_counts

            # Reputation update.
            if len(very_low_indices) > 0:
                vl_malicious = sum(1 for i in very_low_indices if self.fixed_malicious_flags[i])
                vl_normal = len(very_low_indices) - vl_malicious
                vl_mal_types = count_malicious_types(very_low_indices)
                vl_high_ability = sum(1 for i in very_low_indices if not self.fixed_malicious_flags[i] and self.fixed_initial_success_rate[i] >= 0.75)
                vl_med_ability = sum(1 for i in very_low_indices if not self.fixed_malicious_flags[i] and 0.55 <= self.fixed_initial_success_rate[i] < 0.75)
                vl_low_ability = vl_normal - vl_high_ability - vl_med_ability
                print(f"very low reputation group ({len(very_low_indices)}): malicious{vl_malicious}[T1:{vl_mal_types[1]}, T2:{vl_mal_types[2]}, T3:{vl_mal_types[3]}, T4:{vl_mal_types[4]}] | normal{vl_normal}(hidden strong performer{vl_high_ability}, medium{vl_med_ability}, low capability{vl_low_ability})")

            # Reputation update.
            if len(low_indices) > 0:
                l_malicious = sum(1 for i in low_indices if self.fixed_malicious_flags[i])
                l_normal = len(low_indices) - l_malicious
                l_mal_types = count_malicious_types(low_indices)
                l_high_ability = sum(1 for i in low_indices if not self.fixed_malicious_flags[i] and self.fixed_initial_success_rate[i] >= 0.80)
                l_med_ability = sum(1 for i in low_indices if not self.fixed_malicious_flags[i] and 0.60 <= self.fixed_initial_success_rate[i] < 0.80)
                l_low_ability = l_normal - l_high_ability - l_med_ability
                print(f"low reputation group ({len(low_indices)}): malicious{l_malicious}[T1:{l_mal_types[1]}, T2:{l_mal_types[2]}, T3:{l_mal_types[3]}, T4:{l_mal_types[4]}] | normal{l_normal}(potential performer{l_high_ability}, medium{l_med_ability}, medium-low{l_low_ability})")

            # Reputation update.
            if len(high_indices) > 0:
                h_malicious = sum(1 for i in high_indices if self.fixed_malicious_flags[i])
                h_normal = len(high_indices) - h_malicious
                h_mal_types = count_malicious_types(high_indices)
                h_high_ability = sum(1 for i in high_indices if not self.fixed_malicious_flags[i] and self.fixed_initial_success_rate[i] >= 0.75)
                h_med_ability = sum(1 for i in high_indices if not self.fixed_malicious_flags[i] and 0.60 <= self.fixed_initial_success_rate[i] < 0.75)
                h_low_ability = h_normal - h_high_ability - h_med_ability
                print(f"high reputation group ({len(high_indices)}): malicious{h_malicious} | normal{h_normal}(high capability{h_high_ability}, medium capability{h_med_ability}, unexpected low capability{h_low_ability})")

            # Reputation update.
            if len(very_high_indices) > 0:
                vh_malicious = sum(1 for i in very_high_indices if self.fixed_malicious_flags[i])
                vh_normal = len(very_high_indices) - vh_malicious
                vh_very_high_ability = sum(1 for i in very_high_indices if not self.fixed_malicious_flags[i] and self.fixed_initial_success_rate[i] >= 0.85)
                vh_high_ability = sum(1 for i in very_high_indices if not self.fixed_malicious_flags[i] and 0.75 <= self.fixed_initial_success_rate[i] < 0.85)
                vh_med_ability = vh_normal - vh_very_high_ability - vh_high_ability
                print(f"very high reputation group ({len(very_high_indices)}): malicious{vh_malicious} | normal{vh_normal}(very high capability{vh_very_high_ability}, high capability{vh_high_ability}, medium capability{vh_med_ability})")

            # Malicious-node handling.
            total_malicious = np.sum(self.fixed_malicious_flags)
            total_normal = n_na - total_malicious
            print(f"\n Overall malicious NA statistics: malicious{total_malicious} ({total_malicious/n_na:.1%}), normal{total_normal} ({total_normal/n_na:.1%})")


        else:
            # Delay-related calculation.
            self.ideal_delay = 100.0
            self.max_acceptable_delay = self.ideal_delay * 3

        # Parameter handling.
        self.current_time = 30  # Implementation note.


        # Parameter handling.
        self.reset()

    def calculate_delay_performance(self, delay_grade):
        """
        Delay-related calculation.

        Args:
            delay_grade: delay grade(0.0-1.0)

        Returns:
            Delay-related calculation.
        """
        # Delay-related calculation.
        return max(0.0, min(1.0, delay_grade))

    def reset(self):
        """
        Reputation update.
        """
        if self.use_fixed_nas:
            # State handling.
            self.reputation = self.fixed_initial_reputation.copy()
            self.total_tx = self.fixed_initial_total_tx.copy()
            self.success_count = self.fixed_initial_success_count.copy()
            self.success_rate = self.fixed_initial_success_rate.copy()

            # signature delay
            self.signature_delay = self.fixed_initial_signature_delay.copy()
            # Load-balancing hunger update.
            self.hunger = self.fixed_initial_hunger.copy()
            # Load-balancing hunger update.
            # Load-balancing hunger update.
            self.last_selected_time = np.full(self.n_na, -10, dtype=int)
            for i in range(self.n_na):
                # Load-balancing hunger update.
                # Load-balancing hunger update.
                if self.hunger[i] > 0:
                    # steps = 20 * (11^hunger - 1)
                    estimated_steps = int(20 * (np.power(11, self.hunger[i]) - 1))
                    self.last_selected_time[i] = -estimated_steps
                else:
                    self.last_selected_time[i] = 0  # Load-balancing hunger update.
        else:
            # Randomness and reproducibility settings.
            self.reputation = np.random.uniform(3300, 10000, self.n_na)
            self.total_tx = np.random.randint(1, 100, self.n_na)
            self.success_count = np.array([
                np.random.randint(0, self.total_tx[i] + 1)
                for i in range(self.n_na)
            ])
            self.success_rate = self.success_count / self.total_tx

            # Randomness and reproducibility settings.
            self.signature_delay = np.random.uniform(50, 200, self.n_na)
            # Randomness and reproducibility settings.
            self.hunger = np.random.uniform(0.0, 0.5, self.n_na)
            # Load-balancing hunger update.
            self.last_selected_time = np.full(self.n_na, -10, dtype=int)
            for i in range(self.n_na):
                if self.hunger[i] > 0:
                    estimated_steps = int(20 * (np.power(11, self.hunger[i]) - 1))
                    self.last_selected_time[i] = -estimated_steps
                else:
                    self.last_selected_time[i] = 0
        # State handling.
        self.current_time = 30
        # Load-balancing hunger update.
        self.training_step = 0

        # Sliding-window update.
        self.current_step_count = 0
        for na_id in range(self.n_na):
            self.na_window_queues[na_id].clear()
            self.na_current_pack[na_id] = {
                'transactions': [],
                'success_count': 0,
                'total_count': 0,
                'reputation_changes': [],
                'start_step': 0,
                'end_step': 0
            }

        # Training-loop detail.
        self.episode_start_reputation = self.reputation.copy()
        # Reputation update.
        self.last_step_reputation = self.reputation.copy()
        # Malicious-node handling.
        self._sample_adversarial_episode()

        return self.get_state()

    def set_adversarial_progress(self, progress, active=True):
        # Training-loop detail.
        try:
            progress = float(progress)
        except (TypeError, ValueError):
            progress = 0.0
        self._adv_progress = max(0.0, min(1.0, progress))
        self._adv_active = bool(active) and self.enable_adversarial_training

    def _sample_adversarial_episode(self):
        # Malicious-node handling.

        # Malicious-node handling.
        """
        self._adv_is_malicious = np.zeros(self.n_na, dtype=bool)
        self._adv_attack_type = [None] * self.n_na
        self._adv_attack_params = [None] * self.n_na

        if not (self.enable_adversarial_training and self._adv_active):
            return

        cfg = self.adversarial_config or DEFAULT_ADVERSARIAL_CONFIG

        # Malicious-node handling.
        clean_prob = float(cfg.get('clean_episode_prob', 0.30))
        if np.random.random() < clean_prob:
            return

        # Selection logic.
        curriculum = cfg.get('curriculum', DEFAULT_ADVERSARIAL_CONFIG['curriculum'])
        stage_ratios = None
        for stage in curriculum:
            if self._adv_progress <= float(stage.get('threshold', 1.0)):
                stage_ratios = list(stage.get('ratios', [0.0]))
                break
        if stage_ratios is None:
            stage_ratios = list(curriculum[-1].get('ratios', [0.0]))
        if not stage_ratios:
            return

        malicious_ratio = float(np.random.choice(stage_ratios))
        if malicious_ratio <= 0.0:
            return

        n_malicious = int(round(self.n_na * malicious_ratio))
        if n_malicious <= 0:
            return
        n_malicious = min(n_malicious, self.n_na)
        chosen = np.random.choice(self.n_na, size=n_malicious, replace=False)

        attack_types = list(cfg.get('attack_types', DEFAULT_ADVERSARIAL_CONFIG['attack_types']))
        attack_params_cfg = cfg.get('attack_params', DEFAULT_ADVERSARIAL_CONFIG['attack_params'])
        for idx in chosen:
            atk = str(np.random.choice(attack_types)) if attack_types else 'static'
            self._adv_is_malicious[idx] = True
            self._adv_attack_type[idx] = atk
            self._adv_attack_params[idx] = self._instantiate_attack_params(atk, attack_params_cfg)

    def _instantiate_attack_params(self, attack_type, attack_params_cfg):
        Malicious-node handling.
        base = attack_params_cfg.get(attack_type, {}) if attack_params_cfg else {}
        params = dict(base)
        if attack_type == 'TMA':
            lo, hi = params.get('t_honest_range', (20, 80))
            lo = int(lo)
            hi = max(int(hi), lo + 1)
            params['t_honest'] = int(np.random.randint(lo, hi))
        return params

    def get_state(self):
        # Sliding-window update.
        weighted_success_rate = np.zeros(self.n_na, dtype=float)
        weighted_delay_grade = np.zeros(self.n_na, dtype=float)
        state_success_rate = np.zeros(self.n_na, dtype=float)
        state_delay_grade = np.zeros(self.n_na, dtype=float)
        blend_target_transactions = 10.0  # Sliding-window update.

        for i in range(self.n_na):
            window_summary = self.get_na_window_summary(i)
            global_success_rate = self.success_rate[i]
            global_delay_grade = self.calculate_delay_performance(self.signature_delay[i])

            if window_summary['total_transactions'] > 0:
                weighted_success_rate[i] = window_summary['weighted_success_rate']
                weighted_delay_grade[i] = window_summary['weighted_delay_grade']
            else:
                weighted_success_rate[i] = global_success_rate
                weighted_delay_grade[i] = global_delay_grade

            # Sliding-window update.
            confidence_alpha = min(1.0, max(0.0, window_summary['total_transactions'] / blend_target_transactions))
            state_success_rate[i] = (1.0 - confidence_alpha) * global_success_rate + confidence_alpha * weighted_success_rate[i]
            state_delay_grade[i] = (1.0 - confidence_alpha) * global_delay_grade + confidence_alpha * weighted_delay_grade[i]

        raw_state = np.column_stack([
            self.reputation,
            state_success_rate,
            state_delay_grade,
            self.hunger
        ])

        # Implementation note.
        normalized_state = raw_state.copy()
        normalized_state[:, 0] = (self.reputation - 3000) / (10000 - 3000)  # Reputation update.

        # Delay-related calculation.
        normalized_state[:, 1] = np.clip(state_success_rate, 0.0, 1.0)
        normalized_state[:, 2] = np.clip(state_delay_grade, 0.0, 1.0)

        # Load-balancing hunger update.
        normalized_state[:, 3] = np.clip(self.hunger, 0.0, 1.0)
        return normalized_state

    def _get_effective_success_rate(self, na_idx):
        Success-rate handling.

        Malicious-node handling.
        Malicious-node handling.
        """
        if not (self.enable_adversarial_training and self._adv_active and self._adv_is_malicious[na_idx]):
            return self.success_rate[na_idx]

        # Success-rate handling.
        if self.use_fixed_nas and hasattr(self, 'fixed_initial_success_rate'):
            base_sr = float(self.fixed_initial_success_rate[na_idx])
        else:
            base_sr = float(self.success_rate[na_idx])

        atk = self._adv_attack_type[na_idx]
        params = self._adv_attack_params[na_idx] or {}
        # Training-loop detail.
        step_in_ep = max(0, int(self.training_step))

        if atk == 'TMA':
            t_honest = int(params.get('t_honest', 40))
            p_bad = float(params.get('p_bad', 0.1))
            effective = base_sr if step_in_ep < t_honest else p_bad
        elif atk == 'ME':
            decay = float(params.get('decay_per_step', 0.01))
            floor = float(params.get('p_floor', 0.0))
            effective = max(floor, base_sr - decay * step_in_ep)
        elif atk == 'OSA':
            period = max(2, int(params.get('period', 20)))
            low_p = float(params.get('low_p', 0.0))
            # Success-rate handling.
            effective = low_p if (step_in_ep % period) < (period // 2) else base_sr
        elif atk == 'OOA':
            low_p = float(params.get('low_p', 0.0))
            effective = base_sr if (step_in_ep % 2 == 0) else low_p
        else:
            effective = base_sr

        return float(np.clip(effective, 0.0, 1.0))

    def step(self, action_na_index, selected_mask=None):
        """
        Implementation note.

        Args:
            Implementation note.
            Selection logic.

        Returns:
            State handling.
            Reward calculation details.
            Implementation note.
        """
        # Implementation note.
        na_idx = max(0, min(int(action_na_index), self.n_na - 1))

        # Reputation update.
        old_reputation = self.reputation[na_idx]
        old_success_rate = self.success_rate[na_idx]

        # Implementation note.
        self.current_time += 1
        # Training-loop detail.
        self.training_step += 1
        # Randomness and reproducibility settings.
        base_delay_grade = self.signature_delay[na_idx]
        if self.enable_random_fluctuation:
            # Randomness and reproducibility settings.
            current_delay_grade = base_delay_grade + np.random.uniform(-0.05, 0.05)
        else:
            # Implementation note.
            current_delay_grade = base_delay_grade + np.random.uniform(-0.01, 0.01)
        current_delay_grade = np.clip(current_delay_grade, 0.0, 1.0)  # Delay-related calculation.

        # Training-loop detail.
        effective_success_rate = self._get_effective_success_rate(na_idx)
        if self.enable_random_fluctuation:
            # Success-rate handling.
            fluctuation = np.random.uniform(-0.05, 0.05)
            effective_success_rate = np.clip(effective_success_rate + fluctuation, 0.0, 1.0)

        # Success-rate handling.
        success = np.random.random() < effective_success_rate

        # Reward calculation details.
        norm_rep = (old_reputation - 3300.0) / (10000.0 - 3300.0)
        if old_reputation < 6600:
            computed_reward = (0.4 * self.success_rate[na_idx]
                              + 0.4 * norm_rep
                              + 0.2 * self.hunger[na_idx])
        else:
            computed_reward = (0.4 * self.success_rate[na_idx]
                              + 0.2 * norm_rep
                              + 0.4 * self.hunger[na_idx])

        # Parameter handling.
        reputation_increase = 0
        reputation_decrease = 0

        if success:
            self.total_tx[na_idx] += 1
            self.success_count[na_idx] += 1
            self.success_rate[na_idx] = self.success_count[na_idx] / self.total_tx[na_idx]
            reputation_increase = computed_reward * 20
            self.reputation[na_idx] = min(10000, old_reputation + reputation_increase)
        else:
            self.total_tx[na_idx] += 1
            self.success_rate[na_idx] = self.success_count[na_idx] / self.total_tx[na_idx]
            reputation_decrease = computed_reward * 100
            self.reputation[na_idx] = max(3300, old_reputation - reputation_decrease)

        # Reward calculation details.
        #
        # Reward calculation details.
        # Reward calculation details.
        #
        # Implementation note.
        # Randomness and reproducibility settings.
        # Success-rate handling.
        # Reward calculation details.
        # Reward calculation details.
        # Reward calculation details.
        # Delay-related calculation.

        # Sliding-window update.
        window_summary = self.get_na_window_summary(na_idx)

        # Success-rate handling.
        # Implementation note.
        # Sliding-window update.
        # Sliding-window update.
        # Reward calculation details.
        if window_summary['total_transactions'] > 0:
            effective_success_rate = window_summary['weighted_success_rate']
            effective_delay_performance = window_summary['weighted_delay_grade']
        else:
            # Implementation note.
            effective_success_rate = self.success_rate[na_idx]
            effective_delay_performance = self.calculate_delay_performance(current_delay_grade)

        if window_summary['total_transactions'] < 5:
            if self.total_tx[na_idx] > 0:
                overall_success_rate = self.success_count[na_idx] / self.total_tx[na_idx]
                blended_total = max(window_summary['total_transactions'], 0)
                smoothing_target = 5
                effective_success_rate = (
                    effective_success_rate * blended_total +
                    overall_success_rate * (smoothing_target - blended_total)
                ) / smoothing_target

        # Reward calculation details.
        # Reward calculation details.
        # Reward calculation details.
        weighted_success_rate_reward = 4.0 * effective_success_rate - 2.8  # Implementation note.

        # Reward calculation details.
        # Delay-related calculation.
        # Delay-related calculation.
        # Reward calculation details.
        weighted_delay_grade_bonus = 0.8 * (1 - 2 * effective_delay_performance)  # Implementation note.

        # Randomness and reproducibility settings.
        # Implementation note.
        # Reward calculation details.
        # Reward calculation details.
        # Delay-related calculation.

        # Randomness and reproducibility settings.
        effective_hunger = self.hunger[na_idx]
        if self.enable_random_fluctuation:
            # Load-balancing hunger update.
            hunger_fluctuation = np.random.uniform(-0.1, 0.1)
            effective_hunger = np.clip(effective_hunger + hunger_fluctuation, 0.0, 1.0)

        # Delay-related calculation.
        # Reward calculation details.
        # Delay-related calculation.
        quality_weight = 0.6 * effective_success_rate + 0.4 * (1 - effective_delay_performance)

        # Load-balancing hunger update.
        # Load-balancing hunger update.
        # Implementation note.
        base_hunger_weight = 0.2 + 1.3 * (quality_weight ** 1.5)  # Implementation note.

        # Implementation note.
        if quality_weight >= 0.8:
            # Load-balancing hunger update.
            dynamic_hunger_weight = min(1.2, base_hunger_weight * 1.2)  # Implementation note.
        elif quality_weight >= 0.6:
            # Load-balancing hunger update.
            dynamic_hunger_weight = base_hunger_weight * 1.0  # Implementation note.
        elif quality_weight >= 0.4:
            # Load-balancing hunger update.
            dynamic_hunger_weight = base_hunger_weight * 0.8  # Implementation note.
        else:
            # Load-balancing hunger update.
            dynamic_hunger_weight = base_hunger_weight * 0.5  # Implementation note.

        # Reward calculation details.
        hunger_bonus = dynamic_hunger_weight * quality_weight * effective_hunger

        # Reward calculation details.
        reward = weighted_success_rate_reward + weighted_delay_grade_bonus + hunger_bonus

        # Sliding-window update.
        transaction_data = {
            'success': success,
            'delay': current_delay_grade,
            'reputation_before': old_reputation,
            'reputation_after': self.reputation[na_idx],
            'success_rate_before': old_success_rate,
            'success_rate_after': self.success_rate[na_idx],
            'hunger': self.hunger[na_idx],
            'step': self.training_step,
            'effective_success_rate': effective_success_rate,
            'effective_delay_performance': effective_delay_performance,
            'computed_reward': computed_reward,
            'quality_weight': quality_weight,
            'dynamic_hunger_weight': dynamic_hunger_weight,
            'hunger_bonus': hunger_bonus,
            'final_reward': reward,
            'weighted_success_rate_reward': effective_success_rate,
            'weighted_delay_grade_bonus': effective_delay_performance
        }
        self._update_na_window_queue(na_idx, transaction_data)

        # Validation check.
        self.current_step_count += 1
        if self.current_step_count % self.window_pack_interval == 0:
            self._pack_all_na_windows()

        # Reward calculation details.
        self._update_hunger(na_idx)

        return self.get_state(), reward, False

    def _update_na_window_queue(self, na_idx, transaction_data):
        """
         Transaction handling.

        Args:
            Implementation note.
            Transaction handling.
        """
        current_pack = self.na_current_pack[na_idx]

        # Implementation note.
        if len(current_pack['transactions']) == 0:
            current_pack['start_step'] = self.current_step_count

        # Transaction handling.
        current_pack['transactions'].append(transaction_data)
        current_pack['total_count'] += 1
        if transaction_data['success']:
            current_pack['success_count'] += 1

        # Reputation update.
        reputation_change = transaction_data['reputation_after'] - transaction_data['reputation_before']
        current_pack['reputation_changes'].append(reputation_change)

        # Implementation note.
        current_pack['end_step'] = self.current_step_count

    def _pack_all_na_windows(self):
        """
         Transaction handling.
        """
        for na_idx in range(self.n_na):
            current_pack = self.na_current_pack[na_idx]

            # Transaction handling.
            if current_pack['total_count'] > 0:
                # Delay-related calculation.
                avg_delay = sum(tx['delay'] for tx in current_pack['transactions']) / len(current_pack['transactions']) if current_pack['transactions'] else 0.0

                # Delay-related calculation.
                delay_grade = self.calculate_delay_performance(avg_delay)

                pack_success_rate = current_pack['success_count'] / current_pack['total_count']

                # Implementation note.
                queue = self.na_window_queues[na_idx]
                if len(queue) > 0:
                    w_sr, w_delay, t_weight = 0.0, 0.0, 0.0
                    for i, p in enumerate(queue):
                        w = i + 1
                        w_sr += p['success_rate'] * w
                        p_delay_grade = p.get('delay_grade', 0.0)
                        w_delay += p_delay_grade * w
                        t_weight += w
                    if t_weight > 0:
                        w_sr /= t_weight
                        w_delay /= t_weight
                    sr_anomaly = max(0.0, w_sr - pack_success_rate)
                    delay_anomaly = max(0.0, delay_grade - w_delay)
                    new_stain = 1.0 * sr_anomaly + 0.5 * delay_anomaly
                    old_stain = self.na_stain_scores.get(na_idx, 0.0)
                    self.na_stain_scores[na_idx] = max(0.0, old_stain * 0.95 + new_stain)

                # Implementation note.
                pack_summary = {
                    'start_step': current_pack['start_step'],
                    'end_step': current_pack['end_step'],
                    'transaction_count': current_pack['total_count'],
                    'success_count': current_pack['success_count'],
                    'success_rate': pack_success_rate,
                    'total_reputation_change': sum(current_pack['reputation_changes']),
                    'avg_reputation_change': sum(current_pack['reputation_changes']) / len(current_pack['reputation_changes']) if current_pack['reputation_changes'] else 0,
                    'avg_delay': avg_delay,
                    'delay_grade': delay_grade,
                    'transactions': current_pack['transactions'].copy()
                }

                # Implementation note.
                self.na_window_queues[na_idx].append(pack_summary)

                # Implementation note.
                current_pack['transactions'] = []
                current_pack['success_count'] = 0
                current_pack['total_count'] = 0
                current_pack['reputation_changes'] = []
                current_pack['start_step'] = 0
                current_pack['end_step'] = 0
            else:
                # Transaction handling.
                old_stain = self.na_stain_scores.get(na_idx, 0.0)
                self.na_stain_scores[na_idx] = max(0.0, old_stain * 0.95)

    def get_na_window_summary(self, na_idx):
        """
         Sliding-window update.

        Args:
            Implementation note.

        Returns:
            Sliding-window update.
        """
        queue = self.na_window_queues[na_idx]
        current_pack = self.na_current_pack[na_idx]

        if len(queue) == 0 and current_pack['total_count'] == 0:
            return {
                'queue_size': 0,
                'current_pack_size': 0,
                'total_transactions': 0,
                'total_success_count': 0,
                'overall_success_rate': 0.0,
                'total_reputation_change': 0.0,
                'avg_pack_success_rate': 0.0,
                'weighted_success_rate': 0.0,  # Success-rate handling.
                'weighted_avg_delay': 0.0,  # Delay-related calculation.
                'weighted_delay_grade': 0.0,  # Delay-related calculation.
                'delay_grade': "N/A",  # Implementation note.
                'step_range': None
            }

        # Implementation note.
        total_transactions = sum(pack['transaction_count'] for pack in queue)
        total_success_count = sum(pack['success_count'] for pack in queue)
        total_reputation_change = sum(pack['total_reputation_change'] for pack in queue)

        # Implementation note.
        total_transactions += current_pack['total_count']
        total_success_count += current_pack['success_count']
        total_reputation_change += sum(current_pack['reputation_changes'])

        # Success-rate handling.
        overall_success_rate = total_success_count / total_transactions if total_transactions > 0 else 0.0

        # Success-rate handling.
        pack_success_rates = [pack['success_rate'] for pack in queue if pack['transaction_count'] > 0]
        if current_pack['total_count'] > 0:
            current_pack_success_rate = current_pack['success_count'] / current_pack['total_count']
            pack_success_rates.append(current_pack_success_rate)

        avg_pack_success_rate = sum(pack_success_rates) / len(pack_success_rates) if pack_success_rates else 0.0

        # Delay-related calculation.
        weighted_success_rate = 0.0
        weighted_avg_delay = 0.0
        weighted_delay_grade = 0.0  # Delay-related calculation.
        total_weight = 0.0

        # Implementation note.
        if queue:
            for i, pack in enumerate(queue):
                # Implementation note.
                weight = i + 1  # Implementation note.

                # Delay-related calculation.
                pack_avg_delay = 0.0
                if pack['transactions']:
                    pack_avg_delay = sum(tx['delay'] for tx in pack['transactions']) / len(pack['transactions'])

                # Delay-related calculation.
                pack_delay_grade = pack.get('delay_grade', 0.0)

                weighted_success_rate += pack['success_rate'] * weight
                weighted_avg_delay += pack_avg_delay * weight
                weighted_delay_grade += pack_delay_grade * weight
                total_weight += weight

        # Implementation note.
        if current_pack['total_count'] > 0:
            current_pack_success_rate = current_pack['success_count'] / current_pack['total_count']

            # Delay-related calculation.
            current_pack_avg_delay = 0.0
            if current_pack['transactions']:
                current_pack_avg_delay = sum(tx['delay'] for tx in current_pack['transactions']) / len(current_pack['transactions'])

            # Delay-related calculation.
            current_pack_delay_grade = self.calculate_delay_performance(current_pack_avg_delay)

            # Implementation note.
            current_weight = len(queue) + 1
            weighted_success_rate += current_pack_success_rate * current_weight
            weighted_avg_delay += current_pack_avg_delay * current_weight
            weighted_delay_grade += current_pack_delay_grade * current_weight
            total_weight += current_weight

        # Implementation note.
        if total_weight > 0:
            weighted_success_rate /= total_weight
            weighted_avg_delay /= total_weight
            weighted_delay_grade /= total_weight

        # Delay-related calculation.
        if total_weight == 0:
            # Delay-related calculation.
            weighted_delay_grade = 0.5  # Implementation note.

        # Delay-related calculation.
        delay_grade = "A"
        if weighted_delay_grade > 0.75:  # Delay-related calculation.
            delay_grade = "D"
        elif weighted_delay_grade > 0.5:  # Delay-related calculation.
            delay_grade = "C"
        elif weighted_delay_grade > 0.25:  # Delay-related calculation.
            delay_grade = "B"
        else:  # Delay-related calculation.
            delay_grade = "A"

        # Implementation note.
        step_range = None
        if queue:
            min_step = min(pack['start_step'] for pack in queue)
            max_step = max(pack['end_step'] for pack in queue)
            if current_pack['total_count'] > 0:
                max_step = max(max_step, current_pack['end_step'])
            step_range = (min_step, max_step)
        elif current_pack['total_count'] > 0:
            step_range = (current_pack['start_step'], current_pack['end_step'])

        return {
            'queue_size': len(queue),
            'current_pack_size': current_pack['total_count'],
            'total_transactions': total_transactions,
            'total_success_count': total_success_count,
            'overall_success_rate': overall_success_rate,
            'total_reputation_change': total_reputation_change,
            'avg_pack_success_rate': avg_pack_success_rate,
            'weighted_success_rate': max(0.0, weighted_success_rate - 0.3 * self.na_stain_scores.get(na_idx, 0.0)),
            'raw_weighted_success_rate': weighted_success_rate,
            'weighted_avg_delay': weighted_avg_delay,
            'weighted_delay_grade': weighted_delay_grade,
            'stain_score': self.na_stain_scores.get(na_idx, 0.0),
            'delay_grade': delay_grade,
            'step_range': step_range,
            'pack_details': [
                {
                    'step_range': (pack['start_step'], pack['end_step']),
                    'transaction_count': pack['transaction_count'],
                    'success_rate': pack['success_rate'],
                    'reputation_change': pack['total_reputation_change'],
                    'weight': i + 1,  # Implementation note.
                    'avg_delay': sum(tx['delay'] for tx in pack['transactions']) / len(pack['transactions']) if pack['transactions'] else 0.0
                } for i, pack in enumerate(queue)
            ]
        }

    def print_sliding_window_summary(self, max_nas_to_show=10):
        """
         Sliding-window update.

        Args:
            Implementation note.
        """
        print(f"\n sliding-window queue statistics summary (packing interval: {self.window_pack_interval} steps, queue capacity: {self.window_queue_size})")
        print("=" * 140)

        summaries = self.get_all_nas_window_summary()

        # Success-rate handling.
        sorted_nas = sorted(summaries.items(), key=lambda x: x[1]['weighted_success_rate'], reverse=True)

        print(f"{'NA index':<6} {'queue':<6} {'current packet':<8} {'total transactions':<8} {'weighted success rate':<12} {'weighted delay':<10} {'delay grade':<8} {'reputation change':<10} {'step range':<15}")
        print("-" * 140)

        shown_count = 0
        for na_idx, summary in sorted_nas:
            if shown_count >= max_nas_to_show:
                break

            if summary['total_transactions'] > 0:
                step_range_str = f"{summary['step_range']}" if summary['step_range'] else "None"
                print(f"NA{na_idx:<4} {summary['queue_size']:<6} {summary['current_pack_size']:<8} {summary['total_transactions']:<8} {summary['weighted_success_rate']:<12.3f} {summary['weighted_avg_delay']:<10.1f} {summary['delay_grade']:<8} {summary['total_reputation_change']:<10.1f} {step_range_str:<15}")
                shown_count += 1

        # Implementation note.
        total_transactions = sum(s['total_transactions'] for s in summaries.values())
        total_success = sum(s['total_success_count'] for s in summaries.values())
        active_nas = sum(1 for s in summaries.values() if s['total_transactions'] > 0)

        # Implementation note.
        system_weighted_success_rate = 0.0
        system_weighted_delay = 0.0
        total_weight = 0.0

        for summary in summaries.values():
            if summary['total_transactions'] > 0:
                weight = summary['total_transactions']  # Transaction handling.
                system_weighted_success_rate += summary['weighted_success_rate'] * weight
                system_weighted_delay += summary['weighted_avg_delay'] * weight
                total_weight += weight

        if total_weight > 0:
            system_weighted_success_rate /= total_weight
            system_weighted_delay /= total_weight

        print("-" * 140)
        print(f"overall statistics: {active_nas} NAs have transaction records, total transactions: {total_transactions}, total successes: {total_success}")
        if total_transactions > 0:
            print(f"system overall success rate: {total_success/total_transactions:.3f}, system weighted success rate: {system_weighted_success_rate:.3f}")
            print(f"system weighted average delay: {system_weighted_delay:.1%}, average per active NA: {total_transactions/max(1, active_nas):.1f}transactions")
        print(f"current step: {self.current_step_count}")

        if shown_count < active_nas:
            print(f"(showing only the first{shown_count} most active NAs,remaining {active_nas - shown_count} NAs have transaction records)")

    def show_na_detailed_queue(self, na_idx, max_packs_to_show=5):
        """
         Implementation note.

        Args:
            Implementation note.
            Implementation note.
        """
        if na_idx >= self.n_na:
            print(f" invalid NA index: {na_idx}")
            return

        queue = self.na_window_queues[na_idx]
        current_pack = self.na_current_pack[na_idx]

        print(f"\nNA{na_idx} detailed queue information")
        print("=" * 100)

        if len(queue) == 0 and current_pack['total_count'] == 0:
            print("This NA has no transaction records yet")
            return

        # Implementation note.
        print(f"packets in the queue (total {len(queue)},in enqueue order,newer packets have higher weight):")
        print(f"{'packet number':<8} {'weight':<6} {'step range':<15} {'transaction count':<8} {'success rate':<10} {'average delay':<10} {'reputation change':<10}")
        print("-" * 100)

        shown_packs = 0
        for i, pack in enumerate(queue):
            if shown_packs >= max_packs_to_show:
                break

            weight = i + 1
            step_range = f"({pack['start_step']}-{pack['end_step']})"
            avg_delay = pack.get('avg_delay', 0.0)

            print(f"Packet {i+1:<5} {weight:<6} {step_range:<15} {pack['transaction_count']:<8} {pack['success_rate']:<10.3f} {avg_delay:<10.1%} {pack['total_reputation_change']:<10.1f}")
            shown_packs += 1

        # Implementation note.
        if current_pack['total_count'] > 0:
            current_weight = len(queue) + 1
            current_success_rate = current_pack['success_count'] / current_pack['total_count']
            current_avg_delay = sum(tx['delay'] for tx in current_pack['transactions']) / len(current_pack['transactions']) if current_pack['transactions'] else 0.0
            current_step_range = f"({current_pack['start_step']}-{current_pack['end_step']})"
            current_reputation_change = sum(current_pack['reputation_changes'])

            print(f"current packet {current_weight:<6} {current_step_range:<15} {current_pack['total_count']:<8} {current_success_rate:<10.3f} {current_avg_delay:<10.1%} {current_reputation_change:<10.1f}")

        # Implementation note.
        summary = self.get_na_window_summary(na_idx)
        print("\n weighted calculation result:")
        print(f"  - weighted success rate: {summary['weighted_success_rate']:.3f}")
        print(f"  - weighted average delay: {summary['weighted_avg_delay']:.1%}")
        print(f"  - delay grade: {summary['delay_grade']}")
        print(f"  - total transactions: {summary['total_transactions']}")
        print(f"  - queue capacity usage: {len(queue)}/{self.window_queue_size}")

        if len(queue) < max_packs_to_show and len(queue) > shown_packs:
            print(f"\n(remaining {len(queue) - shown_packs}packets not shown)")

    def get_all_nas_window_summary(self):
        """
         Sliding-window update.

        Returns:
            Implementation note.
        """
        summaries = {}
        for na_idx in range(self.n_na):
            summaries[na_idx] = self.get_na_window_summary(na_idx)
        return summaries

    def print_na_queue_details(self, na_idx, max_packs_to_show=5):
        """
         Implementation note.

        Args:
            Implementation note.
            Implementation note.
        """
        queue = self.na_window_queues[na_idx]
        current_pack = self.na_current_pack[na_idx]

        print(f"\n NA{na_idx} detailed queue information:")
        print("=" * 80)

        if len(queue) == 0 and current_pack['total_count'] == 0:
            print("  This NA has no transaction records yet")
            return

        # Implementation note.
        if len(queue) > 0:
            print(f" packed data (queue size: {len(queue)}/{self.window_queue_size}):")

            # Implementation note.
            recent_packs = list(queue)[-max_packs_to_show:]
            for i, pack in enumerate(recent_packs):
                pack_idx = len(queue) - max_packs_to_show + i
                if pack_idx < 0:
                    pack_idx = i

                print(
                    f"  Packet #{i + 1}: transactions={pack['transaction_count']}, "
                    f"success_rate={pack['success_rate']:.2f}, "
                    f"reputation_change={pack['total_reputation_change']:+.2f}"
                )

            if len(queue) > max_packs_to_show:
                print(f"  ... (remaining {len(queue) - max_packs_to_show}earlier packets)")

        # Implementation note.
        if current_pack['total_count'] > 0:
            print(f"\n current accumulated packet:")
            print(f"  steps{current_pack['start_step']}-{current_pack['end_step']}, "
                  f"transactions={current_pack['total_count']}, "
                  f"successes={current_pack['success_count']} "
                  f"({current_pack['success_count']/current_pack['total_count']:.2f}), "
                  f"reputation_change={sum(current_pack['reputation_changes']):+.2f}")
        else:
            print(f"\n current accumulated packet: empty")

        # Implementation note.
        summary = self.get_na_window_summary(na_idx)
        print(f"\nstatistics summary:")
        print(f"  total transactions: {summary['total_transactions']}")
        print(f"  total successes: {summary['total_success_count']}")
        print(f"  overall success rate: {summary['overall_success_rate']:.2f}")
        print(f"  total reputation change: {summary['total_reputation_change']:+.2f}")
        if summary['step_range']:
            print(f"  step range: {summary['step_range'][0]} - {summary['step_range'][1]}")
        print("=" * 80)

    def _update_hunger(self, selected_na_idx):
        """
        Load-balancing hunger update.

        Implementation note.
        Load-balancing hunger update.
        Load-balancing hunger update.
        Load-balancing hunger update.

        Args:
            Selection logic.
        """
        # Implementation note.
        self.last_selected_time[selected_na_idx] = self.training_step

        # Load-balancing hunger update.
        for i in range(self.n_na):
            steps_since_selected = self.training_step - self.last_selected_time[i]

            if steps_since_selected <= 0:
                self.hunger[i] = 0.0
            else:
                normalized_steps = steps_since_selected / self.hunger_growth_scale
                self.hunger[i] = min(1.0, np.log(1 + normalized_steps) / np.log(self.hunger_growth_log_base))

        # Load-balancing hunger update.
        self.hunger[selected_na_idx] = 0.0

def simulate_selected_nas_training(env, selected_nas, title, steps=100):
    """
    Reward calculation details.

    Args:
        Implementation note.
        Selection logic.
        Implementation note.
        Implementation note.

    Returns:
        Transaction handling.
    """
    print(f"\n {title} - NAtransaction simulation ({steps}transactions):")
    print("=" * 80)

    # Training-loop detail.
    original_reputation = env.reputation.copy()
    original_success_rate = env.success_rate.copy()

    original_current_time = env.current_time

    original_total_tx = env.total_tx.copy()
    original_success_count = env.success_count.copy()
    original_signature_delay = env.signature_delay.copy()
    original_hunger = env.hunger.copy()

    # Transaction handling.
    training_results = {}

    for na_idx in selected_nas:
        # State handling.
        if env.use_fixed_nas and hasattr(env, "fixed_initial_reputation"):
            env.reputation = env.fixed_initial_reputation.copy()
            env.success_rate = env.fixed_initial_success_rate.copy()
            env.total_tx = env.fixed_initial_total_tx.copy()
            env.success_count = env.fixed_initial_success_count.copy()
        else:
            env.reputation = original_reputation.copy()
            env.success_rate = original_success_rate.copy()
            env.total_tx = original_total_tx.copy()
            env.success_count = original_success_count.copy()

        env.current_time = 0  # Implementation note.

        initial_rep = env.reputation[na_idx]
        initial_success_rate = env.success_rate[na_idx]
        initial_hunger = env.hunger[na_idx]
        initial_signature_delay = env.signature_delay[na_idx]

        reputation_history = [initial_rep]
        transaction_results = []  # Transaction handling.

        print(f"\n NA {na_idx} transaction trajectory:")
        print(f"   initial attributes: reputation={initial_rep:.2f}, success rate={initial_success_rate:.3f}, signature delay grade={initial_signature_delay:.1%}, hunger={initial_hunger:.3f}")

        # Transaction handling.
        for step in range(steps):
            # Transaction handling.
            old_reputation = env.reputation[na_idx]
            old_success_rate = env.success_rate[na_idx]
            old_hunger = env.hunger[na_idx]

            env.current_time += 1


            # Randomness and reproducibility settings.
            base_delay_grade = env.signature_delay[na_idx]
            current_delay_grade = base_delay_grade + np.random.uniform(-0.05, 0.05)
            current_delay_grade = max(0.0, min(1.0, current_delay_grade))  # Implementation note.

            # Success-rate handling.
            if current_delay_grade > env.max_acceptable_delay_grade:
                success = False
                failure_reason = "signature delay grade too high"
            else:
                # Delay-related calculation.
                success = np.random.random() < env.success_rate[na_idx]
                failure_reason = None

            # Reputation update.
            norm_rep = (old_reputation - 3300.0) / (10000.0 - 3300.0)
            if old_reputation < 6600:
                computed_factor = (0.4 * env.success_rate[na_idx] +
                                 0.4 * norm_rep +
                                 0.2 * env.hunger[na_idx])
            else:
                computed_factor = (0.4 * env.success_rate[na_idx] +
                                 0.2 * norm_rep +
                                 0.4 * env.hunger[na_idx])

            # Reputation update.
            if success:
                env.total_tx[na_idx] += 1
                env.success_count[na_idx] += 1
                env.success_rate[na_idx] = env.success_count[na_idx] / env.total_tx[na_idx]
                reputation_change = computed_factor * 20
                env.reputation[na_idx] = min(10000, old_reputation + reputation_change)
            else:
                env.total_tx[na_idx] += 1
                env.success_rate[na_idx] = env.success_count[na_idx] / env.total_tx[na_idx]
                reputation_change = -computed_factor * 100
                env.reputation[na_idx] = max(3300, old_reputation + reputation_change)

            # Transaction handling.
            transaction_result = {
                'step': step + 1,
                'success': success,
                'failure_reason': failure_reason,
                'signature_delay': current_delay_grade,
                'old_reputation': old_reputation,
                'new_reputation': env.reputation[na_idx],
                'reputation_change': reputation_change,
                'old_success_rate': old_success_rate,
                'new_success_rate': env.success_rate[na_idx],
                'hunger': env.hunger[na_idx]
            }
            transaction_results.append(transaction_result)
            reputation_history.append(env.reputation[na_idx])

        # Implementation note.
        final_rep = reputation_history[-1]
        total_rep_change = final_rep - initial_rep
        successful_transactions = sum(1 for t in transaction_results if t['success'])
        transaction_success_rate = successful_transactions / steps
        avg_signature_delay = np.mean([t['signature_delay'] for t in transaction_results])
        final_success_rate = env.success_rate[na_idx]
        final_hunger = env.hunger[na_idx]

        # Implementation note.
        delay_failures = sum(1 for t in transaction_results if t['failure_reason'] == 'signature delay grade too high')
        random_failures = steps - successful_transactions - delay_failures

        training_results[na_idx] = {
            'initial_reputation': initial_rep,
            'final_reputation': final_rep,
            'reputation_change': total_rep_change,
            'initial_success_rate': initial_success_rate,
            'final_success_rate': final_success_rate,
            'transaction_success_rate': transaction_success_rate,
            'successful_transactions': successful_transactions,
            'total_transactions': steps,
            'avg_signature_delay': avg_signature_delay,
            'delay_failures': delay_failures,
            'random_failures': random_failures,
            'initial_hunger': initial_hunger,
            'final_hunger': final_hunger,
            'reputation_history': reputation_history,
            'transaction_results': transaction_results
        }

        print(f"NA {na_idx} transaction summary:")
        print(f"   reputation change: {initial_rep:.2f} -> {final_rep:.2f} ({total_rep_change:+.2f})")
        print(f"   success-rate change: {initial_success_rate:.3f} -> {final_success_rate:.3f}")
        print(f"   transaction success rate: {successful_transactions}/{steps} ({transaction_success_rate:.1%})")
        print(f"   average signature delay grade: {avg_signature_delay:.1%}")
        print(f"   failure reasons: delay too high={delay_failures}, random failures={random_failures}")
        print(f"   hunger change: {initial_hunger:.3f} -> {final_hunger:.3f}")

    # State handling.
    env.reputation = original_reputation
    env.success_rate = original_success_rate

    env.current_time = original_current_time

    env.total_tx = original_total_tx
    env.success_count = original_success_count
    env.signature_delay = original_signature_delay
    env.hunger = original_hunger

    return training_results

def create_policy_analysis_plots(agent, env):
    """
    Visualization handling.
    Visualization handling.
    Implementation note.
    Visualization handling.
    """
    print("\n" + "="*80)
    print(" creating policy analysis chart")
    print("="*80)

    # Font configuration.
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False

    # Visualization handling.
    fig, axes = plt.subplots(3, 1, figsize=(14, 18))  # Implementation note.

    # Visualization handling.
    ax1 = axes[0]

    if len(agent.action_distribution_history) > 0:
        # Implementation note.
        recent_distributions = agent.action_distribution_history[-10:]  # Implementation note.
        avg_distribution = np.mean(recent_distributions, axis=0)

        # Implementation note.
        na_indices = np.arange(len(avg_distribution))

        # Reputation update.
        colors = []
        for i in range(env.n_na):
            if env.episode_start_reputation[i] < 6600:
                colors.append('lightcoral')  # Reputation update.
            else:
                colors.append('lightblue')  # Reputation update.

        bars = ax1.bar(na_indices, avg_distribution, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)

        # Implementation note.
        top_5_indices = np.argsort(avg_distribution)[-5:]
        for idx in top_5_indices:
            ax1.annotate(f'NA{idx}\n{avg_distribution[idx]:.3f}',
                        xy=(idx, avg_distribution[idx]),
                        xytext=(0, 15), textcoords='offset points',  # Implementation note.
                        ha='center', fontsize=9, fontweight='bold')

        ax1.set_title('Policy Distribution (Final Strategy)\nAverage Action Probabilities in Recent Episodes',
                     fontsize=12, fontweight='bold', pad=20)  # Implementation note.
        ax1.set_xlabel('NA Index')
        ax1.set_ylabel('Selection Probability')

        # Implementation note.
        ax1.set_xticks(na_indices)  # Implementation note.
        ax1.set_xticklabels([f'NA{i}' for i in na_indices], rotation=45, ha='right')  # Implementation note.

        ax1.grid(True, alpha=0.3)

        # Visualization handling.
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='lightcoral', label='Low Reputation Group (<6600)'),
                          Patch(facecolor='lightblue', label='High Reputation Group (≥6600)')]
        ax1.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0.02, 0.98))  # Implementation note.

        print(f" policy distribution plot complete - based on the last 10 episodes average distribution")
        print(f"   Top-5 NAselection probability: {[f'NA{i}({avg_distribution[i]:.3f})' for i in top_5_indices]}")
    else:
        ax1.text(0.5, 0.5, 'No Policy Distribution Data Available',
                ha='center', va='center', transform=ax1.transAxes, fontsize=14)
        ax1.set_title('Policy Distribution - No Data')

    # Implementation note.
    ax2 = axes[1]

    if len(agent.policy_entropy_history) > 0:
        episodes = np.arange(len(agent.policy_entropy_history))
        entropies = agent.policy_entropy_history

        # Implementation note.
        ax2.plot(episodes, entropies, 'b-', linewidth=2, alpha=0.8, label='Policy Entropy')

        # Implementation note.
        if len(entropies) > 10:
            z = np.polyfit(episodes, entropies, 1)
            p = np.poly1d(z)
            ax2.plot(episodes, p(episodes), 'r--', alpha=0.7, label=f'Trend (slope={z[0]:.4f})')

        # Implementation note.
        if len(entropies) > 0:
            initial_entropy = entropies[0]
            final_entropy = entropies[-1]
            max_entropy = np.max(entropies)
            min_entropy = np.min(entropies)

            ax2.axhline(y=np.log(env.n_na), color='g', linestyle=':', alpha=0.7,
                       label=f'Max Possible Entropy (log({env.n_na})={np.log(env.n_na):.2f})')

            # Implementation note.
            ax2.text(0.02, 0.65, f'Initial: {initial_entropy:.3f}\nFinal: {final_entropy:.3f}\n'
                                  f'Max: {max_entropy:.3f}\nMin: {min_entropy:.3f}',
                    transform=ax2.transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        ax2.set_title('Policy Entropy Over Training\n(Lower entropy = more deterministic policy)',
                     fontsize=12, fontweight='bold')
        ax2.set_xlabel('Training Step (every 10 episodes)')
        ax2.set_ylabel('Entropy (bits)')
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc='lower right', bbox_to_anchor=(0.98, 0.02))  # Implementation note.

        # Implementation note.
        if len(entropies) > 1:
            entropy_change = entropies[-1] - entropies[0]
            if entropy_change < -0.1:
                trend_text = " policy is becoming deterministic (entropy decreased)"
            elif entropy_change > 0.1:
                trend_text = "policy is becoming random (entropy increased)"
            else:
                trend_text = "policy is relatively stable"
        else:
            trend_text = "insufficient data"

        print(f" policy entropy curve complete - {trend_text}")
        print(f"   entropy change: {entropies[0]:.3f} -> {entropies[-1]:.3f} (Δ{entropy_change:.3f})")
    else:
        ax2.text(0.5, 0.5, 'No Policy Entropy Data Available',
                ha='center', va='center', transform=ax2.transAxes, fontsize=14)
        ax2.set_title('Policy Entropy - No Data')

    # Visualization handling.
    ax3 = axes[2]

    if np.sum(agent.na_selection_frequency) > 0:
        # Selection logic.
        selection_freq_percent = agent.na_selection_frequency / np.sum(agent.na_selection_frequency) * 100

        # Visualization handling.
        n_cols = min(10, env.n_na)  # Implementation note.
        n_rows = int(np.ceil(env.n_na / n_cols))

        # Implementation note.
        heatmap_data = np.zeros((n_rows, n_cols))
        for i in range(env.n_na):
            row = i // n_cols
            col = i % n_cols
            heatmap_data[row, col] = selection_freq_percent[i]

        # Visualization handling.
        im = ax3.imshow(heatmap_data, cmap='Reds', aspect='auto', interpolation='nearest')

        # Implementation note.
        cbar = plt.colorbar(im, ax=ax3, shrink=0.8)
        cbar.set_label('Selection Frequency (%)', rotation=270, labelpad=20)

        # Implementation note.
        for i in range(n_rows):
            for j in range(n_cols):
                na_idx = i * n_cols + j
                if na_idx < env.n_na:
                    text_color = 'white' if heatmap_data[i, j] > np.max(heatmap_data) * 0.5 else 'black'
                    ax3.text(j, i, f'NA{na_idx}\n{heatmap_data[i, j]:.1f}%',
                            ha='center', va='center', color=text_color, fontsize=8)

        # Implementation note.
        ax3.set_xticks(range(n_cols))
        ax3.set_yticks(range(n_rows))
        ax3.set_xticklabels([f'Col{i}' for i in range(n_cols)])
        ax3.set_yticklabels([f'Row{i}' for i in range(n_rows)])

        ax3.set_title('NA Selection Frequency Heatmap\n(Percentage of times each NA was selected)',
                     fontsize=12, fontweight='bold')

        # Selection logic.
        most_selected = np.argmax(selection_freq_percent)
        least_selected = np.argmin(selection_freq_percent[selection_freq_percent > 0])

        print(f" NAselection-frequency heatmap complete")
        print(f"   most selected: NA{most_selected} ({selection_freq_percent[most_selected]:.1f}%)")
        print(f"   least selected: NA{least_selected} ({selection_freq_percent[least_selected]:.1f}%)")

        # Validation check.
        top_3_percent = np.sum(np.sort(selection_freq_percent)[-3:])
        if top_3_percent > 70:
            print(f"   warning: Top-3 NAof selections{top_3_percent:.1f}%,may be overfitting")
        else:
            print(f"    selection distribution is reasonable: Top-3 NAs account for {top_3_percent:.1f}%")
    else:
        ax3.text(0.5, 0.5, 'No Selection Frequency Data Available',
                ha='center', va='center', transform=ax3.transAxes, fontsize=14)
        ax3.set_title('NA Selection Frequency - No Data')

    plt.tight_layout(pad=4.0)  # Visualization handling.

    # Visualization handling.
    filename = project_path('v2_DRL_DPKI', 'policy_analysis.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()

    print(f"\npolicy analysis chart saved: {filename}")
    print("="*80)

    # Implementation note.
    print("\n Policy analysis report:")

    if len(agent.policy_entropy_history) > 0:
        print(f"1. policy entropy analysis:")
        print(f"   - initial entropy: {agent.policy_entropy_history[0]:.3f}")
        print(f"   - final entropy: {agent.policy_entropy_history[-1]:.3f}")
        print(f"   - maximum possible entropy: {np.log(env.n_na):.3f} (fully random)")
        print(f"   - determinism level: {(1 - agent.policy_entropy_history[-1]/np.log(env.n_na))*100:.1f}%")

    if np.sum(agent.na_selection_frequency) > 0:
        print(f"\n2. NA selection analysis:")
        selection_percent = agent.na_selection_frequency / np.sum(agent.na_selection_frequency) * 100
        selected_nas = np.where(selection_percent > 0)[0]
        print(f"   - selected NA count: {len(selected_nas)}/{env.n_na}")
        print(f"   - selection diversity: {len(selected_nas)/env.n_na*100:.1f}%")

        # Reputation update.
        low_rep_selections = np.sum([selection_percent[i] for i in range(env.n_na)
                                   if env.episode_start_reputation[i] < 6600])
        high_rep_selections = np.sum([selection_percent[i] for i in range(env.n_na)
                                    if env.episode_start_reputation[i] >= 6600])
        print(f"   - low-reputation group selection rate: {low_rep_selections:.1f}%")
        print(f"   - high-reputation group selection rate: {high_rep_selections:.1f}%")

    if len(agent.action_distribution_history) > 0:
        print(f"\n3. policy distribution analysis:")
        recent_dist = np.mean(agent.action_distribution_history[-10:], axis=0)
        top_5_nas = np.argsort(recent_dist)[-5:]
        print(f"   - Top-5 preferred NAs: {[f'NA{i}({recent_dist[i]:.2f})' for i in top_5_nas]}")
        concentration = np.sum(np.sort(recent_dist)[-5:])
        print(f"   - Top-5concentration: {concentration:.1%}")

        if concentration > 0.8:
            print(f"   - policy is highly concentrated,may be overfitting")
        elif concentration < 0.3:
            print(f"   - policy is too diffuse,may learninsufficient")
        else:
            print(f"   -  policy concentration is moderate")

def train_dqn(n_na, n_episodes, steps_per_episode, lr,
              update_frequency, use_fixed_nas, enable_random_fluctuation,
              generate_episode_gifs=False, curriculum_scales=None,
              curriculum_stage_episodes=None, clear_memory_on_scale_switch=True,
              enable_adversarial_training=False, adversarial_config=None):

    # Parameter handling.
    print(" Training parameter check:")
    print(f"  NA count: {n_na}")
    print(f"  training episodes: {n_episodes}")
    print(f"  steps per episode: {steps_per_episode}")
    print(f"  learning rate: {lr}")
    print(f"  update frequency: every {update_frequency} steps")
    print(f"  use fixed NA set: {use_fixed_nas}")
    print(f"  random fluctuation mode: {enable_random_fluctuation}")

    # Parameter handling.
    total_steps = n_episodes * steps_per_episode
    print(f"  total training steps: {total_steps}")

    if n_na < 5:
        print("warning:NA counttoo few,may affect learning performance")
    if n_na > 30:
        print("warning:NA counttoo many,may need more training steps")
    if lr > 0.01:
        print("warning:learning ratehigh,may make training unstable")
    if total_steps < 1000:
        print("warning:total training steps are low,the network may learn insufficiently")

    if curriculum_scales is None:
        stage_scales = [int(n_na)]
    else:
        stage_scales = [int(x) for x in curriculum_scales if int(x) > 0]
        if not stage_scales:
            raise ValueError("curriculum_scales cannot be empty")

    stage_count = len(stage_scales)
    if curriculum_stage_episodes is None:
        base = n_episodes // stage_count
        remain = n_episodes % stage_count
        stage_episodes = [base + (1 if i < remain else 0) for i in range(stage_count)]
    else:
        if len(curriculum_stage_episodes) != stage_count:
            raise ValueError("curriculum_stage_episodes length must match curriculum_scales consistent")
        stage_episodes = [int(x) for x in curriculum_stage_episodes]
        if sum(stage_episodes) != int(n_episodes):
            raise ValueError("curriculum_stage_episodes sum must equal n_episodes")

    stage_plan = list(zip(stage_scales, stage_episodes))
    stage_boundaries = []
    cumulative = 0
    for _, episodes_in_stage in stage_plan:
        cumulative += int(episodes_in_stage)
        stage_boundaries.append(cumulative)

    if len(stage_plan) > 1:
        plan_text = ", ".join([f"{scale}NAx{episodes}" for scale, episodes in stage_plan])
        print(f"  Curriculum plan: {plan_text}")
    else:
        print("  Curriculum plan: disabled(single-scale training)")

    initial_n_na = int(stage_plan[0][0])
    env = Environment(initial_n_na, use_fixed_nas=use_fixed_nas, enable_random_fluctuation=enable_random_fluctuation,
                      enable_adversarial_training=enable_adversarial_training,
                      adversarial_config=adversarial_config)
    if enable_adversarial_training:
        print(" trainingmessage:enabled(curriculum malicious ratio,attack type TMA/ME/OSA/OOA mixed)")
    agent = DQNAgent(n_features=4, n_na=initial_n_na, lr=lr, gamma=0.9,
                    epsilon_start=1.0, epsilon_end=0.01, decay_steps=15000,
                    memory_size=50000, batch_size=256, target_update=20,
                    min_memory_size=2000, update_frequency=update_frequency,
                    total_episodes=n_episodes)
    history = []
    # Training-loop detail.
    reputation_last = []

    # Training-loop detail.
    first_episode_data = []  # Training-loop detail.
    last_episode_data = []  # Training-loop detail.

    # Reward calculation details.
    step_rewards = []  # Reward calculation details.
    step_reward_steps = []  # Training-loop detail.
    reward_capture_interval = 3  # Reward calculation details.
    step_reward_buffer = []  # Reward calculation details.
    success_rates_per_episode = []  # Training-loop detail.

    # Training-loop detail.
    total_training_steps = 0
    total_updates = 0

    def warmup_experience(current_env, stage_scale):
        local_warmup_steps = 0
        while len(agent.memory) < agent.min_memory_size:
            state = current_env.reset()
            for _ in range(10):
                action = agent.select_action(state, current_env.episode_start_reputation)
                next_state, reward, done = current_env.step(action)
                agent.store(state, action, reward, next_state, done)
                state = next_state
                local_warmup_steps += 1
                if len(agent.memory) >= agent.min_memory_size:
                    break
        print(f" warm-up complete(scale{stage_scale}):collected {len(agent.memory)} experiences,executed {local_warmup_steps} steps")
        return local_warmup_steps

    print(" Warm-up phase:collecting initial experience...")
    warmup_steps = warmup_experience(env, env.n_na)
    print(f" training strategy:use fixed NA set,select one NA per step to execute the action")
    print(f"starting formal training,update frequency: every {update_frequency} steps...")

    # Training-loop detail.
    print(f"\n fixed NA set features (currentscale {env.n_na}):")
    print("Index\tinitial reputation\tsuccess rate\tsignature delay grade\thunger\tdelay grade\texpected group")
    for i in range(env.n_na):
        rep = env.fixed_initial_reputation[i] if env.use_fixed_nas else env.reputation[i]
        sr = env.fixed_initial_success_rate[i] if env.use_fixed_nas else env.success_rate[i]
        delay = env.fixed_initial_signature_delay[i] if env.use_fixed_nas else env.signature_delay[i]
        hunger = env.fixed_initial_hunger[i] if env.use_fixed_nas else env.hunger[i]
        delay_perf = env.calculate_delay_performance(delay)
        group = "low reputation group" if rep < 6600 else "high reputation group"
        # Load-balancing hunger update.
        print(f"{i}\t{rep:.1f}\t\t{sr:.3f}\t{delay:.1f}\t\t{hunger:.1%}\t\t{delay_perf:.1%}\t\t{group}")

    current_stage_idx = 0
    for ep in range(n_episodes):
        while current_stage_idx < len(stage_boundaries) - 1 and ep >= stage_boundaries[current_stage_idx]:
            current_stage_idx += 1
            stage_scale = int(stage_plan[current_stage_idx][0])
            print(f"\n switching to curriculum stage {current_stage_idx + 1}/{len(stage_plan)}: scale={stage_scale}")
            env = Environment(stage_scale, use_fixed_nas=use_fixed_nas, enable_random_fluctuation=enable_random_fluctuation,
                              enable_adversarial_training=enable_adversarial_training,
                              adversarial_config=adversarial_config)
            agent.switch_na_scale(stage_scale)
            if clear_memory_on_scale_switch:
                agent.clear_replay_buffer()
            warmup_steps += warmup_experience(env, stage_scale)

        # Training-loop detail.
        agent.update_epsilon_by_episode(ep)

        # Training-loop detail.
        current_lr = agent.update_learning_rate(ep)

        # Implementation note.
        if ep % 10 == 0:  # Training-loop detail.
            agent.lr_history.append(current_lr)
            agent.epsilon_history.append(agent.epsilon)

        # Training-loop detail.
        if ep % 100 == 0 and ep > 0:
            print(f" Episode {ep}: Learning Rate = {current_lr:.6f}")

        # Implementation note.
        if enable_adversarial_training:
            progress = ep / max(1, n_episodes - 1)
            env.set_adversarial_progress(progress, active=True)
        state = env.reset()  # State handling.

        # Training-loop detail.
        if ep == 0:
            print(f"\nFirst episode (episode #{ep + 1}) NA features:")
            print("Index\treputation\tsuccess_rate\tsignature delay grade\tdelay grade\tgroup")
            for i in range(min(env.n_na, 10)):
                group = "Low-reputation group" if env.reputation[i] < 6600 else "High-reputation group"
                delay_perf = env.calculate_delay_performance(env.signature_delay[i])
                print(f"{i}\t{env.reputation[i]:.2f}\t\t{env.success_rate[i]:.4f}\t\t{env.signature_delay[i]:.1f}\t\t{delay_perf:.3f}\t\t{group}")
            if env.n_na > 10:
                print(f"... (total {env.n_na} NAs)")
        elif ep == n_episodes - 1:
            print(f"\nLast episode (episode #{ep + 1}) NA features:")
            print("Index\treputation\tsuccess_rate\tsignature delay grade\tdelay grade\tgroup")
            for i in range(min(env.n_na, 10)):
                group = "Low-reputation group" if env.reputation[i] < 6600 else "High-reputation group"
                delay_perf = env.calculate_delay_performance(env.signature_delay[i])
                print(f"{i}\t{env.reputation[i]:.2f}\t\t{env.success_rate[i]:.4f}\t\t{env.signature_delay[i]:.1f}\t\t{delay_perf:.1%}\t\t{group}")
            if env.n_na > 10:
                print(f"... (total {env.n_na} NAs)")

        # Reward calculation details.
        ep_reward = 0
        ep_step_rewards = []  # Reward calculation details.
        ep_successes = 0  # Training-loop detail.

        # Training-loop detail.
        is_first_episode = (ep == 0)
        is_last_episode = (ep == n_episodes - 1)

        if is_first_episode or is_last_episode:
            episode_reputation_history = [env.reputation.copy()]  # Reputation update.
            episode_selected_nas = []  # Implementation note.

        # Training-loop detail.
        if is_last_episode:
            reputation_last.append(env.reputation.copy())

        for t in range(steps_per_episode):
            # Training-loop detail.
            record_policy = (ep % 10 == 0) or is_last_episode  # Training-loop detail.
            action_na = agent.select_action(state, initial_reputations=env.episode_start_reputation, record_policy=record_policy)
            next_state, reward, done = env.step(action_na)
            agent.store(state, action_na, reward, next_state, done)

            total_training_steps += 1

            # Training-loop detail.
            batch_losses = agent.maybe_update(global_step=total_training_steps)
            if batch_losses is not None:
                total_updates += len(batch_losses)
                # Training-loop detail.
                if ep == n_episodes - 1:
                    avg_loss = np.mean(batch_losses)
                    # Implementation note.

            # Reward calculation details.
            ep_reward += reward
            ep_step_rewards.append(reward)

            # Reward calculation details.
            step_reward_buffer.append(reward)
            if len(step_reward_buffer) >= reward_capture_interval:
                averaged_reward = sum(step_reward_buffer) / len(step_reward_buffer)
                step_rewards.append(averaged_reward)
                step_reward_steps.append(total_training_steps)
                step_reward_buffer.clear()

            # Reward calculation details.
            if reward > 0:
                ep_successes += 1

            state = next_state

            # Training-loop detail.
            if is_first_episode or is_last_episode:
                episode_reputation_history.append(env.reputation.copy())
                episode_selected_nas.append(action_na)
                  # Training-loop detail.
        if is_last_episode:
            reputation_last.append(env.reputation.copy())

        # Training-loop detail.
        ep_success_rate = ep_successes / steps_per_episode if steps_per_episode > 0 else 0
        ep_avg_step_reward = np.mean(ep_step_rewards) if ep_step_rewards else 0
        ep_reward_std = np.std(ep_step_rewards) if ep_step_rewards else 0

        # Training-loop detail.
        if ep % 10 == 0:  # Training-loop detail.
            with torch.no_grad():
                current_state = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
                all_q_values = agent.policy_net(current_state).squeeze(0).cpu().numpy()
                q_mean = np.mean(all_q_values)
                q_max = np.max(all_q_values)
                q_min = np.min(all_q_values)
                q_std = np.std(all_q_values)
        else:
            # Q-value analysis.
            if ep > 0 and len(history) > 0:
                last_q_data = history[-1]
                q_mean = last_q_data.get('q_mean', 0)
                q_max = last_q_data.get('q_max', 0)
                q_min = last_q_data.get('q_min', 0)
                q_std = last_q_data.get('q_std', 0)
            else:
                q_mean = q_max = q_min = q_std = 0

        # Implementation note.
        success_rates_per_episode.append(ep_success_rate)

        # Training-loop detail.
        if is_first_episode:
            first_episode_data = {
                'reputation_history': episode_reputation_history,
                'selected_nas': episode_selected_nas,
                'episode_num': ep + 1
            }
            # Export handling.
            try:
                print(f"\nfirst episodeend,export allNAparameters...")
                export_file = agent.export_na_selection_parameters(
                    state=state,
                    initial_reputations=env.episode_start_reputation,
                    env=env
                )
                print(f" first episode NAparameter export succeeded!file: {export_file}")
            except Exception as e:
                print(f" first episode NAparameter export failed: {e}")
        elif is_last_episode:
            last_episode_data = {
                'reputation_history': episode_reputation_history,
                'selected_nas': episode_selected_nas,
                'episode_num': ep + 1
            }

        history.append({
            'episode': ep,
            'total_steps': total_training_steps,
            'reward': ep_reward,
            'mean_reputation': env.reputation.mean(),
            'success_rate': ep_success_rate,
            'avg_step_reward': ep_avg_step_reward,
            'reward_std': ep_reward_std,
            'q_mean': q_mean,
            'q_max': q_max,
            'q_min': q_min,
            'q_std': q_std
        })
        if (ep+1) % 20 == 0:
            memory_status = f"memory: {len(agent.memory)}/{agent.min_memory_size}"
            update_ratio = total_updates / max(1, total_training_steps) * 100
            print(f"Episode {ep+1}, Reward: {ep_reward:.2f}, Mean Reputation: {env.reputation.mean():.2f}, "
                  f"Success Rate: {ep_success_rate:.3f}, Avg Step Reward: {ep_avg_step_reward:.2f}, "
                  f"Epsilon: {agent.epsilon:.4f}, {memory_status}, update rate: {update_ratio:.1f}%")

        # Training-loop detail.
        if (ep + 1) % 50 == 0 and ep > 0:
            print(f"\n Episode {ep+1} - QQ-value learning quality check:")
            q_values = agent.debug_q_values(state, env.episode_start_reputation)

            # Selection logic.
            low_rep_indices = np.where(env.episode_start_reputation < 6600)[0]
            high_rep_indices = np.where(env.episode_start_reputation >= 6600)[0]

            if len(low_rep_indices) > 0 and len(high_rep_indices) > 0:
                # Q-value analysis.
                top_5_indices = np.argsort(q_values.cpu().numpy())[-5:]
                top_5_low_count = np.sum([idx in low_rep_indices for idx in top_5_indices])
                top_5_high_count = np.sum([idx in high_rep_indices for idx in top_5_indices])

                print(f"  Top-5 Q-value NAs: low reputation group{top_5_low_count}, high reputation group{top_5_high_count}")

                # Implementation note.
                if top_5_high_count >= 3:
                    print("   learning quality is good:prefer high-reputationNA")
                elif top_5_high_count >= 2:
                    print("  learning quality is moderate:selection policy needs improvement")
                else:
                    print("   learning quality is poor:parameters may need adjustment")

            # Sliding-window update.
            if (ep + 1) % 100 == 0:
                env.print_sliding_window_summary(max_nas_to_show=10)

        # Implementation note.
        first_transition = int(0.15 * n_episodes)  # Implementation note.
        second_transition = int(0.5 * n_episodes)  # Implementation note.

        if ep == first_transition or ep == first_transition + 1:
            print(f" Episode {ep+1}: Epsilonfirst transition point,ε = {agent.epsilon:.4f} "
                  f"({'very fast decay -> fast decay' if ep == first_transition else 'fast-decay phase'})")
        elif ep == second_transition or ep == second_transition + 1:
            print(f" Episode {ep+1}: Epsilonsecond transition point,ε = {agent.epsilon:.4f} "
                  f"({'fast decay -> fine tuning' if ep == second_transition else 'fine-tuning phase'})")
        elif ep in [n_episodes-10, n_episodes-5, n_episodes-1]:
            print(f" Episode {ep+1}: near the end of training,ε = {agent.epsilon:.4f}")

    # Reward calculation details.
    if step_reward_buffer:
        averaged_reward = sum(step_reward_buffer) / len(step_reward_buffer)
        step_rewards.append(averaged_reward)
        step_reward_steps.append(total_training_steps)

    # Training-loop detail.
    final_episode = n_episodes - 1  # Training-loop detail.
    if final_episode % 10 != 0:  # Training-loop detail.
        current_lr = agent.update_learning_rate(final_episode)
        agent.lr_history.append(current_lr)
        agent.epsilon_history.append(agent.epsilon)
        print(f" recordlast episode {final_episode}: Learning Rate = {current_lr:.6f}, Epsilon = {agent.epsilon:.6f}")

    # Training-loop detail.
    print(f"\ntraining statistics:")
    print(f"total training steps: {total_training_steps}")
    print(f"total network update count: {total_updates}")
    print(f"update frequency: every {update_frequency} steps per training attempt")
    print(f"actualupdate rate: {total_updates/max(1, total_training_steps)*100:.2f}%")
    print(f"target network update count: {agent.learn_step//agent.target_update}")
    print(f"final epsilon value: {agent.epsilon:.4f}")

    n_na = env.n_na

    # Validation check.
    print(f"\n training completepost-training key logic check:")

    # Parameter handling.
    final_state = env.get_state()
    with torch.no_grad():
        initial_q = torch.zeros(n_na)  # Q-value analysis.
        final_q = agent.policy_net(torch.FloatTensor(final_state).unsqueeze(0).to(agent.device)).squeeze().cpu()

    q_magnitude = torch.norm(final_q).item()
    print(f"  QQ-network weight magnitude: {q_magnitude:.4f}")

    if q_magnitude < 0.1:
        print("   the network may not be sufficiently trained")
    elif q_magnitude > 100:
        print("  the network may be overfitting or the learning rate may be too high")
    else:
        print("   network weight magnitudes are normal")

    # State handling.
    print(f"  replay buffer utilization: {len(agent.memory)}/{agent.min_memory_size} "
          f"({len(agent.memory)/agent.min_memory_size*100:.1f}%)")

    # Training-loop detail.
    expected_updates = total_training_steps // update_frequency
    update_efficiency = total_updates / max(1, expected_updates) * 100
    print(f"  training efficiency: {update_efficiency:.1f}% (expected updates={expected_updates},actual={total_updates})")

    # Validation check.
    if len(agent.loss_history) > 100:
        early_loss = np.mean(agent.loss_history[:50])
        late_loss = np.mean(agent.loss_history[-50:])
        loss_improvement = (early_loss - late_loss) / early_loss * 100
        print(f"  loss improvement: {loss_improvement:.1f}% (early stage:{early_loss:.4f} -> late stage:{late_loss:.4f})")

        if loss_improvement > 20:
            print("   loss convergence is good")
        elif loss_improvement > 5:
            print("  loss improvement is limited,may need more training")
        else:
            print("   loss did not improve significantly,check hyperparameter settings")
    else:
        print("  traininginsufficient data,unable to evaluate loss convergence")

    # Training-loop detail.
    print("\n" + "="*80)
    print("use trainedDQNnetwork for finalNAselection")
    print(" training mode:fixedNAset,eachstepselect oneNA,final combination is formed through repeated selections")
    print("="*80)

    final_state = env.get_state()
    selection_result = agent.make_final_selection(final_state, env.episode_start_reputation)

    dqn_selected = selection_result['dqn_selected']
    random_selected = selection_result['random_selected']
    all_q_values = selection_result['all_q_values']
    low_rep_indices = selection_result['low_rep_indices']
    high_rep_indices = selection_result['high_rep_indices']

    print(f"\ncurrentEpisodeat the endNAstatus:")
    print("Index\tinitial reputation\tcurrent reputation\treputation change\tsuccess_rate\tsignature delay grade\tdelay grade\tQ-value\t\tgroup")
    for i in range(min(n_na, 15)):  # Implementation note.
        initial_rep = env.episode_start_reputation[i]
        current_rep = env.reputation[i]
        rep_change = current_rep - initial_rep
        group = "low initial reputation group" if initial_rep < 6600 else "high initial reputation group"
        delay_perf = env.calculate_delay_performance(env.signature_delay[i])
        print(f"{i}\t{initial_rep:.2f}\t\t{current_rep:.2f}\t\t{rep_change:+.2f}\t\t{env.success_rate[i]:.4f}\t\t{env.signature_delay[i]:.1%}\t\t{delay_perf:.1%}\t\t{all_q_values[i]:.4f}\t\t{group}")
    if n_na > 15:
        print(f"... (total {n_na} NAs,showing first15)")

    print(f"\n[DQN] DQNformed by repeated single selections{len(dqn_selected)}-NA combination (target:2low+3high):")
    print("Index\tinitial reputation\tcurrent reputation\treputation change\tsuccess_rate\tsignature delay grade\tdelay grade\tQ-value\t\tgroup\t\t\tmalicious flag")
    dqn_low_count = 0
    dqn_high_count = 0
    dqn_total_reputation = 0
    dqn_total_q_value = 0
    dqn_malicious_count = 0  # Malicious-node handling.

    for i in dqn_selected:
        initial_rep = env.episode_start_reputation[i]
        current_rep = env.reputation[i]
        rep_change = current_rep - initial_rep
        group = "low initial reputation group" if initial_rep < 6600 else "high initial reputation group"
        delay_perf = env.calculate_delay_performance(env.signature_delay[i])

        # Malicious-node handling.
        is_malicious = env.fixed_malicious_flags[i]
        if is_malicious:
            dqn_malicious_count += 1
            mal_type = env.fixed_malicious_types[i]
            if mal_type == 1:
                malicious_info = "maliciousT1(high success+high delay)"
            elif mal_type == 4:
                malicious_info = "maliciousT4(traditional low success)"
            else:
                malicious_info = "malicious(unknown type)"
                malicious_info = "malicious(unknown type)"
        else:
            malicious_info = "normal"

        if initial_rep < 6600:
            dqn_low_count += 1
        else:
            dqn_high_count += 1
        dqn_total_reputation += current_rep
        dqn_total_q_value += all_q_values[i]
        print(f"{i}\t{initial_rep:.2f}\t\t{current_rep:.2f}\t\t{rep_change:+.2f}\t\t{env.success_rate[i]:.4f}\t\t{env.signature_delay[i]:.1%}\t\t{delay_perf:.1%}\t\t{all_q_values[i]:.4f}\t\t{group}\t{malicious_info}")

    # Malicious-node handling.
    if dqn_malicious_count > 0:
        print(f"warning: DQNselection includes {dqn_malicious_count} maliciousNA!this indicates maliciousNAsuccessful disguise orDQNrecognition abilityinsufficient.")

    print(f"\n randomly selected{len(random_selected)}-NA combination (as comparison):")
    print("Index\tinitial reputation\tcurrent reputation\treputation change\tsuccess_rate\tsignature delay grade\tdelay grade\tQ-value\t\tgroup\t\t\tmalicious flag")
    random_low_count = 0
    random_high_count = 0
    random_total_reputation = 0
    random_total_q_value = 0
    random_malicious_count = 0  # Randomness and reproducibility settings.

    for i in random_selected:
        initial_rep = env.episode_start_reputation[i]
        current_rep = env.reputation[i]
        rep_change = current_rep - initial_rep
        group = "low initial reputation group" if initial_rep < 6600 else "high initial reputation group"
        delay_perf = env.calculate_delay_performance(env.signature_delay[i])

        # Malicious-node handling.
        is_malicious = env.fixed_malicious_flags[i]
        if is_malicious:
            random_malicious_count += 1
            mal_type = env.fixed_malicious_types[i]
            if mal_type == 1:
                malicious_info = "maliciousT1(high success+high delay)"
            elif mal_type == 4:
                malicious_info = "maliciousT4(traditional low success)"
            else:
                malicious_info = "malicious(unknown type)"
        else:
            malicious_info = "normal"

        if initial_rep < 6600:
            random_low_count += 1
        else:
            random_high_count += 1
        random_total_reputation += current_rep
        random_total_q_value += all_q_values[i]
        print(f"{i}\t{initial_rep:.2f}\t\t{current_rep:.2f}\t\t{rep_change:+.2f}\t\t{env.success_rate[i]:.4f}\t\t{env.signature_delay[i]:.1%}\t\t{delay_perf:.1%}\t\t{all_q_values[i]:.4f}\t\t{group}\t{malicious_info}")

    # Randomness and reproducibility settings.
    if random_malicious_count > 0:
        print(f"random selection includes {random_malicious_count} maliciousNA (this is the expected random result).")

    # Training-loop detail.
    dqn_training_results = simulate_selected_nas_training(env, dqn_selected, "DQN-selected NA training simulation", steps=100)

    # Sliding-window update.
    env.print_sliding_window_summary(max_nas_to_show=15)
    random_training_results = simulate_selected_nas_training(env, random_selected, "randomly selected NA training simulation", steps=100)

    print(f"\nselection-strategy comparison analysis (full training simulation comparison):")
    print(f"{'metrics':<25} {'DQNselection':<15} {'random selection':<15} {'DQNAdvantages':<15}")
    print("-" * 70)
    print(f"{'low reputation groupcount':<25} {dqn_low_count:<15} {random_low_count:<15} {'' if dqn_low_count >= 2 else '':<15}")
    print(f"{'high reputation groupcount':<25} {dqn_high_count:<15} {random_high_count:<15} {'' if dqn_high_count >= 3 else '':<15}")
    print(f"{'maliciousNA count':<25} {dqn_malicious_count:<15} {random_malicious_count:<15} {'fewer' if dqn_malicious_count < random_malicious_count else ('same' if dqn_malicious_count == random_malicious_count else 'more'):<15}")

    # Training-loop detail.
    dqn_avg_initial_rep = sum(dqn_training_results[i]['initial_reputation'] for i in dqn_selected) / len(dqn_selected)
    dqn_avg_final_rep = sum(dqn_training_results[i]['final_reputation'] for i in dqn_selected) / len(dqn_selected)
    dqn_avg_rep_change = sum(dqn_training_results[i]['reputation_change'] for i in dqn_selected) / len(dqn_selected)
    dqn_avg_transaction_success_rate = sum(dqn_training_results[i]['transaction_success_rate'] for i in dqn_selected) / len(dqn_selected)
    dqn_total_successful_transactions = sum(dqn_training_results[i]['successful_transactions'] for i in dqn_selected)
    dqn_avg_signature_delay = sum(dqn_training_results[i]['avg_signature_delay'] for i in dqn_selected) / len(dqn_selected)

    random_avg_initial_rep = sum(random_training_results[i]['initial_reputation'] for i in random_selected) / len(random_selected)
    random_avg_final_rep = sum(random_training_results[i]['final_reputation'] for i in random_selected) / len(random_selected)
    random_avg_rep_change = sum(random_training_results[i]['reputation_change'] for i in random_selected) / len(random_selected)
    random_avg_transaction_success_rate = sum(random_training_results[i]['transaction_success_rate'] for i in random_selected) / len(random_selected)
    random_total_successful_transactions = sum(random_training_results[i]['successful_transactions'] for i in random_selected)
    random_avg_signature_delay = sum(random_training_results[i]['avg_signature_delay'] for i in random_selected) / len(random_selected)

    print(f"{'average reputation before training':<25} {dqn_avg_initial_rep:<15.2f} {random_avg_initial_rep:<15.2f} {dqn_avg_initial_rep - random_avg_initial_rep:+.2f}")
    print(f"{'average reputation after training':<25} {dqn_avg_final_rep:<15.2f} {random_avg_final_rep:<15.2f} {dqn_avg_final_rep - random_avg_final_rep:+.2f}")
    print(f"{'average reputation improved':<25} {dqn_avg_rep_change:<15.2f} {random_avg_rep_change:<15.2f} {dqn_avg_rep_change - random_avg_rep_change:+.2f}")
    print(f"{'transaction success rate':<25} {dqn_avg_transaction_success_rate:<15.1%} {random_avg_transaction_success_rate:<15.1%} {'+' if dqn_avg_transaction_success_rate > random_avg_transaction_success_rate else ''}{(dqn_avg_transaction_success_rate - random_avg_transaction_success_rate):.1%}")
    print(f"{'total successful transactions':<25} {dqn_total_successful_transactions:<15} {random_total_successful_transactions:<15} {dqn_total_successful_transactions - random_total_successful_transactions:+}")
    print(f"{'average signature delay grade':<25} {dqn_avg_signature_delay:<15.3f} {random_avg_signature_delay:<15.3f} {dqn_avg_signature_delay - random_avg_signature_delay:+.3f}")

    # Visualization handling.
    print(f"\n create selection-strategy comparison animation...")
    create_comparison_strategy_gif(env, dqn_selected, random_selected, dqn_training_results, random_training_results)

    dqn_avg_q_value = dqn_total_q_value / len(dqn_selected) if dqn_selected else 0
    random_avg_q_value = random_total_q_value / len(random_selected) if random_selected else 0
    print(f"{'average Q-value':<25} {dqn_avg_q_value:<15.4f} {random_avg_q_value:<15.4f} {dqn_avg_q_value - random_avg_q_value:+.4f}")

    print(f"\n QQ-value analysis (fixedNAset):")
    if len(low_rep_indices) > 0:
        low_q_values = all_q_values[low_rep_indices]
        print(f"low reputation groupQ-value range: {low_q_values.min():.4f} ~ {low_q_values.max():.4f} (average: {low_q_values.mean():.4f})")
    if len(high_rep_indices) > 0:
        high_q_values = all_q_values[high_rep_indices]
        print(f"high reputation groupQ-value range: {high_q_values.min():.4f} ~ {high_q_values.max():.4f} (average: {high_q_values.mean():.4f})")

    # Delay-related calculation.
    print(f"\n signature-delay performance analysis:")
    all_delays = [env.signature_delay[i] for i in range(n_na)]
    all_delay_perfs = [env.calculate_delay_performance(delay) for delay in all_delays]

    print(f"signature delay graderange: {min(all_delays):.3f} ~ {max(all_delays):.3f} (average: {np.mean(all_delays):.3f})")
    print(f"delay grade: {min(all_delay_perfs):.3f} ~ {max(all_delay_perfs):.3f} (average: {np.mean(all_delay_perfs):.3f})")

    # Delay-related calculation.
    if len(low_rep_indices) > 0:
        low_delays = [all_delays[i] for i in low_rep_indices]
        low_delay_perfs = [all_delay_perfs[i] for i in low_rep_indices]
        print(f"low reputation groupdelay grade: {np.mean(low_delays):.3f} (grade: {np.mean(low_delay_perfs):.3f})")
    if len(high_rep_indices) > 0:
        high_delays = [all_delays[i] for i in high_rep_indices]
        high_delay_perfs = [all_delay_perfs[i] for i in high_rep_indices]
        print(f"high reputation groupdelay grade: {np.mean(high_delays):.3f} (grade: {np.mean(high_delay_perfs):.3f})")

    # Delay-related calculation.
    print(f"delay standard: delay graderange0.0-1.0 (0.0=fastest, 1.0=slowest)")

    # Q-value analysis.
    print(f"\n QQ-value learning analysis:")
    print("Index\tinitial reputation\tsuccess rate\tQ-value\t\tsignature delay grade\thunger\tdelay grade\tcomposite score\tis reasonable")

    # Implementation note.
    na_scores = []
    for i in range(n_na):
        initial_rep = env.episode_start_reputation[i]
        success_rate = env.success_rate[i]
        delay_perf = env.calculate_delay_performance(env.signature_delay[i])
        # Delay-related calculation.
        rep_score = (initial_rep - 3300) / (10000 - 3300)  # Reputation update.
        composite_score = (0.4 * success_rate +
                           0.3 * (1 - delay_perf) +
                           0.2 * rep_score +
                           0.1 * env.hunger[i])
        na_scores.append(composite_score)

    na_scores = np.array(na_scores)
    q_values_array = np.array(all_q_values)

    # Q-value analysis.
    correlation = np.corrcoef(na_scores, q_values_array)[0, 1]

    for i in range(n_na):
        initial_rep = env.episode_start_reputation[i]
        success_rate = env.success_rate[i]
        q_val = all_q_values[i]
        delay = env.signature_delay[i]
        delay_perf = env.calculate_delay_performance(delay)
        composite_score = na_scores[i]

        # Q-value analysis.
        # Q-value analysis.
        q_percentile = (q_val - q_values_array.min()) / (q_values_array.max() - q_values_array.min())
        score_percentile = (composite_score - na_scores.min()) / (na_scores.max() - na_scores.min())

        # Q-value analysis.
        rank_diff = abs(q_percentile - score_percentile)
        if rank_diff <= 0.3:
            reasonable = " reasonable"
        elif rank_diff <= 0.5:
            reasonable = "△ moderate"
        else:
            reasonable = " not reasonable"

        print(f"{i}\t{initial_rep:.1f}\t\t{success_rate:.3f}\t{q_val:.4f}\t\t{delay:.1%}\t\t{env.hunger[i]:.1%}\t\t{delay_perf:.1%}\t\t{composite_score:.3f}\t\t{reasonable}")

    print(f"\n QQ-value learning statistics:")
    print(f"QQ-value and composite-score correlation: {correlation:.3f}")
    if correlation > 0.7:
        print(" learning performancestrong:QQ-values reflectNA composite quality")
    elif correlation > 0.5:
        print(" learning performance is good:QQ-values generally reflectNA composite quality")
    elif correlation > 0.3:
        print("△ learning performance is moderate:QQ-values partially reflectNA composite quality,may need more training")
    else:
        print(" learning performance is poor:QQ-value andNAcomposite quality correlation is weak,recommend checking training parameters")

    # Selection logic.
    selected_idx = dqn_selected

    # Training-loop detail.
    plt.figure(figsize=(12, 8))
    for i in range(n_na):
        # Visualization handling.
        if i in selected_idx:
            # Implementation note.
            plt.plot(range(len(reputation_last)), [r[i] for r in reputation_last],
                    linewidth=3, marker='o', markersize=4, markevery=10,
                    label=f'[DQN] NA {i} (DQN Selected)')
        else:
            # Implementation note.
            plt.plot(range(len(reputation_last)), [r[i] for r in reputation_last],
                    linewidth=1, alpha=0.7, label=f'NA {i}')

    # Visualization handling.
    for i in selected_idx:
        final_reputation = env.reputation[i]
        plt.scatter(len(reputation_last)-1, final_reputation,
                   s=200, marker='*', color='gold', edgecolor='red', linewidth=2,
                   zorder=10)
        # Q-value analysis.
        q_value = all_q_values[i]
        plt.annotate(f'DQN Selected NA{i}\nQ-value: {q_value:.4f}',
                    xy=(len(reputation_last)-1, final_reputation),
                    xytext=(10, 10), textcoords='offset points',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                    fontsize=8, ha='left')

    # Implementation note.
    plt.axhline(y=6600, color='red', linestyle='--', linewidth=2, label='Reputation Threshold (6600)')

    plt.xlabel('Step')
    plt.ylabel('Reputation')
    plt.title('Last Episode Reputation Trajectory - Fixed NA Set Training Results\n([DQN] = Final Multi-Selection Combination)')
    plt.legend(loc='upper left', bbox_to_anchor=(1,1), fontsize='small')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # Visualization handling.
    trajectory_path = project_path('v2_DRL_DPKI', 'last_episode_reputation_trajectory.png')
    plt.savefig(trajectory_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Last episode reputation trajectory saved as: {trajectory_path}")

    # Visualization handling.
    if generate_episode_gifs:
        print("\nGenerating NA reputation dynamic GIF animations for first and last episodes...")
        if first_episode_data:
            create_episode_reputation_animation(first_episode_data, n_na, "First Episode")
        if last_episode_data:
            create_episode_reputation_animation(last_episode_data, n_na, "Last Episode")
    else:
        print("\nSkipping episode reputation GIF generation (disabled by configuration).")

    # Visualization handling.
    create_policy_analysis_plots(agent, env)

    # Reward calculation details.
    agent.step_reward_history = step_rewards
    agent.step_reward_steps = step_reward_steps

    return pd.DataFrame(history), agent.loss_history, agent

def create_episode_reputation_animation(episode_data, n_na, title_prefix):
    """
    Training-loop detail.

    Args:
        Training-loop detail.
        Implementation note.
        Visualization handling.
    """
    reputation_history = episode_data['reputation_history']
    selected_nas = episode_data['selected_nas']
    episode_num = episode_data['episode_num']

    print(f"creating{title_prefix} Episode {episode_num} GIF animation...")

    # Visualization handling.
    fig, ax = plt.subplots(figsize=(14, 10))

    # Implementation note.
    colors = plt.cm.tab20(np.linspace(0, 1, n_na))

    # Implementation note.
    steps = range(len(reputation_history))
    all_reputations = [rep for step_rep in reputation_history for rep in step_rep]
    min_reputation = min(all_reputations) - 100
    max_reputation = max(all_reputations) + 200

    # Implementation note.
    ax.set_xlim(0, len(steps) - 1)
    ax.set_ylim(min_reputation, max_reputation)
    ax.set_xlabel('Step', fontsize=12)
    ax.set_ylabel('Reputation', fontsize=12)
    ax.grid(True, alpha=0.3)

    # Implementation note.
    ax.axhline(y=6600, color='red', linestyle='--', linewidth=2,
               label='Reputation Threshold (6600)', alpha=0.8)

    # Implementation note.
    lines = []
    points = []
    selected_markers = []  # Implementation note.

    for i in range(n_na):
        # Implementation note.
        line, = ax.plot([], [], color=colors[i], linewidth=2, alpha=0.7, label=f'NA {i}')
        lines.append(line)

        # Implementation note.
        point, = ax.plot([], [], 'o', color=colors[i], markersize=8, alpha=0.9)
        points.append(point)

        # Implementation note.
        marker, = ax.plot([], [], '*', color='red', markersize=20, alpha=1.0)
        selected_markers.append(marker)

    # Selection logic.
    step_text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                       fontsize=14, verticalalignment='top', weight='bold',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.8))

    # Visualization handling.
    if n_na <= 10:
        ax.legend(loc='upper left', bbox_to_anchor=(1, 1), fontsize='small')

    def animate(frame):
        # Implementation note.
        current_step = frame

        # Implementation note.
        selected_na = selected_nas[current_step] if current_step < len(selected_nas) else -1
        ax.set_title(f'{title_prefix} (Episode {episode_num}) - Step {current_step + 1}\n' +
                    f'Selected NA: {selected_na}' if selected_na != -1 else f'{title_prefix} (Episode {episode_num}) - Initial State',
                    fontsize=14, weight='bold')

        # Implementation note.
        for i in range(n_na):
            # Implementation note.
            if current_step < len(reputation_history):
                x_data = list(range(current_step + 1))
                y_data = [reputation_history[j][i] for j in range(current_step + 1)]

                # Implementation note.
                is_selected = (current_step < len(selected_nas) and selected_nas[current_step] == i)

                # Implementation note.
                if is_selected:
                    # Implementation note.
                    lines[i].set_linewidth(6)
                    lines[i].set_alpha(1.0)
                else:
                    # Implementation note.
                    lines[i].set_linewidth(2)
                    lines[i].set_alpha(0.7)

                # Implementation note.
                lines[i].set_data(x_data, y_data)

                # Implementation note.
                if len(x_data) > 0:
                    points[i].set_data([x_data[-1]], [y_data[-1]])

                # Implementation note.
                if is_selected:
                    selected_markers[i].set_data([current_step], [reputation_history[current_step][i]])
                else:
                    selected_markers[i].set_data([], [])
            else:
                # Implementation note.
                lines[i].set_data([], [])
                points[i].set_data([], [])
                selected_markers[i].set_data([], [])

        # Implementation note.
        if current_step < len(selected_nas):
            selected_na = selected_nas[current_step]
            step_text.set_text(f'Step: {current_step + 1}\nSelected NA: {selected_na}\n' +
                              f'NA{selected_na} Current Reputation: {reputation_history[current_step + 1][selected_na]:.1f}'
                              if current_step + 1 < len(reputation_history) else f'Step: {current_step + 1}\nSelected NA: {selected_na}')
        else:
            step_text.set_text(f'Step: {current_step + 1}\nInitial State')

        return lines + points + selected_markers + [step_text]

    # State handling.
    total_frames = len(reputation_history)
    anim = animation.FuncAnimation(fig, animate, frames=total_frames,
                                 interval=400, blit=True, repeat=True)  # Implementation note.

    # Implementation note.
    filename = f'{title_prefix.replace(" ", "_").lower()}_episode_{episode_num}_reputation_animation.gif'

    try:
        # Implementation note.
        animation_dir = project_path('v2_DRL_DPKI', 'episode_animations')
        os.makedirs(animation_dir, exist_ok=True)
        full_path = os.path.join(animation_dir, filename)

        anim.save(full_path, writer='pillow', fps=2.5)  # Implementation note.
        print(f" {title_prefix} GIF animation saved as: {full_path}")
    except Exception as e:
        print(f" Error saving {title_prefix} animation: {e}")

    # Implementation note.
    plt.close(fig)

def create_comparison_strategy_gif(env, dqn_selected, random_selected, dqn_training_results, random_training_results, steps=100):
    """
    Randomness and reproducibility settings.

    Args:
        Implementation note.
        Selection logic.
        Randomness and reproducibility settings.
        Training-loop detail.
        Randomness and reproducibility settings.
        Implementation note.
    """
    print(" creating selection-strategy comparison animation...")

    # Visualization handling.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

    # Reputation update.
    all_selected_nas = list(set(dqn_selected + random_selected))

    # Implementation note.
    # Visualization handling.
    colors = plt.cm.tab10(np.linspace(0, 1, 10))  # Implementation note.
    additional_colors = plt.cm.tab20(np.linspace(0, 1, 20))  # Implementation note.
    all_colors = np.vstack([colors, additional_colors])  # Implementation note.

    # Selection logic.
    dqn_colors = {}
    for i, na_idx in enumerate(dqn_selected):
        dqn_colors[na_idx] = all_colors[i % len(all_colors)]

    # Randomness and reproducibility settings.
    random_colors = {}
    for i, na_idx in enumerate(random_selected):
        color_idx = (i + len(dqn_selected)) % len(all_colors)
        random_colors[na_idx] = all_colors[color_idx]

    # Implementation note.
    all_reputations = []
    max_steps = 0

    # Reputation update.
    for na_idx in dqn_selected:
        if na_idx in dqn_training_results:
            rep_history = dqn_training_results[na_idx]['reputation_history']
            all_reputations.extend(rep_history)
            max_steps = max(max_steps, len(rep_history))

    # Randomness and reproducibility settings.
    for na_idx in random_selected:
        if na_idx in random_training_results:
            rep_history = random_training_results[na_idx]['reputation_history']
            all_reputations.extend(rep_history)
            max_steps = max(max_steps, len(rep_history))

    if not all_reputations:
        print(" not enough data to create an animation")
        return

    min_reputation = min(all_reputations) - 100
    max_reputation = max(all_reputations) + 200

    # Visualization handling.
    for ax, title in zip([ax1, ax2], ['DQN Selected NA Reputation Trajectory', 'Random Selected NA Reputation Trajectory']):
        ax.set_xlim(0, max_steps - 1)
        ax.set_ylim(min_reputation, max_reputation)
        ax.set_xlabel('Training Steps', fontsize=12)
        ax.set_ylabel('Reputation', fontsize=12)
        ax.set_title(title, fontsize=14, weight='bold')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=6600, color='red', linestyle='--', linewidth=2, alpha=0.8, label='Threshold (6600)')

    # Implementation note.
    dqn_lines = {}
    random_lines = {}
    dqn_points = {}
    random_points = {}

    # Selection logic.
    for i, na_idx in enumerate(dqn_selected):
        if na_idx in dqn_training_results:
            dqn_color = dqn_colors[na_idx]

            # Malicious-node handling.
            is_malicious = env.fixed_malicious_flags[na_idx]
            if is_malicious:
                mal_type = env.fixed_malicious_types[na_idx]
                # Malicious-node handling.
                line, = ax1.plot([], [], color=dqn_color, linewidth=4, linestyle='--', alpha=0.9,
                               label=f'[MAL-T{mal_type}] NA {na_idx}' if i < 5 else "")
                point, = ax1.plot([], [], 's', color=dqn_color, markersize=10, alpha=0.9,
                                markeredgecolor='red', markeredgewidth=2)  # Implementation note.
            else:
                # Implementation note.
                line, = ax1.plot([], [], color=dqn_color, linewidth=3, alpha=0.8,
                               label=f'[NORM] NA {na_idx}' if i < 5 else "")
                point, = ax1.plot([], [], 'o', color=dqn_color, markersize=8, alpha=0.9)

            dqn_lines[na_idx] = line
            dqn_points[na_idx] = point

    # Randomness and reproducibility settings.
    for i, na_idx in enumerate(random_selected):
        if na_idx in random_training_results:
            random_color = random_colors[na_idx]

            # Malicious-node handling.
            is_malicious = env.fixed_malicious_flags[na_idx]
            if is_malicious:
                mal_type = env.fixed_malicious_types[na_idx]
                # Malicious-node handling.
                line, = ax2.plot([], [], color=random_color, linewidth=4, linestyle='--', alpha=0.9,
                               label=f'[MAL-T{mal_type}] NA {na_idx}' if i < 5 else "")
                point, = ax2.plot([], [], 's', color=random_color, markersize=10, alpha=0.9,
                                markeredgecolor='red', markeredgewidth=2)  # Implementation note.
            else:
                # Implementation note.
                line, = ax2.plot([], [], color=random_color, linewidth=3, alpha=0.8,
                               label=f'[NORM] NA {na_idx}' if i < 5 else "")
                point, = ax2.plot([], [], 'o', color=random_color, markersize=8, alpha=0.9)

            random_lines[na_idx] = line
            random_points[na_idx] = point

    # Visualization handling.
    ax1.legend(loc='upper left', fontsize='small')
    ax2.legend(loc='upper left', fontsize='small')

    # Implementation note.
    dqn_text = ax1.text(0.02, 0.02, '', transform=ax1.transAxes, fontsize=10,
                        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
    random_text = ax2.text(0.02, 0.02, '', transform=ax2.transAxes, fontsize=10,
                          bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.8))

    def animate(frame):
        # Implementation note.
        current_step = frame

        # Selection logic.
        dqn_current_reps = []
        for na_idx in dqn_selected:
            if na_idx in dqn_training_results and na_idx in dqn_lines:
                rep_history = dqn_training_results[na_idx]['reputation_history']
                if current_step < len(rep_history):
                    x_data = list(range(current_step + 1))
                    y_data = rep_history[:current_step + 1]

                    dqn_lines[na_idx].set_data(x_data, y_data)
                    if len(x_data) > 0:
                        dqn_points[na_idx].set_data([x_data[-1]], [y_data[-1]])
                        dqn_current_reps.append(y_data[-1])

        # Randomness and reproducibility settings.
        random_current_reps = []
        for na_idx in random_selected:
            if na_idx in random_training_results and na_idx in random_lines:
                rep_history = random_training_results[na_idx]['reputation_history']
                if current_step < len(rep_history):
                    x_data = list(range(current_step + 1))
                    y_data = rep_history[:current_step + 1]

                    random_lines[na_idx].set_data(x_data, y_data)
                    if len(x_data) > 0:
                        random_points[na_idx].set_data([x_data[-1]], [y_data[-1]])
                        random_current_reps.append(y_data[-1])

        # Implementation note.
        if dqn_current_reps:
            dqn_avg = np.mean(dqn_current_reps)
            dqn_std = np.std(dqn_current_reps)
            dqn_text.set_text(f'Step: {current_step}\nDQN Selection Stats:\nAvg Reputation: {dqn_avg:.1f}\nStd Dev: {dqn_std:.1f}\nNA Count: {len(dqn_current_reps)}')

        if random_current_reps:
            random_avg = np.mean(random_current_reps)
            random_std = np.std(random_current_reps)
            random_text.set_text(f'Step: {current_step}\nRandom Selection Stats:\nAvg Reputation: {random_avg:.1f}\nStd Dev: {random_std:.1f}\nNA Count: {len(random_current_reps)}')

        return list(dqn_lines.values()) + list(dqn_points.values()) + list(random_lines.values()) + list(random_points.values()) + [dqn_text, random_text]

    # Implementation note.
    total_frames = max_steps
    anim = animation.FuncAnimation(fig, animate, frames=total_frames,
                                 interval=200, blit=True, repeat=True)  # Implementation note.

    # Implementation note.
    filename = 'strategy_comparison_reputation_animation.gif'

    try:
        # Implementation note.
        animation_dir = project_path('v2_DRL_DPKI', 'episode_animations')
        os.makedirs(animation_dir, exist_ok=True)
        full_path = os.path.join(animation_dir, filename)

        anim.save(full_path, writer='pillow', fps=5)  # 5 FPS
        print(f" selection-strategy comparison animation saved: {full_path}")

        # Implementation note.
        print(f"animation statistics:")
        print(f"   NAs selected by DQN: {len(dqn_selected)} - {dqn_selected}")
        print(f"   randomly selectedNA: {len(random_selected)} - {random_selected}")
        print(f"   total animation frames: {total_frames}")
        print(f"   animation duration: {total_frames/5:.1f}s")

    except Exception as e:
        print(f" failed to save selection-strategy comparison animation: {e}")

    # Implementation note.
    plt.close(fig)

# Visualization handling.
if __name__ == "__main__":
    print(" DQN-based NA selection optimization - Curriculumcross-scale training")
    print("="*60)

    # Implementation note.
    # Implementation note.
    # Training-loop detail.
    curriculum_scales         = [20,  50, 100, 200, 400]
    # Training-loop detail.
    curriculum_stage_episodes = [40,  40,  45,  55,  80]
    total_episodes = sum(curriculum_stage_episodes)  # = 260
    # ─────────────────────────────────────────────────────────────

    df, loss_history, agent = train_dqn(
        n_na=curriculum_scales[0],
        n_episodes=total_episodes,
        steps_per_episode=200,
        lr=0.001,
        update_frequency=4,
        use_fixed_nas=True,
        enable_random_fluctuation=False,
        curriculum_scales=curriculum_scales,
        curriculum_stage_episodes=curriculum_stage_episodes,
        clear_memory_on_scale_switch=True,
        enable_adversarial_training=True
    )

    print(f"\n training complete!generated {len(df)} episode training records")
    print(f" loss history: {len(loss_history)} training steps")

    # Model handling.
    print("\n saving the trained model...")
    try:
        # Model handling.
        model_dir = project_path('models', 'selector_full')
        os.makedirs(model_dir, exist_ok=True)
        policy_state_path = os.path.join(model_dir, 'policy_net_state_dict.pth')
        target_state_path = os.path.join(model_dir, 'target_net_state_dict.pth')
        policy_complete_path = os.path.join(model_dir, 'policy_net_complete.pth')
        target_complete_path = os.path.join(model_dir, 'target_net_complete.pth')
        model_info_path = os.path.join(model_dir, 'model_info.pth')

        # State handling.
        torch.save(agent.policy_net.state_dict(), policy_state_path)
        torch.save(agent.target_net.state_dict(), target_state_path)

        # Model handling.
        torch.save(agent.policy_net, policy_complete_path)
        torch.save(agent.target_net, target_complete_path)

        # Training-loop detail.
        model_info = {
            'n_na': int(agent.n_na),
            'n_features': 4,
            'n_episodes': int(total_episodes),
            'learning_rate': 0.001,
            'curriculum_scales': curriculum_scales,
            'curriculum_stage_episodes': curriculum_stage_episodes,
            'final_epsilon': agent.epsilon,
            'total_training_steps': len(loss_history),
            'final_loss': loss_history[-1] if loss_history else None,
            'final_reward': df['reward'].iloc[-1] if len(df) > 0 else None,
            'adversarial_attack_types': list(DEFAULT_ADVERSARIAL_CONFIG['attack_types']),
            'adversarial_attack_weights': {
                'TMA': 0.60,
                'ME': 0.15,
                'OSA': 0.15,
                'OOA': 0.10,
            },
        }
        torch.save(model_info, model_info_path)

        print(" model saved successfully!")
        print(f"   - Policy network state dict: {policy_state_path}")
        print(f"   - Target network state dict: {target_state_path}")
        print(f"   - Complete policy network: {policy_complete_path}")
        print(f"   - Complete target network: {target_complete_path}")
        print(f"   - Model configuration: {model_info_path}")

    except Exception as e:
        print(f" model save failed: {e}")

    # Visualization handling.
    # Font configuration.
    plt.rcParams.update({
        'font.size': 18,
        'axes.titlesize': 20,
        'axes.labelsize': 18,
        'xtick.labelsize': 16,
        'ytick.labelsize': 16,
        'legend.fontsize': 16,
    })
    plt.figure(figsize=(24, 16))

    # Reward calculation details.
    plt.subplot(3, 3, 1)
    reward_steps = getattr(agent, 'step_reward_steps', [])
    reward_history = getattr(agent, 'step_reward_history', [])

    if reward_steps and reward_history and len(reward_steps) == len(reward_history):
        window_size = min(100, max(1, len(reward_history)))
        if window_size > 1:
            reward_series = pd.Series(reward_history)
            rolling_mean = reward_series.rolling(window=window_size, min_periods=1).mean()
            rolling_std = reward_series.rolling(window=window_size, min_periods=1).std().fillna(0.0)
            lower = (rolling_mean - rolling_std).to_numpy()
            upper = (rolling_mean + rolling_std).to_numpy()
            mean_vals = rolling_mean.to_numpy()
            plt.fill_between(reward_steps, lower, upper, color='royalblue', alpha=0.15, label='±1σ band')
            plt.plot(reward_steps, mean_vals, label=f'Smoothed Reward (window={window_size})', color='blue', linewidth=2)

        plt.xlabel('Training Steps')
        plt.ylabel('Reward')
        plt.legend()
        plt.grid(True, alpha=0.4)
    else:
        # Training-loop detail.
        fallback_steps = df['total_steps'] if 'total_steps' in df.columns else df['episode']
        window_size = min(100, len(df))
        if len(df) >= window_size:
            smoothed_rewards = df['reward'].rolling(window=window_size, center=True, min_periods=1).mean()
            reward_std = df['reward'].rolling(window=window_size, center=True, min_periods=1).std().fillna(0.0)
            lower = (smoothed_rewards - reward_std).to_numpy()
            upper = (smoothed_rewards + reward_std).to_numpy()
            mean_vals = smoothed_rewards.to_numpy()
            plt.fill_between(fallback_steps, lower, upper, color='lightblue', alpha=0.2, label='±1σ band')
            plt.plot(fallback_steps, mean_vals, label=f'Smoothed Reward (window={window_size})', color='blue', linewidth=2)
        plt.title('Episode Rewards (Fallback)')
        plt.xlabel('Training Steps')
        plt.ylabel('Total Reward')
        plt.legend()
        plt.grid(True, alpha=0.4)

    # Visualization handling.
    plt.subplot(3, 3, 2)
    # Implementation note.
    plt.plot(df['episode'], df['mean_reputation'], alpha=0.3, label='Raw Mean Reputation', color='lightgreen')

    # Implementation note.
    window_size = 20
    if len(df) >= window_size:
        smoothed_reputation = df['mean_reputation'].rolling(window=window_size, center=True, min_periods=1).mean()
        plt.plot(df['episode'], smoothed_reputation, label=f'Smoothed Mean Reputation ({window_size})', color='darkgreen', linewidth=2)

    plt.title('Mean Reputation')
    plt.xlabel('Episode')
    plt.ylabel('Mean Reputation')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Visualization handling.
    plt.subplot(3, 3, 3)
    if len(loss_history) > 0:
        loss_steps = agent.loss_steps if hasattr(agent, 'loss_steps') and len(agent.loss_steps) == len(loss_history) else list(range(len(loss_history)))
        # Implementation note.
        window_size = min(100, len(loss_history) // 10)  # Sliding-window update.
        if window_size > 1:
            smoothed_loss = []
            for i in range(len(loss_history)):
                start_idx = max(0, i - window_size + 1)
                smoothed_loss.append(np.mean(loss_history[start_idx:i+1]))
            plt.plot(loss_steps, smoothed_loss, label=f'Smoothed Loss (window={window_size})', alpha=0.8)

        # Implementation note.
        plt.plot(loss_steps, loss_history, alpha=0.3, label='Raw Loss', color='gray')
        plt.title('Loss Function Curve')
        plt.xlabel('Training Steps')
        plt.ylabel('MSE Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'No Loss Data', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Loss Function Curve')

    # Reward calculation details.
    plt.subplot(3, 3, 4)
    # Reward calculation details.
    reward_std_data = []
    episode_data = []
    window_size = 20

    for i in range(window_size-1, len(df)):
        window_rewards = df['reward'].iloc[i-window_size+1:i+1]
        reward_std = window_rewards.std()
        reward_std_data.append(reward_std)
        episode_data.append(df['episode'].iloc[i])

    if reward_std_data:
        plt.plot(episode_data, reward_std_data, label='Reward Std (20-episode window)', color='green', alpha=0.4)
        # Implementation note.
        if len(reward_std_data) >= 20:
            reward_std_series = pd.Series(reward_std_data)
            smoothed_reward_std = reward_std_series.rolling(window=20, center=True, min_periods=1).mean()
            plt.plot(episode_data, smoothed_reward_std, label='Smoothed Reward Std', color='darkgreen', linewidth=2)

    plt.title('Reward Standard Deviation (20-episode window)')
    plt.xlabel('Episode')
    plt.ylabel('Reward Std')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Reward calculation details.
    plt.subplot(3, 3, 5)
    plt.plot(df['episode'], df['avg_step_reward'], label='Avg Step Reward', color='orange', alpha=0.2)
    # Implementation note.
    if len(df) >= 20:
        smoothed_step_reward = df['avg_step_reward'].rolling(window=20, center=True, min_periods=1).mean()
        step_reward_std = df['avg_step_reward'].rolling(window=20, center=True, min_periods=1).std().fillna(0.0)
        lower = (smoothed_step_reward - step_reward_std).to_numpy()
        upper = (smoothed_step_reward + step_reward_std).to_numpy()
        mean_vals = smoothed_step_reward.to_numpy()
        plt.fill_between(df['episode'], lower, upper, color='orange', alpha=0.15, label='±1σ band')
        plt.plot(df['episode'], mean_vals, label='Smoothed Step Reward', color='darkorange', linewidth=2)
    plt.title('Average Step Reward')
    plt.xlabel('Episode')
    plt.ylabel('Avg Step Reward')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Reward calculation details.
    plt.subplot(3, 3, 6)
    plt.plot(df['episode'], df['reward_std'], label='Step Reward Std Dev', color='red', alpha=0.4)
    # Implementation note.
    if len(df) >= 20:
        smoothed_std = df['reward_std'].rolling(window=20, center=True, min_periods=1).mean()
        plt.plot(df['episode'], smoothed_std, label='Smoothed Std Dev', color='darkred', linewidth=2)
    plt.title('Step Reward Volatility (Std Dev)')
    plt.xlabel('Episode')
    plt.ylabel('Reward Standard Deviation')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Visualization handling.
    plt.subplot(3, 3, 7)
    plt.plot(df['episode'], df['q_max'], label='Q Max', color='red', alpha=0.7)
    plt.plot(df['episode'], df['q_min'], label='Q Min', color='blue', alpha=0.7)
    plt.fill_between(df['episode'], df['q_min'], df['q_max'], alpha=0.2, color='purple')
    plt.title('Q-Value Range (Min-Max)')
    plt.xlabel('Episode')
    plt.ylabel('Q-Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Q-value analysis.

    # Visualization handling.
    plt.subplot(3, 3, 8)
    plt.plot(df['episode'], df['q_mean'], label='Q Mean', color='purple', alpha=0.7)
    plt.fill_between(df['episode'],
                     df['q_mean'] - df['q_std'],
                     df['q_mean'] + df['q_std'],
                     alpha=0.3, color='purple', label='Q Mean ± Std')
    plt.title('Q-Value Mean and Std Dev')
    plt.xlabel('Episode')
    plt.ylabel('Q-Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Q-value analysis.

    # Visualization handling.
    plt.subplot(3, 3, 9)
    if hasattr(agent, 'lr_history') and agent.lr_history:
        # Training-loop detail.
        lr_episodes = []
        total_episodes = len(df)  # Training-loop detail.
        for i in range(len(agent.lr_history)):
            if i < len(agent.lr_history) - 1:
                # Implementation note.
                lr_episodes.append(i * 10)
            else:
                # Training-loop detail.
                final_episode = total_episodes - 1
                if final_episode % 10 == 0:
                    lr_episodes.append(i * 10)  # Implementation note.
                else:
                    lr_episodes.append(final_episode)  # Training-loop detail.

        # Implementation note.
        ax1 = plt.gca()
        ax2 = ax1.twinx()

        # Implementation note.
        line1 = ax1.plot(lr_episodes, agent.lr_history, label='Learning Rate', color='orange', linewidth=2)
        ax1.set_ylabel('Learning Rate', color='orange')
        ax1.set_yscale('log')
        ax1.tick_params(axis='y', labelcolor='orange')

        # Implementation note.
        if hasattr(agent, 'epsilon_history') and agent.epsilon_history:
            line2 = ax2.plot(lr_episodes, agent.epsilon_history, label='Epsilon (exploration rate)', color='purple', linewidth=2)
            ax2.set_ylabel('Epsilon', color='purple')
            ax2.tick_params(axis='y', labelcolor='purple')

        plt.title('AdamW+AMSGrad Learning Rate & Epsilon')
        plt.xlabel('Episode')
        plt.grid(True, alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'No Training Schedule Data', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('AdamW+AMSGrad Learning Rate & Epsilon')
        plt.xlabel('Episode')
        plt.ylabel('Values')

    plt.tight_layout()

    # Visualization handling.
    main_png = project_path('v2_DRL_DPKI', 'training_results.png')
    plt.savefig(main_png, dpi=300, bbox_inches='tight')
    print(f"training result chart saved as: {main_png}")

    # Reward calculation details.
    try:
        # Use Times New Roman and larger fonts for PDF export
        plt.rcParams.update({
            'font.family': ['Times New Roman', 'Times', 'serif'],
            'font.size': 25,
            'axes.titlesize': 25,
            'axes.labelsize': 25,
            'xtick.labelsize': 23,
            'ytick.labelsize': 23,
            'legend.fontsize': 23,
        })
        plt.figure(figsize=(10, 6))
        # Reward calculation details.
        reward_steps = getattr(agent, 'step_reward_steps', [])
        reward_history = getattr(agent, 'step_reward_history', [])
        if reward_steps and reward_history and len(reward_steps) == len(reward_history):
            window_size = min(100, max(1, len(reward_history)))
            if window_size > 1:
                import pandas as _pd
                reward_series = _pd.Series(reward_history)
                rolling_mean = reward_series.rolling(window=window_size, min_periods=1).mean()
                rolling_std = reward_series.rolling(window=window_size, min_periods=1).std().fillna(0.0)
                lower = (rolling_mean - rolling_std).to_numpy()
                upper = (rolling_mean + rolling_std).to_numpy()
                mean_vals = rolling_mean.to_numpy()
                plt.fill_between(reward_steps, lower, upper, color='royalblue', alpha=0.15, label='±1σ band')
                plt.plot(reward_steps, mean_vals, label=f'Smoothed Reward (window={window_size})', color='blue', linewidth=2)
            else:
                plt.plot(reward_steps, reward_history, label='Reward', color='blue')
            plt.xlabel('Training Steps')
            plt.ylabel('Reward')
            plt.legend()
            plt.grid(True, alpha=0.4)
        else:
            # Training-loop detail.
            fallback_steps = df['total_steps'] if 'total_steps' in df.columns else df['episode']
            window_size = min(100, len(df))
            if len(df) >= window_size:
                smoothed_rewards = df['reward'].rolling(window=window_size, center=True, min_periods=1).mean()
                reward_std = df['reward'].rolling(window=window_size, center=True, min_periods=1).std().fillna(0.0)
                lower = (smoothed_rewards - reward_std).to_numpy()
                upper = (smoothed_rewards + reward_std).to_numpy()
                mean_vals = smoothed_rewards.to_numpy()
                plt.fill_between(fallback_steps, lower, upper, color='lightblue', alpha=0.2, label='±1σ band')
                plt.plot(fallback_steps, mean_vals, label=f'Smoothed Reward (window={window_size})', color='blue', linewidth=2)
            else:
                plt.plot(df['episode'], df['reward'], label='Reward', color='blue')
            plt.xlabel('Training Steps')
            plt.ylabel('Total Reward')
            plt.legend()
            plt.grid(True, alpha=0.4)

        reward_pdf = project_path('v2_DRL_DPKI', 'training_results_reward.pdf')
        # Ensure vector fonts in PDF (embed TrueType as Type42)
        plt.rcParams['pdf.fonttype'] = 42
        plt.rcParams['ps.fonttype'] = 42
        plt.tight_layout()
        plt.savefig(reward_pdf, bbox_inches='tight')
        plt.close()
        print(f"Saved reward PDF: {reward_pdf}")
    except Exception as e:
        print(f"Failed to save reward PDF: {e}")

    # Implementation note.
    try:
        # Use Times New Roman and larger fonts for PDF export
        plt.rcParams.update({
            'font.family': ['Times New Roman', 'Times', 'serif'],
            'font.size': 25,
            'axes.titlesize': 25,
            'axes.labelsize': 25,
            'xtick.labelsize': 23,
            'ytick.labelsize': 23,
            'legend.fontsize': 23,
        })
        plt.figure(figsize=(10, 6))
        if len(loss_history) > 0:
            loss_steps = agent.loss_steps if hasattr(agent, 'loss_steps') and len(agent.loss_steps) == len(loss_history) else list(range(len(loss_history)))
            window_size = min(100, len(loss_history) // 10) if len(loss_history) >= 10 else 1
            if window_size > 1:
                smoothed_loss = []
                for i in range(len(loss_history)):
                    start_idx = max(0, i - window_size + 1)
                    smoothed_loss.append(np.mean(loss_history[start_idx:i+1]))
                plt.plot(loss_steps, smoothed_loss, label=f'Smoothed Loss (window={window_size})', alpha=0.8)
            plt.plot(loss_steps, loss_history, alpha=0.3, label='Raw Loss', color='gray')
            plt.xlabel('Training Steps')
            plt.ylabel('MSE Loss')
            plt.legend()
            plt.grid(True, alpha=0.3)
        else:
            plt.text(0.5, 0.5, 'No Loss Data', ha='center', va='center', transform=plt.gca().transAxes)

        loss_pdf = project_path('v2_DRL_DPKI', 'training_results_loss.pdf')
        # Ensure vector fonts in PDF (embed TrueType as Type42)
        plt.rcParams['pdf.fonttype'] = 42
        plt.rcParams['ps.fonttype'] = 42
        plt.tight_layout()
        plt.savefig(loss_pdf, bbox_inches='tight')
        plt.close()
        print(f"Saved loss PDF: {loss_pdf}")
    except Exception as e:
        print(f"Failed to save loss PDF: {e}")

    # Visualization handling.
    plt.close()

    # Implementation note.
    if len(loss_history) > 0:
        print(f"\nloss statistics:")
        print(f"total training steps: {len(loss_history)}")
        print(f"average loss: {np.mean(loss_history):.6f}")
        print(f"final loss: {loss_history[-1]:.6f}")
        print(f"minimum loss: {np.min(loss_history):.6f}")
        print(f"maximum loss: {np.max(loss_history):.6f}")

        # Validation check.
        if len(loss_history) > 1000:
            recent_loss = np.mean(loss_history[-1000:])  # Implementation note.
            early_loss = np.mean(loss_history[:1000])  # Implementation note.
            improvement = (early_loss - recent_loss) / early_loss * 100
            print(f"loss improvement: {improvement:.2f}%")
    else:
        print("\nwarning: no loss data was recorded,may be due to training stepsinsufficientor batch_sizesetting is too large")

    # Reward calculation details.
    print(f"\nEpisodereward fluctuation analysis:")
    print(f"total episodes: {len(df)}")
    print(f"average episode reward: {df['reward'].mean():.2f}")
    print(f"Episodereward standard deviation: {df['reward'].std():.2f}")
    print(f"Episodereward range: {df['reward'].min():.2f} ~ {df['reward'].max():.2f}")
    print(f"reward coefficient of variation (CV): {df['reward'].std() / abs(df['reward'].mean()):.2f}")

    print(f"\n single-step reward statistics:")
    print(f"average single-step reward: {df['avg_step_reward'].mean():.2f}")
    print(f"single-step reward volatility: {df['reward_std'].mean():.2f}")
    print(f"overall success rate: {df['success_rate'].mean():.3f}")

    print(f"\n reward fluctuation cause analysis:")
    high_volatility_episodes = df[df['reward_std'] > df['reward_std'].quantile(0.8)]
    print(f"high volatilityepisodecount: {len(high_volatility_episodes)} ({len(high_volatility_episodes)/len(df)*100:.1f}%)")

    if len(high_volatility_episodes) > 0:
        print(f"high volatilityepisodeaverage reward: {high_volatility_episodes['reward'].mean():.2f}")
        print(f"high volatilityepisodeaverage success rate: {high_volatility_episodes['success_rate'].mean():.3f}")

    # Implementation note.
    early_episodes = df.iloc[:len(df)//3]  # Implementation note.
    middle_episodes = df.iloc[len(df)//3:2*len(df)//3]  # Implementation note.
    late_episodes = df.iloc[2*len(df)//3:]  # Implementation note.

    print(f"\n training stage analysis:")
    print(f"early stage (Episodes 0-{len(early_episodes)}): average reward={early_episodes['reward'].mean():.2f}, fluctuation={early_episodes['reward'].std():.2f}")
    print(f"middle stage (Episodes {len(early_episodes)}-{len(early_episodes)+len(middle_episodes)}): average reward={middle_episodes['reward'].mean():.2f}, fluctuation={middle_episodes['reward'].std():.2f}")
    print(f"late stage (Episodes {len(early_episodes)+len(middle_episodes)}-{len(df)}): average reward={late_episodes['reward'].mean():.2f}, fluctuation={late_episodes['reward'].std():.2f}")

    improvement = (late_episodes['reward'].mean() - early_episodes['reward'].mean()) / abs(early_episodes['reward'].mean()) * 100
    volatility_change = (late_episodes['reward'].std() - early_episodes['reward'].std()) / early_episodes['reward'].std() * 100

    print(f"\ntraining effect:")
    print(f"reward improvement: {improvement:+.1f}%")
    print(f"volatility change: {volatility_change:+.1f}% ({'improvement' if volatility_change < 0 else 'worsening'})")

    # Implementation note.
    end_time = time.time()
    end_datetime = datetime.now()
    total_duration = end_time - start_time

    print(f"\n" + "="*80)
    print(f"program runtime statistics")
    print(f"="*80)
    print(f" start time: {start_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f" end time: {end_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"total elapsed time: {format_duration(total_duration)}")
    print(f"training efficiency:")
    print(f"   - total episodes: {len(df)}")
    print(f"   - average perEpisodeelapsed time: {total_duration/len(df):.2f}s")
    if len(loss_history) > 0:
        print(f"   - total training steps: {len(loss_history)}")
        print(f"   - average time per step: {total_duration/len(loss_history)*1000:.2f}ms")
    print(f"="*80)
    print(f" program execution complete!")

    # Model handling.
    print(f"\n" + "="*80)
    print("exportNAselection parameters")
    print("="*80)

    try:
        # State handling.
        export_env = Environment(n_na=20, use_fixed_nas=True, enable_random_fluctuation=False)
        export_env.reset()

        # Reputation update.
        current_state = export_env.get_state()
        initial_reputations = export_env.episode_start_reputation

        # Export handling.
        export_file = agent.export_na_selection_parameters(
            state=current_state,
            initial_reputations=initial_reputations,
            env=export_env
        )

        print(f" NAselection parameter export succeeded!")

    except Exception as e:
        print(f" NAselection parameter export failed: {e}")

    # Implementation note.
    print(f"\n" + "="*80)
    print(" demonstrates the flexibility of the network architecture - handle different numbers ofNA")
    print("="*80)

    def test_network_flexibility(trained_agent):
        # Training-loop detail.
        print("test whether the network can handle different numbers ofNA...")

        # Implementation note.
        test_cases = [5, 10, 15, 25, 30]

        for n_test_na in test_cases:
            # Delay-related calculation.
            test_state = np.zeros((n_test_na, 4))
            test_state[:, 0] = np.random.uniform(3300, 10000, n_test_na)  # reputation
            test_state[:, 1] = np.random.uniform(0.2, 0.9, n_test_na)     # success_rate
            test_state[:, 2] = np.random.uniform(50, 250, n_test_na)      # signature_delay (ms)
            test_state[:, 3] = np.random.uniform(0.0, 1.0, n_test_na)     # hunger (0%-100%)

            # Implementation note.
            normalized_test_state = test_state.copy()
            normalized_test_state[:, 0] = (test_state[:, 0] - 3000) / (10000 - 3000)
            normalized_test_state[:, 1] = test_state[:, 1]
            normalized_test_state[:, 2] = np.clip((test_state[:, 2] - 50) / (300 - 50), 0, 1)
            normalized_test_state[:, 3] = test_state[:, 3]

            # Implementation note.
            test_tensor = torch.FloatTensor(normalized_test_state).unsqueeze(0).to(trained_agent.device)

            # Implementation note.
            with torch.no_grad():
                q_values = trained_agent.policy_net(test_tensor)

            print(f" NA count: {n_test_na:2d} -> QQ-value shape: {q_values.shape} | highest Q-value: {q_values.max().item():.4f}")

        print(" the network handled all different numbers ofNA!")
        print(" Advantages:the trained model can be applied directly to any number ofNAscenario")
        print("feature description:reputation, success_rate(success rate), signature_delay(signature delay grade), hunger(hunger)")

    test_network_flexibility(agent)
