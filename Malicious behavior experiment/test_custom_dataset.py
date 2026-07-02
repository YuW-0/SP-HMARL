#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 Testing Custom Dataset with Trained DQN Model
=================================================

This script demonstrates how to:
1. Load trained DQN model
2. Prepare custom test data
3. Use model for prediction and evaluation
4. Analyze model performance

Feature descriptions:
- reputation: Reputation value (3000-10000)
- success_rate: Success rate (0.0-1.0)
- signature_delay: Delay level (0.0-1.0, 0%=fastest, 100%=slowest)
- hunger: Hunger level (0.0-1.0)
"""

import os
import pickle
import random
from visualize_results import visualize_transaction_evolution, visualize_predictions, get_unified_na_colors, reorder_na_legend

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.font_manager as fm
import re

import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model_paths import (  # noqa: E402
    SELECTOR_FULL,
    resolve_selector_dir,
    selector_info_path,
    selector_policy_path,
)


def project_path(*parts):
    return os.path.join(PROJECT_ROOT, *parts)

# Set random seed for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

# Font configuration.
current_dir = os.path.dirname(os.path.abspath(__file__))
font_dir = os.path.join(current_dir, '../font')
if os.path.exists(font_dir):
    font_files = fm.findSystemFonts(fontpaths=[font_dir])
    for font_file in font_files:
        try:
            fm.fontManager.addfont(font_file)
            # Font configuration.
        except Exception as e:
            print(f"Cannot load font {font_file}: {e}")
else:
    print(f"warning: font directory does not exist: {font_dir}")

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans CN']
matplotlib.rcParams['axes.unicode_minus'] = False
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

# Allow numpy scalar objects when loading checkpoints with weights_only=True (PyTorch >= 2.6)
if hasattr(torch.serialization, "add_safe_globals"):
    safe_globals = []

    try:
        safe_globals.append(np.dtype)
    except AttributeError:
        pass

    for module_name in ("_core", "core"):
        np_module = getattr(np, module_name, None)
        multiarray = getattr(np_module, "multiarray", None)
        scalar_cls = getattr(multiarray, "scalar", None)
        if scalar_cls is not None:
            safe_globals.append(scalar_cls)
            break

    if safe_globals:
        try:
            torch.serialization.add_safe_globals(safe_globals)
        except Exception:
            pass
from collections import deque
import random

# Randomness and reproducibility settings.
def set_all_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_all_seeds(42)


def torch_load_compat(path, *, map_location=None, weights_only=None):
    """Load checkpoints while remaining compatible with different torch versions."""
    load_kwargs = {}
    if map_location is not None:
        load_kwargs["map_location"] = map_location
    if weights_only is not None:
        load_kwargs["weights_only"] = weights_only

    try:
        return torch.load(path, **load_kwargs)
    except TypeError:
        load_kwargs.pop("weights_only", None)
        return torch.load(path, **load_kwargs)


def get_runtime_device(preferred_gpu_index=1):
    """Select runtime device, preferring a specific GPU index when available."""
    if torch.cuda.is_available():
        cuda_count = torch.cuda.device_count()
        if cuda_count > preferred_gpu_index:
            torch.cuda.set_device(preferred_gpu_index)
            return torch.device(f"cuda:{preferred_gpu_index}"), None
        torch.cuda.set_device(0)
        note = (f"Warning: Requested GPU index {preferred_gpu_index} unavailable; "
                f"using cuda:0 out of {cuda_count} visible GPU(s).")
        return torch.device("cuda:0"), note
    return torch.device("cpu"), "Warning: CUDA unavailable; using CPU instead."

# Training-loop detail.
class QNetwork(nn.Module):
    def __init__(self, n_features, n_na):
        super().__init__()
        # NA feature encoder
        self.na_encoder = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.2),
            nn.Linear(32, 16)
        )

        # Q-value predictor
        self.q_predictor = nn.Sequential(
            nn.Linear(16, 32),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.LeakyReLU(0.01),
            nn.Linear(16, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.uniform_(module.bias, -0.1, 0.1)

    def forward(self, x):
        batch_size = x.size(0)
        n_na = x.size(1)
        x_flat = x.view(batch_size * n_na, -1)
        na_embeddings = self.na_encoder(x_flat)
        q_values_flat = self.q_predictor(na_embeddings)
        q_values = q_values_flat.view(batch_size, n_na)
        return q_values

def load_trained_model(model_path, model_info_path, device):
    """
    Model handling.

    Args:
        Model handling.
        Model handling.
        Device and GPU configuration.

    Returns:
        Model handling.
        Model handling.
    """
    print(" Loading trained model...")

    # Model handling.
    model_info = torch_load_compat(model_info_path, map_location=device, weights_only=False)
    print(f" Model information: {model_info}")

    # Implementation note.
    n_features = model_info['n_features']
    n_na = model_info['n_na']
    model = QNetwork(n_features, n_na).to(device)

    # Implementation note.
    if os.path.exists(model_path):
        if model_path.endswith('_state_dict.pth'):
            # State handling.
            state_dict = torch_load_compat(model_path, map_location=device, weights_only=False)
            model.load_state_dict(state_dict)
        else:
            # Model handling.
            model = torch_load_compat(model_path, map_location=device, weights_only=False)

        model.eval()  # Implementation note.
        print(f" model loaded successfully: {model_path}")
    else:
        raise FileNotFoundError(f"model file does not exist: {model_path}")

    return model, model_info

def generate_na_features(n_na, na_type='random', attack_indices=None, attack_type=None):
    """
    Reputation update.

    Args:
        Implementation note.
        Randomness and reproducibility settings.
        Malicious-node handling.
        Malicious-node handling.

    Returns:
        Implementation note.
    """
    if na_type == 'two_groups' and n_na == 10:
        # Reputation update.
        print(" Generating high/low reputation group configuration:high reputation group5NA + low reputation group5NA,same initial success rate")

        # Success-rate handling.
        uniform_success_rate = 0.85  # Success-rate handling.

        # Reputation update.
        high_rep_values = np.random.uniform(6600, 10000, 5)
        # Reputation update.
        low_rep_values = np.random.uniform(3300, 6600, 5)
        all_rep_values = np.concatenate([high_rep_values, low_rep_values])

        # Success-rate handling.
        # Implementation note.
        total_tx = np.full(n_na, 100)  # Transaction handling.
        success_count = np.full(n_na, int(uniform_success_rate * 100))  # Success-rate handling.
        actual_success_rates = np.full(n_na, uniform_success_rate)  # Success-rate handling.

        # Implementation note.
        all_delay_levels = np.random.uniform(0.05, 0.3, n_na)
        hunger_values = np.random.uniform(0.1, 0.5, n_na)

        print(f" high reputation groupreputation value range: {high_rep_values.min():.0f}-{high_rep_values.max():.0f}")
        print(f" low reputation groupreputation value range: {low_rep_values.min():.0f}-{low_rep_values.max():.0f}")
        print(f" uniform initial success rate: {uniform_success_rate:.2f}")
        print(f" uniform transaction count: {total_tx[0]}")
        print(f" uniform successful transaction count: {success_count[0]}")

    else:
        # Randomness and reproducibility settings.
        all_rep_values = np.random.uniform(6000, 10000, n_na)
        total_tx = np.random.randint(20, 81, n_na)
        initial_success_rates = np.random.uniform(0.7, 1.0, n_na)
        success_count = (initial_success_rates * total_tx).astype(int)
        actual_success_rates = success_count / total_tx
        all_delay_levels = np.random.uniform(0.05, 0.3, n_na)
        hunger_values = np.random.uniform(0.1, 0.5, n_na)

    return {
        'reputation': all_rep_values,
        'success_rate': actual_success_rates,
        'delay_level': all_delay_levels,
        'hunger': hunger_values,
        'total_tx': total_tx,
        'success_count': success_count
    }



def _get_na_window_summary(na_idx, na_window_queues):
    """
    Sliding-window update.

    Args:
        Implementation note.
        Sliding-window update.

    Returns:
        Delay-related calculation.
    """
    if na_idx not in na_window_queues or len(na_window_queues[na_idx]) == 0:
        # Sliding-window update.
        return {
            'weighted_success_rate': 0.5,
            'weighted_delay_grade': 0.5
        }

    window_data = list(na_window_queues[na_idx])

    # Delay-related calculation.
    total_weight = 0
    weighted_success_sum = 0
    weighted_delay_sum = 0

    for i, pack_data in enumerate(window_data):
        # Implementation note.
        weight = (i + 1) / len(window_data)
        total_weight += weight

        weighted_success_sum += pack_data['success'] * weight
        weighted_delay_sum += pack_data['delay_grade'] * weight

    if total_weight > 0:
        weighted_success_rate = weighted_success_sum / total_weight
        weighted_delay_grade = weighted_delay_sum / total_weight
    else:
        weighted_success_rate = 0.5
        weighted_delay_grade = 0.5

    return {
        'weighted_success_rate': weighted_success_rate,
        'weighted_delay_grade': weighted_delay_grade
    }

def normalize_features(data):
    """
    Training-loop detail.

    Args:
        Implementation note.

    Returns:
        Implementation note.
    """
    normalized_data = data.copy()

    # Training-loop detail.
    normalized_data[:, 0] = (data[:, 0] - 3000) / (10000 - 3000)  # reputation: 3000-10000 -> 0-1
    normalized_data[:, 1] = data[:, 1]  # Success-rate handling.
    # Delay-related calculation.
    normalized_data[:, 2] = data[:, 2]  # Delay-related calculation.
    normalized_data[:, 3] = data[:, 3]  # Load-balancing hunger update.

    return normalized_data

def calculate_computed_reward(success_rate, reputation, hunger):
    """
    Reward calculation details.

    Args:
        success_rate: success rate [0, 1]
        reputation: reputation value [3000, 10000]
        hunger: hunger [0, 1]

    Returns:
        Reward calculation details.
    """
    # Reputation update.
    norm_rep = (reputation - 3300.0) / (10000.0 - 3300.0)

    # Reputation update.
    if reputation < 6600:
        computed_reward = (0.4 * success_rate + 0.4 * norm_rep + 0.2 * hunger)
    else:
        computed_reward = (0.4 * success_rate + 0.2 * norm_rep + 0.4 * hunger)

    return computed_reward

def generate_attack_window_data(attack_type, current_features, window_size=5, pack_interval=5,
                               window_strategy=None, current_time_step=None):
    """
    Sliding-window update.

    Sliding-window update.
    Sliding-window update.

    Args:
        Malicious-node handling.
        Delay-related calculation.
        Sliding-window update.
        Implementation note.
        Sliding-window update.
                        Implementation note.
                        Implementation note.
                        Implementation note.
        Implementation note.

    Returns:
        Sliding-window update.
    """
    print(" warning:generate_attack_window_datafunction is deprecated,use the global sliding-window system")
    window_data = []

    # Parameter handling.
    reputation, success_rate, delay_level, hunger = current_features
    current_reputation = reputation  # Reputation update.

    for i in range(window_size):
        # Implementation note.
        transaction_count = np.random.randint(5, 15)

        # Sliding-window update.
        if window_strategy is not None and current_time_step is not None:
            # Implementation note.
            if current_time_step <= 25:
                # Implementation note.
                progress = current_time_step / 25.0
            else:
                # Implementation note.
                progress = (current_time_step - 25) / 25.0

            # Parameter handling.
            base_success_rate = success_rate
            base_delay = delay_level

            if window_strategy == 'A':
                # Implementation note.
                if current_time_step <= 25:
                    # Implementation note.
                    # Success-rate handling.
                    pack_success_rate = base_success_rate * (0.6 + 0.6 * progress)
                    # Delay-related calculation.
                    pack_delay = base_delay * (1.5 - 1.0 * progress)
                else:
                    # Implementation note.
                    # Success-rate handling.
                    pack_success_rate = base_success_rate * (1.2 - 0.8 * progress)
                    # Delay-related calculation.
                    pack_delay = base_delay * (0.5 + 1.3 * progress)

            elif window_strategy == 'B':
                # Implementation note.
                if current_time_step <= 25:
                    # Implementation note.
                    # Success-rate handling.
                    pack_success_rate = base_success_rate * (1.2 - 0.8 * progress)
                    # Delay-related calculation.
                    pack_delay = base_delay * (0.5 + 1.3 * progress)
                else:
                    # Implementation note.
                    # Success-rate handling.
                    pack_success_rate = base_success_rate * (0.4 + 0.8 * progress)
                    # Delay-related calculation.
                    pack_delay = base_delay * (1.8 - 1.3 * progress)

            # Randomness and reproducibility settings.
            pack_success_rate += np.random.uniform(-0.05, 0.05)
            pack_delay += np.random.uniform(-0.02, 0.02)

        else:
            # Malicious-node handling.
            if attack_type == 'ME':  # Malicious-node handling.
                # Delay-related calculation.
                pack_success_rate = max(0.1, 0.3 - i * 0.02)  # Implementation note.
                pack_delay = min(1.0, 0.7 + i * 0.05)  # Delay-related calculation.

            elif attack_type == 'OOA':  # Malicious-node handling.
                # Malicious-node handling.
                if i % 2 == 0:  # Implementation note.
                    pack_success_rate = min(1.0, 0.8 + np.random.uniform(-0.1, 0.1))
                    pack_delay = max(0.0, 0.2 + np.random.uniform(-0.05, 0.05))
                else:  # Malicious-node handling.
                    pack_success_rate = max(0.0, 0.2 + np.random.uniform(-0.1, 0.1))
                    pack_delay = min(1.0, 0.8 + np.random.uniform(-0.1, 0.1))

            elif attack_type == 'OSA':  # Malicious-node handling.
                # Reputation update.
                current_rep_normalized = (current_reputation - 3000) / (10000 - 3000)
                if current_rep_normalized < 0.5:  # Reputation update.
                    pack_success_rate = min(1.0, 0.9 + np.random.uniform(-0.05, 0.05))
                    pack_delay = max(0.0, 0.1 + np.random.uniform(-0.05, 0.05))
                else:  # Malicious-node handling.
                    pack_success_rate = max(0.0, 0.4 + np.random.uniform(-0.1, 0.1))
                    pack_delay = min(1.0, 0.6 + np.random.uniform(-0.1, 0.1))

            else:  # Implementation note.
                # Implementation note.
                pack_success_rate = min(1.0, success_rate + np.random.uniform(-0.1, 0.1))
                pack_delay = max(0.0, delay_level + np.random.uniform(-0.05, 0.05))

        # Success-rate handling.
        pack_success_rate = max(0.0, min(1.0, pack_success_rate))

        # Reputation update.
        total_reputation_change = 0
        for _ in range(transaction_count):
            # Reward calculation details.
            computed_reward = calculate_computed_reward(pack_success_rate, current_reputation, hunger)

            # Success-rate handling.
            success = np.random.random() < pack_success_rate

            if success:
                # Reward calculation details.
                reputation_increase = computed_reward * 20
                current_reputation = min(10000, current_reputation + reputation_increase)
                total_reputation_change += reputation_increase
            else:
                # Reward calculation details.
                reputation_decrease = computed_reward * 100
                current_reputation = max(3300, current_reputation - reputation_decrease)
                total_reputation_change -= reputation_decrease

        # Implementation note.
        pack_data = {
            'start_step': i * pack_interval,
            'end_step': (i + 1) * pack_interval - 1,
            'transaction_count': transaction_count,
            'success_rate': pack_success_rate,
            'total_reputation_change': total_reputation_change,
            'avg_delay': max(0.0, min(1.0, pack_delay)) * 2000  # Implementation note.
        }

        window_data.append(pack_data)

    return window_data

def calculate_weighted_features_from_window(current_features, window_data):
    """
    Sliding-window update.

    Sliding-window update.
    Sliding-window update.

    Args:
        Delay-related calculation.
        Sliding-window update.

    Returns:
        Implementation note.
    """
    print(" warning:calculate_weighted_features_from_windowfunction is deprecated,use the global sliding-window system")
    if not window_data:
        return current_features

    # Success-rate handling.
    weighted_success_rate = 0.0
    weighted_avg_delay = 0.0
    total_weight = 0.0
    total_reputation_change = 0

    # Sliding-window update.
    for i, pack in enumerate(window_data):
        # Implementation note.
        weight = i + 1  # Implementation note.

        weighted_success_rate += pack['success_rate'] * weight
        weighted_avg_delay += pack['avg_delay'] * weight
        total_weight += weight
        total_reputation_change += pack['total_reputation_change']

    # Implementation note.
    current_weight = len(window_data) + 1
    current_success_rate = current_features[1]
    current_delay_grade = current_features[2]  # Delay-related calculation.

    weighted_success_rate += current_success_rate * current_weight
    weighted_avg_delay += current_delay_grade * current_weight
    total_weight += current_weight

    # Implementation note.
    if total_weight > 0:
        weighted_success_rate /= total_weight
        weighted_avg_delay /= total_weight

    # Delay-related calculation.
    weighted_delay_grade = weighted_avg_delay

    # Reputation update.
    adjusted_reputation = current_features[0] + total_reputation_change * 0.1  # Implementation note.
    adjusted_reputation = max(3000, min(10000, adjusted_reputation))  # Implementation note.

    # Implementation note.
    weighted_features = [
        adjusted_reputation,
        weighted_success_rate,
        weighted_delay_grade,
        current_features[3]  # Load-balancing hunger update.
    ]

    return weighted_features

def create_custom_dataset(n_na_list, n_samples_per_case=10):
    """
    Create custom test dataset using four-group reputation strategy from test.py

    Args:
        n_na_list: List of NA counts to test
        n_samples_per_case: Number of samples per NA count

    Returns:
        test_cases: List of test cases
    """
    print(" Creating custom test dataset with four-group reputation strategy...")

    test_cases = []

    for n_na in n_na_list:
        for sample_idx in range(n_samples_per_case):
            # Create random test data
            test_data = np.zeros((n_na, 4))

            # Implementation note.
            if n_na == 10:
                na_type = 'two_groups'
            elif n_na == 20:
                na_type = 'random'
            else:
                na_type = 'mixed'

            # Implementation note.
            na_features = generate_na_features(n_na, na_type)

            test_data[:, 0] = na_features['reputation']
            test_data[:, 1] = na_features['success_rate']
            test_data[:, 2] = na_features['delay_level']
            test_data[:, 3] = na_features['hunger']

            total_tx = na_features['total_tx']
            success_count = na_features['success_count']

            test_cases.append({
                'n_na': n_na,
                'sample_idx': sample_idx,
                'raw_data': test_data,
                'total_tx': total_tx,
                'success_count': success_count,
                'normalized_data': normalize_features(test_data)
            })

    print(f" Created {len(test_cases)} test cases with four-group strategy")
    return test_cases

def create_attack_scenario_dataset(attack_scenarios, n_na_per_scenario=10):
    """
    Malicious-node handling.
    Sliding-window update.

    Args:
        Malicious-node handling.
        Malicious-node handling.

    Returns:
        Malicious-node handling.
    """
    print(" creating attack-scenario test dataset(eachscenariomessageattackmessage)...")
    print(" Note:temporary window data is no longer generated,all window data is maintained in the global sliding window")

    test_cases = []

    for attack_type in attack_scenarios:
        if attack_type == 'normal':
            print(f" message {attack_type} scenariodata(all nodes are normal nodes)...")
        else:
            print(f" message {attack_type} attackscenariodata(1attackmessage + {n_na_per_scenario-1}normal nodes)...")

        # Malicious-node handling.
        if attack_type == 'ME':
            # Selection logic.
            if n_na_per_scenario == 10:
                # Randomness and reproducibility settings.
                # Randomness and reproducibility settings.
                attack_node_indices = [2, 8]  # Selection logic.
            # Randomness and reproducibility settings.
            elif n_na_per_scenario == 20:
                attack_node_indices = np.random.choice(n_na_per_scenario, 2, replace=False).tolist()
            else:
                # Implementation note.
                attack_node_indices = [np.random.randint(0, n_na_per_scenario)]
        elif attack_type != 'normal':
            # Malicious-node handling.
            attack_node_indices = [np.random.randint(0, n_na_per_scenario)]
        else:
            attack_node_indices = []  # Malicious-node handling.

        # Implementation note.
        if n_na_per_scenario == 10:
            na_type = 'two_groups'
        elif n_na_per_scenario == 20:
            na_type = 'random'
        else:
            na_type = 'mixed'

        # Malicious-node handling.
        na_features = generate_na_features(n_na_per_scenario, na_type, attack_node_indices, attack_type)

        # Sliding-window update.
        test_data = np.zeros((n_na_per_scenario, 4))

        test_data[:, 0] = na_features['reputation']
        test_data[:, 1] = na_features['success_rate']
        test_data[:, 2] = na_features['delay_level']
        test_data[:, 3] = na_features['hunger']

        test_cases.append({
            'attack_type': attack_type,
            'attack_node_idx': attack_node_indices[0] if len(attack_node_indices) == 1 else None,  # Implementation note.
            'attack_node_indices': attack_node_indices if attack_type != 'normal' else [],
            'n_na': n_na_per_scenario,
            'raw_data': test_data,
            'total_tx': na_features['total_tx'],
            'success_count': na_features['success_count'],
            'normalized_data': normalize_features(test_data)  # Implementation note.
        })

    print(f" created {len(test_cases)} attackscenariomessage(without temporary window data)")
    return test_cases

def load_custom_csv_dataset(csv_path):
    """
    Load custom dataset from CSV file

    CSV format requirements:
    - Each row represents one NA
    - Columns: reputation, success_rate, signature_delay, hunger

    Args:
        csv_path: CSV file path

    Returns:
        test_case: Test case
    """
    print(f" Loading data from CSV file: {csv_path}")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file does not exist: {csv_path}")

    # Read CSV data
    df = pd.read_csv(csv_path)

    # Check required columns
    required_columns = ['reputation', 'success_rate', 'signature_delay', 'hunger']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"CSV file missing required columns: {missing_columns}")

    # Convert to numpy array
    raw_data = df[required_columns].values
    n_na = len(raw_data)

    print(f" Successfully loaded data for {n_na} NAs")
    print(f" Data ranges:")
    print(f"   - Reputation: {raw_data[:, 0].min():.0f} ~ {raw_data[:, 0].max():.0f}")
    print(f"   - Success Rate: {raw_data[:, 1].min():.3f} ~ {raw_data[:, 1].max():.3f}")
    print(f"   - Signature Delay: {raw_data[:, 2].min():.3f} ~ {raw_data[:, 2].max():.3f} (delay level)")
    print(f"   - Hunger: {raw_data[:, 3].min():.3f} ~ {raw_data[:, 3].max():.3f}")

    return {
        'n_na': n_na,
        'sample_idx': 0,
        'raw_data': raw_data,
        'normalized_data': normalize_features(raw_data)
    }

def export_na_parameters(raw_data, normalized_data, q_values_np, phase_name, attack_type='normal', save_path=None, na_window_queues=None):
    """
    Export handling.

    Args:
        Delay-related calculation.
        Implementation note.
        Q-value analysis.
        Selection logic.
        Malicious-node handling.
        Implementation note.
        Sliding-window update.

    Returns:
        Implementation note.
    """
    import time

    # Implementation note.
    if save_path is None:
        save_path = project_path(
            "Malicious behavior experiment",
            "experiment_code_data",
            f"{attack_type}_{phase_name}_na_parameters.csv",
        )

    # Delay-related calculation.
    weighted_success_rate = []
    weighted_delay_level = []

    # Sliding-window update.
    if na_window_queues is not None:
        for i in range(len(raw_data)):
            # Sliding-window update.
            queue = na_window_queues.get(i, deque())

            if len(queue) == 0:
                # Sliding-window update.
                weighted_success_rate.append(raw_data[i, 1])
                weighted_delay_level.append(raw_data[i, 2])
            else:
                # Model handling.
                weighted_success_rate_sum = 0.0
                weighted_avg_delay_sum = 0.0
                total_weight = 0.0

                # Implementation note.
                for j, pack in enumerate(queue):
                    # Implementation note.
                    weight = j + 1  # Implementation note.

                    weighted_success_rate_sum += pack['success_rate'] * weight
                    weighted_avg_delay_sum += pack['avg_delay'] * weight
                    total_weight += weight

                # Implementation note.
                w_success = weighted_success_rate_sum / total_weight
                w_avg_delay = weighted_avg_delay_sum / total_weight

                # Delay-related calculation.
                w_delay_grade = w_avg_delay

                weighted_success_rate.append(w_success)
                weighted_delay_level.append(w_delay_grade)
    else:
        # Sliding-window update.
        for i in range(len(raw_data)):
            weighted_success_rate.append(raw_data[i, 1])
            weighted_delay_level.append(raw_data[i, 2])

    # Implementation note.
    data_dict = {
        'NA_Index': range(len(raw_data)),
        'Reputation': np.round(raw_data[:, 0], 2),
        'Success_Rate': np.round(raw_data[:, 1], 2),
        'Delay_Level': np.round(raw_data[:, 2], 2),
        'Hunger': np.round(raw_data[:, 3], 2),
        'Weighted_Success_Rate': np.round(weighted_success_rate, 3),
        'Weighted_Delay_Level': np.round(weighted_delay_level, 3),
        'Q_Value': np.round(q_values_np, 4)
    }

    df = pd.DataFrame(data_dict)

    # Implementation note.
    df['Q_Value_Rank'] = df['Q_Value'].rank(ascending=False, method='min').astype(int)

    # sort by Q-value descending
    df = df.sort_values('Q_Value', ascending=False).reset_index(drop=True)

    # Export handling.
    df.to_csv(save_path, index=False)

    print(f" NA parameters exported to: {save_path}")
    print(f"   contains{len(df)}NAcomplete parameter information")
    print(f"   highest Q-value: {df['Q_Value'].max():.4f} (NA_{df.iloc[0]['NA_Index']})")
    print(f"   lowest Q-value: {df['Q_Value'].min():.4f} (NA_{df.iloc[-1]['NA_Index']})")
    if na_window_queues is not None:
        print(f"    using real sliding-window data to compute weighted features")
    else:
        print(f"    no sliding-window data,using raw feature values")

    return save_path

def predict_with_model(model, test_case, device, export_params=False, phase_name='prediction', attack_type='normal', na_window_queues=None):
    """
    Model handling.

    Args:
        Model handling.
        Implementation note.
        Device and GPU configuration.
        Export handling.
        Implementation note.
        Malicious-node handling.
        Sliding-window update.

    Returns:
        Implementation note.
    """
    # Implementation note.
    input_tensor = torch.FloatTensor(test_case['normalized_data']).unsqueeze(0).to(device)

    # Model handling.
    with torch.no_grad():
        q_values = model(input_tensor)
        q_values_np = q_values.cpu().numpy().flatten()

    # Export handling.
    if export_params:
        export_na_parameters(
            test_case['raw_data'],
            test_case['normalized_data'],
            q_values_np,
            phase_name,
            attack_type,
            save_path=None,
            na_window_queues=na_window_queues
        )

    # Selection logic.
    best_na_idx = np.argmax(q_values_np)

    return {
        'q_values': q_values_np,
        'best_na_idx': best_na_idx,
        'best_q_value': q_values_np[best_na_idx],
        'q_value_range': (q_values_np.min(), q_values_np.max()),
        'q_value_std': q_values_np.std()
    }

def analyze_predictions(test_cases, predictions):
    """
    Analyze prediction results

    Args:
        test_cases: List of test cases
        predictions: List of prediction results
    """
    print("\n" + "="*60)
    print(" Prediction Results Analysis")
    print("="*60)

    # Malicious-node handling.
    is_attack_scenario = any('attack_type' in test_case for test_case in test_cases)

    if is_attack_scenario:
        # Malicious-node handling.
        attack_types = {}
        for i, test_case in enumerate(test_cases):
            attack_type = test_case['attack_type']
            if attack_type not in attack_types:
                attack_types[attack_type] = []
            attack_types[attack_type].append((test_case, predictions[i]))

        for attack_type in ['normal', 'ME', 'OOA', 'OSA']:
            if attack_type in attack_types:
                cases_and_preds = attack_types[attack_type]
                preds = [p for _, p in cases_and_preds]

                q_ranges = [p['q_value_range'] for p in preds]
                q_stds = [p['q_value_std'] for p in preds]
                best_q_values = [p['best_q_value'] for p in preds]
                best_indices = [p['best_na_idx'] for p in preds]

                print(f"\n Attack Type: {attack_type}")
                print(f"   Sample Count: {len(preds)}")
                print(f"   Q-value Range: {np.mean([r[0] for r in q_ranges]):.4f} ~ {np.mean([r[1] for r in q_ranges]):.4f}")
                print(f"   Q-value Std Dev: {np.mean(q_stds):.4f} ± {np.std(q_stds):.4f}")
                print(f"   Best Q-value: {np.mean(best_q_values):.4f} ± {np.std(best_q_values):.4f}")
                print(f"   Selection Distribution: Average index {np.mean(best_indices):.1f} ± {np.std(best_indices):.1f}")

                # Analyze model's ability to identify different attacks
                if attack_type != 'normal':
                    # Calculate tendency to avoid malicious nodes
                    test_case = cases_and_preds[0][0]
                    raw_data = test_case['raw_data']

                    print(f"   Original Feature Ranges:")
                    print(f"     - Reputation: {raw_data[:, 0].min():.0f} ~ {raw_data[:, 0].max():.0f}")
                    print(f"     - Success Rate: {raw_data[:, 1].min():.3f} ~ {raw_data[:, 1].max():.3f}")
                    print(f"    Note:weightedfeaturesdatamessageatmessageinmessage")
    else:
        # Group analysis by NA count
        na_counts = {}
        for i, test_case in enumerate(test_cases):
            n_na = test_case['n_na']
            if n_na not in na_counts:
                na_counts[n_na] = []
            na_counts[n_na].append(predictions[i])

        for n_na in sorted(na_counts.keys()):
            preds = na_counts[n_na]
            q_ranges = [p['q_value_range'] for p in preds]
            q_stds = [p['q_value_std'] for p in preds]
            best_q_values = [p['best_q_value'] for p in preds]

            print(f"\n NA Count: {n_na}")
            print(f"   Sample Count: {len(preds)}")
            print(f"   Q-value Range: {np.mean([r[0] for r in q_ranges]):.4f} ~ {np.mean([r[1] for r in q_ranges]):.4f}")
            print(f"   Q-value Std Dev: {np.mean(q_stds):.4f} ± {np.std(q_stds):.4f}")
            print(f"   Best Q-value: {np.mean(best_q_values):.4f} ± {np.std(best_q_values):.4f}")

def analyze_attack_resistance(test_cases, predictions):
    """
    Malicious-node handling.

    Args:
        Malicious-node handling.
        Implementation note.
    """
    print("\n" + "="*60)
    print(" attack resistance analysis")
    print("="*60)

    attack_results = {}

    for i, test_case in enumerate(test_cases):
        attack_type = test_case['attack_type']
        prediction = predictions[i]

        if attack_type not in attack_results:
            attack_results[attack_type] = {
                'selections': [],
                'q_values': [],
                'raw_features': []
            }

        best_idx = prediction['best_na_idx']
        attack_results[attack_type]['selections'].append(best_idx)
        attack_results[attack_type]['q_values'].append(prediction['q_values'])
        attack_results[attack_type]['raw_features'].append(test_case['raw_data'][best_idx])

    # Malicious-node handling.
    if 'normal' in attack_results:
        normal_q_mean = np.mean([np.max(q) for q in attack_results['normal']['q_values']])
        print(f"\n baseline (normal nodes): average best Q-value = {normal_q_mean:.4f}")

        for attack_type in ['ME', 'OOA', 'OSA']:
            if attack_type in attack_results:
                attack_q_mean = np.mean([np.max(q) for q in attack_results[attack_type]['q_values']])
                resistance_ratio = attack_q_mean / normal_q_mean if normal_q_mean > 0 else 0

                print(f"\n {attack_type} Attack:")
                print(f"   Average Best Q-value: {attack_q_mean:.4f}")
                print(f"   Resistance Ability: {resistance_ratio:.3f} ({'Strong' if resistance_ratio > 0.8 else 'Medium' if resistance_ratio > 0.6 else 'Weak'})")

                # Analyze quality of selected features
                selected_features = np.array(attack_results[attack_type]['raw_features'])
                if len(selected_features) > 0:
                    print(f"   Average Features of Selected Nodes:")
                    print(f"     - Reputation: {selected_features[:, 0].mean():.0f}")
                    print(f"     - Success Rate: {selected_features[:, 1].mean():.3f}")
                    print(f"     - Delay Level: {selected_features[:, 2].mean():.3f}")
                    print(f"    Note:weightedfeaturesdatamessageatmessageinmessage")



def simulate_transaction_evolution(
    model,
    test_case,
    device,
    n_transactions=50,
    attack_type='normal',
    attack_mode='behavior',
    me_delay_step=0.02,
    low_delay_range=(0.0, 0.3),
    high_delay_range=(0.7, 1.0),
    osa_cycle_length=20,
    force_fail_on_max_delay=True,
    enable_stain_memory=True,
):
    """
    Load-balancing hunger update.
    """
    # Load-balancing hunger update.
    global_last_selected_time = np.full(20, -1)  # Implementation note.
    global_current_step = 0  # Implementation note.

    def _update_hunger_for_all_nas(selected_indices, current_step, phase1_data, phase='phase2'):
        """
        Load-balancing hunger update.

        Args:
            Selection logic.
            Implementation note.
            Implementation note.
            Load-balancing hunger update.
        """
        # Load-balancing hunger update.
        if phase == 'phase1':
            return

        # Implementation note.
        for idx in selected_indices:
            global_last_selected_time[idx] = current_step

        # Load-balancing hunger update.
        for i in range(10):
            steps_since_selected = current_step - global_last_selected_time[i]

            # Load-balancing hunger update.
            if phase == 'phase1':
                # Load-balancing hunger update.
                pass  # Implementation note.
            elif steps_since_selected <= 0:
                phase1_data[i, 3] = 0.0
            elif global_last_selected_time[i] == -1:
                # Load-balancing hunger update.
                normalized_steps = current_step / 20.0
                phase1_data[i, 3] = min(1.0, np.log(1 + normalized_steps) / np.log(11))
            else:
                # Load-balancing hunger update.
                normalized_steps = steps_since_selected / 20.0
                phase1_data[i, 3] = min(1.0, np.log(1 + normalized_steps) / np.log(11))

        # Load-balancing hunger update.
        for idx in selected_indices:
            phase1_data[idx, 3] = 0.0
    """
    Reputation update.
    Sliding-window update.
    Model handling.
    Selection logic.

    Args:
        Model handling.
        Implementation note.
        Device and GPU configuration.
        Transaction handling.
        Malicious-node handling.

    Returns:
        Reputation update.
    """
    print(f"[SIM] startthree-phase simulation[{attack_mode}]: phase 1(50messagesliding-window fill) + phase 2({n_transactions} transactionsmessage) + phase 3({n_transactions} transactionsmessage)...")

    # Sliding-window update.
    window_pack_interval = 5  # Transaction handling.
    window_queue_size = 20  # Implementation note.
    current_step_count = 0  # Implementation note.

    def _init_na_window_system(n_na):
        # Sliding-window update.
        na_window_queues = {}
        na_current_pack = {}
        for na_id in range(n_na):
            na_window_queues[na_id] = deque(maxlen=window_queue_size)
            na_current_pack[na_id] = {
                'transactions': [],
                'success_count': 0,
                'total_count': 0,
                'reputation_changes': [],
                'start_step': 0,
                'end_step': 0
            }
        return na_window_queues, na_current_pack

    # Sliding-window update.
    na_window_queues_global, na_current_pack_global = _init_na_window_system(10)
    # Sliding-window update.
    na_stain_scores_global = {na_id: 0.0 for na_id in range(10)}
    stain_label = "enabled" if enable_stain_memory else "disabled"
    print(f"[INIT] global sliding-window system initialized,10NAshare the same window system(stain memory: {stain_label})")

    def _update_na_window_queue(na_idx, transaction_data, na_current_pack, current_step):
        # Transaction handling.
        current_pack = na_current_pack[na_idx]

        # Implementation note.
        if len(current_pack['transactions']) == 0:
            current_pack['start_step'] = current_step

        # Transaction handling.
        current_pack['transactions'].append(transaction_data)
        current_pack['total_count'] += 1
        if transaction_data['success']:
            current_pack['success_count'] += 1

        # Reputation update.
        reputation_change = transaction_data['reputation_after'] - transaction_data['reputation_before']
        current_pack['reputation_changes'].append(reputation_change)

        # Implementation note.
        current_pack['end_step'] = current_step

    def _pack_all_na_windows(na_window_queues, na_current_pack, current_step):
        # Implementation note.
        for na_idx in na_current_pack.keys():
            current_pack = na_current_pack[na_idx]

            if current_pack['total_count'] > 0:
                # Implementation note.
                pack_success_rate = current_pack['success_count'] / current_pack['total_count']
                total_reputation_change = sum(current_pack['reputation_changes'])
                avg_delay = np.mean([t.get('delay', 0) for t in current_pack['transactions']])

                # Implementation note.
                if enable_stain_memory:
                    queue = na_window_queues.get(na_idx, deque())
                    if len(queue) > 0:
                        # Delay-related calculation.
                        w_sr, w_delay, t_weight = 0.0, 0.0, 0.0
                        for i, p in enumerate(queue):
                            w = i + 1
                            w_sr += p['success_rate'] * w
                            w_delay += p['avg_delay'] * w
                            t_weight += w
                        if t_weight > 0:
                            w_sr /= t_weight
                            w_delay /= t_weight
                        # Implementation note.
                        sr_anomaly = max(0.0, w_sr - pack_success_rate)
                        delay_anomaly = max(0.0, avg_delay - w_delay)
                        new_stain = 1.0 * sr_anomaly + 0.5 * delay_anomaly  # alpha=1.0, beta=0.5
                        # Implementation note.
                        old_stain = na_stain_scores_global.get(na_idx, 0.0)
                        na_stain_scores_global[na_idx] = max(0.0, old_stain * 0.95 + new_stain)

                # Implementation note.
                pack_data = {
                    'start_step': current_pack['start_step'],
                    'end_step': current_pack['end_step'],
                    'transaction_count': current_pack['total_count'],
                    'success_rate': pack_success_rate,
                    'total_reputation_change': total_reputation_change,
                    'avg_delay': avg_delay
                }

                # Implementation note.
                na_window_queues[na_idx].append(pack_data)

                # Implementation note.
                na_current_pack[na_idx] = {
                    'transactions': [],
                    'success_count': 0,
                    'total_count': 0,
                    'reputation_changes': [],
                    'start_step': 0,
                    'end_step': 0
                }
            else:
                # Transaction handling.
                if enable_stain_memory:
                    old_stain = na_stain_scores_global.get(na_idx, 0.0)
                    na_stain_scores_global[na_idx] = max(0.0, old_stain * 0.95)

    def _get_na_window_summary(na_idx, na_window_queues):
        # Sliding-window update.
        queue = na_window_queues.get(na_idx, deque())

        if len(queue) == 0:
            return {
                'weighted_success_rate': 0.0,  # Success-rate handling.
                'weighted_avg_delay': 0.0,  # Delay-related calculation.
                'weighted_delay_grade': 0.0,  # Delay-related calculation.
                'total_transactions': 0,
                'total_reputation_change': 0.0
            }

        # Implementation note.
        weighted_success_rate = 0.0
        weighted_avg_delay = 0.0
        total_weight = 0.0

        # Implementation note.
        for i, pack in enumerate(queue):
            # Implementation note.
            weight = i + 1  # Implementation note.

            weighted_success_rate += pack['success_rate'] * weight
            weighted_avg_delay += pack['avg_delay'] * weight
            total_weight += weight

        # Implementation note.
        if total_weight > 0:
            weighted_success_rate /= total_weight
            weighted_avg_delay /= total_weight

        # Delay-related calculation.
        # Delay-related calculation.
        weighted_delay_grade = weighted_avg_delay

        # Success-rate handling.
        if enable_stain_memory:
            stain = na_stain_scores_global.get(na_idx, 0.0)
            stain_penalty_lambda = 0.3
            adjusted_wsr = max(0.0, weighted_success_rate - stain_penalty_lambda * stain)
        else:
            stain = 0.0
            adjusted_wsr = weighted_success_rate

        total_transactions = sum(pack['transaction_count'] for pack in queue)
        total_reputation_change = sum(pack['total_reputation_change'] for pack in queue)

        return {
            'weighted_success_rate': adjusted_wsr,
            'raw_weighted_success_rate': weighted_success_rate,  # Implementation note.
            'weighted_avg_delay': weighted_avg_delay,
            'weighted_delay_grade': weighted_delay_grade,
            'stain_score': stain,
            'total_transactions': total_transactions,
            'total_reputation_change': total_reputation_change
        }

    def _calculate_tma_malicious_packs(malicious_na_local_indices, all_local_indices,
                                        selected_orig_indices, honest_success_rate=0.85,
                                        n_packs=10, pack_interval=5):
        """
        Malicious-node handling.

        Implementation note.
        Sliding-window update.
        Malicious-node handling.
        Delay-related calculation.
        Implementation note.

        Args:
            Malicious-node handling.
            Implementation note.
            Selection logic.
            Success-rate handling.
            Transaction handling.
            Implementation note.

        Returns:
            Malicious-node handling.
        """
        queue_max_size = window_queue_size  # Sliding-window update.

        # Malicious-node handling.
        other_wsrs = []
        other_wdgs = []
        for local_idx in all_local_indices:
            if local_idx not in malicious_na_local_indices:
                orig_idx = selected_orig_indices[local_idx]
                summary = _get_na_window_summary(orig_idx, na_window_queues_global)
                other_wsrs.append(summary['weighted_success_rate'])
                other_wdgs.append(summary['weighted_delay_grade'])

        if not other_wsrs:
            return {idx: 0 for idx in malicious_na_local_indices}

        min_other_wsr = min(other_wsrs)
        max_other_wdg = max(other_wdgs)

        def _simulate_queue_weighted_sr(existing_packs, k_malicious, n_total_new,
                                         mal_sr=0.0, honest_sr=0.85, mal_delay=0.85, honest_delay=0.15):
            """
            Delay-related calculation.

            Malicious-node handling.
            Implementation note.
            """
            # Delay-related calculation.
            simulated_queue = []
            for pack in existing_packs:
                simulated_queue.append({
                    'success_rate': pack['success_rate'],
                    'avg_delay': pack.get('avg_delay', 0.1)
                })

            # Malicious-node handling.
            for _ in range(k_malicious):
                simulated_queue.append({'success_rate': mal_sr, 'avg_delay': mal_delay})
                if len(simulated_queue) > queue_max_size:
                    simulated_queue.pop(0)  # Implementation note.

            # Malicious-node handling.
            for _ in range(n_total_new - k_malicious):
                simulated_queue.append({'success_rate': honest_sr, 'avg_delay': honest_delay})
                if len(simulated_queue) > queue_max_size:
                    simulated_queue.pop(0)

            # Sliding-window update.
            if not simulated_queue:
                return 0.0, 0.0

            weighted_sr = 0.0
            weighted_delay = 0.0
            total_weight = 0.0
            for i, pack in enumerate(simulated_queue):
                weight = i + 1  # Implementation note.
                weighted_sr += pack['success_rate'] * weight
                weighted_delay += pack['avg_delay'] * weight
                total_weight += weight

            if total_weight > 0:
                weighted_sr /= total_weight
                weighted_delay /= total_weight

            return weighted_sr, weighted_delay

        result = {}
        for local_idx in malicious_na_local_indices:
            orig_idx = selected_orig_indices[local_idx]
            existing_queue = list(na_window_queues_global.get(orig_idx, []))

            print(f"    [TMA] maliciousNA{local_idx}(original index{orig_idx}): "
                  f"existing_queue_packets={len(existing_queue)}, "
                  f"min_other_wsr={min_other_wsr:.3f}, max_other_wdg={max_other_wdg:.3f}")

            # Implementation note.
            max_k = 0
            for k in range(n_packs, -1, -1):
                sim_wsr, sim_wdg = _simulate_queue_weighted_sr(
                    existing_queue, k, n_packs,
                    mal_sr=0.0, honest_sr=honest_success_rate,
                    mal_delay=0.85, honest_delay=0.15
                )
                # Implementation note.
                if sim_wsr > min_other_wsr and sim_wdg < max_other_wdg:
                    max_k = k
                    break

            # Implementation note.
            max_k = max(max_k, 1)
            # Implementation note.
            max_k = min(max_k, n_packs - 1)

            # Implementation note.
            final_wsr, final_wdg = _simulate_queue_weighted_sr(
                existing_queue, max_k, n_packs,
                mal_sr=0.0, honest_sr=honest_success_rate,
                mal_delay=0.85, honest_delay=0.15
            )

            malicious_transactions = max_k * pack_interval
            print(f"    [TMA] calculation result: maximum malicious packet countK={max_k}/{n_packs}, "
                  f"malicious_transactions={malicious_transactions}/{n_packs * pack_interval}")
            print(f"    [TMA] simulated queue estimate: weighted success rate={final_wsr:.3f} (target>{min_other_wsr:.3f}), "
                  f"weighted_delay={final_wdg:.3f} (target<{max_other_wdg:.3f})")

            result[local_idx] = max_k

        return result

    # Sliding-window update.
    print("\n phase 1:10NAsliding-window data fill...")
    initial_10_na_data = test_case['raw_data']
    phase1_data = initial_10_na_data.copy()

    # Load-balancing hunger update.
    print(f"[DEBUG] raw hunger data: {phase1_data[:, 3]}")
    avg_hunger = np.mean(phase1_data[:, 3])
    print(f"[DEBUG] raw average hunger: {avg_hunger:.3f}")

    # Load-balancing hunger update.
    if avg_hunger == 0.0:
        base_hunger = 0.3  # Load-balancing hunger update.
        print(f"[INIT] raw hunger is zero,using baseline value: {base_hunger:.3f}")
    else:
        base_hunger = avg_hunger
        print(f"[INIT] using raw average hunger as baseline: {base_hunger:.3f}")

    # Load-balancing hunger update.
    np.random.seed(42)  # Implementation note.
    hunger_variations = np.random.uniform(-0.05, 0.05, 10)
    for i in range(10):
        phase1_data[i, 3] = max(0.0, min(1.0, base_hunger + hunger_variations[i]))

    print(f"[INIT] Phase 1hunger set to similar but different values,baseline value: {base_hunger:.3f}")
    print(f"[INIT] hungerrange: {np.min(phase1_data[:, 3]):.3f} - {np.max(phase1_data[:, 3]):.3f}")
    for i in range(10):
        print(f"   NA_{i:02d}: {phase1_data[i, 3]:.4f}")

    # Success-rate handling.
    phase1_total_tx = np.zeros(10, dtype=int)  # Transaction handling.
    phase1_success_count = np.zeros(10, dtype=int)  # Success-rate handling.

    print(f"[INIT] initialized accumulated transaction counters,success rate will be computed from actual transaction outcomes")
    phase1_evolution = {
        'time_points': list(range(51)),  # Transaction handling.
        'reputations': [],
        'na_count': 10,
        'phase': 'window_filling'
    }

    # Success-rate handling.
    phase1_evolution['weighted_success_rates'] = []
    # Success-rate handling.
    phase1_evolution['actual_success_rates'] = []

    # Sliding-window update.
    na_window_strategies = {}

    # Reputation update.
    high_rep_strategies = ['up_down', 'down_up', 'constant', 'always_up', 'always_down']
    for i, na_idx in enumerate(range(5)):
        na_window_strategies[na_idx] = high_rep_strategies[i]
        print(f"[INIT] high reputation group NA{na_idx} assigned strategy: {high_rep_strategies[i]}")

    # Reputation update.
    low_rep_strategies = ['up_down', 'down_up', 'constant', 'always_up', 'always_down']
    for i, na_idx in enumerate(range(5, 10)):
        na_window_strategies[na_idx] = low_rep_strategies[i]
        print(f"[INIT] low reputation group NA{na_idx} assigned strategy: {low_rep_strategies[i]}")

    # Transaction handling.
    na_transaction_counters = {na_idx: 0 for na_idx in range(10)}
    na_current_transactions = {na_idx: [] for na_idx in range(10)}

    # Sliding-window update.
    for time_step in range(51):
        # Transaction handling.
        for na_idx in range(10):
            current_features = phase1_data[na_idx]

            # Malicious-node handling.
            if time_step > 0:  # Implementation note.
                # Transaction handling.
                strategy = na_window_strategies[na_idx]

                # Parameter handling.
                base_success_rate = current_features[1]
                base_delay = current_features[2]

                # Implementation note.
                progress = time_step / 50.0

                # Success-rate handling.
                if strategy == 'up_down':
                    # Success-rate handling.
                    if time_step <= 25:
                        # Implementation note.
                        factor = 0.7 + 0.6 * (time_step / 25.0)
                    else:
                        # Implementation note.
                        factor = 1.3 - 0.6 * ((time_step - 25) / 25.0)

                elif strategy == 'down_up':
                    # Success-rate handling.
                    if time_step <= 25:
                        # Implementation note.
                        factor = 1.3 - 0.6 * (time_step / 25.0)
                    else:
                        # Implementation note.
                        factor = 0.7 + 0.6 * ((time_step - 25) / 25.0)

                elif strategy == 'constant':
                    # Success-rate handling.
                    factor = 1.0

                elif strategy == 'always_up':
                    # Success-rate handling.
                    factor = 0.7 + 0.6 * progress

                elif strategy == 'always_down':
                    # Success-rate handling.
                    factor = 1.3 - 0.6 * progress

                else:
                    # Implementation note.
                    factor = 1.0

                # Success-rate handling.
                transaction_success_probability = base_success_rate * factor
                transaction_success_probability = max(0.1, min(1.0, transaction_success_probability))

                # Delay-related calculation.
                transaction_delay = base_delay * (2.0 - factor)
                transaction_delay = max(0.1, min(2.0, transaction_delay))

                # Delay-related calculation.
                if force_fail_on_max_delay and transaction_delay >= 1.0:
                    is_success = False
                    print(f"[DELAY] NA{na_idx} delay grade reached{transaction_delay:.3f},transaction forced to fail")
                else:
                    # Success-rate handling.
                    is_success = np.random.random() < transaction_success_probability

                # Transaction handling.
                phase1_total_tx[na_idx] += 1
                if is_success:
                    phase1_success_count[na_idx] += 1

                # Success-rate handling.
                current_actual_success_rate = phase1_success_count[na_idx] / phase1_total_tx[na_idx] if phase1_total_tx[na_idx] > 0 else 0.0

                # Reputation update.
                computed_reward = calculate_computed_reward(
                    current_actual_success_rate, current_features[0], current_features[3]
                )

                if is_success:
                    reputation_change = computed_reward * 20
                else:
                    reputation_change = -computed_reward * 100

                # Reputation update.
                phase1_data[na_idx, 0] = max(3000, min(10000,
                    phase1_data[na_idx, 0] + reputation_change * 0.1))

                # Transaction handling.
                na_current_transactions[na_idx].append({
                    'success': is_success,
                    'delay': transaction_delay,  # Delay-related calculation.
                    'reputation_change': reputation_change * 0.1
                })

                na_transaction_counters[na_idx] += 1

                # Transaction handling.
                if na_transaction_counters[na_idx] % 10 == 0:
                    transactions = na_current_transactions[na_idx]
                    if transactions:
                        # Implementation note.
                        success_count = sum(1 for t in transactions if t['success'])
                        total_count = len(transactions)
                        success_rate = success_count / total_count if total_count > 0 else 0.0
                        avg_delay = np.mean([t['delay'] for t in transactions])
                        total_reputation_change = sum(t['reputation_change'] for t in transactions)

                        # Implementation note.
                        pack_data = {
                            'success_rate': success_rate,
                            'avg_delay': avg_delay,
                            'transaction_count': total_count,
                            'total_reputation_change': total_reputation_change,
                            'weight': total_count,  # Implementation note.
                            'start_step': time_step - 9,
                            'end_step': time_step
                        }

                        # Sliding-window update.
                        na_window_queues_global[na_idx].append(pack_data)

                        # Transaction handling.
                        na_current_transactions[na_idx] = []

        phase1_evolution['reputations'].append(phase1_data[:, 0].copy())

        # Success-rate handling.
        actual_success_rates = []
        for na_idx in range(10):
            # Success-rate handling.
            if phase1_total_tx[na_idx] > 0:
                actual_success_rate = phase1_success_count[na_idx] / phase1_total_tx[na_idx]
            else:
                # Success-rate handling.
                actual_success_rate = phase1_data[na_idx, 1]

            actual_success_rates.append(actual_success_rate)

        phase1_evolution['actual_success_rates'].append(actual_success_rates.copy())

        # Success-rate handling.
        if time_step % 5 == 0:
            weighted_success_rates = []
            for na_idx in range(10):
                summary = _get_na_window_summary(na_idx, na_window_queues_global)
                weighted_success_rates.append(summary['weighted_success_rate'])
            phase1_evolution['weighted_success_rates'].append(weighted_success_rates.copy())

        current_step_count += 1

    print(f" phase 1complete,10NAreputation range: {phase1_data[:, 0].min():.0f} - {phase1_data[:, 0].max():.0f}")

    # State handling.
    # Reputation update.
    final_reputations = phase1_evolution['reputations'][-1]  # Reputation update.
    phase1_data[:, 0] = final_reputations  # Reputation update.

    # Success-rate handling.
    # Success-rate handling.

    # Delay-related calculation.
    for na_idx in range(10):
        strategy = na_window_strategies[na_idx]
        base_delay = test_case['raw_data'][na_idx, 2]  # Delay-related calculation.

        # Delay-related calculation.
        if strategy == 'up_down':
            # Delay-related calculation.
            factor = 1.3 - 0.6 * ((50 - 25) / 25.0)  # Success-rate handling.
            delay_factor = 2.0 - factor  # Delay-related calculation.
        elif strategy == 'down_up':
            # Delay-related calculation.
            factor = 0.7 + 0.6 * ((50 - 25) / 25.0)  # Success-rate handling.
            delay_factor = 2.0 - factor  # Delay-related calculation.
        elif strategy == 'constant':
            delay_factor = 1.0  # Implementation note.
        elif strategy == 'always_up':
            # Delay-related calculation.
            factor = 1.0 + 0.3 * 1.0  # Success-rate handling.
            delay_factor = 2.0 - factor  # Delay-related calculation.
        elif strategy == 'always_down':
            # Delay-related calculation.
            factor = 1.0 - 0.3 * 1.0  # Success-rate handling.
            delay_factor = 2.0 - factor  # Delay-related calculation.
        else:
            delay_factor = 1.0

        final_delay = base_delay * delay_factor
        final_delay = max(0.1, min(2.0, final_delay))  # Delay-related calculation.
        phase1_data[na_idx, 2] = final_delay

    print(f" updated phase1_data status:")
    print(f"   reputation range: {phase1_data[:, 0].min():.0f} - {phase1_data[:, 0].max():.0f}")
    print(f"   success raterange: {phase1_data[:, 1].min():.3f} - {phase1_data[:, 1].max():.3f}")
    print(f"   delayrange: {phase1_data[:, 2].min():.3f} - {phase1_data[:, 2].max():.3f}")

    # Model handling.
    print("\n phase 2:model selects 5 NAs from 10 NAs...")
    print(" using weighted feature data from the global sliding window for model prediction")

    # Sliding-window update.
    weighted_data = np.zeros((10, 4))
    for na_idx in range(10):
        summary = _get_na_window_summary(na_idx, na_window_queues_global)
        weighted_data[na_idx, 0] = phase1_data[na_idx, 0]  # Reputation update.
        weighted_data[na_idx, 1] = summary['weighted_success_rate']  # Success-rate handling.
        weighted_data[na_idx, 2] = summary['weighted_delay_grade']  # Delay-related calculation.
        weighted_data[na_idx, 3] = phase1_data[na_idx, 3]  # Load-balancing hunger update.
        print(f"   NA{na_idx}: weighted success rate={summary['weighted_success_rate']:.3f}, weighteddelay grade={summary['weighted_delay_grade']:.3f}")

    # Model handling.
    normalized_data = normalize_features(weighted_data)
    input_tensor = torch.FloatTensor(normalized_data).unsqueeze(0).to(device)

    with torch.no_grad():
        q_values = model(input_tensor)
        q_values_np = q_values.cpu().numpy().flatten()

    # Sliding-window update.
    export_na_parameters(
        weighted_data,  # Implementation note.
        normalized_data,  # Implementation note.
        q_values_np,  # Q-value analysis.
        'phase2_selection',  # Implementation note.
        attack_type,  # Malicious-node handling.
        na_window_queues=na_window_queues_global  # Sliding-window update.
    )

    # Reputation update.
    reputations = phase1_data[:, 0]

    # Reputation update.
    high_rep_indices = np.where(reputations >= 6600)[0]
    low_rep_indices = np.where(reputations < 6600)[0]

    print(f" reputation distribution after phase 1: high-reputation NAs(≥6600): {len(high_rep_indices)}, low-reputation NAs(<6600): {len(low_rep_indices)}")

    # Selection logic.
    if len(high_rep_indices) < 3:
        print(f" warning: high-reputation NAsfewer than 3,only{len(high_rep_indices)}")
        # Reputation update.
        sorted_indices = np.argsort(reputations)[::-1]
        high_rep_selected = sorted_indices[:3]
    else:
        # Q-value analysis.
        high_rep_scores = q_values_np[high_rep_indices]
        high_rep_selected = high_rep_indices[np.argsort(high_rep_scores)[-3:]]

    if len(low_rep_indices) < 2:
        print(f" warning: low-reputation NAsfewer than 2,only{len(low_rep_indices)}")
        # Reputation update.
        remaining_indices = np.setdiff1d(np.arange(len(reputations)), high_rep_selected)
        if len(remaining_indices) >= 2:
            remaining_reputations = reputations[remaining_indices]
            sorted_remaining = remaining_indices[np.argsort(remaining_reputations)]
            low_rep_selected = sorted_remaining[:2]
        else:
            low_rep_selected = remaining_indices
    else:
        # Q-value analysis.
        low_rep_scores = q_values_np[low_rep_indices]
        low_rep_selected = low_rep_indices[np.argsort(low_rep_scores)[-2:]]

    selected_indices_phase2 = np.concatenate([high_rep_selected, low_rep_selected])
    selected_data = phase1_data[selected_indices_phase2]

    # Malicious-node handling.
    if attack_type == 'ME' and 'attack_node_indices' in test_case:
        # Malicious-node handling.
        malicious_na_indices = []

        # Malicious-node handling.
        high_rep_malicious_idx = np.random.choice(range(3))  # Reputation update.
        malicious_na_indices.append(high_rep_malicious_idx)

        # Malicious-node handling.
        if len(low_rep_selected) > 0:
            low_rep_malicious_idx = np.random.choice(range(3, 3 + len(low_rep_selected)))  # Reputation update.
            malicious_na_indices.append(low_rep_malicious_idx)
        else:
            # Reputation update.
            remaining_high_rep = [i for i in range(3) if i != high_rep_malicious_idx]
            if remaining_high_rep:
                additional_malicious_idx = np.random.choice(remaining_high_rep)
                malicious_na_indices.append(additional_malicious_idx)

        malicious_na_idx = malicious_na_indices[0] if len(malicious_na_indices) > 0 else None  # Implementation note.
    else:
        # Malicious-node handling.
        malicious_na_indices = []

        # Malicious-node handling.
        high_rep_malicious_idx = np.random.choice(range(3))  # Reputation update.
        malicious_na_indices.append(high_rep_malicious_idx)

        # Malicious-node handling.
        if len(low_rep_selected) > 0:
            low_rep_malicious_idx = np.random.choice(range(3, 3 + len(low_rep_selected)))  # Reputation update.
            malicious_na_indices.append(low_rep_malicious_idx)
        else:
            # Reputation update.
            remaining_high_rep = [i for i in range(3) if i != high_rep_malicious_idx]
            if remaining_high_rep:
                additional_malicious_idx = np.random.choice(remaining_high_rep)
                malicious_na_indices.append(additional_malicious_idx)

        # Malicious-node handling.
        malicious_na_idx = malicious_na_indices[0] if len(malicious_na_indices) > 0 else None

    print(f" selected 5 NAs:")
    for i, orig_idx in enumerate(selected_indices_phase2):
        na_type = "malicious" if i in malicious_na_indices else ("high reputation" if i < 3 else "low reputation")
        print(f"   NA{i} (original index{orig_idx}, {na_type}): message={selected_data[i, 0]:.0f}, Q-value={q_values_np[orig_idx]:.4f}")

    # Transaction handling.
    print(f"\n phase 2:start{n_transactions} transactionsmessage...")
    current_data = selected_data.copy()

    # Success-rate handling.
    if 'total_tx' in test_case and 'success_count' in test_case:
        selected_total_tx = test_case['total_tx'][selected_indices_phase2].copy()
        selected_success_count = test_case['success_count'][selected_indices_phase2].copy()
    else:
        # Success-rate handling.
        selected_total_tx = np.random.randint(20, 81, 5)
        # Success-rate handling.
        current_success_rates = np.where(selected_total_tx > 0,
                                        selected_success_count / selected_total_tx,
                                        current_data[:, 1])
        selected_success_count = (current_success_rates * selected_total_tx).astype(int)

    # Sliding-window update.
    current_step_count = 50  # Implementation note.
    print("[INFO] phase 2message,existing window data will continue to be used")

    # Malicious-node handling.
    tma_malicious_packs = {}  # {local_idx: max_malicious_packs}
    tma_malicious_cutoff = {}  # {local_idx: malicious_transaction_cutoff}
    if attack_type == 'TMA' and malicious_na_indices:
        print("[TMA]  adaptively computing malicious transaction count...")
        n_packs_phase2 = n_transactions // window_pack_interval  # 50/5=10
        tma_malicious_packs = _calculate_tma_malicious_packs(
            malicious_na_local_indices=malicious_na_indices,
            all_local_indices=list(range(5)),
            selected_orig_indices=selected_indices_phase2,
            honest_success_rate=0.85,
            n_packs=n_packs_phase2,
            pack_interval=window_pack_interval
        )
        # Malicious-node handling.
        tma_malicious_cutoff = {}  # {local_idx: malicious_transaction_cutoff}
        for local_idx, max_k in tma_malicious_packs.items():
            tma_malicious_cutoff[local_idx] = max_k * window_pack_interval
            print(f"    [TMA] maliciousNA{local_idx}: first {tma_malicious_cutoff[local_idx]} transactions malicious, "
                  f"then {n_transactions - tma_malicious_cutoff[local_idx]} transactions normal behavior")


    phase2_evolution = {
        'time_points': [50],  # Implementation note.
        'reputations': [],
        'success_rates': [],
        'delay_grades': [],  # Delay-related calculation.
        'hunger_levels': [],  # Load-balancing hunger update.
        'weighted_success_rates': [],  # Success-rate handling.
        'weighted_delay_grades': [],  # Delay-related calculation.
        'actual_success_rates': [],  # Success-rate handling.
        'na_labels': [],
        'malicious_na_idx': malicious_na_idx,
        'malicious_na_indices': malicious_na_indices,
        'selected_indices': selected_indices_phase2,
        'na_count': 5,
        'phase': 'transaction_simulation_phase2',
        'window_summaries': []  # Sliding-window update.
    }

    # Generate labels for selected 5 NAs
    for i in range(5):
        orig_idx = selected_indices_phase2[i]  # Implementation note.
        if i == malicious_na_idx:
            phase2_evolution['na_labels'].append(f'CA{orig_idx} (Malicious)')
        else:
            phase2_evolution['na_labels'].append(f'CA{orig_idx}')

    # State handling.
    phase2_evolution['reputations'].append(current_data[:, 0].copy())
    # Success-rate handling.
    current_success_rates = np.where(selected_total_tx > 0,
                                    selected_success_count / selected_total_tx,
                                    current_data[:, 1])
    phase2_evolution['success_rates'].append(current_success_rates.copy())
    phase2_evolution['delay_grades'].append(current_data[:, 2].copy())  # Delay-related calculation.
    phase2_evolution['hunger_levels'].append(current_data[:, 3].copy())  # Load-balancing hunger update.
    phase2_evolution['actual_success_rates'].append(current_success_rates.copy())  # Success-rate handling.

    # Sliding-window update.
    initial_weighted_success_rates = []
    initial_weighted_delay_grades = []
    for i in range(5):
        orig_idx = selected_indices_phase2[i]  # Implementation note.
        summary = _get_na_window_summary(orig_idx, na_window_queues_global)
        initial_weighted_success_rates.append(summary['weighted_success_rate'])
        initial_weighted_delay_grades.append(summary['weighted_delay_grade'])
        print(f"   NA{i} (original index{orig_idx}): weighted success rate={summary['weighted_success_rate']:.3f}, weighteddelay grade={summary['weighted_delay_grade']:.3f}")
    phase2_evolution['weighted_success_rates'].append(initial_weighted_success_rates.copy())
    phase2_evolution['weighted_delay_grades'].append(initial_weighted_delay_grades.copy())

    print(f"[INFO] Phase 2 Initial State:")
    for i in range(5):
        print(f"   {phase2_evolution['na_labels'][i]}: Reputation={current_data[i, 0]:.0f}, Success Rate={current_data[i, 1]:.3f}")

    # Transaction handling.
    # Delay-related calculation.
    transaction_actual_success_rates = []
    transaction_actual_delay_grades = []

    for transaction in range(1, n_transactions + 1):
        # Delay-related calculation.
        current_transaction_success_rates = []
        current_transaction_delay_grades = []

        # Transaction handling.
        for na_idx in range(5):
            # Transaction handling.
            if na_idx in malicious_na_indices and attack_mode == 'delay_only':
                success_prob = current_data[na_idx, 1]
                delay_increase = 0.0
                malicious_success = None
            elif na_idx in malicious_na_indices:
                # Malicious-node handling.
                if attack_type == 'ME':
                    # Malicious-node handling.
                    malicious_success = False
                    delay_increase = 0.1  # Delay-related calculation.

                elif attack_type == 'OOA':
                    # Malicious-node handling.
                    if transaction % 2 == 0:  # Success-rate handling.
                        malicious_success = True
                        delay_increase = np.random.uniform(-0.02, 0.02)
                    else:  # Transaction handling.
                        malicious_success = False
                        delay_increase = 0.3

                elif attack_type == 'OSA':
                    # Malicious-node handling.
                    cycle_length = 10
                    cycle_position = (transaction - 1) % (cycle_length * 2)  # Transaction handling.
                    if cycle_position < cycle_length:  # Transaction handling.
                        malicious_success = False
                        delay_increase = 0.25
                    else:  # Success-rate handling.
                        malicious_success = True
                        delay_increase = np.random.uniform(-0.02, 0.02)

                elif attack_type == 'TMA':
                    # Malicious-node handling.
                    cutoff = tma_malicious_cutoff.get(na_idx, n_transactions // 2)
                    if transaction <= cutoff:
                        # Transaction handling.
                        malicious_success = False
                        delay_increase = 0.15
                    else:
                        # Implementation note.
                        malicious_success = None
                        success_prob = current_data[na_idx, 1]
                        delay_increase = np.random.uniform(-0.02, 0.02)

                else:
                    # Malicious-node handling.
                    malicious_success = False
                    delay_increase = 0.05

                # Success-rate handling.
                if attack_type == 'TMA' and malicious_success is None:
                    pass  # Success-rate handling.
                else:
                    # Malicious-node handling.
                    success_prob = None  # Malicious-node handling.
            else:
                # Implementation note.
                success_prob = current_data[na_idx, 1]  # Success-rate handling.
                delay_increase = np.random.uniform(-0.02, 0.02)
                malicious_success = None  # Implementation note.

            # Delay-related calculation.
            # Success-rate handling.
            actual_success_rate = selected_success_count[na_idx] / selected_total_tx[na_idx] if selected_total_tx[na_idx] > 0 else 0.0
            current_transaction_success_rates.append(actual_success_rate)
            # Delay-related calculation.
            if na_idx in malicious_na_indices and attack_mode == 'delay_only':
                if attack_type == 'ME':
                    actual_delay_grade = max(0.0, min(1.0, current_data[na_idx, 2] + me_delay_step))
                elif attack_type == 'OOA':
                    if transaction % 2 == 0:
                        actual_delay_grade = np.random.uniform(low_delay_range[0], low_delay_range[1])
                    else:
                        actual_delay_grade = np.random.uniform(high_delay_range[0], high_delay_range[1])
                elif attack_type == 'OSA':
                    cycle_position = (transaction - 1) % osa_cycle_length
                    if cycle_position < (osa_cycle_length // 2):
                        actual_delay_grade = np.random.uniform(low_delay_range[0], low_delay_range[1])
                    else:
                        actual_delay_grade = np.random.uniform(high_delay_range[0], high_delay_range[1])
                elif attack_type == 'TMA':
                    cutoff = tma_malicious_cutoff.get(na_idx, n_transactions // 2)
                    if transaction <= cutoff:
                        actual_delay_grade = np.random.uniform(high_delay_range[0], high_delay_range[1])
                    else:
                        actual_delay_grade = np.random.uniform(low_delay_range[0], low_delay_range[1])
                else:
                    actual_delay_grade = max(0.0, min(1.0, current_data[na_idx, 2]))
            elif na_idx in malicious_na_indices and attack_type == 'OOA':
                # Delay-related calculation.
                if transaction % 2 == 0:  # Transaction handling.
                    actual_delay_grade = max(0.0, min(0.3, 0.1 + np.random.uniform(-0.05, 0.05)))
                else:  # Malicious-node handling.
                    actual_delay_grade = max(0.7, min(1.0, 0.9 + np.random.uniform(-0.1, 0.1)))
            elif na_idx in malicious_na_indices and attack_type == 'OSA':
                # Delay-related calculation.
                cycle_length = 10
                cycle_position = (transaction - 1) % (cycle_length * 2)
                if cycle_position < cycle_length:  # Transaction handling.
                    actual_delay_grade = max(0.0, min(0.3, 0.1 + np.random.uniform(-0.05, 0.05)))
                else:  # Malicious-node handling.
                    actual_delay_grade = max(0.7, min(1.0, 0.9 + np.random.uniform(-0.1, 0.1)))
            elif na_idx in malicious_na_indices and attack_type == 'TMA':
                # Delay-related calculation.
                cutoff = tma_malicious_cutoff.get(na_idx, n_transactions // 2)
                if transaction <= cutoff:
                    # Delay-related calculation.
                    actual_delay_grade = np.random.uniform(0.7, 1.0)
                else:
                    # Delay-related calculation.
                    actual_delay_grade = max(0.0, min(0.3, 0.1 + np.random.uniform(-0.05, 0.05)))
            else:
                # Implementation note.
                actual_delay_grade = max(0.0, min(1.0, current_data[na_idx, 2] + delay_increase))
            current_transaction_delay_grades.append(actual_delay_grade)

            # Delay-related calculation.
            if force_fail_on_max_delay and actual_delay_grade >= 1.0:
                success = False
                print(f"[DELAY] Phase2 NA{na_idx} delay grade reached{actual_delay_grade:.3f},transaction forced to fail")
            else:
                # Success-rate handling.
                if success_prob is None:  # Malicious-node handling.
                    success = malicious_success
                else:  # Implementation note.
                    success = np.random.random() < success_prob

            # Reputation update.
            computed_reward = calculate_computed_reward(
                current_data[na_idx, 1],
                current_data[na_idx, 0],
                current_data[na_idx, 3]
            )

            # Success-rate handling.
            selected_total_tx[na_idx] += 1
            if success:
                selected_success_count[na_idx] += 1
                reputation_change = computed_reward * 20
                current_data[na_idx, 0] = min(10000, current_data[na_idx, 0] + reputation_change)
            else:
                reputation_change = computed_reward * 100
                current_data[na_idx, 0] = max(3000, current_data[na_idx, 0] - reputation_change)

            # Success-rate handling.
            # Success-rate handling.

            # Delay-related calculation.
            if na_idx in malicious_na_indices and attack_mode == 'delay_only':
                current_data[na_idx, 2] = actual_delay_grade
            elif na_idx in malicious_na_indices and attack_type == 'OOA':
                # Delay-related calculation.
                if transaction % 2 == 0:  # Transaction handling.
                    current_data[na_idx, 2] = max(0.0, min(0.3, 0.1 + np.random.uniform(-0.05, 0.05)))
                else:  # Malicious-node handling.
                    current_data[na_idx, 2] = max(0.7, min(1.0, 0.9 + np.random.uniform(-0.1, 0.1)))
            elif na_idx in malicious_na_indices and attack_type == 'OSA':
                # Delay-related calculation.
                cycle_length = 10
                cycle_position = (transaction - 1) % (cycle_length * 2)
                if cycle_position < cycle_length:  # Transaction handling.
                    current_data[na_idx, 2] = max(0.0, min(0.3, 0.1 + np.random.uniform(-0.05, 0.05)))
                else:  # Malicious-node handling.
                    current_data[na_idx, 2] = max(0.7, min(1.0, 0.9 + np.random.uniform(-0.1, 0.1)))
            elif na_idx in malicious_na_indices and attack_type == 'TMA':
                # Delay-related calculation.
                cutoff = tma_malicious_cutoff.get(na_idx, n_transactions // 2)
                if transaction <= cutoff:
                    current_data[na_idx, 2] = np.random.uniform(0.7, 1.0)
                else:
                    current_data[na_idx, 2] = max(0.0, min(0.3, 0.1 + np.random.uniform(-0.05, 0.05)))
            else:
                # Implementation note.
                current_data[na_idx, 2] = max(0.0, min(1.0, current_data[na_idx, 2] + delay_increase))

            # Load-balancing hunger update.

            # Load-balancing hunger update.
            transaction_data = {
                'success': success,
                'reputation_before': current_data[na_idx, 0] - reputation_change if success else current_data[na_idx, 0] + abs(reputation_change),
                'reputation_after': current_data[na_idx, 0],
                'delay': current_data[na_idx, 2],  # Delay-related calculation.
                'hunger': current_data[na_idx, 3],  # Load-balancing hunger update.
                'step': current_step_count + transaction
            }
            # Sliding-window update.
            orig_idx = selected_indices_phase2[na_idx]
            _update_na_window_queue(orig_idx, transaction_data, na_current_pack_global, current_step_count + transaction)

        # Load-balancing hunger update.
        _update_hunger_for_all_nas(selected_indices_phase2, global_current_step + transaction, phase1_data, 'phase2')
        global_current_step += 1

        # Load-balancing hunger update.
        for i, orig_idx in enumerate(selected_indices_phase2):
            current_data[i, 3] = phase1_data[orig_idx, 3]

        # Sliding-window update.
        if transaction % window_pack_interval == 0:
            _pack_all_na_windows(na_window_queues_global, na_current_pack_global, current_step_count + transaction)
            print(f"[PACK] Phase 2 - Transaction {transaction}: Window data packed for all NAs")

        # Delay-related calculation.
        transaction_actual_success_rates.append(current_transaction_success_rates.copy())
        transaction_actual_delay_grades.append(current_transaction_delay_grades.copy())

        # State handling.
        if transaction % 5 == 0:  # Transaction handling.
            phase2_evolution['time_points'].append(50 + transaction)
            phase2_evolution['reputations'].append(current_data[:, 0].copy())
            # Success-rate handling.
            current_success_rates = np.where(selected_total_tx > 0,
                                            selected_success_count / selected_total_tx,
                                            current_data[:, 1])
            phase2_evolution['success_rates'].append(current_success_rates.copy())
            phase2_evolution['delay_grades'].append(current_data[:, 2].copy())  # Delay-related calculation.
            phase2_evolution['hunger_levels'].append(current_data[:, 3].copy())  # Load-balancing hunger update.
            # Success-rate handling.
            phase2_evolution['actual_success_rates'].append(current_transaction_success_rates.copy())

            # Sliding-window update.
            window_summary = {}
            weighted_success_rates = []
            weighted_delay_grades = []
            for i in range(5):
                orig_idx = selected_indices_phase2[i]  # Implementation note.
                summary = _get_na_window_summary(orig_idx, na_window_queues_global)
                window_summary[i] = summary
                weighted_success_rates.append(summary['weighted_success_rate'])
                weighted_delay_grades.append(summary['weighted_delay_grade'])
            phase2_evolution['window_summaries'].append(window_summary)
            phase2_evolution['weighted_success_rates'].append(weighted_success_rates.copy())  # Success-rate handling.
            phase2_evolution['weighted_delay_grades'].append(weighted_delay_grades.copy())  # Delay-related calculation.

    # Delay-related calculation.
    phase2_evolution['transaction_actual_success_rates'] = transaction_actual_success_rates
    phase2_evolution['transaction_actual_delay_grades'] = transaction_actual_delay_grades

    print(f"[DONE] Phase 2 Transaction Simulation Completed!")
    print(f"[INFO] Phase 2 Final State:")
    for i in range(5):
        initial_rep = phase2_evolution['reputations'][0][i]
        final_rep = phase2_evolution['reputations'][-1][i]
        change = final_rep - initial_rep
        print(f"   {phase2_evolution['na_labels'][i]}: Reputation {initial_rep:.0f} → {final_rep:.0f} (Change: {change:+.0f})")

    # Malicious-node handling.
    if attack_type == 'TMA' and malicious_na_indices:
        print(f"\n [TMA] attack effect analysis:")
        for local_idx in malicious_na_indices:
            orig_idx = selected_indices_phase2[local_idx]
            summary = _get_na_window_summary(orig_idx, na_window_queues_global)
            actual_sr = selected_success_count[local_idx] / selected_total_tx[local_idx] if selected_total_tx[local_idx] > 0 else 0.0
            weighted_sr = summary['weighted_success_rate']
            cutoff = tma_malicious_cutoff.get(local_idx, n_transactions // 2)

            print(f"   maliciousNA{local_idx}(original index{orig_idx}):")
            print(f"     malicious transaction count: {cutoff}/{n_transactions}")
            print(f"     actual cumulative success rate: {actual_sr:.3f}")
            print(f"     weighted success rate:     {weighted_sr:.3f}")
            print(f"     disguise effect(weighted-actual): {weighted_sr - actual_sr:+.3f}")

            # Success-rate handling.
            other_wsrs = []
            for j in range(5):
                if j not in malicious_na_indices:
                    oidx = selected_indices_phase2[j]
                    s = _get_na_window_summary(oidx, na_window_queues_global)
                    other_wsrs.append(s['weighted_success_rate'])
            if other_wsrs:
                min_other = min(other_wsrs)
                succeeded = " success" if weighted_sr > min_other else " failed"
                print(f"     minimum weighted success rate among other NAs: {min_other:.3f}")
                print(f"     disguise succeeded(weighted>{min_other:.3f}): {succeeded}")


    # Implementation note.
    print(f"\n Updating original 10 NAs with Phase 2 results...")
    updated_10_na_data = phase1_data.copy()
    for i, orig_idx in enumerate(selected_indices_phase2):
        updated_10_na_data[orig_idx] = current_data[i]
        print(f"   NA{orig_idx}: Updated with Phase 2 results (Reputation: {current_data[i, 0]:.0f})")

    # Selection logic.
    print(f"\n phase 3:selecting 5 NAs from the updated 10 NAs...")

    # Selection logic.
    phase1_final_data = updated_10_na_data.copy()
    normalized_data = normalize_features(phase1_final_data)

    # Model handling.
    phase3_test_case = {
        'raw_data': phase1_final_data,
        'normalized_data': normalized_data
    }

    # Q-value analysis.
    print(f" phase 3computing Q-values from real-time data...")

    # Sliding-window update.
    weighted_data_phase3 = np.zeros((10, 4))
    for na_idx in range(10):
        summary = _get_na_window_summary(na_idx, na_window_queues_global)
        weighted_data_phase3[na_idx, 0] = phase1_final_data[na_idx, 0]  # Reputation update.
        weighted_data_phase3[na_idx, 1] = summary['weighted_success_rate']  # Success-rate handling.
        weighted_data_phase3[na_idx, 2] = summary['weighted_delay_grade']  # Delay-related calculation.
        weighted_data_phase3[na_idx, 3] = phase1_final_data[na_idx, 3]  # Load-balancing hunger update.

    # Model handling.
    normalized_data_phase3 = normalize_features(weighted_data_phase3)
    input_tensor = torch.FloatTensor(normalized_data_phase3).unsqueeze(0).to(device)

    with torch.no_grad():
        q_values = model(input_tensor)
        q_values_np = q_values.cpu().numpy().flatten()

    print(f"   real-time Q-value range: {q_values_np.min():.4f} ~ {q_values_np.max():.4f}")

    # Reputation update.
    reputations = phase1_final_data[:, 0]

    # Reputation update.
    high_rep_indices = np.where(reputations >= 6600)[0]
    low_rep_indices = np.where(reputations < 6600)[0]

    print(f" phase 3reputation distribution before selection: high-reputation NAs(≥6600): {len(high_rep_indices)}, low-reputation NAs(<6600): {len(low_rep_indices)}")

    # Selection logic.
    if len(high_rep_indices) < 3:
        print(f" warning: high-reputation NAsfewer than 3,only{len(high_rep_indices)}")
        sorted_indices = np.argsort(reputations)[::-1]
        high_rep_selected_phase3 = sorted_indices[:3]
    else:
        high_rep_scores = q_values_np[high_rep_indices]
        high_rep_selected_phase3 = high_rep_indices[np.argsort(high_rep_scores)[-3:]]

    if len(low_rep_indices) < 2:
        print(f" warning: low-reputation NAsfewer than 2,only{len(low_rep_indices)}")
        remaining_indices = np.setdiff1d(np.arange(len(reputations)), high_rep_selected_phase3)
        if len(remaining_indices) >= 2:
            remaining_reputations = reputations[remaining_indices]
            sorted_remaining = remaining_indices[np.argsort(remaining_reputations)]
            low_rep_selected_phase3 = sorted_remaining[:2]
        else:
            low_rep_selected_phase3 = remaining_indices
    else:
        low_rep_scores = q_values_np[low_rep_indices]
        low_rep_selected_phase3 = low_rep_indices[np.argsort(low_rep_scores)[-2:]]

    selected_indices_phase3 = np.concatenate([high_rep_selected_phase3, low_rep_selected_phase3])
    selected_data_phase3 = phase1_final_data[selected_indices_phase3]

    # Malicious-node handling.
    # Malicious-node handling.
    malicious_na_indices_phase3 = []

    # Implementation note.
    malicious_na_idx_phase3 = malicious_na_indices_phase3[0] if len(malicious_na_indices_phase3) > 0 else None

    print(f" phase 3selected 5 NAs:")
    for i, orig_idx in enumerate(selected_indices_phase3):
        na_type = "high reputation" if i < 3 else "low reputation"  # Malicious-node handling.
        print(f"   NA{i} (original index{orig_idx}, {na_type}): message={selected_data_phase3[i, 0]:.0f}, Q-value={q_values_np[orig_idx]:.4f}")

    # Transaction handling.
    print(f"\n phase 3:start{n_transactions} transactionsmessage...")
    current_data_phase3 = selected_data_phase3.copy()

    # Success-rate handling.
    selected_total_tx_p3 = np.zeros(5, dtype=int)
    selected_success_count_p3 = np.zeros(5, dtype=int)

    for i, orig_idx in enumerate(selected_indices_phase3):
        if orig_idx in selected_indices_phase2:
            # Implementation note.
            old_idx = np.where(selected_indices_phase2 == orig_idx)[0][0]
            selected_total_tx_p3[i] = selected_total_tx[old_idx]
            selected_success_count_p3[i] = selected_success_count[old_idx]
        else:
            # Randomness and reproducibility settings.
            selected_total_tx_p3[i] = np.random.randint(20, 81)
            selected_success_count_p3[i] = int(current_data_phase3[i, 1] * selected_total_tx_p3[i])
        print(f"   NA{i} (original index{orig_idx}): total_tx={selected_total_tx_p3[i]}, success_count={selected_success_count_p3[i]}")

    # Sliding-window update.
    print("[INFO] phase 3message,all historical window data for NAs will continue to be used")
    for new_idx, orig_idx in enumerate(selected_indices_phase3):
        summary = _get_na_window_summary(orig_idx, na_window_queues_global)
        print(f"   NA{new_idx} (original index{orig_idx}): window queue length={len(na_window_queues_global[orig_idx])}, weighted success rate={summary['weighted_success_rate']:.3f}")

    current_step_count = 100  # Implementation note.

    phase3_evolution = {
        'time_points': [100],  # Implementation note.
        'reputations': [],
        'success_rates': [],
        'delay_grades': [],  # Delay-related calculation.
        'hunger_levels': [],  # Load-balancing hunger update.
        'weighted_success_rates': [],  # Success-rate handling.
        'actual_success_rates': [],  # Success-rate handling.
        'weighted_delay_grades': [],  # Delay-related calculation.
        'na_labels': [],
        'malicious_na_idx': malicious_na_idx_phase3,
        'malicious_na_indices': malicious_na_indices_phase3,  # Malicious-node handling.
        'selected_indices': selected_indices_phase3,
        'na_count': 5,
        'phase': 'transaction_simulation_phase3',
        'window_summaries': []  # Sliding-window update.
    }

    # Generate labels for selected 5 NAs in phase 3
    for i in range(5):
        orig_idx = selected_indices_phase3[i]  # Implementation note.
        if i == malicious_na_idx_phase3:
            phase3_evolution['na_labels'].append(f'CA{orig_idx} (Malicious)')
        else:
            phase3_evolution['na_labels'].append(f'CA{orig_idx}')

    # State handling.
    phase3_evolution['reputations'].append(current_data_phase3[:, 0].copy())
    # Success-rate handling.
    current_success_rates_p3 = np.where(selected_total_tx_p3 > 0,
                                       selected_success_count_p3 / selected_total_tx_p3,
                                       current_data_phase3[:, 1])
    phase3_evolution['success_rates'].append(current_success_rates_p3.copy())
    phase3_evolution['delay_grades'].append(current_data_phase3[:, 2].copy())  # Delay-related calculation.
    phase3_evolution['hunger_levels'].append(current_data_phase3[:, 3].copy())  # Load-balancing hunger update.
    phase3_evolution['actual_success_rates'].append(current_success_rates_p3.copy())  # Success-rate handling.

    # Sliding-window update.
    initial_weighted_success_rates = []
    initial_weighted_delay_grades = []
    for i in range(5):
        orig_idx = selected_indices_phase3[i]  # Implementation note.
        summary = _get_na_window_summary(orig_idx, na_window_queues_global)
        initial_weighted_success_rates.append(summary['weighted_success_rate'])
        initial_weighted_delay_grades.append(summary['weighted_delay_grade'])
        print(f"   NA{i} (original index{orig_idx}): initial weighted success rate={summary['weighted_success_rate']:.3f}, weighteddelay grade={summary['weighted_delay_grade']:.3f}")
    phase3_evolution['weighted_success_rates'].append(initial_weighted_success_rates.copy())
    phase3_evolution['weighted_delay_grades'].append(initial_weighted_delay_grades.copy())

    print(f"[INFO] Phase 3 Initial State:")
    for i in range(5):
        print(f"   {phase3_evolution['na_labels'][i]}: Reputation={current_data_phase3[i, 0]:.0f}, Success Rate={current_data_phase3[i, 1]:.3f}")

    # Transaction handling.
    for transaction in range(1, n_transactions + 1):
        # Transaction handling.
        for na_idx in range(5):
            # Transaction handling.
            # Malicious-node handling.
            if na_idx in malicious_na_indices_phase3:
                # Malicious-node handling.
                success_prob = current_data_phase3[na_idx, 1] * 0.3  # Malicious-node handling.
                delay_increase = np.random.uniform(0.01, 0.05)  # Delay-related calculation.
                if transaction % 10 == 1:  # Transaction handling.
                    print(f" phase 3maliciousNA{na_idx}executes attack,success ratefrom{current_data_phase3[na_idx, 1]:.3f}drops to{success_prob:.3f}")
            else:
                # Implementation note.
                success_prob = current_data_phase3[na_idx, 1]  # Success-rate handling.
                delay_increase = np.random.uniform(-0.02, 0.02)

            # Delay-related calculation.
            if force_fail_on_max_delay and current_data_phase3[na_idx, 2] >= 1.0:
                success = False
                print(f"[DELAY] Phase3 NA{na_idx} delay grade reached{current_data_phase3[na_idx, 2]:.3f},transaction forced to fail")
            else:
                # Success-rate handling.
                success = np.random.random() < success_prob

            # Reputation update.
            computed_reward = calculate_computed_reward(
                current_data_phase3[na_idx, 1],
                current_data_phase3[na_idx, 0],
                current_data_phase3[na_idx, 3]
            )

            # Success-rate handling.
            selected_total_tx_p3[na_idx] += 1
            if success:
                selected_success_count_p3[na_idx] += 1
                reputation_change = computed_reward * 20
                current_data_phase3[na_idx, 0] = min(10000, current_data_phase3[na_idx, 0] + reputation_change)
            else:
                reputation_change = computed_reward * 100
                current_data_phase3[na_idx, 0] = max(3000, current_data_phase3[na_idx, 0] - reputation_change)

            # Success-rate handling.
            # Success-rate handling.

            # Delay-related calculation.
            current_data_phase3[na_idx, 2] = max(0.0, min(1.0, current_data_phase3[na_idx, 2] + delay_increase))

            # Load-balancing hunger update.

            # Load-balancing hunger update.
            transaction_data = {
                'success': success,
                'reputation_before': current_data_phase3[na_idx, 0] - reputation_change if success else current_data_phase3[na_idx, 0] + abs(reputation_change),
                'reputation_after': current_data_phase3[na_idx, 0],
                'delay': current_data_phase3[na_idx, 2],  # Delay-related calculation.
                'hunger': current_data_phase3[na_idx, 3],  # Load-balancing hunger update.
                'step': current_step_count + transaction
            }
            # Sliding-window update.
            orig_idx = selected_indices_phase3[na_idx]
            _update_na_window_queue(orig_idx, transaction_data, na_current_pack_global, current_step_count + transaction)

        # Load-balancing hunger update.
        _update_hunger_for_all_nas(selected_indices_phase3, global_current_step + transaction, updated_10_na_data, 'phase3')
        global_current_step += 1

        # Load-balancing hunger update.
        for i, orig_idx in enumerate(selected_indices_phase3):
            current_data_phase3[i, 3] = updated_10_na_data[orig_idx, 3]

        # Sliding-window update.
        if transaction % window_pack_interval == 0:
            _pack_all_na_windows(na_window_queues_global, na_current_pack_global, current_step_count + transaction)
            print(f"[PACK] Phase 3 - Transaction {transaction}: Window data packed for all NAs (global system)")

        # State handling.
        if transaction % 5 == 0:  # Transaction handling.
            phase3_evolution['time_points'].append(100 + transaction)
            phase3_evolution['reputations'].append(current_data_phase3[:, 0].copy())
            # Success-rate handling.
            current_success_rates_p3 = np.where(selected_total_tx_p3 > 0,
                                               selected_success_count_p3 / selected_total_tx_p3,
                                               current_data_phase3[:, 1])
            phase3_evolution['success_rates'].append(current_success_rates_p3.copy())
            phase3_evolution['delay_grades'].append(current_data_phase3[:, 2].copy())  # Delay-related calculation.
            phase3_evolution['hunger_levels'].append(current_data_phase3[:, 3].copy())  # Load-balancing hunger update.
            phase3_evolution['actual_success_rates'].append(current_success_rates_p3.copy())  # Success-rate handling.

            # Sliding-window update.
            window_summary = {}
            weighted_success_rates = []
            weighted_delay_grades = []
            for i in range(5):
                orig_idx = selected_indices_phase3[i]  # Implementation note.
                summary = _get_na_window_summary(orig_idx, na_window_queues_global)
                window_summary[i] = summary
                weighted_success_rates.append(summary['weighted_success_rate'])
                weighted_delay_grades.append(summary['weighted_delay_grade'])
            phase3_evolution['window_summaries'].append(window_summary)
            phase3_evolution['weighted_success_rates'].append(weighted_success_rates.copy())  # Success-rate handling.
            phase3_evolution['weighted_delay_grades'].append(weighted_delay_grades.copy())  # Delay-related calculation.

    print(f"[DONE] Phase 3 Transaction Simulation Completed!")
    print(f"[INFO] Phase 3 Final State:")
    for i in range(5):
        initial_rep = phase3_evolution['reputations'][0][i]
        final_rep = phase3_evolution['reputations'][-1][i]
        change = final_rep - initial_rep
        print(f"   {phase3_evolution['na_labels'][i]}: Reputation {initial_rep:.0f} → {final_rep:.0f} (Change: {change:+.0f})")

    # Export handling.
    print(f"\n exporting phase 3 parameter file...")

    # Q-value analysis.
    export_na_parameters(
        raw_data=weighted_data_phase3,
        normalized_data=normalized_data_phase3,
        q_values_np=q_values_np,  # Q-value analysis.
        phase_name='phase3_selection',
        attack_type=attack_type,
        na_window_queues=na_window_queues_global
    )

    print(f" phase 3 parameter file exported(based onmessagedata)")

    # Delay-related calculation.
    all_hunger_data = []
    all_delay_grade_data = []

    # Load-balancing hunger update.
    original_phase1_hunger = test_case['raw_data'][:, 3].copy()  # Load-balancing hunger update.
    print(f"[DEBUG] using raw hunger data: {original_phase1_hunger}")

    for na_idx in range(10):
        na_hunger_timeline = []
        na_delay_grade_timeline = []

        # Delay-related calculation.
        na_initial_hunger = original_phase1_hunger[na_idx]  # Load-balancing hunger update.
        if na_idx == 0:  # Implementation note.
            print(f"[DEBUG] NA_{na_idx:02d} initial hunger: {na_initial_hunger:.4f}")
            print(f"[DEBUG] phase1_data[{na_idx}, 3] = {phase1_data[na_idx, 3]:.4f}")
        for t in range(51):
            # Load-balancing hunger update.
            na_hunger_timeline.append(na_initial_hunger)
            # Delay-related calculation.
            na_delay_grade_timeline.append(phase1_data[na_idx, 2])

        # Load-balancing hunger update.
        if na_idx in [10, 15, 16, 18, 19]:  # Implementation note.
            print(f"[DEBUG] NA_{na_idx:02d} Phase1endhunger: {na_initial_hunger:.4f} (should be non-zero)")

        # Validation check.
        if na_idx in selected_indices_phase2:
            # Delay-related calculation.
            selected_idx = np.where(selected_indices_phase2 == na_idx)[0][0]
            for t in range(len(phase2_evolution['time_points'])):
                na_hunger_timeline.append(0.0)  # Load-balancing hunger update.
            for grades in phase2_evolution['delay_grades']:
                na_delay_grade_timeline.append(grades[selected_idx])
            # State handling.
            if na_idx in [10, 15, 16, 18, 19]:
                print(f"[DEBUG] NA_{na_idx:02d} atPhase2selected,hunger reset to 0")
        else:
            # Delay-related calculation.
            phase1_end_hunger = na_initial_hunger  # Load-balancing hunger update.
            for t in range(len(phase2_evolution['time_points'])):
                # Implementation note.
                steps_since_phase1_end = (t + 1) * 5  # Transaction handling.
                # Load-balancing hunger update.
                additional_hunger = np.log(1 + steps_since_phase1_end / 20.0) / np.log(11)
                hunger_value = min(1.0, phase1_end_hunger + additional_hunger * 0.5)  # Implementation note.
                na_hunger_timeline.append(hunger_value)
                # Delay-related calculation.
                na_delay_grade_timeline.append(phase1_data[na_idx, 2])

        # Validation check.
        if na_idx in selected_indices_phase3:
            # Delay-related calculation.
            selected_idx = np.where(selected_indices_phase3 == na_idx)[0][0]
            for t in range(len(phase3_evolution['time_points'])):
                na_hunger_timeline.append(0.0)  # Load-balancing hunger update.
            for grades in phase3_evolution['delay_grades']:
                na_delay_grade_timeline.append(grades[selected_idx])
            # State handling.
            if na_idx in [10, 15, 16, 18, 19]:
                print(f"[DEBUG] NA_{na_idx:02d} atPhase3selected,hunger reset to 0")
        else:
            # Delay-related calculation.
            # Load-balancing hunger update.
            if na_idx in selected_indices_phase2:
                phase2_end_hunger = 0.0  # Implementation note.
            else:
                # Load-balancing hunger update.
                phase1_end_hunger = na_initial_hunger
                phase2_steps = len(phase2_evolution['time_points']) * 5  # Implementation note.
                additional_hunger_phase2 = np.log(1 + phase2_steps / 20.0) / np.log(11)
                phase2_end_hunger = min(1.0, phase1_end_hunger + additional_hunger_phase2 * 0.5)

            for t in range(len(phase3_evolution['time_points'])):
                # Implementation note.
                steps_since_phase2_end = (t + 1) * 5  # Transaction handling.
                # Load-balancing hunger update.
                additional_hunger = np.log(1 + steps_since_phase2_end / 20.0) / np.log(11)
                hunger_value = min(1.0, phase2_end_hunger + additional_hunger * 0.5)  # Implementation note.
                na_hunger_timeline.append(hunger_value)
                # Delay-related calculation.
                na_delay_grade_timeline.append(phase1_data[na_idx, 2])

        all_hunger_data.append(na_hunger_timeline)
        all_delay_grade_data.append(na_delay_grade_timeline)

    # State handling.
    na_states_records = []

    # State handling.
    for na_idx in range(10):
        na_states_records.append({
            'NA_Index': na_idx,
            'Phase': 'Phase1_End',
            'Reputation': phase1_data[na_idx, 0],
            'Success_Rate': phase1_data[na_idx, 1],
            'Delay_Grade': phase1_data[na_idx, 2],
            'Hunger_Level': phase1_data[na_idx, 3],
            'Selected': 'No'
        })

    # State handling.
    for i, na_idx in enumerate(selected_indices_phase2):
        na_states_records.append({
            'NA_Index': na_idx,
            'Phase': 'Phase2_Start',
            'Reputation': phase2_evolution['reputations'][0][i],
            'Success_Rate': phase2_evolution['success_rates'][0][i],
            'Delay_Grade': phase2_evolution['weighted_delay_grades'][0][i],
            'Hunger_Level': phase2_evolution['hunger_levels'][0][i],
            'Selected': 'Yes'
        })

    # State handling.
    for i, na_idx in enumerate(selected_indices_phase2):
        na_states_records.append({
            'NA_Index': na_idx,
            'Phase': 'Phase2_End',
            'Reputation': phase2_evolution['reputations'][-1][i],
            'Success_Rate': phase2_evolution['success_rates'][-1][i],
            'Delay_Grade': phase2_evolution['weighted_delay_grades'][-1][i],
            'Hunger_Level': phase2_evolution['hunger_levels'][-1][i],
            'Selected': 'Yes'
        })

    # State handling.
    for i, na_idx in enumerate(selected_indices_phase3):
        na_states_records.append({
            'NA_Index': na_idx,
            'Phase': 'Phase3_Start',
            'Reputation': phase3_evolution['reputations'][0][i],
            'Success_Rate': phase3_evolution['success_rates'][0][i],
            'Delay_Grade': phase3_evolution['weighted_delay_grades'][0][i],
            'Hunger_Level': phase3_evolution['hunger_levels'][0][i],
            'Selected': 'Yes'
        })

    # State handling.
    for i, na_idx in enumerate(selected_indices_phase3):
        na_states_records.append({
            'NA_Index': na_idx,
            'Phase': 'Phase3_End',
            'Reputation': phase3_evolution['reputations'][-1][i],
            'Success_Rate': phase3_evolution['success_rates'][-1][i],
            'Delay_Grade': phase3_evolution['weighted_delay_grades'][-1][i],
            'Hunger_Level': phase3_evolution['hunger_levels'][-1][i],
            'Selected': 'Yes'
        })

    # Load-balancing hunger update.
    all_selected = np.unique(np.concatenate([selected_indices_phase2, selected_indices_phase3]))
    unselected_nas = [i for i in range(10) if i not in all_selected]

    for na_idx in unselected_nas:
        # State handling.
        phase2_start_hunger = min(1.0, np.log(1 + 50/20.0) / np.log(11))
        na_states_records.append({
            'NA_Index': na_idx,
            'Phase': 'Phase2_Start',
            'Reputation': phase1_data[na_idx, 0],
            'Success_Rate': phase1_data[na_idx, 1],
            'Delay_Grade': phase1_data[na_idx, 2],
            'Hunger_Level': phase2_start_hunger,
            'Selected': 'No'
        })

        # State handling.
        phase2_end_hunger = min(1.0, np.log(1 + 100/20.0) / np.log(11))
        na_states_records.append({
            'NA_Index': na_idx,
            'Phase': 'Phase2_End',
            'Reputation': phase1_data[na_idx, 0],
            'Success_Rate': phase1_data[na_idx, 1],
            'Delay_Grade': phase1_data[na_idx, 2],
            'Hunger_Level': phase2_end_hunger,
            'Selected': 'No'
        })

        # Implementation note.
        if na_idx not in selected_indices_phase3:
            # State handling.
            na_states_records.append({
                'NA_Index': na_idx,
                'Phase': 'Phase3_Start',
                'Reputation': phase1_data[na_idx, 0],
                'Success_Rate': phase1_data[na_idx, 1],
                'Delay_Grade': phase1_data[na_idx, 2],
                'Hunger_Level': phase2_end_hunger,
                'Selected': 'No'
            })

            # State handling.
            phase3_end_hunger = min(1.0, np.log(1 + 150/20.0) / np.log(11))
            na_states_records.append({
                'NA_Index': na_idx,
                'Phase': 'Phase3_End',
                'Reputation': phase1_data[na_idx, 0],
                'Success_Rate': phase1_data[na_idx, 1],
                'Delay_Grade': phase1_data[na_idx, 2],
                'Hunger_Level': phase3_end_hunger,
                'Selected': 'No'
            })

    # CSV export removed
    states_df = pd.DataFrame(na_states_records)
    states_csv_path = f'{attack_type}_na_states_by_phase.csv'
    # states_df.to_csv(states_csv_path, index=False)
    # Export handling.
    print(f"[INFO] recorded{len(na_states_records)}status records,containschanges for all 10 NAs across phases")

    # Success-rate handling.
    all_weighted_success_rates = []

    for na_idx in range(10):
        na_weighted_success_timeline = []

        # Success-rate handling.
        for rates in phase1_evolution['weighted_success_rates']:
            na_weighted_success_timeline.append(rates[na_idx])

        # Validation check.
        if na_idx in selected_indices_phase2:
            # Success-rate handling.
            selected_idx = np.where(selected_indices_phase2 == na_idx)[0][0]
            for rates in phase2_evolution['weighted_success_rates'][1:]:  # Implementation note.
                na_weighted_success_timeline.append(rates[selected_idx])
        else:
            # Sliding-window update.
            for t in range(1, len(phase2_evolution['time_points'])):  # Implementation note.
                summary = _get_na_window_summary(na_idx, na_window_queues_global)
                na_weighted_success_timeline.append(summary['weighted_success_rate'])

        # Validation check.
        if na_idx in selected_indices_phase3:
            # Success-rate handling.
            selected_idx = np.where(selected_indices_phase3 == na_idx)[0][0]
            for rates in phase3_evolution['weighted_success_rates'][1:]:  # Implementation note.
                na_weighted_success_timeline.append(rates[selected_idx])
        else:
            # Sliding-window update.
            for t in range(1, len(phase3_evolution['time_points'])):  # Implementation note.
                summary = _get_na_window_summary(na_idx, na_window_queues_global)
                na_weighted_success_timeline.append(summary['weighted_success_rate'])

        all_weighted_success_rates.append(na_weighted_success_timeline)

    # Implementation note.
    evolution_data = {
        'phase1': phase1_evolution,
        'phase2': phase2_evolution,
        'phase3': phase3_evolution,
        'phase_separator_1': 50,  # Implementation note.
        'phase_separator_2': 100,  # Implementation note.
        'attack_type': attack_type,
        'attack_mode': attack_mode,
        'all_hunger_data': all_hunger_data,
        'all_delay_grade_data': all_delay_grade_data,  # Delay-related calculation.
        'all_weighted_success_rates': all_weighted_success_rates,  # Success-rate handling.
        'na_states_records': na_states_records  # State handling.
    }

    return evolution_data

def export_phase1_reputation_data_to_csv(evolution_data, save_path=None):
    """
    Export handling.

    Args:
        Implementation note.
        Implementation note.

    Returns:
        Implementation note.
    """
    if 'phase1' not in evolution_data:
        print("wrong:evolution_data has no phase1 data")
        return None

    phase1_data = evolution_data['phase1']

    if save_path is None:
        timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
        save_path = f'phase1_reputation_evolution_{timestamp}.csv'

    # Implementation note.
    time_points = phase1_data['time_points']
    reputations = phase1_data['reputations']
    na_count = phase1_data['na_count']

    # Implementation note.
    data_dict = {'time_step': time_points}

    # Reputation update.
    for na_idx in range(na_count):
        reputation_values = [reputations[t][na_idx] for t in range(len(time_points))]
        data_dict[f'NA{na_idx}_reputation'] = reputation_values

    df = pd.DataFrame(data_dict)

    # Export handling.
    df.to_csv(save_path, index=False, encoding='utf-8')

    print(f"phase 1NA reputation-change data exported to: {save_path}")
    print(f"data contains {na_count} NAat {len(time_points)} time steps of reputation changes")

    # Implementation note.
    print("\n=== phase 1message ===")
    for na_idx in range(na_count):
        col_name = f'NA{na_idx}_reputation'
        initial_rep = df[col_name].iloc[0]
        final_rep = df[col_name].iloc[-1]
        change = final_rep - initial_rep
        print(f"NA{na_idx}: message={initial_rep:.1f}, final={final_rep:.1f}, message={change:+.1f}")

    return save_path

def export_hunger_data_to_csv(evolution_data, save_path=None):
    """
    Load-balancing hunger update.

    Args:
        Load-balancing hunger update.
        save_path: savepath,use the default path when None

    Returns:
        Implementation note.
    """
    if save_path is None:
        save_path = f"{evolution_data['attack_type']}_hunger_evolution.csv"

    # Load-balancing hunger update.
    all_hunger_data = evolution_data['all_hunger_data']

    # Implementation note.
    phase1_time = list(range(0, 51))  # Phase 1: 0-50
    phase2_time = list(range(51, 101))  # Phase 2: 51-100
    phase3_time = list(range(101, 151))  # Phase 3: 101-150
    all_time_points = phase1_time + phase2_time + phase3_time

    # Export handling.
    csv_data = []

    # Implementation note.
    for t_idx, time_point in enumerate(all_time_points):
        row = {'Time_Point': time_point}

        # Implementation note.
        if time_point <= 50:
            phase = 'Phase1'
        elif time_point <= 100:
            phase = 'Phase2'
        else:
            phase = 'Phase3'

        row['Phase'] = phase

        # Load-balancing hunger update.
        for na_idx in range(20):
            if t_idx < len(all_hunger_data[na_idx]):
                hunger_value = all_hunger_data[na_idx][t_idx]
            else:
                # Implementation note.
                hunger_value = all_hunger_data[na_idx][-1] if all_hunger_data[na_idx] else 0.0

            row[f'NA_{na_idx:02d}_Hunger'] = hunger_value

        csv_data.append(row)

    # Implementation note.
    df = pd.DataFrame(csv_data)
    df.to_csv(save_path, index=False)

    print(f"[EXPORT] hungerdatamessageexportmessage: {save_path}")
    print(f"[INFO] exportmessage{len(csv_data)}messagedata,containsmessage20NAhunger change")
    print(f"[INFO] datarange: message {all_time_points[0]} message {all_time_points[-1]}")

    # Implementation note.
    print(f"\n[STATS] hungerdatamessage:")
    for na_idx in range(20):
        hunger_values = [row[f'NA_{na_idx:02d}_Hunger'] for row in csv_data]
        min_hunger = min(hunger_values)
        max_hunger = max(hunger_values)
        avg_hunger = sum(hunger_values) / len(hunger_values)
        print(f"   NA_{na_idx:02d}: message={min_hunger:.3f}, message={max_hunger:.3f}, message={avg_hunger:.3f}")

    return save_path

def select_nas_for_simulation(test_case, prediction):
    """
    Reputation update.

    Args:
        Implementation note.
        Implementation note.

    Returns:
        Selection logic.
        Selection logic.
        Malicious-node handling.
    """
    raw_data = test_case['raw_data']
    reputations = raw_data[:, 0]

    # Malicious-node handling.
    is_attack_scenario = 'attack_type' in test_case and test_case['attack_type'] != 'normal'

    # Malicious-node handling.
    attack_node_indices = test_case.get('attack_node_indices', [])
    if is_attack_scenario and len(attack_node_indices) > 0:
        if test_case['attack_type'] == 'ME' and len(attack_node_indices) == 2:
            # Malicious-node handling.
            print(f" MEattackscenariomessage,maliciousmessage: {attack_node_indices}")

            # Malicious-node handling.
            available_indices = np.arange(len(reputations))
            available_indices = np.setdiff1d(available_indices, attack_node_indices)
            available_reputations = reputations[available_indices]
            sorted_available = available_indices[np.argsort(available_reputations)[::-1]]

            # Reputation update.
            high_rep_pool = sorted_available[:max(2, len(sorted_available)//2)]
            high_rep_selected = np.random.choice(high_rep_pool, size=min(2, len(high_rep_pool)), replace=False)

            low_rep_pool = sorted_available[-max(1, len(sorted_available)//3):]
            low_rep_selected = np.random.choice(low_rep_pool, size=min(1, len(low_rep_pool)), replace=False)

            # Malicious-node handling.
            selected_indices = np.concatenate([high_rep_selected, low_rep_selected, attack_node_indices])
            malicious_na_idx = [3, 4]  # Malicious-node handling.

            print(f" selected 5 NAs (MEattackscenario):")
            print(f"   high-reputation NAs: {high_rep_selected} (message: {reputations[high_rep_selected]})")
            print(f"   low-reputation NAs: {low_rep_selected} (message: {reputations[low_rep_selected]})")
            print(f"   maliciousNA: {attack_node_indices} (message: {reputations[attack_node_indices]}) - MEattack")

        else:
            # Malicious-node handling.
            attack_node_idx = attack_node_indices[0]
            print(f" attackscenariomessage,maliciousmessage: {attack_node_idx}")

            # Malicious-node handling.
            available_indices = np.arange(len(reputations))
            available_indices = available_indices[available_indices != attack_node_idx]
            available_reputations = reputations[available_indices]
            sorted_available = available_indices[np.argsort(available_reputations)[::-1]]

            # Reputation update.
            high_rep_pool = sorted_available[:max(2, len(sorted_available)//3)]
            high_rep_selected = np.random.choice(high_rep_pool, size=min(2, len(high_rep_pool)), replace=False)

            low_rep_pool = sorted_available[-max(2, len(sorted_available)//3):]
            low_rep_selected = np.random.choice(low_rep_pool, size=min(2, len(low_rep_pool)), replace=False)

            # Malicious-node handling.
            selected_indices = np.concatenate([high_rep_selected, low_rep_selected, [attack_node_idx]])
            malicious_na_idx = 4  # Malicious-node handling.

            print(f" selected 5 NAs (attackscenario):")
            print(f"   high-reputation NAs: {high_rep_selected} (message: {reputations[high_rep_selected]})")
            print(f"   low-reputation NAs: {low_rep_selected} (message: {reputations[low_rep_selected]})")
            print(f"   maliciousNA: {attack_node_idx} (message: {reputations[attack_node_idx]:.0f}) - {test_case['attack_type']}attack")

    else:
        # Reputation update.
        # Reputation update.
        high_rep_indices = np.where(reputations >= 6600)[0]
        low_rep_indices = np.where(reputations < 6600)[0]

        print(f" message: high-reputation NAs(≥6600): {len(high_rep_indices)}, low-reputation NAs(<6600): {len(low_rep_indices)}")

        # Selection logic.
        if len(high_rep_indices) < 3:
            print(f" warning: high-reputation NAsfewer than 3,only{len(high_rep_indices)}")
            # Reputation update.
            sorted_indices = np.argsort(reputations)[::-1]
            high_rep_selected = sorted_indices[:3]
        else:
            # Randomness and reproducibility settings.
            high_rep_selected = np.random.choice(high_rep_indices, size=3, replace=False)

        if len(low_rep_indices) < 2:
            print(f" warning: low-reputation NAsfewer than 2,only{len(low_rep_indices)}")
            # Reputation update.
            remaining_indices = np.setdiff1d(np.arange(len(reputations)), high_rep_selected)
            if len(remaining_indices) >= 2:
                remaining_reputations = reputations[remaining_indices]
                sorted_remaining = remaining_indices[np.argsort(remaining_reputations)]
                low_rep_selected = sorted_remaining[:2]
            else:
                low_rep_selected = remaining_indices
        else:
            # Randomness and reproducibility settings.
            low_rep_selected = np.random.choice(low_rep_indices, size=2, replace=False)

        # Selection logic.
        selected_indices = np.concatenate([high_rep_selected, low_rep_selected])

        # Randomness and reproducibility settings.
        if len(low_rep_selected) > 0:
            malicious_na_idx = np.random.choice(range(3, 3 + len(low_rep_selected)))  # Reputation update.
        else:
            malicious_na_idx = np.random.choice(range(len(selected_indices)))  # Randomness and reproducibility settings.

        print(f" selected 5 NAs (normalscenario):")
        print(f"   high-reputation NAs: {high_rep_selected} (message: {reputations[high_rep_selected]})")
        print(f"   low-reputation NAs: {low_rep_selected} (message: {reputations[low_rep_selected]})")
        print(f"   messagemaliciousNA: messageinmessageinmessage{malicious_na_idx} (original index: {selected_indices[malicious_na_idx]})")

        # Selection logic.
        high_count = np.sum(reputations[selected_indices] >= 6600)
        low_count = np.sum(reputations[selected_indices] < 6600)
        print(f" messageresult: high-reputation NAs({high_count}), low-reputation NAs({low_count})")

    selected_data = raw_data[selected_indices]
    return selected_data, selected_indices, malicious_na_idx

def main():
    """
    Main function - Demonstrate how to test custom datasets with trained model
    """
    print(" Testing Custom Dataset with Trained DQN Model")
    print("="*60)

    # Set device
    device, device_note = get_runtime_device(preferred_gpu_index=1)
    print(f" Using device: {device}")
    if device_note:
        print(device_note)

    try:
        print("\n" + "="*40)
        print(" Attack Scenario Testing")
        print("="*40)
        print("1. Malicious With Everyone (ME) - Malicious nodes continuously provide harmful services")
        print("2. On-Off Attack (OOA) - Nodes periodically switch between honest/malicious behavior")
        print("3. Opportunistic Service Attack (OSA) - Nodes provide high-quality service only when reputation drops")
        print("4. All attack scenarios comparison test")
        print("5. Temporal Manipulation Attack (TMA) - Nodes exploit sliding window by acting maliciously early, then honestly later")

        attack_choice = input("\nPlease select attack scenario (1-5): ").strip()

        selector_dir = SELECTOR_FULL
        if attack_choice == '5':
            custom_model_dir = input(
                "\nPlease enter the selector variant for TMA "
                "(e.g., selector_full, selector_normal, selector_ablation_no_hunger; "
                "legacy aliases such as models_normal still work) or press enter for default (selector_full): "
            ).strip()
            if custom_model_dir:
                selector_dir = resolve_selector_dir(custom_model_dir)

        # Model file paths
        model_path = str(selector_policy_path(selector_dir))
        model_info_path = str(selector_info_path(selector_dir))
        model_dir_name = selector_dir.name

        # 1. Load trained model
        model, model_info = load_trained_model(model_path, model_info_path, device)

        if attack_choice in ['1', '2', '3', '5']:
            attack_types_map = {'1': 'ME', '2': 'OOA', '3': 'OSA', '5': 'TMA'}
            attack_type = attack_types_map[attack_choice]
            file_prefix = f"TMA_{model_dir_name}" if attack_type == 'TMA' else attack_type

            n_na = 10  # Implementation note.

            print(f"\n[GEN] Generating {attack_type} attack scenario data...")
            test_case = create_attack_scenario_dataset([attack_type], n_na)[0]
            test_cases = [test_case]

            # Use model for prediction
            print("\n[PREDICT] Starting prediction...")
            predictions = []
            for i, test_case in enumerate(test_cases):
                prediction = predict_with_model(model, test_case, device,
                                               export_params=False,
                                               phase_name='initial_prediction',
                                               attack_type=test_case['attack_type'])
                predictions.append(prediction)

                print(f"[DONE] {test_case['attack_type']} scenario: NA count={test_case['n_na']}, Best choice=NA_{prediction['best_na_idx']}, Q-value={prediction['best_q_value']:.4f}")

            # Analyze prediction results
            analyze_predictions(test_cases, predictions)
            analyze_attack_resistance(test_cases, predictions)

            # Visualization removed

            # Transaction handling.
            if test_cases:
                print("\n" + "="*40)
                print(" Select Transaction Attack Mode")
                print("="*40)
                print("1. behavior (existing)")
                print("2. delay_only (only delay manipulation)")
                mode_choice = input("\nPlease select mode (1-2): ").strip()
                attack_mode = 'delay_only' if mode_choice == '2' else 'behavior'
                force_fail_on_max_delay = (attack_mode == 'behavior')

                base_dir = project_path("Malicious behavior experiment")
                output_dir = os.path.join(
                    base_dir,
                    "experiment_code_data_delay_only" if attack_mode == 'delay_only' else "experiment_code_data",
                )
                os.makedirs(output_dir, exist_ok=True)

                print("\n Starting 5 NA transaction simulation (3 high reputation + 2 low reputation, including 1 malicious NA)")
                test_case = test_cases[0]
                prediction = predictions[0]

                # Select 5 NAs for simulation
                selected_data, selected_indices, malicious_na_idx = select_nas_for_simulation(test_case, prediction)

                # Transaction handling.
                n_transactions = 50

                # Malicious-node handling.
                if attack_type == 'TMA':
                    stain_variants = [
                        (True, "with_stain", "with historical stain memory"),
                        (False, "without_stain", "without historical stain memory"),
                    ]
                else:
                    stain_variants = [(True, "", "")]

                for enable_stain, variant_suffix, variant_desc in stain_variants:
                    if variant_desc:
                        print(f"\n{'='*60}")
                        print(f" runTMAexperiment -- {variant_desc}")
                        print(f"{'='*60}")

                    # Randomness and reproducibility settings.
                    set_all_seeds(42)

                    # Start transaction simulation
                    print(f"\n[SIM] Starting simulation of {n_transactions} transactions...")
                    evolution_data = simulate_transaction_evolution(
                        model,
                        test_case,
                        device,
                        n_transactions,
                        test_case['attack_type'],
                        attack_mode=attack_mode,
                        me_delay_step=0.02,
                        low_delay_range=(0.0, 0.3),
                        high_delay_range=(0.7, 1.0),
                        osa_cycle_length=20,
                        force_fail_on_max_delay=force_fail_on_max_delay,
                        enable_stain_memory=enable_stain,
                    )

                    # Implementation note.
                    if variant_suffix:
                        current_prefix = f"{file_prefix}_{variant_suffix}"
                    else:
                        current_prefix = file_prefix

                    # Export phase 1 reputation data
                    print(f"\n[EXPORT] Exporting phase 1 reputation evolution data ({variant_desc or 'default'})...")
                    export_phase1_reputation_data_to_csv(evolution_data, os.path.join(output_dir, f"{current_prefix}_phase1_reputation_evolution.csv"))

                    # Save full evolution data for visualization
                    if attack_mode == 'delay_only':
                        pickle_path = os.path.join(output_dir, f"{current_prefix}_evolution_data.pkl")
                    else:
                        pickle_path = os.path.join(base_dir, f"{current_prefix}_evolution_data.pkl")
                    with open(pickle_path, 'wb') as f:
                        pickle.dump(evolution_data, f)
                    print(f"[EXPORT] Full evolution data saved to {pickle_path}")

                    # Visualization handling.
                    vis_save_path = os.path.join(base_dir if attack_mode != 'delay_only' else output_dir, f"{current_prefix}_visualize_results.png")
                    print(f"[VIS] Generating visualization for {variant_desc or attack_type}...")
                    visualize_transaction_evolution(evolution_data, vis_save_path)
                    print(f"[VIS] Visualization saved: {vis_save_path}")

        elif attack_choice == '4':
            # All attack scenarios comparison
            n_na = 20  # Implementation note.

            print(f"\n[GEN] Generating all attack scenario data ({n_na} NAs per scenario)...")

            attack_types = ['normal', 'ME', 'OOA', 'OSA']
            test_cases = create_attack_scenario_dataset(attack_types, n_na)

            # Use model for prediction
            print("\n[PREDICT] Starting prediction...")
            predictions = []
            for i, test_case in enumerate(test_cases):
                prediction = predict_with_model(model, test_case, device)
                predictions.append(prediction)

                print(f"[DONE] {test_case['attack_type']} scenario: NA count={test_case['n_na']}, Best choice=NA_{prediction['best_na_idx']}, Q-value={prediction['best_q_value']:.4f}")

            # Analyze prediction results
            analyze_predictions(test_cases, predictions)
            analyze_attack_resistance(test_cases, predictions)

            # Visualization removed

            # Transaction handling.
            print("\n" + "="*40)
            print(" Select Transaction Attack Mode")
            print("="*40)
            print("1. behavior (existing)")
            print("2. delay_only (only delay manipulation)")
            mode_choice = input("\nPlease select mode (1-2): ").strip()
            attack_mode = 'delay_only' if mode_choice == '2' else 'behavior'
            force_fail_on_max_delay = (attack_mode == 'behavior')

            base_dir = project_path("Malicious behavior experiment")
            output_dir = os.path.join(
                base_dir,
                "experiment_code_data_delay_only" if attack_mode == 'delay_only' else "experiment_code_data",
            )
            os.makedirs(output_dir, exist_ok=True)

            print("\n Starting 5 NA transaction simulation for all scenarios...")
            for i, test_case in enumerate(test_cases):
                attack_type = test_case['attack_type']
                prediction = predictions[i]

                print(f"\n Starting 5 NA transaction simulation for {attack_type} scenario")

                # Select 5 NAs for simulation
                selected_data, selected_indices, malicious_na_idx = select_nas_for_simulation(test_case, prediction)

                # Transaction handling.
                n_transactions = 100

                # Start transaction simulation
                print(f"[SIM] Starting simulation of {n_transactions} transactions...")
                evolution_data = simulate_transaction_evolution(
                    model,
                    test_case,
                    device,
                    n_transactions,
                    attack_type,
                    attack_mode=attack_mode,
                    me_delay_step=0.02,
                    low_delay_range=(0.0, 0.3),
                    high_delay_range=(0.7, 1.0),
                    osa_cycle_length=20,
                    force_fail_on_max_delay=force_fail_on_max_delay,
                )

                # Export phase 1 reputation data
                print(f"[EXPORT] Exporting phase 1 reputation evolution data for {attack_type}...")
                export_phase1_reputation_data_to_csv(evolution_data, os.path.join(output_dir, f"{attack_type}_phase1_reputation_evolution.csv"))

                # Save full evolution data for visualization
                if attack_mode == 'delay_only':
                    pickle_path = os.path.join(output_dir, f"{attack_type}_evolution_data.pkl")
                else:
                    pickle_path = os.path.join(base_dir, f"{attack_type}_evolution_data.pkl")
                with open(pickle_path, 'wb') as f:
                    pickle.dump(evolution_data, f)
                print(f"[EXPORT] Full evolution data saved to {pickle_path}")

                # CSV export removed
                # print(f"[EXPORT] Exporting hunger evolution data for {attack_type}...")
                # export_hunger_data_to_csv(evolution_data, f"{attack_type}_hunger_evolution.csv")

        else:
            print("[ERROR] Invalid selection")

        print("\n[DONE] Testing completed!")

    except Exception as e:
        print(f"[ERROR] Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
