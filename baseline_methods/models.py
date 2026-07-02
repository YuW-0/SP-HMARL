"""
Model Interface for Baseline NA Selection Environment

This module provides interfaces for different NA selection models to work with
the baseline environment. It includes abstract base classes for selection strategies
and concrete implementations of various baseline algorithms.

Key Features:
- Abstract base class for selection strategies
- Concrete baseline algorithm implementations
- Integration with environment.py
- Performance evaluation and comparison utilities
"""

import numpy as np
import random
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from environment import NAEnvironment, NAConfig, create_baseline_environment
from parameter import GlobalConfig, get_standard_config
import time
import json
import torch
import torch.nn as nn
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_paths import (
    SELECTOR_FULL,
    SELECTOR_NORMAL,
    SCHEDULER_FULL,
    selector_policy_path,
    scheduler_policy_path,
)


class NASelectionStrategy(ABC):
    """
    Selection logic.

    Selection logic.
    """

    def __init__(self, name: str):
        self.name = name
        # Implementation note.
        self.use_stain_memory = False

    @abstractmethod
    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        """
        Selection logic.

        Args:
            Load-balancing hunger update.
            Implementation note.

        Returns:
            Selection logic.
        """
        pass

    def evaluate(self, env: NAEnvironment, n_steps: int = 100) -> Dict[str, Any]:
        """
        Implementation note.

        Args:
            Implementation note.
            Implementation note.

        Returns:
            Implementation note.
        """
        start_time = time.time()

        # Implementation note.
        env.current_strategy = self

        state = env.reset()

        total_reward = 0.0
        success_rates = []
        latencies = []
        step_rewards = []

        for step in range(n_steps):
            # selectionNA
            selected_nas = self.select(state, env)

            # Implementation note.
            state, reward, done, info = env.step(selected_nas)

            # Implementation note.
            total_reward += reward
            success_rates.append(info['success_rate'])
            latencies.append(info['avg_latency'])
            step_rewards.append(reward)

            if done:
                break

        # Implementation note.
        env.current_strategy = None

        evaluation_time = time.time() - start_time

        return {
            'strategy_name': self.name,
            'total_reward': total_reward,
            'avg_reward_per_step': total_reward / (step + 1),
            'avg_success_rate': np.mean(success_rates),
            'avg_latency': np.mean(latencies),
            'success_rate_std': np.std(success_rates),
            'latency_std': np.std(latencies),
            'reward_std': np.std(step_rewards),
            'steps_completed': step + 1,
            'evaluation_time': evaluation_time,
            'malicious_nas_selected': len([s for step_info in [info]
                                         for s in step_info.get('malicious_selected', [])])
        }


class QNetwork(nn.Module):
    # Q-value analysis.

    def __init__(self, n_features, n_na):
        super().__init__()
        # NA feature encoder - map each NA feature vector to a fixed dimension
        self.na_encoder = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.2),
            nn.Linear(32, 16)  # encode each NA as 16 dimensions
        )

        # Q-value predictor - evaluate each NA independently
        self.q_predictor = nn.Sequential(
            nn.Linear(16, 32),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.LeakyReLU(0.01),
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


class DDQNModelStrategy(NASelectionStrategy):
    # Model handling.

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None,
                 execution_cycles: Optional[int] = None, config: Optional[GlobalConfig] = None):
        super().__init__("DRL-DPKI")

        # Device and GPU configuration.
        if device is None:
            if torch.cuda.is_available() and torch.cuda.device_count() > 1:
                self.device = torch.device('cuda:1')
            else:
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        # Model handling.
        if model_path is None:
            model_path = str(selector_policy_path(SELECTOR_NORMAL))

        self.model_path = model_path
        self.model = None
        self.model_info = None

        # Implementation note.
        if config is None:
            config = get_standard_config()

        # Implementation note.
        self.window_fill_times = []  # Sliding-window update.
        self.decision_times = []  # Implementation note.
        self.total_window_fill_time = 0.0  # Sliding-window update.
        self.total_decision_time = 0.0  # Implementation note.
        self.decision_count = 0  # Implementation note.
        self.last_decision_state = None  # State handling.

        # loadmodel
        self._load_model()

    def _load_model(self, allow_fallback: bool = True):
        # Model handling.
        try:
            info_path = Path(self.model_path).parent / 'model_info.pth'
            if info_path.exists():
                self.model_info = torch.load(info_path, map_location='cpu')
                print(f" Model information: training{self.model_info['n_episodes']}episodes, "
                      f"Final reward: {self.model_info['final_reward']:.1f}")

            n_features = self.model_info.get('n_features', 4) if self.model_info else 4
            n_na = self.model_info.get('n_na', 20) if self.model_info else 20

            self.model = QNetwork(n_features=n_features, n_na=n_na)

            state_dict = torch.load(self.model_path, map_location='cpu')
            self.model.load_state_dict(state_dict)

            self.model.eval()
            self.model.to(self.device)

            print(f" DRL-DPKI model loaded successfully: {self.model_path}")
            print(f"   Device: {self.device}")
            print(f"   Network architecture: {n_features}features -> {n_na}NAQ-value")

        except RuntimeError as exc:
            error_message = str(exc).lower()
            if allow_fallback and ('cuda out of memory' in error_message or 'cuda error' in error_message):
                print(f"Warning: GPU load failed,DRL-DPKI trying CPU fallback: {exc}")
                self.device = torch.device('cpu')
                self.model = None
                self._load_model(allow_fallback=False)
                return
            print(f" model load failed: {exc}")
            print(f"   model path: {self.model_path}")
            raise
        except Exception as exc:  # pylint: disable=broad-except
            print(f" model load failed: {exc}")
            print(f"   model path: {self.model_path}")
            raise

    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        # Sliding-window update.
        if self.model is None:
            raise RuntimeError("model was not loaded correctly")

        # Sliding-window update.
        window_start_time = time.time()
        print(" Force sliding-window update to keep data synchronized")
        env._pack_all_na_windows()  # Sliding-window update.
        window_fill_time = time.time() - window_start_time

        # Sliding-window update.
        self.window_fill_times.append(window_fill_time)
        self.total_window_fill_time += window_fill_time

        # State handling.
        updated_state = env.get_state()
        self.last_decision_state = np.array(updated_state, copy=True)
        self.selected_nas = self._make_decision_with_current_state(updated_state, env)

        return self.selected_nas

    def _make_decision_with_current_state(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        # State handling.
        decision_start_time = time.time()

        try:
            # Implementation note.
            if len(state.shape) == 1:
                n_na = env.config.n_na
                n_features = len(state) // n_na
                state = state.reshape(n_na, n_features)

            # Implementation note.
            normalized_state = self._normalize_features(state)

            # Implementation note.
            state_tensor = torch.FloatTensor(normalized_state).unsqueeze(0).to(self.device)

            # Q-value analysis.
            with torch.no_grad():
                q_values = self.model(state_tensor)
                q_values = q_values.squeeze(0)

            # Model handling.
            n_na_env = env.config.n_na
            n_na_model = q_values.shape[0]

            if n_na_model > n_na_env:
                q_values = q_values[:n_na_env]
            elif n_na_model < n_na_env:
                avg_q = q_values.mean()
                padding = torch.full((n_na_env - n_na_model,), avg_q, device=q_values.device)
                q_values = torch.cat([q_values, padding])

            # Reputation update.
            selected_nas = self._select_by_reputation_groups(normalized_state, q_values, env)

            # Implementation note.
            decision_time = time.time() - decision_start_time
            self.decision_times.append(decision_time)
            self.total_decision_time += decision_time
            self.decision_count += 1

            return selected_nas

        except Exception as e:
            print(f" DDQNmodel selection failed: {e}")
            # Implementation note.
            decision_time = time.time() - decision_start_time
            self.decision_times.append(decision_time)
            self.total_decision_time += decision_time
            self.decision_count += 1

            return np.random.choice(env.config.n_na, env.config.selected_na_count, replace=False).tolist()





    def _normalize_features(self, state: np.ndarray) -> np.ndarray:
        """
        Training-loop detail.

        Args:
            State handling.
                  Delay-related calculation.

        Returns:
            State handling.
        """
        normalized_state = state.copy()

        # Delay-related calculation.
        # Training-loop detail.

        # Delay-related calculation.
        # Delay-related calculation.

        # Training-loop detail.
        env_normalized_reputation = state[:, 2]  # Implementation note.
        # Implementation note.
        normalized_state[:, 0] = env_normalized_reputation

        # Success-rate handling.
        normalized_state[:, 1] = state[:, 0]  # weighted_success_rate

        # Delay-related calculation.
        normalized_state[:, 2] = state[:, 1]  # weighted_delay_level

        # Load-balancing hunger update.
        normalized_state[:, 3] = state[:, 3]  # hunger

        return normalized_state

    def _select_by_reputation_groups(self, normalized_state: np.ndarray, q_values: torch.Tensor, env) -> List[int]:
        """
        Reputation update.

        Args:
            State handling.
            Q-value analysis.
            Implementation note.

        Returns:
            Selection logic.
        """
        # Reputation update.
        reputation_threshold = 0.514

        # Reputation update.
        reputations = normalized_state[:, 0]

        # Q-value analysis.
        safe_candidate_indices = getattr(self, 'tm_safe_candidate_indices', None)
        safe_candidate_set = None
        if safe_candidate_indices is not None:
            safe_candidate_set = set()
            for idx in safe_candidate_indices:
                idx_int = int(idx)
                if 0 <= idx_int < len(q_values):
                    safe_candidate_set.add(idx_int)
            if not safe_candidate_set:
                print("   TMsafe candidate set is empty after filtering,messageselection(fallback is controlled by the upper-level K)")
                return []

        # Reputation update.
        high_rep_mask = reputations >= reputation_threshold
        low_rep_mask = reputations < reputation_threshold

        high_rep_indices = np.where(high_rep_mask)[0]
        low_rep_indices = np.where(low_rep_mask)[0]

        if safe_candidate_set is not None:
            high_rep_indices = np.array([idx for idx in high_rep_indices if idx in safe_candidate_set], dtype=int)
            low_rep_indices = np.array([idx for idx in low_rep_indices if idx in safe_candidate_set], dtype=int)

        print(f" reputation group split: high reputation group{len(high_rep_indices)}, low reputation group{len(low_rep_indices)}")

        selected_nas = []

        # Implementation note.
        target_high = int(getattr(self, 'dynamic_target_high', 3))
        target_low = int(getattr(self, 'dynamic_target_low', 2))
        target_high = max(0, target_high)
        target_low = max(0, target_low)

        # Reputation update.
        if len(high_rep_indices) > 0:
            high_q_values = q_values[high_rep_indices]
            # Q-value analysis.
            num_to_select = min(target_high, len(high_rep_indices))
            _, top_high_indices = torch.topk(high_q_values, num_to_select, largest=True)
            selected_high = [high_rep_indices[i] for i in top_high_indices.cpu().numpy()]
            selected_nas.extend(selected_high)
            print(f"   selected from high reputation group{len(selected_high)}: {selected_high}")

        # Reputation update.
        if len(low_rep_indices) > 0:
            low_q_values = q_values[low_rep_indices]
            # Q-value analysis.
            num_to_select = min(target_low, len(low_rep_indices))
            _, top_low_indices = torch.topk(low_q_values, num_to_select, largest=True)
            selected_low = [low_rep_indices[i] for i in top_low_indices.cpu().numpy()]
            selected_nas.extend(selected_low)
            print(f"   selected from low reputation group{len(selected_low)}: {selected_low}")

        # Q-value analysis.
        total_needed = env.config.selected_na_count
        if len(selected_nas) < total_needed:
            # Implementation note.
            if safe_candidate_set is not None:
                remaining_indices = [i for i in safe_candidate_set if i not in selected_nas]
            else:
                remaining_indices = [i for i in range(len(q_values)) if i not in selected_nas]
            if remaining_indices:
                remaining_q_values = q_values[remaining_indices]
                num_to_add = min(total_needed - len(selected_nas), len(remaining_indices))
                _, top_remaining_indices = torch.topk(remaining_q_values, num_to_add, largest=True)
                additional_selected = [remaining_indices[i] for i in top_remaining_indices.cpu().numpy()]
                selected_nas.extend(additional_selected)
                print(f"   additional selections{len(additional_selected)}: {additional_selected}")

        # Q-value analysis.
        if len(selected_nas) > total_needed:
            selected_q_values = q_values[selected_nas]
            _, top_indices = torch.topk(selected_q_values, total_needed, largest=True)
            selected_nas = [selected_nas[i] for i in top_indices.cpu().numpy()]
            print(f"   final selection adjusted to{len(selected_nas)}: {selected_nas}")

        # Implementation note.
        return [int(na_idx) for na_idx in selected_nas]

    def get_model_info(self) -> Dict[str, Any]:
        # Model handling.
        info = {
            'strategy_name': self.name,
            'model_path': self.model_path,
            'device': str(self.device),
            'model_loaded': self.model is not None
        }

        if self.model_info:
            info.update(self.model_info)

        return info

    def get_timing_statistics(self) -> Dict[str, Any]:
        # Implementation note.
        if self.decision_count == 0:
            return {
                'decision_count': 0,
                'avg_window_fill_time_ms': 0.0,
                'avg_decision_time_ms': 0.0,
                'total_window_fill_time_ms': 0.0,
                'total_decision_time_ms': 0.0,
                'window_fill_times_ms': [],
                'decision_times_ms': []
            }

        return {
            'decision_count': self.decision_count,
            'avg_window_fill_time_ms': (self.total_window_fill_time / self.decision_count) * 1000,
            'avg_decision_time_ms': (self.total_decision_time / self.decision_count) * 1000,
            'total_window_fill_time_ms': self.total_window_fill_time * 1000,
            'total_decision_time_ms': self.total_decision_time * 1000,
            'window_fill_times_ms': [t * 1000 for t in self.window_fill_times],
            'decision_times_ms': [t * 1000 for t in self.decision_times]
        }

    def print_timing_summary(self):
        # Implementation note.
        stats = self.get_timing_statistics()

        print("\n" + "="*60)
        print(" DDQNpolicymessagestatistics summary")
        print("="*60)
        print(f"decision count: {stats['decision_count']}")
        print(f"average sliding-window fill time: {stats['avg_window_fill_time_ms']:.2f} ms")
        print(f"average decision time: {stats['avg_decision_time_ms']:.2f} ms")
        print(f"total sliding-window fill time: {stats['total_window_fill_time_ms']:.2f} ms")
        print(f"total decision time: {stats['total_decision_time_ms']:.2f} ms")

        if stats['decision_count'] > 0:
            print(f"\nfastestsliding-window fill: {min(stats['window_fill_times_ms']):.2f} ms")
            print(f"slowestsliding-window fill: {max(stats['window_fill_times_ms']):.2f} ms")
            print(f"fastestdecision time: {min(stats['decision_times_ms']):.2f} ms")
            print(f"slowestdecision time: {max(stats['decision_times_ms']):.2f} ms")

        print("="*60)

    def reset_timing_statistics(self):
        # Implementation note.
        self.window_fill_times = []
        self.decision_times = []
        self.total_window_fill_time = 0.0
        self.total_decision_time = 0.0
        self.decision_count = 0
        print("Timing statistics reset")


class TMStrategy(DDQNModelStrategy):
    """
    Model handling.

    Model handling.
      Model handling.
      Reward calculation details.
    """

    _DEFAULT_MODEL_PATH = str(selector_policy_path(SELECTOR_FULL))

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None,
                 execution_cycles: Optional[int] = None, config: Optional[GlobalConfig] = None):
        # Model handling.
        if model_path is None:
            model_path = self._DEFAULT_MODEL_PATH
        super().__init__(model_path=model_path, device=device,
                         execution_cycles=execution_cycles, config=config)
        # Visualization handling.
        self.name = 'TM'
        # Implementation note.
        self.use_stain_memory = True


class RDRSSelectorStrategy(TMStrategy):
    """
    RDRS + Selector baseline.

    RDRS (Reputation-based Dynamic Reorganization Selection) is implemented in
    ExperimentManager's safety planning step. This strategy remains the selector
    used after the RDRS candidate-pool reorganization and does not enable stain
    memory by default, matching the paper's fair-comparison setting.
    """

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None,
                 execution_cycles: Optional[int] = None, config: Optional[GlobalConfig] = None):
        super().__init__(model_path=model_path, device=device,
                         execution_cycles=execution_cycles, config=config)
        self.name = 'RDRS + Selector'
        self.use_stain_memory = False


class SelectorOnlyStrategy(DDQNModelStrategy):
    """Frozen Selector-only baseline using the same checkpoint as Scheduler-Selector."""

    _DEFAULT_MODEL_PATH = str(selector_policy_path(SELECTOR_FULL))

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None,
                 execution_cycles: Optional[int] = None, config: Optional[GlobalConfig] = None):
        super().__init__(model_path=model_path or self._DEFAULT_MODEL_PATH,
                         device=device,
                         execution_cycles=execution_cycles,
                         config=config)
        self.name = 'Selector-only'
        self.use_stain_memory = True


class SchedulerSelectorStrategy(NASelectionStrategy):
    """Full Scheduler-Selector inference strategy for comparison experiments."""

    _DEFAULT_SCHEDULER_DIR = SCHEDULER_FULL
    _DEFAULT_SELECTOR_PATH = selector_policy_path(SELECTOR_FULL)

    def __init__(self,
                 scheduler_dir: Optional[str] = None,
                 selector_model_path: Optional[str] = None,
                 device: Optional[str] = None,
                 base_k: int = 5):
        super().__init__('SP-HMARL')
        self.scheduler_dir = Path(scheduler_dir) if scheduler_dir else self._DEFAULT_SCHEDULER_DIR
        self.selector_model_path = Path(selector_model_path) if selector_model_path else self._DEFAULT_SELECTOR_PATH
        self.model_path = str(scheduler_policy_path(self.scheduler_dir))
        self.base_k = int(base_k)
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        self.use_stain_memory = True
        self.last_decision_state = None
        self.last_scheduler_meta: Dict[str, Any] = {}
        self.train_n_na = 20
        self.train_base_k = int(self.base_k)
        self._security_action_cls = None
        self._load_scheduler_components()

    def _load_scheduler_components(self) -> None:
        project_root = Path(__file__).resolve().parent.parent
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))

        from src.train_scheduler_agent import (  # pylint: disable=import-outside-toplevel
            FrozenSelector,
            SchedulerQNetwork,
            SecurityLevelAction,
            build_security_action_space,
        )
        self._security_action_cls = SecurityLevelAction

        info_path = self.scheduler_dir / 'scheduler_model_info.json'
        policy_path = self.scheduler_dir / 'scheduler_policy_net_state_dict.pth'
        if not info_path.is_file():
            raise FileNotFoundError(f"Scheduler metadata not found: {info_path}")
        if not policy_path.is_file():
            raise FileNotFoundError(f"Scheduler checkpoint not found: {policy_path}")

        with open(info_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        actions_meta = metadata.get('actions') or []
        if actions_meta:
            self.actions = [
                SecurityLevelAction(
                    name=str(item['name']),
                    final_k=int(item['final_k']),
                    candidate_pool_k=int(item['candidate_pool_k']),
                )
                for item in actions_meta
            ]
        else:
            self.actions = build_security_action_space(self.base_k, int(metadata.get('n_na', 20)))

        self.state_dim = int(metadata.get('per_ca_feature_dim', metadata.get('state_dim', 8)))
        self.scheduler_n_na = int(metadata.get('n_na', 20))
        self.train_n_na = max(1, int(metadata.get('n_na', self.scheduler_n_na)))
        metadata_args = metadata.get('args') or {}
        self.train_base_k = max(1, int(metadata_args.get('base_k', self.base_k)))
        self.disable_taint_aware_risk_inputs = bool(
            metadata.get(
                'disable_taint_aware_risk_inputs',
                metadata_args.get('disable_taint_aware_risk_inputs', False),
            )
        )
        self.scheduler_model = SchedulerQNetwork(
            per_ca_feature_dim=self.state_dim,
            n_na=self.scheduler_n_na,
            security_action_dim=len(self.actions),
        )
        try:
            state_dict = torch.load(str(policy_path), map_location='cpu', weights_only=True)
        except TypeError:
            state_dict = torch.load(str(policy_path), map_location='cpu')
        self.scheduler_model.load_state_dict(state_dict)
        self.scheduler_model.to(self.device)
        self.scheduler_model.eval()

        self.selector = FrozenSelector(self.selector_model_path, self.device)
        print(f" SP-HMARL loadingsuccess: {policy_path}")
        print(f"   Selector: {self.selector_model_path}")
        print(f"   Device: {self.device}")

    def _scale_security_action(self, action, current_n_na: int):
        """Scale scheduler action K values for cross-scale inference."""
        current_n_na = max(1, int(current_n_na))
        current_base_k = max(1, int(self.base_k))
        train_base_k = max(1, int(self.train_base_k))
        train_n_na = max(1, int(self.train_n_na))

        scaled_final_k = int(round(float(action.final_k) / train_base_k * current_base_k))
        scaled_candidate_pool_k = int(round(float(action.candidate_pool_k) / train_n_na * current_n_na))

        scaled_final_k = int(np.clip(scaled_final_k, 1, current_n_na))
        scaled_candidate_pool_k = int(np.clip(
            max(scaled_final_k, scaled_candidate_pool_k),
            scaled_final_k,
            current_n_na,
        ))

        action_cls = self._security_action_cls
        if action_cls is None:
            from src.train_scheduler_agent import SecurityLevelAction  # pylint: disable=import-outside-toplevel
            action_cls = SecurityLevelAction
            self._security_action_cls = action_cls

        return action_cls(
            name=str(action.name),
            final_k=scaled_final_k,
            candidate_pool_k=scaled_candidate_pool_k,
        )

    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        from src.train_scheduler_agent import (  # pylint: disable=import-outside-toplevel
            build_scheduler_state,
            compute_risk_profile,
            select_committee_from_scheduler_q,
        )

        if hasattr(env, '_pack_all_na_windows'):
            env._pack_all_na_windows()

        env_state = env.get_state()
        self.last_decision_state = np.array(env_state, copy=True)
        if self.disable_taint_aware_risk_inputs:
            env.config.disable_taint_aware_risk_inputs = True
        risk_profile = compute_risk_profile(env)
        scheduler_state = build_scheduler_state(env, risk_profile)
        if scheduler_state.shape[1] != self.state_dim:
            raise ValueError(
                f"Scheduler state dim mismatch: got {scheduler_state.shape[1]}, expected {self.state_dim}"
            )

        state_t = torch.as_tensor(scheduler_state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            security_q, ca_q = self.scheduler_model(state_t)
        action_idx = int(torch.argmax(security_q.squeeze(0)).item())
        raw_action = self.actions[action_idx]
        action = self._scale_security_action(raw_action, int(env.config.n_na))
        scheduler_ca_q = ca_q.squeeze(0).detach().cpu().numpy().astype(np.float32)
        selector_q = self.selector.q_values(env_state)

        selected_nas, meta = select_committee_from_scheduler_q(
            security_action=action,
            scheduler_ca_q=scheduler_ca_q,
            selector_q_values=selector_q,
            n_na=int(env.config.n_na),
        )
        env.config.selected_na_count = int(len(selected_nas))
        self.last_scheduler_meta = dict(meta)
        self.last_scheduler_meta['action_idx'] = int(action_idx)
        self.last_scheduler_meta.update({
            'raw_final_k': int(raw_action.final_k),
            'raw_candidate_pool_k': int(raw_action.candidate_pool_k),
            'scaled_final_k': int(action.final_k),
            'scaled_candidate_pool_k': int(action.candidate_pool_k),
            'train_n_na': int(self.train_n_na),
            'train_base_k': int(self.train_base_k),
            'current_n_na': int(env.config.n_na),
            'current_base_k': int(self.base_k),
        })
        return [int(idx) for idx in selected_nas]


class RandomSelectionStrategy(NASelectionStrategy):
    """
    random-selection policy
    """

    def __init__(self):
        super().__init__("Random Selection")

    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        # Randomness and reproducibility settings.
        return np.random.choice(env.config.n_na, env.config.selected_na_count, replace=False).tolist()


class RoundRobinStrategy(NASelectionStrategy):
    """
    Randomness and reproducibility settings.
    """

    def __init__(self, seed: int = 42):
        super().__init__("Round Robin (Fixed Random Order)")
        self.seed = seed
        self.current_start = 0
        self.na_order = None

    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        # Randomness and reproducibility settings.
        # Randomness and reproducibility settings.
        if self.na_order is None:
            np.random.seed(self.seed)
            self.na_order = np.random.permutation(env.config.n_na).tolist()
            print(f" Round Robin policyinitialized,fixedmessage: {self.na_order[:10]}...")

        # Implementation note.
        selected_nas = []
        for i in range(env.config.selected_na_count):
            idx = (self.current_start + i) % len(self.na_order)
            selected_nas.append(self.na_order[idx])

        # Implementation note.
        self.current_start = (self.current_start + env.config.selected_na_count) % len(self.na_order)

        return selected_nas


class ReputationBasedStrategy(NASelectionStrategy):
    """
    Selection logic.
    """

    def __init__(self):
        super().__init__("Reputation Based")

    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        # Selection logic.
        reputation_scores = state[:, 2]  # Implementation note.
        return np.argsort(reputation_scores)[-env.config.selected_na_count:].tolist()


class BalancedReputationStrategy(NASelectionStrategy):
    """
    Randomness and reproducibility settings.
    """

    def __init__(self, config: Optional[GlobalConfig] = None):
        super().__init__("Grouped Random Selection (3 high + 2 low)")
        if config is None:
            config = GlobalConfig()

        # Parameter handling.
        self.reputation_threshold = config.na_state.REPUTATION_THRESHOLD
        self.reputation_min = config.na_state.REPUTATION_MIN
        self.reputation_max = config.na_state.REPUTATION_MAX
        self.high_count = config.strategy.HIGH_REPUTATION_COUNT
        self.low_count = config.strategy.LOW_REPUTATION_COUNT

    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        # Randomness and reproducibility settings.
        # Implementation note.
        normalized_reputation = state[:, 2]

        # Implementation note.
        normalized_threshold = (self.reputation_threshold - self.reputation_min) / (self.reputation_max - self.reputation_min)

        # Implementation note.
        high_rep_mask = normalized_reputation >= normalized_threshold
        low_rep_mask = normalized_reputation < normalized_threshold

        high_rep_indices = np.where(high_rep_mask)[0]
        low_rep_indices = np.where(low_rep_mask)[0]

        print(f" reputation group split: highreputation group{len(high_rep_indices)}NA, lowreputation group{len(low_rep_indices)}NA")
        print(f"   highreputation groupNA: {high_rep_indices.tolist()}")
        print(f"   lowreputation groupNA: {low_rep_indices.tolist()}")

        selected_nas = []

        # Randomness and reproducibility settings.
        if len(high_rep_indices) > 0:
            num_high_to_select = min(self.high_count, len(high_rep_indices))
            selected_high = np.random.choice(high_rep_indices, size=num_high_to_select, replace=False)
            selected_nas.extend(selected_high.tolist())
            print(f" fromhighreputation groupselection{num_high_to_select}NA: {selected_high.tolist()}")

        # Randomness and reproducibility settings.
        if len(low_rep_indices) > 0:
            num_low_to_select = min(self.low_count, len(low_rep_indices))
            selected_low = np.random.choice(low_rep_indices, size=num_low_to_select, replace=False)
            selected_nas.extend(selected_low.tolist())
            print(f" fromlowreputation groupselection{num_low_to_select}NA: {selected_low.tolist()}")

        # Selection logic.
        total_selected = len(selected_nas)
        if total_selected < env.config.selected_na_count:
            remaining_count = env.config.selected_na_count - total_selected
            all_indices = set(range(env.config.n_na))
            remaining_indices = list(all_indices - set(selected_nas))

            if len(remaining_indices) > 0:
                additional = np.random.choice(remaining_indices,
                                            size=min(remaining_count, len(remaining_indices)),
                                            replace=False)
                selected_nas.extend(additional.tolist())
                print(f" additional selections{len(additional)}NA: {additional.tolist()}")

        print(f" finalselectedNA: {selected_nas} (message: {len(selected_nas)})")
        return selected_nas


class PartialSemiGreedyStrategy(NASelectionStrategy):
    # Reward calculation details.

    def __init__(self, reward_threshold: float = 1.0, sample_limit: int = 7):
        super().__init__(f"Partial Semi-Greedy (thr:{reward_threshold})")
        self.reward_threshold = reward_threshold
        self.sample_limit = sample_limit

    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        # Sliding-window update.
        success_rates = env.na_success_rates  # Success-rate handling.
        delay_levels = env.na_delay_levels  # Delay-related calculation.
        hunger_levels = state[:, 3]  # Load-balancing hunger update.

        # Reward calculation details.
        rewards = 2.0 * success_rates - 1.0 * delay_levels

        # Delay-related calculation.
        costs = 0.7 * delay_levels + 0.3 * hunger_levels

        candidate_indices = np.where(rewards > self.reward_threshold)[0]
        if candidate_indices.size == 0:
            candidate_indices = np.arange(env.config.n_na)

        ordered_candidates = candidate_indices[np.argsort(costs[candidate_indices])]

        selected = []
        primary_count = min(self.sample_limit, ordered_candidates.size)
        if primary_count > 0:
            draw_count = min(env.config.selected_na_count, primary_count)
            selected = np.random.choice(ordered_candidates[:primary_count], size=draw_count, replace=False).tolist()

        if len(selected) < env.config.selected_na_count:
            remaining_needed = env.config.selected_na_count - len(selected)
            remaining_pool = [idx for idx in ordered_candidates if idx not in selected]
            take = min(remaining_needed, len(remaining_pool))
            selected.extend(remaining_pool[:take])

        if len(selected) < env.config.selected_na_count:
            fallback_pool = [idx for idx in range(env.config.n_na) if idx not in selected]
            if fallback_pool:
                extra = np.random.choice(fallback_pool,
                                         size=env.config.selected_na_count - len(selected),
                                         replace=False)
                selected.extend(extra.tolist())

        return [int(idx) for idx in selected]


class HungerBasedStrategy(NASelectionStrategy):
    """
    Load-balancing hunger update.
    """

    def __init__(self):
        super().__init__("Hunger Based")

    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        # Load-balancing hunger update.
        hunger_scores = state[:, 3]  # Load-balancing hunger update.
        return np.argsort(hunger_scores)[-env.config.selected_na_count:].tolist()


class WeightedScoreStrategy(NASelectionStrategy):
    """
    Parameter handling.
    """

    def __init__(self, config: Optional[GlobalConfig] = None):
        if config is None:
            config = GlobalConfig()

        # Parameter handling.
        self.success_weight = config.strategy.SUCCESS_RATE_WEIGHT
        self.latency_weight = config.strategy.LATENCY_WEIGHT
        self.reputation_weight = config.strategy.REPUTATION_WEIGHT
        self.hunger_weight = config.strategy.HUNGER_WEIGHT

        super().__init__(f"Weighted Score (sr:{self.success_weight}, lat:{self.latency_weight}, rep:{self.reputation_weight}, hun:{self.hunger_weight})")
        self.weights = np.array([self.success_weight, -self.latency_weight, self.reputation_weight, self.hunger_weight])

    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        # Delay-related calculation.

        # Implementation note.
        # Delay-related calculation.
        actual_features = np.column_stack([
            env.na_success_rates,  # Success-rate handling.
            env.na_delay_levels,  # Delay-related calculation.
            state[:, 2],  # State handling.
            state[:, 3]  # Load-balancing hunger update.
        ])

        # State handling.
        state_normalized = (actual_features - actual_features.mean(axis=0)) / (actual_features.std(axis=0) + 1e-8)

        # Implementation note.
        scores = np.dot(state_normalized, self.weights)

        return np.argsort(scores)[-env.config.selected_na_count:].tolist()


class GeneticAlgorithmStrategy(NASelectionStrategy):
    # Implementation note.

    def __init__(self,
                 population_size: int = 30,
                 generations: int = 25,
                 crossover_rate: float = 0.85,
                 mutation_rate: float = 0.25,
                 elite_fraction: float = 0.2,
                 success_weight: float = 0.45,
                 delay_weight: float = 0.30,
                 reputation_weight: float = 0.20,
                 hunger_weight: float = 0.05,
                 malicious_penalty: float = 0.6,
                 seed: Optional[int] = None):
        super().__init__("Genetic Algorithm")
        self.population_size = max(6, population_size)
        self.generations = max(1, generations)
        self.crossover_rate = np.clip(crossover_rate, 0.0, 1.0)
        self.mutation_rate = np.clip(mutation_rate, 0.0, 1.0)
        self.elite_fraction = np.clip(elite_fraction, 0.0, 0.5)
        self.success_weight = success_weight
        self.delay_weight = delay_weight
        self.reputation_weight = reputation_weight
        self.hunger_weight = hunger_weight
        # Malicious-node handling.
        self.risk_penalty = malicious_penalty
        self._rng = np.random.default_rng(seed)

    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        n_na = env.config.n_na
        select_k = env.config.selected_na_count
        candidate_indices = np.arange(n_na)

        success_rates = np.clip(env.na_success_rates, 0.0, 1.0)
        delay_levels = np.clip(env.na_delay_levels, 0.0, 1.0)
        reputations = np.clip(state[:, 2], 0.0, 1.0)
        hunger_levels = np.clip(state[:, 3], 0.0, 1.0)
        population = self._initialize_population(candidate_indices, success_rates, reputations, select_k)
        best_individual = population[0]
        best_score = -np.inf

        elite_count = max(1, int(self.population_size * self.elite_fraction))

        for _ in range(self.generations):
            scores = [self._fitness(ind, success_rates, delay_levels, reputations,
                                    hunger_levels, select_k)
                      for ind in population]
            current_best_idx = int(np.argmax(scores))
            if scores[current_best_idx] > best_score:
                best_score = scores[current_best_idx]
                best_individual = population[current_best_idx].copy()

            # Implementation note.
            elite_indices = np.argsort(scores)[-elite_count:]
            elites = [population[idx].copy() for idx in elite_indices]

            new_population = elites.copy()
            while len(new_population) < self.population_size:
                parent1 = self._tournament_select(population, scores)
                parent2 = self._tournament_select(population, scores)
                child = self._crossover(parent1, parent2, candidate_indices, select_k)
                child = self._mutate(child, candidate_indices, select_k)
                new_population.append(child)

            population = new_population

        return [int(idx) for idx in self._repair_individual(best_individual, candidate_indices, select_k)]

    def _initialize_population(self, candidate_indices: np.ndarray, success_rates: np.ndarray,
                               reputations: np.ndarray, select_k: int) -> List[np.ndarray]:
        population: List[np.ndarray] = []

        # Implementation note.
        if select_k <= len(candidate_indices):
            top_success = candidate_indices[np.argsort(success_rates)[-select_k:]]
            population.append(self._repair_individual(top_success, candidate_indices, select_k))

            top_reputation = candidate_indices[np.argsort(reputations)[-select_k:]]
            population.append(self._repair_individual(top_reputation, candidate_indices, select_k))

            hybrid_scores = 0.6 * success_rates + 0.4 * reputations
            top_hybrid = candidate_indices[np.argsort(hybrid_scores)[-select_k:]]
            population.append(self._repair_individual(top_hybrid, candidate_indices, select_k))

        # Randomness and reproducibility settings.
        while len(population) < self.population_size:
            individual = self._rng.choice(candidate_indices, size=select_k, replace=False)
            population.append(np.sort(individual))

        return population

    def _fitness(self, individual: np.ndarray, success_rates: np.ndarray, delay_levels: np.ndarray,
                 reputations: np.ndarray, hunger_levels: np.ndarray, select_k: int) -> float:
        sr = success_rates[individual].mean() if individual.size else 0.0
        delay = delay_levels[individual].mean() if individual.size else 1.0
        rep = reputations[individual].mean() if individual.size else 0.0
        hunger = hunger_levels[individual].mean() if individual.size else 0.0

        score = (
            self.success_weight * sr
            - self.delay_weight * delay
            + self.reputation_weight * rep
            + self.hunger_weight * hunger
        )

        if individual.size:
            # Malicious-node handling.
            avg_success = success_rates.mean()
            avg_delay = delay_levels.mean()
            avg_reputation = reputations.mean()
            avg_hunger = hunger_levels.mean()

            success_risk = max(0.0, avg_success - sr)
            delay_risk = max(0.0, delay - avg_delay)
            reputation_risk = max(0.0, avg_reputation - rep)
            hunger_risk = max(0.0, hunger - avg_hunger)

            behavior_risk = (
                0.5 * success_risk
                + 0.3 * delay_risk
                + 0.1 * reputation_risk
                + 0.1 * hunger_risk
            )

            score -= self.risk_penalty * behavior_risk

        return float(score)

    def _tournament_select(self, population: List[np.ndarray], scores: List[float], tournament_size: int = 3) -> np.ndarray:
        sampled_indices = random.sample(range(len(population)), k=min(tournament_size, len(population)))
        best_idx = max(sampled_indices, key=lambda idx: scores[idx])
        return population[best_idx].copy()

    def _crossover(self, parent1: np.ndarray, parent2: np.ndarray, candidate_indices: np.ndarray,
                   select_k: int) -> np.ndarray:
        if self._rng.random() > self.crossover_rate:
            return parent1.copy()

        cut_point = self._rng.integers(1, select_k)
        child = list(parent1[:cut_point])
        for gene in parent2:
            if gene not in child:
                child.append(int(gene))
            if len(child) == select_k:
                break

        return self._repair_individual(np.array(child, dtype=int), candidate_indices, select_k)

    def _mutate(self, individual: np.ndarray, candidate_indices: np.ndarray, select_k: int) -> np.ndarray:
        if self._rng.random() > self.mutation_rate:
            return individual.copy()

        mutated = individual.copy()
        mutation_count = max(1, int(select_k * 0.3))
        positions = self._rng.choice(select_k, size=mutation_count, replace=False)
        available = [idx for idx in candidate_indices if idx not in mutated]

        for pos in positions:
            if not available:
                break
            replacement = self._rng.choice(available)
            available.remove(replacement)
            available.append(mutated[pos])
            mutated[pos] = replacement

        return self._repair_individual(mutated, candidate_indices, select_k)

    def _repair_individual(self, individual: np.ndarray, candidate_indices: np.ndarray, select_k: int) -> np.ndarray:
        unique_values = []
        seen = set()
        for idx in individual:
            value = int(idx)
            if value not in seen and value in candidate_indices:
                unique_values.append(value)
                seen.add(value)
            if len(unique_values) == select_k:
                break

        if len(unique_values) < select_k:
            remaining = [idx for idx in candidate_indices if idx not in seen]
            self._rng.shuffle(remaining)
            unique_values.extend(remaining[:select_k - len(unique_values)])

        return np.array(sorted(unique_values[:select_k]), dtype=int)


class LinearThompsonSamplingStrategy(NASelectionStrategy):
    def __init__(self, lambda_prior: float = 1.0, v: float = 1.0, seed: Optional[int] = None):
        super().__init__(f"LinTS (λ:{lambda_prior}, v:{v})")
        self.lambda_prior = float(lambda_prior)
        self.v = float(v)
        self._rng = np.random.default_rng(seed)

        self._d = 5
        self._n_na: Optional[int] = None
        self._A: Optional[np.ndarray] = None
        self._b: Optional[np.ndarray] = None
        self._last_trx_index = 0
        self._seen_total: Optional[np.ndarray] = None
        self._seen_success: Optional[np.ndarray] = None

    def _reset(self, n_na: int):
        self._n_na = int(n_na)
        self._A = np.eye(self._d, dtype=float) * self.lambda_prior
        self._b = np.zeros(self._d, dtype=float)
        self._last_trx_index = 0
        self._seen_total = np.zeros(self._n_na, dtype=int)
        self._seen_success = np.zeros(self._n_na, dtype=int)

    def _ensure_initialized(self, env: NAEnvironment):
        n_na = int(env.config.n_na)
        if self._A is None or self._b is None or self._seen_total is None or self._seen_success is None:
            self._reset(n_na)
            return
        if self._n_na != n_na:
            self._reset(n_na)
            return
        if len(getattr(env, 'transaction_history', [])) < self._last_trx_index:
            self._reset(n_na)

    def _empirical_success(self, na_id: int) -> float:
        total = int(self._seen_total[na_id])
        success = int(self._seen_success[na_id])
        return (success + 1.0) / (total + 2.0)

    def _get_normalized_reputation(self, reputation: float, env: NAEnvironment) -> float:
        denom = float(env.config.reputation_max - env.config.reputation_min)
        if denom == 0.0:
            denom = 1.0
        return (float(reputation) - float(env.config.reputation_min)) / denom

    def _make_feature(self, na_id: int, env: NAEnvironment, norm_rep: float, hunger: float) -> np.ndarray:
        prior_success = float(env.na_success_rates[na_id])
        delay_level = float(env.na_delay_levels[na_id])
        return np.array([1.0, prior_success, delay_level, float(norm_rep), float(hunger)], dtype=float)

    def _update_from_environment(self, env: NAEnvironment):
        self._ensure_initialized(env)

        trx_history = getattr(env, 'transaction_history', [])
        if not trx_history:
            return

        trx_per_step = int(env.config.selected_na_count) * int(env.config.transactions_per_step)
        trx_per_step = trx_per_step if trx_per_step > 0 else 1

        rep_history = getattr(env, 'reputation_history', [])
        hunger_history = []
        if hasattr(env, 'performance_stats') and isinstance(env.performance_stats, dict):
            hunger_history = env.performance_stats.get('hunger_levels', [])

        while self._last_trx_index < len(trx_history):
            trx = trx_history[self._last_trx_index]
            na_id = int(trx.na_id)
            step_idx = int(self._last_trx_index // trx_per_step)

            if step_idx < len(rep_history):
                rep_val = float(rep_history[step_idx][na_id])
            else:
                rep_val = float(env.na_reputations[na_id])
            norm_rep = self._get_normalized_reputation(rep_val, env)

            if step_idx < len(hunger_history):
                hunger_val = float(hunger_history[step_idx][na_id])
            else:
                hunger_val = float(env.na_hunger[na_id])

            x = self._make_feature(na_id, env, norm_rep=norm_rep, hunger=hunger_val)
            r = float(getattr(trx, 'reward', 0.0))

            self._A += np.outer(x, x)
            self._b += x * r

            self._seen_total[na_id] += 1
            if bool(getattr(trx, 'success', False)):
                self._seen_success[na_id] += 1

            self._last_trx_index += 1

    def _sample_theta(self) -> np.ndarray:
        A_inv = np.linalg.inv(self._A)
        mean = A_inv @ self._b
        cov = (self.v ** 2) * A_inv
        return self._rng.multivariate_normal(mean, cov)

    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        self._update_from_environment(env)
        self._ensure_initialized(env)

        n_na = int(env.config.n_na)
        if n_na <= 0:
            return []

        denom = float(env.config.reputation_max - env.config.reputation_min)
        if denom == 0.0:
            denom = 1.0

        norm_rep = (env.na_reputations.astype(float) - float(env.config.reputation_min)) / denom
        hunger = env.na_hunger.astype(float)
        delay_levels = env.na_delay_levels.astype(float)
        prior_success = env.na_success_rates.astype(float)

        X = np.column_stack([
            np.ones(n_na, dtype=float),
            prior_success,
            delay_levels,
            norm_rep,
            hunger,
        ])

        theta = self._sample_theta()
        scores = X @ theta

        total_needed = int(env.config.selected_na_count)
        selected_arr = np.argsort(scores)[-total_needed:]
        return [int(idx) for idx in selected_arr]


class AdaptiveStrategy(NASelectionStrategy):
    """
    Selection logic.

    Delay-related calculation.
    Implementation note.
    """

    def __init__(self, learning_rate: float = 0.1):
        super().__init__(f"Historical Learning Strategy (lr:{learning_rate})")
        self.learning_rate = learning_rate
        self.na_performance = None
        self.selection_history = []
        self.reward_history = []

    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        # Selection logic.
        if self.na_performance is None:
            # Implementation note.
            self.na_performance = np.ones(env.config.n_na)

        # Implementation note.
        actual_success_rates = env.na_success_rates  # Success-rate handling.
        reputation = state[:, 2]  # Implementation note.
        delay_levels = state[:, 1]  # Delay-related calculation.
        hunger = state[:, 3]  # hunger

        # Delay-related calculation.
        inverted_delay = 1 - delay_levels

        # Delay-related calculation.
        current_scores = (0.3 * reputation +
                         0.3 * actual_success_rates +
                         0.2 * inverted_delay +
                         0.2 * hunger)
        adaptive_scores = 0.7 * current_scores + 0.3 * self.na_performance

        # Selection logic.
        selected = np.argsort(adaptive_scores)[-env.config.selected_na_count:].tolist()

        # Selection logic.
        self.selection_history.append(selected)

        return selected

    def update_performance(self, reward: float):
        # Implementation note.
        if len(self.selection_history) > 0:
            last_selected = self.selection_history[-1]

            # Selection logic.
            for na_idx in last_selected:
                self.na_performance[na_idx] += self.learning_rate * (reward - self.na_performance[na_idx])

            self.reward_history.append(reward)


class EpsilonGreedyStrategy(NASelectionStrategy):
    """
    Implementation note.
    """

    def __init__(self, epsilon: float = 0.1):
        super().__init__(f"Epsilon Greedy (ε:{epsilon})")
        self.epsilon = epsilon

    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        # Selection logic.
        if np.random.random() < self.epsilon:
            # Randomness and reproducibility settings.
            return np.random.choice(env.config.n_na, env.config.selected_na_count, replace=False).tolist()
        else:
            # Selection logic.
            reputation_scores = state[:, 2]
            return np.argsort(reputation_scores)[-env.config.selected_na_count:].tolist()


class MultiCriteriaStrategy(NASelectionStrategy):
    """
    Implementation note.
    """

    def __init__(self):
        super().__init__("Multi-Criteria (TOPSIS)")

    def select(self, state: np.ndarray, env: NAEnvironment) -> List[int]:
        # Implementation note.
        # Delay-related calculation.
        weights = np.array([0.3, 0.2, 0.3, 0.2])

        # Delay-related calculation.
        decision_matrix = state.copy()
        decision_matrix[:, 1] = 1 / (state[:, 1] + 1e-8)  # Delay-related calculation.

        # Implementation note.
        normalized_matrix = decision_matrix / np.sqrt(np.sum(decision_matrix**2, axis=0))

        # Implementation note.
        weighted_matrix = normalized_matrix * weights

        # Implementation note.
        ideal_solution = np.max(weighted_matrix, axis=0)
        negative_ideal = np.min(weighted_matrix, axis=0)

        # Implementation note.
        distance_to_ideal = np.sqrt(np.sum((weighted_matrix - ideal_solution)**2, axis=1))
        distance_to_negative = np.sqrt(np.sum((weighted_matrix - negative_ideal)**2, axis=1))

        # Implementation note.
        topsis_scores = distance_to_negative / (distance_to_ideal + distance_to_negative + 1e-8)

        return np.argsort(topsis_scores)[-env.config.selected_na_count:].tolist()


class ModelEvaluator:
    """
    Model handling.
    """

    def __init__(self):
        self.results_history = []

    def evaluate_strategies(self, strategies: List[NASelectionStrategy],
                          env: NAEnvironment, n_episodes: int = 10,
                          n_steps_per_episode: int = 100) -> Dict[str, Any]:
        """
        Implementation note.

        Args:
            Implementation note.
            Implementation note.
            Training-loop detail.
            Training-loop detail.

        Returns:
            Implementation note.
        """
        results = {}

        for strategy in strategies:
            print(f"\n Evaluating policy: {strategy.name}")

            episode_results = []

            for episode in range(n_episodes):
                # Implementation note.
                state = env.reset()

                # Implementation note.
                result = strategy.evaluate(env, n_steps_per_episode)
                episode_results.append(result)

                if (episode + 1) % 5 == 0:
                    avg_reward = np.mean([r['total_reward'] for r in episode_results[-5:]])
                    print(f"  Episode {episode + 1}/{n_episodes}, message5episodesaverage reward: {avg_reward:.2f}")

            # Implementation note.
            strategy_stats = self._compute_strategy_statistics(episode_results)
            strategy_stats['strategy_name'] = strategy.name
            results[strategy.name] = strategy_stats

            print(f" {strategy.name} evaluation complete")
            print(f"   average reward: {strategy_stats['mean_total_reward']:.2f} ± {strategy_stats['std_total_reward']:.2f}")
            print(f"   average success rate: {strategy_stats['mean_success_rate']:.3f}")

        # Implementation note.
        evaluation_summary = {
            'timestamp': time.time(),
            'n_episodes': n_episodes,
            'n_steps_per_episode': n_steps_per_episode,
            'strategies_evaluated': len(strategies),
            'results': results
        }

        self.results_history.append(evaluation_summary)

        return evaluation_summary

    def _compute_strategy_statistics(self, episode_results: List[Dict[str, Any]]) -> Dict[str, float]:
        # Implementation note.
        metrics = ['total_reward', 'avg_reward_per_step', 'avg_success_rate',
                  'avg_latency', 'steps_completed', 'evaluation_time']

        stats = {}
        for metric in metrics:
            values = [result[metric] for result in episode_results]
            stats[f'mean_{metric}'] = np.mean(values)
            stats[f'std_{metric}'] = np.std(values)
            stats[f'min_{metric}'] = np.min(values)
            stats[f'max_{metric}'] = np.max(values)

        return stats


def create_all_baseline_strategies() -> List[NASelectionStrategy]:
    # Implementation note.
    strategies = [
        RandomSelectionStrategy(),
        RoundRobinStrategy(),
        ReputationBasedStrategy(),
        BalancedReputationStrategy(),
        PartialSemiGreedyStrategy(),
        HungerBasedStrategy(),
        WeightedScoreStrategy(),
        LinearThompsonSamplingStrategy(),
        AdaptiveStrategy(),
        EpsilonGreedyStrategy(),
        MultiCriteriaStrategy(),
        DDQNModelStrategy(),  # Implementation note.
        GeneticAlgorithmStrategy()  # Implementation note.
    ]

    return strategies


def run_comprehensive_evaluation():
    # Implementation note.
    print(" Start comprehensive baseline model evaluation")

    # Implementation note.
    env = create_baseline_environment()

    # Implementation note.
    strategies = create_all_baseline_strategies()

    # Implementation note.
    evaluator = ModelEvaluator()

    # Implementation note.
    results = evaluator.evaluate_strategies(strategies, env, n_episodes=5, n_steps_per_episode=50)

    # Implementation note.
    print("\n Evaluation result summary:")
    for strategy_name, stats in results['results'].items():
        print(f"{strategy_name}: average reward {stats['mean_total_reward']:.2f}, success rate {stats['mean_success_rate']:.3f}")


def test_single_strategy():
    # Implementation note.
    env = create_baseline_environment()

    # Implementation note.
    ddqn_strategy = DDQNModelStrategy()
    print(f"\n Testing policy: {ddqn_strategy.name}")
    print("Model information:", ddqn_strategy.get_model_info())

    result = ddqn_strategy.evaluate(env, n_steps=20)
    print(f" Evaluation result: {result}")


if __name__ == "__main__":
    # Implementation note.
    test_single_strategy()

    # Implementation note.
    # run_comprehensive_evaluation()
