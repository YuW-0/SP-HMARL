#!/usr/bin/env python3
"""Train a security scheduler on top of a frozen Selector model.

The scheduler learns security-level decisions with DDQN and produces per-CA
safety Q values.  It does not optimize service quality; the frozen selector is
only used after scheduler ranking to choose the final committee inside the
low-risk candidate prefix.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = PROJECT_ROOT / "baseline_methods"
if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_paths import (  # noqa: E402
    SELECTOR_FULL,
    SCHEDULER_FULL,
    selector_policy_path,
)

from environment import NAConfig, NAEnvironment  # noqa: E402
from models import QNetwork  # noqa: E402


def configure_times_new_roman_font() -> None:
    font_dir = PROJECT_ROOT / "font"
    for font_name in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
        font_path = font_dir / font_name
        if font_path.is_file():
            try:
                fm.fontManager.addfont(str(font_path))
            except Exception as exc:
                print(f"Warning: failed to load font {font_path}: {exc}")
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.serif": ["Times New Roman"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })


configure_times_new_roman_font()


DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS = {
    "TMA": 0.60,
    "ME": 0.15,
    "OSA": 0.15,
    "OOA": 0.10,
}


@dataclass(frozen=True)
class SchedulerAction:
    """Decoded scheduler action."""

    k: int
    high_ratio: float
    filter_level: str


@dataclass(frozen=True)
class SecurityLevelAction:
    """Decoded scheduler security-level action."""

    name: str
    final_k: int
    candidate_pool_k: int


FILTER_LEVELS: Dict[str, Tuple[float, float]] = {
    # name: (risk quantile, absolute-cutoff multiplier against adaptive threshold)
    "loose": (0.90, 1.00),
    "medium": (0.65, 0.96),
    "strict": (0.45, 0.88),
}


SECURITY_LEVEL_NAMES = ("lockdown", "strict", "normal", "audit")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SchedulerQNetwork(nn.Module):
    """Per-CA safety scorer with a DDQN security-level head."""

    def __init__(self, per_ca_feature_dim: int, n_na: int, security_action_dim: int):
        super().__init__()
        self.per_ca_feature_dim = int(per_ca_feature_dim)
        self.n_na = int(n_na)
        self.security_action_dim = int(security_action_dim)
        self.ca_encoder = nn.Sequential(
            nn.Linear(self.per_ca_feature_dim, 96),
            nn.ReLU(),
            nn.LayerNorm(96),
            nn.Linear(96, 64),
            nn.ReLU(),
        )
        self.ca_q_head = nn.Linear(64, 1)
        self.security_q_head = nn.Sequential(
            nn.Linear(128, 96),
            nn.ReLU(),
            nn.LayerNorm(96),
            nn.Linear(96, self.security_action_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.dim() == 2:
            x = x.unsqueeze(0)
        encoded = self.ca_encoder(x)
        ca_q = self.ca_q_head(encoded).squeeze(-1)
        mean_pool = torch.mean(encoded, dim=1)
        max_pool = torch.max(encoded, dim=1).values
        security_q = self.security_q_head(torch.cat([mean_pool, max_pool], dim=1))
        return security_q, ca_q


class SchedulerAgent:
    """DDQN agent for security-level actions plus per-CA safety ranking."""

    def __init__(
        self,
        state_dim: int,
        actions: Sequence[SecurityLevelAction],
        n_na: int,
        device: torch.device,
        lr: float = 3e-4,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 5000,
        memory_size: int = 20000,
        batch_size: int = 128,
        min_memory_size: int = 512,
        target_update: int = 100,
        ca_slate_loss_weight: float = 0.5,
        aux_label_weight: float = 0.1,
    ):
        self.state_dim = int(state_dim)
        self.actions = list(actions)
        self.action_dim = len(self.actions)
        self.n_na = int(n_na)
        self.device = device
        self.gamma = float(gamma)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay_steps = int(max(1, epsilon_decay_steps))
        self.epsilon = float(epsilon_start)
        self.batch_size = int(batch_size)
        self.min_memory_size = int(min_memory_size)
        self.target_update = int(max(1, target_update))
        self.ca_slate_loss_weight = float(ca_slate_loss_weight)
        self.aux_label_weight = float(aux_label_weight)

        self.policy_net = SchedulerQNetwork(state_dim, self.n_na, self.action_dim).to(device)
        self.target_net = SchedulerQNetwork(state_dim, self.n_na, self.action_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = torch.optim.AdamW(
            self.policy_net.parameters(),
            lr=lr,
            weight_decay=1e-4,
            amsgrad=True,
        )
        self.memory = deque(maxlen=memory_size)
        self.learn_step = 0
        self.total_steps = 0
        self.loss_history: List[float] = []
        self.loss_steps: List[int] = []
        self.step_reward_history: List[float] = []
        self.step_reward_steps: List[int] = []
        self.lr_history: List[float] = []
        self.epsilon_history: List[float] = []

    def update_epsilon_by_episode(self, current_episode: int, decay_rate: float = 0.97) -> float:
        """Episode-wise epsilon decay, matching the selector training protocol."""
        base_decay = self.epsilon_start * (float(decay_rate) ** int(current_episode))
        self.epsilon = float(max(self.epsilon_end, base_decay))
        return self.epsilon

    def select_action(self, state: np.ndarray) -> int:
        self.total_steps += 1
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            security_q, _ = self.policy_net(state_t)
            return int(torch.argmax(security_q.squeeze(0)).item())

    def ca_q_values(self, state: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            _, ca_q = self.policy_net(state_t)
        return ca_q.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def store(
        self,
        state: np.ndarray,
        action_idx: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        candidate_indices: Sequence[int],
        selected_indices: Sequence[int],
        normal_labels: Sequence[float],
    ) -> None:
        candidate_mask = np.zeros(self.n_na, dtype=np.float32)
        selected_mask = np.zeros(self.n_na, dtype=np.float32)
        for idx in candidate_indices:
            if 0 <= int(idx) < self.n_na:
                candidate_mask[int(idx)] = 1.0
        for idx in selected_indices:
            if 0 <= int(idx) < self.n_na:
                selected_mask[int(idx)] = 1.0
        labels = np.asarray(normal_labels, dtype=np.float32)
        if labels.size != self.n_na:
            labels = np.ones(self.n_na, dtype=np.float32)
        self.memory.append((
            np.asarray(state, dtype=np.float32),
            int(action_idx),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            bool(done),
            candidate_mask,
            selected_mask,
            labels,
        ))

    def update(self) -> Optional[float]:
        if len(self.memory) < max(self.min_memory_size, self.batch_size):
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones, candidate_masks, selected_masks, normal_labels = zip(*batch)

        states_t = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=self.device)
        next_states_t = torch.as_tensor(np.asarray(next_states), dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)
        selected_masks_t = torch.as_tensor(np.asarray(selected_masks), dtype=torch.float32, device=self.device)
        normal_labels_t = torch.as_tensor(np.asarray(normal_labels), dtype=torch.float32, device=self.device)

        security_q, ca_q = self.policy_net(states_t)
        current_q = security_q.gather(1, actions_t)
        with torch.no_grad():
            next_security_policy, next_ca_policy = self.policy_net(next_states_t)
            next_actions = next_security_policy.argmax(dim=1, keepdim=True)
            next_security_target, next_ca_target = self.target_net(next_states_t)
            next_q = next_security_target.gather(1, next_actions)
            target_q = rewards_t + self.gamma * next_q * (1.0 - dones_t)

            next_final_ks = [
                max(1, min(self.n_na, int(self.actions[int(idx)].final_k)))
                for idx in next_actions.squeeze(1).detach().cpu().tolist()
            ]
            next_slate_values = []
            for row_idx, final_k in enumerate(next_final_ks):
                next_slate_values.append(torch.topk(next_ca_target[row_idx], k=final_k).values.mean())
            next_slate_q = torch.stack(next_slate_values).unsqueeze(1)
            target_slate_q = rewards_t + self.gamma * next_slate_q * (1.0 - dones_t)

        selected_counts = torch.clamp(selected_masks_t.sum(dim=1, keepdim=True), min=1.0)
        current_slate_q = (ca_q * selected_masks_t).sum(dim=1, keepdim=True) / selected_counts
        security_loss = F.smooth_l1_loss(current_q, target_q)
        slate_loss = F.smooth_l1_loss(current_slate_q, target_slate_q)
        aux_loss = F.binary_cross_entropy_with_logits(ca_q, normal_labels_t)
        loss = security_loss + self.ca_slate_loss_weight * slate_loss + self.aux_label_weight * aux_loss
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
        self.optimizer.step()

        self.learn_step += 1
        if self.learn_step % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        loss_value = float(loss.item())
        self.loss_history.append(loss_value)
        self.loss_steps.append(self.total_steps)
        return loss_value

    def current_learning_rate(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def set_learning_rate(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = float(lr)

    def q_stats(self, state: np.ndarray) -> Dict[str, float]:
        with torch.no_grad():
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            security_q, ca_q = self.policy_net(state_t)
            q_values = security_q.squeeze(0).detach().cpu().numpy()
            ca_values = ca_q.squeeze(0).detach().cpu().numpy()
        return {
            "q_mean": float(np.mean(q_values)),
            "q_max": float(np.max(q_values)),
            "q_min": float(np.min(q_values)),
            "q_std": float(np.std(q_values)),
            "ca_q_mean": float(np.mean(ca_values)),
            "ca_q_max": float(np.max(ca_values)),
            "ca_q_min": float(np.min(ca_values)),
            "ca_q_std": float(np.std(ca_values)),
        }


class FrozenSelector:
    """Frozen DDQN selector used only for Q-value ranking."""

    def __init__(self, checkpoint_path: Path, device: torch.device, n_features: int = 4):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Selector checkpoint not found: {self.checkpoint_path}")
        self.device = device
        self.model = QNetwork(n_features=n_features, n_na=1)
        try:
            state_dict = torch.load(str(self.checkpoint_path), map_location="cpu", weights_only=True)
        except TypeError:
            state_dict = torch.load(str(self.checkpoint_path), map_location="cpu")
        self.model.load_state_dict(state_dict)
        self.model.to(device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    @staticmethod
    def normalize_env_state(env_state: np.ndarray) -> np.ndarray:
        """Convert NAEnvironment state order to Selector training order.

        NAEnvironment: [weighted_success, weighted_delay, normalized_reputation, hunger]
        Selector:      [normalized_reputation, weighted_success, weighted_delay, hunger]
        """
        state = np.asarray(env_state, dtype=np.float32)
        normalized = np.zeros_like(state, dtype=np.float32)
        normalized[:, 0] = np.clip(state[:, 2], 0.0, 1.0)
        normalized[:, 1] = np.clip(state[:, 0], 0.0, 1.0)
        normalized[:, 2] = np.clip(state[:, 1], 0.0, 1.0)
        normalized[:, 3] = np.clip(state[:, 3], 0.0, 1.0)
        return normalized

    def q_values(self, env_state: np.ndarray) -> np.ndarray:
        normalized = self.normalize_env_state(env_state)
        state_t = torch.as_tensor(normalized, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state_t).squeeze(0).detach().cpu().numpy()
        return np.asarray(q_values, dtype=np.float32)


def build_action_space(
    max_k: int,
    high_ratios: Sequence[float] | None = None,
    min_k: int = 1,
    default_high: Optional[int] = None,
) -> List[SchedulerAction]:
    """Build filter-only scheduler actions.

    ``k`` and ``high_ratio`` are kept in SchedulerAction for metadata and
    backward-compatible serialization, but the agent only chooses filter_level.
    """
    base_k = max(1, int(max_k))
    if default_high is None:
        if high_ratios:
            fixed_high_ratio = float(list(high_ratios)[0])
        else:
            fixed_high_ratio = 1.0
    else:
        fixed_high_ratio = float(np.clip(int(default_high), 0, base_k) / base_k)
    return [
        SchedulerAction(k=base_k, high_ratio=fixed_high_ratio, filter_level=filter_level)
        for filter_level in FILTER_LEVELS
    ]


def build_security_action_space(base_k: int, n_na: int) -> List[SecurityLevelAction]:
    base = max(1, int(base_k))
    total = max(1, int(n_na))

    def clamp_k(value: int) -> int:
        return int(np.clip(int(value), 1, total))

    specs = [
        ("lockdown", base - 2, base - 2),
        ("strict", base - 1, base),
        ("normal", base, 2 * base),
        ("audit", base, 3 * base),
    ]
    actions: List[SecurityLevelAction] = []
    for name, final_k, candidate_pool_k in specs:
        final = clamp_k(final_k)
        candidate = clamp_k(max(final, candidate_pool_k))
        actions.append(SecurityLevelAction(name=name, final_k=final, candidate_pool_k=candidate))
    return actions


def compute_risk_profile(env: NAEnvironment) -> Dict[str, np.ndarray | float]:
    """Compute observable DSEA-style risk metrics without reading simulator oracle."""
    weighted_success_rates, weighted_delay_levels = env._calculate_weighted_metrics()
    success_rates = np.clip(np.asarray(weighted_success_rates, dtype=np.float32), 0.0, 1.0)
    delay_levels = np.clip(np.asarray(weighted_delay_levels, dtype=np.float32), 0.0, 1.0)

    failure_risks = 1.0 - success_rates
    anomaly_risks = np.sqrt(np.clip(failure_risks * delay_levels, 0.0, 1.0))
    suspicion_score = np.clip(
        0.50 * failure_risks + 0.30 * delay_levels + 0.20 * anomaly_risks,
        0.0,
        1.0,
    )
    estimated_malicious_flags = (suspicion_score >= 0.28).astype(np.float32)
    risk_scores = (
        0.60 * estimated_malicious_flags
        + 0.20 * delay_levels
        + 0.10 * failure_risks
        + 0.10 * anomaly_risks
    )
    mean_risk = float(np.mean(risk_scores))
    p80_risk = float(np.percentile(risk_scores, 80))
    system_risk = float(0.6 * mean_risk + 0.4 * p80_risk)
    malicious_ratio = float(np.mean(estimated_malicious_flags))
    threshold = float(np.clip(0.35 - 0.10 * malicious_ratio, 0.20, 0.35))

    reputations = np.asarray(env.na_reputations, dtype=np.float32)
    high_mask = reputations >= float(env.config.reputation_threshold)
    low_mask = ~high_mask

    def group_risk(mask: np.ndarray) -> float:
        if not np.any(mask):
            return 0.0
        scores = risk_scores[mask]
        return float(0.6 * np.mean(scores) + 0.4 * np.percentile(scores, 80))

    return {
        "risk_scores": risk_scores.astype(np.float32),
        "weighted_success_rates": success_rates.astype(np.float32),
        "weighted_delay_levels": delay_levels.astype(np.float32),
        "failure_risks": failure_risks.astype(np.float32),
        "anomaly_risks": anomaly_risks.astype(np.float32),
        "suspicion_scores": suspicion_score.astype(np.float32),
        "estimated_malicious_flags": estimated_malicious_flags.astype(np.float32),
        "system_risk": system_risk,
        "mean_risk": mean_risk,
        "p80_risk": p80_risk,
        "malicious_ratio": malicious_ratio,
        "threshold": threshold,
        "high_group_risk": group_risk(high_mask),
        "low_group_risk": group_risk(low_mask),
    }


def build_clean_pool_from_action(
    risk_profile: Dict[str, np.ndarray | float],
    action: SchedulerAction,
) -> Tuple[np.ndarray, Dict[str, float]]:
    risk_scores = np.asarray(risk_profile["risk_scores"], dtype=np.float32)
    quantile, threshold_multiplier = FILTER_LEVELS[action.filter_level]
    quantile_cutoff = float(np.percentile(risk_scores, quantile * 100.0))
    threshold = float(risk_profile["threshold"])
    cutoff = min(quantile_cutoff, threshold * threshold_multiplier)
    safe_mask = risk_scores <= cutoff
    if not np.any(safe_mask):
        safe_mask[int(np.argmin(risk_scores))] = True
    n_na = max(1, int(risk_scores.size))
    safe_candidate_count = int(np.sum(safe_mask))
    meta = {
        "safe_candidate_count": float(safe_candidate_count),
        "safe_candidate_ratio": float(safe_candidate_count / n_na),
        "rejected_count": float(n_na - safe_candidate_count),
        "rejected_ratio": float((n_na - safe_candidate_count) / n_na),
        "filter_cutoff": float(cutoff),
        "filter_quantile": float(quantile),
        "filter_threshold_multiplier": float(threshold_multiplier),
        "filter_strength": float(1.0 - quantile),
    }
    return safe_mask, meta


def safe_mask_from_action(risk_profile: Dict[str, np.ndarray | float], action: SchedulerAction) -> np.ndarray:
    safe_mask, _ = build_clean_pool_from_action(risk_profile, action)
    return safe_mask


def rule_dsea_action(risk_profile: Dict[str, np.ndarray | float]) -> SchedulerAction:
    system_risk = float(risk_profile["system_risk"])
    malicious_ratio = float(risk_profile["malicious_ratio"])
    threshold = float(risk_profile["threshold"])

    if malicious_ratio >= 0.35 or system_risk >= 0.50:
        return SchedulerAction(k=2, high_ratio=0.8, filter_level="strict")
    if malicious_ratio >= 0.20 or system_risk >= 0.40:
        return SchedulerAction(k=3, high_ratio=0.8, filter_level="medium")
    if malicious_ratio >= 0.10 or system_risk >= threshold:
        return SchedulerAction(k=4, high_ratio=0.8, filter_level="medium")
    return SchedulerAction(k=5, high_ratio=0.6, filter_level="loose")


def compute_action_risk_metrics(
    risk_profile: Dict[str, np.ndarray | float],
    action: SchedulerAction,
    base_k: int,
    malicious_indices: Optional[Iterable[int]] = None,
) -> Dict[str, float]:
    risk_scores = np.asarray(risk_profile["risk_scores"], dtype=np.float32)
    n_na = max(1, int(risk_scores.size))
    safe_mask, clean_pool_meta = build_clean_pool_from_action(risk_profile, action)
    safe_scores = risk_scores[safe_mask]
    if safe_scores.size == 0:
        safe_scores = np.asarray([float(np.max(risk_scores))], dtype=np.float32)
    safe_candidate_count = int(np.sum(safe_mask))
    teacher = rule_dsea_action(risk_profile)
    filter_to_idx = {name: idx for idx, name in enumerate(FILTER_LEVELS.keys())}
    filter_gap = abs(filter_to_idx[action.filter_level] - filter_to_idx[teacher.filter_level]) / max(1, len(FILTER_LEVELS) - 1)

    threshold = float(risk_profile["threshold"])
    high_risk = risk_scores > threshold
    high_risk_total = max(1, int(np.sum(high_risk)))
    high_risk_remaining_ratio = float(np.sum(high_risk & safe_mask) / high_risk_total)

    safe_pool_mean_risk = float(np.mean(safe_scores))
    safe_pool_p80_risk = float(np.percentile(safe_scores, 80))
    action_risk = float(0.55 * safe_pool_mean_risk + 0.45 * safe_pool_p80_risk)
    malicious_set = {int(idx) for idx in (malicious_indices or [])}
    malicious_mask = np.zeros(n_na, dtype=bool)
    for idx in malicious_set:
        if 0 <= idx < n_na:
            malicious_mask[idx] = True
    malicious_in_safe_pool = int(np.sum(safe_mask & malicious_mask))
    total_malicious = max(1, int(np.sum(malicious_mask)))
    normal_mask = ~malicious_mask
    total_normal = max(1, int(np.sum(normal_mask)))
    normal_rejected = int(np.sum((~safe_mask) & normal_mask))
    safe_pool_malicious_rate = float(malicious_in_safe_pool / max(1, safe_candidate_count))
    malicious_remaining_ratio = float(malicious_in_safe_pool / total_malicious)
    malicious_filtered_ratio = float(1.0 - malicious_remaining_ratio)
    normal_rejected_ratio = float(normal_rejected / total_normal)
    normal_retained_ratio = float(1.0 - normal_rejected_ratio)
    oracle_malicious_exposure = float(
        0.70 * safe_pool_malicious_rate
        + 0.30 * malicious_remaining_ratio
    )

    return {
        "action_risk": action_risk,
        "safe_pool_mean_risk": safe_pool_mean_risk,
        "safe_pool_p80_risk": safe_pool_p80_risk,
        "high_risk_remaining_ratio": high_risk_remaining_ratio,
        "teacher_filter_gap": float(filter_gap),
        "teacher_k": float(teacher.k),
        "teacher_filter_idx": float(filter_to_idx[teacher.filter_level]),
        "safe_candidate_count": float(safe_candidate_count),
        "safe_candidate_ratio": float(safe_candidate_count / n_na),
        "rejected_count": float(clean_pool_meta["rejected_count"]),
        "rejected_ratio": float(clean_pool_meta["rejected_ratio"]),
        "filter_cutoff": float(clean_pool_meta["filter_cutoff"]),
        "filter_strength": float(clean_pool_meta["filter_strength"]),
        "safe_pool_malicious_rate": safe_pool_malicious_rate,
        "malicious_remaining_ratio": malicious_remaining_ratio,
        "malicious_filtered_ratio": malicious_filtered_ratio,
        "normal_rejected_ratio": normal_rejected_ratio,
        "normal_retained_ratio": normal_retained_ratio,
        "oracle_malicious_exposure": oracle_malicious_exposure,
    }


def build_scheduler_state(
    env: NAEnvironment,
    risk_profile: Dict[str, np.ndarray | float],
    safe_mask: Optional[np.ndarray] = None,
    recent_success: float = 0.0,
    recent_delay: float = 0.0,
    prev_k: int = 0,
    prev_filter_idx: int = 0,
) -> np.ndarray:
    del safe_mask, recent_success, recent_delay, prev_k, prev_filter_idx
    n_na = max(1, int(env.config.n_na))
    reputations = np.asarray(env.na_reputations, dtype=np.float32)
    rep_min = float(getattr(env.config, "reputation_min", np.min(reputations) if reputations.size else 0.0))
    rep_max = float(getattr(env.config, "reputation_max", np.max(reputations) if reputations.size else 1.0))
    rep_norm = np.clip((reputations - rep_min) / max(1.0, rep_max - rep_min), 0.0, 1.0)

    disable_taint_aware_risk_inputs = bool(getattr(env.config, "disable_taint_aware_risk_inputs", False))
    stain_enabled = bool(getattr(env.config, "enable_stain_memory", False)) and not disable_taint_aware_risk_inputs
    stain_scores = np.asarray(getattr(env, "na_stain_scores", np.zeros(n_na)), dtype=np.float32)
    if stain_scores.size != n_na:
        stain_scores = np.resize(stain_scores, n_na).astype(np.float32)
    if stain_enabled:
        stain_scale = max(1.0, float(np.percentile(stain_scores, 95)) if stain_scores.size else 1.0)
        stain_norm = np.clip(stain_scores / stain_scale, 0.0, 1.0)
        stain_order = np.argsort(np.argsort(stain_scores, kind="mergesort"), kind="mergesort").astype(np.float32)
        stain_rank = stain_order / max(1.0, float(n_na - 1))
    else:
        stain_norm = np.zeros(n_na, dtype=np.float32)
        stain_rank = np.zeros(n_na, dtype=np.float32)

    failure_risks = np.asarray(risk_profile.get("failure_risks", np.zeros(n_na)), dtype=np.float32)
    delay_levels = np.asarray(risk_profile.get("weighted_delay_levels", np.zeros(n_na)), dtype=np.float32)
    anomaly_risks = np.asarray(risk_profile.get("anomaly_risks", np.zeros(n_na)), dtype=np.float32)
    estimated_flags = np.asarray(risk_profile.get("estimated_malicious_flags", np.zeros(n_na)), dtype=np.float32)
    if disable_taint_aware_risk_inputs:
        failure_risks = np.zeros(n_na, dtype=np.float32)
        delay_levels = np.zeros(n_na, dtype=np.float32)
        anomaly_risks = np.zeros(n_na, dtype=np.float32)
        estimated_flags = np.zeros(n_na, dtype=np.float32)

    last_selected_time = np.asarray(getattr(env, "last_selected_time", np.full(n_na, -1.0)), dtype=np.float32)
    current_step = float(getattr(env, "current_step", getattr(env, "current_step_count", 0)))
    recent_selected = ((last_selected_time >= 0.0) & ((current_step - last_selected_time) <= 1.0)).astype(np.float32)
    tenure_selected = np.zeros(n_na, dtype=np.float32)
    for idx in getattr(env, "current_tenure_selected_nas", set()):
        if 0 <= int(idx) < n_na:
            tenure_selected[int(idx)] = 1.0
    exposure_flag = np.maximum(recent_selected, tenure_selected)

    state = np.stack([
        stain_norm,
        stain_rank,
        np.clip(failure_risks, 0.0, 1.0),
        np.clip(delay_levels, 0.0, 1.0),
        np.clip(anomaly_risks, 0.0, 1.0),
        rep_norm.astype(np.float32),
        exposure_flag,
        np.clip(estimated_flags, 0.0, 1.0),
    ], axis=1).astype(np.float32)
    return state


def top_by_q(indices: Iterable[int], q_values: np.ndarray, count: int) -> List[int]:
    indices = [int(i) for i in indices]
    if count <= 0 or not indices:
        return []
    ranked = sorted(indices, key=lambda idx: float(q_values[idx]), reverse=True)
    return ranked[: min(int(count), len(ranked))]


def select_committee_from_q_values(
    risk_profile: Dict[str, np.ndarray | float],
    action: SchedulerAction,
    reputations: np.ndarray,
    reputation_threshold: float,
    q_values: np.ndarray,
) -> Tuple[List[int], Dict[str, float | int | str]]:
    safe_mask, clean_pool_meta = build_clean_pool_from_action(risk_profile, action)
    n_na = int(len(reputations))
    safe_indices = np.where(safe_mask)[0].astype(int).tolist()

    target_k = min(int(action.k), len(safe_indices), n_na)
    target_k = max(1, target_k)
    selected = top_by_q(safe_indices, q_values, target_k)

    selected = list(dict.fromkeys(int(idx) for idx in selected))
    selected = selected[:target_k]
    if not selected:
        safest = int(np.argmin(np.asarray(risk_profile["risk_scores"], dtype=np.float32)))
        selected = [safest]

    actual_high = int(sum(1 for idx in selected if reputations[idx] >= float(reputation_threshold)))
    actual_low = int(len(selected) - actual_high)
    meta = {
        "target_k": int(action.k),
        "effective_k": int(len(selected)),
        "target_high": int(round(int(action.k) * float(action.high_ratio))),
        "target_low": int(max(0, int(action.k) - int(round(int(action.k) * float(action.high_ratio))))),
        "actual_high": actual_high,
        "actual_low": actual_low,
        "safe_candidate_count": int(len(safe_indices)),
        "safe_candidate_ratio": float(len(safe_indices) / max(1, n_na)),
        "rejected_count": int(clean_pool_meta["rejected_count"]),
        "rejected_ratio": float(clean_pool_meta["rejected_ratio"]),
        "filter_cutoff": float(clean_pool_meta["filter_cutoff"]),
        "filter_strength": float(clean_pool_meta["filter_strength"]),
        "filter_level": action.filter_level,
        "high_ratio": float(action.high_ratio),
    }
    return selected, meta


def build_committee(
    env: NAEnvironment,
    selector: FrozenSelector,
    env_state: np.ndarray,
    action: SchedulerAction,
    risk_profile: Dict[str, np.ndarray | float],
) -> Tuple[List[int], Dict[str, float | int | str]]:
    """Build a valid committee under scheduler constraints."""
    q_values = selector.q_values(env_state)
    return select_committee_from_q_values(
        risk_profile=risk_profile,
        action=action,
        reputations=np.asarray(env.na_reputations, dtype=np.float32),
        reputation_threshold=float(env.config.reputation_threshold),
        q_values=q_values,
    )


def select_committee_from_scheduler_q(
    security_action: SecurityLevelAction,
    scheduler_ca_q: np.ndarray,
    selector_q_values: np.ndarray,
    n_na: int,
) -> Tuple[List[int], Dict[str, float | int | str | List[int]]]:
    n = max(1, int(n_na))
    ca_q = np.asarray(scheduler_ca_q, dtype=np.float32)
    selector_q = np.asarray(selector_q_values, dtype=np.float32)
    if ca_q.size != n:
        ca_q = np.resize(ca_q, n).astype(np.float32)
    if selector_q.size != n:
        selector_q = np.resize(selector_q, n).astype(np.float32)

    final_k = int(np.clip(int(security_action.final_k), 1, n))
    candidate_pool_k = int(np.clip(max(final_k, int(security_action.candidate_pool_k)), 1, n))
    candidate_indices = top_by_q(range(n), ca_q, candidate_pool_k)
    selected = top_by_q(candidate_indices, selector_q, final_k)
    selected = list(dict.fromkeys(int(idx) for idx in selected))[:final_k]
    if not selected:
        selected = [int(np.argmax(ca_q))]

    meta = {
        "security_level": str(security_action.name),
        "target_k": int(final_k),
        "effective_k": int(len(selected)),
        "candidate_pool_k": int(candidate_pool_k),
        "candidate_pool_count": int(len(candidate_indices)),
        "candidate_pool_ratio": float(len(candidate_indices) / n),
        "candidate_indices": [int(idx) for idx in candidate_indices],
        "scheduler_ca_q_mean": float(np.mean(ca_q)),
        "scheduler_ca_q_selected_mean": float(np.mean(ca_q[selected])) if selected else 0.0,
        "selector_q_selected_mean": float(np.mean(selector_q[selected])) if selected else 0.0,
    }
    return selected, meta


def compute_security_selection_metrics(
    env: NAEnvironment,
    candidate_indices: Sequence[int],
    selected_indices: Sequence[int],
    security_action: SecurityLevelAction,
    base_k: int,
    pre_stain_scores: Optional[np.ndarray] = None,
    post_stain_scores: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    n_na = max(1, int(env.config.n_na))
    malicious_set = {int(idx) for idx in getattr(env, "malicious_nas", set())}
    candidates = [int(idx) for idx in candidate_indices if 0 <= int(idx) < n_na]
    selected = [int(idx) for idx in selected_indices if 0 <= int(idx) < n_na]
    stain = np.asarray(
        pre_stain_scores if pre_stain_scores is not None else getattr(env, "na_stain_scores", np.zeros(n_na)),
        dtype=np.float32,
    )
    if stain.size != n_na:
        stain = np.resize(stain, n_na).astype(np.float32)

    selected_malicious = [idx for idx in selected if idx in malicious_set]
    candidate_malicious = [idx for idx in candidates if idx in malicious_set]
    candidate_pool_malicious_rate = float(len(candidate_malicious) / max(1, len(candidates)))
    candidate_pool_ratio = float(len(candidates) / n_na)
    clean_candidate_pool_bonus = float(candidate_pool_ratio * (1.0 - candidate_pool_malicious_rate))
    selected_stains = stain[selected] if selected else np.asarray([0.0], dtype=np.float32)
    total_malicious = max(1, len(malicious_set))

    newly_exposed_count = 0
    if post_stain_scores is not None and malicious_set:
        post_stain = np.asarray(post_stain_scores, dtype=np.float32)
        if post_stain.size != n_na:
            post_stain = np.resize(post_stain, n_na).astype(np.float32)
        for idx in selected_malicious:
            if float(post_stain[idx]) > float(stain[idx]) + 1e-6:
                newly_exposed_count += 1

    final_k = int(security_action.final_k)
    k_collapse_penalty = max(0.0, float(base_k) - float(final_k)) / max(1.0, float(base_k))
    return {
        "selected_malicious_rate": float(len(selected_malicious) / max(1, len(selected))),
        "candidate_pool_malicious_rate": candidate_pool_malicious_rate,
        "candidate_pool_ratio": candidate_pool_ratio,
        "clean_candidate_pool_bonus": clean_candidate_pool_bonus,
        "selected_stain_mean": float(np.mean(selected_stains)),
        "selected_stain_p80": float(np.percentile(selected_stains, 80)),
        "newly_exposed_malicious_ratio": float(newly_exposed_count / total_malicious),
        "k_collapse_penalty": float(k_collapse_penalty),
    }


def normal_labels_from_env(env: NAEnvironment) -> np.ndarray:
    labels = np.ones(int(env.config.n_na), dtype=np.float32)
    for idx in getattr(env, "malicious_nas", set()):
        if 0 <= int(idx) < labels.size:
            labels[int(idx)] = 0.0
    return labels


def compute_scheduler_reward(
    security_metrics: Dict[str, float],
    selected_malicious_rate_weight: float = 5.0,
    candidate_malicious_rate_weight: float = 2.0,
    selected_stain_mean_weight: float = 1.0,
    selected_stain_p80_weight: float = 0.5,
    malicious_detection_weight: float = 0.0,
    k_collapse_penalty_weight: float = 0.3,
    candidate_pool_retention_weight: float = 0.15,
) -> float:
    return float(
        -float(selected_malicious_rate_weight) * float(security_metrics.get("selected_malicious_rate", 0.0))
        -float(candidate_malicious_rate_weight) * float(security_metrics.get("candidate_pool_malicious_rate", 0.0))
        -float(selected_stain_mean_weight) * float(security_metrics.get("selected_stain_mean", 0.0))
        -float(selected_stain_p80_weight) * float(security_metrics.get("selected_stain_p80", 0.0))
        +float(malicious_detection_weight) * float(security_metrics.get("newly_exposed_malicious_ratio", 0.0))
        -float(k_collapse_penalty_weight) * float(security_metrics.get("k_collapse_penalty", 0.0))
        +float(candidate_pool_retention_weight) * float(security_metrics.get("clean_candidate_pool_bonus", 0.0))
    )


def normalize_latency(value: object) -> float:
    """Normalize environment latency to a 0..1 delay level.

    NAEnvironment reports transaction latency in milliseconds, while risk and
    scheduler features use delay levels.  Values already in 0..1 are preserved.
    """
    delay = float(value or 0.0)
    if delay > 1.0:
        delay = delay / 2000.0
    return float(np.clip(delay, 0.0, 1.0))


def resolve_episode_malicious_count(args: argparse.Namespace, episode_idx: int = 0) -> int:
    """Return the malicious CA count for an episode.

    A ratio/count grid teaches the scheduler to distinguish different risk
    regimes instead of overfitting to one fixed malicious population.
    """
    if getattr(args, "malicious_counts", None):
        counts = sorted({int(x) for x in args.malicious_counts})
    elif getattr(args, "malicious_ratios", None):
        counts = sorted({int(round(int(args.n_na) * float(r))) for r in args.malicious_ratios})
        counts = [int(np.clip(x, 0, int(args.n_na))) for x in counts]
    else:
        return int(np.clip(int(args.malicious_count), 0, int(args.n_na)))

    if not counts:
        return int(np.clip(int(args.malicious_count), 0, int(args.n_na)))

    mode = str(getattr(args, "malicious_schedule_mode", "cycle")).strip().lower()
    if mode == "cycle":
        count_idx = int(episode_idx) % len(counts)
    elif mode == "block":
        configured_block_size = getattr(args, "malicious_block_size", None)
        if configured_block_size is None or int(configured_block_size) <= 0:
            block_size = int(np.ceil(max(1, int(args.episodes)) / len(counts)))
        else:
            block_size = int(configured_block_size)
        count_idx = min(len(counts) - 1, int(episode_idx) // max(1, block_size))
    else:
        raise ValueError(f"Unsupported malicious_schedule_mode: {mode!r}; expected 'block' or 'cycle'")
    return int(np.clip(counts[count_idx], 0, int(args.n_na)))


def resolve_malicious_schedule_block_size(args: argparse.Namespace) -> Optional[int]:
    if str(getattr(args, "malicious_schedule_mode", "cycle")).strip().lower() != "block":
        return None
    if getattr(args, "malicious_counts", None):
        count_count = len(set(int(x) for x in args.malicious_counts))
    elif getattr(args, "malicious_ratios", None):
        count_count = len({int(round(int(args.n_na) * float(r))) for r in args.malicious_ratios})
    else:
        count_count = 1
    configured_block_size = getattr(args, "malicious_block_size", None)
    if configured_block_size is not None and int(configured_block_size) > 0:
        return int(configured_block_size)
    return int(np.ceil(max(1, int(args.episodes)) / max(1, count_count)))


def should_enable_stain_memory(args: argparse.Namespace) -> bool:
    if getattr(args, "enable_stain_memory", None) is not None:
        return bool(args.enable_stain_memory)
    return str(args.attack_type).upper() == "TMA"


def compute_episode_learning_rate(args: argparse.Namespace, episode_idx: int) -> float:
    mode = str(getattr(args, "lr_scheduler", "cosine")).strip().lower()
    base_lr = float(args.lr)
    if mode == "none":
        return base_lr
    if mode != "cosine":
        raise ValueError(f"Unsupported lr_scheduler: {args.lr_scheduler!r}; expected 'cosine' or 'none'")

    total_episodes = max(1, int(args.episodes))
    progress = min(1.0, max(0.0, int(episode_idx) / total_episodes))
    warmup_ratio = float(np.clip(float(getattr(args, "lr_warmup_ratio", 0.05)), 0.0, 0.95))
    min_lr_arg = getattr(args, "lr_min", None)
    min_lr = float(base_lr * 0.1 if min_lr_arg is None else min(base_lr, max(0.0, float(min_lr_arg))))

    if warmup_ratio > 0.0 and progress <= warmup_ratio:
        warmup_progress = progress / warmup_ratio
        return float(min_lr + (base_lr - min_lr) * warmup_progress)

    cosine_progress = 1.0 if warmup_ratio >= 1.0 else (progress - warmup_ratio) / max(1e-12, 1.0 - warmup_ratio)
    cosine_progress = min(1.0, max(0.0, cosine_progress))
    cosine_factor = 0.5 * (1.0 + np.cos(np.pi * cosine_progress))
    return float(max(min_lr, min_lr + (base_lr - min_lr) * cosine_factor))


def sample_node_level_attack_types(
    malicious_indices: Sequence[int],
    scenario_seed: int,
    attack_type: str,
    mixed_attack_enabled: bool,
) -> Dict[int, str]:
    indices = [int(x) for x in malicious_indices]
    if not indices:
        return {}

    attack_type_normalized = str(attack_type).strip().upper()
    allowed_types = ("TMA", "ME", "OSA", "OOA")
    if not mixed_attack_enabled or attack_type_normalized in ("ME", "OSA", "OOA"):
        return {idx: attack_type_normalized for idx in indices}
    if attack_type_normalized not in allowed_types:
        attack_type_normalized = "TMA"

    probs = np.asarray([DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS[name] for name in allowed_types], dtype=float)
    probs = probs / float(np.sum(probs))
    rng = np.random.RandomState(int(scenario_seed) + 7919)
    sampled = rng.choice(np.asarray(allowed_types, dtype=object), size=len(indices), p=probs)
    return {int(idx): str(sampled_type) for idx, sampled_type in zip(indices, sampled)}


def round_lengths(n_time_points: int, execution_cycles: int) -> List[int]:
    full_rounds = int(n_time_points) // int(execution_cycles)
    remainder = int(n_time_points) % int(execution_cycles)
    lengths = [int(execution_cycles)] * full_rounds
    if remainder > 0:
        lengths.append(remainder)
    if not lengths:
        lengths.append(int(n_time_points))
    return lengths


def has_tma_attack(attack_type: str, attack_type_map: Dict[int, str]) -> bool:
    return str(attack_type).upper() == "TMA" or any(str(v).upper() == "TMA" for v in attack_type_map.values())


def make_env(args: argparse.Namespace, seed: int, malicious_count: Optional[int] = None) -> NAEnvironment:
    malicious_count = int(args.malicious_count if malicious_count is None else malicious_count)
    malicious_indices: List[int] = []
    if malicious_count > 0:
        rng = np.random.default_rng(seed)
        malicious_indices = sorted(
            int(x) for x in rng.choice(args.n_na, size=min(malicious_count, args.n_na), replace=False)
        )
    attack_type_map = sample_node_level_attack_types(
        malicious_indices=malicious_indices,
        scenario_seed=seed,
        attack_type=args.attack_type,
        mixed_attack_enabled=bool(args.mixed_attack_enabled),
    )

    config = NAConfig(
        n_na=args.n_na,
        max_steps=args.steps_per_episode,
        selected_na_count=args.base_k,
        high_reputation_count=args.default_high,
        low_reputation_count=max(0, args.base_k - args.default_high),
        transactions_per_step=args.transactions_per_step,
        malicious_attack_enabled=malicious_count > 0,
        malicious_attack_indices=malicious_indices,
        malicious_attack_type=args.attack_type,
        malicious_attack_type_map=attack_type_map,
        enable_stain_memory=should_enable_stain_memory(args),
        random_seed=seed,
    )
    config.disable_taint_aware_risk_inputs = bool(getattr(args, "disable_taint_aware_risk_inputs", False))
    env = NAEnvironment(config)
    if has_tma_attack(args.attack_type, attack_type_map):
        expected_tx = int(np.ceil(float(args.execution_cycles) * float(args.transactions_per_step)))
        env.config.tma_expected_transactions_per_na = max(1, expected_tx)
    return env


def save_training_artifacts(
    output_dir: Path,
    agent: SchedulerAgent,
    actions: Sequence[SecurityLevelAction],
    history: List[Dict[str, object]],
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(agent.policy_net.state_dict(), str(output_dir / "scheduler_policy_net_state_dict.pth"))
    torch.save(agent.target_net.state_dict(), str(output_dir / "scheduler_target_net_state_dict.pth"))

    metadata = {
        "scheduler_mode": "security_level_ca_q",
        "state_dim": agent.state_dim,
        "per_ca_feature_dim": agent.state_dim,
        "n_na": agent.n_na,
        "action_dim": agent.action_dim,
        "security_action_dim": agent.action_dim,
        "ca_action_dim": agent.n_na,
        "actions": [action.__dict__ for action in actions],
        "args": vars(args),
        "resolved_enable_stain_memory": should_enable_stain_memory(args),
        "disable_taint_aware_risk_inputs": bool(getattr(args, "disable_taint_aware_risk_inputs", False)),
        "node_level_attack_weights": DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS if args.mixed_attack_enabled else None,
        "loss_count": len(agent.loss_history),
        "final_epsilon": agent.epsilon,
    }
    with open(output_dir / "scheduler_model_info.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(output_dir / "scheduler_training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if history:
        fieldnames = list(history[0].keys())
        with open(output_dir / "scheduler_training_history.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)


def _rolling_mean(values: Sequence[float], window: int, center: bool = False) -> pd.Series:
    return pd.Series(list(values), dtype="float64").rolling(
        window=max(1, int(window)),
        min_periods=1,
        center=center,
    ).mean()


def _rolling_std(values: Sequence[float], window: int, center: bool = False) -> pd.Series:
    return pd.Series(list(values), dtype="float64").rolling(
        window=max(1, int(window)),
        min_periods=1,
        center=center,
    ).std().fillna(0.0)


def plot_reward_by_malicious_ratio(
    df: pd.DataFrame,
    output_dir: Path,
    save_pdf: bool = False,
) -> None:
    required_columns = {"episode", "malicious_ratio", "avg_step_reward"}
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        print(f"Skip malicious-ratio reward plot; missing columns: {missing_columns}")
        return

    plot_df = df[["episode", "malicious_ratio", "avg_step_reward"]].dropna().copy()
    if plot_df.empty:
        print("Skip malicious-ratio reward plot; no reward rows available.")
        return

    axis_fontsize = 34
    tick_fontsize = 24
    legend_fontsize = 22

    fig, ax = plt.subplots(figsize=(13, 8))
    colors = plt.get_cmap("tab10")
    for color_idx, (ratio, group) in enumerate(plot_df.groupby("malicious_ratio", sort=True)):
        group = group.sort_values("episode")
        x_values = group["episode"].to_numpy(dtype=float)
        y_values = group["avg_step_reward"].to_numpy(dtype=float)
        window = min(20, max(1, len(group)))
        smoothed = _rolling_mean(y_values, window=window).to_numpy()
        color = colors(color_idx % 10)
        label = f"malicious_ratio={float(ratio):.2f}"
        ax.plot(x_values, y_values, color=color, alpha=0.18, linewidth=1.2, marker="o", markersize=2.5)
        ax.plot(x_values, smoothed, color=color, linewidth=3.2, label=f"{label} (window={window})")

    ax.set_xlabel("Episode", fontsize=axis_fontsize)
    ax.set_ylabel("Avg Step Reward", fontsize=axis_fontsize)
    ax.tick_params(axis="both", labelsize=tick_fontsize)
    ax.legend(loc="best", fontsize=legend_fontsize)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    png_path = output_dir / "scheduler_reward_by_malicious_ratio.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Scheduler malicious-ratio reward plot saved: {png_path}")
    pdf_path = output_dir / "scheduler_reward_by_malicious_ratio.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Scheduler malicious-ratio reward PDF saved: {pdf_path}")
    plt.close(fig)


def plot_malicious_rate_by_ratio(
    df: pd.DataFrame,
    output_dir: Path,
    save_pdf: bool = False,
) -> None:
    required_columns = {"episode", "malicious_ratio", "avg_selected_malicious_rate"}
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        print(f"Skip malicious-rate plot; missing columns: {missing_columns}")
        return

    plot_columns = ["episode", "malicious_ratio", "avg_selected_malicious_rate"]
    has_candidate_rate = "avg_candidate_pool_malicious_rate" in df.columns
    if has_candidate_rate:
        plot_columns.append("avg_candidate_pool_malicious_rate")
    plot_df = df[plot_columns].dropna(subset=["episode", "malicious_ratio", "avg_selected_malicious_rate"]).copy()
    if plot_df.empty:
        print("Skip malicious-rate plot; no malicious-rate rows available.")
        return

    axis_fontsize = 34
    tick_fontsize = 24
    legend_fontsize = 21

    fig, ax = plt.subplots(figsize=(13, 8))
    colors = plt.get_cmap("tab10")
    for color_idx, (ratio, group) in enumerate(plot_df.groupby("malicious_ratio", sort=True)):
        group = group.sort_values("episode")
        x_values = group["episode"].to_numpy(dtype=float)
        selected_values = group["avg_selected_malicious_rate"].to_numpy(dtype=float)
        window = min(20, max(1, len(group)))
        selected_smoothed = _rolling_mean(selected_values, window=window).to_numpy()
        color = colors(color_idx % 10)
        label = f"selected ratio={float(ratio):.2f}"
        ax.plot(x_values, selected_values, color=color, alpha=0.16, linewidth=1.2, marker="o", markersize=2.5)
        ax.plot(x_values, selected_smoothed, color=color, linewidth=3.2, label=f"{label} (window={window})")
        if has_candidate_rate:
            candidate_values = group["avg_candidate_pool_malicious_rate"].to_numpy(dtype=float)
            candidate_smoothed = _rolling_mean(candidate_values, window=window).to_numpy()
            ax.plot(
                x_values,
                candidate_smoothed,
                color=color,
                linewidth=2.4,
                linestyle="--",
                alpha=0.75,
                label=f"candidate ratio={float(ratio):.2f}",
            )

    ax.set_xlabel("Episode", fontsize=axis_fontsize)
    ax.set_ylabel("Malicious Rate", fontsize=axis_fontsize)
    ax.set_ylim(bottom=0.0)
    ax.tick_params(axis="both", labelsize=tick_fontsize)
    ax.legend(loc="best", ncol=2, fontsize=legend_fontsize)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    png_path = output_dir / "scheduler_malicious_rate_by_ratio.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Scheduler malicious-rate plot saved: {png_path}")
    pdf_path = output_dir / "scheduler_malicious_rate_by_ratio.pdf"
    fig.savefig(pdf_path, bbox_inches="tight")
    print(f"Scheduler malicious-rate PDF saved: {pdf_path}")
    plt.close(fig)

    summary_columns = [
        "malicious_ratio",
        "avg_selected_malicious_rate",
        "avg_candidate_pool_malicious_rate",
        "avg_step_reward",
    ]
    available_summary_columns = [column for column in summary_columns if column in df.columns]
    if "malicious_ratio" not in available_summary_columns:
        return
    tail_count = max(1, int(np.ceil(len(df) * 0.25)))
    tail_df = df.tail(tail_count)[available_summary_columns].dropna(subset=["malicious_ratio"])
    if tail_df.empty:
        print("Skip malicious-rate summary; no tail rows available.")
        return

    grouped = tail_df.groupby("malicious_ratio", sort=True)
    summary = grouped.size().rename("episode_count").to_frame()
    for column in (
        "avg_selected_malicious_rate",
        "avg_candidate_pool_malicious_rate",
        "avg_step_reward",
    ):
        if column in tail_df.columns:
            summary[f"{column}_mean"] = grouped[column].mean()
            summary[f"{column}_std"] = grouped[column].std().fillna(0.0)
    summary = summary.reset_index()
    csv_path = output_dir / "scheduler_malicious_rate_by_ratio_summary.csv"
    summary.to_csv(csv_path, index=False)
    print(f"Scheduler malicious-rate summary saved: {csv_path}")


def plot_scheduler_training_results(
    history: List[Dict[str, object]],
    agent: SchedulerAgent,
    output_dir: Path,
    save_pdf: bool = False,
) -> None:
    """Create a 3x3 training summary plot for Scheduler training."""
    if not history:
        print("No scheduler history available; skip training result plot.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history)
    episodes = df["episode"].to_numpy(dtype=float)

    plt.rcParams.update({
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11,
    })
    fig, axes = plt.subplots(3, 3, figsize=(24, 16))
    axes = axes.ravel()

    # 1. Step-level scheduler reward
    ax = axes[0]
    reward_steps = agent.step_reward_steps
    reward_history = agent.step_reward_history
    if reward_steps and reward_history and len(reward_steps) == len(reward_history):
        window = min(100, max(1, len(reward_history)))
        mean_vals = _rolling_mean(reward_history, window).to_numpy()
        std_vals = _rolling_std(reward_history, window).to_numpy()
        ax.fill_between(reward_steps, mean_vals - std_vals, mean_vals + std_vals,
                        color="royalblue", alpha=0.15, label="±1σ band")
        ax.plot(reward_steps, mean_vals, color="blue", linewidth=2,
                label=f"Smoothed Reward (window={window})")
        ax.set_xlabel("Training Steps")
    else:
        rewards = df["scheduler_reward"].to_numpy(dtype=float)
        window = min(20, max(1, len(rewards)))
        mean_vals = _rolling_mean(rewards, window, center=True).to_numpy()
        std_vals = _rolling_std(rewards, window, center=True).to_numpy()
        ax.fill_between(episodes, mean_vals - std_vals, mean_vals + std_vals,
                        color="royalblue", alpha=0.15, label="±1σ band")
        ax.plot(episodes, mean_vals, color="blue", linewidth=2,
                label=f"Smoothed Reward (window={window})")
        ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Mean reputation
    ax = axes[1]
    ax.plot(episodes, df["mean_reputation"], alpha=0.3, label="Raw Mean Reputation", color="lightgreen")
    window = min(20, max(1, len(df)))
    ax.plot(episodes, _rolling_mean(df["mean_reputation"], window, center=True),
            label=f"Smoothed Mean Reputation ({window})", color="darkgreen", linewidth=2)
    ax.set_title("Mean Reputation")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean Reputation")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Loss curve
    ax = axes[2]
    if agent.loss_history:
        loss_steps = agent.loss_steps if len(agent.loss_steps) == len(agent.loss_history) else list(range(len(agent.loss_history)))
        window = min(100, max(1, len(agent.loss_history) // 10))
        if window > 1:
            ax.plot(loss_steps, _rolling_mean(agent.loss_history, window), linewidth=2,
                    label=f"Smoothed Loss (window={window})")
        ax.plot(loss_steps, agent.loss_history, alpha=0.25, label="Raw Loss", color="gray")
        ax.set_xlabel("Training Steps")
        ax.set_ylabel("Huber Loss")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No Loss Data", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Loss Function Curve")
    ax.grid(True, alpha=0.3)

    # 4. Episode reward std over a 20-episode window
    ax = axes[3]
    rewards = df["scheduler_reward"].to_numpy(dtype=float)
    window = min(20, max(1, len(rewards)))
    reward_std = _rolling_std(rewards, window).to_numpy()
    ax.plot(episodes, reward_std, label=f"Reward Std ({window}-episode window)", color="green", alpha=0.4)
    ax.plot(episodes, _rolling_mean(reward_std, window, center=True), label="Smoothed Reward Std",
            color="darkgreen", linewidth=2)
    ax.set_title("Reward Standard Deviation (20-episode window)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward Std")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 5. Average step reward
    ax = axes[4]
    ax.plot(episodes, df["avg_step_reward"], label="Avg Step Reward", color="orange", alpha=0.25)
    window = min(20, max(1, len(df)))
    mean_vals = _rolling_mean(df["avg_step_reward"], window, center=True).to_numpy()
    std_vals = _rolling_std(df["avg_step_reward"], window, center=True).to_numpy()
    ax.fill_between(episodes, mean_vals - std_vals, mean_vals + std_vals,
                    color="orange", alpha=0.15, label="±1σ band")
    ax.plot(episodes, mean_vals, label="Smoothed Step Reward", color="darkorange", linewidth=2)
    ax.set_title("Average Step Reward")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg Step Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 6. Step reward volatility
    ax = axes[5]
    ax.plot(episodes, df["reward_std"], label="Step Reward Std Dev", color="red", alpha=0.35)
    ax.plot(episodes, _rolling_mean(df["reward_std"], window, center=True), label="Smoothed Std Dev",
            color="darkred", linewidth=2)
    ax.set_title("Step Reward Volatility (Std Dev)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward Standard Deviation")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 7. Scheduler Q range. Linear scale is deliberate: Q values may be negative.
    ax = axes[6]
    ax.plot(episodes, df["q_max"], label="Q Max", color="red", alpha=0.75)
    ax.plot(episodes, df["q_min"], label="Q Min", color="blue", alpha=0.75)
    ax.fill_between(episodes, df["q_min"].to_numpy(dtype=float), df["q_max"].to_numpy(dtype=float),
                    alpha=0.18, color="purple")
    ax.set_title("Q-Value Range (Min-Max)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Q-Value")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 8. Scheduler Q mean and std
    ax = axes[7]
    q_mean = df["q_mean"].to_numpy(dtype=float)
    q_std = df["q_std"].to_numpy(dtype=float)
    ax.plot(episodes, q_mean, label="Q Mean", color="purple", alpha=0.8)
    ax.fill_between(episodes, q_mean - q_std, q_mean + q_std, alpha=0.25,
                    color="purple", label="Q Mean ± Std")
    ax.set_title("Q-Value Mean and Std Dev")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Q-Value")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 9. Learning rate and epsilon
    ax1 = axes[8]
    lr_values = df["learning_rate"].to_numpy(dtype=float)
    eps_values = df["epsilon"].to_numpy(dtype=float)
    line1 = ax1.plot(episodes, lr_values, label="Learning Rate", color="orange", linewidth=2)
    ax1.set_title("AdamW Learning Rate & Epsilon")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Learning Rate", color="orange")
    ax1.set_yscale("log")
    ax1.tick_params(axis="y", labelcolor="orange")
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    line2 = ax2.plot(episodes, eps_values, label="Epsilon", color="purple", linewidth=2)
    ax2.set_ylabel("Epsilon", color="purple")
    ax2.tick_params(axis="y", labelcolor="purple")
    lines = line1 + line2
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="best")

    fig.tight_layout()
    png_path = output_dir / "scheduler_training_results.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"Scheduler training plot saved: {png_path}")
    if save_pdf:
        pdf_path = output_dir / "scheduler_training_results.pdf"
        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"Scheduler training PDF saved: {pdf_path}")
    plt.close(fig)
    plot_reward_by_malicious_ratio(df, output_dir, save_pdf=save_pdf)
    plot_malicious_rate_by_ratio(df, output_dir, save_pdf=save_pdf)


def train_scheduler(args: argparse.Namespace) -> Tuple[SchedulerAgent, List[Dict[str, object]]]:
    set_all_seeds(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    selector = FrozenSelector(Path(args.selector_checkpoint), device=device)

    actions = build_security_action_space(args.base_k, args.n_na)
    dummy_env = make_env(args, args.seed)
    dummy_risk = compute_risk_profile(dummy_env)
    state_dim = int(build_scheduler_state(dummy_env, dummy_risk).shape[1])
    agent = SchedulerAgent(
        state_dim=state_dim,
        actions=actions,
        n_na=args.n_na,
        device=device,
        lr=args.lr,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay_steps=args.epsilon_decay_steps,
        memory_size=args.memory_size,
        batch_size=args.batch_size,
        min_memory_size=args.min_memory_size,
        target_update=args.target_update,
        ca_slate_loss_weight=args.ca_slate_loss_weight,
        aux_label_weight=args.scheduler_aux_label_weight,
    )

    print(f"Frozen Selector loaded: {args.selector_checkpoint}")
    print(f"Scheduler device: {device}")
    print(f"Scheduler per-CA feature dim: {state_dim}, security action dim: {len(actions)}, ca action dim: {args.n_na}")
    print(f"Stain memory enabled: {should_enable_stain_memory(args)}")
    print(f"Taint-aware risk inputs disabled: {bool(getattr(args, 'disable_taint_aware_risk_inputs', False))}")
    preview_rounds = round_lengths(args.steps_per_episode, args.execution_cycles)
    preview_warmup_rounds = 1 if bool(args.warmup_first_round and len(preview_rounds) > 1) else 0
    effective_transitions_per_episode = max(0, len(preview_rounds) - preview_warmup_rounds)
    estimated_transitions = int(args.episodes) * effective_transitions_per_episode
    malicious_block_size = resolve_malicious_schedule_block_size(args)
    print(
        "Training protocol: "
        f"episodes={args.episodes}, steps_per_episode={args.steps_per_episode}, "
        f"execution_cycles={args.execution_cycles}, rounds_per_episode={len(preview_rounds)}, "
        f"warmup_rounds={preview_warmup_rounds}, "
        f"estimated_scheduler_transitions={estimated_transitions}"
    )
    print(
        "Optimization schedule: "
        f"epsilon_decay_rate={args.epsilon_episode_decay}, "
        f"lr_scheduler={args.lr_scheduler}, lr_warmup_ratio={args.lr_warmup_ratio}, "
        f"lr_min={args.lr_min if args.lr_min is not None else args.lr * 0.1}"
    )
    print(
        "Malicious schedule: "
        f"mode={args.malicious_schedule_mode}, block_size={malicious_block_size}"
    )

    history: List[Dict[str, object]] = []
    action_counter: Counter[int] = Counter()

    global_step = 0
    for ep in range(args.episodes):
        agent.update_epsilon_by_episode(ep, decay_rate=float(args.epsilon_episode_decay))
        agent.set_learning_rate(compute_episode_learning_rate(args, ep))
        episode_malicious_count = resolve_episode_malicious_count(args, ep)
        env = make_env(args, args.seed + ep, malicious_count=episode_malicious_count)
        env.reset()
        episode_round_lengths = round_lengths(args.steps_per_episode, args.execution_cycles)
        use_warmup_first_round = bool(args.warmup_first_round and len(episode_round_lengths) > 1)
        if use_warmup_first_round and getattr(env.config, "warmup_seed_history_pack", True):
            env.seed_warmup_reference_pack_all_nas()
        recent_success = 0.0
        recent_delay = 0.0

        ep_scheduler_reward = 0.0
        ep_env_reward = 0.0
        ep_malicious_rates: List[float] = []
        ep_success_rates: List[float] = []
        ep_delays: List[float] = []
        ep_weighted_success_rates: List[float] = []
        ep_weighted_delays: List[float] = []
        ep_ks: List[int] = []
        ep_losses: List[float] = []
        ep_step_rewards: List[float] = []
        ep_selected_malicious_rates: List[float] = []
        ep_candidate_pool_malicious_rates: List[float] = []
        ep_candidate_pool_ratios: List[float] = []
        ep_clean_candidate_pool_bonuses: List[float] = []
        ep_selected_stain_means: List[float] = []
        ep_selected_stain_p80s: List[float] = []
        ep_newly_exposed_malicious_ratios: List[float] = []
        ep_k_collapse_penalties: List[float] = []
        ep_candidate_pool_sizes: List[int] = []
        ep_security_levels: List[str] = []
        final_scheduler_state: Optional[np.ndarray] = None
        last_action_idx: Optional[int] = None

        done = False
        for round_idx, planned_cycles in enumerate(episode_round_lengths, start=1):
            warmup_mode = bool(use_warmup_first_round and round_idx == 1)
            if warmup_mode:
                for _ in range(int(planned_cycles)):
                    _, _, done, _ = env.warmup_prefill_step_all_nas()
                    if done:
                        break
                if done:
                    break
                continue

            env_state = env.get_state()
            risk_profile = compute_risk_profile(env)
            scheduler_state = build_scheduler_state(env, risk_profile)
            action_idx = agent.select_action(scheduler_state)
            last_action_idx = action_idx
            action_counter[action_idx] += 1
            action = actions[action_idx]
            selector_q_values = selector.q_values(env_state)
            scheduler_ca_q = agent.ca_q_values(scheduler_state)

            selected_nas, committee_meta = select_committee_from_scheduler_q(
                security_action=action,
                scheduler_ca_q=scheduler_ca_q,
                selector_q_values=selector_q_values,
                n_na=int(env.config.n_na),
            )
            assert selected_nas, "committee builder returned an empty committee"
            assert len(selected_nas) == len(set(selected_nas)), "committee contains duplicate NAs"
            assert all(0 <= idx < env.config.n_na for idx in selected_nas), "committee has invalid NA index"

            env.config.selected_na_count = int(len(selected_nas))
            candidate_indices = [int(idx) for idx in committee_meta.get("candidate_indices", [])]
            pre_stain_scores = np.asarray(getattr(env, "na_stain_scores", np.zeros(env.config.n_na)), dtype=np.float32).copy()
            if has_tma_attack(args.attack_type, getattr(env.config, "malicious_attack_type_map", {}) or {}):
                env.begin_tenure(selected_nas, planned_cycles=int(planned_cycles))

            cycle_env_rewards: List[float] = []
            cycle_success_rates: List[float] = []
            cycle_delays: List[float] = []
            cycle_weighted_success: List[float] = []
            cycle_weighted_delay: List[float] = []
            info: Dict[str, object] = {
                "selected_nas": selected_nas,
                "malicious_selected": [idx for idx in selected_nas if idx in getattr(env, "malicious_nas", set())],
            }
            selected_arr = np.asarray(selected_nas, dtype=int)
            for _ in range(int(planned_cycles)):
                _, env_reward, done, info = env.step(selected_nas)
                assert len(selected_nas) == int(env.config.selected_na_count), "env selected count mismatch"
                weighted_success_rates, weighted_delay_levels = env._calculate_weighted_metrics()
                cycle_env_rewards.append(float(env_reward))
                cycle_success_rates.append(float(info.get("success_rate", 0.0)))
                cycle_delays.append(normalize_latency(info.get("avg_latency", 0.0)))
                cycle_weighted_success.append(float(np.mean(weighted_success_rates[selected_arr])))
                cycle_weighted_delay.append(float(np.mean(weighted_delay_levels[selected_arr])))
                if done:
                    break

            selected_weighted_success = float(np.mean(cycle_weighted_success)) if cycle_weighted_success else 0.0
            selected_weighted_delay = float(np.mean(cycle_weighted_delay)) if cycle_weighted_delay else 0.0
            avg_env_reward = float(np.mean(cycle_env_rewards)) if cycle_env_rewards else 0.0
            avg_success = float(np.mean(cycle_success_rates)) if cycle_success_rates else 0.0
            avg_delay = float(np.mean(cycle_delays)) if cycle_delays else 0.0
            selected_malicious_rate = float(
                len([idx for idx in selected_nas if idx in getattr(env, "malicious_nas", set())])
                / max(1, len(selected_nas))
            )
            post_stain_scores = np.asarray(getattr(env, "na_stain_scores", np.zeros(env.config.n_na)), dtype=np.float32).copy()
            security_metrics = compute_security_selection_metrics(
                env=env,
                candidate_indices=candidate_indices,
                selected_indices=selected_nas,
                security_action=action,
                base_k=int(args.base_k),
                pre_stain_scores=pre_stain_scores,
                post_stain_scores=post_stain_scores,
            )
            scheduler_reward = compute_scheduler_reward(
                security_metrics=security_metrics,
                selected_malicious_rate_weight=float(args.selected_malicious_rate_weight),
                candidate_malicious_rate_weight=float(args.candidate_malicious_rate_weight),
                selected_stain_mean_weight=float(args.selected_stain_mean_weight),
                selected_stain_p80_weight=float(args.selected_stain_p80_weight),
                malicious_detection_weight=float(args.malicious_detection_weight),
                k_collapse_penalty_weight=float(args.k_collapse_penalty_weight),
                candidate_pool_retention_weight=float(args.candidate_pool_retention_weight),
            )

            next_risk_profile = compute_risk_profile(env)
            recent_success = avg_success
            recent_delay = avg_delay
            next_scheduler_state = build_scheduler_state(env, next_risk_profile)
            agent.store(
                scheduler_state,
                action_idx,
                scheduler_reward,
                next_scheduler_state,
                done,
                candidate_indices=candidate_indices,
                selected_indices=selected_nas,
                normal_labels=normal_labels_from_env(env),
            )
            loss = agent.update()
            if loss is not None:
                ep_losses.append(loss)

            selected = info.get("selected_nas", []) or selected_nas
            malicious_selected = info.get("malicious_selected", []) or [
                idx for idx in selected if idx in getattr(env, "malicious_nas", set())
            ]
            mal_rate = len(malicious_selected) / max(1, len(selected))

            ep_scheduler_reward += scheduler_reward
            ep_env_reward += float(np.sum(cycle_env_rewards)) if cycle_env_rewards else 0.0
            ep_step_rewards.append(float(scheduler_reward))
            ep_malicious_rates.append(float(mal_rate))
            ep_success_rates.append(avg_success)
            ep_delays.append(avg_delay)
            ep_weighted_success_rates.append(selected_weighted_success)
            ep_weighted_delays.append(selected_weighted_delay)
            ep_ks.append(len(selected_nas))
            ep_selected_malicious_rates.append(float(selected_malicious_rate))
            ep_candidate_pool_malicious_rates.append(float(security_metrics["candidate_pool_malicious_rate"]))
            ep_candidate_pool_ratios.append(float(security_metrics["candidate_pool_ratio"]))
            ep_clean_candidate_pool_bonuses.append(float(security_metrics["clean_candidate_pool_bonus"]))
            ep_selected_stain_means.append(float(security_metrics["selected_stain_mean"]))
            ep_selected_stain_p80s.append(float(security_metrics["selected_stain_p80"]))
            ep_newly_exposed_malicious_ratios.append(float(security_metrics["newly_exposed_malicious_ratio"]))
            ep_k_collapse_penalties.append(float(security_metrics["k_collapse_penalty"]))
            ep_candidate_pool_sizes.append(int(committee_meta.get("candidate_pool_count", 0)))
            ep_security_levels.append(str(action.name))
            global_step += 1
            agent.step_reward_history.append(float(scheduler_reward))
            agent.step_reward_steps.append(global_step)
            final_scheduler_state = next_scheduler_state
            env.config.selected_na_count = int(args.base_k)

            if done:
                break

        if final_scheduler_state is None:
            risk_profile = compute_risk_profile(env)
            final_scheduler_state = build_scheduler_state(env, risk_profile)
        q_stats = agent.q_stats(final_scheduler_state)
        learning_rate = agent.current_learning_rate()
        agent.lr_history.append(learning_rate)
        agent.epsilon_history.append(agent.epsilon)
        episode_steps = max(1, len(ep_step_rewards))
        row = {
            "episode": ep + 1,
            "global_step": global_step,
            "total_steps": global_step,
            "malicious_count": int(episode_malicious_count),
            "malicious_ratio": float(episode_malicious_count / max(1, int(args.n_na))),
            "enable_stain_memory": bool(env.config.enable_stain_memory),
            "mixed_attack_enabled": bool(args.mixed_attack_enabled),
            "warmup_first_round": bool(use_warmup_first_round),
            "execution_cycles": int(args.execution_cycles),
            "scheduler_reward": ep_scheduler_reward,
            "reward": ep_scheduler_reward,
            "env_reward": ep_env_reward,
            "mean_reputation": float(np.mean(env.na_reputations)),
            "avg_selected_k": float(np.mean(ep_ks)) if ep_ks else 0.0,
            "avg_malicious_selection_rate": float(np.mean(ep_malicious_rates)) if ep_malicious_rates else 0.0,
            "avg_success_rate": float(np.mean(ep_success_rates)) if ep_success_rates else 0.0,
            "avg_delay": float(np.mean(ep_delays)) if ep_delays else 0.0,
            "avg_weighted_success_rate": float(np.mean(ep_weighted_success_rates)) if ep_weighted_success_rates else 0.0,
            "avg_weighted_delay": float(np.mean(ep_weighted_delays)) if ep_weighted_delays else 0.0,
            "avg_step_reward": float(ep_scheduler_reward / episode_steps),
            "reward_std": float(np.std(ep_step_rewards)) if ep_step_rewards else 0.0,
            "avg_effective_k_ratio": float(np.mean([k / max(1, int(args.base_k)) for k in ep_ks])) if ep_ks else 0.0,
            "avg_selected_malicious_rate": float(np.mean(ep_selected_malicious_rates)) if ep_selected_malicious_rates else 0.0,
            "avg_candidate_pool_malicious_rate": float(np.mean(ep_candidate_pool_malicious_rates)) if ep_candidate_pool_malicious_rates else 0.0,
            "avg_candidate_pool_ratio": float(np.mean(ep_candidate_pool_ratios)) if ep_candidate_pool_ratios else 0.0,
            "avg_clean_candidate_pool_bonus": float(np.mean(ep_clean_candidate_pool_bonuses)) if ep_clean_candidate_pool_bonuses else 0.0,
            "avg_selected_stain_mean": float(np.mean(ep_selected_stain_means)) if ep_selected_stain_means else 0.0,
            "avg_selected_stain_p80": float(np.mean(ep_selected_stain_p80s)) if ep_selected_stain_p80s else 0.0,
            "avg_newly_exposed_malicious_ratio": float(np.mean(ep_newly_exposed_malicious_ratios)) if ep_newly_exposed_malicious_ratios else 0.0,
            "avg_k_collapse_penalty": float(np.mean(ep_k_collapse_penalties)) if ep_k_collapse_penalties else 0.0,
            "avg_candidate_pool_k": float(np.mean(ep_candidate_pool_sizes)) if ep_candidate_pool_sizes else 0.0,
            "security_action_distribution": json.dumps(dict(Counter(ep_security_levels))),
            "q_mean": q_stats["q_mean"],
            "q_max": q_stats["q_max"],
            "q_min": q_stats["q_min"],
            "q_std": q_stats["q_std"],
            "ca_q_mean": q_stats["ca_q_mean"],
            "ca_q_max": q_stats["ca_q_max"],
            "ca_q_min": q_stats["ca_q_min"],
            "ca_q_std": q_stats["ca_q_std"],
            "learning_rate": learning_rate,
            "epsilon": agent.epsilon,
            "memory_size": len(agent.memory),
            "updates": agent.learn_step,
            "avg_loss": float(np.mean(ep_losses)) if ep_losses else "",
            "last_action": actions[last_action_idx].__dict__ if last_action_idx is not None else {},
        }
        history.append(row)

        if (ep + 1) % args.log_interval == 0 or ep == 0 or ep == args.episodes - 1:
            print(
                f"Episode {ep + 1}/{args.episodes} "
                f"sched_reward={ep_scheduler_reward:.3f} "
                f"env_reward={ep_env_reward:.3f} "
                f"mal_count={episode_malicious_count} "
                f"avgK={row['avg_selected_k']:.2f} "
                f"mal={row['avg_malicious_selection_rate']:.3f} "
                f"succ={row['avg_success_rate']:.3f} "
                f"delay={row['avg_delay']:.3f} "
                f"eps={agent.epsilon:.3f} "
                f"updates={agent.learn_step}"
            )

    save_training_artifacts(Path(args.output_dir), agent, actions, history, args)
    with open(Path(args.output_dir) / "scheduler_action_distribution.json", "w", encoding="utf-8") as f:
        json.dump({
            actions[int(k)].name if 0 <= int(k) < len(actions) else str(k): v
            for k, v in sorted(action_counter.items())
        }, f, indent=2)
    if args.plot_results:
        plot_scheduler_training_results(history, agent, Path(args.output_dir), save_pdf=args.plot_pdf)
    return agent, history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Agent_Scheduler with a frozen Agent_Selector.")
    parser.add_argument("--selector_checkpoint", default=str(selector_policy_path(SELECTOR_FULL)))
    parser.add_argument("--output_dir", default=str(SCHEDULER_FULL))
    parser.add_argument("--device", default=None, help="Torch device, e.g. cpu, cuda, cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_na", type=int, default=20)
    parser.add_argument("--base_k", type=int, default=5)
    parser.add_argument("--min_k", type=int, default=1,
                        help="Legacy compatibility option; security-level scheduler ignores min_k.")
    parser.add_argument("--default_high", type=int, default=3)
    parser.add_argument("--transactions_per_step", type=int, default=1)
    parser.add_argument("--malicious_count", type=int, default=4)
    parser.add_argument("--malicious_counts", type=int, nargs="+", default=None,
                        help="Episode-level malicious CA count grid. Overrides --malicious_ratios when set.")
    parser.add_argument("--malicious_ratios", type=float, nargs="+", default=[0.10, 0.20, 0.30, 0.40, 0.50],
                        help="Episode-level malicious CA ratio grid used to train risk-aware scheduling.")
    parser.add_argument("--malicious_schedule_mode", default="cycle", choices=["block", "cycle"],
                        help="How to schedule malicious ratios across episodes. block groups ratios; cycle rotates every episode.")
    parser.add_argument("--malicious_block_size", type=int, default=None,
                        help="Episodes per malicious-count block. Default evenly divides episodes across the count grid.")
    parser.add_argument("--attack_type", default="TMA", choices=["OSA", "TMA", "ME", "OOA"])
    parser.set_defaults(mixed_attack_enabled=True, warmup_first_round=True)
    parser.add_argument("--mixed_attack_enabled", dest="mixed_attack_enabled", action="store_true",
                        help="Use node-level mixed attacks with the evaluation attack weights.")
    parser.add_argument("--no_mixed_attack", dest="mixed_attack_enabled", action="store_false",
                        help="Use a single attack type for all malicious CAs.")
    parser.add_argument("--enable_stain_memory", dest="enable_stain_memory", action="store_true", default=None,
                        help="Enable stain-memory risk penalty in the training environment.")
    parser.add_argument("--disable_stain_memory", dest="enable_stain_memory", action="store_false",
                        help="Disable stain-memory risk penalty even when attack_type is TMA.")
    parser.add_argument("--disable_taint_aware_risk_inputs", action="store_true",
                        help="Zero Scheduler taint-aware risk inputs for ablation: stain, failure, delay, anomaly, and estimated malicious flags.")
    parser.add_argument("--episodes", type=int, default=800)
    parser.add_argument("--steps_per_episode", type=int, default=200)
    parser.add_argument("--execution_cycles", type=int, default=50,
                        help="Number of environment cycles per scheduler tenure decision.")
    parser.add_argument("--warmup_first_round", dest="warmup_first_round", action="store_true",
                        help="Use the first tenure round as all-CA warmup when an episode has multiple rounds.")
    parser.add_argument("--no_warmup_first_round", dest="warmup_first_round", action="store_false",
                        help="Disable the warmup tenure round.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr_scheduler", default="cosine", choices=["cosine", "none"],
                        help="Episode-level learning-rate schedule. cosine uses 5%% warm-up then cosine annealing.")
    parser.add_argument("--lr_min", type=float, default=None,
                        help="Minimum learning rate for cosine decay. Default follows train_selector_full.py: lr * 0.1.")
    parser.add_argument("--lr_warmup_ratio", type=float, default=0.05,
                        help="Warm-up episode ratio for cosine learning-rate schedule.")
    parser.add_argument("--lr_decay_start_ratio", type=float, default=0.7,
                        help="Legacy option kept for compatibility; cosine now uses warm-up + full cosine annealing.")
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon_start", type=float, default=1.0)
    parser.add_argument("--epsilon_end", type=float, default=0.05)
    parser.add_argument("--epsilon_decay_steps", type=int, default=1000)
    parser.add_argument("--epsilon_episode_decay", type=float, default=0.97,
                        help="Episode-wise epsilon exponential decay rate, matching train_selector_full.py.")
    parser.add_argument("--memory_size", type=int, default=20000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--min_memory_size", type=int, default=512)
    parser.add_argument("--target_update", type=int, default=100)
    parser.add_argument("--high_ratios", type=float, nargs="+", default=None,
                        help="Legacy compatibility option; security-level scheduler ignores high ratios.")
    parser.add_argument("--selected_malicious_rate_weight", type=float, default=5.0,
                        help="Penalty weight for malicious CA ratio in the final selected committee.")
    parser.add_argument("--candidate_malicious_rate_weight", type=float, default=2.0,
                        help="Penalty weight for malicious CA ratio in the scheduler candidate pool.")
    parser.add_argument("--selected_stain_mean_weight", type=float, default=1.0,
                        help="Penalty weight for average stain score among selected CAs.")
    parser.add_argument("--selected_stain_p80_weight", type=float, default=0.5,
                        help="Penalty weight for p80 stain score among selected CAs.")
    parser.add_argument("--malicious_detection_weight", type=float, default=0.0,
                        help="Reward weight for newly exposed malicious CAs after selection; "
                             "default is off for avoidance-focused training. Set >0 for trap/detection experiments.")
    parser.add_argument("--k_collapse_penalty_weight", type=float, default=0.3,
                        help="Penalty weight that discourages always choosing the smallest security K.")
    parser.add_argument("--candidate_pool_retention_weight", type=float, default=0.15,
                        help="Small availability reward for retaining a larger candidate pool when its malicious ratio is low.")
    parser.add_argument("--ca_slate_loss_weight", type=float, default=0.5,
                        help="Loss weight for slate-Q approximation on selected CA safety scores.")
    parser.add_argument("--scheduler_aux_label_weight", type=float, default=0.1,
                        help="Auxiliary oracle-label loss weight for CA safety scoring during training.")
    parser.add_argument("--log_interval", type=int, default=10)
    parser.set_defaults(plot_results=True)
    parser.add_argument("--plot_results", dest="plot_results", action="store_true",
                        help="Generate scheduler_training_results.png after training (default).")
    parser.add_argument("--no_plot_results", dest="plot_results", action="store_false",
                        help="Disable training result plot generation.")
    parser.add_argument("--plot_pdf", action="store_true",
                        help="Also save scheduler_training_results.pdf.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_scheduler(args)
    print(f"Scheduler artifacts saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
