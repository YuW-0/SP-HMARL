#!/usr/bin/env python3
"""Evaluate RL Scheduler against fixed and rule-based scheduler baselines.

The evaluation protocol mirrors the counterfactual ablation setup in
``baseline_methods/main.py``: paired scenario seeds, malicious-ratio grid,
node-level mixed attacks, warmup round, and post-warmup metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
BASELINE_DIR = PROJECT_ROOT / "baseline_methods"
for path in (SRC_DIR, BASELINE_DIR, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from model_paths import (  # noqa: E402
    SELECTOR_FULL,
    SCHEDULER_FULL,
    selector_policy_path,
    scheduler_policy_path,
    scheduler_info_path,
)

from environment import NAConfig, NAEnvironment  # noqa: E402
from train_scheduler_agent import (  # noqa: E402
    FILTER_LEVELS,
    FrozenSelector,
    SchedulerAction,
    SchedulerAgent,
    SecurityLevelAction,
    build_security_action_space,
    build_committee,
    build_scheduler_state,
    compute_action_risk_metrics,
    compute_risk_profile,
    compute_security_selection_metrics,
    normalize_latency,
    select_committee_from_scheduler_q,
)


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


STRATEGIES = ("fixed_selector", "rule_dsea_selector", "rl_scheduler_selector")
SCHEDULER_SECURITY_LEVELS = ("lockdown", "strict", "normal", "audit")
SCHEDULER_SECURITY_SCORES = {
    "lockdown": 4.0,
    "strict": 3.0,
    "normal": 2.0,
    "audit": 1.0,
}
DEFAULT_ABLATION_SEEDS = [42, 123, 456, 789, 1024, 2048, 3090, 4096, 5555, 6174]
DEFAULT_MALICIOUS_RATIOS = [0.10, 0.20, 0.30, 0.40, 0.50]
DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS = {
    "TMA": 0.60,
    "ME": 0.15,
    "OSA": 0.15,
    "OOA": 0.10,
}
METRIC_KEYS = [
    "malicious_na_selection_count",
    "malicious_na_selection_rate",
    "malicious_na_exposure_per_step",
    "avg_delay_level",
    "reputation_change",
    "avg_success_rate",
    "total_selections",
    "transaction_count",
    "avg_selected_k",
    "candidate_pool_malicious_rate",
    "avg_selected_stain_mean",
    "avg_selected_stain_p80",
    "avg_final_k",
    "newly_exposed_malicious_ratio",
]


def set_all_seeds(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def parse_seed_args(seed_values: Sequence[int] | None, seed_start: int, seed_count: int) -> List[int]:
    if seed_values:
        return [int(seed) for seed in seed_values]
    if seed_count > 0:
        return [int(seed_start + i) for i in range(int(seed_count))]
    return DEFAULT_ABLATION_SEEDS.copy()


def malicious_counts_from_ratios(n_na: int, ratios: Sequence[float]) -> List[int]:
    return sorted({int(round(int(n_na) * float(ratio))) for ratio in ratios})


def resolve_scenario_seed(base_seed: int, n_na: int, repeat_id: int) -> int:
    # Matches main.py fixed scenario seed policy: no malicious_count term.
    return int(base_seed) + int(n_na) * 100000 + int(repeat_id) * 1000003


def compute_malicious_order(n_na: int, scenario_seed: int) -> List[int]:
    rng = np.random.RandomState(int(scenario_seed))
    return [int(x) for x in rng.permutation(int(n_na)).tolist()]


def sample_node_level_attack_types(
    malicious_indices: Sequence[int],
    scenario_seed: int,
    attack_type: str,
    mixed_attack_enabled: bool,
    weights: Optional[Dict[str, float]] = None,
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

    dist = (weights or DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS).copy()
    probs = np.asarray([max(0.0, float(dist.get(name, 0.0))) for name in allowed_types], dtype=float)
    prob_sum = float(np.sum(probs))
    if prob_sum <= 0.0:
        probs = np.asarray([DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS[name] for name in allowed_types], dtype=float)
        prob_sum = float(np.sum(probs))
    probs = probs / prob_sum

    rng = np.random.RandomState(int(scenario_seed) + 7919)
    sampled = rng.choice(np.asarray(allowed_types, dtype=object), size=len(indices), p=probs)
    return {int(idx): str(sampled_type) for idx, sampled_type in zip(indices, sampled)}


def make_eval_env(
    args: argparse.Namespace,
    scenario_seed: int,
    malicious_indices: Optional[Sequence[int]] = None,
    malicious_attack_type_map: Optional[Dict[int, str]] = None,
    enable_stain_memory: bool = False,
) -> NAEnvironment:
    malicious_indices = [int(x) for x in (malicious_indices or [])]
    config = NAConfig(
        n_na=int(args.n_na),
        max_steps=int(args.n_time_points),
        selected_na_count=int(args.base_k),
        high_reputation_count=int(args.default_high),
        low_reputation_count=max(0, int(args.base_k) - int(args.default_high)),
        transactions_per_step=int(args.transactions_per_step),
        malicious_attack_enabled=bool(malicious_indices),
        malicious_attack_indices=malicious_indices.copy(),
        malicious_attack_type=str(args.attack_type),
        malicious_attack_type_map=dict(malicious_attack_type_map or {}),
        enable_stain_memory=bool(enable_stain_memory),
        random_seed=int(scenario_seed),
    )
    env = NAEnvironment(config)
    if str(args.attack_type).upper() == "TMA" or any(
        str(v).upper() == "TMA" for v in (malicious_attack_type_map or {}).values()
    ):
        expected_tx = int(np.ceil(float(args.execution_cycles) * float(args.transactions_per_step)))
        env.config.tma_expected_transactions_per_na = max(1, expected_tx)
    return env


def load_scheduler_agent(args: argparse.Namespace, device: torch.device) -> Tuple[SchedulerAgent, List[SecurityLevelAction]]:
    info_path = Path(args.scheduler_model_info)
    if info_path.is_file():
        with open(info_path, encoding="utf-8") as f:
            model_info = json.load(f)
        if model_info.get("scheduler_mode") != "security_level_ca_q":
            raise ValueError(
                "Scheduler checkpoint metadata is not security_level_ca_q. "
                "Retrain train_scheduler_agent.py with the security-level CA-Q design before evaluating."
            )
        actions = [
            SecurityLevelAction(
                name=str(row["name"]),
                final_k=int(row["final_k"]),
                candidate_pool_k=int(row["candidate_pool_k"]),
            )
            for row in model_info.get("actions", [])
        ]
        action_names = [action.name for action in actions]
        if action_names != ["lockdown", "strict", "normal", "audit"]:
            raise ValueError(
                "Scheduler checkpoint metadata has unexpected security actions. "
                f"Expected ['lockdown', 'strict', 'normal', 'audit'], got={action_names}."
            )
        state_dim = int(model_info.get("per_ca_feature_dim", model_info.get("state_dim", 8)))
        n_na = int(model_info.get("n_na", args.n_na))
    else:
        actions = build_security_action_space(args.base_k, args.n_na)
        dummy_env = make_eval_env(args, args.seed_start, [])
        dummy_env.reset()
        state_dim = int(build_scheduler_state(dummy_env, compute_risk_profile(dummy_env)).shape[1])
        n_na = int(args.n_na)

    if not actions:
        actions = build_security_action_space(args.base_k, args.n_na)

    agent = SchedulerAgent(
        state_dim=state_dim,
        actions=actions,
        n_na=n_na,
        device=device,
        lr=args.lr,
        gamma=args.gamma,
        epsilon_start=0.0,
        epsilon_end=0.0,
        epsilon_decay_steps=1,
        memory_size=1,
        batch_size=1,
        min_memory_size=1,
        target_update=1,
    )
    checkpoint = Path(args.scheduler_checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Scheduler checkpoint not found: {checkpoint}")
    try:
        state_dict = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(str(checkpoint), map_location="cpu")
    agent.policy_net.load_state_dict(state_dict)
    agent.target_net.load_state_dict(state_dict)
    agent.policy_net.eval()
    agent.target_net.eval()
    for param in agent.policy_net.parameters():
        param.requires_grad = False
    return agent, actions


def greedy_scheduler_action(
    agent: SchedulerAgent,
    actions: Sequence[SecurityLevelAction],
    scheduler_state: np.ndarray,
) -> Tuple[int, SecurityLevelAction]:
    with torch.no_grad():
        state_t = torch.as_tensor(scheduler_state, dtype=torch.float32, device=agent.device).unsqueeze(0)
        security_q, _ = agent.policy_net(state_t)
        action_idx = int(torch.argmax(security_q.squeeze(0)).item())
    return action_idx, actions[action_idx]


def rule_dsea_action(risk_profile: Dict[str, object]) -> SchedulerAction:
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


def with_fixed_committee_shape(action: SchedulerAction, args: argparse.Namespace) -> SchedulerAction:
    return SchedulerAction(
        k=int(args.base_k),
        high_ratio=float(args.default_high / max(1, args.base_k)),
        filter_level=str(action.filter_level),
    )


def top_by_q(indices: Iterable[int], q_values: np.ndarray, count: int) -> List[int]:
    ranked = sorted((int(i) for i in indices), key=lambda idx: float(q_values[idx]), reverse=True)
    return ranked[: max(0, min(int(count), len(ranked)))]


def build_fixed_committee(
    env: NAEnvironment,
    selector: FrozenSelector,
    env_state: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[List[int], Dict[str, object]]:
    """Fixed-K baseline: no DSEA tier, no adaptive K, no safe-candidate filter."""
    q_values = selector.q_values(env_state)
    reputations = np.asarray(env.na_reputations, dtype=np.float32)
    high_indices = np.where(reputations >= float(env.config.reputation_threshold))[0].astype(int).tolist()
    low_indices = np.where(reputations < float(env.config.reputation_threshold))[0].astype(int).tolist()

    target_k = min(int(args.base_k), int(env.config.n_na))
    target_high = int(np.clip(int(args.default_high), 0, target_k))
    target_low = target_k - target_high

    selected: List[int] = []
    selected.extend(top_by_q(high_indices, q_values, target_high))
    selected_set = set(selected)
    selected.extend(top_by_q((idx for idx in low_indices if idx not in selected_set), q_values, target_low))
    selected_set = set(selected)
    if len(selected) < target_k:
        selected.extend(top_by_q((idx for idx in range(env.config.n_na) if idx not in selected_set), q_values, target_k - len(selected)))
    selected = list(dict.fromkeys(int(idx) for idx in selected))[:target_k]

    actual_high = int(sum(1 for idx in selected if env.na_reputations[idx] >= env.config.reputation_threshold))
    actual_low = int(len(selected) - actual_high)
    return selected, {
        "target_k": int(target_k),
        "effective_k": int(len(selected)),
        "target_high": int(target_high),
        "target_low": int(target_low),
        "actual_high": actual_high,
        "actual_low": actual_low,
        "safe_candidate_count": int(env.config.n_na),
        "safe_candidate_ratio": 1.0,
        "rejected_count": 0,
        "rejected_ratio": 0.0,
        "normal_rejected_ratio": 0.0,
        "malicious_filtered_ratio": 0.0,
        "filter_level": "none",
        "high_ratio": float(target_high / max(1, target_k)),
        "fixed_k_no_safety_filter": True,
    }


def select_action_for_strategy(
    strategy: str,
    agent: SchedulerAgent,
    actions: Sequence[SecurityLevelAction],
    env: NAEnvironment,
    risk_profile: Dict[str, object],
    recent_success: float,
    recent_delay: float,
    prev_k: int,
    prev_filter_idx: int,
    args: argparse.Namespace,
) -> Tuple[int, SchedulerAction | SecurityLevelAction]:
    if strategy == "fixed_selector":
        return -1, SchedulerAction(k=int(args.base_k), high_ratio=float(args.default_high / max(1, args.base_k)), filter_level="none")
    if strategy == "rule_dsea_selector":
        return -1, rule_dsea_action(risk_profile)
    if strategy == "rl_scheduler_selector":
        scheduler_state = build_scheduler_state(env, risk_profile)
        action_idx, action = greedy_scheduler_action(agent, actions, scheduler_state)
        return action_idx, action
    raise ValueError(f"Unknown strategy: {strategy}")


def round_lengths(n_time_points: int, execution_cycles: int) -> List[int]:
    full_rounds = int(n_time_points) // int(execution_cycles)
    remainder = int(n_time_points) % int(execution_cycles)
    lengths = [int(execution_cycles)] * full_rounds
    if remainder > 0:
        lengths.append(remainder)
    return lengths


def run_one_strategy(
    strategy: str,
    malicious_count: int,
    repeat_id: int,
    scenario_seed: int,
    malicious_indices: Sequence[int],
    malicious_attack_type_map: Dict[int, str],
    selector: FrozenSelector,
    agent: SchedulerAgent,
    actions: Sequence[SecurityLevelAction],
    args: argparse.Namespace,
) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
    set_all_seeds(scenario_seed)
    has_tma_attack = (
        str(args.attack_type).upper() == "TMA"
        or any(str(v).upper() == "TMA" for v in malicious_attack_type_map.values())
    )
    enable_stain_memory = bool(strategy == "rl_scheduler_selector" and has_tma_attack)
    env = make_eval_env(
        args,
        scenario_seed,
        malicious_indices,
        malicious_attack_type_map,
        enable_stain_memory=enable_stain_memory,
    )
    env.reset()
    if getattr(env.config, "warmup_seed_history_pack", True):
        env.seed_warmup_reference_pack_all_nas()

    malicious_set = sorted(int(x) for x in getattr(env, "malicious_nas", set()))
    filter_to_idx = {name: idx for idx, name in enumerate(FILTER_LEVELS.keys())}
    none_filter_idx = len(filter_to_idx)
    prev_k = int(args.base_k)
    prev_filter_idx = filter_to_idx["loose"]
    recent_success = 0.0
    recent_delay = 0.0
    current_time_point = 0
    initial_reputation_sum = float(np.sum(env.na_reputations))
    warmup_end_reputation_sum: Optional[float] = None
    step_rows: List[Dict[str, object]] = []
    round_rows: List[Dict[str, object]] = []

    for round_idx, planned_cycles in enumerate(round_lengths(args.n_time_points, args.execution_cycles), start=1):
        warmup_mode = bool(args.warmup_first_round and round_idx == 1)
        env_state = env.get_state()
        risk_profile = compute_risk_profile(env)
        pre_round_stain = np.asarray(getattr(env, "na_stain_scores", np.zeros(env.config.n_na)), dtype=np.float32).copy()
        if warmup_mode:
            action_idx = -1
            action = SchedulerAction(k=int(env.config.n_na), high_ratio=1.0, filter_level="warmup")
            selected_nas = list(range(int(env.config.n_na)))
            committee_meta: Dict[str, object] = {
                "target_k": int(env.config.n_na),
                "effective_k": int(env.config.n_na),
                "target_high": 0,
                "target_low": 0,
                "actual_high": 0,
                "actual_low": 0,
                "safe_candidate_count": int(env.config.n_na),
                "safe_candidate_ratio": 1.0,
                "rejected_count": 0,
                "rejected_ratio": 0.0,
                "normal_rejected_ratio": 0.0,
                "safe_pool_malicious_rate": float(len(malicious_set) / max(1, int(env.config.n_na))),
                "malicious_remaining_ratio": 1.0 if malicious_set else 0.0,
                "malicious_filtered_ratio": 0.0 if malicious_set else 1.0,
                "filter_level": "warmup",
                "high_ratio": 1.0,
            }
        else:
            if strategy == "fixed_selector":
                action_idx = -1
                action = SchedulerAction(k=int(args.base_k), high_ratio=float(args.default_high / max(1, args.base_k)), filter_level="none")
                selected_nas, committee_meta = build_fixed_committee(env, selector, env_state, args)
            elif strategy == "rule_dsea_selector":
                action_idx = -1
                action = rule_dsea_action(risk_profile)
                selected_nas, committee_meta = build_committee(env, selector, env_state, action, risk_profile)
                action_risk_metrics = compute_action_risk_metrics(
                    risk_profile,
                    action,
                    int(args.base_k),
                    malicious_indices=malicious_set,
                )
                committee_meta.update({
                    "safe_pool_malicious_rate": float(action_risk_metrics["safe_pool_malicious_rate"]),
                    "malicious_remaining_ratio": float(action_risk_metrics["malicious_remaining_ratio"]),
                    "malicious_filtered_ratio": float(action_risk_metrics["malicious_filtered_ratio"]),
                    "normal_rejected_ratio": float(action_risk_metrics["normal_rejected_ratio"]),
                })
            else:
                scheduler_state = build_scheduler_state(env, risk_profile)
                action_idx, action = greedy_scheduler_action(agent, actions, scheduler_state)
                selector_q_values = selector.q_values(env_state)
                scheduler_ca_q = agent.ca_q_values(scheduler_state)
                selected_nas, committee_meta = select_committee_from_scheduler_q(
                    security_action=action,
                    scheduler_ca_q=scheduler_ca_q,
                    selector_q_values=selector_q_values,
                    n_na=int(env.config.n_na),
                )
                security_metrics = compute_security_selection_metrics(
                    env=env,
                    candidate_indices=committee_meta.get("candidate_indices", []),
                    selected_indices=selected_nas,
                    security_action=action,
                    base_k=int(args.base_k),
                    pre_stain_scores=pre_round_stain,
                )
                committee_meta.update(security_metrics)
            if not selected_nas:
                raise RuntimeError(
                    f"{strategy} produced empty committee at malicious_count={malicious_count}, "
                    f"repeat={repeat_id}, round={round_idx}"
                )
            if strategy == "fixed_selector":
                committee_meta.update({
                    "safe_pool_malicious_rate": float(len(malicious_set) / max(1, int(env.config.n_na))),
                    "malicious_remaining_ratio": 1.0 if malicious_set else 0.0,
                    "malicious_filtered_ratio": 0.0 if malicious_set else 1.0,
                    "normal_rejected_ratio": 0.0,
                })
            if strategy != "rl_scheduler_selector":
                selected_stain = np.asarray(getattr(env, "na_stain_scores", np.zeros(env.config.n_na)), dtype=np.float32)[selected_nas]
                committee_meta.update({
                    "candidate_pool_malicious_rate": float(committee_meta.get("safe_pool_malicious_rate", 0.0)),
                    "selected_stain_mean": float(np.mean(selected_stain)) if selected_stain.size else 0.0,
                    "selected_stain_p80": float(np.percentile(selected_stain, 80)) if selected_stain.size else 0.0,
                    "newly_exposed_malicious_ratio": 0.0,
                    "security_level": str(getattr(action, "filter_level", "none")),
                    "candidate_pool_k": int(committee_meta.get("safe_candidate_count", len(selected_nas))),
                })

        env.config.selected_na_count = int(len(selected_nas))
        if not warmup_mode and any(str(v).upper() == "TMA" for v in malicious_attack_type_map.values()):
            env.begin_tenure(selected_nas, planned_cycles=int(planned_cycles))

        round_rewards: List[float] = []
        round_success_rates: List[float] = []
        for cycle_idx in range(1, int(planned_cycles) + 1):
            current_time_point += 1
            if warmup_mode:
                _, env_reward, done, info = env.warmup_prefill_step_all_nas()
                selected_for_step = list(range(int(env.config.n_na)))
            else:
                _, env_reward, done, info = env.step(selected_nas)
                selected_for_step = selected_nas

            weighted_success_rates, weighted_delay_levels = env._calculate_weighted_metrics()
            selected_arr = np.asarray(selected_for_step, dtype=int)
            weighted_success = float(np.mean(weighted_success_rates[selected_arr])) if selected_arr.size else 0.0
            weighted_delay = float(np.mean(weighted_delay_levels[selected_arr])) if selected_arr.size else 0.0
            selected = [int(x) for x in (info.get("selected_nas", []) or selected_for_step)]
            malicious_selected = [int(x) for x in (info.get("malicious_selected", []) or [])]
            malicious_selected_count = int(len(malicious_selected))
            effective_k = int(len(selected))
            action_k = int(getattr(action, "k", getattr(action, "final_k", effective_k)))
            action_level = str(getattr(action, "filter_level", getattr(action, "name", "none")))
            action_high_ratio = float(getattr(action, "high_ratio", 0.0))
            if strategy == "rl_scheduler_selector" and not warmup_mode:
                updated_security_metrics = compute_security_selection_metrics(
                    env=env,
                    candidate_indices=committee_meta.get("candidate_indices", []),
                    selected_indices=selected_nas,
                    security_action=action,  # type: ignore[arg-type]
                    base_k=int(args.base_k),
                    pre_stain_scores=pre_round_stain,
                    post_stain_scores=np.asarray(getattr(env, "na_stain_scores", np.zeros(env.config.n_na)), dtype=np.float32).copy(),
                )
                committee_meta.update(updated_security_metrics)

            recent_success = float(info.get("success_rate", 0.0))
            recent_delay = normalize_latency(info.get("avg_latency", 0.0))
            round_rewards.append(float(env_reward))
            round_success_rates.append(recent_success)

            step_rows.append({
                "malicious_count": int(malicious_count),
                "repeat_id": int(repeat_id),
                "scenario_seed": int(scenario_seed),
                "strategy": strategy,
                "enable_stain_memory": bool(env.config.enable_stain_memory),
                "round": int(round_idx),
                "cycle": int(cycle_idx),
                "time_point": int(current_time_point),
                "phase": "warmup" if warmup_mode else "eval",
                "include_in_metrics": bool(not warmup_mode),
                "action_idx": int(action_idx),
                "action_k": int(action_k),
                "effective_k": int(effective_k),
                "high_ratio": action_high_ratio,
                "filter_level": action_level,
                "security_level": str(committee_meta.get("security_level", action_level)),
                "actual_high": int(committee_meta.get("actual_high", 0)),
                "actual_low": int(committee_meta.get("actual_low", 0)),
                "safe_candidate_count": int(committee_meta.get("safe_candidate_count", 0)),
                "safe_candidate_ratio": float(committee_meta.get("safe_candidate_ratio", 0.0)),
                "candidate_pool_k": int(committee_meta.get("candidate_pool_k", committee_meta.get("safe_candidate_count", 0))),
                "candidate_pool_malicious_rate": float(committee_meta.get("candidate_pool_malicious_rate", 0.0)),
                "rejected_count": int(committee_meta.get("rejected_count", 0)),
                "rejected_ratio": float(committee_meta.get("rejected_ratio", 0.0)),
                "safe_pool_malicious_rate": float(committee_meta.get("safe_pool_malicious_rate", 0.0)),
                "malicious_remaining_ratio": float(committee_meta.get("malicious_remaining_ratio", 0.0)),
                "malicious_filtered_ratio": float(committee_meta.get("malicious_filtered_ratio", 0.0)),
                "normal_rejected_ratio": float(committee_meta.get("normal_rejected_ratio", 0.0)),
                "selected_stain_mean": float(committee_meta.get("selected_stain_mean", 0.0)),
                "selected_stain_p80": float(committee_meta.get("selected_stain_p80", 0.0)),
                "newly_exposed_malicious_ratio": float(committee_meta.get("newly_exposed_malicious_ratio", 0.0)),
                "fixed_k_no_safety_filter": bool(committee_meta.get("fixed_k_no_safety_filter", False)),
                "selected_nas": json.dumps(selected),
                "malicious_nas": json.dumps(malicious_set),
                "malicious_selected": json.dumps(malicious_selected),
                "malicious_selected_count": malicious_selected_count,
                "malicious_selection_rate": float(malicious_selected_count / max(1, effective_k)),
                "success_rate": recent_success,
                "weighted_success_rate": weighted_success,
                "delay": recent_delay,
                "weighted_delay": weighted_delay,
                "env_reward": float(env_reward),
                "system_risk": float(risk_profile["system_risk"]),
                "estimated_malicious_ratio": float(risk_profile["malicious_ratio"]),
            })
            if done:
                break

        if warmup_mode and env.na_reputations.size:
            warmup_end_reputation_sum = float(np.sum(env.na_reputations))

        round_rows.append({
            "malicious_count": int(malicious_count),
            "repeat_id": int(repeat_id),
            "scenario_seed": int(scenario_seed),
            "strategy": strategy,
            "enable_stain_memory": bool(env.config.enable_stain_memory),
            "round": int(round_idx),
            "phase": "warmup" if warmup_mode else "eval",
            "planned_cycles": int(planned_cycles),
            "selected_nas": json.dumps([int(x) for x in selected_nas]),
            "action_idx": int(action_idx),
            "action_k": int(getattr(action, "k", getattr(action, "final_k", len(selected_nas)))),
            "effective_k": int(len(selected_nas)),
            "filter_level": str(getattr(action, "filter_level", getattr(action, "name", "none"))),
            "security_level": str(committee_meta.get("security_level", getattr(action, "filter_level", getattr(action, "name", "none")))),
            "safe_candidate_count": int(committee_meta.get("safe_candidate_count", 0)),
            "safe_candidate_ratio": float(committee_meta.get("safe_candidate_ratio", 0.0)),
            "candidate_pool_k": int(committee_meta.get("candidate_pool_k", committee_meta.get("safe_candidate_count", 0))),
            "candidate_pool_malicious_rate": float(committee_meta.get("candidate_pool_malicious_rate", 0.0)),
            "rejected_count": int(committee_meta.get("rejected_count", 0)),
            "rejected_ratio": float(committee_meta.get("rejected_ratio", 0.0)),
            "safe_pool_malicious_rate": float(committee_meta.get("safe_pool_malicious_rate", 0.0)),
            "malicious_remaining_ratio": float(committee_meta.get("malicious_remaining_ratio", 0.0)),
            "malicious_filtered_ratio": float(committee_meta.get("malicious_filtered_ratio", 0.0)),
            "normal_rejected_ratio": float(committee_meta.get("normal_rejected_ratio", 0.0)),
            "selected_stain_mean": float(committee_meta.get("selected_stain_mean", 0.0)),
            "selected_stain_p80": float(committee_meta.get("selected_stain_p80", 0.0)),
            "newly_exposed_malicious_ratio": float(committee_meta.get("newly_exposed_malicious_ratio", 0.0)),
            "avg_round_reward": float(np.mean(round_rewards)) if round_rewards else 0.0,
            "avg_round_success_rate": float(np.mean(round_success_rates)) if round_success_rates else 0.0,
        })

        prev_k = int(len(selected_nas))
        prev_filter_idx = filter_to_idx.get(str(getattr(action, "filter_level", getattr(action, "name", "none"))), none_filter_idx)
        env.config.selected_na_count = int(args.base_k)

    metrics = aggregate_repeat_metrics(
        strategy=strategy,
        malicious_count=malicious_count,
        repeat_id=repeat_id,
        scenario_seed=scenario_seed,
        malicious_set=malicious_set,
        initial_reputation_sum=initial_reputation_sum,
        warmup_end_reputation_sum=warmup_end_reputation_sum,
        final_reputation_sum=float(np.sum(env.na_reputations)),
        step_rows=step_rows,
        round_rows=round_rows,
    )
    return metrics, step_rows, round_rows


def aggregate_repeat_metrics(
    strategy: str,
    malicious_count: int,
    repeat_id: int,
    scenario_seed: int,
    malicious_set: List[int],
    initial_reputation_sum: float,
    warmup_end_reputation_sum: Optional[float],
    final_reputation_sum: float,
    step_rows: List[Dict[str, object]],
    round_rows: List[Dict[str, object]],
) -> Dict[str, object]:
    eval_rows = [row for row in step_rows if bool(row.get("include_in_metrics"))]
    total_selections = int(sum(int(row["effective_k"]) for row in eval_rows))
    malicious_selection_count = int(sum(int(row["malicious_selected_count"]) for row in eval_rows))
    transaction_count = total_selections
    eval_round_success = [
        float(row["avg_round_success_rate"])
        for row in round_rows
        if str(row.get("phase")) == "eval"
    ]
    baseline_reputation_sum = (
        float(warmup_end_reputation_sum)
        if warmup_end_reputation_sum is not None
        else float(initial_reputation_sum)
    )
    return {
        "malicious_count": int(malicious_count),
        "repeat_id": int(repeat_id),
        "scenario_seed": int(scenario_seed),
        "strategy": strategy,
        "enable_stain_memory": bool(any(bool(row.get("enable_stain_memory", False)) for row in step_rows)),
        "malicious_nas": json.dumps(malicious_set),
        "eval_steps": int(len(eval_rows)),
        "malicious_na_selection_count": malicious_selection_count,
        "malicious_na_selection_rate": malicious_selection_count / max(1, total_selections),
        "malicious_na_exposure_per_step": malicious_selection_count / max(1, len(eval_rows)),
        "avg_delay_level": float(np.mean([row["weighted_delay"] for row in eval_rows])) if eval_rows else 0.0,
        "reputation_change": float(final_reputation_sum - baseline_reputation_sum),
        "avg_success_rate": float(np.mean(eval_round_success)) if eval_round_success else 0.0,
        "total_selections": total_selections,
        "transaction_count": transaction_count,
        "avg_selected_k": float(np.mean([row["effective_k"] for row in eval_rows])) if eval_rows else 0.0,
        "candidate_pool_malicious_rate": float(np.mean([row["candidate_pool_malicious_rate"] for row in eval_rows])) if eval_rows else 0.0,
        "avg_selected_stain_mean": float(np.mean([row["selected_stain_mean"] for row in eval_rows])) if eval_rows else 0.0,
        "avg_selected_stain_p80": float(np.mean([row["selected_stain_p80"] for row in eval_rows])) if eval_rows else 0.0,
        "avg_final_k": float(np.mean([row["action_k"] for row in eval_rows])) if eval_rows else 0.0,
        "newly_exposed_malicious_ratio": float(np.mean([row["newly_exposed_malicious_ratio"] for row in eval_rows])) if eval_rows else 0.0,
    }


def summarize_metrics(
    repeat_metrics: List[Dict[str, object]],
    args: argparse.Namespace,
    seeds: Sequence[int],
    malicious_counts: Sequence[int],
    scenario_records: List[Dict[str, object]],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    df = pd.DataFrame(repeat_metrics)
    summary_rows: List[Dict[str, object]] = []
    strategy_results: Dict[str, Dict[str, Any]] = {
        strategy: {
            "metrics": [],
            "metrics_std": [],
            "metrics_ci95": [],
            "metrics_by_repeat": [],
        }
        for strategy in STRATEGIES
    }

    for malicious_count in malicious_counts:
        for strategy in STRATEGIES:
            sdf = df[(df["malicious_count"] == int(malicious_count)) & (df["strategy"] == strategy)]
            repeat_rows = []
            mean_row: Dict[str, object] = {"strategy": strategy, "malicious_count": int(malicious_count)}
            std_row: Dict[str, object] = {"strategy": strategy, "malicious_count": int(malicious_count)}
            ci_row: Dict[str, object] = {"strategy": strategy, "malicious_count": int(malicious_count)}
            summary_row: Dict[str, object] = {"strategy": strategy, "malicious_count": int(malicious_count)}

            for _, metric_row in sdf.sort_values("repeat_id").iterrows():
                repeat_payload = {
                    "strategy_name": strategy,
                    "repeat_id": int(metric_row["repeat_id"]),
                    "scenario_seed": int(metric_row["scenario_seed"]),
                }
                for key in METRIC_KEYS:
                    value = float(metric_row[key])
                    repeat_payload[key] = int(round(value)) if key in ("total_selections", "transaction_count") else value
                repeat_rows.append(repeat_payload)

            for key in METRIC_KEYS:
                values = pd.to_numeric(sdf[key], errors="coerce").dropna().to_numpy(dtype=float)
                mean_val = float(np.mean(values)) if values.size else 0.0
                std_val = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
                ci_val = float(1.96 * std_val / np.sqrt(values.size)) if values.size > 1 else 0.0
                mean_row[key] = int(round(mean_val)) if key in ("total_selections", "transaction_count") else mean_val
                std_row[key] = std_val
                ci_row[key] = ci_val
                summary_row[f"{key}_mean"] = mean_val
                summary_row[f"{key}_std"] = std_val
                summary_row[f"{key}_ci95"] = ci_val
            summary_rows.append(summary_row)
            strategy_results[strategy]["metrics"].append(mean_row)
            strategy_results[strategy]["metrics_std"].append(std_row)
            strategy_results[strategy]["metrics_ci95"].append(ci_row)
            strategy_results[strategy]["metrics_by_repeat"].append(repeat_rows)

    paired_deltas: Dict[str, Dict[str, float | int]] = {}
    for baseline in ("fixed_selector", "rule_dsea_selector"):
        pivot = df[df["strategy"].isin(("rl_scheduler_selector", baseline))].pivot(
            index=["malicious_count", "repeat_id", "scenario_seed"],
            columns="strategy",
            values="malicious_na_selection_rate",
        )
        if "rl_scheduler_selector" in pivot and baseline in pivot:
            delta = pivot["rl_scheduler_selector"] - pivot[baseline]
            paired_deltas[f"rl_minus_{baseline}"] = {
                "mean": float(delta.mean()),
                "std": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
                "median": float(delta.median()),
                "improved_repeat_count": int((delta < 0).sum()),
                "worse_repeat_count": int((delta > 0).sum()),
                "tie_repeat_count": int((delta == 0).sum()),
            }

    summary_json: Dict[str, object] = {
        "test_info": {
            "n_time_points": int(args.n_time_points),
            "execution_cycles": int(args.execution_cycles),
            "n_na": int(args.n_na),
            "base_k": int(args.base_k),
            "default_high": int(args.default_high),
            "attack_type": str(args.attack_type),
            "mixed_attack_enabled": bool(args.mixed_attack_enabled),
            "node_level_attack_weights": DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS if args.mixed_attack_enabled else None,
            "seeds": [int(seed) for seed in seeds],
            "repeats": int(args.repeats),
            "selector_checkpoint": str(args.selector_checkpoint),
            "scheduler_checkpoint": str(args.scheduler_checkpoint),
        },
        "malicious_ratios": [float(x) for x in args.malicious_ratios],
        "malicious_counts": [int(x) for x in malicious_counts],
        "scenarios": scenario_records,
        "strategies": strategy_results,
        "paired_deltas": paired_deltas,
    }
    return pd.DataFrame(summary_rows), summary_json


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_eval_charts(repeat_metrics: List[Dict[str, object]], output_dir: Path) -> None:
    df = pd.DataFrame(repeat_metrics)
    if df.empty:
        return
    strategy_order = list(STRATEGIES)
    labels = ["Fixed", "Rule DSEA", "RL Scheduler"]
    label_map = dict(zip(strategy_order, labels))

    fig, ax = plt.subplots(figsize=(8, 5))
    data = [
        df[df["strategy"] == strategy]["malicious_na_selection_rate"].astype(float).to_numpy() * 100
        for strategy in strategy_order
    ]
    try:
        ax.boxplot(data, tick_labels=labels, showmeans=True)
    except TypeError:
        ax.boxplot(data, labels=labels, showmeans=True)
    ax.set_ylabel("Malicious CA Selection Rate (%)")
    ax.set_title("Malicious Selection Rate by Strategy")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "scheduler_eval_malicious_rate.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    grouped = (
        df.groupby(["malicious_count", "strategy"], as_index=False)
        .agg(
            mean_rate=("malicious_na_selection_rate", "mean"),
            std_rate=("malicious_na_selection_rate", "std"),
        )
        .sort_values(["malicious_count", "strategy"])
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    markers = {
        "fixed_selector": "o",
        "rule_dsea_selector": "s",
        "rl_scheduler_selector": "^",
    }
    for strategy in strategy_order:
        sdf = grouped[grouped["strategy"] == strategy]
        if sdf.empty:
            continue
        x = sdf["malicious_count"].astype(int).to_numpy()
        y = sdf["mean_rate"].astype(float).to_numpy() * 100.0
        yerr = sdf["std_rate"].fillna(0.0).astype(float).to_numpy() * 100.0
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            marker=markers.get(strategy, "o"),
            linewidth=2,
            capsize=4,
            label=label_map[strategy],
        )
    ax.set_xlabel("Malicious CA Count")
    ax.set_ylabel("Malicious CA Selection Rate (%)")
    ax.set_title("Malicious Selection Rate by Attack Intensity")
    ax.set_xticks(sorted(int(x) for x in df["malicious_count"].unique()))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "scheduler_eval_malicious_rate_by_count.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    k_data = [
        df[df["strategy"] == strategy]["avg_selected_k"].astype(float).to_numpy()
        for strategy in strategy_order
    ]
    try:
        ax.boxplot(k_data, tick_labels=labels, showmeans=True)
    except TypeError:
        ax.boxplot(k_data, labels=labels, showmeans=True)
    ax.set_ylabel("Average Selected K")
    ax.set_title("Average Committee Size by Strategy")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "scheduler_eval_avg_k.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def summarize_scheduler_security_behavior(
    round_rows: List[Dict[str, object]],
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.DataFrame(round_rows)
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    required_columns = {"strategy", "phase", "malicious_count", "repeat_id", "security_level"}
    if not required_columns.issubset(df.columns):
        return pd.DataFrame(), pd.DataFrame()

    df = df[
        (df["strategy"].astype(str) == "rl_scheduler_selector")
        & (df["phase"].astype(str) == "eval")
    ].copy()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    df["security_level"] = df["security_level"].astype(str)
    if "filter_level" in df.columns:
        unknown_mask = ~df["security_level"].isin(SCHEDULER_SECURITY_LEVELS)
        df.loc[unknown_mask, "security_level"] = df.loc[unknown_mask, "filter_level"].astype(str)
    df = df[df["security_level"].isin(SCHEDULER_SECURITY_LEVELS)].copy()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    df["malicious_count"] = pd.to_numeric(df["malicious_count"], errors="coerce").astype("Int64")
    df["repeat_id"] = pd.to_numeric(df["repeat_id"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["malicious_count", "repeat_id"]).copy()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    df["malicious_count"] = df["malicious_count"].astype(int)
    df["repeat_id"] = df["repeat_id"].astype(int)
    df["security_score"] = df["security_level"].map(SCHEDULER_SECURITY_SCORES).astype(float)

    group_cols = ["malicious_count", "repeat_id"]
    count_by_repeat = (
        df.groupby(group_cols + ["security_level"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=SCHEDULER_SECURITY_LEVELS, fill_value=0)
        .sort_index()
    )
    total_by_repeat = count_by_repeat.sum(axis=1).replace(0, np.nan)
    proportion_by_repeat = count_by_repeat.div(total_by_repeat, axis=0).fillna(0.0)
    score_by_repeat = df.groupby(group_cols)["security_score"].mean()

    distribution_rows: List[Dict[str, object]] = []
    score_rows: List[Dict[str, object]] = []
    n_na = max(1, int(args.n_na))

    for malicious_count in sorted(int(x) for x in df["malicious_count"].unique()):
        malicious_ratio = float(malicious_count / n_na)
        score_values = score_by_repeat.xs(malicious_count, level="malicious_count").to_numpy(dtype=float)
        score_mean = float(np.mean(score_values)) if score_values.size else 0.0
        score_std = float(np.std(score_values, ddof=1)) if score_values.size > 1 else 0.0
        score_ci95 = float(1.96 * score_std / np.sqrt(score_values.size)) if score_values.size > 1 else 0.0
        score_rows.append({
            "malicious_count": int(malicious_count),
            "malicious_ratio": malicious_ratio,
            "repeat_count": int(score_values.size),
            "mean_security_score": score_mean,
            "std_security_score": score_std,
            "ci95_security_score": score_ci95,
        })

        for security_level in SCHEDULER_SECURITY_LEVELS:
            proportions = proportion_by_repeat.xs(malicious_count, level="malicious_count")[security_level].to_numpy(dtype=float)
            counts = count_by_repeat.xs(malicious_count, level="malicious_count")[security_level].to_numpy(dtype=float)
            prop_mean = float(np.mean(proportions)) if proportions.size else 0.0
            prop_std = float(np.std(proportions, ddof=1)) if proportions.size > 1 else 0.0
            prop_ci95 = float(1.96 * prop_std / np.sqrt(proportions.size)) if proportions.size > 1 else 0.0
            distribution_rows.append({
                "malicious_count": int(malicious_count),
                "malicious_ratio": malicious_ratio,
                "security_level": security_level,
                "mean_proportion": prop_mean,
                "std_proportion": prop_std,
                "ci95_proportion": prop_ci95,
                "mean_count": float(np.mean(counts)) if counts.size else 0.0,
                "mean_security_score": score_mean,
                "std_security_score": score_std,
                "ci95_security_score": score_ci95,
            })

    return pd.DataFrame(distribution_rows), pd.DataFrame(score_rows)


def plot_scheduler_security_behavior(
    round_rows: List[Dict[str, object]],
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    distribution_df, score_df = summarize_scheduler_security_behavior(round_rows, args)
    if distribution_df.empty or score_df.empty:
        return

    distribution_df.to_csv(output_dir / "scheduler_security_action_distribution.csv", index=False)
    plot_scheduler_security_action_distribution_paper(
        distribution_df,
        [output_dir / "scheduler_security_action_distribution_paper.pdf"],
    )

    malicious_counts = sorted(int(x) for x in distribution_df["malicious_count"].unique())
    ratios = [
        float(distribution_df[distribution_df["malicious_count"] == count]["malicious_ratio"].iloc[0])
        for count in malicious_counts
    ]
    ratio_labels = [f"{ratio:.0%}" for ratio in ratios]
    x = np.arange(len(malicious_counts))
    color_map = {
        "lockdown": "#B23A48",
        "strict": "#E28A2E",
        "normal": "#2E8B8B",
        "audit": "#4C78A8",
    }

    def draw_distribution(ax: plt.Axes) -> None:
        bottom = np.zeros(len(malicious_counts), dtype=float)
        for security_level in SCHEDULER_SECURITY_LEVELS:
            values = []
            for malicious_count in malicious_counts:
                row = distribution_df[
                    (distribution_df["malicious_count"] == malicious_count)
                    & (distribution_df["security_level"] == security_level)
                ]
                values.append(float(row["mean_proportion"].iloc[0]) * 100.0 if not row.empty else 0.0)
            values_arr = np.asarray(values, dtype=float)
            ax.bar(
                x,
                values_arr,
                bottom=bottom,
                label=security_level.capitalize(),
                color=color_map[security_level],
                edgecolor="white",
                linewidth=0.7,
            )
            bottom += values_arr
        ax.set_xticks(x)
        ax.set_xticklabels(ratio_labels)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Malicious CA Ratio")
        ax.set_ylabel("Action Distribution (%)")
        ax.set_title("Scheduler Security Actions by Attack Intensity")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14), frameon=False)

    def draw_score_trend(ax: plt.Axes) -> None:
        score_lookup = score_df.set_index("malicious_count")
        means = np.asarray([float(score_lookup.loc[count, "mean_security_score"]) for count in malicious_counts], dtype=float)
        ci95 = np.asarray([float(score_lookup.loc[count, "ci95_security_score"]) for count in malicious_counts], dtype=float)
        ax.errorbar(
            x,
            means,
            yerr=ci95,
            marker="o",
            color="#2F3A45",
            linewidth=2,
            capsize=4,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(ratio_labels)
        ax.set_ylim(0.8, 4.2)
        ax.set_yticks([1, 2, 3, 4])
        ax.set_yticklabels(["Audit", "Normal", "Strict", "Lockdown"])
        ax.set_xlabel("Malicious CA Ratio")
        ax.set_ylabel("Mean Security Level")
        ax.set_title("Average Scheduler Security Level")
        ax.grid(True, alpha=0.3)

    fig, ax = plt.subplots(figsize=(8, 5))
    draw_distribution(ax)
    fig.tight_layout()
    fig.savefig(output_dir / "scheduler_security_action_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    draw_score_trend(ax)
    fig.tight_layout()
    fig.savefig(output_dir / "scheduler_security_level_trend.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, (ax_dist, ax_score) = plt.subplots(2, 1, figsize=(8, 8), sharex=False)
    draw_distribution(ax_dist)
    draw_score_trend(ax_score)
    fig.tight_layout()
    fig.savefig(output_dir / "scheduler_security_behavior_rq2.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scheduler_security_action_distribution_paper(
    distribution_df: pd.DataFrame,
    output_paths: Sequence[Path] | Path,
) -> None:
    """Draw the paper figure with mean stacked bars and CI error-bar trends."""
    required_columns = {
        "malicious_count",
        "malicious_ratio",
        "security_level",
        "mean_proportion",
        "ci95_proportion",
    }
    missing_columns = required_columns - set(distribution_df.columns)
    if missing_columns:
        raise ValueError(
            "scheduler action distribution data is missing columns: "
            + ", ".join(sorted(missing_columns))
        )

    if distribution_df.empty:
        raise ValueError("scheduler action distribution data is empty")

    if isinstance(output_paths, Path):
        paths = [output_paths]
    else:
        paths = [Path(path) for path in output_paths]

    color_map = {
        "lockdown": "#B23A48",
        "strict": "#E28A2E",
        "normal": "#2E8B8B",
        "audit": "#4C78A8",
    }
    display_names = {
        "lockdown": "Lockdown",
        "strict": "Strict",
        "normal": "Normal",
        "audit": "Audit",
    }

    malicious_counts = sorted(int(x) for x in distribution_df["malicious_count"].unique())
    ratio_lookup = {
        int(row["malicious_count"]): float(row["malicious_ratio"])
        for _, row in distribution_df[["malicious_count", "malicious_ratio"]].drop_duplicates().iterrows()
    }
    ratio_labels = [f"{ratio_lookup[count]:.0%}" for count in malicious_counts]
    x = np.arange(len(malicious_counts))

    def get_series(security_level: str, column: str) -> np.ndarray:
        values = []
        for malicious_count in malicious_counts:
            row = distribution_df[
                (distribution_df["malicious_count"].astype(int) == malicious_count)
                & (distribution_df["security_level"].astype(str).str.lower() == security_level)
            ]
            values.append(float(row[column].iloc[0]) * 100.0 if not row.empty else 0.0)
        return np.asarray(values, dtype=float)

    fig, (ax_bar, ax_ci) = plt.subplots(
        2,
        1,
        figsize=(8.8, 7.2),
        gridspec_kw={"height_ratios": [1.05, 1.0]},
    )

    bottom = np.zeros(len(malicious_counts), dtype=float)
    for security_level in SCHEDULER_SECURITY_LEVELS:
        means = get_series(security_level, "mean_proportion")
        ax_bar.bar(
            x,
            means,
            bottom=bottom,
            width=0.68,
            label=display_names[security_level],
            color=color_map[security_level],
            edgecolor="white",
            linewidth=0.8,
        )
        bottom += means

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(ratio_labels, fontsize=12)
    ax_bar.set_ylim(0, 100)
    ax_bar.set_ylabel("Mean proportion (%)", fontsize=13)
    ax_bar.set_title("(a) Mean scheduler security action distribution", fontsize=14, pad=8)
    ax_bar.tick_params(axis="y", labelsize=12)
    ax_bar.grid(True, axis="y", alpha=0.25)
    ax_bar.legend(
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.24),
        frameon=False,
        fontsize=12,
        columnspacing=1.0,
        handlelength=1.2,
    )

    for security_level in SCHEDULER_SECURITY_LEVELS:
        means = get_series(security_level, "mean_proportion")
        ci95 = get_series(security_level, "ci95_proportion")
        ax_ci.errorbar(
            x,
            means,
            yerr=ci95,
            marker="o",
            markersize=5.5,
            linewidth=2.1,
            capsize=4,
            capthick=1.2,
            color=color_map[security_level],
            label=display_names[security_level],
        )

    ax_ci.set_xticks(x)
    ax_ci.set_xticklabels(ratio_labels, fontsize=12)
    ax_ci.set_ylim(0, 100)
    ax_ci.set_xlabel("Malicious CA ratio", fontsize=13)
    ax_ci.set_ylabel("Action proportion (%)", fontsize=13)
    ax_ci.set_title("(b) Action proportions with 95% CI", fontsize=14, pad=8)
    ax_ci.tick_params(axis="y", labelsize=12)
    ax_ci.grid(True, alpha=0.28)

    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.3)
    for output_path in paths:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved scheduler security action distribution paper figure to: {output_path}")
    plt.close(fig)


def plot_scheduler_security_action_distribution_paper_from_csv(
    csv_path: Path,
    output_paths: Sequence[Path] | Path,
) -> None:
    distribution_df = pd.read_csv(csv_path)
    plot_scheduler_security_action_distribution_paper(distribution_df, output_paths)


def evaluate(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    selector = FrozenSelector(Path(args.selector_checkpoint), device=device)
    scheduler_agent, actions = load_scheduler_agent(args, device)
    seeds = parse_seed_args(args.seeds, args.seed_start, args.seed_count)
    if len(seeds) < int(args.repeats):
        raise ValueError(f"Need at least repeats={args.repeats} seeds, got {len(seeds)}")
    malicious_counts = malicious_counts_from_ratios(args.n_na, args.malicious_ratios)

    all_step_rows: List[Dict[str, object]] = []
    all_round_rows: List[Dict[str, object]] = []
    all_repeat_metrics: List[Dict[str, object]] = []
    scenario_records: List[Dict[str, object]] = []

    print(
        f"Evaluating {len(malicious_counts)} malicious-count settings x "
        f"{args.repeats} repeats x {len(STRATEGIES)} strategies on device={device}"
    )
    for malicious_count in malicious_counts:
        scenario_repeat_records = []
        for repeat_id in range(int(args.repeats)):
            base_seed = int(seeds[repeat_id % len(seeds)])
            scenario_seed = resolve_scenario_seed(base_seed, args.n_na, repeat_id)
            malicious_order = compute_malicious_order(args.n_na, scenario_seed)
            malicious_indices = malicious_order[: int(malicious_count)]
            attack_type_map = sample_node_level_attack_types(
                malicious_indices=malicious_indices,
                scenario_seed=scenario_seed,
                attack_type=args.attack_type,
                mixed_attack_enabled=bool(args.mixed_attack_enabled),
            )
            scenario_repeat_records.append({
                "repeat_id": int(repeat_id),
                "base_seed": int(base_seed),
                "scenario_seed": int(scenario_seed),
                "malicious_indices": [int(x) for x in malicious_indices],
                "attack_order": [int(x) for x in malicious_order],
                "malicious_attack_type_map": {str(k): v for k, v in attack_type_map.items()},
            })
            for strategy in STRATEGIES:
                metrics, step_rows, round_rows = run_one_strategy(
                    strategy=strategy,
                    malicious_count=int(malicious_count),
                    repeat_id=int(repeat_id),
                    scenario_seed=int(scenario_seed),
                    malicious_indices=malicious_indices,
                    malicious_attack_type_map=attack_type_map,
                    selector=selector,
                    agent=scheduler_agent,
                    actions=actions,
                    args=args,
                )
                all_repeat_metrics.append(metrics)
                all_step_rows.extend(step_rows)
                all_round_rows.extend(round_rows)
        scenario_records.append({
            "malicious_count": int(malicious_count),
            "repeats": scenario_repeat_records,
        })

    write_csv(output_dir / "scheduler_eval_step_history.csv", all_step_rows)
    write_csv(output_dir / "scheduler_eval_round_history.csv", all_round_rows)
    write_csv(output_dir / "scheduler_eval_repeat_metrics.csv", all_repeat_metrics)
    # Backward-compatible filename for older analysis scripts.
    write_csv(output_dir / "scheduler_eval_seed_metrics.csv", all_repeat_metrics)
    plot_scheduler_security_behavior(all_round_rows, args, output_dir)

    summary_df, summary_json = summarize_metrics(
        all_repeat_metrics,
        args,
        seeds,
        malicious_counts,
        scenario_records,
    )
    summary_df.to_csv(output_dir / "scheduler_eval_summary.csv", index=False)
    with open(output_dir / "scheduler_eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    plot_eval_charts(all_repeat_metrics, output_dir)
    print(f"Evaluation outputs saved to: {output_dir}")
    print(summary_df[[
        "strategy",
        "malicious_count",
        "malicious_na_selection_rate_mean",
        "malicious_na_selection_rate_std",
        "malicious_na_exposure_per_step_mean",
        "avg_selected_k_mean",
        "candidate_pool_malicious_rate_mean",
        "avg_selected_stain_mean_mean",
        "avg_selected_stain_p80_mean",
        "avg_final_k_mean",
        "newly_exposed_malicious_ratio_mean",
        "avg_success_rate_mean",
        "avg_delay_level_mean",
    ]].to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RL Scheduler against fixed and rule DSEA baselines.")
    parser.add_argument("--selector_checkpoint", default=str(selector_policy_path(SELECTOR_FULL)))
    parser.add_argument("--scheduler_checkpoint", default=str(scheduler_policy_path(SCHEDULER_FULL)))
    parser.add_argument("--scheduler_model_info", default=str(scheduler_info_path(SCHEDULER_FULL)))
    parser.add_argument("--output_dir", default=str(SCHEDULER_FULL / "eval"))
    parser.add_argument("--device", default=None, help="Torch device, e.g. cpu, cuda, cuda:0")
    parser.add_argument(
        "--plot_security_action_distribution_only",
        action="store_true",
        help="Regenerate the scheduler action distribution paper PDF from an existing CSV without rerunning evaluation.",
    )
    parser.add_argument(
        "--security_action_distribution_csv",
        default=str(SCHEDULER_FULL / "eval" / "scheduler_security_action_distribution.csv"),
        help="CSV used with --plot_security_action_distribution_only.",
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--seed_start", type=int, default=1000)
    parser.add_argument("--seed_count", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--n_na", type=int, default=20)
    parser.add_argument("--base_k", type=int, default=5)
    parser.add_argument("--default_high", type=int, default=3)
    parser.add_argument("--transactions_per_step", type=int, default=1)
    parser.add_argument("--malicious_ratios", type=float, nargs="+", default=DEFAULT_MALICIOUS_RATIOS)
    parser.add_argument("--attack_type", default="TMA", choices=["OSA", "TMA", "ME", "OOA"])
    parser.add_argument("--n_time_points", type=int, default=200)
    parser.add_argument("--execution_cycles", type=int, default=50)
    parser.add_argument("--high_ratios", type=float, nargs="+", default=None,
                        help="Legacy compatibility option; security-level scheduler ignores high ratios.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.set_defaults(mixed_attack_enabled=True, warmup_first_round=True)
    parser.add_argument("--mixed_attack_enabled", dest="mixed_attack_enabled", action="store_true")
    parser.add_argument("--no_mixed_attack", dest="mixed_attack_enabled", action="store_false")
    parser.add_argument("--warmup_first_round", dest="warmup_first_round", action="store_true")
    parser.add_argument("--no_warmup_first_round", dest="warmup_first_round", action="store_false")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.plot_security_action_distribution_only:
        output_dir = Path(args.output_dir)
        plot_scheduler_security_action_distribution_paper_from_csv(
            Path(args.security_action_distribution_csv),
            [output_dir / "scheduler_security_action_distribution_paper.pdf"],
        )
        return
    evaluate(args)


if __name__ == "__main__":
    main()
