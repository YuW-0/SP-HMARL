#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run load balancing experiments for baseline CA selection strategies.

This script measures how often each strategy selects every CA (node agent)
within the simulated environment. Results are written to JSON for downstream
plotting and paper analysis.

Usage:
    python load_balancing_experiment.py --steps 300 \
        --seeds 5 \
        --malicious-ratio 0.3 \
        --output results/load_balancing/selection_summary.json

The script relies on existing environment and strategy implementations found
in environment.py and models.py.
"""

import argparse
import inspect
import json
import os
import random
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from environment import NAConfig, create_baseline_environment
from models import (
    DDQNModelStrategy,
    LinearThompsonSamplingStrategy,
    PartialSemiGreedyStrategy,
    RandomSelectionStrategy,
    ReputationBasedStrategy,
    RDRSSelectorStrategy,
    SchedulerSelectorStrategy,
    SelectorOnlyStrategy,
    WeightedScoreStrategy,
)

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

PROJECT_ROOT = BASE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_paths import (
    SELECTOR_BASELINE_BALANCE,
    SELECTOR_ABLATION_NO_HUNGER,
    selector_policy_path,
)

DRL_MODEL_BASELINE_BALANCE = selector_policy_path(SELECTOR_BASELINE_BALANCE)
DRL_MODEL_ABLATION_NO_HUNGER = selector_policy_path(SELECTOR_ABLATION_NO_HUNGER)
DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS = {
    "TMA": 0.60,
    "ME": 0.15,
    "OSA": 0.15,
    "OOA": 0.10,
}
DEFAULT_EXECUTION_CYCLES = 50

StrategyInfo = Tuple[str, Callable[[], object]]


def _cuda_device_count_safely() -> int:
    try:
        import torch

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if not torch.cuda.is_available():
                return 0
            return int(torch.cuda.device_count())
    except Exception:
        return 0


def resolve_device(requested: str = "auto") -> str:
    """Resolve the inference device without leaking CUDA init warnings."""
    value = str(requested or "auto").strip().lower()
    if value == "cpu":
        return "cpu"

    if value in ("auto", "cuda"):
        return "cuda:0" if _cuda_device_count_safely() > 0 else "cpu"

    if value.startswith("cuda:"):
        try:
            requested_idx = int(value.split(":", 1)[1])
        except ValueError:
            return "cpu"
        count = _cuda_device_count_safely()
        return value if 0 <= requested_idx < count else "cpu"

    return "cpu"


def set_global_seed(seed: int, device: str = "cpu") -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if str(device).startswith("cuda"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def _instantiate_strategy(strategy_factory, seed: int):
    try:
        signature = inspect.signature(strategy_factory)
        if "seed" in signature.parameters:
            return strategy_factory(seed=seed)
    except (TypeError, ValueError):
        pass
    return strategy_factory()


def build_strategies(device: str = "cpu") -> List[StrategyInfo]:
    """Instantiate the strategies requested for the experiment."""
    return [
        ("random", RandomSelectionStrategy),
        ("reputation", ReputationBasedStrategy),
        ("weighted", WeightedScoreStrategy),
        ("lints", LinearThompsonSamplingStrategy),
        ("psg", PartialSemiGreedyStrategy),
        ("ddqn", lambda: DDQNModelStrategy(device=device)),
        ("selector_only", lambda: SelectorOnlyStrategy(device=device)),
        ("rdrs_selector", lambda: RDRSSelectorStrategy(device=device)),
        ("scheduler_selector", lambda: SchedulerSelectorStrategy(device=device)),
    ]


def build_malicious_indices(n_na: int, malicious_ratio: float, seed: int) -> List[int]:
    """Generate one shared, uniformly spread malicious CA set for all strategies."""
    n_na = max(int(n_na), 0)
    malicious_count = int(round(n_na * float(malicious_ratio)))
    malicious_count = int(np.clip(malicious_count, 0, n_na))
    if malicious_count <= 0:
        return []

    # Keep ``seed`` in the API/reporting for compatibility, but use a
    # deterministic spread so paper figures do not look hand-picked by chance.
    del seed
    positions = np.linspace(0, n_na - 1, malicious_count)
    selected = {int(np.ceil(pos)) for pos in positions}

    if len(selected) < malicious_count:
        fallback_order = [
            int(np.ceil(pos))
            for pos in np.linspace(0, n_na - 1, n_na)
        ]
        for idx in fallback_order:
            selected.add(int(idx))
            if len(selected) >= malicious_count:
                break

    return sorted(int(x) for x in selected)[:malicious_count]


def build_malicious_attack_type_map(
    malicious_indices: List[int],
    scenario_seed: int,
    attack_type: str = "TMA",
    mixed_attack_enabled: bool = True,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[int, str]:
    """Sample per-CA attack types using the same node-level mix rule as main.py."""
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
    probs = np.array([max(0.0, float(dist.get(name, 0.0))) for name in allowed_types], dtype=float)
    prob_sum = float(np.sum(probs))
    if prob_sum <= 0.0:
        probs = np.array([DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS[name] for name in allowed_types], dtype=float)
        prob_sum = float(np.sum(probs))
    probs = probs / prob_sum

    rng = np.random.RandomState(int(scenario_seed) + 7919)
    sampled = rng.choice(np.array(allowed_types, dtype=object), size=len(indices), p=probs)
    return {int(idx): str(sampled_type) for idx, sampled_type in zip(indices, sampled)}


def make_config(
    steps: int,
    n_na: int,
    malicious_indices: List[int],
    malicious_ratio: float,
    attack_type: str,
    malicious_attack_type_map: Dict[int, str],
    seed: int,
) -> NAConfig:
    """Create a fresh environment config so strategies cannot leak mutable state."""
    return NAConfig(
        n_na=int(n_na),
        max_steps=int(steps),
        selected_na_count=5,
        high_reputation_count=3,
        low_reputation_count=2,
        transactions_per_step=1,
        malicious_attack_enabled=bool(malicious_indices),
        malicious_attack_indices=[int(x) for x in malicious_indices],
        malicious_attack_type=str(attack_type),
        malicious_attack_type_map={int(k): str(v) for k, v in malicious_attack_type_map.items()},
        malicious_ratio=float(malicious_ratio),
        warmup_prefill_all_nas=True,
        warmup_seed_history_pack=True,
        random_seed=int(seed),
    )


def jain_fairness(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return 0.0
    denom = float(values.size * np.sum(values ** 2))
    if denom <= 0.0:
        return 0.0
    return float((np.sum(values) ** 2) / denom)


def coefficient_of_variation(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return 0.0
    mean_val = float(np.mean(values))
    if mean_val <= 0.0:
        return 0.0
    return float(np.std(values) / mean_val)


def gini_coefficient(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return 0.0
    if np.any(values < 0):
        values = values - np.min(values)
    total = float(np.sum(values))
    if total <= 0.0:
        return 0.0
    sorted_values = np.sort(values)
    n = sorted_values.size
    index = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(index * sorted_values) / (n * total)) - ((n + 1.0) / n))


def top_share(values: np.ndarray, fraction: float = 0.2) -> float:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return 0.0
    total = float(np.sum(values))
    if total <= 0.0:
        return 0.0
    top_n = max(1, int(np.ceil(values.size * float(fraction))))
    return float(np.sum(np.sort(values)[-top_n:]) / total)


def summarize_counts(counts: np.ndarray, malicious_indices: List[int]) -> Dict[str, Any]:
    counts = np.asarray(counts, dtype=int)
    n_na = int(counts.size)
    malicious_set = {int(x) for x in malicious_indices}
    benign_indices = [idx for idx in range(n_na) if idx not in malicious_set]
    malicious_ordered = [idx for idx in range(n_na) if idx in malicious_set]

    total_selections = int(np.sum(counts))
    denom = max(total_selections, 1)
    benign_counts = counts[benign_indices] if benign_indices else np.array([], dtype=int)
    malicious_counts = counts[malicious_ordered] if malicious_ordered else np.array([], dtype=int)
    benign_total = int(np.sum(benign_counts))
    malicious_total = int(np.sum(malicious_counts))

    return {
        "total_selections": total_selections,
        "selection_counts": counts.astype(int).tolist(),
        "selection_frequencies": (counts.astype(float) / denom).tolist(),
        "benign_indices": [int(x) for x in benign_indices],
        "malicious_indices": [int(x) for x in malicious_ordered],
        "benign_selection_counts": benign_counts.astype(int).tolist(),
        "malicious_selection_counts": malicious_counts.astype(int).tolist(),
        "benign_total_selections": benign_total,
        "malicious_total_selections": malicious_total,
        "malicious_selection_rate": float(malicious_total / denom),
        "jain_fairness_benign": jain_fairness(benign_counts),
        "cv_benign": coefficient_of_variation(benign_counts),
        "gini_benign": gini_coefficient(benign_counts),
        "top20_benign_load_share": top_share(benign_counts, fraction=0.2),
    }


def _coerce_rdrs_selection(selected_nas: List[int], n_na: int, expected_count: int,
                           allowed_indices: List[int]) -> List[int]:
    from main import ExperimentManager  # pylint: disable=import-outside-toplevel

    return ExperimentManager._coerce_selected_nas(
        None,
        selected_nas,
        int(n_na),
        int(expected_count),
        allowed_indices=allowed_indices,
    )


def _apply_rdrs_safety_plan(strategy: object, env, base_selected_na_count: int) -> List[int]:
    from main import ExperimentManager  # pylint: disable=import-outside-toplevel

    plan = ExperimentManager._compute_rdrs_selection_plan(
        None,
        env,
        int(base_selected_na_count),
    )
    env.config.selected_na_count = int(plan["selected_na_count"])
    setattr(strategy, "dynamic_target_high", int(plan.get("target_high", 0)))
    setattr(strategy, "dynamic_target_low", int(plan.get("target_low", 0)))
    safe_indices = [int(x) for x in plan.get("safe_candidate_indices", [])]
    setattr(strategy, "tm_safe_candidate_indices", safe_indices)
    return safe_indices


def run_strategy(
    label: str,
    strategy_cls,
    steps: int,
    config: NAConfig,
    seed: int,
    device: str = "cpu",
    execution_cycles: int = DEFAULT_EXECUTION_CYCLES,
    warmup_first_round: bool = True,
) -> Dict[str, object]:
    """Execute a single strategy and collect NA selection counts."""
    set_global_seed(seed, device=device)
    setattr(config, "random_seed", seed)
    env = create_baseline_environment(config)
    strategy = _instantiate_strategy(strategy_cls, seed)
    env.config.enable_stain_memory = (
        False if label == "rdrs_selector"
        else bool(getattr(strategy, "use_stain_memory", False))
    )

    selection_counts = np.zeros(config.n_na, dtype=int)

    state = env.reset()
    if warmup_first_round and getattr(env.config, "warmup_seed_history_pack", True):
        env.seed_warmup_reference_pack_all_nas()
        state = env.get_state()
    env.current_strategy = strategy
    if config.malicious_attack_type == "TMA":
        env.config.tma_expected_transactions_per_na = max(
            1,
            int(np.ceil(float(execution_cycles) * float(config.transactions_per_step))),
        )

    steps_executed = 0
    base_selected_na_count = int(config.selected_na_count)
    total_rounds = int(steps) // int(execution_cycles)
    remaining_cycles = int(steps) % int(execution_cycles)
    start_round = 0

    for selection_round in range(total_rounds):
        warmup_mode = bool(warmup_first_round and selection_round == 0)
        planned_cycles = int(execution_cycles)

        if warmup_mode and getattr(env.config, "warmup_prefill_all_nas", True):
            selected = list(range(env.config.n_na))
        else:
            if label == "rdrs_selector":
                allowed_indices = _apply_rdrs_safety_plan(strategy, env, base_selected_na_count)
            else:
                allowed_indices = None

            selected = strategy.select(state, env)
            if label == "rdrs_selector":
                selected = _coerce_rdrs_selection(
                    selected,
                    config.n_na,
                    env.config.selected_na_count,
                    allowed_indices=allowed_indices or [],
                )
            selected = [int(idx) for idx in selected]

        if config.malicious_attack_type == "TMA":
            env.begin_tenure(selected, planned_cycles=planned_cycles)

        for _ in range(planned_cycles):
            if warmup_mode and getattr(env.config, "warmup_prefill_all_nas", True):
                state, _, done, _ = env.warmup_prefill_step_all_nas()
            else:
                for idx in selected:
                    selection_counts[idx] += 1
                state, _, done, _ = env.step(selected)
            steps_executed += 1
            if done:
                break
        if done:
            break
        start_round = selection_round + 1

    if remaining_cycles > 0 and not env.is_done():
        if label == "rdrs_selector":
            allowed_indices = _apply_rdrs_safety_plan(strategy, env, base_selected_na_count)
        else:
            allowed_indices = None

        selected = strategy.select(state, env)
        if label == "rdrs_selector":
            selected = _coerce_rdrs_selection(
                selected,
                config.n_na,
                env.config.selected_na_count,
                allowed_indices=allowed_indices or [],
            )
        selected = [int(idx) for idx in selected]

        if config.malicious_attack_type == "TMA":
            env.begin_tenure(selected, planned_cycles=remaining_cycles)

        for _ in range(remaining_cycles):
            for idx in selected:
                selection_counts[idx] += 1
            state, _, done, _ = env.step(selected)
            steps_executed += 1
            if done:
                break

    env.current_strategy = None

    return {
        "strategy_name": strategy.name if hasattr(strategy, "name") else label,
        "label": label,
        "seed": seed,
        "counts": selection_counts,
        "steps_executed": steps_executed,
        "execution_cycles": int(execution_cycles),
        "warmup_first_round": bool(warmup_first_round),
        "warmup_rounds_excluded": 1 if warmup_first_round and start_round > 0 else 0,
        "malicious_nas": sorted(env.malicious_nas) if hasattr(env, "malicious_nas") else [],
    }


def _run_baseline_experiment_summary(
    steps: int,
    seeds: List[int],
    n_na: int,
    malicious_ratio: float = 0.3,
    attack_type: str = "TMA",
    mixed_attack_enabled: bool = True,
    execution_cycles: int = DEFAULT_EXECUTION_CYCLES,
    strategies: Optional[List[StrategyInfo]] = None,
    device_requested: str = "auto",
    device_resolved: str = "cpu",
) -> Dict[str, object]:
    if strategies is None:
        strategies = build_strategies(device=device_resolved)
    malicious_seed = seeds[0] if seeds else 0
    malicious_indices = build_malicious_indices(n_na, malicious_ratio, malicious_seed)
    malicious_attack_type_map = build_malicious_attack_type_map(
        malicious_indices=malicious_indices,
        scenario_seed=malicious_seed,
        attack_type=attack_type,
        mixed_attack_enabled=mixed_attack_enabled,
    )

    summary: Dict[str, object] = {
        "mode": "baseline_load_balance",
        "steps_requested": steps,
        "n_na": int(n_na),
        "selected_na_per_step": 5,
        "transactions_per_step": 1,
        "execution_cycles": int(execution_cycles),
        "device_requested": str(device_requested),
        "device_resolved": str(device_resolved),
        "warmup_first_round": True,
        "warmup_rounds_excluded": 1 if int(steps) >= int(execution_cycles) else 0,
        "malicious_ratio": float(malicious_ratio),
        "malicious_count": len(malicious_indices),
        "malicious_nas": [int(x) for x in malicious_indices],
        "malicious_seed": int(malicious_seed),
        "malicious_selection_mode": "uniform_spread",
        "attack_type": str(attack_type),
        "mixed_attack_enabled": bool(mixed_attack_enabled),
        "mix_granularity": "node_level" if mixed_attack_enabled else "single_type",
        "node_level_attack_weights": DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS if mixed_attack_enabled else None,
        "malicious_attack_type_map": {str(k): v for k, v in malicious_attack_type_map.items()},
        "rdrs_selector_enable_stain_memory": False,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "strategy_order": [label for label, _ in strategies],
        "test_info": {
            "steps_requested": int(steps),
            "n_na": int(n_na),
            "selected_na_per_step": 5,
            "transactions_per_step": 1,
            "execution_cycles": int(execution_cycles),
            "device_requested": str(device_requested),
            "device_resolved": str(device_resolved),
            "warmup_first_round": True,
            "warmup_rounds_excluded": 1 if int(steps) >= int(execution_cycles) else 0,
            "malicious_ratio": float(malicious_ratio),
            "malicious_count": len(malicious_indices),
            "malicious_nas": [int(x) for x in malicious_indices],
            "malicious_seed": int(malicious_seed),
            "malicious_selection_mode": "uniform_spread",
            "attack_type": str(attack_type),
            "mixed_attack_enabled": bool(mixed_attack_enabled),
            "mix_granularity": "node_level" if mixed_attack_enabled else "single_type",
            "node_level_attack_weights": DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS if mixed_attack_enabled else None,
            "malicious_attack_type_map": {str(k): v for k, v in malicious_attack_type_map.items()},
            "rdrs_selector_enable_stain_memory": False,
            "strategy_order": [label for label, _ in strategies],
        },
        "results": {},
    }

    for label, strategy_cls in strategies:
        print(f"\nRunning strategy: {label}")

        per_seed_counts: List[np.ndarray] = []
        per_seed_metrics: List[Dict[str, Any]] = []
        per_seed_steps: List[int] = []
        per_seed_totals: List[int] = []
        per_seed_freqs: List[np.ndarray] = []
        strategy_name: str = label

        for seed in seeds:
            try:
                config = make_config(
                    steps=steps,
                    n_na=n_na,
                    malicious_indices=malicious_indices,
                    malicious_ratio=malicious_ratio,
                    attack_type=attack_type,
                    malicious_attack_type_map=malicious_attack_type_map,
                    seed=seed,
                )
                result = run_strategy(
                    label,
                    strategy_cls,
                    steps,
                    config,
                    seed=seed,
                    device=device_resolved,
                    execution_cycles=execution_cycles,
                    warmup_first_round=True,
                )
            except Exception as exc:  # pylint: disable=broad-except
                print(f"Strategy {label} failed (seed={seed}): {exc}")
                continue

            strategy_name = result["strategy_name"]
            counts = result["counts"].astype(int)
            total_selections = int(counts.sum())
            denom = max(total_selections, 1)
            freqs = counts.astype(float) / denom

            per_seed_counts.append(counts)
            per_seed_metrics.append(summarize_counts(counts, malicious_indices))
            per_seed_steps.append(int(result["steps_executed"]))
            per_seed_totals.append(total_selections)
            per_seed_freqs.append(freqs)

        if not per_seed_counts:
            summary["results"][label] = {"error": "all seeds failed"}
            continue

        counts_stack = np.stack(per_seed_counts, axis=0)
        freqs_stack = np.stack(per_seed_freqs, axis=0)

        counts_sum = counts_stack.sum(axis=0).astype(int)
        counts_mean = counts_stack.mean(axis=0)
        freqs_mean = freqs_stack.mean(axis=0)

        ddof = 1 if len(per_seed_counts) > 1 else 0
        counts_std = counts_stack.std(axis=0, ddof=ddof)
        freqs_std = freqs_stack.std(axis=0, ddof=ddof)

        avg_selected_per_step_per_seed = []
        for total, steps_executed in zip(per_seed_totals, per_seed_steps):
            avg_selected_per_step_per_seed.append(
                total / max(steps_executed, 1) / max(5, 1)
            )

        count_summary = summarize_counts(counts_sum, malicious_indices)
        metric_keys = [
            "malicious_selection_rate",
            "jain_fairness_benign",
            "cv_benign",
            "gini_benign",
            "top20_benign_load_share",
        ]
        metrics_mean = {}
        metrics_std = {}
        for key in metric_keys:
            values = np.array([float(m[key]) for m in per_seed_metrics], dtype=float)
            metrics_mean[key] = float(np.mean(values))
            metrics_std[key] = float(np.std(values, ddof=ddof))

        summary["results"][label] = {
            "strategy_name": strategy_name,
            "seeds_executed": len(per_seed_counts),
            "steps_executed_per_seed": per_seed_steps,
            "total_selections_per_seed": per_seed_totals,
            **count_summary,
            "selection_counts_mean": counts_mean.tolist(),
            "selection_counts_std": counts_std.tolist(),
            "selection_frequencies_std": freqs_std.tolist(),
            "average_selected_per_step_mean": float(np.mean(avg_selected_per_step_per_seed)),
            "average_selected_per_step_std": float(np.std(avg_selected_per_step_per_seed, ddof=ddof)),
            "metrics_mean_per_seed": metrics_mean,
            "metrics_std_per_seed": metrics_std,
        }

    return summary


def run_experiment(
    steps: int,
    output_path: Path,
    seeds: List[int],
    n_na: int,
    malicious_ratio: float,
    attack_type: str,
    mixed_attack_enabled: bool = True,
    execution_cycles: int = DEFAULT_EXECUTION_CYCLES,
    device_requested: str = "auto",
    device_resolved: str = "cpu",
) -> Dict[str, object]:
    """Run the load balancing experiment across all target strategies."""
    summary = _run_baseline_experiment_summary(
        steps=steps,
        seeds=seeds,
        n_na=n_na,
        malicious_ratio=malicious_ratio,
        attack_type=attack_type,
        mixed_attack_enabled=mixed_attack_enabled,
        execution_cycles=execution_cycles,
        device_requested=device_requested,
        device_resolved=device_resolved,
    )

    os.makedirs(output_path.parent, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out_file:
        json.dump(summary, out_file, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")

    return summary


def run_ca_scale_sensitivity_experiment(
    steps: int,
    output_path: Path,
    seeds: List[int],
    malicious_ratio: float = 0.3,
    attack_type: str = "TMA",
    mixed_attack_enabled: bool = True,
    execution_cycles: int = DEFAULT_EXECUTION_CYCLES,
    device_requested: str = "auto",
    device_resolved: str = "cpu",
) -> Dict[str, object]:
    ca_counts = [400, 1000, 2500, 5200, 6000]

    if not DRL_MODEL_BASELINE_BALANCE.is_file():
        raise FileNotFoundError(f"Model not found: {DRL_MODEL_BASELINE_BALANCE}")

    strategies: List[StrategyInfo] = [
        (
            "drl_baseline_balance",
            lambda: DDQNModelStrategy(
                model_path=str(DRL_MODEL_BASELINE_BALANCE),
                device=device_resolved,
            ),
        ),
    ]

    summary: Dict[str, object] = {
        "mode": "ca_scale_sensitivity",
        "steps_requested": steps,
        "n_seeds": len(seeds),
        "seeds": seeds,
        "ca_counts": ca_counts,
        "attack_type": str(attack_type),
        "mixed_attack_enabled": bool(mixed_attack_enabled),
        "mix_granularity": "node_level" if mixed_attack_enabled else "single_type",
        "node_level_attack_weights": DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS if mixed_attack_enabled else None,
        "transactions_per_step": 1,
        "execution_cycles": int(execution_cycles),
        "device_requested": str(device_requested),
        "device_resolved": str(device_resolved),
        "warmup_first_round": True,
        "results_by_ca_count": {},
    }

    for n_na in ca_counts:
        print(f"\n=== CA scale sensitivity: M={n_na} ===")
        per_summary = _run_baseline_experiment_summary(
            steps=steps,
            seeds=seeds,
            n_na=n_na,
            malicious_ratio=malicious_ratio,
            attack_type=attack_type,
            mixed_attack_enabled=mixed_attack_enabled,
            execution_cycles=execution_cycles,
            strategies=strategies,
            device_requested=device_requested,
            device_resolved=device_resolved,
        )
        summary["results_by_ca_count"][str(n_na)] = per_summary

    os.makedirs(output_path.parent, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out_file:
        json.dump(summary, out_file, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")

    return summary


def run_drl_model_comparison(
    steps: int,
    output_path: Path,
    seeds: List[int],
    n_na: int = 20,
    malicious_ratio: float = 0.3,
    attack_type: str = "TMA",
    mixed_attack_enabled: bool = True,
    execution_cycles: int = DEFAULT_EXECUTION_CYCLES,
    device_requested: str = "auto",
    device_resolved: str = "cpu",
) -> Dict[str, object]:
    if not DRL_MODEL_BASELINE_BALANCE.is_file():
        raise FileNotFoundError(f"Model not found: {DRL_MODEL_BASELINE_BALANCE}")
    if not DRL_MODEL_ABLATION_NO_HUNGER.is_file():
        raise FileNotFoundError(f"Model not found: {DRL_MODEL_ABLATION_NO_HUNGER}")

    strategies: List[StrategyInfo] = [
        (
            "drl_baseline_balance",
            lambda: DDQNModelStrategy(
                model_path=str(DRL_MODEL_BASELINE_BALANCE),
                device=device_resolved,
            ),
        ),
        (
            "drl_ablation_no_hunger",
            lambda: DDQNModelStrategy(
                model_path=str(DRL_MODEL_ABLATION_NO_HUNGER),
                device=device_resolved,
            ),
        ),
    ]
    malicious_seed = seeds[0] if seeds else 0
    malicious_indices = build_malicious_indices(n_na, malicious_ratio, malicious_seed)
    malicious_attack_type_map = build_malicious_attack_type_map(
        malicious_indices=malicious_indices,
        scenario_seed=malicious_seed,
        attack_type=attack_type,
        mixed_attack_enabled=mixed_attack_enabled,
    )

    summary: Dict[str, object] = {
        "mode": "drl_model_comparison",
        "steps_requested": steps,
        "n_na": int(n_na),
        "selected_na_per_step": 5,
        "transactions_per_step": 1,
        "execution_cycles": int(execution_cycles),
        "device_requested": str(device_requested),
        "device_resolved": str(device_resolved),
        "warmup_first_round": True,
        "warmup_rounds_excluded": 1 if int(steps) >= int(execution_cycles) else 0,
        "malicious_ratio": float(malicious_ratio),
        "malicious_count": len(malicious_indices),
        "malicious_nas": [int(x) for x in malicious_indices],
        "malicious_seed": int(malicious_seed),
        "malicious_selection_mode": "uniform_spread",
        "attack_type": str(attack_type),
        "mixed_attack_enabled": bool(mixed_attack_enabled),
        "mix_granularity": "node_level" if mixed_attack_enabled else "single_type",
        "node_level_attack_weights": DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS if mixed_attack_enabled else None,
        "malicious_attack_type_map": {str(k): v for k, v in malicious_attack_type_map.items()},
        "n_seeds": len(seeds),
        "seeds": seeds,
        "models": {
            "drl_baseline_balance": str(DRL_MODEL_BASELINE_BALANCE),
            "drl_ablation_no_hunger": str(DRL_MODEL_ABLATION_NO_HUNGER),
        },
        "results": {},
    }

    for label, strategy_cls in strategies:
        print(f"\nRunning DRL-DPKI model: {label}")

        per_seed_counts: List[np.ndarray] = []
        per_seed_metrics: List[Dict[str, Any]] = []
        per_seed_steps: List[int] = []
        per_seed_totals: List[int] = []
        per_seed_freqs: List[np.ndarray] = []
        strategy_name: str = label

        for seed in seeds:
            try:
                config = make_config(
                    steps=steps,
                    n_na=n_na,
                    malicious_indices=malicious_indices,
                    malicious_ratio=malicious_ratio,
                    attack_type=attack_type,
                    malicious_attack_type_map=malicious_attack_type_map,
                    seed=seed,
                )
                result = run_strategy(
                    label,
                    strategy_cls,
                    steps,
                    config,
                    seed=seed,
                    device=device_resolved,
                    execution_cycles=execution_cycles,
                    warmup_first_round=True,
                )
            except Exception as exc:  # pylint: disable=broad-except
                print(f"DRL-DPKI model {label} failed (seed={seed}): {exc}")
                continue

            strategy_name = result["strategy_name"]
            counts = result["counts"].astype(int)
            total_selections = int(counts.sum())
            denom = max(total_selections, 1)
            freqs = counts.astype(float) / denom

            per_seed_counts.append(counts)
            per_seed_metrics.append(summarize_counts(counts, malicious_indices))
            per_seed_steps.append(int(result["steps_executed"]))
            per_seed_totals.append(total_selections)
            per_seed_freqs.append(freqs)

        if not per_seed_counts:
            summary["results"][label] = {"error": "all seeds failed"}
            continue

        counts_stack = np.stack(per_seed_counts, axis=0)
        freqs_stack = np.stack(per_seed_freqs, axis=0)

        counts_sum = counts_stack.sum(axis=0).astype(int)
        counts_mean = counts_stack.mean(axis=0)
        freqs_mean = freqs_stack.mean(axis=0)

        ddof = 1 if len(per_seed_counts) > 1 else 0
        counts_std = counts_stack.std(axis=0, ddof=ddof)
        freqs_std = freqs_stack.std(axis=0, ddof=ddof)

        avg_selected_per_step_per_seed = []
        for total, steps_executed in zip(per_seed_totals, per_seed_steps):
            avg_selected_per_step_per_seed.append(
                total / max(steps_executed, 1) / max(5, 1)
            )

        count_summary = summarize_counts(counts_sum, malicious_indices)
        metric_keys = [
            "malicious_selection_rate",
            "jain_fairness_benign",
            "cv_benign",
            "gini_benign",
            "top20_benign_load_share",
        ]
        metrics_mean = {}
        metrics_std = {}
        for key in metric_keys:
            values = np.array([float(m[key]) for m in per_seed_metrics], dtype=float)
            metrics_mean[key] = float(np.mean(values))
            metrics_std[key] = float(np.std(values, ddof=ddof))

        summary["results"][label] = {
            "strategy_name": strategy_name,
            "seeds_executed": len(per_seed_counts),
            "steps_executed_per_seed": per_seed_steps,
            "total_selections_per_seed": per_seed_totals,
            **count_summary,
            "selection_counts_mean": counts_mean.tolist(),
            "selection_counts_std": counts_std.tolist(),
            "selection_frequencies_std": freqs_std.tolist(),
            "average_selected_per_step_mean": float(np.mean(avg_selected_per_step_per_seed)),
            "average_selected_per_step_std": float(np.std(avg_selected_per_step_per_seed, ddof=ddof)),
            "metrics_mean_per_seed": metrics_mean,
            "metrics_std_per_seed": metrics_std,
        }

    os.makedirs(output_path.parent, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out_file:
        json.dump(summary, out_file, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")

    return summary


def _prompt_choice(prompt: str, default: str = "1") -> str:
    try:
        value = input(prompt).strip()
    except EOFError:
        value = ""
    return value or default


def choose_run_mode() -> str:
    print("\n=== Load Balancing Experiment ===")
    print("1) Baseline experiment (existing logic)")
    print("2) DRL-DPKI model comparison: models_baseline_balance vs models_ablation_no_hunger")
    print("3) CAscale sensitivity experiment: M ∈ {400, 1000, 2500, 5200, 6000}")
    return _prompt_choice("Select mode [1/2/3] (default=1): ", default="1")


def parse_args() -> argparse.Namespace:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(description="Load balancing experiment for CA strategies")
    parser.add_argument(
        "--steps",
        type=int,
        default=300,
        help="Number of environment steps to run for each strategy (default: 300)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=5,
        help="Number of random seeds for independent repeats (default: 5)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base seed (actual seeds are seed..seed+seeds-1)",
    )
    parser.add_argument(
        "--n-na",
        type=int,
        default=20,
        help="Number of CA/NA nodes in the baseline load balancing experiment",
    )
    parser.add_argument(
        "--malicious-ratio",
        type=float,
        default=0.3,
        help="Malicious CA ratio shared by all strategies",
    )
    parser.add_argument(
        "--attack-type",
        type=str,
        default="TMA",
        choices=["ME", "OSA", "OOA", "TMA"],
        help="Malicious attack type used by the environment",
    )
    parser.add_argument(
        "--single-attack",
        action="store_true",
        help="Disable node-level mixed attacks and use --attack-type for every malicious CA",
    )
    parser.add_argument(
        "--execution-cycles",
        type=int,
        default=DEFAULT_EXECUTION_CYCLES,
        help="Number of cycles per selection tenure, aligned with main.py",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device: auto, cpu, cuda, cuda:0, cuda:1, ...",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE_DIR / "results" / "load_balancing" / "selection_summary.json",
        help="Path to the JSON output file",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    seeds = list(range(args.seed, args.seed + max(int(args.seeds), 1)))
    mixed_attack_enabled = not bool(args.single_attack)
    execution_cycles = max(1, int(args.execution_cycles))
    device_requested = str(getattr(args, "device", "auto") or "auto")
    device_resolved = resolve_device(device_requested)
    print(f"Inference device: {device_resolved} (requested={device_requested})")

    mode = choose_run_mode()
    if mode == "2":
        output_path = args.output
        default_output = BASE_DIR / "results" / "load_balancing" / "selection_summary.json"
        if output_path == default_output:
            output_path = BASE_DIR / "results" / "load_balancing" / "drl_model_comparison.json"
        run_drl_model_comparison(
            steps=args.steps,
            output_path=output_path,
            seeds=seeds,
            n_na=args.n_na,
            malicious_ratio=args.malicious_ratio,
            attack_type=args.attack_type,
            mixed_attack_enabled=mixed_attack_enabled,
            execution_cycles=execution_cycles,
            device_requested=device_requested,
            device_resolved=device_resolved,
        )
    elif mode == "3":
        output_path = args.output
        default_output = BASE_DIR / "results" / "load_balancing" / "selection_summary.json"
        if output_path == default_output:
            output_path = BASE_DIR / "results" / "load_balancing" / "ca_scale_sensitivity.json"
        run_ca_scale_sensitivity_experiment(
            steps=args.steps,
            output_path=output_path,
            seeds=seeds,
            malicious_ratio=args.malicious_ratio,
            attack_type=args.attack_type,
            mixed_attack_enabled=mixed_attack_enabled,
            execution_cycles=execution_cycles,
            device_requested=device_requested,
            device_resolved=device_resolved,
        )
    else:
        run_experiment(
            steps=args.steps,
            output_path=args.output,
            seeds=seeds,
            n_na=args.n_na,
            malicious_ratio=args.malicious_ratio,
            attack_type=args.attack_type,
            mixed_attack_enabled=mixed_attack_enabled,
            execution_cycles=execution_cycles,
            device_requested=device_requested,
            device_resolved=device_resolved,
        )
