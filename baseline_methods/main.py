#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
 Selection logic.
=====================================

Implementation note.
Selection logic.
Implementation note.
Visualization handling.
Visualization handling.

Implementation note.
- Random Selection: random-selection policy
Reputation update.
Selection logic.
Load-balancing hunger update.
Selection logic.

Implementation note.
    python main.py --test_strategy --strategy random --nas 10 --time_points 150
    python main.py --test_strategy --strategy reputation --nas 10 --time_points 100
"""

import os
import sys
import subprocess
import argparse
import time
import json
import pickle
import hashlib
import traceback
import random
import contextlib
import io
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import matplotlib.font_manager as fm

BASELINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASELINE_DIR.parent

# Visualization handling.
import matplotlib
matplotlib.use('Agg')  # Implementation note.
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

# Font configuration.
font_dir = Path(__file__).resolve().parent.parent / 'font'
font_dir = PROJECT_ROOT / 'font'
loaded_custom_font = False
times_font_files = ['times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf']
for font_name in times_font_files:
    font_path = font_dir / font_name
    if font_path.is_file():
        try:
            fm.fontManager.addfont(str(font_path))
            loaded_custom_font = True
        except Exception as exc:  # Font configuration.
            print(f"[warning] Font load failed {font_path.name}: {exc}")

preferred_font = 'Times New Roman' if loaded_custom_font else 'DejaVu Serif'
matplotlib.rcParams['font.family'] = preferred_font
matplotlib.rcParams['font.serif'] = [preferred_font]
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['axes.unicode_minus'] = False

# Implementation note.
sys.path.append(str(BASELINE_DIR))

# Implementation note.
try:
    from parameter import GlobalConfig
    from models import (
        RandomSelectionStrategy, ReputationBasedStrategy, BalancedReputationStrategy,
        HungerBasedStrategy, WeightedScoreStrategy, LinearThompsonSamplingStrategy, RoundRobinStrategy, DDQNModelStrategy,
        AdaptiveStrategy, EpsilonGreedyStrategy, MultiCriteriaStrategy, PartialSemiGreedyStrategy,
        GeneticAlgorithmStrategy, TMStrategy, RDRSSelectorStrategy, SelectorOnlyStrategy, SchedulerSelectorStrategy
    )
    from environment import NAEnvironment, NAConfig, create_baseline_environment

except ImportError as e:
    print(f" Module import failed: {e}")
    print("Please ensure parameter.py,models.py and environment.py files exist")
    sys.exit(1)

# Implementation note.
global_config = GlobalConfig()

# Visualization handling.
plt.rcParams['font.family'] = preferred_font
plt.rcParams['font.serif'] = [preferred_font]
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = global_config.visualization.FONT_SIZE

DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS = {
    'TMA': 0.60,
    'ME': 0.15,
    'OSA': 0.15,
    'OOA': 0.10
}

STRATEGY_DISPLAY_NAMES = {
    'random': 'Random',
    'reputation': 'Reputation',
    'weighted': 'Weighted',
    'lints': 'LinTS',
    'psg': 'PSG',
    'ddqn': 'DRL-DPKI',
    'selector_only': 'Selector-only',
    'rdrs_selector': 'RDRS + Selector',
    'scheduler_selector': 'SP-HMARL',
    'tm': 'TM',
}

# Implementation note.
# 2-bit config id ``ts`` (left-to-right): T=taint-memory; S=scheduler module.
ABLATION_MODULE_NAMES = {0: 'T', 1: 'S'}
ABLATION_MODULE_LABELS = {
    'T': 'Historical Taint-Memory',
    'S': 'Scheduler Module',
}
ABLATION_MODULE_SIDE = {'T': 'inference', 'S': 'inference'}

ABLATION_ALL_4_CONFIGS = sorted({
    f'{t}{s}'
    for t in '01' for s in '01'
})
# Back-compat aliases for older call sites / notes.
ABLATION_ALL_8_CONFIGS = ABLATION_ALL_4_CONFIGS
ABLATION_ALL_16_CONFIGS = ABLATION_ALL_4_CONFIGS

ABLATION_DEFAULT_SEEDS = [42, 123, 456, 789, 1024, 2048, 3090, 4096, 5555, 6174]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model_paths import (
    SELECTOR_FULL,
    SELECTOR_NORMAL,
    SELECTOR_ABLATION_NO_SLIDEWINDOW,
    SCHEDULER_FULL,
    SCHEDULER_ABLATION,
    selector_policy_path,
)

# Model handling.
ABLATION_SCHEDULER_DIR = SCHEDULER_ABLATION
FULL_SCHEDULER_DIR = SCHEDULER_FULL
TAINT_HIERARCHY_ABLATION_BASE = Path(
    PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'ablation_taint_hierarchy'
)
TAINT_HIERARCHY_DEFAULT_ATTACK_SUITE = ['TMA', 'OOA', 'ME', 'Mixed']

# Malicious-node handling.
ABLATION_DEFAULT_MALICIOUS_RATIOS = [0.10, 0.20, 0.30, 0.40, 0.50]

ABLATION_SWCS_WEIGHTS = {'w_sec': 0.5, 'w_perf': 0.3, 'w_delay': 0.2}


def ablation_expected_malicious_counts(n_na: int) -> List[int]:
    """Malicious NA counts for ``ABLATION_DEFAULT_MALICIOUS_RATIOS`` (same as ``run_ablation_eval``)."""
    n_na = int(n_na)
    return sorted({int(round(n_na * float(r))) for r in ABLATION_DEFAULT_MALICIOUS_RATIOS})


def ablation_eval_file_matches_current_grid(eval_path: Path, n_na: int) -> bool:
    """True if ``comparison_results.json`` matches current default ratio grid and ``n_na``."""
    if not eval_path.is_file():
        return False
    try:
        with open(str(eval_path), encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        return False
    expected = ablation_expected_malicious_counts(n_na)
    got = sorted(int(x) for x in data.get('malicious_counts', []))
    if got != expected:
        return False
    old_n = int(data.get('test_info', {}).get('n_na', n_na))
    return old_n == int(n_na)


def ablation_eval_has_metrics_by_repeat(eval_path: Path) -> bool:
    """True if JSON has scheduler-selector repeat metrics aligned with ``malicious_counts``."""
    if not eval_path.is_file():
        return False
    try:
        with open(str(eval_path), encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        return False
    mcounts = data.get('malicious_counts', [])
    if not mcounts:
        return False
    by_rep = data.get('strategies', {}).get('scheduler_selector', {}).get('metrics_by_repeat')
    if not isinstance(by_rep, list) or len(by_rep) != len(mcounts):
        return False
    for i in range(len(mcounts)):
        row = by_rep[i]
        if not isinstance(row, list) or len(row) < 1:
            return False
    return True


def ablation_eval_config_schema_current(eval_path: Path) -> bool:
    """True if eval JSON uses the 2-bit TS schema."""
    if not eval_path.is_file():
        return False
    try:
        with open(str(eval_path), encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        return False
    cid = (data.get('test_info') or {}).get('ablation_config_id', '')
    return isinstance(cid, str) and len(cid) == 2 and all(c in '01' for c in cid)


def ablation_eval_artifact_is_current(eval_path: Path, n_na: int) -> bool:
    """True if eval JSON matches grid, n_na, 2-bit schema, and includes per-repeat rows."""
    return (
        ablation_eval_config_schema_current(eval_path)
        and ablation_eval_file_matches_current_grid(eval_path, n_na)
        and ablation_eval_has_metrics_by_repeat(eval_path)
    )


def ablation_parse_config(config_id: str) -> Dict[str, bool]:
    """Parse 2-char ``ts`` config_id into module flags."""
    if not (isinstance(config_id, str) and len(config_id) == 2
            and all(c in '01' for c in config_id)):
        raise ValueError(
            f"Invalid ablation config_id: {config_id!r} (expected 2-char 0/1 string, order T,S)"
        )
    return {ABLATION_MODULE_NAMES[i]: config_id[i] == '1' for i in range(2)}


def ablation_validate_configs(config_list: List[str]) -> List[str]:
    """Validate, deduplicate, and sort a list of config_ids."""
    seen = set()
    result = []
    for cid in config_list:
        ablation_parse_config(cid)
        if cid not in seen:
            seen.add(cid)
            result.append(cid)
    return sorted(result)


def ablation_model_key(config_id: str) -> str:
    """Return the exact checkpoint role used by a 2-bit TS ablation config."""
    flags = ablation_parse_config(config_id)
    if not flags['S']:
        return 'SelectorOnly'
    return 'SchedulerSelectorFull' if flags['T'] else 'SchedulerSelectorNoTaintRisk'


def compute_swcs(malicious_na_selection_rate: float,
                 avg_success_rate: float,
                 avg_delay_level: float,
                 weights: Optional[Dict[str, float]] = None) -> float:
    """Safety-Weighted Composite Score (higher is better, 0~1)."""
    w = weights or ABLATION_SWCS_WEIGHTS
    return (w['w_sec'] * (1.0 - malicious_na_selection_rate)
            + w['w_perf'] * avg_success_rate
            + w['w_delay'] * (1.0 - avg_delay_level))


def compute_swcs_from_metrics(metrics: Dict[str, Any],
                              weights: Optional[Dict[str, float]] = None) -> float:
    """Convenience: compute SWCS directly from a metrics dict."""
    return compute_swcs(
        malicious_na_selection_rate=float(metrics.get('malicious_na_selection_rate', 0)),
        avg_success_rate=float(metrics.get('avg_success_rate', 0)),
        avg_delay_level=float(metrics.get('avg_delay_level', 0)),
        weights=weights,
    )
# Implementation note.


def set_all_seeds(seed: int):
    """
    Randomness and reproducibility settings.

    Args:
        Randomness and reproducibility settings.
    """
    random.seed(seed)
    np.random.seed(seed)

class ExperimentManager:
    """
    Implementation note.
    """

    @staticmethod
    def _convert_numpy_types(obj):
        """Recursively convert numpy scalars/arrays into JSON-serializable values."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        if isinstance(obj, (np.float64, np.float32, np.float16)):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, dict):
            return {
                key: ExperimentManager._convert_numpy_types(value)
                for key, value in obj.items()
            }
        if isinstance(obj, (list, tuple)):
            return [ExperimentManager._convert_numpy_types(item) for item in obj]
        return obj

    def __init__(self, config_name='STANDARD', save_dir=None):
        """
        Implementation note.

        Args:
            Implementation note.
            save_dir: resultsavedirectory
        """
        self.config = GlobalConfig()
        self.save_dir = save_dir or str(PROJECT_ROOT / 'baseline_methods' / 'results' / datetime.now().strftime('%Y%m%d_%H%M%S'))
        self.results_dir = Path(self.save_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        # Implementation note.
        self.experiment_data = {
            'start_time': datetime.now().isoformat(),
            'config_name': config_name,
            'save_dir': str(self.save_dir)
        }

        # State handling.
        self.warmup_snapshot_schema = 1
        if config_name == 'TAINT_HIERARCHY_ABLATION':
            self.warmup_cache_dir = self.results_dir / '_warmup_snapshots_disabled'
        else:
            self.warmup_cache_dir = PROJECT_ROOT / 'baseline_methods' / 'run_logs' / 'warmup_snapshots'
            self.warmup_cache_dir.mkdir(parents=True, exist_ok=True)

        print(" Experiment manager initialized")
        print(f" Result output directory: {self.results_dir.absolute()}")

    def initialize_environment(self, **kwargs):
        """
        Implementation note.

        Args:
            Parameter handling.
        """
        print(" Initializing experiment environment...")

        # Parameter handling.
        env_params = self.config.get_environment_params()
        env_params.update(kwargs)

        # Parameter handling.
        na_config_params = {
            'n_na': env_params['n_na'],
            'transactions_per_step': env_params.get('transactions_per_step', 1),
            'malicious_ratio': env_params.get('malicious_ratio', self.config.na_state.MALICIOUS_RATIO)  # Parameter handling.
        }

        # Implementation note.
        try:
            self.env = create_baseline_environment(NAConfig(**na_config_params))
            print(f" NAEnvironmentinitialized successfully: {na_config_params['n_na']}NA")
            print(f"   - malicious NA ratio: {na_config_params.get('malicious_ratio', self.config.na_state.MALICIOUS_RATIO):.1%}")
        except Exception as e:
            print(f" messageinitialization failed: {e}")
            raise

        # Implementation note.
        self.experiment_data['environment_info'] = env_params
        self.experiment_data['na_config'] = na_config_params

        return self.env

    def _build_warmup_cache_key(self, env: NAEnvironment, execution_cycles: int,
                                custom_key: Optional[str] = None) -> str:
        # Implementation note.
        malicious_set = set(getattr(env, 'malicious_attack_nas', set()))
        if not malicious_set:
            malicious_set = set(getattr(env, 'malicious_nas', set()))

        payload = {
            'n_na': int(env.config.n_na),
            'execution_cycles': int(execution_cycles),
            'transactions_per_step': int(env.config.transactions_per_step),
            'window_pack_interval': int(env.config.window_pack_interval),
            'window_queue_size': int(env.config.window_queue_size),
            'warmup_prefill_all_nas': bool(getattr(env.config, 'warmup_prefill_all_nas', True)),
            'warmup_seed_history_pack': bool(getattr(env.config, 'warmup_seed_history_pack', True)),
            'malicious_attack_enabled': bool(env.config.malicious_attack_enabled),
            'malicious_attack_type': str(env.config.malicious_attack_type),
            'malicious_attack_type_map': {
                str(k): str(v) for k, v in (getattr(env.config, 'malicious_attack_type_map', {}) or {}).items()
            },
            'malicious_indices': sorted(int(x) for x in malicious_set),
            'random_seed': None if env.config.random_seed is None else int(env.config.random_seed)
        }

        # Parameter handling.
        if custom_key is not None:
            payload['scenario_scope'] = str(custom_key)

        return json.dumps(payload, sort_keys=True, ensure_ascii=True)

    @staticmethod
    def _warmup_scope_with_model_fingerprint(strategy_name: str, strategy: Any, env: NAEnvironment,
                                             user_custom_key: Optional[str]) -> str:
        # Implementation note.
        parts: List[str] = []
        if user_custom_key:
            u = str(user_custom_key).strip()
            if u:
                parts.append(u)

        ckpt_parts = []
        for attr in ('model_path', 'selector_model_path'):
            raw = getattr(strategy, attr, None)
            if raw:
                ckpt_parts.append(str(raw))
        ckpt_raw = '|'.join(ckpt_parts)
        wm_hex = 'none'
        if ckpt_raw:
            try:
                p = Path(str(ckpt_raw)).expanduser().resolve()
                wm_hex = hashlib.sha256(p.as_posix().encode('utf-8')).hexdigest()[:12]
            except Exception:
                wm_hex = hashlib.sha256(str(ckpt_raw).encode('utf-8')).hexdigest()[:12]

        stain_i = int(bool(getattr(env.config, 'enable_stain_memory', False)))
        scheduler_on = int(strategy_name == 'scheduler_selector')
        sig = (
            f"wm={wm_hex}|stain={stain_i}|scheduler={scheduler_on}|strat={strategy_name}"
        )
        parts.append(sig)
        return "|".join(parts)

    @staticmethod
    def _ablation_context_for_ca_scale_profile(profile: Optional[str]) -> Optional[Dict[str, Any]]:
        # Model handling.
        if profile is None:
            return None
        pl = str(profile).strip().lower()
        if pl in ('', 'full', 'full_tm', 'tm_full'):
            return None
        if pl in ('models_normal', 'models-normal', 'normal', 'plain_tm', 'dpki_style'):
            return {
                'enable_stain_memory': False,
                'enable_dsea_risk_tier': False,
                'enable_adaptive_k': False,
            }
        raise ValueError(
            f"Unsupported ca_scale_profile: {profile!r};available: full_tm, models_normal"
        )

    @staticmethod
    def _reset_reused_strategy_state(strategy: Any) -> None:
        """Reset per-run mutable fields when a frozen strategy object is reused."""
        if strategy is None:
            return

        for attr in (
            'last_decision_state',
            'last_scheduler_meta',
            'selected_nas',
            'dynamic_target_high',
            'dynamic_target_low',
            'tm_safe_candidate_indices',
            '_ablation_disable_dsea',
            '_ablation_disable_adaptive_k',
        ):
            if hasattr(strategy, attr):
                if attr == 'last_scheduler_meta':
                    setattr(strategy, attr, {})
                elif attr == 'last_decision_state':
                    setattr(strategy, attr, None)
                elif attr in ('dynamic_target_high', 'dynamic_target_low',
                              'tm_safe_candidate_indices',
                              '_ablation_disable_dsea',
                              '_ablation_disable_adaptive_k'):
                    try:
                        delattr(strategy, attr)
                    except AttributeError:
                        pass
                else:
                    setattr(strategy, attr, None)

        if hasattr(strategy, 'window_fill_times'):
            strategy.window_fill_times = []
        if hasattr(strategy, 'decision_times'):
            strategy.decision_times = []
        if hasattr(strategy, 'total_window_fill_time'):
            strategy.total_window_fill_time = 0.0
        if hasattr(strategy, 'total_decision_time'):
            strategy.total_decision_time = 0.0
        if hasattr(strategy, 'decision_count'):
            strategy.decision_count = 0

    @staticmethod
    def _resolve_ca_scale_device(ca_scale_gpu: Optional[str]) -> str:
        """Resolve the torch device for CA scale runs, preferring a physical GPU id when available."""
        gpu = str(ca_scale_gpu if ca_scale_gpu is not None else '1').strip()
        if gpu.lower() in ('', 'none', 'cpu', '-1'):
            return 'cpu'
        try:
            import torch  # pylint: disable=import-outside-toplevel
            if not torch.cuda.is_available():
                return 'cpu'
            if gpu.isdigit():
                gpu_idx = int(gpu)
                if torch.cuda.device_count() > gpu_idx:
                    return f'cuda:{gpu_idx}'
            return 'cuda'
        except Exception:
            return 'cpu'

    def _resolve_warmup_cache_file(self, cache_key: str) -> Path:
        key_digest = hashlib.sha256(cache_key.encode('utf-8')).hexdigest()
        return self.warmup_cache_dir / f'warmup_{key_digest}.pkl'

    def _load_warmup_snapshot(self, env: NAEnvironment, cache_key: str) -> Optional[Dict[str, Any]]:
        # Success-rate handling.
        cache_file = self._resolve_warmup_cache_file(cache_key)
        if not cache_file.exists():
            return None

        try:
            with open(cache_file, 'rb') as f:
                payload = pickle.load(f)

            if int(payload.get('schema_version', -1)) != int(self.warmup_snapshot_schema):
                return None

            snapshot = payload.get('env_snapshot', None)
            if not isinstance(snapshot, dict):
                return None

            env.load_warmup_snapshot(snapshot)
            warmup_meta = payload.get('warmup_meta', {})
            return warmup_meta if isinstance(warmup_meta, dict) else {}
        except Exception as exc:
            print(f"[warning] Warm-up snapshot load failed; falling back to live warm-up: {exc}")
            return None

    def _save_warmup_snapshot(self, env: NAEnvironment, cache_key: str,
                              warmup_meta: Optional[Dict[str, Any]] = None) -> None:
        # Implementation note.
        cache_file = self._resolve_warmup_cache_file(cache_key)
        payload = {
            'schema_version': int(self.warmup_snapshot_schema),
            'saved_at': datetime.now().isoformat(),
            'cache_key': cache_key,
            'env_snapshot': env.export_warmup_snapshot(),
            'warmup_meta': warmup_meta or {}
        }

        with open(cache_file, 'wb') as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    def _append_cached_warmup_history(self, history: Dict[str, Any], env: NAEnvironment,
                                      execution_cycles: int,
                                      warmup_meta: Optional[Dict[str, Any]] = None) -> None:
        # Implementation note.
        n_na = int(env.config.n_na)
        selected_nas = list(range(n_na))
        warmup_meta = warmup_meta or {}

        cycle_rewards = [
            float(x) for x in (warmup_meta.get('cycle_rewards', []) or [])
        ]
        cycle_success_rates = [
            float(x) for x in (warmup_meta.get('cycle_success_rates', []) or [])
        ]

        if len(cycle_rewards) != int(execution_cycles):
            default_reward = float(warmup_meta.get('round_avg_reward', 0.0))
            cycle_rewards = [default_reward for _ in range(int(execution_cycles))]

        if len(cycle_success_rates) != int(execution_cycles):
            default_success = float(warmup_meta.get('round_avg_success', 0.0))
            cycle_success_rates = [default_success for _ in range(int(execution_cycles))]

        temp_step = env.current_step
        env.current_step = max(0, int(execution_cycles) - 1)
        current_success_rates = np.zeros(n_na, dtype=float)
        for na_id in range(n_na):
            current_success_rates[na_id] = env._get_malicious_attack_success_rate(na_id)
        env.current_step = temp_step

        weighted_success_rates, weighted_latencies = env._calculate_weighted_metrics()

        for cycle in range(int(execution_cycles)):
            time_point = cycle + 1

            history['time_points'].append(time_point)
            history['na_reputations'].append(env.na_reputations.copy())
            history['na_success_rates'].append(current_success_rates.copy())
            history['na_weighted_success_rates'].append(weighted_success_rates.copy())
            history['na_latencies'].append(weighted_latencies.copy())

            history['cycle_details'].append({
                'round': 1,
                'cycle': cycle + 1,
                'time_point': time_point,
                'selected_nas': selected_nas.copy(),
                'reward': float(cycle_rewards[cycle]),
                'success_rate': float(cycle_success_rates[cycle])
            })

        history['selection_rounds'].append(1)
        history['selected_nas_history'].append(selected_nas.copy())
        history['round_rewards'].append(float(np.mean(cycle_rewards)) if cycle_rewards else 0.0)
        history['round_success_rates'].append(float(np.mean(cycle_success_rates)) if cycle_success_rates else 0.0)

    def _compute_tm_safe_selection_plan(self, env: NAEnvironment,
                                        base_selected_na_count: int) -> Dict[str, Any]:
        # Selection logic.
        # Reputation update.
        n_na = int(env.config.n_na)
        base_count = int(max(1, base_selected_na_count))
        base_high_default = int(getattr(env.config, 'high_reputation_count', 3))
        base_low_default = int(getattr(env.config, 'low_reputation_count', 2))

        if n_na <= 0:
            return {
                'selected_na_count': 0,
                'system_risk': 0.0,
                'malicious_ratio': 0.0,
                'mean_risk': 0.0,
                'p80_risk': 0.0,
                'threshold': 0.35,
                'k_min': 0,
                'target_high': 0,
                'target_low': 0,
                'high_group_risk': 0.0,
                'low_group_risk': 0.0,
                'high_group_size': 0,
                'low_group_size': 0,
                'high_malicious_ratio': 0.0,
                'low_malicious_ratio': 0.0,
                'risk_tier': 'normal',
                'safe_candidate_count': 0,
                'safe_candidate_ratio': 0.0,
                'safe_high_group_size': 0,
                'safe_low_group_size': 0,
                'risk_filter_cutoff': 1.0,
                'risk_filter_quantile': 1.0,
                'safe_candidate_indices': [],
            }

        weighted_success_rates, weighted_delay_levels = env._calculate_weighted_metrics()
        success_rates = np.clip(np.asarray(weighted_success_rates, dtype=float), 0.0, 1.0)
        delay_levels = np.clip(np.asarray(weighted_delay_levels, dtype=float), 0.0, 1.0)

        failure_risks = 1.0 - success_rates
        anomaly_risks = np.sqrt(np.clip(failure_risks * delay_levels, 0.0, 1.0))

        # Implementation note.
        SUSPICION_W_FAIL = 0.50
        SUSPICION_W_DELAY = 0.30
        SUSPICION_W_ANOM = 0.20
        SUSPICION_THRESHOLD = 0.28

        suspicion_score = np.clip(
            SUSPICION_W_FAIL * failure_risks
            + SUSPICION_W_DELAY * delay_levels
            + SUSPICION_W_ANOM * anomaly_risks,
            0.0,
            1.0,
        )
        estimated_malicious_flags = (suspicion_score >= SUSPICION_THRESHOLD).astype(float)

        # Delay-related calculation.
        risk_scores = (
            0.60 * estimated_malicious_flags
            + 0.20 * delay_levels
            + 0.10 * failure_risks
            + 0.10 * anomaly_risks
        )

        mean_risk = float(np.mean(risk_scores))
        p80_risk = float(np.percentile(risk_scores, 80))
        system_risk = 0.6 * mean_risk + 0.4 * p80_risk
        malicious_ratio = float(np.mean(estimated_malicious_flags))

        # Malicious-node handling.
        threshold = float(np.clip(0.35 - 0.10 * malicious_ratio, 0.20, 0.35))
        if malicious_ratio >= 0.35 or system_risk >= 0.50:
            risk_tier = 'critical'
        elif malicious_ratio >= 0.20 or system_risk >= 0.40:
            risk_tier = 'high'
        elif malicious_ratio >= 0.10 or system_risk >= threshold:
            risk_tier = 'elevated'
        else:
            risk_tier = 'normal'

        # Implementation note.
        if risk_tier == 'critical':
            k_min = 1
            k_cap = min(base_count, 2)
            selected_count = k_cap
        elif risk_tier == 'high':
            k_min = min(base_count, 2)
            k_cap = min(base_count, 3)
            selected_count = k_cap
        elif risk_tier == 'elevated':
            k_min = min(base_count, max(2, base_count - 3))
            k_cap = min(base_count, 4)
            selected_count = min(k_cap, max(k_min, base_count - 1))
        else:
            k_min = max(1, base_count - 2)
            reduction_span = max(0, base_count - k_min)
            reduction_ratio = (threshold - system_risk) / max(threshold, 1e-9)
            reduction = int(np.round(reduction_ratio * reduction_span))
            selected_count = base_count - reduction

        selected_count = int(np.clip(selected_count, k_min, base_count))
        selected_count = min(selected_count, n_na)

        # Implementation note.
        reputations = np.asarray(env.na_reputations, dtype=float)
        rep_threshold = float(getattr(env.config, 'reputation_threshold', 6600.0))
        high_idx = np.where(reputations >= rep_threshold)[0]
        low_idx = np.where(reputations < rep_threshold)[0]
        high_group_size = int(len(high_idx))
        low_group_size = int(len(low_idx))

        def _group_stats(idx_arr: np.ndarray) -> Dict[str, float]:
            if idx_arr.size == 0:
                return {
                    'mean_risk': 0.0,
                    'p80_risk': 0.0,
                    'system_risk': 0.0,
                    'malicious_ratio': 0.0,
                }
            g_scores = risk_scores[idx_arr]
            g_mean = float(np.mean(g_scores))
            g_p80 = float(np.percentile(g_scores, 80))
            return {
                'mean_risk': g_mean,
                'p80_risk': g_p80,
                'system_risk': 0.6 * g_mean + 0.4 * g_p80,
                'malicious_ratio': float(np.mean(estimated_malicious_flags[idx_arr])),
            }

        high_stats = _group_stats(high_idx)
        low_stats = _group_stats(low_idx)

        # Reputation update.
        min_high = 1 if high_group_size > 0 else 0
        if risk_tier in ('high', 'critical') or malicious_ratio >= 0.40:
            min_low = 0
        else:
            min_low = 1 if low_group_size > 0 else 0

        # Implementation note.
        base_high = base_high_default
        base_low = base_low_default
        if base_high + base_low > base_count:
            # Implementation note.
            scaled_high = int(np.round(base_high * base_count / max(base_high + base_low, 1)))
            scaled_low = base_count - scaled_high
            base_high = max(min_high, scaled_high)
            base_low = max(min_low, scaled_low)

        def _group_target(stats: Dict[str, float], base_g: int, min_g: int,
                          group_size: int) -> int:
            if group_size <= 0:
                return 0
            g_sys = stats['system_risk']
            g_mal = stats['malicious_ratio']
            if risk_tier == 'critical':
                target = min_g
            elif risk_tier == 'high':
                target = max(min_g, base_g - 1)
            elif g_mal >= 0.2 or g_sys >= threshold:
                target = max(min_g, base_g - 1)
            else:
                reduction_span = max(0, base_g - min_g)
                reduction_ratio = (threshold - g_sys) / max(threshold, 1e-9)
                reduction = int(np.round(reduction_ratio * reduction_span))
                target = base_g - reduction
            target = int(np.clip(target, min_g, base_g))
            target = min(target, group_size)
            return target

        target_high = _group_target(high_stats, base_high, min_high if high_group_size > 0 else 0,
                                    high_group_size)
        target_low = _group_target(low_stats, base_low, min_low if low_group_size > 0 else 0,
                                   low_group_size)

        # Implementation note.
        if high_group_size == 0:
            target_high = 0
        if low_group_size == 0:
            target_low = 0

        total_target = target_high + target_low

        # Implementation note.
        if total_target > selected_count:
            # Implementation note.
            surplus = total_target - selected_count
            while surplus > 0:
                can_cut_high = target_high > (min_high if high_group_size > 0 else 0)
                can_cut_low = target_low > (min_low if low_group_size > 0 else 0)
                if not can_cut_high and not can_cut_low:
                    break
                if can_cut_high and (not can_cut_low
                                     or high_stats['system_risk'] >= low_stats['system_risk']):
                    target_high -= 1
                else:
                    target_low -= 1
                surplus -= 1
        elif total_target < selected_count:
            deficit = selected_count - total_target
            # Implementation note.
            while deficit > 0:
                can_grow_high = target_high < min(base_high, high_group_size)
                can_grow_low = target_low < min(base_low, low_group_size)
                if not can_grow_high and not can_grow_low:
                    break
                if can_grow_high and (not can_grow_low
                                       or high_stats['system_risk'] <= low_stats['system_risk']):
                    target_high += 1
                else:
                    target_low += 1
                deficit -= 1

        # Implementation note.
        target_high = int(np.clip(target_high, 0, high_group_size))
        target_low = int(np.clip(target_low, 0, low_group_size))
        # Selection logic.
        selected_count = target_high + target_low

        # Q-value analysis.
        if risk_tier == 'critical':
            filter_quantile = 0.45
            absolute_cutoff = threshold * 0.85
        elif risk_tier == 'high':
            filter_quantile = 0.50
            absolute_cutoff = threshold * 0.88
        elif risk_tier == 'elevated':
            filter_quantile = 0.60
            absolute_cutoff = threshold * 0.94
        else:
            filter_quantile = 0.90
            absolute_cutoff = 1.0

        quantile_cutoff = float(np.percentile(risk_scores, filter_quantile * 100))
        risk_filter_cutoff = float(min(quantile_cutoff, absolute_cutoff))
        safe_mask = risk_scores <= risk_filter_cutoff
        safe_indices = np.where(safe_mask)[0].astype(int).tolist()

        # Implementation note.
        if not safe_indices:
            safest_idx = int(np.argmin(risk_scores))
            safe_indices = [safest_idx]
            safe_mask[safest_idx] = True

        safe_high_group_size = int(np.sum(np.logical_and(reputations >= rep_threshold, safe_mask)))
        safe_low_group_size = int(np.sum(np.logical_and(reputations < rep_threshold, safe_mask)))
        safe_candidate_count = int(len(safe_indices))
        safe_candidate_ratio = float(safe_candidate_count / max(1, n_na))

        # Implementation note.
        selected_count = min(selected_count, safe_candidate_count)
        selected_count = int(max(1, selected_count))
        target_high = min(target_high, safe_high_group_size)
        target_low = min(target_low, safe_low_group_size)

        total_target = target_high + target_low
        if total_target > selected_count:
            overflow = total_target - selected_count
            while overflow > 0 and (target_high > 0 or target_low > 0):
                # Reputation update.
                if target_low > 0:
                    target_low -= 1
                elif target_high > 0:
                    target_high -= 1
                overflow -= 1
        elif total_target < selected_count:
            deficit = selected_count - total_target
            while deficit > 0:
                can_grow_high = target_high < safe_high_group_size
                can_grow_low = target_low < safe_low_group_size
                if not can_grow_high and not can_grow_low:
                    selected_count -= deficit
                    break
                if can_grow_high and (not can_grow_low or high_stats['system_risk'] <= low_stats['system_risk']):
                    target_high += 1
                else:
                    target_low += 1
                deficit -= 1

        return {
            'selected_na_count': selected_count,
            'system_risk': float(system_risk),
            'malicious_ratio': float(malicious_ratio),
            'mean_risk': float(mean_risk),
            'p80_risk': float(p80_risk),
            'threshold': float(threshold),
            'k_min': int(k_min),
            'target_high': int(target_high),
            'target_low': int(target_low),
            'high_group_risk': float(high_stats['system_risk']),
            'low_group_risk': float(low_stats['system_risk']),
            'high_group_size': int(high_group_size),
            'low_group_size': int(low_group_size),
            'high_malicious_ratio': float(high_stats['malicious_ratio']),
            'low_malicious_ratio': float(low_stats['malicious_ratio']),
            'risk_tier': risk_tier,
            'safe_candidate_count': safe_candidate_count,
            'safe_candidate_ratio': safe_candidate_ratio,
            'safe_high_group_size': safe_high_group_size,
            'safe_low_group_size': safe_low_group_size,
            'risk_filter_cutoff': risk_filter_cutoff,
            'risk_filter_quantile': float(filter_quantile),
            'safe_candidate_indices': [int(x) for x in safe_indices],
        }

    def _compute_rdrs_selection_plan(self, env: NAEnvironment,
                                     base_selected_na_count: int) -> Dict[str, Any]:
        """RDRS: reputation-based dynamic candidate reorganization.

        This baseline adapts reputation-based dynamic reorganization ideas to
        CA selection: reputation is the primary risk signal, recent service
        performance provides behavioral evidence, and group-level high-risk
        concentration controls how aggressively the candidate pool is rebuilt.
        It does not read simulator oracle labels.
        """
        n_na = int(env.config.n_na)
        base_count = int(max(1, base_selected_na_count))
        base_high_default = int(getattr(env.config, 'high_reputation_count', 3))
        base_low_default = int(getattr(env.config, 'low_reputation_count', 2))

        if n_na <= 0:
            return {
                'selected_na_count': 0,
                'system_risk': 0.0,
                'malicious_ratio': 0.0,
                'mean_risk': 0.0,
                'p80_risk': 0.0,
                'threshold': 0.35,
                'k_min': 0,
                'target_high': 0,
                'target_low': 0,
                'high_group_risk': 0.0,
                'low_group_risk': 0.0,
                'high_group_size': 0,
                'low_group_size': 0,
                'high_malicious_ratio': 0.0,
                'low_malicious_ratio': 0.0,
                'risk_tier': 'normal',
                'safe_candidate_count': 0,
                'safe_candidate_ratio': 0.0,
                'safe_high_group_size': 0,
                'safe_low_group_size': 0,
                'risk_filter_cutoff': 1.0,
                'risk_filter_quantile': 1.0,
                'safe_candidate_indices': [],
                'concentration_risk': 0.0,
            }

        weighted_success_rates, weighted_delay_levels = env._calculate_weighted_metrics()
        success_rates = np.clip(np.asarray(weighted_success_rates, dtype=float), 0.0, 1.0)
        delay_levels = np.clip(np.asarray(weighted_delay_levels, dtype=float), 0.0, 1.0)

        reputations = np.asarray(env.na_reputations, dtype=float)
        rep_min = float(getattr(env.config, 'reputation_min', 3300.0))
        rep_max = float(getattr(env.config, 'reputation_max', 10000.0))
        rep_threshold = float(getattr(env.config, 'reputation_threshold', 6600.0))
        rep_norm = np.clip((reputations - rep_min) / max(1.0, rep_max - rep_min), 0.0, 1.0)

        reputation_risks = 1.0 - rep_norm
        failure_risks = 1.0 - success_rates
        anomaly_risks = np.sqrt(np.clip(failure_risks * delay_levels, 0.0, 1.0))

        risk_scores = np.clip(
            0.40 * reputation_risks
            + 0.25 * failure_risks
            + 0.20 * delay_levels
            + 0.15 * anomaly_risks,
            0.0,
            1.0,
        )

        high_idx = np.where(reputations >= rep_threshold)[0]
        low_idx = np.where(reputations < rep_threshold)[0]
        high_group_size = int(len(high_idx))
        low_group_size = int(len(low_idx))

        high_risk_cutoff = float(np.percentile(risk_scores, 70))
        high_risk_flags = risk_scores >= high_risk_cutoff

        def _ratio_in_group(idx_arr: np.ndarray) -> float:
            if idx_arr.size == 0:
                return 0.0
            return float(np.mean(high_risk_flags[idx_arr]))

        high_group_high_risk_ratio = _ratio_in_group(high_idx)
        low_group_high_risk_ratio = _ratio_in_group(low_idx)
        concentration_risk = float(max(high_group_high_risk_ratio, low_group_high_risk_ratio))

        mean_risk = float(np.mean(risk_scores))
        p80_risk = float(np.percentile(risk_scores, 80))
        system_risk = float(0.50 * mean_risk + 0.30 * p80_risk + 0.20 * concentration_risk)
        malicious_ratio = float(np.mean(high_risk_flags))

        # Threshold is retained for compatibility with existing reporting.
        threshold = float(np.clip(0.40 - 0.12 * concentration_risk, 0.22, 0.40))
        if concentration_risk >= 0.55 or system_risk >= 0.56:
            risk_tier = 'critical'
        elif concentration_risk >= 0.40 or system_risk >= 0.46:
            risk_tier = 'high'
        elif concentration_risk >= 0.25 or system_risk >= 0.36:
            risk_tier = 'elevated'
        else:
            risk_tier = 'normal'

        if risk_tier == 'critical':
            k_min = max(1, min(base_count, base_count - 2))
            selected_count = max(1, base_count - 2)
        elif risk_tier == 'high':
            k_min = max(1, min(base_count, base_count - 1))
            selected_count = max(2, base_count - 1)
        else:
            k_min = base_count
            selected_count = base_count
        selected_count = int(np.clip(selected_count, 1, min(base_count, n_na)))

        def _group_stats(idx_arr: np.ndarray) -> Dict[str, float]:
            if idx_arr.size == 0:
                return {
                    'mean_risk': 0.0,
                    'p80_risk': 0.0,
                    'system_risk': 0.0,
                    'malicious_ratio': 0.0,
                }
            g_scores = risk_scores[idx_arr]
            g_mean = float(np.mean(g_scores))
            g_p80 = float(np.percentile(g_scores, 80))
            g_conc = float(np.mean(high_risk_flags[idx_arr]))
            return {
                'mean_risk': g_mean,
                'p80_risk': g_p80,
                'system_risk': float(0.50 * g_mean + 0.30 * g_p80 + 0.20 * g_conc),
                'malicious_ratio': g_conc,
            }

        high_stats = _group_stats(high_idx)
        low_stats = _group_stats(low_idx)

        # Reorganize quota toward the lower-risk reputation group while keeping
        # a small diversity quota unless the system is under high/critical risk.
        min_high = 1 if high_group_size > 0 else 0
        min_low = 0 if risk_tier in ('high', 'critical') else (1 if low_group_size > 0 else 0)
        base_high = min(base_high_default, high_group_size)
        base_low = min(base_low_default, low_group_size)

        target_high = min(base_high, high_group_size)
        target_low = min(base_low, low_group_size)
        total_target = target_high + target_low
        while total_target > selected_count:
            can_cut_high = target_high > min_high
            can_cut_low = target_low > min_low
            if not can_cut_high and not can_cut_low:
                break
            if can_cut_high and (not can_cut_low or high_stats['system_risk'] >= low_stats['system_risk']):
                target_high -= 1
            else:
                target_low -= 1
            total_target = target_high + target_low

        while total_target < selected_count:
            can_grow_high = target_high < high_group_size
            can_grow_low = target_low < low_group_size
            if not can_grow_high and not can_grow_low:
                break
            if can_grow_high and (not can_grow_low or high_stats['system_risk'] <= low_stats['system_risk']):
                target_high += 1
            else:
                target_low += 1
            total_target = target_high + target_low

        if risk_tier == 'critical':
            filter_quantile = 0.45
        elif risk_tier == 'high':
            filter_quantile = 0.60
        elif risk_tier == 'elevated':
            filter_quantile = 0.75
        else:
            filter_quantile = 0.90

        risk_filter_cutoff = float(np.percentile(risk_scores, filter_quantile * 100))
        safe_mask = risk_scores <= risk_filter_cutoff
        safe_indices = np.where(safe_mask)[0].astype(int).tolist()
        if not safe_indices:
            safest_idx = int(np.argmin(risk_scores))
            safe_indices = [safest_idx]
            safe_mask[safest_idx] = True

        safe_high_group_size = int(np.sum(np.logical_and(reputations >= rep_threshold, safe_mask)))
        safe_low_group_size = int(np.sum(np.logical_and(reputations < rep_threshold, safe_mask)))
        safe_candidate_count = int(len(safe_indices))
        safe_candidate_ratio = float(safe_candidate_count / max(1, n_na))

        selected_count = int(max(1, min(selected_count, safe_candidate_count)))
        target_high = int(min(target_high, safe_high_group_size))
        target_low = int(min(target_low, safe_low_group_size))

        total_target = target_high + target_low
        while total_target > selected_count and (target_high > 0 or target_low > 0):
            if target_low > 0 and (target_high <= 0 or low_stats['system_risk'] >= high_stats['system_risk']):
                target_low -= 1
            elif target_high > 0:
                target_high -= 1
            total_target = target_high + target_low

        while total_target < selected_count:
            can_grow_high = target_high < safe_high_group_size
            can_grow_low = target_low < safe_low_group_size
            if not can_grow_high and not can_grow_low:
                selected_count = total_target
                break
            if can_grow_high and (not can_grow_low or high_stats['system_risk'] <= low_stats['system_risk']):
                target_high += 1
            else:
                target_low += 1
            total_target = target_high + target_low

        selected_count = int(max(1, target_high + target_low))
        return {
            'selected_na_count': selected_count,
            'system_risk': float(system_risk),
            'malicious_ratio': float(malicious_ratio),
            'mean_risk': float(mean_risk),
            'p80_risk': float(p80_risk),
            'threshold': float(threshold),
            'k_min': int(k_min),
            'target_high': int(target_high),
            'target_low': int(target_low),
            'high_group_risk': float(high_stats['system_risk']),
            'low_group_risk': float(low_stats['system_risk']),
            'high_group_size': int(high_group_size),
            'low_group_size': int(low_group_size),
            'high_malicious_ratio': float(high_stats['malicious_ratio']),
            'low_malicious_ratio': float(low_stats['malicious_ratio']),
            'risk_tier': risk_tier,
            'safe_candidate_count': safe_candidate_count,
            'safe_candidate_ratio': safe_candidate_ratio,
            'safe_high_group_size': safe_high_group_size,
            'safe_low_group_size': safe_low_group_size,
            'risk_filter_cutoff': risk_filter_cutoff,
            'risk_filter_quantile': float(filter_quantile),
            'safe_candidate_indices': [int(x) for x in safe_indices],
            'concentration_risk': float(concentration_risk),
        }

    def _coerce_selected_nas(self, selected_nas: List[int], n_na: int,
                             expected_count: int,
                             allowed_indices: Optional[List[int]] = None) -> List[int]:
        # Implementation note.
        expected_count = int(max(0, expected_count))
        n_na = int(max(0, n_na))

        if expected_count == 0 or n_na == 0:
            return []

        allowed_set: Optional[set] = None
        if allowed_indices is not None:
            allowed_set = set()
            for idx in allowed_indices:
                idx_int = int(idx)
                if 0 <= idx_int < n_na:
                    allowed_set.add(idx_int)
            if not allowed_set:
                return []

        sanitized: List[int] = []
        seen = set()

        for na_id in (selected_nas or []):
            idx = int(na_id)
            if idx < 0 or idx >= n_na or idx in seen:
                continue
            if allowed_set is not None and idx not in allowed_set:
                continue
            sanitized.append(idx)
            seen.add(idx)
            if len(sanitized) >= expected_count:
                return sanitized

        # Implementation note.
        candidate_pool = sorted(allowed_set) if allowed_set is not None else list(range(n_na))
        for idx in candidate_pool:
            if idx in seen:
                continue
            sanitized.append(idx)
            if len(sanitized) >= expected_count:
                break

        return sanitized[:expected_count]

    def run_strategy_test(self, strategy_name='random', n_time_points=None, n_na=None,
                          na_config: Optional[NAConfig] = None, save_visuals: bool = True,
                          warmup_first_round: bool = False,
                          ddqn_model_path: Optional[str] = None,
                          tm_model_path: Optional[str] = None,
                          save_name: Optional[str] = None,
                          env_override: Optional[NAEnvironment] = None,
                          collect_tenure_inputs: bool = False,
                          warmup_cache_key: Optional[str] = None,
                          ablation_context: Optional[Dict[str, Any]] = None,
                          strategy_override: Optional[Any] = None,
                          save_strategy_results: bool = True,
                          warmup_cache_policy: str = 'readwrite',
                          suppress_strategy_stdout: bool = False,
                          strategy_seed: Optional[int] = None):
        """
        Implementation note.

        Args:
            Randomness and reproducibility settings.
            Implementation note.
            Implementation note.
            Implementation note.
            Visualization handling.
        """
        # Implementation note.
        # print("=" * 60)

        # Parameter handling.
        if n_time_points is None:
            n_time_points = self.config.training.N_TIME_POINTS
        if n_na is None:
            n_na = self.config.training.N_NA

        # Selection logic.
        selected_na_count = self.config.training.SELECTED_NA_COUNT
        base_selected_na_count = int(selected_na_count)
        execution_cycles = self.config.training.EXECUTION_CYCLES

        # Implementation note.
        if na_config is None:
            config = NAConfig(n_na=n_na, transactions_per_step=self.config.environment.TRANSACTIONS_PER_STEP)
        else:
            config = na_config
            n_na = config.n_na
        env = env_override if env_override is not None else create_baseline_environment(config)
        use_all_na_warmup_prefill = bool(
            warmup_first_round and getattr(env.config, 'warmup_prefill_all_nas', True)
        )

        # Transaction handling.
        if config.malicious_attack_type == 'TMA':
            expected_transactions_per_na = int(
                np.ceil(float(execution_cycles) * float(config.transactions_per_step))
            )
            env.config.tma_expected_transactions_per_na = max(1, expected_transactions_per_na)

        # ablation overrides: replace model path before strategy instantiation
        _abl = ablation_context or {}
        if _abl.get('tm_model_path') and strategy_name in ('tm', 'rdrs_selector'):
            tm_model_path = _abl['tm_model_path']

        warmup_cache_policy = str(warmup_cache_policy or 'readwrite').strip().lower()
        if warmup_cache_policy not in ('readwrite', 'read', 'off'):
            raise ValueError(
                f"Unsupported warmup_cache_policy: {warmup_cache_policy!r} "
                "(expected readwrite, read, or off)"
            )

        # Model handling.
        strategy_factories = {
            'random': lambda: RandomSelectionStrategy(),
            'reputation': lambda: ReputationBasedStrategy(),
            'balanced': lambda: BalancedReputationStrategy(),
            'hunger': lambda: HungerBasedStrategy(),
            'weighted': lambda: WeightedScoreStrategy(),
            'lints': lambda: LinearThompsonSamplingStrategy(seed=strategy_seed),
            'round_robin': lambda: RoundRobinStrategy(seed=42),
            'ddqn': lambda: DDQNModelStrategy(model_path=ddqn_model_path) if ddqn_model_path else DDQNModelStrategy(),
            'tm': lambda: TMStrategy(model_path=tm_model_path) if tm_model_path else TMStrategy(),
            'rdrs_selector': lambda: RDRSSelectorStrategy(model_path=tm_model_path) if tm_model_path else RDRSSelectorStrategy(),
            'selector_only': lambda: SelectorOnlyStrategy(),
            'scheduler_selector': lambda: SchedulerSelectorStrategy(
                scheduler_dir=_abl.get('scheduler_dir'),
                base_k=base_selected_na_count,
            ),
            'adaptive': lambda: AdaptiveStrategy(),
            'epsilon_greedy': lambda: EpsilonGreedyStrategy(),
            'multi_criteria': lambda: MultiCriteriaStrategy(),
            'psg': lambda: PartialSemiGreedyStrategy(),
            'ga': lambda: GeneticAlgorithmStrategy()
        }

        if strategy_name not in strategy_factories:
            raise ValueError(f"Unsupported policy: {strategy_name},supported policy: {list(strategy_factories.keys())}")

        if strategy_override is not None:
            strategy = strategy_override
            self._reset_reused_strategy_state(strategy)
        else:
            strategy = strategy_factories[strategy_name]()
        tm_dynamic_k_enabled = (strategy_name in ('tm', 'rdrs_selector'))

        # ablation: DSEA vs adaptive K are driven by the same S flag (merged in eval).
        _abl_dsea = _abl.get('enable_dsea_risk_tier', True)
        _abl_adaptive_k = _abl.get('enable_adaptive_k', True)
        if not _abl_dsea or not _abl_adaptive_k:
            strategy._ablation_disable_dsea = not _abl_dsea
            strategy._ablation_disable_adaptive_k = not _abl_adaptive_k

        # Selection logic.
        if 'enable_stain_memory' in _abl:
            env.config.enable_stain_memory = bool(_abl['enable_stain_memory'])
        else:
            env.config.enable_stain_memory = bool(getattr(strategy, 'use_stain_memory', False))
        env.config.disable_taint_aware_risk_inputs = bool(_abl.get('disable_taint_aware_risk_inputs', False))
        env.config.selected_na_count = int(base_selected_na_count)

        # Implementation note.
        # Implementation note.
        # Implementation note.
        # Implementation note.
        # Selection logic.
        # Implementation note.
        # Selection logic.
        # print()

        # Implementation note.
        history = {
            'selection_rounds': [],
            'time_points': [],
            'na_reputations': [],
            'na_success_rates': [],
            'na_weighted_success_rates': [],
            'na_latencies': [],
            'tenure_input_snapshots': [],
            'selected_nas_history': [],
            'round_rewards': [],
            'round_success_rates': [],
            'cycle_details': [],
            'tm_safety_history': [],
            'scheduler_selector_meta_history': []
        }

        def summarize_transactions(transactions):
            malicious_set = set(int(x) for x in env.malicious_nas)
            summary = {
                'transaction_count': 0,
                'successful_transaction_count': 0,
                'delay_level_sum': 0.0,
                'honest_transaction_count': 0,
                'honest_successful_transaction_count': 0,
                'honest_delay_level_sum': 0.0,
                'malicious_transaction_count': 0,
            }
            for tx in transactions or []:
                delay_level = float(tx.latency) / 2000.0
                summary['transaction_count'] += 1
                summary['successful_transaction_count'] += int(bool(tx.success))
                summary['delay_level_sum'] += delay_level
                if int(tx.na_id) in malicious_set:
                    summary['malicious_transaction_count'] += 1
                else:
                    summary['honest_transaction_count'] += 1
                    summary['honest_successful_transaction_count'] += int(bool(tx.success))
                    summary['honest_delay_level_sum'] += delay_level
            return summary

        # State handling.
        state = env.reset()

        # Implementation note.
        if warmup_first_round and getattr(env.config, 'warmup_seed_history_pack', True):
            env.seed_warmup_reference_pack_all_nas()
            state = env.get_state()

        initial_reputation_sum = np.sum(env.na_reputations)
        # Reputation update.

        # Selection logic.
        total_rounds = n_time_points // execution_cycles
        remaining_cycles = n_time_points % execution_cycles

        current_time_point = 0
        start_selection_round = 0

        warmup_cache_enabled = bool(
            use_all_na_warmup_prefill
            and total_rounds > 0
            and warmup_cache_policy in ('readwrite', 'read')
        )
        resolved_warmup_cache_key = None
        warmup_snapshot_loaded = False
        loaded_warmup_meta: Optional[Dict[str, Any]] = None
        warmup_snapshot_saved = False

        if warmup_cache_enabled:
            scope_key = self._warmup_scope_with_model_fingerprint(
                strategy_name, strategy, env, warmup_cache_key
            )
            resolved_warmup_cache_key = self._build_warmup_cache_key(
                env=env,
                execution_cycles=execution_cycles,
                custom_key=scope_key
            )

            loaded_warmup_meta = self._load_warmup_snapshot(env, resolved_warmup_cache_key)
            warmup_snapshot_loaded = loaded_warmup_meta is not None
            if warmup_snapshot_loaded:
                self._append_cached_warmup_history(
                    history,
                    env,
                    execution_cycles,
                    warmup_meta=loaded_warmup_meta
                )
                current_time_point = int(execution_cycles)
                start_selection_round = 1
                state = env.get_state()
                print("[info] Warm-up snapshot hit; skipped the first full warm-up simulation")

        # Selection logic.
        for selection_round in range(start_selection_round, total_rounds):
            # Selection logic.

            warmup_mode = warmup_first_round and selection_round == 0
            planned_na_count_before_decision = int(base_selected_na_count)
            tm_target_high = None
            tm_target_low = None
            tm_safe_candidate_indices = None
            if warmup_mode:
                env.config.selected_na_count = int(base_selected_na_count)
                planned_na_count_before_decision = int(env.config.selected_na_count)
                if tm_dynamic_k_enabled:
                    # Implementation note.
                    default_high = int(getattr(env.config, 'high_reputation_count', 3))
                    tm_target_high = int(max(1, min(default_high, planned_na_count_before_decision - 1)))
                    tm_target_low = int(max(1, planned_na_count_before_decision - tm_target_high))
                    setattr(strategy, 'dynamic_target_high', tm_target_high)
                    setattr(strategy, 'dynamic_target_low', tm_target_low)
                if use_all_na_warmup_prefill:
                    selected_nas = list(range(env.config.n_na))
                    # Sliding-window update.
                else:
                    warmup_order = list(range(env.config.n_na))
                    selected_nas = warmup_order[:selected_na_count]
                    # Implementation note.
                    # Selection logic.
            else:
                if tm_dynamic_k_enabled:
                    if strategy_name == 'rdrs_selector':
                        tm_plan = self._compute_rdrs_selection_plan(env, base_selected_na_count)
                    else:
                        tm_plan = self._compute_tm_safe_selection_plan(env, base_selected_na_count)
                    # Ablation: Module B off -> force normal tier (no risk assessment)
                    if getattr(strategy, '_ablation_disable_dsea', False):
                        tm_plan['risk_tier'] = 'normal'
                        tm_plan['system_risk'] = 0.0
                        tm_plan['mean_risk'] = 0.0
                        tm_plan['p80_risk'] = 0.0
                        tm_plan['malicious_ratio'] = 0.0
                    # Ablation: Module D off -> no K shrink, no candidate filtering
                    if getattr(strategy, '_ablation_disable_adaptive_k', False):
                        tm_plan['selected_na_count'] = int(base_selected_na_count)
                        tm_plan['k_min'] = int(base_selected_na_count)
                        tm_plan['safe_candidate_indices'] = list(range(int(env.config.n_na)))
                        tm_plan['safe_candidate_count'] = int(env.config.n_na)
                        tm_plan['safe_candidate_ratio'] = 1.0

                    env.config.selected_na_count = int(tm_plan['selected_na_count'])
                    planned_na_count_before_decision = int(env.config.selected_na_count)
                    tm_target_high = int(tm_plan.get('target_high', 0))
                    tm_target_low = int(tm_plan.get('target_low', 0))
                    tm_safe_candidate_indices = tm_plan.get('safe_candidate_indices', [])
                    setattr(strategy, 'dynamic_target_high', tm_target_high)
                    setattr(strategy, 'dynamic_target_low', tm_target_low)
                    setattr(strategy, 'tm_safe_candidate_indices', tm_safe_candidate_indices)
                    history['tm_safety_history'].append({
                        'round': int(selection_round + 1),
                        'selected_na_count': int(tm_plan['selected_na_count']),
                        'base_selected_na_count': int(base_selected_na_count),
                        'system_risk': float(tm_plan['system_risk']),
                        'mean_risk': float(tm_plan['mean_risk']),
                        'p80_risk': float(tm_plan['p80_risk']),
                        'malicious_ratio': float(tm_plan['malicious_ratio']),
                        'threshold': float(tm_plan['threshold']),
                        'k_min': int(tm_plan['k_min']),
                        'target_high': int(tm_plan.get('target_high', 0)),
                        'target_low': int(tm_plan.get('target_low', 0)),
                        'high_group_risk': float(tm_plan.get('high_group_risk', 0.0)),
                        'low_group_risk': float(tm_plan.get('low_group_risk', 0.0)),
                        'risk_tier': str(tm_plan.get('risk_tier', 'normal')),
                        'safe_candidate_count': int(tm_plan.get('safe_candidate_count', 0)),
                        'safe_candidate_ratio': float(tm_plan.get('safe_candidate_ratio', 0.0)),
                        'safe_high_group_size': int(tm_plan.get('safe_high_group_size', 0)),
                        'safe_low_group_size': int(tm_plan.get('safe_low_group_size', 0)),
                        'risk_filter_cutoff': float(tm_plan.get('risk_filter_cutoff', 1.0)),
                        'risk_filter_quantile': float(tm_plan.get('risk_filter_quantile', 1.0)),
                        'concentration_risk': float(tm_plan.get('concentration_risk', 0.0)),
                        'phase': 'selection_round'
                    })
                else:
                    env.config.selected_na_count = int(base_selected_na_count)
                    planned_na_count_before_decision = int(env.config.selected_na_count)
                    if hasattr(strategy, 'dynamic_target_high'):
                        delattr(strategy, 'dynamic_target_high')
                    if hasattr(strategy, 'dynamic_target_low'):
                        delattr(strategy, 'dynamic_target_low')
                    if hasattr(strategy, 'tm_safe_candidate_indices'):
                        delattr(strategy, 'tm_safe_candidate_indices')

                select_context = (
                    contextlib.redirect_stdout(io.StringIO())
                    if suppress_strategy_stdout else contextlib.nullcontext()
                )
                with select_context:
                    selected_nas = strategy.select(state, env)
                selected_nas = self._coerce_selected_nas(
                    selected_nas,
                    env.config.n_na,
                    env.config.selected_na_count,
                    allowed_indices=tm_safe_candidate_indices if tm_dynamic_k_enabled else None,
                )
                if strategy_name == 'scheduler_selector':
                    scheduler_meta = dict(getattr(strategy, 'last_scheduler_meta', {}) or {})
                    scheduler_meta['round'] = int(selection_round + 1)
                    scheduler_meta['selected_count'] = int(len(selected_nas))
                    scheduler_meta['phase'] = 'selection_round'
                    history['scheduler_selector_meta_history'].append(scheduler_meta)
                # Selection logic.

            if config.malicious_attack_type == 'TMA':
                env.begin_tenure(selected_nas, planned_cycles=execution_cycles)

            if collect_tenure_inputs and strategy_name in ('ddqn', 'tm', 'rdrs_selector'):
                decision_state = getattr(strategy, 'last_decision_state', None)
                if decision_state is None:
                    decision_state = np.array(state, copy=True)
                snapshot = self._build_tenure_input_snapshot(
                    env=env,
                    strategy_name=strategy_name,
                    selection_round=selection_round + 1,
                    decision_state=decision_state,
                    time_point_before_cycle=current_time_point,
                    planned_na_count_before_decision=planned_na_count_before_decision,
                    tm_target_high=tm_target_high,
                    tm_target_low=tm_target_low
                )
                history['tenure_input_snapshots'].append(snapshot)

            # Implementation note.
            round_rewards = []
            round_success_rates = []

            for cycle in range(execution_cycles):
                current_time_point += 1

                if warmup_mode and use_all_na_warmup_prefill:
                    # Sliding-window update.
                    next_state, reward, done, info = env.warmup_prefill_step_all_nas()
                else:
                    if warmup_mode:
                        start_idx = (cycle * selected_na_count) % len(warmup_order)
                        selected_nas = [warmup_order[(start_idx + i) % len(warmup_order)] for i in range(selected_na_count)]

                        if config.malicious_attack_type == 'TMA':
                            # Implementation note.
                            env.begin_tenure(selected_nas, planned_cycles=1)

                    # Implementation note.
                    next_state, reward, done, info = env.step(selected_nas)

                # Implementation note.
                round_rewards.append(reward)
                round_success_rates.append(info['success_rate'])

                # Implementation note.
                history['time_points'].append(current_time_point)
                history['na_reputations'].append(env.na_reputations.copy())

                # Malicious-node handling.
                # Implementation note.
                current_success_rates = np.zeros(env.config.n_na)
                for na_id in range(env.config.n_na):
                    # Success-rate handling.
                    temp_step = env.current_step
                    env.current_step = current_time_point - 1  # Implementation note.
                    current_success_rates[na_id] = env._get_malicious_attack_success_rate(na_id)
                    env.current_step = temp_step  # Implementation note.
                history['na_success_rates'].append(current_success_rates.copy())

                # next_state is built from the same weighted metrics returned by env.get_state().
                state_arr = np.asarray(next_state)
                if state_arr.ndim == 2 and state_arr.shape[1] >= 2:
                    weighted_success_rates = state_arr[:, 0].copy()
                    weighted_latencies = state_arr[:, 1].copy()
                else:
                    weighted_success_rates, weighted_latencies = env._calculate_weighted_metrics()
                history['na_weighted_success_rates'].append(weighted_success_rates.copy())
                history['na_latencies'].append(weighted_latencies.copy())

                history['cycle_details'].append({
                    'round': selection_round + 1,
                    'cycle': cycle + 1,
                    'time_point': current_time_point,
                    'selected_nas': selected_nas.copy(),
                    'reward': reward,
                    'success_rate': info['success_rate'],
                    **summarize_transactions(info.get('transactions', [])),
                })

                state = next_state

            # Implementation note.
            round_avg_reward = np.mean(round_rewards)
            round_avg_success = np.mean(round_success_rates)

            history['selection_rounds'].append(selection_round + 1)
            history['selected_nas_history'].append(selected_nas.copy())
            history['round_rewards'].append(round_avg_reward)
            history['round_success_rates'].append(round_avg_success)

            if (
                warmup_mode
                and use_all_na_warmup_prefill
                and resolved_warmup_cache_key is not None
                and not warmup_snapshot_loaded
                and not warmup_snapshot_saved
                and warmup_cache_policy == 'readwrite'
            ):
                self._save_warmup_snapshot(
                    env,
                    resolved_warmup_cache_key,
                    warmup_meta={
                        'round_avg_reward': float(round_avg_reward),
                        'round_avg_success': float(round_avg_success),
                        'cycle_rewards': [float(x) for x in round_rewards],
                        'cycle_success_rates': [float(x) for x in round_success_rates],
                    }
                )
                warmup_snapshot_saved = True
                print("[info] First full warm-up snapshot saved for reuse in later matching scenarios")

            current_reputation_sum = np.sum(env.na_reputations)
            # Implementation note.
            # Reward calculation details.
            # Success-rate handling.
            # Reputation update.

        # Implementation note.
        if remaining_cycles > 0:
            # Implementation note.
            tm_target_high = None
            tm_target_low = None
            tm_safe_candidate_indices = None
            if tm_dynamic_k_enabled:
                if strategy_name == 'rdrs_selector':
                    tm_plan = self._compute_rdrs_selection_plan(env, base_selected_na_count)
                else:
                    tm_plan = self._compute_tm_safe_selection_plan(env, base_selected_na_count)
                if getattr(strategy, '_ablation_disable_dsea', False):
                    tm_plan['risk_tier'] = 'normal'
                    tm_plan['system_risk'] = 0.0
                    tm_plan['mean_risk'] = 0.0
                    tm_plan['p80_risk'] = 0.0
                    tm_plan['malicious_ratio'] = 0.0
                if getattr(strategy, '_ablation_disable_adaptive_k', False):
                    tm_plan['selected_na_count'] = int(base_selected_na_count)
                    tm_plan['k_min'] = int(base_selected_na_count)
                    tm_plan['safe_candidate_indices'] = list(range(int(env.config.n_na)))
                    tm_plan['safe_candidate_count'] = int(env.config.n_na)
                    tm_plan['safe_candidate_ratio'] = 1.0
                env.config.selected_na_count = int(tm_plan['selected_na_count'])
                tm_target_high = int(tm_plan.get('target_high', 0))
                tm_target_low = int(tm_plan.get('target_low', 0))
                tm_safe_candidate_indices = tm_plan.get('safe_candidate_indices', [])
                setattr(strategy, 'dynamic_target_high', tm_target_high)
                setattr(strategy, 'dynamic_target_low', tm_target_low)
                setattr(strategy, 'tm_safe_candidate_indices', tm_safe_candidate_indices)
                history['tm_safety_history'].append({
                    'round': int(total_rounds + 1),
                    'selected_na_count': int(tm_plan['selected_na_count']),
                    'base_selected_na_count': int(base_selected_na_count),
                    'system_risk': float(tm_plan['system_risk']),
                    'mean_risk': float(tm_plan['mean_risk']),
                    'p80_risk': float(tm_plan['p80_risk']),
                    'malicious_ratio': float(tm_plan['malicious_ratio']),
                    'threshold': float(tm_plan['threshold']),
                    'k_min': int(tm_plan['k_min']),
                    'target_high': int(tm_plan.get('target_high', 0)),
                    'target_low': int(tm_plan.get('target_low', 0)),
                    'high_group_risk': float(tm_plan.get('high_group_risk', 0.0)),
                    'low_group_risk': float(tm_plan.get('low_group_risk', 0.0)),
                    'risk_tier': str(tm_plan.get('risk_tier', 'normal')),
                    'safe_candidate_count': int(tm_plan.get('safe_candidate_count', 0)),
                    'safe_candidate_ratio': float(tm_plan.get('safe_candidate_ratio', 0.0)),
                    'safe_high_group_size': int(tm_plan.get('safe_high_group_size', 0)),
                    'safe_low_group_size': int(tm_plan.get('safe_low_group_size', 0)),
                    'risk_filter_cutoff': float(tm_plan.get('risk_filter_cutoff', 1.0)),
                    'risk_filter_quantile': float(tm_plan.get('risk_filter_quantile', 1.0)),
                    'concentration_risk': float(tm_plan.get('concentration_risk', 0.0)),
                    'phase': 'remaining_cycles'
                })
            else:
                env.config.selected_na_count = int(base_selected_na_count)
                if hasattr(strategy, 'dynamic_target_high'):
                    delattr(strategy, 'dynamic_target_high')
                if hasattr(strategy, 'dynamic_target_low'):
                    delattr(strategy, 'dynamic_target_low')
                if hasattr(strategy, 'tm_safe_candidate_indices'):
                    delattr(strategy, 'tm_safe_candidate_indices')

            select_context = (
                contextlib.redirect_stdout(io.StringIO())
                if suppress_strategy_stdout else contextlib.nullcontext()
            )
            with select_context:
                selected_nas = strategy.select(state, env)
            selected_nas = self._coerce_selected_nas(
                selected_nas,
                env.config.n_na,
                env.config.selected_na_count,
                allowed_indices=tm_safe_candidate_indices if tm_dynamic_k_enabled else None,
            )
            if strategy_name == 'scheduler_selector':
                scheduler_meta = dict(getattr(strategy, 'last_scheduler_meta', {}) or {})
                scheduler_meta['round'] = int(total_rounds + 1)
                scheduler_meta['selected_count'] = int(len(selected_nas))
                scheduler_meta['phase'] = 'remaining_cycles'
                history['scheduler_selector_meta_history'].append(scheduler_meta)
            if config.malicious_attack_type == 'TMA':
                env.begin_tenure(selected_nas, planned_cycles=remaining_cycles)
            # Selection logic.

            round_rewards = []
            round_success_rates = []

            for cycle in range(remaining_cycles):
                current_time_point += 1

                next_state, reward, done, info = env.step(selected_nas)

                round_rewards.append(reward)
                round_success_rates.append(info['success_rate'])

                # Implementation note.
                history['time_points'].append(current_time_point)
                history['na_reputations'].append(env.na_reputations.copy())

                # Malicious-node handling.
                # Implementation note.
                current_success_rates = np.zeros(env.config.n_na)
                for na_id in range(env.config.n_na):
                    # Success-rate handling.
                    temp_step = env.current_step
                    env.current_step = current_time_point - 1  # Implementation note.
                    current_success_rates[na_id] = env._get_malicious_attack_success_rate(na_id)
                    env.current_step = temp_step  # Implementation note.
                history['na_success_rates'].append(current_success_rates.copy())

                state_arr = np.asarray(next_state)
                if state_arr.ndim == 2 and state_arr.shape[1] >= 2:
                    weighted_success_rates = state_arr[:, 0].copy()
                    weighted_latencies = state_arr[:, 1].copy()
                else:
                    weighted_success_rates, weighted_latencies = env._calculate_weighted_metrics()
                history['na_weighted_success_rates'].append(weighted_success_rates.copy())
                history['na_latencies'].append(weighted_latencies.copy())

                history['cycle_details'].append({
                    'round': total_rounds + 1,
                    'cycle': cycle + 1,
                    'time_point': current_time_point,
                    'selected_nas': selected_nas.copy(),
                    'reward': reward,
                    'success_rate': info['success_rate'],
                    **summarize_transactions(info.get('transactions', [])),
                })

                state = next_state

            # Implementation note.
            round_avg_reward = np.mean(round_rewards)
            round_avg_success = np.mean(round_success_rates)

            history['selection_rounds'].append(total_rounds + 1)
            history['selected_nas_history'].append(selected_nas.copy())
            history['round_rewards'].append(round_avg_reward)
            history['round_success_rates'].append(round_avg_success)

            # Reward calculation details.
            # Success-rate handling.

        # Implementation note.
        final_reputation_sum = np.sum(env.na_reputations)

        if warmup_first_round and history['cycle_details']:
            warmup_end_time_point = 0
            for cd in history['cycle_details']:
                if cd.get('round') == 1:
                    warmup_end_time_point = max(warmup_end_time_point, int(cd.get('time_point', 0)))

            if warmup_end_time_point > 0 and warmup_end_time_point <= len(history['na_reputations']):
                initial_reputation_sum = float(np.sum(history['na_reputations'][warmup_end_time_point - 1]))

        reputation_change = final_reputation_sum - initial_reputation_sum

        # print()
        if save_visuals:
            print(" Test result summary:")
            print("-" * 40)
            print(f"Initial reputation sum: {initial_reputation_sum:.2f}")
            print(f"Final reputation sum: {final_reputation_sum:.2f}")
            print(f"Reputation change: {reputation_change:+.2f}")
            print(f"Change rate: {(reputation_change/initial_reputation_sum)*100:+.2f}%")
            print(f"Total selection rounds: {len(history['selection_rounds'])}")
            print(f"Average round reward: {np.mean(history['round_rewards']):.2f}")
            print(f"Average round success rate: {np.mean(history['round_success_rates']):.1%}")

        result_strategy_name = save_name or strategy_name
        env.config.selected_na_count = int(base_selected_na_count)

        # Visualization handling.
        if save_strategy_results:
            self._save_strategy_results(result_strategy_name, history, env)
        if save_visuals:
            self._plot_strategy_performance(result_strategy_name, history)

        return history, reputation_change

    def _build_tenure_input_snapshot(self, env: NAEnvironment, strategy_name: str,
                                     selection_round: int, decision_state: np.ndarray,
                                     time_point_before_cycle: int,
                                     planned_na_count_before_decision: Optional[int] = None,
                                     tm_target_high: Optional[int] = None,
                                     tm_target_low: Optional[int] = None) -> dict:
        # State handling.
        state_arr = np.array(decision_state, dtype=float)
        if state_arr.ndim == 1:
            n_na = int(env.config.n_na)
            n_features = state_arr.size // n_na if n_na > 0 else 0
            if n_features > 0:
                state_arr = state_arr.reshape(n_na, n_features)

        malicious_set = set(getattr(env, 'malicious_nas', set()))
        if not malicious_set:
            malicious_set = set(getattr(env, 'malicious_attack_nas', set()))

        stain_scores = getattr(env, 'na_stain_scores', None)
        if stain_scores is None:
            stain_scores = np.zeros(int(env.config.n_na), dtype=float)

        ca_inputs = []
        n_features = int(state_arr.shape[1]) if state_arr.ndim == 2 else 0
        for na_id in range(int(env.config.n_na)):
            row = state_arr[na_id] if state_arr.ndim == 2 and na_id < state_arr.shape[0] else None
            ca_inputs.append({
                'na_id': int(na_id),
                'is_malicious': bool(na_id in malicious_set),
                'total_stain_score': float(stain_scores[na_id]) if na_id < len(stain_scores) else 0.0,
                'weighted_success_rate': float(row[0]) if row is not None and n_features > 0 else None,
                'weighted_delay_level': float(row[1]) if row is not None and n_features > 1 else None,
                'normalized_reputation': float(row[2]) if row is not None and n_features > 2 else None,
                'hunger': float(row[3]) if row is not None and n_features > 3 else None,
                'raw_success_rate': float(env.na_success_rates[na_id]),
                'raw_delay_level': float(env.na_delay_levels[na_id]),
                'raw_reputation': float(env.na_reputations[na_id])
            })

        return {
            'strategy_name': strategy_name,
            'selection_round': int(selection_round),
            'time_point_before_cycle': int(time_point_before_cycle),
            'planned_na_count_before_decision': (
                int(planned_na_count_before_decision)
                if planned_na_count_before_decision is not None else None
            ),
            'tm_target_high': int(tm_target_high) if tm_target_high is not None else None,
            'tm_target_low': int(tm_target_low) if tm_target_low is not None else None,
            'malicious_indices': sorted(int(idx) for idx in malicious_set),
            'ca_inputs': ca_inputs
        }

    def _save_drl_tm_tenure_inputs(self, entries: List[dict], filename: str,
                                   test_info: Optional[dict] = None):
        # Implementation note.
        def convert_numpy_types(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
                return int(obj)
            if isinstance(obj, (np.float64, np.float32, np.float16)):
                return float(obj)
            if isinstance(obj, np.bool_):
                return bool(obj)
            if isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [convert_numpy_types(v) for v in obj]
            return obj

        save_payload = {
            'test_info': {
                'generated_at': datetime.now().isoformat(),
                'strategies': ['ddqn', 'tm', 'rdrs_selector'],
                'note': 'Per-tenure CA input snapshot for DRL-DPKI/RDRS, including malicious CA labels and total stain scores'
            },
            'entries': convert_numpy_types(entries)
        }
        if test_info:
            save_payload['test_info'].update(convert_numpy_types(test_info))

        out_file = self.results_dir / filename
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(save_payload, f, indent=2, ensure_ascii=False)
        print(f" DRL-DPKI/RDRStenure input snapshot saved: {out_file}")

        # Malicious-node handling.
        self._save_malicious_stain_exports(entries=entries, source_filename=filename)

    def _build_malicious_stain_dataframe(self, entries: List[dict]) -> pd.DataFrame:
        # Malicious-node handling.
        rows = []

        for entry in entries or []:
            raw_strategy = str(entry.get('strategy_name', '')).strip().lower()
            if raw_strategy not in ('tm', 'rdrs_selector', 'ddqn'):
                continue

            if raw_strategy == 'ddqn':
                strategy_name = 'drl-dpki'
            elif raw_strategy == 'rdrs_selector':
                strategy_name = 'rdrs-selector'
            else:
                strategy_name = 'tm'
            malicious_count = int(entry.get('malicious_count', 0))
            scenario_seed = int(entry.get('scenario_seed', 0))
            repeat_id = entry.get('repeat_id', None)

            snapshots = entry.get('tenure_input_snapshots', []) or []
            selected_nas_history = entry.get('selected_nas_history', []) or []
            for snapshot in snapshots:
                selection_round = int(snapshot.get('selection_round', 0))
                time_point_before_cycle = int(snapshot.get('time_point_before_cycle', 0))
                planned_na_count_before_decision = snapshot.get('planned_na_count_before_decision', None)
                tm_target_high = snapshot.get('tm_target_high', None)
                tm_target_low = snapshot.get('tm_target_low', None)

                selected_in_round_set = set()
                if 1 <= selection_round <= len(selected_nas_history):
                    selected_in_round_set = set(int(x) for x in (selected_nas_history[selection_round - 1] or []))
                selected_na_count_in_round = int(len(selected_in_round_set))

                # Reputation update.
                # Reputation update.
                reputation_threshold = 6600.0
                na_group_by_rep = {}
                for ca_item in snapshot.get('ca_inputs', []) or []:
                    ca_na_id = int(ca_item.get('na_id', -1))
                    raw_rep = ca_item.get('raw_reputation', None)
                    norm_rep = ca_item.get('normalized_reputation', None)
                    if raw_rep is not None:
                        na_group_by_rep[ca_na_id] = bool(float(raw_rep) >= reputation_threshold)
                    elif norm_rep is not None:
                        na_group_by_rep[ca_na_id] = bool(float(norm_rep) >= 0.5)

                selected_high_count_in_round = 0
                for selected_na in selected_in_round_set:
                    if na_group_by_rep.get(int(selected_na), False):
                        selected_high_count_in_round += 1
                selected_low_count_in_round = int(selected_na_count_in_round - selected_high_count_in_round)

                for ca in snapshot.get('ca_inputs', []) or []:
                    if not bool(ca.get('is_malicious', False)):
                        continue

                    na_id = int(ca.get('na_id', -1))

                    row = {
                        'strategy_name': strategy_name,
                        'malicious_count': malicious_count,
                        'scenario_seed': scenario_seed,
                        'selection_round': selection_round,
                        'time_point_before_cycle': time_point_before_cycle,
                        'planned_na_count_before_decision': (
                            int(planned_na_count_before_decision)
                            if planned_na_count_before_decision is not None else None
                        ),
                        'tm_target_high': int(tm_target_high) if tm_target_high is not None else None,
                        'tm_target_low': int(tm_target_low) if tm_target_low is not None else None,
                        'selected_na_count_in_round': selected_na_count_in_round,
                        'selected_high_count_in_round': int(selected_high_count_in_round),
                        'selected_low_count_in_round': int(selected_low_count_in_round),
                        'na_id': na_id,
                        'selected_in_round': bool(na_id in selected_in_round_set),
                        'is_malicious': True,
                        'total_stain_score': float(ca.get('total_stain_score', 0.0)),
                        'weighted_success_rate': float(ca.get('weighted_success_rate', 0.0)),
                        'weighted_delay_level': float(ca.get('weighted_delay_level', 0.0)),
                        'normalized_reputation': float(ca.get('normalized_reputation', 0.0)),
                        'hunger': float(ca.get('hunger', 0.0)),
                        'raw_success_rate': float(ca.get('raw_success_rate', 0.0)),
                        'raw_delay_level': float(ca.get('raw_delay_level', 0.0)),
                        'raw_reputation': float(ca.get('raw_reputation', 0.0))
                    }
                    if repeat_id is not None:
                        row['repeat_id'] = int(repeat_id)
                    rows.append(row)

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        sort_cols = [
            c for c in ['strategy_name', 'malicious_count', 'scenario_seed', 'repeat_id',
                        'selection_round', 'time_point_before_cycle', 'na_id']
            if c in df.columns
        ]
        if sort_cols:
            df = df.sort_values(sort_cols).reset_index(drop=True)
        return df

    def _save_malicious_stain_exports(self, entries: List[dict], source_filename: str):
        # Malicious-node handling.
        df = self._build_malicious_stain_dataframe(entries)
        if df.empty:
            print(" No malicious CA stain data available for export")
            return

        stem = Path(source_filename).stem
        suffix = '_ci' if stem.endswith('_ci') else ''

        base_cols = [
            'malicious_count', 'scenario_seed', 'selection_round', 'time_point_before_cycle',
            'planned_na_count_before_decision', 'tm_target_high', 'tm_target_low', 'selected_na_count_in_round',
            'selected_high_count_in_round', 'selected_low_count_in_round',
            'na_id', 'selected_in_round', 'is_malicious', 'total_stain_score', 'weighted_success_rate',
            'weighted_delay_level', 'normalized_reputation', 'hunger', 'raw_success_rate',
            'raw_delay_level', 'raw_reputation'
        ]
        if 'repeat_id' in df.columns:
            base_cols.insert(2, 'repeat_id')

        tm_df = df[df['strategy_name'] == 'tm']
        rdrs_df = df[df['strategy_name'] == 'rdrs-selector']
        ddqn_df = df[df['strategy_name'] == 'drl-dpki']

        if not tm_df.empty:
            tm_out = self.results_dir / f'tm_all_malicious_stain{suffix}.csv'
            tm_df.loc[:, base_cols].to_csv(tm_out, index=False)
            print(f" TMmaliciousCAstain data saved: {tm_out}")

        if not rdrs_df.empty:
            rdrs_out = self.results_dir / f'rdrs_selector_all_malicious_stain{suffix}.csv'
            rdrs_df.loc[:, base_cols].to_csv(rdrs_out, index=False)
            print(f" RDRS+SelectormaliciousCAstain data saved: {rdrs_out}")

        if not ddqn_df.empty:
            ddqn_out = self.results_dir / f'drl_dpki_all_malicious_stain{suffix}.csv'
            ddqn_df.loc[:, base_cols].to_csv(ddqn_out, index=False)
            print(f" DRL-DPKImaliciousCAstain data saved: {ddqn_out}")

        merged_cols = ['strategy_name'] + base_cols
        merged_out = self.results_dir / f'drl_rdrs_all_malicious_stain{suffix}.csv'
        df.loc[:, merged_cols].to_csv(merged_out, index=False)
        print(f" DRL-DPKI/RDRSmaliciousCAstain data saved: {merged_out}")

    def _create_ddqn_ablation_instant_state_env(self, na_config: NAConfig) -> NAEnvironment:
        env = create_baseline_environment(na_config)

        def instant_weighted_metrics():
            n = int(env.config.n_na)
            succ = np.array([float(env._get_malicious_attack_success_rate(i)) for i in range(n)], dtype=float)
            delay = np.array([float(env._get_current_delay_level(i)) for i in range(n)], dtype=float)
            return succ, delay

        def instant_state() -> np.ndarray:
            succ, delay = instant_weighted_metrics()
            denom = float(env.config.reputation_max - env.config.reputation_min)
            denom = denom if denom != 0.0 else 1.0
            norm_rep = (env.na_reputations - float(env.config.reputation_min)) / denom
            return np.column_stack([succ, delay, norm_rep, env.na_hunger])

        env._calculate_weighted_metrics = instant_weighted_metrics
        env.get_state = instant_state
        env._pack_all_na_windows = lambda: None
        return env

    def _run_ddqn_ablation_instant_state(self, n_time_points: int, na_config: NAConfig, ddqn_model_path: str,
                                        warmup_first_round: bool = True,
                                        save_name: Optional[str] = None):
        env = self._create_ddqn_ablation_instant_state_env(na_config)
        return self.run_strategy_test(
            strategy_name='ddqn',
            n_time_points=int(n_time_points),
            n_na=int(na_config.n_na),
            na_config=na_config,
            save_visuals=False,
            warmup_first_round=bool(warmup_first_round),
            ddqn_model_path=str(ddqn_model_path),
            save_name=save_name,
            env_override=env
        )

    def _save_strategy_results(self, strategy_name, history, env):
        # Implementation note.
        results_dir = self.results_dir / 'strategy_results'
        results_dir.mkdir(exist_ok=True)

        # Implementation note.
        def convert_numpy_types(obj):
            # Implementation note.
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
                return int(obj)
            elif isinstance(obj, (np.float64, np.float32, np.float16)):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj

        # Implementation note.
        data = {
            'strategy_name': strategy_name,
            'selection_rounds': convert_numpy_types(history['selection_rounds']),
            'time_points': convert_numpy_types(history['time_points']),
            'round_rewards': convert_numpy_types(history['round_rewards']),
            'round_success_rates': convert_numpy_types(history['round_success_rates']),
            'selected_nas_history': convert_numpy_types(history['selected_nas_history']),
            'cycle_details': convert_numpy_types(history['cycle_details']),
            'na_success_rates_history': convert_numpy_types(history['na_success_rates']),
            'na_weighted_success_rates_history': convert_numpy_types(history['na_weighted_success_rates']),
            'na_reputations_history': convert_numpy_types(history['na_reputations']),
            'na_latencies_history': convert_numpy_types(history['na_latencies']),
            'final_na_reputations': convert_numpy_types(env.na_reputations),
            'final_na_success_rates': convert_numpy_types(env.na_success_rates)
        }

        with open(results_dir / f'{strategy_name}_results.json', 'w') as f:
            json.dump(data, f, indent=2)

        print(f" results saved to: {results_dir}")

    def _plot_strategy_performance(self, strategy_name, history):
        # Visualization handling.
        pass

    def _plot_na_with_selection_style(self, ax, time_points, data, selection_status, execution_cycles, label, color):
        # Implementation note.
        pass

    def _plot_performance_summary(self, strategy_name, history):
        # Implementation note.
        pass

    def _compute_malicious_order_by_mode(self, env: NAEnvironment, scenario_seed: int, mode: str) -> List[int]:
        if mode == 'random':
            rng = np.random.RandomState(scenario_seed)
            return [int(x) for x in rng.permutation(env.config.n_na).tolist()]
        return self._compute_malicious_order(env)

    def _resolve_scenario_seed(self, base_seed: int, malicious_count: int,
                               n_na: Optional[int] = None,
                               repeat_id: Optional[int] = None,
                               seed_policy: str = 'resample') -> int:
        # Implementation note.
        policy = str(seed_policy).strip().lower()
        if policy not in ('fixed', 'resample'):
            raise ValueError(f"Unsupported scenario seed policy: {seed_policy}")

        scenario_seed = int(base_seed)
        if n_na is not None:
            scenario_seed += int(n_na) * 100000

        # Randomness and reproducibility settings.
        if policy == 'resample':
            scenario_seed += int(malicious_count) * 9973

        if repeat_id is not None:
            scenario_seed += int(repeat_id) * 1000003

        return int(scenario_seed)

    def _sample_node_level_attack_types(self, malicious_indices: List[int], scenario_seed: int,
                                        attack_type: str = 'TMA',
                                        mixed_attack_enabled: bool = True,
                                        weights: Optional[Dict[str, float]] = None) -> Dict[int, str]:
        """
        Malicious-node handling.

        Malicious-node handling.
        """
        indices = [int(x) for x in malicious_indices]
        if not indices:
            return {}

        attack_type_normalized = str(attack_type).strip().upper()
        allowed_types = ('TMA', 'ME', 'OSA', 'OOA')

        if not mixed_attack_enabled or attack_type_normalized in ('ME', 'OSA', 'OOA'):
            return {idx: attack_type_normalized for idx in indices}
        if attack_type_normalized not in allowed_types:
            attack_type_normalized = 'TMA'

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

    def run_all_strategies_comparison_ci(self, n_time_points=None, n_na=None, seed=42, repeats: int = 10,
                                         attack_type: str = 'TMA',
                                         scenario_seed_policy: str = 'fixed',
                                         mixed_attack_enabled: bool = True,
                                         experiment_mode: str = 'compare_all_ci'):
        print(" Start repeated all-policy comparison experiment (CI)")
        print("=" * 60)

        if n_time_points is None:
            n_time_points = self.config.training.N_TIME_POINTS
        if n_na is None:
            n_na = self.config.training.N_NA

        all_strategies = ['random', 'reputation', 'weighted', 'lints', 'psg',
                          'ddqn', 'rdrs_selector', 'scheduler_selector']

        strategy_results = {
            strategy_name: {
                'metrics': [],
                'reputation_changes': [],
                'metrics_std': [],
                'metrics_ci95': [],
                'metrics_by_repeat': [],
            }
            for strategy_name in all_strategies
        }

        scenario_records = []
        drl_tm_tenure_entries = []

        malicious_counts = []
        for ratio in range(0, 55, 5):
            count = int(n_na * ratio / 100)
            malicious_counts.append(count)
        malicious_counts = sorted(list(set(malicious_counts)))

        base_env_params = self.config.get_environment_params()
        base_env_params['n_na'] = n_na
        # Malicious-node handling.
        base_env_params['malicious_attack_type'] = attack_type

        numeric_keys = [
            'malicious_na_selection_count',
            'malicious_na_selection_rate',
            'avg_delay_level',
            'reputation_change',
            'avg_success_rate',
            'total_selections',
            'transaction_count',
            'actual_transaction_count',
            'actual_successful_transaction_count',
            'actual_success_rate',
            'actual_avg_delay_level',
            'malicious_transaction_count',
            'honest_transaction_count',
            'honest_selected_success_rate',
            'honest_selected_avg_delay_level',
            'avg_committee_size',
        ]

        for malicious_count in malicious_counts:
            print(f"\n maliciousNA count: {malicious_count}")
            print("-" * 40)

            scenario_repeat_records = []

            per_strategy_repeat_metrics = {name: [] for name in all_strategies}

            for repeat_id in range(int(repeats)):
                scenario_seed = self._resolve_scenario_seed(
                    base_seed=seed,
                    malicious_count=malicious_count,
                    n_na=n_na,
                    repeat_id=repeat_id,
                    seed_policy=scenario_seed_policy
                )

                set_all_seeds(scenario_seed)
                probe_params = base_env_params.copy()
                probe_params['malicious_attack_enabled'] = False
                probe_params['malicious_attack_indices'] = []
                probe_config = NAConfig(**probe_params)
                probe_env = create_baseline_environment(probe_config)

                attack_order = self._compute_malicious_order_by_mode(probe_env, scenario_seed, 'random')
                malicious_indices = attack_order[:malicious_count]
                malicious_attack_type_map = self._sample_node_level_attack_types(
                    malicious_indices=malicious_indices,
                    scenario_seed=scenario_seed,
                    attack_type=attack_type,
                    mixed_attack_enabled=mixed_attack_enabled
                )

                scenario_repeat_records.append({
                    'repeat_id': repeat_id,
                    'scenario_seed': scenario_seed,
                    'malicious_indices': malicious_indices,
                    'attack_order': attack_order,
                    'malicious_attack_type_map': {str(k): v for k, v in malicious_attack_type_map.items()}
                })

                for strategy_name in all_strategies:
                    print(f"\r  Testing policy: {strategy_name} | repeat {repeat_id + 1}/{repeats}", end='')

                    set_all_seeds(scenario_seed)
                    scenario_params = base_env_params.copy()
                    scenario_params['malicious_attack_enabled'] = malicious_count > 0
                    scenario_params['malicious_attack_indices'] = malicious_indices.copy()
                    scenario_params['malicious_attack_type_map'] = malicious_attack_type_map.copy()

                    na_config = NAConfig(**scenario_params)

                    try:
                        history, _ = self.run_strategy_test(
                            strategy_name=strategy_name,
                            n_time_points=n_time_points,
                            n_na=n_na,
                            na_config=na_config,
                            save_visuals=False,
                            warmup_first_round=True,
                            collect_tenure_inputs=(strategy_name in ('ddqn', 'rdrs_selector')),
                            ablation_context=(
                                {'enable_stain_memory': False}
                                if strategy_name == 'rdrs_selector' else None
                            ),
                            warmup_cache_key=(
                                f"compare_all_ci|n_na={int(n_na)}|tp={int(n_time_points)}|"
                                f"seed={int(scenario_seed)}|attack={attack_type}|strategy={strategy_name}|"
                                f"attack_map={json.dumps(malicious_attack_type_map, sort_keys=True, ensure_ascii=True)}"
                            ),
                            strategy_seed=scenario_seed,
                        )

                        if strategy_name in ('ddqn', 'rdrs_selector'):
                            drl_tm_tenure_entries.append({
                                'malicious_count': int(malicious_count),
                                'repeat_id': int(repeat_id),
                                'scenario_seed': int(scenario_seed),
                                'strategy_name': strategy_name,
                                'malicious_indices': [int(x) for x in malicious_indices],
                                'malicious_attack_type_map': {str(k): v for k, v in malicious_attack_type_map.items()},
                                'selected_nas_history': history.get('selected_nas_history', []),
                                'tenure_input_snapshots': history.get('tenure_input_snapshots', [])
                            })

                        metrics = self._calculate_strategy_metrics(
                            history,
                            strategy_name,
                            malicious_indices,
                            scenario_seed,
                            scenario_params
                        )
                        per_strategy_repeat_metrics[strategy_name].append(metrics)

                    except Exception as e:
                        per_strategy_repeat_metrics[strategy_name].append(None)

            print()

            scenario_records.append({
                'malicious_count': malicious_count,
                'repeats': scenario_repeat_records
            })

            for strategy_name in all_strategies:
                valid_metrics = [m for m in per_strategy_repeat_metrics[strategy_name] if m is not None]
                if not valid_metrics:
                    strategy_results[strategy_name]['metrics'].append(None)
                    strategy_results[strategy_name]['reputation_changes'].append(None)
                    strategy_results[strategy_name]['metrics_std'].append(None)
                    strategy_results[strategy_name]['metrics_ci95'].append(None)
                    strategy_results[strategy_name]['metrics_by_repeat'].append([])
                    continue

                n_valid = len(valid_metrics)
                strategy_results[strategy_name]['metrics_by_repeat'].append(valid_metrics)

                mean_metrics = {'strategy_name': strategy_name}
                std_metrics = {'strategy_name': strategy_name}
                ci95_metrics = {'strategy_name': strategy_name}

                for key in numeric_keys:
                    values = np.array(
                        [float(m[key]) for m in valid_metrics if m.get(key) is not None],
                        dtype=float,
                    )
                    if values.size == 0:
                        mean_metrics[key] = None
                        std_metrics[key] = None
                        ci95_metrics[key] = None
                        continue
                    mean_val = float(np.mean(values))
                    std_val = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
                    ci_val = float(1.96 * std_val / np.sqrt(values.size)) if values.size > 1 else 0.0

                    if key in (
                        'total_selections',
                        'transaction_count',
                        'actual_transaction_count',
                        'actual_successful_transaction_count',
                        'malicious_transaction_count',
                        'honest_transaction_count',
                    ):
                        mean_metrics[key] = int(round(mean_val))
                    else:
                        mean_metrics[key] = mean_val

                    std_metrics[key] = std_val
                    ci95_metrics[key] = ci_val

                strategy_results[strategy_name]['metrics'].append(mean_metrics)
                strategy_results[strategy_name]['reputation_changes'].append(mean_metrics['reputation_change'])
                strategy_results[strategy_name]['metrics_std'].append(std_metrics)
                strategy_results[strategy_name]['metrics_ci95'].append(ci95_metrics)

        self._generate_comparison_report(
            strategy_results,
            malicious_counts,
            scenario_records,
            n_time_points,
            n_na,
            seed,
            extra_test_info={
                'attack_type': attack_type,
                'mixed_attack_enabled': bool(mixed_attack_enabled),
                'mix_granularity': 'node_level' if mixed_attack_enabled else 'single_type',
                'node_level_attack_weights': DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS if mixed_attack_enabled else None,
                'rdrs_selector_enable_stain_memory': False,
                'experiment_mode': str(experiment_mode),
                'strategy_seed_policy': 'scenario_seed',
            }
        )

        self._save_drl_tm_tenure_inputs(
            entries=drl_tm_tenure_entries,
            filename='drl_tm_tenure_inputs_ci.json',
            test_info={
                'mode': 'compare_all_ci',
                'n_time_points': int(n_time_points),
                'n_na': int(n_na),
                'seed': int(seed),
                'repeats': int(repeats),
                'attack_type': attack_type,
                'mixed_attack_enabled': bool(mixed_attack_enabled),
                'mix_granularity': 'node_level' if mixed_attack_enabled else 'single_type',
                'node_level_attack_weights': DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS if mixed_attack_enabled else None,
                'rdrs_selector_enable_stain_memory': False
            }
        )

        return strategy_results

    def run_all_strategies_comparison(self, n_time_points=None, n_na=None, seed=42,
                                      malicious_selection_mode: str = 'random',
                                      attack_type: str = 'TMA',
                                      scenario_seed_policy: str = 'fixed',
                                      mixed_attack_enabled: bool = True):
        """
        Implementation note.

        Args:
            Implementation note.
            Implementation note.
            Randomness and reproducibility settings.
        """
        print(" Start all-policy comparison test")
        print("=" * 60)

        # Parameter handling.
        if n_time_points is None:
            n_time_points = self.config.training.N_TIME_POINTS
        if n_na is None:
            n_na = self.config.training.N_NA

        # Implementation note.
        all_strategies = ['random', 'reputation', 'weighted', 'lints', 'psg',
                          'ddqn', 'rdrs_selector', 'scheduler_selector']

        strategy_results = {
            strategy_name: {
                'metrics': [],
                'reputation_changes': []
            }
            for strategy_name in all_strategies
        }

        scenario_records = []
        drl_tm_tenure_entries = []

        # Malicious-node handling.
        malicious_counts = []
        for ratio in range(0, 55, 5):  # 0, 5, 10, ..., 50
            count = int(n_na * ratio / 100)
            malicious_counts.append(count)
        # Implementation note.
        malicious_counts = sorted(list(set(malicious_counts)))

        base_env_params = self.config.get_environment_params()
        base_env_params['n_na'] = n_na
        # Malicious-node handling.
        base_env_params['malicious_attack_type'] = attack_type

        for malicious_count in malicious_counts:
            print(f"\n maliciousNA count: {malicious_count}")
            print("-" * 40)

            scenario_seed = self._resolve_scenario_seed(
                base_seed=seed,
                malicious_count=malicious_count,
                n_na=n_na,
                seed_policy=scenario_seed_policy
            )

            # Malicious-node handling.
            set_all_seeds(scenario_seed)
            probe_params = base_env_params.copy()
            probe_params['malicious_attack_enabled'] = False
            probe_params['malicious_attack_indices'] = []
            probe_config = NAConfig(**probe_params)
            probe_env = create_baseline_environment(probe_config)
            attack_order = self._compute_malicious_order_by_mode(probe_env, scenario_seed, malicious_selection_mode)
            malicious_indices = attack_order[:malicious_count]
            malicious_attack_type_map = self._sample_node_level_attack_types(
                malicious_indices=malicious_indices,
                scenario_seed=scenario_seed,
                attack_type=attack_type,
                mixed_attack_enabled=mixed_attack_enabled
            )

            scenario_records.append({
                'malicious_count': malicious_count,
                'malicious_indices': malicious_indices,
                'attack_order': attack_order,
                'malicious_attack_type_map': {str(k): v for k, v in malicious_attack_type_map.items()}
            })

            for strategy_name in all_strategies:
                print(f"\n Testing policy: {strategy_name} (maliciousNA: {malicious_indices})")
                print("~" * 40)

                set_all_seeds(scenario_seed)
                scenario_params = base_env_params.copy()
                scenario_params['malicious_attack_enabled'] = malicious_count > 0
                scenario_params['malicious_attack_indices'] = malicious_indices.copy()
                scenario_params['malicious_attack_type_map'] = malicious_attack_type_map.copy()

                na_config = NAConfig(**scenario_params)

                try:
                    history, reputation_change = self.run_strategy_test(
                        strategy_name=strategy_name,
                        n_time_points=n_time_points,
                        n_na=n_na,
                        na_config=na_config,
                        save_visuals=False,
                        warmup_first_round=True,
                        collect_tenure_inputs=(strategy_name in ('ddqn', 'rdrs_selector')),
                        ablation_context=(
                            {'enable_stain_memory': False}
                            if strategy_name == 'rdrs_selector' else None
                        ),
                        warmup_cache_key=(
                            f"compare_all|n_na={int(n_na)}|tp={int(n_time_points)}|"
                            f"seed={int(scenario_seed)}|attack={attack_type}|mode={malicious_selection_mode}|"
                            f"strategy={strategy_name}|"
                            f"attack_map={json.dumps(malicious_attack_type_map, sort_keys=True, ensure_ascii=True)}"
                        )
                    )

                    if strategy_name in ('ddqn', 'rdrs_selector'):
                        drl_tm_tenure_entries.append({
                            'malicious_count': int(malicious_count),
                            'scenario_seed': int(scenario_seed),
                            'strategy_name': strategy_name,
                            'malicious_indices': [int(x) for x in malicious_indices],
                            'malicious_attack_type_map': {str(k): v for k, v in malicious_attack_type_map.items()},
                            'selected_nas_history': history.get('selected_nas_history', []),
                            'tenure_input_snapshots': history.get('tenure_input_snapshots', [])
                        })

                    metrics = self._calculate_strategy_metrics(
                        history,
                        strategy_name,
                        malicious_indices,
                        scenario_seed,
                        scenario_params
                    )
                    strategy_results[strategy_name]['metrics'].append(metrics)
                    strategy_results[strategy_name]['reputation_changes'].append(reputation_change)

                    print(f" {strategy_name} policy test complete (malicious NA count: {malicious_count})")

                except Exception as e:
                    print(f" {strategy_name} policy test failed: {e}")
                    strategy_results[strategy_name]['metrics'].append(None)
                    strategy_results[strategy_name]['reputation_changes'].append(None)

        # Implementation note.
        self._generate_comparison_report(
            strategy_results,
            malicious_counts,
            scenario_records,
            n_time_points,
            n_na,
            seed,
            extra_test_info={
                'attack_type': attack_type,
                'mixed_attack_enabled': bool(mixed_attack_enabled),
                'mix_granularity': 'node_level' if mixed_attack_enabled else 'single_type',
                'node_level_attack_weights': DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS if mixed_attack_enabled else None,
                'rdrs_selector_enable_stain_memory': False
            }
        )

        self._save_drl_tm_tenure_inputs(
            entries=drl_tm_tenure_entries,
            filename='drl_tm_tenure_inputs.json',
            test_info={
                'mode': 'compare_all',
                'n_time_points': int(n_time_points),
                'n_na': int(n_na),
                'seed': int(seed),
                'malicious_selection_mode': malicious_selection_mode,
                'attack_type': attack_type,
                'mixed_attack_enabled': bool(mixed_attack_enabled),
                'mix_granularity': 'node_level' if mixed_attack_enabled else 'single_type',
                'node_level_attack_weights': DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS if mixed_attack_enabled else None,
                'rdrs_selector_enable_stain_memory': False
            }
        )

        return {
            'strategies': strategy_results,
            'malicious_counts': malicious_counts,
            'scenario_records': scenario_records
        }

    def run_attack_type_robustness(self, n_time_points=None, n_na=None, seed=42,
                                   repeats: int = 10,
                                   malicious_ratio: float = 0.30,
                                   malicious_selection_mode: str = 'random',
                                   scenario_seed_policy: str = 'fixed'):
        """Evaluate strategy robustness across ME/OSA/OOA/TMA/Mixed attack modes."""
        print(" startattack-type robustness experiment")
        print("=" * 60)

        if n_time_points is None:
            n_time_points = self.config.training.N_TIME_POINTS
        if n_na is None:
            n_na = self.config.training.N_NA

        repeats = max(1, int(repeats))
        malicious_ratio = float(np.clip(float(malicious_ratio), 0.0, 1.0))
        malicious_count = int(round(int(n_na) * malicious_ratio))
        malicious_count = int(np.clip(malicious_count, 0, int(n_na)))

        attack_scenarios = [
            {'label': 'ME', 'attack_type': 'ME', 'mixed_attack_enabled': False},
            {'label': 'OSA', 'attack_type': 'OSA', 'mixed_attack_enabled': False},
            {'label': 'OOA', 'attack_type': 'OOA', 'mixed_attack_enabled': False},
            {'label': 'TMA', 'attack_type': 'TMA', 'mixed_attack_enabled': False},
            {'label': 'Mixed', 'attack_type': 'TMA', 'mixed_attack_enabled': True},
        ]
        all_strategies = [
            'random', 'reputation', 'weighted', 'lints', 'psg', 'ddqn',
            'rdrs_selector', 'scheduler_selector'
        ]
        numeric_keys = [
            'malicious_na_selection_count',
            'malicious_na_selection_rate',
            'avg_delay_level',
            'reputation_change',
            'avg_success_rate',
            'total_selections',
            'transaction_count',
        ]

        strategy_results = {
            strategy_name: {
                'metrics': [],
                'metrics_std': [],
                'metrics_ci95': [],
                'metrics_by_repeat': [],
            }
            for strategy_name in all_strategies
        }
        scenario_records = []

        base_env_params = self.config.get_environment_params()
        base_env_params['n_na'] = int(n_na)

        repeat_contexts = []
        for repeat_id in range(repeats):
            scenario_seed = self._resolve_scenario_seed(
                base_seed=seed,
                malicious_count=malicious_count,
                n_na=n_na,
                repeat_id=repeat_id,
                seed_policy=scenario_seed_policy,
            )
            set_all_seeds(scenario_seed)
            probe_params = base_env_params.copy()
            probe_params['malicious_attack_enabled'] = False
            probe_params['malicious_attack_indices'] = []
            probe_config = NAConfig(**probe_params)
            probe_env = create_baseline_environment(probe_config)
            attack_order = self._compute_malicious_order_by_mode(
                probe_env,
                scenario_seed,
                malicious_selection_mode,
            )
            malicious_indices = attack_order[:malicious_count]
            repeat_contexts.append({
                'repeat_id': int(repeat_id),
                'scenario_seed': int(scenario_seed),
                'attack_order': [int(x) for x in attack_order],
                'malicious_indices': [int(x) for x in malicious_indices],
            })

        for attack_cfg in attack_scenarios:
            attack_label = attack_cfg['label']
            attack_type = attack_cfg['attack_type']
            mixed_attack_enabled = bool(attack_cfg['mixed_attack_enabled'])
            print(f"\n attack type: {attack_label}")
            print("-" * 40)

            scenario_repeat_records = []
            per_strategy_repeat_metrics = {name: [] for name in all_strategies}

            for ctx in repeat_contexts:
                repeat_id = int(ctx['repeat_id'])
                scenario_seed = int(ctx['scenario_seed'])
                malicious_indices = [int(x) for x in ctx['malicious_indices']]

                malicious_attack_type_map = self._sample_node_level_attack_types(
                    malicious_indices=malicious_indices,
                    scenario_seed=scenario_seed,
                    attack_type=attack_type,
                    mixed_attack_enabled=mixed_attack_enabled,
                )
                scenario_repeat_records.append({
                    'repeat_id': repeat_id,
                    'scenario_seed': scenario_seed,
                    'malicious_indices': malicious_indices,
                    'attack_order': [int(x) for x in ctx['attack_order']],
                    'malicious_attack_type_map': {
                        str(k): str(v) for k, v in malicious_attack_type_map.items()
                    },
                })

                attack_map_json = json.dumps(
                    {str(k): v for k, v in malicious_attack_type_map.items()},
                    sort_keys=True,
                    ensure_ascii=True,
                )

                for strategy_name in all_strategies:
                    print(
                        f"\r  strategy: {strategy_name} | {attack_label} | "
                        f"repeat {repeat_id + 1}/{repeats}",
                        end='',
                    )
                    set_all_seeds(scenario_seed)
                    scenario_params = base_env_params.copy()
                    scenario_params['malicious_attack_enabled'] = malicious_count > 0
                    scenario_params['malicious_attack_indices'] = malicious_indices.copy()
                    scenario_params['malicious_attack_type'] = attack_type
                    scenario_params['malicious_attack_type_map'] = malicious_attack_type_map.copy()

                    na_config = NAConfig(**scenario_params)

                    try:
                        history, _ = self.run_strategy_test(
                            strategy_name=strategy_name,
                            n_time_points=n_time_points,
                            n_na=n_na,
                            na_config=na_config,
                            save_visuals=False,
                            warmup_first_round=True,
                            collect_tenure_inputs=False,
                            save_strategy_results=False,
                            ablation_context=(
                                {'enable_stain_memory': False}
                                if strategy_name == 'rdrs_selector' else None
                            ),
                            warmup_cache_key=(
                                f"attack_robustness|n_na={int(n_na)}|tp={int(n_time_points)}|"
                                f"seed={int(scenario_seed)}|attack_label={attack_label}|"
                                f"attack={attack_type}|mixed={int(mixed_attack_enabled)}|"
                                f"strategy={strategy_name}|attack_map={attack_map_json}"
                            ),
                        )

                        metrics = self._calculate_strategy_metrics(
                            history,
                            strategy_name,
                            malicious_indices,
                            scenario_seed,
                            scenario_params,
                        )
                        metrics['attack_scenario'] = attack_label
                        metrics['repeat_id'] = repeat_id
                        per_strategy_repeat_metrics[strategy_name].append(metrics)
                    except Exception as e:
                        print(
                            f"\n {strategy_name} failed "
                            f"(attack={attack_label}, repeat={repeat_id}): {e}"
                        )
                        per_strategy_repeat_metrics[strategy_name].append(None)

            print()
            scenario_records.append({
                'attack_scenario': attack_label,
                'attack_type': attack_type,
                'mixed_attack_enabled': mixed_attack_enabled,
                'repeats': scenario_repeat_records,
            })

            for strategy_name in all_strategies:
                valid_metrics = [
                    m for m in per_strategy_repeat_metrics[strategy_name]
                    if m is not None
                ]
                strategy_results[strategy_name]['metrics_by_repeat'].append(
                    [
                        self._convert_numpy_types(m) if m is not None else None
                        for m in per_strategy_repeat_metrics[strategy_name]
                    ]
                )
                if not valid_metrics:
                    strategy_results[strategy_name]['metrics'].append(None)
                    strategy_results[strategy_name]['metrics_std'].append(None)
                    strategy_results[strategy_name]['metrics_ci95'].append(None)
                    continue

                n_valid = len(valid_metrics)
                mean_metrics = {
                    'strategy_name': strategy_name,
                    'attack_scenario': attack_label,
                }
                std_metrics = {
                    'strategy_name': strategy_name,
                    'attack_scenario': attack_label,
                }
                ci95_metrics = {
                    'strategy_name': strategy_name,
                    'attack_scenario': attack_label,
                }
                for key in numeric_keys:
                    values = np.array([float(m[key]) for m in valid_metrics], dtype=float)
                    mean_val = float(np.mean(values))
                    std_val = float(np.std(values, ddof=1)) if n_valid > 1 else 0.0
                    ci_val = float(1.96 * std_val / np.sqrt(n_valid)) if n_valid > 1 else 0.0
                    if key in ('total_selections', 'transaction_count'):
                        mean_metrics[key] = int(round(mean_val))
                    else:
                        mean_metrics[key] = mean_val
                    std_metrics[key] = std_val
                    ci95_metrics[key] = ci_val

                strategy_results[strategy_name]['metrics'].append(mean_metrics)
                strategy_results[strategy_name]['metrics_std'].append(std_metrics)
                strategy_results[strategy_name]['metrics_ci95'].append(ci95_metrics)

        save_data = {
            'experiment_type': 'attack_type_robustness',
            'test_info': {
                'test_date': datetime.now().isoformat(),
                'n_time_points': int(n_time_points),
                'n_na': int(n_na),
                'seed': int(seed),
                'repeats': int(repeats),
                'malicious_ratio': float(malicious_ratio),
                'malicious_count': int(malicious_count),
                'malicious_selection_mode': str(malicious_selection_mode),
                'scenario_seed_policy': str(scenario_seed_policy),
                'attack_scenarios': [cfg['label'] for cfg in attack_scenarios],
                'node_level_attack_weights': DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS,
                'strategy_order': all_strategies,
                'strategy_display_names': {
                    name: STRATEGY_DISPLAY_NAMES.get(name, name)
                    for name in all_strategies
                },
                'rdrs_selector_enable_stain_memory': False,
            },
            'attack_scenarios': [cfg['label'] for cfg in attack_scenarios],
            'malicious_ratio': float(malicious_ratio),
            'malicious_count': int(malicious_count),
            'scenario_records': scenario_records,
            'strategies': strategy_results,
        }

        out_file = self.results_dir / 'attack_robustness_results.json'
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(self._convert_numpy_types(save_data), f, indent=2, ensure_ascii=False)

        print("\n attack-type robustness experimentcomplete!")
        print(f" results saved to: {out_file}")
        return save_data

    def run_drl_cold_warm_comparison(self, n_time_points=None, n_na=None, seed=42,
                                     malicious_selection_mode: str = 'random',
                                     scenario_seed_policy: str = 'resample'):
        """
        Malicious-node handling.
        """
        print(" start DRL-DPKI cold/warm start comparison test")
        print("=" * 60)

        if n_time_points is None:
            n_time_points = self.config.training.N_TIME_POINTS
        if n_na is None:
            n_na = self.config.training.N_NA

        comparison_dir = PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison'
        comparison_dir.mkdir(exist_ok=True)

        # Malicious-node handling.
        malicious_counts = []
        for ratio in range(0, 55, 5):  # 0, 5, 10, ..., 50
            count = int(n_na * ratio / 100)
            malicious_counts.append(count)
        # Implementation note.
        malicious_counts = sorted(list(set(malicious_counts)))

        base_env_params = self.config.get_environment_params()
        base_env_params['n_na'] = n_na

        results = {
            'cold': {'metrics': [], 'label': 'Cold Start'},
            'warm': {'metrics': [], 'label': 'Warm Start'}
        }

        for malicious_count in malicious_counts:
            print(f"\n maliciousNA count: {malicious_count}")
            print("-" * 40)

            scenario_seed = self._resolve_scenario_seed(
                base_seed=seed,
                malicious_count=malicious_count,
                n_na=n_na,
                seed_policy=scenario_seed_policy
            )

            # Malicious-node handling.
            set_all_seeds(scenario_seed)
            probe_params = base_env_params.copy()
            probe_params['malicious_attack_enabled'] = False
            probe_params['malicious_attack_indices'] = []
            probe_config = NAConfig(**probe_params)
            probe_env = create_baseline_environment(probe_config)
            attack_order = self._compute_malicious_order_by_mode(probe_env, scenario_seed, malicious_selection_mode)
            malicious_indices = attack_order[:malicious_count]

            scenario_params = base_env_params.copy()
            scenario_params['malicious_attack_enabled'] = malicious_count > 0
            scenario_params['malicious_attack_indices'] = malicious_indices.copy()
            na_config = NAConfig(**scenario_params)

            # Implementation note.
            try:
                set_all_seeds(scenario_seed)
                history_cold, rep_change_cold = self.run_strategy_test(
                    strategy_name='ddqn',
                    n_time_points=n_time_points,
                    n_na=n_na,
                    na_config=na_config,
                    save_visuals=False,
                    warmup_first_round=False
                )
                metrics_cold = self._calculate_strategy_metrics(
                    history_cold, 'ddqn', malicious_indices, scenario_seed, scenario_params
                )
                results['cold']['metrics'].append(metrics_cold)
            except Exception as e:
                print(f" cold startmessagefailed: {e}")
                results['cold']['metrics'].append(None)

            # Implementation note.
            try:
                set_all_seeds(scenario_seed)
                history_warm, rep_change_warm = self.run_strategy_test(
                    strategy_name='ddqn',
                    n_time_points=n_time_points,
                    n_na=n_na,
                    na_config=na_config,
                    save_visuals=False,
                    warmup_first_round=False
                )
                metrics_warm = self._calculate_strategy_metrics(
                    history_warm, 'ddqn', malicious_indices, scenario_seed, scenario_params
                )
                results['warm']['metrics'].append(metrics_warm)
            except Exception as e:
                print(f" warm startmessagefailed: {e}")
                results['warm']['metrics'].append(None)

        self._save_drl_cold_warm_results(results, malicious_counts, comparison_dir, n_na, seed)

        return {
            'results': results,
            'malicious_counts': malicious_counts,
            'save_dir': comparison_dir
        }

    def run_drl_slidewindow_ablation_comparison(self, n_time_points=None, n_na=None, seed=42,
                                                repeats: int = 10,
                                                malicious_selection_mode: str = 'random',
                                                scenario_seed_policy: str = 'resample'):
        print(" starttime sliding-window ablation comparison (DRL-DPKI)")
        print("=" * 60)

        if n_time_points is None:
            n_time_points = self.config.training.N_TIME_POINTS
        if n_na is None:
            n_na = self.config.training.N_NA

        full_model_path = selector_policy_path(SELECTOR_FULL)
        ablation_model_path = selector_policy_path(SELECTOR_ABLATION_NO_SLIDEWINDOW)

        if not full_model_path.is_file():
            raise FileNotFoundError(f"model file does not exist: {full_model_path}")
        if not ablation_model_path.is_file():
            raise FileNotFoundError(f"model file does not exist: {ablation_model_path}")

        base_env_params = self.config.get_environment_params()
        base_env_params['n_na'] = n_na

        malicious_counts = []
        for ratio in range(0, 55, 5):
            count = int(n_na * ratio / 100)
            malicious_counts.append(count)
        malicious_counts = sorted(list(set(malicious_counts)))

        strategies = {
            'drl_full': {
                'model_path': str(full_model_path),
                'window_queue_size': None
            },
            'drl_ablation_no_slidewindow': {
                'model_path': str(ablation_model_path),
                'window_queue_size': 0
            }
        }

        numeric_keys = [
            'malicious_na_selection_count',
            'malicious_na_selection_rate',
            'avg_delay_level',
            'reputation_change',
            'avg_success_rate',
            'total_selections',
            'transaction_count',
            'avg_committee_size',
            'avg_scheduler_final_k',
            'avg_scheduler_candidate_pool_k',
        ]

        strategy_results = {
            name: {
                'metrics': [],
                'reputation_changes': [],
                'metrics_std': [],
                'metrics_ci95': []
            }
            for name in strategies.keys()
        }

        scenario_records = []

        for malicious_count in malicious_counts:
            print(f"\n maliciousNA count: {malicious_count}")
            print("-" * 40)

            scenario_repeat_records = []
            per_strategy_repeat_metrics = {name: [] for name in strategies.keys()}

            for repeat_id in range(int(repeats)):
                scenario_seed = self._resolve_scenario_seed(
                    base_seed=seed,
                    malicious_count=malicious_count,
                    n_na=n_na,
                    repeat_id=repeat_id,
                    seed_policy=scenario_seed_policy
                )

                set_all_seeds(scenario_seed)
                probe_params = base_env_params.copy()
                probe_params['malicious_attack_enabled'] = False
                probe_params['malicious_attack_indices'] = []
                probe_config = NAConfig(**probe_params)
                probe_env = create_baseline_environment(probe_config)
                attack_order = self._compute_malicious_order_by_mode(probe_env, scenario_seed, malicious_selection_mode)
                malicious_indices = attack_order[:malicious_count]

                scenario_repeat_records.append({
                    'repeat_id': repeat_id,
                    'scenario_seed': scenario_seed,
                    'malicious_indices': malicious_indices,
                    'attack_order': attack_order
                })

                for run_name, run_cfg in strategies.items():
                    print(f"\r  Run: {run_name} | repeat {repeat_id + 1}/{int(repeats)}", end='')

                    set_all_seeds(scenario_seed)

                    scenario_params = base_env_params.copy()
                    scenario_params['malicious_attack_enabled'] = malicious_count > 0
                    scenario_params['malicious_attack_indices'] = malicious_indices.copy()

                    window_queue_size = run_cfg.get('window_queue_size')
                    if window_queue_size is not None:
                        scenario_params['window_queue_size'] = int(window_queue_size)

                    na_config = NAConfig(**scenario_params)

                    try:
                        if run_name == 'drl_ablation_no_slidewindow':
                            history, _ = self._run_ddqn_ablation_instant_state(
                                n_time_points=int(n_time_points),
                                na_config=na_config,
                                ddqn_model_path=run_cfg['model_path'],
                                warmup_first_round=False,
                                save_name=f"{run_name}_m{malicious_count}_r{repeat_id}"
                            )
                        else:
                            history, _ = self.run_strategy_test(
                                strategy_name='ddqn',
                                n_time_points=n_time_points,
                                n_na=n_na,
                                na_config=na_config,
                                save_visuals=False,
                                warmup_first_round=False,
                                ddqn_model_path=run_cfg['model_path'],
                                save_name=f"{run_name}_m{malicious_count}_r{repeat_id}"
                            )

                        metrics = self._calculate_strategy_metrics(
                            history,
                            run_name,
                            malicious_indices,
                            scenario_seed,
                            scenario_params
                        )
                        per_strategy_repeat_metrics[run_name].append(metrics)

                    except Exception as e:
                        print(f"\n {run_name} messagefailed (repeat {repeat_id}): {e}")
                        per_strategy_repeat_metrics[run_name].append(None)

            print()

            scenario_records.append({
                'malicious_count': malicious_count,
                'repeats': scenario_repeat_records
            })

            for run_name in strategies.keys():
                valid_metrics = [m for m in per_strategy_repeat_metrics[run_name] if m is not None]
                if not valid_metrics:
                    strategy_results[run_name]['metrics'].append(None)
                    strategy_results[run_name]['reputation_changes'].append(None)
                    strategy_results[run_name]['metrics_std'].append(None)
                    strategy_results[run_name]['metrics_ci95'].append(None)
                    continue

                n_valid = len(valid_metrics)

                mean_metrics = {'strategy_name': run_name}
                std_metrics = {'strategy_name': run_name}
                ci95_metrics = {'strategy_name': run_name}

                for key in numeric_keys:
                    values = np.array([float(m[key]) for m in valid_metrics], dtype=float)
                    mean_val = float(np.mean(values))
                    std_val = float(np.std(values, ddof=1)) if n_valid > 1 else 0.0
                    ci_val = float(1.96 * std_val / np.sqrt(n_valid)) if n_valid > 1 else 0.0

                    if key in ('total_selections', 'transaction_count'):
                        mean_metrics[key] = int(round(mean_val))
                    else:
                        mean_metrics[key] = mean_val

                    std_metrics[key] = std_val
                    ci95_metrics[key] = ci_val

                strategy_results[run_name]['metrics'].append(mean_metrics)
                strategy_results[run_name]['reputation_changes'].append(mean_metrics['reputation_change'])
                strategy_results[run_name]['metrics_std'].append(std_metrics)
                strategy_results[run_name]['metrics_ci95'].append(ci95_metrics)

        self._generate_comparison_report(
            strategy_results,
            malicious_counts,
            scenario_records,
            n_time_points,
            n_na,
            seed
        )

        return {
            'strategies': strategy_results,
            'malicious_counts': malicious_counts,
            'scenario_records': scenario_records
        }

    def run_ca_scale_sensitivity(self, n_time_points=None, scales=None, seed=42,
                                 malicious_selection_mode: str = 'random',
                                 warmup_first_round: bool = True,
                                 scenario_seed_policy: str = 'fixed',
                                 repeats: int = 5,
                                 attack_type: str = 'TMA',
                                 mixed_attack_enabled: bool = True,
                                 tm_model_path: Optional[str] = None,
                                 result_basename: Optional[str] = None,
                                 model_tag: Optional[str] = None,
                                 ca_scale_profile: Optional[str] = None,
                                 ca_scale_strategy: str = 'scheduler_selector',
                                 ca_scale_gpu: Optional[str] = '1',
                                 committee_base_k_by_scale: Optional[Dict[int, int]] = None,
                                 experiment_type: str = 'ca_scale_sensitivity',
                                 malicious_ratios_override: Optional[List[int]] = None):
        strategy_key = str(ca_scale_strategy or 'scheduler_selector').strip().lower()
        if strategy_key not in ('tm', 'scheduler_selector'):
            raise ValueError(
                f"Unsupported CA scale sensitivity strategy: {ca_scale_strategy!r};"
                "text: tm, scheduler_selector"
            )
        strategy_display = STRATEGY_DISPLAY_NAMES.get(strategy_key, strategy_key)
        startup_label = "warm start" if warmup_first_round else "cold start"
        repeats = max(1, int(repeats))
        mix_label = "node-level mixed attack" if mixed_attack_enabled else "single attack type"
        ablation_ctx = (
            self._ablation_context_for_ca_scale_profile(ca_scale_profile)
            if strategy_key == 'tm' else None
        )
        profile_label = (
            ((str(ca_scale_profile).strip() if ca_scale_profile else 'full_tm') or 'full_tm')
            if strategy_key == 'tm' else None
        )
        profile_text = f"profile={profile_label}, " if profile_label else ""
        print(
            f" Start CA scale sensitivity experiment ({strategy_display}, {profile_text}{startup_label}, {mix_label}, "
            f"per malicious scale point {repeats} independent seed repeats)"
        )
        print("=" * 60)

        if n_time_points is None:
            n_time_points = self.config.training.N_TIME_POINTS
        if scales is None:
            scales = [400, 1000, 2500, 5200, 6000]

        if malicious_ratios_override is None:
            malicious_ratios = list(range(0, 55, 5))
        else:
            malicious_ratios = sorted({
                int(np.clip(int(ratio), 0, 100))
                for ratio in malicious_ratios_override
            })
        results = {}
        ca_scale_device = self._resolve_ca_scale_device(ca_scale_gpu)
        print(f"   CA scale sensitivity inference device: {ca_scale_device} (requested GPU={ca_scale_gpu})")
        default_tm = str(selector_policy_path(SELECTOR_FULL))
        tm_model_path_resolved = None
        if strategy_key == 'tm':
            tm_model_path_resolved = str(Path(tm_model_path or default_tm).expanduser().resolve())
            if not Path(tm_model_path_resolved).is_file():
                raise FileNotFoundError(f"TM weights do not exist: {tm_model_path_resolved}")

        if result_basename:
            out_bn = result_basename
        elif strategy_key == 'tm':
            out_bn = 'ca_scale_sensitivity_results.json'
        else:
            out_bn = f'ca_scale_sensitivity_results_{strategy_key}.json'
        if Path(out_bn).name != out_bn or '..' in out_bn or '/' in out_bn or '\\' in out_bn:
            raise ValueError(f"invalid result_basename: {result_basename!r}")
        tag = model_tag
        if not tag:
            if strategy_key == 'tm' and tm_model_path_resolved:
                try:
                    tag = Path(tm_model_path_resolved).parent.name
                except Exception:
                    tag = 'tm'
            else:
                tag = strategy_key

        committee_base_k_by_scale = {
            int(k): int(v)
            for k, v in (committee_base_k_by_scale or {}).items()
        }
        default_committee_base_k = int(self.config.training.SELECTED_NA_COUNT)

        if strategy_key == 'tm':
            shared_strategy = TMStrategy(model_path=tm_model_path_resolved, device=ca_scale_device)
        else:
            shared_strategy = (
                None if committee_base_k_by_scale else
                SchedulerSelectorStrategy(
                    device=ca_scale_device,
                    base_k=default_committee_base_k,
                )
            )
        attack_order_cache: Dict[tuple, List[int]] = {}

        numeric_keys = [
            'malicious_na_selection_count',
            'malicious_na_selection_rate',
            'avg_delay_level',
            'reputation_change',
            'avg_success_rate',
            'total_selections',
            'transaction_count',
            'avg_committee_size',
            'avg_scheduler_final_k',
            'avg_scheduler_candidate_pool_k',
        ]

        for n_na in scales:
            print(f"\n=== CA scale: {n_na} ===")
            committee_base_k = int(
                committee_base_k_by_scale.get(int(n_na), default_committee_base_k)
            )
            if strategy_key == 'scheduler_selector' and committee_base_k_by_scale:
                shared_strategy = SchedulerSelectorStrategy(
                    device=ca_scale_device,
                    base_k=committee_base_k,
                )
                print(f"   committee base scale base_k: {committee_base_k}")
            base_env_params = self.config.get_environment_params()
            base_env_params['n_na'] = n_na
            base_env_params['malicious_attack_type'] = attack_type

            malicious_counts = sorted(list(set(int(n_na * ratio / 100) for ratio in malicious_ratios)))

            scale_records = []
            scale_metrics = []
            scale_metrics_ci95 = []

            for malicious_count in malicious_counts:
                print(f"\n maliciousNA count: {malicious_count}")
                print("-" * 40)

                repeat_records = []
                repeat_metrics_list = []

                for repeat_id in range(repeats):
                    scenario_seed = self._resolve_scenario_seed(
                        base_seed=seed,
                        malicious_count=malicious_count,
                        n_na=n_na,
                        repeat_id=repeat_id,
                        seed_policy=scenario_seed_policy
                    )

                    order_cache_key = (
                        int(n_na),
                        int(repeat_id),
                        int(scenario_seed),
                        str(malicious_selection_mode),
                    )
                    attack_order = attack_order_cache.get(order_cache_key)
                    if attack_order is None:
                        if str(malicious_selection_mode).strip().lower() == 'random':
                            rng = np.random.RandomState(int(scenario_seed))
                            attack_order = [int(x) for x in rng.permutation(int(n_na)).tolist()]
                        else:
                            set_all_seeds(scenario_seed)
                            probe_params = base_env_params.copy()
                            probe_params['malicious_attack_enabled'] = False
                            probe_params['malicious_attack_indices'] = []
                            probe_config = NAConfig(**probe_params)
                            probe_env = create_baseline_environment(probe_config)
                            attack_order = self._compute_malicious_order_by_mode(
                                probe_env, scenario_seed, malicious_selection_mode
                            )
                        attack_order_cache[order_cache_key] = attack_order
                    malicious_indices = attack_order[:malicious_count]

                    malicious_attack_type_map = self._sample_node_level_attack_types(
                        malicious_indices=malicious_indices,
                        scenario_seed=scenario_seed,
                        attack_type=attack_type,
                        mixed_attack_enabled=mixed_attack_enabled
                    )

                    repeat_records.append({
                        'repeat_id': int(repeat_id),
                        'scenario_seed': int(scenario_seed),
                        'malicious_indices': [int(x) for x in malicious_indices],
                        'attack_order': [int(x) for x in attack_order],
                        'malicious_attack_type_map': {
                            str(k): v for k, v in malicious_attack_type_map.items()
                        },
                    })

                    set_all_seeds(scenario_seed)
                    scenario_params = base_env_params.copy()
                    scenario_params['malicious_attack_enabled'] = malicious_count > 0
                    scenario_params['malicious_attack_indices'] = malicious_indices.copy()
                    scenario_params['malicious_attack_type_map'] = dict(malicious_attack_type_map)

                    na_config = NAConfig(**scenario_params)

                    attack_map_json = json.dumps(
                        {str(k): v for k, v in malicious_attack_type_map.items()},
                        sort_keys=True,
                        ensure_ascii=True,
                    )

                    try:
                        history, _ = self.run_strategy_test(
                            strategy_name=strategy_key,
                            n_time_points=n_time_points,
                            n_na=n_na,
                            na_config=na_config,
                            save_visuals=False,
                            warmup_first_round=warmup_first_round,
                            tm_model_path=tm_model_path_resolved if strategy_key == 'tm' else None,
                            strategy_override=shared_strategy,
                            save_strategy_results=False,
                            warmup_cache_policy='read',
                            suppress_strategy_stdout=True,
                            warmup_cache_key=(
                                f"ca_scale|n_na={int(n_na)}|tp={int(n_time_points)}|"
                                f"seed={int(scenario_seed)}|attack={attack_type}|mode={malicious_selection_mode}|"
                                f"strategy={strategy_key}|"
                                f"startup={'warm' if warmup_first_round else 'cold'}|"
                                f"attack_map={attack_map_json}"
                            ),
                            ablation_context=ablation_ctx,
                        )

                        metrics = self._calculate_strategy_metrics(
                            history,
                            strategy_key,
                            malicious_indices,
                            scenario_seed,
                            scenario_params
                        )
                        repeat_metrics_list.append(metrics)
                        print(
                            f" {strategy_key} complete | malicious count={malicious_count} | "
                            f"repeat {repeat_id + 1}/{repeats} (seed={scenario_seed})"
                        )
                    except Exception as e:
                        print(f" {strategy_key} policy test failed (malicious count={malicious_count}, repeat={repeat_id}): {e}")
                        repeat_metrics_list.append(None)

                scale_records.append({
                    'malicious_count': malicious_count,
                    'repeats': repeat_records,
                })

                valid_metrics = [m for m in repeat_metrics_list if m is not None]
                if not valid_metrics:
                    scale_metrics.append(None)
                    scale_metrics_ci95.append(None)
                    continue

                n_valid = len(valid_metrics)
                mean_metrics = {'strategy_name': strategy_key}
                ci95_metrics = {'strategy_name': strategy_key}
                for key in numeric_keys:
                    values = np.array([float(m[key]) for m in valid_metrics], dtype=float)
                    mean_val = float(np.mean(values))
                    std_val = float(np.std(values, ddof=1)) if n_valid > 1 else 0.0
                    ci_val = float(1.96 * std_val / np.sqrt(n_valid)) if n_valid > 1 else 0.0

                    if key in ('total_selections', 'transaction_count'):
                        mean_metrics[key] = int(round(mean_val))
                    else:
                        mean_metrics[key] = mean_val
                    ci95_metrics[key] = ci_val

                scale_metrics.append(mean_metrics)
                scale_metrics_ci95.append(ci95_metrics)

            results[str(n_na)] = {
                'n_na': n_na,
                'committee_base_k': int(committee_base_k),
                'malicious_counts': malicious_counts,
                'malicious_ratios': malicious_ratios,
                'strategy': strategy_key,
                'scenarios': scale_records,
                'metrics': scale_metrics,
                'metrics_ci95': scale_metrics_ci95,
            }

        def convert_numpy_types(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
                return int(obj)
            elif isinstance(obj, (np.float64, np.float32, np.float16)):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj

        save_data = {
            'experiment_type': str(experiment_type),
            'test_info': {
                'test_date': datetime.now().isoformat(),
                'n_time_points': n_time_points,
                'seed': seed,
                'warmup_first_round': warmup_first_round,
                'malicious_selection_mode': malicious_selection_mode,
                'scenario_seed_policy': scenario_seed_policy,
                'scales': scales,
                'malicious_ratios': malicious_ratios,
                'repeats': repeats,
                'attack_type': attack_type,
                'mixed_attack_enabled': bool(mixed_attack_enabled),
                'mix_granularity': 'node_level' if mixed_attack_enabled else 'single_type',
                'node_level_attack_weights': (
                    DEFAULT_NODE_LEVEL_ATTACK_WEIGHTS if mixed_attack_enabled else None
                ),
                'tm_model_path': tm_model_path_resolved,
                'model_tag': tag,
                'ca_scale_profile': profile_label,
                'ca_scale_strategy': strategy_key,
                'ca_scale_gpu': ca_scale_gpu,
                'ca_scale_device': ca_scale_device,
                'committee_base_k_by_scale': {
                    str(k): int(v) for k, v in committee_base_k_by_scale.items()
                } if committee_base_k_by_scale else None,
                'strategy_display_name': strategy_display,
                'strategy_display_names': {
                    'tm': STRATEGY_DISPLAY_NAMES.get('tm', 'TM'),
                    'scheduler_selector': STRATEGY_DISPLAY_NAMES.get(
                        'scheduler_selector', 'SP-HMARL'
                    ),
                },
                'ablation_context': ablation_ctx,
            },
            'results': convert_numpy_types(results)
        }

        self.results_dir.mkdir(parents=True, exist_ok=True)
        json_file = self.results_dir / out_bn
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)

        print(f"\n CA scale sensitivity experiment complete!")
        print(f" results saved to: {json_file}")

        return {
            'result_file': json_file,
            'results': results
        }

    @staticmethod
    def committee_base_k_for_scale(n_na: int) -> int:
        """Committee-size sensitivity rule: 1% of CA pool, clamped to [5, 60]."""
        return int(min(60, max(5, int(np.ceil(0.01 * int(n_na))))))

    def run_committee_size_sensitivity(self, n_time_points=None, scales=None, seed=42,
                                       malicious_selection_mode: str = 'random',
                                       warmup_first_round: bool = True,
                                       scenario_seed_policy: str = 'fixed',
                                       repeats: int = 5,
                                       attack_type: str = 'TMA',
                                       mixed_attack_enabled: bool = True,
                                       result_basename: Optional[str] = None,
                                       ca_scale_gpu: Optional[str] = '1',
                                       malicious_ratios: Optional[List[int]] = None):
        """Run independent committee-size sensitivity experiment without overwriting CA-scale results."""
        if scales is None:
            scales = [400, 1000, 2500, 5200, 6000]
        committee_map = {
            int(n_na): self.committee_base_k_for_scale(int(n_na))
            for n_na in scales
        }
        return self.run_ca_scale_sensitivity(
            n_time_points=n_time_points,
            scales=scales,
            seed=seed,
            malicious_selection_mode=malicious_selection_mode,
            warmup_first_round=warmup_first_round,
            scenario_seed_policy=scenario_seed_policy,
            repeats=repeats,
            attack_type=attack_type,
            mixed_attack_enabled=mixed_attack_enabled,
            result_basename=(
                result_basename or
                'committee_size_sensitivity_results_scheduler_selector.json'
            ),
            model_tag='committee_size_sensitivity',
            ca_scale_strategy='scheduler_selector',
            ca_scale_gpu=ca_scale_gpu,
            committee_base_k_by_scale=committee_map,
            experiment_type='committee_size_sensitivity',
            malicious_ratios_override=malicious_ratios,
        )

    def _save_drl_cold_warm_results(self, results, malicious_counts, comparison_dir, n_na, seed):
        # Implementation note.
        def convert_numpy_types(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
                return int(obj)
            elif isinstance(obj, (np.float64, np.float32, np.float16)):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj

        save_data = {
            'test_info': {
                'test_date': datetime.now().isoformat(),
                'n_na': n_na,
                'seed': seed
            },
            'malicious_counts': malicious_counts,
            'results': convert_numpy_types(results)
        }

        json_file = comparison_dir / 'drl_cold_warm_results.json'
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)

        print(f" DRL cold/warm start comparison result saved: {json_file}")

    def _calculate_strategy_metrics(self, history, strategy_name, malicious_indices,
                                    scenario_seed, scenario_params):
        """
        Implementation note.

        Args:
            Implementation note.
            Implementation note.

        Returns:
            Implementation note.
        """
        # Malicious-node handling.
        set_all_seeds(scenario_seed)
        env_config = scenario_params.copy()
        env_config['max_steps'] = len(history['cycle_details'])
        env_config['malicious_attack_enabled'] = bool(malicious_indices)
        env_config['malicious_attack_indices'] = malicious_indices.copy()
        env = create_baseline_environment(NAConfig(**env_config))
        malicious_set = set(env.malicious_nas)

        malicious_na_selection_count = 0
        total_selections = 0
        evaluated_cycle_count = 0
        actual_transaction_count = 0
        actual_successful_transaction_count = 0
        actual_delay_level_sum = 0.0
        malicious_transaction_count = 0
        honest_transaction_count = 0
        honest_successful_transaction_count = 0
        honest_delay_level_sum = 0.0

        for cycle_detail in history['cycle_details']:
            # Implementation note.
            if cycle_detail['round'] == 1:
                continue

            evaluated_cycle_count += 1
            selected_nas = cycle_detail['selected_nas']
            for na_id in selected_nas:
                if na_id in malicious_set:
                    malicious_na_selection_count += 1
                total_selections += 1

            cycle_transaction_count = int(
                cycle_detail.get(
                    'transaction_count',
                    len(selected_nas) * int(scenario_params.get('transactions_per_step', 1)),
                )
            )
            cycle_malicious_transaction_count = int(
                cycle_detail.get(
                    'malicious_transaction_count',
                    sum(1 for na_id in selected_nas if na_id in malicious_set)
                    * int(scenario_params.get('transactions_per_step', 1)),
                )
            )
            actual_transaction_count += cycle_transaction_count
            actual_successful_transaction_count += int(
                cycle_detail.get('successful_transaction_count', 0)
            )
            actual_delay_level_sum += float(cycle_detail.get('delay_level_sum', 0.0))
            malicious_transaction_count += cycle_malicious_transaction_count
            honest_transaction_count += int(cycle_detail.get('honest_transaction_count', 0))
            honest_successful_transaction_count += int(
                cycle_detail.get('honest_successful_transaction_count', 0)
            )
            honest_delay_level_sum += float(cycle_detail.get('honest_delay_level_sum', 0.0))

        warmup_end_time_point = 0
        for cd in history['cycle_details']:
            if cd.get('round') == 1:
                warmup_end_time_point = max(warmup_end_time_point, int(cd.get('time_point', 0)))

        # Delay-related calculation.
        total_delay_level = 0.0
        transaction_count = 0

        for cycle_detail in history['cycle_details']:
            if cycle_detail.get('round') == 1:
                continue

            selected_nas = cycle_detail['selected_nas']
            time_point = cycle_detail['time_point'] - 1

            if 0 <= time_point < len(history['na_latencies']):
                na_latencies_at_time = history['na_latencies'][time_point]
                for na_id in selected_nas:
                    total_delay_level += float(na_latencies_at_time[na_id])
                    transaction_count += 1

        avg_delay_level = total_delay_level / transaction_count if transaction_count > 0 else 0.0
        honest_selected_success_rate = (
            honest_successful_transaction_count / honest_transaction_count
            if honest_transaction_count > 0 else None
        )
        honest_selected_avg_delay_level = (
            honest_delay_level_sum / honest_transaction_count
            if honest_transaction_count > 0 else None
        )
        avg_committee_size = (
            total_selections / evaluated_cycle_count
            if evaluated_cycle_count > 0 else 0.0
        )
        scheduler_meta_history = history.get('scheduler_selector_meta_history', []) or []
        scheduler_final_ks = []
        scheduler_candidate_pool_ks = []
        for meta in scheduler_meta_history:
            if not isinstance(meta, dict):
                continue
            if int(meta.get('round', 0)) == 1:
                continue
            if meta.get('scaled_final_k') is not None:
                scheduler_final_ks.append(float(meta.get('scaled_final_k')))
            elif meta.get('target_k') is not None:
                scheduler_final_ks.append(float(meta.get('target_k')))
            if meta.get('scaled_candidate_pool_k') is not None:
                scheduler_candidate_pool_ks.append(float(meta.get('scaled_candidate_pool_k')))
            elif meta.get('candidate_pool_k') is not None:
                scheduler_candidate_pool_ks.append(float(meta.get('candidate_pool_k')))
        avg_scheduler_final_k = (
            float(np.mean(scheduler_final_ks)) if scheduler_final_ks else float(avg_committee_size)
        )
        avg_scheduler_candidate_pool_k = (
            float(np.mean(scheduler_candidate_pool_ks)) if scheduler_candidate_pool_ks else 0.0
        )
        actual_success_rate = (
            actual_successful_transaction_count / actual_transaction_count
            if actual_transaction_count > 0 else None
        )
        actual_avg_delay_level = (
            actual_delay_level_sum / actual_transaction_count
            if actual_transaction_count > 0 else None
        )

        if honest_transaction_count != actual_transaction_count - malicious_transaction_count:
            raise AssertionError(
                "honest transaction accounting mismatch: "
                f"honest={honest_transaction_count}, total={actual_transaction_count}, "
                f"malicious={malicious_transaction_count}"
            )

        # Reputation update.
        if history['na_reputations']:
            if warmup_end_time_point > 0 and warmup_end_time_point <= len(history['na_reputations']):
                initial_reputation_sum = float(np.sum(history['na_reputations'][warmup_end_time_point - 1]))
            else:
                initial_reputation_sum = float(np.sum(history['na_reputations'][0]))
            final_reputation_sum = float(np.sum(history['na_reputations'][-1]))
        else:
            initial_reputation_sum = 0.0
            final_reputation_sum = 0.0

        reputation_change = final_reputation_sum - initial_reputation_sum

        # Success-rate handling.
        if len(history['round_success_rates']) > 1:
            avg_success_rate = float(np.mean(history['round_success_rates'][1:]))
        else:
            avg_success_rate = float(np.mean(history['round_success_rates'])) if history['round_success_rates'] else 0.0

        return {
            'strategy_name': strategy_name,
            'malicious_na_selection_count': malicious_na_selection_count,
            'malicious_na_selection_rate': malicious_na_selection_count / total_selections if total_selections > 0 else 0,
            'avg_delay_level': avg_delay_level,
            'reputation_change': reputation_change,
            'avg_success_rate': avg_success_rate,
            'total_selections': total_selections,
            'transaction_count': transaction_count,
            'actual_transaction_count': actual_transaction_count,
            'actual_successful_transaction_count': actual_successful_transaction_count,
            'actual_success_rate': actual_success_rate,
            'actual_avg_delay_level': actual_avg_delay_level,
            'malicious_transaction_count': malicious_transaction_count,
            'honest_transaction_count': honest_transaction_count,
            'honest_selected_success_rate': honest_selected_success_rate,
            'honest_selected_avg_delay_level': honest_selected_avg_delay_level,
            'avg_committee_size': avg_committee_size,
            'avg_scheduler_final_k': avg_scheduler_final_k,
            'avg_scheduler_candidate_pool_k': avg_scheduler_candidate_pool_k,
        }

    def _compute_malicious_order(self, env: NAEnvironment) -> List[int]:
        # Malicious-node handling.
        reputations = env.na_reputations
        threshold = env.config.reputation_threshold

        high_indices = [idx for idx, rep in enumerate(reputations) if rep >= threshold]
        low_indices = [idx for idx, rep in enumerate(reputations) if rep < threshold]

        high_sorted = sorted(high_indices, key=lambda idx: reputations[idx], reverse=True)
        low_sorted = sorted(low_indices, key=lambda idx: reputations[idx], reverse=True)

        attack_order: List[int] = []
        max_len = max(len(high_sorted), len(low_sorted))
        for i in range(max_len):
            if i < len(high_sorted):
                attack_order.append(int(high_sorted[i]))
            if i < len(low_sorted):
                attack_order.append(int(low_sorted[i]))

        remaining = [idx for idx in range(env.config.n_na) if idx not in attack_order]
        attack_order.extend(remaining)

        return attack_order

    def _generate_comparison_report(self, strategy_results, malicious_counts, scenario_records,
                                    n_time_points, n_na, seed, extra_test_info: Optional[Dict[str, Any]] = None):
        """
        Visualization handling.

        Args:
            Implementation note.
            Implementation note.
            Implementation note.
            Randomness and reproducibility settings.
        """
        # Implementation note.
        comparison_dir = self.results_dir
        comparison_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n generating policy comparison report...")
        print(f" report output directory: {comparison_dir.absolute()}")

        # Success-rate handling.
        available_strategies = {
            name: data for name, data in strategy_results.items()
            if any(metric is not None for metric in data['metrics'])
        }

        if not available_strategies:
            print(" no successful policy test results")
            return

        # Malicious-node handling.
        csv_rows = []
        for strategy_name, data in available_strategies.items():
            for malicious_count, metrics in zip(malicious_counts, data['metrics']):
                if metrics is None:
                    continue
                csv_rows.append({
                    'Strategy Name': STRATEGY_DISPLAY_NAMES.get(strategy_name, strategy_name.capitalize()),
                    'Malicious Count': malicious_count,
                    'Malicious NA Selections': metrics['malicious_na_selection_count'],
                    'Malicious NA Rate': metrics['malicious_na_selection_rate'],
                    'Average latency level': metrics['avg_delay_level'],
                    'Reputation Change': metrics['reputation_change'],
                    'Average Success Rate': metrics['avg_success_rate']
                })

        csv_df = pd.DataFrame(csv_rows)
        csv_file = comparison_dir / 'strategy_comparison.csv'
        csv_generated = False
        if not csv_df.empty:
            csv_df.to_csv(csv_file, index=False, encoding='utf-8-sig')
            csv_generated = True
        else:
            print(" no available data to generate CSV")

        # Visualization handling.
        # chart_generated = self._plot_comparison_charts(available_strategies, malicious_counts, comparison_dir, n_na)
        print(" prompt: run plot_results.py generate comparison charts")

        # Implementation note.
        json_file = self._save_comparison_json(strategy_results, malicious_counts, scenario_records,
                                               comparison_dir, n_time_points, n_na, seed, extra_test_info)

        print(f" policy comparison report generated!")
        if csv_generated:
            print(f"    comparison table: {csv_file}")

        print(f"    detailed data: {json_file}")



    def _save_comparison_json(self, strategy_results, malicious_counts, scenario_records,
                               comparison_dir, n_time_points, n_na, seed,
                               extra_test_info: Optional[Dict[str, Any]] = None):
        # Implementation note.

        # Implementation note.
        def convert_numpy_types(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
                return int(obj)
            elif isinstance(obj, (np.float64, np.float32, np.float16)):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, dict):
                return {key: convert_numpy_types(value) for key, value in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj

        # Implementation note.
        save_data = {
            'test_info': {
                'test_date': datetime.now().isoformat(),
                'n_time_points': n_time_points,
                'n_na': n_na,
                'seed': seed,
                'strategy_display_names': {
                    name: STRATEGY_DISPLAY_NAMES.get(name, name)
                    for name in strategy_results.keys()
                }
            },
            'malicious_counts': malicious_counts,
            'scenarios': scenario_records,
            'strategies': {}
        }
        if extra_test_info:
            save_data['test_info'].update(convert_numpy_types(extra_test_info))

        # Implementation note.
        for strategy_name, result in strategy_results.items():
            if result is None:
                save_data['strategies'][strategy_name] = None
                continue

            metrics_list = []
            for metrics in result.get('metrics', []):
                if metrics is None:
                    metrics_list.append(None)
                else:
                    metrics_list.append(convert_numpy_types(metrics))

            strategy_payload = {
                'metrics': metrics_list,
                'reputation_changes': convert_numpy_types(result.get('reputation_changes', []))
            }

            if 'metrics_std' in result:
                std_list = []
                for std_metrics in result.get('metrics_std', []):
                    std_list.append(None if std_metrics is None else convert_numpy_types(std_metrics))
                strategy_payload['metrics_std'] = std_list

            if 'metrics_ci95' in result:
                ci_list = []
                for ci_metrics in result.get('metrics_ci95', []):
                    ci_list.append(None if ci_metrics is None else convert_numpy_types(ci_metrics))
                strategy_payload['metrics_ci95'] = ci_list

            if 'metrics_by_repeat' in result:
                strategy_payload['metrics_by_repeat'] = convert_numpy_types(
                    result.get('metrics_by_repeat', [])
                )

            save_data['strategies'][strategy_name] = strategy_payload

        json_file = comparison_dir / 'comparison_results.json'
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)
        return json_file

    def run_training(self, episodes=None, steps_per_episode=None, **kwargs):
        """
        Training-loop detail.

        Args:
            Training-loop detail.
            Training-loop detail.
            Training-loop detail.
        """
        print(" start training process...")

        # Training-loop detail.
        train_params = self.config.get_train_dqn_params()
        if episodes is not None:
            train_params['n_episodes'] = episodes
        if steps_per_episode is not None:
            train_params['steps_per_episode'] = steps_per_episode
        train_params.update(kwargs)

        # Validation check.
        if not hasattr(self, 'env') or not hasattr(self, 'agent'):
            raise RuntimeError("Initialize the environment and agent first")

        # Training-loop detail.
        if hasattr(self.agent, 'train') and callable(self.agent.train):
            # Training-loop detail.
            training_results = self.agent.train(
                env=self.env,
                **train_params
            )
        else:
            # Training-loop detail.
            training_results = self._generic_training_loop(**train_params)

        # Training-loop detail.
        self.experiment_data['training_history'] = training_results

        print(f" training complete: {train_params['n_episodes']}episodes")
        return training_results

    def _generic_training_loop(self, n_episodes, steps_per_episode, **kwargs):
        """
        Training-loop detail.
        """
        training_data = []

        for episode in range(n_episodes):
            episode_start_time = time.time()

            # Implementation note.
            if self.env is not None:
                state = self.env.reset()
            else:
                # State handling.
                n_na = self.config.get_environment_params()['n_na']
                n_features = 4  # Delay-related calculation.
                state = np.random.randn(n_na, n_features)

            episode_reward = 0
            episode_steps = 0

            for step in range(steps_per_episode):
                # select action
                if hasattr(self.agent, 'select_action'):
                    action = self.agent.select_action(state)
                else:
                    action = np.random.randint(0, self.config.get_environment_params()['n_na'])

                # Implementation note.
                if self.env is not None:
                    # Implementation note.
                    if isinstance(action, (int, np.integer)):
                        action_list = [action]
                    elif isinstance(action, (list, np.ndarray)):
                        action_list = list(action)
                    else:
                        action_list = [action]

                    next_state, reward, done, info = self.env.step(action_list)
                else:
                    # Implementation note.
                    n_na = self.config.get_environment_params()['n_na']
                    n_features = 4
                    next_state = np.random.randn(n_na, n_features)
                    reward = np.random.randn()
                    done = False
                    info = {}

                episode_reward += reward
                episode_steps += 1

                # Implementation note.
                if hasattr(self.agent, 'store'):
                    self.agent.store(state, action, reward, next_state, done)

                # Implementation note.
                if hasattr(self.agent, 'maybe_update'):
                    self.agent.maybe_update()

                state = next_state

                if done:
                    break

            # Training-loop detail.
            episode_data = {
                'episode': episode,
                'reward': episode_reward,
                'steps': episode_steps,
                'avg_step_reward': episode_reward / episode_steps if episode_steps > 0 else 0,
                'duration': time.time() - episode_start_time
            }

            training_data.append(episode_data)

            # Implementation note.
            if (episode + 1) % 10 == 0:
                avg_reward = np.mean([d['reward'] for d in training_data[-10:]])
                print(f"Episode {episode + 1}/{n_episodes}, average reward: {avg_reward:.2f}")

        return training_data

    def collect_performance_metrics(self):
        """
        Implementation note.
        """
        print(" Collecting performance metrics...")

        if not self.experiment_data['training_history']:
            print(" no training history data")
            return {}

        df = pd.DataFrame(self.experiment_data['training_history'])

        # Implementation note.
        metrics = {
            'total_episodes': len(df),
            'mean_reward': df['reward'].mean(),
            'std_reward': df['reward'].std(),
            'min_reward': df['reward'].min(),
            'max_reward': df['reward'].max(),
            'final_reward': df['reward'].iloc[-1] if len(df) > 0 else 0,
        }

        # Reward calculation details.
        if 'reward' in df.columns:
            metrics['success_rate'] = (df['reward'] > 0).mean()

        # Implementation note.
        if len(df) >= 20:
            early_rewards = df['reward'].iloc[:len(df)//3].mean()
            late_rewards = df['reward'].iloc[-len(df)//3:].mean()
            metrics['improvement_rate'] = (late_rewards - early_rewards) / abs(early_rewards) if early_rewards != 0 else 0

        # Implementation note.
        if len(df) >= 10:
            recent_std = df['reward'].iloc[-10:].std()
            metrics['convergence_stability'] = 1.0 / (1.0 + recent_std)  # Implementation note.

        self.experiment_data['performance_metrics'] = metrics

        print(f" performance metrics collection complete")
        print(f"   average reward: {metrics['mean_reward']:.3f}")
        print(f"   success rate: {metrics.get('success_rate', 0):.3f}")

        return metrics

    def generate_visualization(self, save_plots=True):
        """
        Visualization handling.

        Args:
            Visualization handling.
        """
        print(" Generating visualization charts...")

        if not self.experiment_data['training_history']:
            print(" no training history data,skip visualization")
            return

        df = pd.DataFrame(self.experiment_data['training_history'])

        # Visualization handling.
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Performance Analysis', fontsize=16)

        # Reward calculation details.
        axes[0, 0].plot(df['episode'], df['reward'], alpha=0.6, label='Episode Reward')
        if len(df) >= 10:
            # Implementation note.
            window = min(10, len(df) // 4)
            smoothed = df['reward'].rolling(window=window, center=True).mean()
            axes[0, 0].plot(df['episode'], smoothed, label=f'Moving Average ({window})', linewidth=2)
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Reward calculation details.
        if 'avg_step_reward' in df.columns:
            axes[0, 1].plot(df['episode'], df['avg_step_reward'], color='orange')
            axes[0, 1].set_title('Average Step Reward')
            axes[0, 1].set_xlabel('Episode')
            axes[0, 1].set_ylabel('Avg Step Reward')
            axes[0, 1].grid(True, alpha=0.3)
        else:
            axes[0, 1].text(0.5, 0.5, 'No Step Reward Data', ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('Average Step Reward')

        # Reward calculation details.
        axes[1, 0].hist(df['reward'], bins=20, alpha=0.7, color='green')
        axes[1, 0].axvline(df['reward'].mean(), color='red', linestyle='--', label=f'Mean: {df["reward"].mean():.2f}')
        axes[1, 0].set_title('Reward Distribution')
        axes[1, 0].set_xlabel('Reward')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Training-loop detail.
        if 'duration' in df.columns:
            axes[1, 1].plot(df['episode'], df['duration'], color='purple', alpha=0.7)
            axes[1, 1].set_title('Episode Duration')
            axes[1, 1].set_xlabel('Episode')
            axes[1, 1].set_ylabel('Duration (seconds)')
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, 'No Duration Data', ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Episode Duration')

        plt.tight_layout()

        if save_plots:
            plot_path = self.results_dir / 'training_analysis.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f" Chart saved: {plot_path}")

        plt.show()

        # Visualization handling.
        self._generate_metrics_plot(save_plots)

    def _generate_metrics_plot(self, save_plots=True):
        """
        Visualization handling.
        """
        metrics = self.experiment_data.get('performance_metrics', {})
        if not metrics:
            return

        # Visualization handling.
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))

        # Selection logic.
        key_metrics = {
            'Mean Reward': metrics.get('mean_reward', 0),
            'Success Rate': metrics.get('success_rate', 0),
            'Improvement Rate': metrics.get('improvement_rate', 0),
            'Stability': metrics.get('convergence_stability', 0)
        }

        # Visualization handling.
        names = list(key_metrics.keys())
        values = list(key_metrics.values())
        colors = ['blue', 'green', 'orange', 'purple']

        bars = ax.bar(names, values, color=colors, alpha=0.7)
        ax.set_title('Performance Metrics Summary')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)

        # Implementation note.
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{value:.3f}', ha='center', va='bottom')

        plt.xticks(rotation=45)
        plt.tight_layout()

        if save_plots:
            plot_path = self.results_dir / 'performance_metrics.png'
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f" metricsChart saved: {plot_path}")

        plt.show()

    def save_results(self):
        """
        saveexperimentresult
        """
        print(" Saving experiment results...")

        # Implementation note.
        config_path = self.results_dir / 'config.json'
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.experiment_data['config'], f, indent=2, ensure_ascii=False)

        # Training-loop detail.
        if self.experiment_data['training_history']:
            df = pd.DataFrame(self.experiment_data['training_history'])
            csv_path = self.results_dir / 'training_history.csv'
            df.to_csv(csv_path, index=False)
            print(f" training history saved: {csv_path}")

        # Implementation note.
        metrics_path = self.results_dir / 'performance_metrics.json'
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(self.experiment_data['performance_metrics'], f, indent=2, ensure_ascii=False)

        # Model handling.
        if hasattr(self, 'agent') and hasattr(self.agent, 'save_model'):
            model_path = self.results_dir / 'model.pth'
            self.agent.save_model(str(model_path))
            print(f" Model saved: {model_path}")

        # Implementation note.
        summary = self._generate_experiment_summary()
        summary_path = self.results_dir / 'experiment_summary.txt'
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(summary)

        print(f" Experiment results saved: {self.save_dir}")

    def _generate_experiment_summary(self):
        """
        Implementation note.
        """
        end_time = time.time()
        duration = end_time - self.start_time

        summary = f"""
 Implementation note.
{'='*50}

 Implementation note.
   Implementation note.
   Implementation note.
   Implementation note.

 Implementation note.
   Model handling.
   Implementation note.
   Training-loop detail.

 Implementation note.
   Reward calculation details.
   Reward calculation details.
   success rate: {self.experiment_data['performance_metrics'].get('success_rate', 0):.3f}
   Implementation note.

 savefile:
   Implementation note.
   Export handling.
   Implementation note.
   Visualization handling.
   Visualization handling.
   Model handling.

{'='*50}
Implementation note.
"""
        return summary

    # ================================================================
    # Implementation note.
    # ================================================================

    def _ablation_output_base(self) -> Path:
        return PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'ablation_ci'

    def run_ablation_train(self, output_dir: Optional[str] = None):
        """Validate checkpoints used by the 2-bit Scheduler-Selector ablation.

        This ablation has no training bit; it reuses the frozen scheduler and selector
        checkpoints already produced by their normal training pipelines.
        """
        del output_dir
        scheduler_dirs = [ABLATION_SCHEDULER_DIR, FULL_SCHEDULER_DIR]
        required_paths = [
            SchedulerSelectorStrategy._DEFAULT_SELECTOR_PATH,
        ]
        for scheduler_dir in scheduler_dirs:
            required_paths.extend([
                scheduler_dir / 'scheduler_model_info.json',
                scheduler_dir / 'scheduler_policy_net_state_dict.pth',
            ])
        missing = [str(p) for p in required_paths if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(
                "Scheduler-Selector ablation requires existing checkpoints; missing: "
                + ", ".join(missing)
            )
        print("  [ablation-train] No training stage for 2-bit TS ablation; checkpoints verified.")

    def run_ablation_eval(self, config_id: str,
                          seeds: Optional[List[int]] = None,
                          repeats: int = 10,
                          output_dir: Optional[str] = None,
                          n_na: int = 20,
                          n_time_points: Optional[int] = None,
                          attack_type: str = 'TMA',
                          mixed_attack_enabled: bool = True):
        """Evaluate a single 2-bit TS ablation config using Scheduler-Selector variants."""
        flags = ablation_parse_config(config_id)
        result_strategy_key = 'scheduler_selector'
        effective_strategy = 'scheduler_selector' if flags['S'] else 'selector_only'
        scheduler_dir = FULL_SCHEDULER_DIR if flags['T'] else ABLATION_SCHEDULER_DIR

        base = Path(output_dir) if output_dir else self._ablation_output_base()
        model_key = ablation_model_key(config_id)
        model_path = (
            str(scheduler_dir / 'scheduler_policy_net_state_dict.pth')
            if flags['S'] else str(SchedulerSelectorStrategy._DEFAULT_SELECTOR_PATH)
        )
        eval_dir = base / config_id / 'eval'
        eval_dir.mkdir(parents=True, exist_ok=True)

        if n_time_points is None:
            n_time_points = self.config.training.N_TIME_POINTS

        seeds = seeds or ABLATION_DEFAULT_SEEDS
        malicious_counts = ablation_expected_malicious_counts(n_na)

        print(f"\n  [ablation-eval] Config {config_id}  T={flags['T']} S={flags['S']}")
        print(f"    Effective strategy: {effective_strategy}")
        print(f"    Model: {model_key} ({model_path})")
        print(f"    Malicious counts: {malicious_counts}  repeats={repeats}  seeds={len(seeds)}")

        all_strategies = [result_strategy_key]

        base_env_params = self.config.get_environment_params()
        base_env_params['n_na'] = n_na
        base_env_params['malicious_attack_type'] = attack_type

        numeric_keys = [
            'malicious_na_selection_count', 'malicious_na_selection_rate',
            'avg_delay_level', 'reputation_change', 'avg_success_rate',
            'total_selections', 'transaction_count',
        ]

        strategy_results = {
            result_strategy_key: {
                'metrics': [],
                'reputation_changes': [],
                'metrics_std': [],
                'metrics_ci95': [],
                # Per malicious_count: list of per-repeat metric dicts (for boxplots / audit).
                'metrics_by_repeat': [],
            }
        }
        scenario_records = []
        scheduler_ablation_trace_entries = []

        ablation_context = {
            'enable_stain_memory': flags['T'],
            'scheduler_dir': str(scheduler_dir),
        }

        for malicious_count in malicious_counts:
            print(f"\n    Malicious count: {malicious_count}")
            scenario_repeat_records = []
            per_strategy_repeat_metrics = {result_strategy_key: []}

            for repeat_id in range(int(repeats)):
                seed = seeds[repeat_id % len(seeds)]
                scenario_seed = self._resolve_scenario_seed(
                    base_seed=seed, malicious_count=malicious_count,
                    n_na=n_na, repeat_id=repeat_id, seed_policy='fixed',
                )
                set_all_seeds(scenario_seed)

                probe_params = base_env_params.copy()
                probe_params['malicious_attack_enabled'] = False
                probe_params['malicious_attack_indices'] = []
                probe_config = NAConfig(**probe_params)
                probe_env = create_baseline_environment(probe_config)

                attack_order = self._compute_malicious_order_by_mode(probe_env, scenario_seed, 'random')
                malicious_indices = attack_order[:malicious_count]
                malicious_attack_type_map = self._sample_node_level_attack_types(
                    malicious_indices=malicious_indices,
                    scenario_seed=scenario_seed,
                    attack_type=attack_type,
                    mixed_attack_enabled=mixed_attack_enabled,
                )

                scenario_repeat_records.append({
                    'repeat_id': repeat_id,
                    'scenario_seed': scenario_seed,
                    'malicious_indices': malicious_indices,
                    'attack_order': attack_order,
                    'malicious_attack_type_map': {str(k): v for k, v in malicious_attack_type_map.items()},
                })

                for strategy_name in all_strategies:
                    print(f"\r      {strategy_name}({effective_strategy}) | repeat {repeat_id + 1}/{repeats}", end='')
                    set_all_seeds(scenario_seed)
                    scenario_params = base_env_params.copy()
                    scenario_params['malicious_attack_enabled'] = malicious_count > 0
                    scenario_params['malicious_attack_indices'] = malicious_indices.copy()
                    scenario_params['malicious_attack_type_map'] = malicious_attack_type_map.copy()

                    na_config = NAConfig(**scenario_params)

                    try:
                        history, _ = self.run_strategy_test(
                            strategy_name=effective_strategy,
                            n_time_points=n_time_points,
                            n_na=n_na,
                            na_config=na_config,
                            save_visuals=False,
                            warmup_first_round=True,
                            collect_tenure_inputs=False,
                            warmup_cache_key=(
                                f"ablation|{config_id}|n_na={n_na}|tp={n_time_points}|"
                                f"seed={scenario_seed}|attack={attack_type}|"
                                f"attack_map={json.dumps(malicious_attack_type_map, sort_keys=True)}"
                            ),
                            ablation_context=ablation_context,
                        )

                        scheduler_ablation_trace_entries.append({
                            'malicious_count': int(malicious_count),
                            'repeat_id': int(repeat_id),
                            'scenario_seed': int(scenario_seed),
                            'strategy_name': strategy_name,
                            'effective_strategy': effective_strategy,
                            'malicious_indices': [int(x) for x in malicious_indices],
                            'malicious_attack_type_map': {str(k): v for k, v in malicious_attack_type_map.items()},
                            'selected_nas_history': history.get('selected_nas_history', []),
                            'tenure_input_snapshots': history.get('tenure_input_snapshots', []),
                        })

                        metrics = self._calculate_strategy_metrics(
                            history, strategy_name, malicious_indices,
                            scenario_seed, scenario_params,
                        )
                        metrics['effective_strategy'] = effective_strategy
                        per_strategy_repeat_metrics[strategy_name].append(metrics)
                    except Exception as e:
                        print(f"\n      [WARN] repeat {repeat_id} failed: {e}")
                        per_strategy_repeat_metrics[strategy_name].append(None)

            print()
            scenario_records.append({'malicious_count': malicious_count, 'repeats': scenario_repeat_records})

            for strategy_name in all_strategies:
                valid_metrics = [m for m in per_strategy_repeat_metrics[strategy_name] if m is not None]
                if not valid_metrics:
                    for k in ('metrics', 'reputation_changes', 'metrics_std', 'metrics_ci95',
                              'metrics_by_repeat'):
                        strategy_results[strategy_name][k].append(None)
                    continue

                n_valid = len(valid_metrics)
                repeat_rows = []
                for m in valid_metrics:
                    row = {'strategy_name': strategy_name}
                    for key in numeric_keys:
                        row[key] = (
                            int(round(float(m[key])))
                            if key in ('total_selections', 'transaction_count')
                            else float(m[key])
                        )
                    repeat_rows.append(row)

                mean_m = {'strategy_name': strategy_name}
                std_m = {'strategy_name': strategy_name}
                ci95_m = {'strategy_name': strategy_name}
                for key in numeric_keys:
                    values = np.array([float(m[key]) for m in valid_metrics], dtype=float)
                    mean_val = float(np.mean(values))
                    std_val = float(np.std(values, ddof=1)) if n_valid > 1 else 0.0
                    ci_val = float(1.96 * std_val / np.sqrt(n_valid)) if n_valid > 1 else 0.0
                    mean_m[key] = int(round(mean_val)) if key in ('total_selections', 'transaction_count') else mean_val
                    std_m[key] = std_val
                    ci95_m[key] = ci_val
                strategy_results[strategy_name]['metrics'].append(mean_m)
                strategy_results[strategy_name]['reputation_changes'].append(mean_m['reputation_change'])
                strategy_results[strategy_name]['metrics_std'].append(std_m)
                strategy_results[strategy_name]['metrics_ci95'].append(ci95_m)
                strategy_results[strategy_name]['metrics_by_repeat'].append(repeat_rows)

        result_data = {
            'test_info': {
                'test_date': datetime.now().isoformat(),
                'n_time_points': n_time_points,
                'n_na': n_na,
                'ablation_config_id': config_id,
                'ablation_modules': flags,
                'model_key': model_key,
                'model_path': model_path,
                'result_strategy': result_strategy_key,
                'effective_strategy': effective_strategy,
                'attack_type': attack_type,
                'mixed_attack_enabled': mixed_attack_enabled,
                'seeds': seeds,
                'repeats': repeats,
            },
            'malicious_counts': malicious_counts,
            'scenarios': scenario_records,
            'strategies': strategy_results,
        }

        out_file = eval_dir / 'comparison_results.json'
        with open(str(out_file), 'w') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)

        if scheduler_ablation_trace_entries:
            tenure_file = eval_dir / 'scheduler_selector_ablation_trace_ci.json'
            with open(str(tenure_file), 'w') as f:
                json.dump(scheduler_ablation_trace_entries, f, indent=2, ensure_ascii=False)

        print(f"  [ablation-eval] Config {config_id} done -> {out_file}")
        return result_data

    def run_counterfactual_ablation_ci(self,
                                       stage: str = 'all',
                                       config_list: Optional[List[str]] = None,
                                       seeds: Optional[List[int]] = None,
                                       repeats: int = 10,
                                       output_dir: Optional[str] = None,
                                       n_na: int = 20,
                                       n_time_points: Optional[int] = None,
                                       attack_type: str = 'TMA',
                                       mixed_attack_enabled: bool = True):
        """Top-level orchestrator for the counterfactual ablation experiment."""
        configs = ablation_validate_configs(config_list or ABLATION_ALL_4_CONFIGS)
        seeds = seeds or ABLATION_DEFAULT_SEEDS
        base = Path(output_dir) if output_dir else self._ablation_output_base()
        base.mkdir(parents=True, exist_ok=True)

        print(" Counterfactual ablation matrix experiment (Counterfactual Ablation)")
        print("=" * 60)
        print(f"  Configs: {len(configs)}  seeds: {len(seeds)}  repeats: {repeats}  stage: {stage}")
        print(f"  Output:  {base}")

        manifest = self._ablation_load_or_init_manifest(base, seeds, n_na)

        if stage in ('train', 'all'):
            print("\n--- Stage 1: Checkpoints ---")
            self.run_ablation_train(output_dir=str(base))
            manifest['models']['SelectorOnly'] = {
                'status': 'verified',
                'selector_path': str(SchedulerSelectorStrategy._DEFAULT_SELECTOR_PATH),
            }
            manifest['models']['SchedulerSelectorNoStain'] = {
                'status': 'verified',
                'scheduler_path': str(ABLATION_SCHEDULER_DIR / 'scheduler_policy_net_state_dict.pth'),
                'selector_path': str(SchedulerSelectorStrategy._DEFAULT_SELECTOR_PATH),
                'enable_stain_memory': False,
            }
            manifest['models']['SchedulerSelectorFull'] = {
                'status': 'verified',
                'scheduler_path': str(FULL_SCHEDULER_DIR / 'scheduler_policy_net_state_dict.pth'),
                'selector_path': str(SchedulerSelectorStrategy._DEFAULT_SELECTOR_PATH),
                'enable_stain_memory': True,
            }
            manifest['models'].pop('SchedulerSelector', None)
            self._ablation_save_manifest(base, manifest)

        if stage in ('eval', 'all'):
            print("\n--- Stage 2: Evaluation ---")
            meta = manifest.setdefault('experiment_meta', {})
            meta['malicious_ratios'] = list(ABLATION_DEFAULT_MALICIOUS_RATIOS)
            meta['n_na'] = int(n_na)
            meta['ablation_schema'] = 'TS'
            meta['ablation_strategy'] = 'scheduler_selector'
            self._ablation_save_manifest(base, manifest)
            for config_id in configs:
                try:
                    self.run_ablation_eval(
                        config_id=config_id,
                        seeds=seeds,
                        repeats=repeats,
                        output_dir=str(base),
                        n_na=n_na,
                        n_time_points=n_time_points,
                        attack_type=attack_type,
                        mixed_attack_enabled=mixed_attack_enabled,
                    )
                    flags = ablation_parse_config(config_id)
                    manifest.setdefault('configs', {})[config_id] = {
                        'modules': flags,
                        'model_key': ablation_model_key(config_id),
                        'eval_status': 'completed',
                        'eval_results_path': str(base / config_id / 'eval' / 'comparison_results.json'),
                    }
                except Exception as e:
                    print(f"  [ablation-eval] {config_id} FAILED: {e}")
                    traceback.print_exc()
                    manifest.setdefault('configs', {})[config_id] = {
                        'modules': ablation_parse_config(config_id),
                        'model_key': ablation_model_key(config_id),
                        'eval_status': f'failed: {e}',
                    }
                self._ablation_save_manifest(base, manifest)

        print("\n [ablation] Experiment finished.")
        print(f"   Manifest: {base / 'ablation_manifest.json'}")

    def _ablation_load_or_init_manifest(self, base: Path,
                                        seeds: List[int], n_na: int) -> dict:
        manifest_path = base / 'ablation_manifest.json'
        if manifest_path.exists():
            with open(str(manifest_path)) as f:
                return json.load(f)
        return {
            'experiment_meta': {
                'start_time': datetime.now().isoformat(),
                'ablation_schema': 'TS',
                'ablation_strategy': 'scheduler_selector',
                'seed_set': seeds,
                'malicious_ratios': ABLATION_DEFAULT_MALICIOUS_RATIOS,
                'n_na': n_na,
                'swcs_weights': ABLATION_SWCS_WEIGHTS,
            },
            'models': {},
            'configs': {},
        }

    def _ablation_save_manifest(self, base: Path, manifest: dict):
        manifest_path = base / 'ablation_manifest.json'
        with open(str(manifest_path), 'w') as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    def _taint_hierarchy_prepare_root(self, output_root: Optional[str] = None) -> Path:
        if output_root:
            root = Path(output_root).expanduser().resolve()
        else:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            root = TAINT_HIERARCHY_ABLATION_BASE / timestamp
            suffix = 1
            while root.exists():
                root = TAINT_HIERARCHY_ABLATION_BASE / f'{timestamp}_{suffix:02d}'
                suffix += 1

        if root.exists() and any(root.iterdir()):
            raise FileExistsError(
                f"Ablation output root already exists and is not empty: {root}. "
                "Use a new empty directory to avoid overwriting prior artifacts."
            )

        for subdir in (
            'checkpoints/no_taint_risk_scheduler',
            'eval',
            'plots',
            'logs',
        ):
            (root / subdir).mkdir(parents=True, exist_ok=True)
        return root

    def _taint_hierarchy_attack_configs(self, attack_suite: Optional[str]) -> List[dict]:
        raw_tokens = attack_suite or ','.join(TAINT_HIERARCHY_DEFAULT_ATTACK_SUITE)
        tokens = [token.strip() for token in str(raw_tokens).split(',') if token.strip()]
        if not tokens:
            tokens = TAINT_HIERARCHY_DEFAULT_ATTACK_SUITE.copy()

        attack_map = {
            'ME': {'label': 'ME', 'attack_type': 'ME', 'mixed_attack_enabled': False},
            'OSA': {'label': 'OSA', 'attack_type': 'OSA', 'mixed_attack_enabled': False},
            'OOA': {'label': 'OOA', 'attack_type': 'OOA', 'mixed_attack_enabled': False},
            'TMA': {'label': 'TMA', 'attack_type': 'TMA', 'mixed_attack_enabled': False},
            'MIXED': {'label': 'Mixed', 'attack_type': 'TMA', 'mixed_attack_enabled': True},
        }

        configs = []
        unknown = []
        for token in tokens:
            key = token.upper()
            if key not in attack_map:
                unknown.append(token)
            else:
                configs.append(dict(attack_map[key]))
        if unknown:
            raise ValueError(
                f"Unsupported ablation attack label(s): {unknown}. "
                "Supported labels: ME, OSA, OOA, TMA, Mixed."
            )
        return configs

    def _taint_hierarchy_verify_readonly_checkpoints(self) -> dict:
        full_scheduler_info = FULL_SCHEDULER_DIR / 'scheduler_model_info.json'
        full_scheduler_policy = FULL_SCHEDULER_DIR / 'scheduler_policy_net_state_dict.pth'
        selector_path = Path(SchedulerSelectorStrategy._DEFAULT_SELECTOR_PATH)
        required = [full_scheduler_info, full_scheduler_policy, selector_path]
        missing = [str(path) for path in required if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(
                "Taint/hierarchy ablation requires existing read-only checkpoints; missing: "
                + ", ".join(missing)
            )
        return {
            'full_scheduler_dir': str(FULL_SCHEDULER_DIR),
            'full_scheduler_info': str(full_scheduler_info),
            'full_scheduler_policy': str(full_scheduler_policy),
            'selector_checkpoint': str(selector_path),
        }

    def _taint_hierarchy_save_manifest(self, root: Path, manifest: dict):
        with open(str(root / 'ablation_manifest.json'), 'w') as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    def _taint_hierarchy_train_no_taint_risk_scheduler(self,
                                                       root: Path,
                                                       n_na: int,
                                                       n_time_points: int,
                                                       force_train: bool = False) -> Path:
        checkpoint_dir = root / 'checkpoints' / 'no_taint_risk_scheduler'
        policy_path = checkpoint_dir / 'scheduler_policy_net_state_dict.pth'
        info_path = checkpoint_dir / 'scheduler_model_info.json'
        if policy_path.is_file() and info_path.is_file() and not force_train:
            print(f"  [taint-hierarchy] Reusing no-taint-risk Scheduler in isolated root: {checkpoint_dir}")
            return checkpoint_dir
        if any(checkpoint_dir.iterdir()):
            raise FileExistsError(
                f"No-taint-risk Scheduler checkpoint directory is not empty: {checkpoint_dir}. "
                "Refusing to train into a non-empty directory."
            )

        train_script = Path(__file__).resolve().parents[1] / 'src' / 'train_scheduler_agent.py'
        log_file = root / 'logs' / 'no_taint_risk_scheduler_train.log'
        cmd = [
            sys.executable,
            str(train_script),
            '--selector_checkpoint', str(SchedulerSelectorStrategy._DEFAULT_SELECTOR_PATH),
            '--output_dir', str(checkpoint_dir),
            '--seed', '42',
            '--n_na', str(int(n_na)),
            '--base_k', str(int(self.config.training.SELECTED_NA_COUNT)),
            '--episodes', '800',
            '--steps_per_episode', str(int(n_time_points)),
            '--execution_cycles', str(int(self.config.training.EXECUTION_CYCLES)),
            '--malicious_ratios',
            *[str(float(ratio)) for ratio in ABLATION_DEFAULT_MALICIOUS_RATIOS],
            '--attack_type', 'TMA',
            '--mixed_attack_enabled',
            '--disable_stain_memory',
            '--disable_taint_aware_risk_inputs',
            '--selected_stain_mean_weight', '0',
            '--selected_stain_p80_weight', '0',
            '--no_plot_results',
        ]

        print("  [taint-hierarchy] Training isolated no-taint-risk Scheduler")
        print(f"    Output: {checkpoint_dir}")
        print(f"    Log:    {log_file}")
        with open(str(log_file), 'w') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)

        if not policy_path.is_file() or not info_path.is_file():
            raise FileNotFoundError(
                f"No-taint-risk Scheduler training finished but expected artifacts are missing in {checkpoint_dir}"
            )

        with open(str(info_path)) as f:
            model_info = json.load(f)
        args_info = model_info.get('args', {})
        if bool(model_info.get('resolved_enable_stain_memory', True)):
            raise RuntimeError("No-taint-risk Scheduler metadata still reports resolved_enable_stain_memory=true")
        if not bool(model_info.get('disable_taint_aware_risk_inputs', False)):
            raise RuntimeError("No-taint-risk Scheduler metadata does not disable taint-aware risk inputs")
        if float(args_info.get('selected_stain_mean_weight', 1.0)) != 0.0:
            raise RuntimeError("No-taint-risk Scheduler metadata has nonzero selected_stain_mean_weight")
        if float(args_info.get('selected_stain_p80_weight', 1.0)) != 0.0:
            raise RuntimeError("No-taint-risk Scheduler metadata has nonzero selected_stain_p80_weight")
        return checkpoint_dir

    def run_taint_hierarchy_ablation_eval(self,
                                          root: Path,
                                          config_id: str,
                                          attack_config: dict,
                                          no_taint_risk_scheduler_dir: Path,
                                          seeds: Optional[List[int]] = None,
                                          repeats: int = 10,
                                          n_na: int = 20,
                                          n_time_points: Optional[int] = None):
        """Evaluate one isolated TS ablation config/attack pair under timestamped root."""
        flags = ablation_parse_config(config_id)
        result_strategy_key = 'scheduler_selector'
        effective_strategy = 'scheduler_selector' if flags['S'] else 'selector_only'
        scheduler_dir = None
        if flags['S']:
            scheduler_dir = FULL_SCHEDULER_DIR if flags['T'] else no_taint_risk_scheduler_dir

        attack_label = str(attack_config['label'])
        attack_type = str(attack_config['attack_type'])
        mixed_attack_enabled = bool(attack_config['mixed_attack_enabled'])
        eval_dir = root / 'eval' / config_id / attack_label
        eval_dir.mkdir(parents=True, exist_ok=False)

        if n_time_points is None:
            n_time_points = self.config.training.N_TIME_POINTS

        seeds = seeds or ABLATION_DEFAULT_SEEDS
        malicious_counts = ablation_expected_malicious_counts(n_na)
        model_key = ablation_model_key(config_id)
        model_path = (
            str(scheduler_dir / 'scheduler_policy_net_state_dict.pth')
            if flags['S'] else str(SchedulerSelectorStrategy._DEFAULT_SELECTOR_PATH)
        )

        print(f"\n  [taint-hierarchy-eval] Config {config_id} attack={attack_label}")
        print(f"    Taint memory: {flags['T']}  Scheduler: {flags['S']}")
        print(f"    Effective strategy: {effective_strategy}")
        print(f"    Model: {model_key} ({model_path})")
        print(f"    Output: {eval_dir}")

        all_strategies = [result_strategy_key]
        base_env_params = self.config.get_environment_params()
        base_env_params['n_na'] = n_na
        base_env_params['malicious_attack_type'] = attack_type

        base_numeric_keys = [
            'malicious_na_selection_count', 'malicious_na_selection_rate',
            'avg_delay_level', 'reputation_change', 'avg_success_rate',
            'total_selections', 'transaction_count',
            'avg_committee_size', 'avg_scheduler_final_k', 'avg_scheduler_candidate_pool_k',
            'avg_candidate_pool_malicious_rate',
        ]

        strategy_results = {
            result_strategy_key: {
                'metrics': [],
                'reputation_changes': [],
                'metrics_std': [],
                'metrics_ci95': [],
                'metrics_by_repeat': [],
            }
        }
        scenario_records = []
        scheduler_ablation_trace_entries = []

        ablation_context = {
            'enable_stain_memory': bool(flags['T']),
            'disable_taint_aware_risk_inputs': bool(flags['S'] and not flags['T']),
        }
        if scheduler_dir is not None:
            ablation_context['scheduler_dir'] = str(scheduler_dir)

        for malicious_count in malicious_counts:
            print(f"\n    Malicious count: {malicious_count}")
            scenario_repeat_records = []
            per_strategy_repeat_metrics = {result_strategy_key: []}

            for repeat_id in range(int(repeats)):
                seed = seeds[repeat_id % len(seeds)]
                scenario_seed = self._resolve_scenario_seed(
                    base_seed=seed,
                    malicious_count=malicious_count,
                    n_na=n_na,
                    repeat_id=repeat_id,
                    seed_policy='fixed',
                )
                set_all_seeds(scenario_seed)

                probe_params = base_env_params.copy()
                probe_params['malicious_attack_enabled'] = False
                probe_params['malicious_attack_indices'] = []
                probe_config = NAConfig(**probe_params)
                probe_env = create_baseline_environment(probe_config)

                attack_order = self._compute_malicious_order_by_mode(probe_env, scenario_seed, 'random')
                malicious_indices = attack_order[:malicious_count]
                malicious_attack_type_map = self._sample_node_level_attack_types(
                    malicious_indices=malicious_indices,
                    scenario_seed=scenario_seed,
                    attack_type=attack_type,
                    mixed_attack_enabled=mixed_attack_enabled,
                )

                scenario_repeat_records.append({
                    'repeat_id': int(repeat_id),
                    'scenario_seed': int(scenario_seed),
                    'malicious_indices': [int(x) for x in malicious_indices],
                    'attack_order': [int(x) for x in attack_order],
                    'malicious_attack_type_map': {str(k): v for k, v in malicious_attack_type_map.items()},
                })

                for strategy_name in all_strategies:
                    print(
                        f"\r      {strategy_name}({effective_strategy}) | repeat {repeat_id + 1}/{repeats}",
                        end='',
                    )
                    set_all_seeds(scenario_seed)
                    scenario_params = base_env_params.copy()
                    scenario_params['malicious_attack_enabled'] = malicious_count > 0
                    scenario_params['malicious_attack_indices'] = malicious_indices.copy()
                    scenario_params['malicious_attack_type_map'] = malicious_attack_type_map.copy()

                    na_config = NAConfig(**scenario_params)

                    try:
                        history, _ = self.run_strategy_test(
                            strategy_name=effective_strategy,
                            n_time_points=n_time_points,
                            n_na=n_na,
                            na_config=na_config,
                            save_visuals=False,
                            warmup_first_round=True,
                            warmup_cache_policy='off',
                            collect_tenure_inputs=False,
                            save_strategy_results=False,
                            warmup_cache_key=(
                                f"taint_hierarchy|{root.name}|{config_id}|{attack_label}|"
                                f"n_na={n_na}|tp={n_time_points}|seed={scenario_seed}|"
                                f"attack_map={json.dumps(malicious_attack_type_map, sort_keys=True)}"
                            ),
                            ablation_context=ablation_context,
                        )

                        scheduler_ablation_trace_entries.append({
                            'malicious_count': int(malicious_count),
                            'repeat_id': int(repeat_id),
                            'scenario_seed': int(scenario_seed),
                            'strategy_name': strategy_name,
                            'effective_strategy': effective_strategy,
                            'config_id': config_id,
                            'attack_label': attack_label,
                            'malicious_indices': [int(x) for x in malicious_indices],
                            'malicious_attack_type_map': {str(k): v for k, v in malicious_attack_type_map.items()},
                            'selected_nas_history': history.get('selected_nas_history', []),
                            'tenure_input_snapshots': history.get('tenure_input_snapshots', []),
                        })

                        metrics = self._calculate_strategy_metrics(
                            history, strategy_name, malicious_indices,
                            scenario_seed, scenario_params,
                        )
                        metrics['effective_strategy'] = effective_strategy
                        metrics['ablation_config_id'] = config_id
                        metrics['attack_label'] = attack_label
                        per_strategy_repeat_metrics[strategy_name].append(metrics)
                    except Exception as e:
                        print(f"\n      [WARN] repeat {repeat_id} failed: {e}")
                        per_strategy_repeat_metrics[strategy_name].append(None)

            print()
            scenario_records.append({
                'malicious_count': int(malicious_count),
                'repeats': scenario_repeat_records,
            })

            for strategy_name in all_strategies:
                valid_metrics = [m for m in per_strategy_repeat_metrics[strategy_name] if m is not None]
                if not valid_metrics:
                    for key in ('metrics', 'reputation_changes', 'metrics_std', 'metrics_ci95',
                                'metrics_by_repeat'):
                        strategy_results[strategy_name][key].append(None)
                    continue

                numeric_keys = [key for key in base_numeric_keys if key in valid_metrics[0]]
                for metric in valid_metrics:
                    for key, value in metric.items():
                        if key in numeric_keys:
                            continue
                        if isinstance(value, (int, float, np.integer, np.floating)):
                            numeric_keys.append(key)

                n_valid = len(valid_metrics)
                repeat_rows = []
                for metric in valid_metrics:
                    row = {'strategy_name': strategy_name}
                    for key in numeric_keys:
                        value = metric.get(key)
                        if value is None:
                            row[key] = None
                        elif key in ('total_selections', 'transaction_count'):
                            row[key] = int(round(float(value)))
                        else:
                            row[key] = float(value)
                    repeat_rows.append(row)

                mean_m = {'strategy_name': strategy_name}
                std_m = {'strategy_name': strategy_name}
                ci95_m = {'strategy_name': strategy_name}
                for key in numeric_keys:
                    values = np.array(
                        [float(m[key]) for m in valid_metrics if m.get(key) is not None],
                        dtype=float,
                    )
                    if values.size == 0:
                        continue
                    mean_val = float(np.mean(values))
                    std_val = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
                    ci_val = float(1.96 * std_val / np.sqrt(values.size)) if values.size > 1 else 0.0
                    mean_m[key] = int(round(mean_val)) if key in ('total_selections', 'transaction_count') else mean_val
                    std_m[key] = std_val
                    ci95_m[key] = ci_val
                strategy_results[strategy_name]['metrics'].append(mean_m)
                strategy_results[strategy_name]['reputation_changes'].append(mean_m.get('reputation_change'))
                strategy_results[strategy_name]['metrics_std'].append(std_m)
                strategy_results[strategy_name]['metrics_ci95'].append(ci95_m)
                strategy_results[strategy_name]['metrics_by_repeat'].append(repeat_rows)

        result_data = {
            'test_info': {
                'test_date': datetime.now().isoformat(),
                'n_time_points': int(n_time_points),
                'n_na': int(n_na),
                'ablation_schema': 'TS',
                'ablation_config_id': config_id,
                'ablation_modules': flags,
                'model_key': model_key,
                'model_path': model_path,
                'result_strategy': result_strategy_key,
                'effective_strategy': effective_strategy,
                'attack_label': attack_label,
                'attack_type': attack_type,
                'mixed_attack_enabled': mixed_attack_enabled,
                'seeds': [int(seed) for seed in seeds],
                'repeats': int(repeats),
                'output_root': str(root),
                'warmup_cache_policy': 'off',
            },
            'malicious_counts': malicious_counts,
            'scenarios': scenario_records,
            'strategies': strategy_results,
        }

        out_file = eval_dir / 'comparison_results.json'
        with open(str(out_file), 'w') as f:
            json.dump(result_data, f, indent=2, ensure_ascii=False)

        if scheduler_ablation_trace_entries:
            trace_file = eval_dir / 'scheduler_selector_ablation_trace_ci.json'
            with open(str(trace_file), 'w') as f:
                json.dump(scheduler_ablation_trace_entries, f, indent=2, ensure_ascii=False)

        print(f"  [taint-hierarchy-eval] Config {config_id} attack={attack_label} done -> {out_file}")
        return result_data

    def _taint_hierarchy_generate_summary_plots(self,
                                                root: Path,
                                                configs: List[str],
                                                attacks: List[dict]) -> List[str]:
        plots_dir = root / 'plots'
        plots_dir.mkdir(parents=True, exist_ok=True)
        metric_specs = [
            ('malicious_na_selection_rate', 'Malicious-CA selection rate (%)', 100.0),
            ('avg_success_rate', 'Certificate issuance success rate (%)', 100.0),
            ('avg_delay_level', 'Average latency level', 1.0),
        ]
        config_labels = {
            '00': '00 Selector-only',
            '01': '01 w/o taint-memory',
            '10': '10 Selector + taint-memory state',
            '11': '11 Full SP-HMARL',
        }
        written = []
        for attack_cfg in attacks:
            attack_label = str(attack_cfg['label'])
            fig, axes = plt.subplots(1, len(metric_specs), figsize=(15, 4.8), squeeze=False)
            has_any_series = False
            for ax, (metric_key, ylabel, scale) in zip(axes[0], metric_specs):
                for config_id in configs:
                    result_path = root / 'eval' / config_id / attack_label / 'comparison_results.json'
                    if not result_path.is_file():
                        continue
                    with open(str(result_path)) as f:
                        result_data = json.load(f)
                    malicious_counts = result_data.get('malicious_counts', [])
                    strategy_data = result_data.get('strategies', {}).get('scheduler_selector', {})
                    metrics_rows = strategy_data.get('metrics', [])
                    ci_rows = strategy_data.get('metrics_ci95', [])
                    y_values = []
                    y_err = []
                    x_values = []
                    for idx, malicious_count in enumerate(malicious_counts):
                        if idx >= len(metrics_rows) or not metrics_rows[idx]:
                            continue
                        value = metrics_rows[idx].get(metric_key)
                        if value is None:
                            continue
                        x_values.append(int(malicious_count))
                        y_values.append(float(value) * scale)
                        ci_value = 0.0
                        if idx < len(ci_rows) and ci_rows[idx]:
                            ci_value = float(ci_rows[idx].get(metric_key, 0.0)) * scale
                        y_err.append(ci_value)
                    if not x_values:
                        continue
                    has_any_series = True
                    ax.errorbar(
                        x_values,
                        y_values,
                        yerr=y_err,
                        marker='o',
                        linewidth=1.6,
                        capsize=3,
                        label=config_labels.get(config_id, config_id),
                    )
                ax.set_xlabel('Number of malicious CAs')
                ax.set_ylabel(ylabel)
                ax.grid(True, linestyle='--', alpha=0.35)
            handles, labels = axes[0][0].get_legend_handles_labels()
            if handles:
                fig.legend(
                    handles,
                    labels,
                    loc='lower center',
                    bbox_to_anchor=(0.5, 0.01),
                    ncol=min(4, len(labels)),
                    frameon=False,
                    fontsize=9,
                    columnspacing=1.15,
                    handlelength=1.7,
                )
            fig.suptitle(f'Taint-memory / hierarchy ablation under {attack_label}', y=0.98)
            fig.tight_layout(rect=(0, 0.14, 1, 0.91))
            out_pdf = plots_dir / f'taint_hierarchy_ablation_{attack_label}.pdf'
            out_png = plots_dir / f'taint_hierarchy_ablation_{attack_label}.png'
            if out_pdf.exists() or out_png.exists():
                plt.close(fig)
                raise FileExistsError(f"Refusing to overwrite existing plot files for attack {attack_label}")
            if has_any_series:
                fig.savefig(str(out_pdf), bbox_inches='tight')
                fig.savefig(str(out_png), dpi=200, bbox_inches='tight')
                written.extend([str(out_pdf), str(out_png)])
            plt.close(fig)
        return written

    def run_taint_hierarchy_ablation(self,
                                     config_list: Optional[List[str]] = None,
                                     seeds: Optional[List[int]] = None,
                                     repeats: int = 10,
                                     output_root: Optional[str] = None,
                                     attack_suite: Optional[str] = None,
                                     force_train: bool = False,
                                     n_na: int = 20,
                                     n_time_points: Optional[int] = None):
        """Run isolated TS ablation with timestamped artifacts and read-only full checkpoints."""
        configs = ablation_validate_configs(config_list or ABLATION_ALL_4_CONFIGS)
        seeds = seeds or ABLATION_DEFAULT_SEEDS
        if n_time_points is None:
            n_time_points = self.config.training.N_TIME_POINTS

        root = self._taint_hierarchy_prepare_root(output_root)
        self.save_dir = str(root)
        self.results_dir = root
        self.warmup_cache_dir = root / 'logs' / 'warmup_snapshots'
        self.warmup_cache_dir.mkdir(parents=True, exist_ok=True)
        attacks = self._taint_hierarchy_attack_configs(attack_suite)
        readonly_paths = self._taint_hierarchy_verify_readonly_checkpoints()
        no_taint_risk_scheduler_dir = root / 'checkpoints' / 'no_taint_risk_scheduler'

        manifest = {
            'experiment_meta': {
                'start_time': datetime.now().isoformat(),
                'output_root': str(root),
                'ablation_schema': 'TS',
                'description': 'Isolated taint-aware risk modeling and hierarchical Scheduler ablation.',
                'overwrite_existing': False,
                'configs': configs,
                'attack_suite': [cfg['label'] for cfg in attacks],
                'seed_set': [int(seed) for seed in seeds],
                'repeats': int(repeats),
                'n_na': int(n_na),
                'n_time_points': int(n_time_points),
                'malicious_ratios': list(ABLATION_DEFAULT_MALICIOUS_RATIOS),
                'primary_contrasts': {
                    'taint_aware_risk_modeling_contribution': '11 vs 01',
                    'hierarchical_scheduler_contribution': '01 vs 00',
                    'full_system_gain': '11 vs 00',
                    'diagnostic_group': '10',
                },
            },
            'readonly_inputs': readonly_paths,
            'outputs': {
                'no_taint_risk_scheduler_dir': str(no_taint_risk_scheduler_dir),
                'eval_dir': str(root / 'eval'),
                'plots_dir': str(root / 'plots'),
                'logs_dir': str(root / 'logs'),
            },
            'models': {},
            'configs': {},
        }
        self._taint_hierarchy_save_manifest(root, manifest)

        needs_no_taint_risk_scheduler = any(
            ablation_parse_config(config_id)['S'] and not ablation_parse_config(config_id)['T']
            for config_id in configs
        )
        if needs_no_taint_risk_scheduler:
            no_taint_risk_scheduler_dir = self._taint_hierarchy_train_no_taint_risk_scheduler(
                root=root,
                n_na=n_na,
                n_time_points=n_time_points,
                force_train=force_train,
            )
            manifest['models']['SchedulerSelectorNoTaintRisk'] = {
                'status': 'trained',
                'scheduler_dir': str(no_taint_risk_scheduler_dir),
                'scheduler_policy': str(no_taint_risk_scheduler_dir / 'scheduler_policy_net_state_dict.pth'),
                'scheduler_info': str(no_taint_risk_scheduler_dir / 'scheduler_model_info.json'),
                'selector_path': readonly_paths['selector_checkpoint'],
                'enable_stain_memory': False,
                'disable_taint_aware_risk_inputs': True,
                'selected_stain_mean_weight': 0,
                'selected_stain_p80_weight': 0,
            }
        else:
            manifest['models']['SchedulerSelectorNoTaintRisk'] = {
                'status': 'not_required_for_selected_configs',
                'scheduler_dir': str(no_taint_risk_scheduler_dir),
            }
        manifest['models']['SchedulerSelectorFull'] = {
            'status': 'readonly_verified',
            'scheduler_dir': readonly_paths['full_scheduler_dir'],
            'scheduler_policy': readonly_paths['full_scheduler_policy'],
            'scheduler_info': readonly_paths['full_scheduler_info'],
            'selector_path': readonly_paths['selector_checkpoint'],
            'enable_stain_memory': True,
        }
        manifest['models']['SelectorOnly'] = {
            'status': 'readonly_verified',
            'selector_path': readonly_paths['selector_checkpoint'],
        }
        self._taint_hierarchy_save_manifest(root, manifest)

        print(" Isolated taint-memory / hierarchy ablation")
        print("=" * 60)
        print(f"  Root:     {root}")
        print(f"  Configs:  {configs}")
        print(f"  Attacks:  {[cfg['label'] for cfg in attacks]}")
        print(f"  Seeds:    {len(seeds)}  repeats={repeats}")
        print(f"  n_na={n_na}  time_points={n_time_points}")

        for attack_cfg in attacks:
            for config_id in configs:
                try:
                    self.run_taint_hierarchy_ablation_eval(
                        root=root,
                        config_id=config_id,
                        attack_config=attack_cfg,
                        no_taint_risk_scheduler_dir=no_taint_risk_scheduler_dir,
                        seeds=seeds,
                        repeats=repeats,
                        n_na=n_na,
                        n_time_points=n_time_points,
                    )
                    manifest.setdefault('configs', {}).setdefault(config_id, {
                        'modules': ablation_parse_config(config_id),
                        'model_key': ablation_model_key(config_id),
                        'attacks': {},
                    })
                    manifest['configs'][config_id]['attacks'][attack_cfg['label']] = {
                        'eval_status': 'completed',
                        'eval_results_path': str(
                            root / 'eval' / config_id / attack_cfg['label'] / 'comparison_results.json'
                        ),
                    }
                except Exception as e:
                    print(f"  [taint-hierarchy-eval] {config_id}/{attack_cfg['label']} FAILED: {e}")
                    traceback.print_exc()
                    manifest.setdefault('configs', {}).setdefault(config_id, {
                        'modules': ablation_parse_config(config_id),
                        'model_key': ablation_model_key(config_id),
                        'attacks': {},
                    })
                    manifest['configs'][config_id]['attacks'][attack_cfg['label']] = {
                        'eval_status': f'failed: {e}',
                    }
                self._taint_hierarchy_save_manifest(root, manifest)

        plot_files = self._taint_hierarchy_generate_summary_plots(root, configs, attacks)
        manifest['outputs']['plot_files'] = plot_files
        manifest['experiment_meta']['end_time'] = datetime.now().isoformat()
        self._taint_hierarchy_save_manifest(root, manifest)
        print("\n [taint-hierarchy] Experiment finished.")
        print(f"   Manifest: {root / 'ablation_manifest.json'}")
        return root


class RandomAgent:
    """
    Randomness and reproducibility settings.
    """

    def __init__(self, n_na):
        self.n_na = n_na

    def select_action(self, state):
        return np.random.randint(0, self.n_na)

    def store(self, *args):
        pass  # Randomness and reproducibility settings.

    def maybe_update(self):
        pass  # Randomness and reproducibility settings.


def interactive_mode_selection():
    """
    Selection logic.
    """
    print(" CA Selection Policy")
    print("=" * 50)
    print()

    print(" Available test modes:")
    print("   1. Single-policy test      - policy test")
    print("   2. All-policy comparison      - compare key metrics for all policies")
    print("   3. Cold/warm comparison      - compare DRL cold start with warm-up")
    print("   4. Scale sensitivity      - TM at different CA scales (options: single run / dual-model parallel)")
    print("   5. time sliding-window ablation comparison - compare DRL-DPKI Full vs w/o slide window")
    print("   6. Counterfactual ablation matrix experiment  - four TS variants (T=taint, S=Scheduler)")
    print("   7. Attack-type robustness experiment - ME/OSA/OOA/TMA/Mixed threat-model coverage validation")
    print("   8. committee scale sensitivity - k(n)=min(60,max(5,ceil(0.01n))) proportional stress experiment")
    print()

    while True:
        try:
            choice = input("Select test mode (1-8) or 'q' to exit: ").strip()

            if choice.lower() == 'q':
                print(" Goodbye!")
                return None

            if choice == '1':
                print(" Selected: single-policy test")
                return 'single'
            elif choice == '2':
                print(" Selected: all-policy comparison")
                return 'compare'
            elif choice == '3':
                print(" Selected: DRL cold/warm comparison")
                return 'compare_drl_cold_warm'
            elif choice == '4':
                print(" Selected: CA scale sensitivity experiment")
                return 'ca_scale_sensitivity'
            elif choice == '5':
                print(" Selected: time sliding-window ablation comparison")
                return 'drl_slidewindow_ablation'
            elif choice == '6':
                print(" Selected: counterfactual ablation matrix experiment")
                return 'counterfactual_ablation'
            elif choice == '7':
                print(" Selected: attack-type robustness experiment")
                return 'attack_robustness'
            elif choice == '8':
                print(" Selected: committee scale sensitivity experiment")
                return 'committee_size_sensitivity'
            else:
                print(" invalid selection, please enter 1-8 or 'q'")
                print()

        except KeyboardInterrupt:
            print("\n Goodbye!")
            return None
        except Exception as e:
            print(f" input error: {e}")
            print()


def interactive_compare_repeats_selection():
    # Selection logic.
    print()
    print(" All-policy comparison execution options:")
    print("   1. run once   - single-scenario comparison")
    print("   2. run 10 times  - repeated experiment (CI), output mean and 95% confidence interval")
    print()

    while True:
        try:
            choice = input("Select run count (1/2) or 'q' cancel: ").strip().lower()

            if choice == 'q':
                print(" Cancelled all-policy comparison")
                return None
            if choice == '1':
                print(" Selected: run once (single scenario)")
                return 1
            if choice == '2':
                print(" Selected: run 10 times (CI repeated experiment)")
                return 10

            print(" Invalid selection, please enter 1 / 2 or 'q'")
            print()
        except KeyboardInterrupt:
            print("\n Cancelled all-policy comparison")
            return None
        except Exception as e:
            print(f" input error: {e}")
            print()


def interactive_ca_scale_run_mode() -> Optional[str]:
    # Model handling.
    print()
    print(" CA scale sensitivity run mode:")
    print("   1. single run       - can select TM or SP-HMARL")
    print("   2. dual-model parallel     - run full TM and models_normal (stain disabled + DSEA + Adaptive) as two subprocesses")
    print()

    while True:
        try:
            choice = input("Select (1 or 2) or 'q' cancel: ").strip().lower()
            if choice == 'q':
                print(" cancelled CA scale sensitivity")
                return None
            if choice == '1':
                print(" selected: single run CA scale sensitivity")
                return 'single'
            if choice == '2':
                print(" selected: dual-model parallel CA scale sensitivity")
                return 'dual'
            print(" Invalid selection, please enter 1 / 2 or 'q'")
            print()
        except KeyboardInterrupt:
            print("\n cancelled CA scale sensitivity")
            return None
        except Exception as e:
            print(f" input error: {e}")
            print()


def interactive_ca_scale_strategy_selection(default_strategy: str = 'scheduler_selector') -> Optional[str]:
    # Selection logic.
    default_strategy = str(default_strategy or 'scheduler_selector').strip().lower()
    if default_strategy not in ('tm', 'scheduler_selector'):
        default_strategy = 'scheduler_selector'

    print()
    print(" CA scale sensitivity policy selection:")
    print("   1. TM                 - original TM/Selector path")
    print("   2. SP-HMARL        - scheduler + selector path")
    print(f"   Press Enter to use the default policy ({STRATEGY_DISPLAY_NAMES.get(default_strategy, default_strategy)})")
    print()

    while True:
        try:
            choice = input("Select policy (1/2) or 'q' cancel: ").strip().lower()
            if not choice:
                selected = default_strategy
            elif choice == 'q':
                print(" cancelled CA scale sensitivity")
                return None
            elif choice == '1':
                selected = 'tm'
            elif choice == '2':
                selected = 'scheduler_selector'
            else:
                print(" Invalid selection, please enter 1 / 2, press Enter, or 'q'")
                print()
                continue

            print(f" Selected policy: {STRATEGY_DISPLAY_NAMES.get(selected, selected)}")
            return selected
        except KeyboardInterrupt:
            print("\n cancelled CA scale sensitivity")
            return None
        except Exception as e:
            print(f" input error: {e}")
            print()


def interactive_strategy_selection():
    """
    Selection logic.
    """
    print(" NA Selection Policy")
    print("=" * 50)
    print()

    # Implementation note.
    strategies = {
        '1': 'random',
        '2': 'reputation',
        '3': 'balanced',
        '4': 'hunger',
        '5': 'weighted',
        '6': 'lints',
        '7': 'round_robin',
        '8': 'ddqn',
        '9': 'adaptive',
        '10': 'epsilon_greedy',
        '11': 'multi_criteria',
        '12': 'psg',
        '13': 'ga',
        '14': 'tm',
        '15': 'rdrs_selector',
        '16': 'selector_only',
        '17': 'scheduler_selector'
    }

    print(" Available NA selection policies:")
    print("   1. Random Selection      - random selection policy")
    print("   2. Reputation-based      - reputation-based selection")
    print("   3. Balanced Selection    - balanced selection policy (3 high, 2 low)")
    print("   4. Hunger-based          - hunger-based selection")
    print("   5. Weighted Selection    - weighted composite policy")
    print("   6. LinTS                 - Linear Thompson Sampling (bandit)")
    print("   7. Round Robin           - round-robin selection policy (fixed random order)")
    print("   8. DDQN Model            - trained-model deep Q-network policy")
    print("   9. Historical Learning   - historical learning policy (multi-factor evaluation + historical adaptation)")
    print("   10. Epsilon Greedy       - epsilon-greedy policy (exploration-exploitation balance)")
    print("   11. Multi-Criteria       - multi-criteria decision policy (TOPSIS metric)")
    print("   12. Partial Semi-Greedy  - semi-greedy policy (reward metric = 3)")
    print("   13. Genetic Algorithm     - genetic-algorithm selection policy")
    print("   14. TM                   - legacy TM entry (compatible)")
    print("   15. RDRS + Selector      - reputation-driven dynamic reorganization + Selector")
    print("   16. Selector-only        - single-layer selection using the same selector weights as Scheduler")
    print("   17. SP-HMARL            - full hierarchical scheduling-selection method")
    print()

    # Selection logic.
    while True:
        try:
            choice = input("Select policy number (1-17) or 'q' to exit: ").strip()

            if choice.lower() == 'q':
                print(" Goodbye!")
                return None

            if choice in strategies:
                selected_strategy = strategies[choice]
                strategy_names = {
                    'random': 'Random Selection',
                    'reputation': 'Reputation-based',
                    'balanced': 'Balanced Selection',
                    'hunger': 'Hunger-based',
                    'weighted': 'Weighted Selection',
                    'lints': 'LinTS (Linear Thompson Sampling)',
                    'round_robin': 'Round Robin',
                    'ddqn': 'DDQN Model',
                    'adaptive': 'Historical Learning Strategy',
                    'epsilon_greedy': 'Epsilon Greedy',
                    'multi_criteria': 'Multi-Criteria',
                    'psg': 'Partial Semi-Greedy',
                    'ga': 'Genetic Algorithm',
                    'tm': 'TM',
                    'rdrs_selector': 'RDRS + Selector',
                    'selector_only': 'Selector-only',
                    'scheduler_selector': 'SP-HMARL'
                }

                print(f" Selected policy: {strategy_names[selected_strategy]}")
                print()
                print(" Default configuration:")
                print("   - NA count: 20")
                print("   - total time-point count: 150")
                print("   - random seed: 42")
                print("   - malicious attack type: OSAattack")
                print()

                confirm = input("Use this configuration to start testing? (Y/n): ").strip().lower()
                if confirm in ['', 'y', 'yes']:
                    return selected_strategy
                else:
                    print(" cancelled,please select again")
                    print()
                    continue
            else:
                print(" invalid selection,please enter 1-17 or 'q'")
                print()

        except KeyboardInterrupt:
            print("\n Goodbye!")
            return None
        except Exception as e:
            print(f" input error: {e}")
            print()


def parse_arguments():
    """
    Parameter handling.
    """
    parser = argparse.ArgumentParser(description='NA selection optimization experiment platform')

    # Implementation note.
    parser.add_argument('--strategy', type=str, default=None,
                       choices=['random', 'reputation', 'balanced', 'hunger', 'weighted', 'lints', 'round_robin', 'ddqn', 'adaptive', 'epsilon_greedy', 'multi_criteria', 'psg', 'ga', 'tm', 'rdrs_selector', 'selector_only', 'scheduler_selector'],
                       help='directly specify policy type(skipinteractive selection)')

    parser.add_argument('--compare-all', action='store_true',
                       help='run all-policy comparison mode(help text10help text,help textQ-value and95%%help text)')

    parser.add_argument('--compare-all-ci', action='store_true',
                       help='run repeated all-policy comparison mode(fixedrandommaliciousCAhelp text,help text10help text,help textQ-value and95%%help text)')

    parser.add_argument('--honest-condition-ci', action='store_true',
                       help='run normal-CA condition performance experiment,resulthelp texthonest_condition_cihelp text')
    parser.add_argument('--honest-condition-repeats', type=int, default=10,
                       help='normal-CA condition performance experimentrepeat count (default: 10)')

    parser.add_argument('--compare-drl-cold-warm', action='store_true',
                       help='run DRL-DPKI cold/warm start comparison(generate four metric comparison charts)')

    parser.add_argument('--attack-robustness', action='store_true',
                       help='run attack-type robustness experiment(ME/OSA/OOA/TMA/Mixed)')
    parser.add_argument('--attack-robustness-malicious-ratio', type=float, default=0.3,
                       help='attack-type robustness experiment:maliciousCAhelp text (default: 0.3)')
    parser.add_argument('--attack-robustness-repeats', type=int, default=10,
                       help='attack-type robustness experiment:repeat count for each attack scenario (default: 10)')

    parser.add_argument('--ca-scale-sensitivity', action='store_true',
                       help='run CA scale sensitivity experiment (default SP-HMARL, node-level mixed attack, all-policy comparison, 5 independent seed repeats; cold/warm start and random/reputation malicious CA selection)')

    parser.add_argument('--ca-scale-repeats', type=int, default=5,
                       help='CA scale sensitivity: random-seed repeat count for each (scale, malicious count) scenario (default: 5)')

    parser.add_argument('--ca-scale-sensitivity-dual', action='store_true',
                       help='parallel dual run CA scale sensitivity: full TM and models_normal (stain disabled + DSEA + Adaptive), separate directories and logs')

    parser.add_argument('--ca-scale-dual-gpu-a', type=str, default='0',
                       help='dual subprocess A  CUDA_VISIBLE_DEVICES (default: 0)')
    parser.add_argument('--ca-scale-dual-gpu-b', type=str, default='1',
                       help='dual subprocess B  CUDA_VISIBLE_DEVICES (default: 1)')

    parser.add_argument('--ca-scale-model-path', type=str, default=None,
                       help='CA scale sensitivity: TM weight .pth absolute or relative path (default models/selector_full/policy_net_state_dict.pth)')
    parser.add_argument('--ca-scale-result-name', type=str, default=None,
                       help='CA scale sensitivity: result JSON filename (basename, default ca_scale_sensitivity_results.json)')
    parser.add_argument('--ca-scale-profile', type=str, default=None,
                       help='CA scale sensitivity: full_tm (default) or models_normal (stain disabled + DSEA + Adaptive)')
    parser.add_argument('--ca-scale-model-tag', type=str, default=None,
                       help='CA scale sensitivity: short label written to test_info')
    parser.add_argument('--ca-scale-strategy', type=str, default='scheduler_selector',
                       choices=['tm', 'scheduler_selector'],
                       help='CA scale sensitivity: single-run policy (default: scheduler_selector)')
    parser.add_argument('--ca-scale-gpu', type=str, default='1',
                       help='CA scale sensitivity: physical GPU index; use cpu/-1 to disable CUDA (default: 1)')

    parser.add_argument('--committee-size-sensitivity', action='store_true',
                       help='run committee scale sensitivity experiment (k(n)=min(60,max(5,ceil(0.01n)))), independent output without overwriting CA scale sensitivity')
    parser.add_argument('--committee-size-repeats', type=int, default=5,
                       help='committee scale sensitivity: random-seed repeat count for each (scale, malicious count) scenario (default: 5)')
    parser.add_argument('--committee-size-scales', type=str, default='400,1000,2500,5200,6000',
                       help='committee scale sensitivity: CA scale list, comma-separated (default: 400,1000,2500,5200,6000)')
    parser.add_argument('--committee-size-ratios', type=str, default='0,5,10,15,20,25,30,35,40,45,50',
                       help='committee scale sensitivity: malicious CA ratios, comma-separated (default: 0..50 step 5)')
    parser.add_argument('--committee-size-result-name', type=str, default=None,
                       help='committee scale sensitivity: result JSON filename (basename, default committee_size_sensitivity_results_scheduler_selector.json)')

    parser.add_argument('--ablation-ci', action='store_true',
                       help='run counterfactual ablation matrix experiment (four TS variants: T=taint, S=Scheduler)')
    parser.add_argument('--ablation-stage', type=str, default='all',
                       choices=['train', 'eval', 'all'],
                       help='experiment stage: train=training, eval=evaluate only, all=all (default: all)')
    parser.add_argument('--ablation-configs', type=str, default=None,
                       help='ablation configuration subset, comma-separated 2-bit TS (e.g. 00,11)')
    parser.add_argument('--ablation-seeds', type=str, default=None,
                       help='experiment seeds, comma-separated (e.g. 42,123,456)')
    parser.add_argument('--ablation-repeats', type=int, default=10,
                       help='repeat count (default: 10)')
    parser.add_argument('--ablation-taint-hierarchy', action='store_true',
                       help='run isolated Taint-Memory / Hierarchical Scheduler experiment, output to a new timestamped directory')
    parser.add_argument('--ablation-output-root', type=str, default=None,
                       help='isolated output root directory; must not exist or must be empty, default auto-generates a timestamped root')
    parser.add_argument('--ablation-attack-suite', type=str, default='TMA,OOA,ME,Mixed',
                       help='isolated attack scenarios, comma-separated (default: TMA,OOA,ME,Mixed)')
    parser.add_argument('--ablation-force-train', action='store_true',
                       help='train the no-taint Scheduler in the output directory; do not overwrite an existing non-empty directory')

    parser.add_argument('--attack_type', type=str, default='TMA',
                       choices=['ME', 'OSA', 'OOA', 'TMA'],
                       help='malicious attack type (default: TMA)')

    parser.add_argument('--malicious_selection', type=str, default='random',
                       choices=['reputation', 'random'],
                        help='malicious CA selection mode (default: random)')

    parser.add_argument('--ca_scale_startup', type=str, default='warm',
                       choices=['cold', 'warm'],
                        help='CA scale sensitivity startup mode (default: warm)')

    parser.add_argument('--scenario_seed_policy', type=str, default='fixed',
                       choices=['fixed', 'resample'],
                        help='scenario seed policy: fixed keeps each scale and malicious setup fixed, resample regenerates malicious scenarios (default: fixed)')

    parser.add_argument('--save_dir', type=str, default=None,
                       help='Result output directory(help text)')

    parser.add_argument('--advanced', action='store_true',
                       help='enabledhighhelp text')

    # Implementation note.
    if '--advanced' in sys.argv:
        parser.add_argument('--nas', type=int, default=10,
                           help='NA count (default: 10)')
        parser.add_argument('--time_points', type=int, default=150,
                           help='time-point count (default: 150)')
        parser.add_argument('--seed', type=int, default=42,
                           help='random seed (default: 42)')

    # Implementation note.
    parser.add_argument('--test_strategy', action='store_true',
                       help='runpolicyhelp text(deprecated,now default mode)')

    return parser.parse_args()


def run_ca_scale_sensitivity_dual_subprocesses(default_config: dict, args) -> int:
    # Model handling.
    main_py = Path(__file__).resolve()
    base = PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'ca_scale_sensitivity'
    dir_a = base / 'tm_models_full'
    dir_b = base / 'tm_models_normal_style'
    for d in (dir_a, dir_b):
        d.mkdir(parents=True, exist_ok=True)

    m_full = selector_policy_path(SELECTOR_FULL)
    m_norm = selector_policy_path(SELECTOR_NORMAL)
    for p in (m_full, m_norm):
        if not p.is_file():
            raise FileNotFoundError(f'missing weight file: {p}')

    gpu_a = str(getattr(args, 'ca_scale_dual_gpu_a', '0'))
    gpu_b = str(getattr(args, 'ca_scale_dual_gpu_b', '1'))
    ca_rep = str(int(default_config.get('ca_scale_repeats', 5)))

    def build_cmd(save_dir: Path, extra_tail: List[str]) -> List[str]:
        cmd: List[str] = [sys.executable, str(main_py)]
        if getattr(args, 'advanced', False):
            cmd += [
                '--advanced',
                '--nas', str(default_config['nas']),
                '--time_points', str(default_config['time_points']),
                '--seed', str(default_config['seed']),
            ]
        cmd += [
            '--ca-scale-sensitivity',
            '--save_dir', str(save_dir),
            '--ca-scale-strategy', 'tm',
            '--ca_scale_startup', str(default_config['ca_scale_startup']),
            '--malicious_selection', str(default_config['malicious_selection']),
            '--scenario_seed_policy', str(default_config['scenario_seed_policy']),
            '--attack_type', str(default_config['attack_type']),
            '--ca-scale-repeats', ca_rep,
        ]
        cmd.extend(extra_tail)
        return cmd

    log_a = open(dir_a / 'subprocess_run.log', 'w', encoding='utf-8')
    log_b = open(dir_b / 'subprocess_run.log', 'w', encoding='utf-8')
    try:
        env_a = os.environ.copy()
        env_a['CUDA_VISIBLE_DEVICES'] = gpu_a
        env_b = os.environ.copy()
        env_b['CUDA_VISIBLE_DEVICES'] = gpu_b

        cmd_a = build_cmd(dir_a, [
            '--ca-scale-model-path', str(m_full),
            '--ca-scale-result-name', 'ca_scale_sensitivity_results_models_full.json',
            '--ca-scale-profile', 'full_tm',
        ])
        cmd_b = build_cmd(dir_b, [
            '--ca-scale-model-path', str(m_norm),
            '--ca-scale-result-name', 'ca_scale_sensitivity_results_models_normal.json',
            '--ca-scale-profile', 'models_normal',
        ])

        print(f' starting in parallel CA scale sensitivitysubprocess A (full_tm, CUDA_VISIBLE_DEVICES={gpu_a})...')
        p1 = subprocess.Popen(cmd_a, env=env_a, stdout=log_a, stderr=subprocess.STDOUT)
        print(f' starting in parallel CA scale sensitivitysubprocess B (models_normal, CUDA_VISIBLE_DEVICES={gpu_b})...')
        p2 = subprocess.Popen(cmd_b, env=env_b, stdout=log_b, stderr=subprocess.STDOUT)
        r1 = int(p1.wait())
        r2 = int(p2.wait())
    finally:
        log_a.close()
        log_b.close()

    if r1 != 0 or r2 != 0:
        print(
            f' Subprocess exit codes: A={r1}, B={r2};logs at '
            f'{dir_a / "subprocess_run.log"} and {dir_b / "subprocess_run.log"}'
        )
        return 1
    print(' CA scale sensitivity dual experiment completed successfully.')
    return 0


def parse_int_csv(value: str, name: str) -> List[int]:
    """Parse comma-separated integers for experiment CLI options."""
    items: List[int] = []
    for raw in str(value or '').split(','):
        raw = raw.strip()
        if not raw:
            continue
        try:
            items.append(int(raw))
        except ValueError as exc:
            raise ValueError(f'{name} contains an invalid integer: {raw!r}') from exc
    if not items:
        raise ValueError(f'{name} requires at least one integer')
    return items


def run_compare_all_with_repeats(default_config: dict, compare_n_na: int, repeats: int) -> None:
    # Implementation note.
    repeats = int(repeats)

    print(" All-policy comparison")
    print(f"   NA count: {compare_n_na}")
    print(f"   time-point count: {default_config['time_points']}")
    print(f"   random seed: {default_config['seed']}")

    if repeats <= 1:
        print("   Repeat count: 1 (single scenario)")
        print()

        manager_single = ExperimentManager(
            config_name='STRATEGY_COMPARISON',
            save_dir=str(PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison')
        )

        manager_single.run_all_strategies_comparison(
            n_time_points=default_config['time_points'],
            n_na=compare_n_na,
            seed=default_config['seed'],
            malicious_selection_mode='random',
            attack_type=default_config['attack_type'],
            scenario_seed_policy=default_config['scenario_seed_policy']
        )

        print("\n All-policy comparison complete!")
        print(f" results saved to: {PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison'}/")
        return

    print(f"   Repeat count: {repeats} (CI)")
    print()

    manager_ci = ExperimentManager(
        config_name='STRATEGY_COMPARISON_CI',
        save_dir=str(PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'ci')
    )

    manager_ci.run_all_strategies_comparison_ci(
        n_time_points=default_config['time_points'],
        n_na=compare_n_na,
        seed=default_config['seed'],
        repeats=repeats,
        attack_type=default_config['attack_type'],
        scenario_seed_policy=default_config['scenario_seed_policy']
    )

    print("\n All-policy comparison repeated experiment complete!")
    print(f" results saved to: {PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'ci'}/")


def main():
    """
    Implementation note.
    """
    print(" NA Selection Policy Experiment")
    print("=" * 60)

    # Parameter handling.
    args = parse_arguments()

    # Parameter handling.
    config = GlobalConfig()
    default_config = {
        'nas': config.training.N_NA,
        'time_points': config.training.N_TIME_POINTS,
        'seed': config.training.RANDOM_SEED,
        'attack_type': getattr(args, 'attack_type', 'OSA'),
        'malicious_selection': getattr(args, 'malicious_selection', 'random'),
        'ca_scale_startup': getattr(args, 'ca_scale_startup', 'warm'),
        'scenario_seed_policy': getattr(args, 'scenario_seed_policy', 'fixed'),
        'ca_scale_repeats': int(getattr(args, 'ca_scale_repeats', 5)),
        'ca_scale_model_path': getattr(args, 'ca_scale_model_path', None),
        'ca_scale_result_name': getattr(args, 'ca_scale_result_name', None),
        'ca_scale_profile': getattr(args, 'ca_scale_profile', None),
        'ca_scale_model_tag': getattr(args, 'ca_scale_model_tag', None),
        'ca_scale_strategy': getattr(args, 'ca_scale_strategy', 'scheduler_selector'),
        'ca_scale_gpu': getattr(args, 'ca_scale_gpu', '1'),
        'committee_size_repeats': int(getattr(args, 'committee_size_repeats', 5)),
        'committee_size_scales': getattr(args, 'committee_size_scales', '400,1000,2500,5200,6000'),
        'committee_size_ratios': getattr(args, 'committee_size_ratios', '0,5,10,15,20,25,30,35,40,45,50'),
        'committee_size_result_name': getattr(args, 'committee_size_result_name', None),
        'attack_robustness_malicious_ratio': float(
            getattr(args, 'attack_robustness_malicious_ratio', 0.3)
        ),
        'attack_robustness_repeats': int(
            getattr(args, 'attack_robustness_repeats', 10)
        ),
    }

    # Implementation note.
    COMPARE_N_NA = 20

    # Parameter handling.
    if args.advanced:
        if hasattr(args, 'nas'):
            default_config['nas'] = args.nas
        if hasattr(args, 'time_points'):
            default_config['time_points'] = args.time_points
        if hasattr(args, 'seed'):
            default_config['seed'] = args.seed

    # Randomness and reproducibility settings.
    set_all_seeds(default_config['seed'])

    # Implementation note.
    if getattr(args, 'honest_condition_ci', False):
        honest_output = (
            Path(args.save_dir)
            if args.save_dir else
            PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'honest_condition_ci'
        )
        manager_honest = ExperimentManager(
            config_name='STRATEGY_COMPARISON_CI',
            save_dir=str(honest_output),
        )
        manager_honest.run_all_strategies_comparison_ci(
            n_time_points=default_config['time_points'],
            n_na=COMPARE_N_NA,
            seed=default_config['seed'],
            repeats=max(1, int(args.honest_condition_repeats)),
            attack_type=default_config['attack_type'],
            scenario_seed_policy=default_config['scenario_seed_policy'],
            experiment_mode='honest_condition_ci',
        )
        print("\n Normal-CA condition performance experiment complete!")
        print(f" results saved to: {honest_output}")
        return 0

    compare_repeats = None
    if getattr(args, 'compare_all_ci', False):
        compare_repeats = 10
    elif args.compare_all:
        compare_repeats = 10

    if compare_repeats is not None:
        try:
            run_compare_all_with_repeats(
                default_config=default_config,
                compare_n_na=COMPARE_N_NA,
                repeats=compare_repeats
            )
            return 0
        except KeyboardInterrupt:
            print("\n All-policy comparison experiment interrupted by user")
            return 1

    if getattr(args, 'attack_robustness', False):
        print(" Attack-type robustness experiment")
        print(f"   NA count: {COMPARE_N_NA}")
        print(f"   time-point count: {default_config['time_points']}")
        print(f"   random seed: {default_config['seed']}")
        print(f"   repeat count: {default_config['attack_robustness_repeats']}")
        print(f"   malicious CA ratio: {default_config['attack_robustness_malicious_ratio']:.1%}")
        print(f"   scenario seed policy: {default_config['scenario_seed_policy']}")
        print()

        try:
            manager = ExperimentManager(
                config_name='ATTACK_TYPE_ROBUSTNESS',
                save_dir=str(PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'attack_robustness')
            )
            manager.run_attack_type_robustness(
                n_time_points=default_config['time_points'],
                n_na=COMPARE_N_NA,
                seed=default_config['seed'],
                repeats=default_config['attack_robustness_repeats'],
                malicious_ratio=default_config['attack_robustness_malicious_ratio'],
                malicious_selection_mode='random',
                scenario_seed_policy=default_config['scenario_seed_policy'],
            )
            print("\n Attack-type robustness experiment complete!")
            print(" Tip: run plot_results.py --attack-robustness for plots")
            return 0
        except KeyboardInterrupt:
            print("\n Attack-type robustness experiment interrupted by user")
            return 1
        except Exception as e:
            print(f"\n Attack-type robustness experiment failed: {e}")
            traceback.print_exc()
            return 1

    if getattr(args, 'ca_scale_sensitivity_dual', False):
        if getattr(args, 'ca_scale_sensitivity', False):
            print(' Tip: use --ca-scale-sensitivity with --ca-scale-sensitivity-dual for dual-model mode.')
        try:
            return int(run_ca_scale_sensitivity_dual_subprocesses(default_config, args))
        except KeyboardInterrupt:
            print('\n CA scale sensitivity dual experiment interrupted by user')
            return 1
        except Exception as e:
            print(f'\n CA scale sensitivity dual experiment failed: {e}')
            traceback.print_exc()
            return 1

    if getattr(args, 'committee_size_sensitivity', False):
        warmup_first_round = default_config['ca_scale_startup'] == 'warm'
        startup_label = "warm start(warm-up first round)" if warmup_first_round else "cold start"
        malicious_label = "random" if default_config['malicious_selection'] == 'random' else "reputation"
        try:
            committee_scales = parse_int_csv(default_config['committee_size_scales'], 'committee-size-scales')
            committee_ratios = parse_int_csv(default_config['committee_size_ratios'], 'committee-size-ratios')
        except ValueError as exc:
            print(f"\n Committee scale sensitivity configuration error: {exc}")
            return 1
        committee_k_map = {
            int(scale): ExperimentManager.committee_base_k_for_scale(int(scale))
            for scale in committee_scales
        }

        print(f" Committee scale sensitivity experiment (SP-HMARL, node-level mixed attack, {startup_label})")
        print(f"   CA scale list: {', '.join(str(x) for x in committee_scales)}")
        print(
            "   text: k(n)=min(60,max(5,ceil(0.01n))) "
            f"=> {committee_k_map}"
        )
        print(f"   malicious CA ratios: {', '.join(str(x) for x in committee_ratios)}")
        print(f"   (scale, malicious ratio) repeat count: {default_config['committee_size_repeats']}")
        print(f"   attack type (mixed mode): {default_config['attack_type']}")
        print(f"   time-point count: {default_config['time_points']}")
        print(f"   random seed: {default_config['seed']}")
        print(f"   scenario seed policy: {default_config['scenario_seed_policy']}")
        print(f"   GPU: {default_config.get('ca_scale_gpu', '1')}")
        print(f"   startup mode: {startup_label}")
        print(f"   malicious CA selection: {malicious_label}")
        print()

        try:
            committee_save = (
                getattr(args, 'save_dir', None)
                or str(PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'committee_size_sensitivity')
            )
            manager = ExperimentManager(
                config_name='COMMITTEE_SIZE_SENSITIVITY',
                save_dir=committee_save,
            )
            manager.run_committee_size_sensitivity(
                n_time_points=default_config['time_points'],
                scales=committee_scales,
                seed=default_config['seed'],
                malicious_selection_mode=default_config['malicious_selection'],
                warmup_first_round=warmup_first_round,
                scenario_seed_policy=default_config['scenario_seed_policy'],
                repeats=max(1, int(default_config['committee_size_repeats'])),
                attack_type=default_config['attack_type'],
                mixed_attack_enabled=True,
                result_basename=default_config.get('committee_size_result_name'),
                ca_scale_gpu=default_config.get('ca_scale_gpu', '1'),
                malicious_ratios=committee_ratios,
            )
            print(f"\n Committee scale sensitivity experiment complete!")
            print(f" results saved to: {committee_save}")
            return 0
        except KeyboardInterrupt:
            print("\n Committee scale sensitivity experiment interrupted by user")
            return 1
        except Exception as e:
            print(f"\n Committee scale sensitivity experiment failed: {e}")
            traceback.print_exc()
            return 1

    if getattr(args, 'ca_scale_sensitivity', False):
        warmup_first_round = default_config['ca_scale_startup'] == 'warm'
        startup_label = "warm start(warm-up first round)" if warmup_first_round else "cold start"
        malicious_label = "random" if default_config['malicious_selection'] == 'random' else "reputation"
        ca_repeats = int(default_config.get('ca_scale_repeats', 5))
        ca_strategy = str(default_config.get('ca_scale_strategy', 'scheduler_selector') or 'scheduler_selector')
        ca_strategy_display = STRATEGY_DISPLAY_NAMES.get(ca_strategy, ca_strategy)

        print(f" CA scale sensitivity experiment ({ca_strategy_display}, node-level mixed attack, {startup_label})")
        print(f"   CA scale list: 400, 1000, 2500, 5200, 6000")
        print(f"   (scale, malicious count) repeat count: {ca_repeats}")
        print(f"   policy: {ca_strategy_display} ({ca_strategy})")
        print(f"   attack type (mixed mode): {default_config['attack_type']}")
        print(f"   time-point count: {default_config['time_points']}")
        print(f"   random seed: {default_config['seed']}")
        print(f"   scenario seed policy: {default_config['scenario_seed_policy']}")
        print(f"   GPU: {default_config.get('ca_scale_gpu', '1')}")
        print("   startup mode: cold start / warm start (warm-up first round)")
        print("   malicious CA selection: random / reputation")
        print(f"   startup mode: {startup_label}")
        print(f"   malicious CA selection: {malicious_label}")
        print()

        try:
            ca_save = (
                getattr(args, 'save_dir', None)
                or str(PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'ca_scale_sensitivity')
            )
            manager = ExperimentManager(
                config_name='CA_SCALE_SENSITIVITY',
                save_dir=ca_save,
            )

            manager.run_ca_scale_sensitivity(
                n_time_points=default_config['time_points'],
                scales=[400, 1000, 2500, 5200, 6000],
                seed=default_config['seed'],
                malicious_selection_mode=default_config['malicious_selection'],
                warmup_first_round=warmup_first_round,
                scenario_seed_policy=default_config['scenario_seed_policy'],
                repeats=ca_repeats,
                attack_type=default_config['attack_type'],
                mixed_attack_enabled=True,
                tm_model_path=default_config.get('ca_scale_model_path'),
                result_basename=default_config.get('ca_scale_result_name'),
                model_tag=default_config.get('ca_scale_model_tag'),
                ca_scale_profile=default_config.get('ca_scale_profile'),
                ca_scale_strategy=ca_strategy,
                ca_scale_gpu=default_config.get('ca_scale_gpu', '1'),
            )

            print(f"\n CA scale sensitivity experiment complete!")
            print(" Tip: run plot_results.py --ca-scale-sensitivity for plots")
            return 0

        except KeyboardInterrupt:
            print("\n CA scale sensitivity experiment interrupted by user")
            return 1
        except Exception as e:
            print(f"\n CA scale sensitivity experiment failed: {e}")
            traceback.print_exc()
            return 1

    # Implementation note.
    if getattr(args, 'ablation_taint_hierarchy', False):
        try:
            ablation_configs = None
            if getattr(args, 'ablation_configs', None):
                ablation_configs = [s.strip() for s in args.ablation_configs.split(',') if s.strip()]
            ablation_seeds = None
            if getattr(args, 'ablation_seeds', None):
                ablation_seeds = [int(s.strip()) for s in args.ablation_seeds.split(',') if s.strip()]

            manager = ExperimentManager(
                config_name='TAINT_HIERARCHY_ABLATION',
                save_dir=str(TAINT_HIERARCHY_ABLATION_BASE)
            )
            output_root = manager.run_taint_hierarchy_ablation(
                config_list=ablation_configs,
                seeds=ablation_seeds,
                repeats=getattr(args, 'ablation_repeats', 10),
                output_root=getattr(args, 'ablation_output_root', None),
                attack_suite=getattr(args, 'ablation_attack_suite', 'TMA,OOA,ME,Mixed'),
                force_train=getattr(args, 'ablation_force_train', False),
                n_na=COMPARE_N_NA,
            )
            print(f"\n Isolated ablation experiment complete: {output_root}")
            return 0
        except KeyboardInterrupt:
            print("\n Isolated ablation experiment interrupted by user")
            return 1
        except Exception as e:
            print(f"\n Isolated ablation experiment failed: {e}")
            traceback.print_exc()
            return 1

    # Implementation note.
    if getattr(args, 'ablation_ci', False):
        try:
            ablation_configs = None
            if getattr(args, 'ablation_configs', None):
                ablation_configs = [s.strip() for s in args.ablation_configs.split(',') if s.strip()]
            ablation_seeds = None
            if getattr(args, 'ablation_seeds', None):
                ablation_seeds = [int(s.strip()) for s in args.ablation_seeds.split(',') if s.strip()]

            manager = ExperimentManager(
                config_name='COUNTERFACTUAL_ABLATION',
                save_dir=str(PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'ablation_ci')
            )
            manager.run_counterfactual_ablation_ci(
                stage=getattr(args, 'ablation_stage', 'all'),
                config_list=ablation_configs,
                seeds=ablation_seeds,
                repeats=getattr(args, 'ablation_repeats', 10),
                n_na=COMPARE_N_NA,
            )
            return 0
        except KeyboardInterrupt:
            print("\n Experiment interrupted by user")
            return 1
        except Exception as e:
            print(f"\n Experiment failed: {e}")
            traceback.print_exc()
            return 1

    # Implementation note.
    if getattr(args, 'compare_drl_cold_warm', False):
        print(" DRL-DPKI cold/warm start comparison")
        print(f"   NA count: {default_config['nas']}")
        print(f"   time-point count: {default_config['time_points']}")
        print(f"   random seed: {default_config['seed']}")
        print(f"   scenario seed policy: {default_config['scenario_seed_policy']}")
        print()

        try:
            manager = ExperimentManager(
                config_name='DRL_COLD_WARM',
                save_dir=str(PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison')
            )

            manager.run_drl_cold_warm_comparison(
                n_time_points=default_config['time_points'],
                n_na=default_config['nas'],
                seed=default_config['seed'],
                malicious_selection_mode=default_config['malicious_selection'],
                scenario_seed_policy=default_config['scenario_seed_policy']
            )

            print(f"\n DRL cold/warm start comparison complete!")
            print(f" results saved to: {PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison'}/")
            return 0

        except KeyboardInterrupt:
            print("\n DRL cold/warm comparison interrupted by user")
            return 1
        except Exception as e:
            print(f"\n DRL cold/warm comparison failed: {e}")
            traceback.print_exc()
            return 1

    # Implementation note.
    if args.strategy:
        # Implementation note.
        test_mode = 'single'
        selected_strategy = args.strategy
        print(f" Selected policy: {selected_strategy}")
    else:
        # Selection logic.
        if sys.stdin.isatty():
            test_mode = interactive_mode_selection()
            if test_mode is None:
                return 0

            if test_mode == 'compare':
                # Implementation note.
                try:
                    repeats_choice = interactive_compare_repeats_selection()
                    if repeats_choice is None:
                        return 0

                    run_compare_all_with_repeats(
                        default_config=default_config,
                        compare_n_na=COMPARE_N_NA,
                        repeats=repeats_choice
                    )

                    return 0

                except KeyboardInterrupt:
                    print("\n All-policy comparison experiment interrupted by user")
                    return 1

                except Exception as e:
                    print(f"\n All-policy comparison failed: {e}")
                    traceback.print_exc()
                    return 1
            elif test_mode == 'ca_scale_sensitivity':
                try:
                    ca_mode = interactive_ca_scale_run_mode()
                    if ca_mode is None:
                        return 0
                    if ca_mode == 'dual':
                        try:
                            rc = int(run_ca_scale_sensitivity_dual_subprocesses(default_config, args))
                        except KeyboardInterrupt:
                            print("\n CA scale sensitivity (dual-model parallel) interrupted by user")
                            return 1
                        if rc == 0:
                            print(
                                "\n Dual-model outputs are available in "
                                "tm_models_full/ and tm_models_normal_style/ as JSON files and subprocess_run.log"
                            )
                        return rc

                    warmup_first_round = default_config['ca_scale_startup'] == 'warm'
                    ca_repeats = int(default_config.get('ca_scale_repeats', 5))
                    ca_strategy = interactive_ca_scale_strategy_selection(
                        default_config.get('ca_scale_strategy', 'scheduler_selector')
                    )
                    if ca_strategy is None:
                        return 0
                    ca_save = (
                        getattr(args, 'save_dir', None)
                        or str(PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'ca_scale_sensitivity')
                    )
                    manager = ExperimentManager(
                        config_name='CA_SCALE_SENSITIVITY',
                        save_dir=ca_save,
                    )

                    manager.run_ca_scale_sensitivity(
                        n_time_points=default_config['time_points'],
                        scales=[400, 1000, 2500, 5200, 6000],
                        seed=default_config['seed'],
                        malicious_selection_mode=default_config['malicious_selection'],
                        warmup_first_round=warmup_first_round,
                        scenario_seed_policy=default_config['scenario_seed_policy'],
                        repeats=ca_repeats,
                        attack_type=default_config['attack_type'],
                        mixed_attack_enabled=True,
                        tm_model_path=default_config.get('ca_scale_model_path'),
                        result_basename=default_config.get('ca_scale_result_name'),
                        model_tag=default_config.get('ca_scale_model_tag'),
                        ca_scale_profile=default_config.get('ca_scale_profile'),
                        ca_scale_strategy=ca_strategy,
                        ca_scale_gpu=default_config.get('ca_scale_gpu', '1'),
                    )

                    print(f"\n CA scale sensitivity experiment complete!")
                    print(" Tip: run plot_results.py --ca-scale-sensitivity for plots")
                    return 0

                except Exception as e:
                    print(f"\n CA scale sensitivity experiment failed: {e}")
                    traceback.print_exc()
                    return 1
            elif test_mode == 'committee_size_sensitivity':
                warmup_first_round = default_config['ca_scale_startup'] == 'warm'
                startup_label = "warm start(warm-up first round)" if warmup_first_round else "cold start"
                malicious_label = "random" if default_config['malicious_selection'] == 'random' else "reputation"
                try:
                    committee_scales = parse_int_csv(default_config['committee_size_scales'], 'committee-size-scales')
                    committee_ratios = parse_int_csv(default_config['committee_size_ratios'], 'committee-size-ratios')
                except ValueError as exc:
                    print(f"\n Committee scale sensitivity configuration error: {exc}")
                    return 1

                committee_k_map = {
                    int(scale): ExperimentManager.committee_base_k_for_scale(int(scale))
                    for scale in committee_scales
                }

                print(f"\n Committee scale sensitivity experiment (SP-HMARL, node-level mixed attack, {startup_label})")
                print(f"   CA scale list: {', '.join(str(x) for x in committee_scales)}")
                print(
                    "   text: k(n)=min(60,max(5,ceil(0.01n))) "
                    f"=> {committee_k_map}"
                )
                print(f"   malicious CA ratios: {', '.join(str(x) for x in committee_ratios)}")
                print(f"   (scale, malicious ratio) repeat count: {default_config['committee_size_repeats']}")
                print(f"   attack type (mixed mode): {default_config['attack_type']}")
                print(f"   time-point count: {default_config['time_points']}")
                print(f"   random seed: {default_config['seed']}")
                print(f"   scenario seed policy: {default_config['scenario_seed_policy']}")
                print(f"   GPU: {default_config.get('ca_scale_gpu', '1')}")
                print(f"   startup mode: {startup_label}")
                print(f"   malicious CA selection: {malicious_label}")
                print()

                try:
                    committee_save = (
                        getattr(args, 'save_dir', None)
                        or str(PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'committee_size_sensitivity')
                    )
                    manager = ExperimentManager(
                        config_name='COMMITTEE_SIZE_SENSITIVITY',
                        save_dir=committee_save,
                    )
                    manager.run_committee_size_sensitivity(
                        n_time_points=default_config['time_points'],
                        scales=committee_scales,
                        seed=default_config['seed'],
                        malicious_selection_mode=default_config['malicious_selection'],
                        warmup_first_round=warmup_first_round,
                        scenario_seed_policy=default_config['scenario_seed_policy'],
                        repeats=max(1, int(default_config['committee_size_repeats'])),
                        attack_type=default_config['attack_type'],
                        mixed_attack_enabled=True,
                        result_basename=default_config.get('committee_size_result_name'),
                        ca_scale_gpu=default_config.get('ca_scale_gpu', '1'),
                        malicious_ratios=committee_ratios,
                    )
                    print(f"\n Committee scale sensitivity experiment complete!")
                    print(f" results saved to: {committee_save}")
                    return 0
                except KeyboardInterrupt:
                    print("\n Committee scale sensitivity experiment interrupted by user")
                    return 1
                except Exception as e:
                    print(f"\n Committee scale sensitivity experiment failed: {e}")
                    traceback.print_exc()
                    return 1
            elif test_mode == 'compare_drl_cold_warm':
                # Implementation note.
                try:
                    manager = ExperimentManager(
                        config_name='DRL_COLD_WARM',
                        save_dir=str(PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison')
                    )

                    manager.run_drl_cold_warm_comparison(
                        n_time_points=default_config['time_points'],
                        n_na=default_config['nas'],
                        seed=default_config['seed'],
                        malicious_selection_mode=default_config['malicious_selection'],
                        scenario_seed_policy=default_config['scenario_seed_policy']
                    )

                    print(f"\n DRL cold/warm start comparison complete!")
                    print(f" results saved to: {PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison'}/")
                    return 0

                except Exception as e:
                    print(f"\n DRL cold/warm comparison failed: {e}")
                    traceback.print_exc()
                    return 1

            elif test_mode == 'drl_slidewindow_ablation':
                try:
                    manager = ExperimentManager(
                        config_name='DRL_SLIDEWINDOW_ABLATION',
                        save_dir=str(PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'slidewindow_ablation')
                    )

                    manager.run_drl_slidewindow_ablation_comparison(
                        n_time_points=default_config['time_points'],
                        n_na=COMPARE_N_NA,
                        seed=default_config['seed'],
                        malicious_selection_mode='random',
                        scenario_seed_policy=default_config['scenario_seed_policy']
                    )

                    print(f"\n Time sliding-window ablation comparison complete!")
                    print(f" results saved to: {PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'slidewindow_ablation'}/")
                    return 0

                except Exception as e:
                    print(f"\n Time sliding-window ablation comparison failed: {e}")
                    traceback.print_exc()
                    return 1

            elif test_mode == 'counterfactual_ablation':
                try:
                    manager = ExperimentManager(
                        config_name='COUNTERFACTUAL_ABLATION',
                        save_dir=str(PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'ablation_ci')
                    )
                    manager.run_counterfactual_ablation_ci(
                        stage='all',
                        n_na=COMPARE_N_NA,
                    )
                    print(f"\n Counterfactual ablation matrix experiment complete!")
                    print(" Tip: run plot_results.py --ablation for plots")
                    return 0
                except KeyboardInterrupt:
                    print("\n Experiment interrupted by user")
                    return 1
                except Exception as e:
                    print(f"\n Experiment failed: {e}")
                    traceback.print_exc()
                    return 1

            elif test_mode == 'attack_robustness':
                try:
                    manager = ExperimentManager(
                        config_name='ATTACK_TYPE_ROBUSTNESS',
                        save_dir=str(PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'attack_robustness')
                    )
                    manager.run_attack_type_robustness(
                        n_time_points=default_config['time_points'],
                        n_na=COMPARE_N_NA,
                        seed=default_config['seed'],
                        repeats=default_config['attack_robustness_repeats'],
                        malicious_ratio=default_config['attack_robustness_malicious_ratio'],
                        malicious_selection_mode='random',
                        scenario_seed_policy=default_config['scenario_seed_policy'],
                    )
                    print("\n Attack-type robustness experiment complete!")
                    print(" Tip: run plot_results.py --attack-robustness for plots")
                    return 0
                except KeyboardInterrupt:
                    print("\n Attack-type robustness experiment interrupted by user")
                    return 1
                except Exception as e:
                    print(f"\n Attack-type robustness experiment failed: {e}")
                    traceback.print_exc()
                    return 1

            else:  # test_mode == 'single'
                # Selection logic.
                selected_strategy = interactive_strategy_selection()
                if selected_strategy is None:
                    return 0
        else:
            # Implementation note.
            # Randomness and reproducibility settings.
            print(" Non-interactive mode requires selecting an experiment.")
            print(" Run an experiment with one of these commands:")
            print("   python baseline_methods/main.py --strategy ddqn")
            print("   python baseline_methods/main.py --compare-all")
            print("   python baseline_methods/main.py --ca-scale-sensitivity")
            print("   python baseline_methods/main.py --committee-size-sensitivity")
            print("   python baseline_methods/main.py --attack-robustness")
            print("   python baseline_methods/main.py --ablation-ci")
            print(" Use --nas/--time_points with --advanced for custom settings.")
            return 2

    # Implementation note.
    print(f" Starting single-policy test...")
    print(f"   policy: {selected_strategy}")
    print(f"   NA count: {default_config['nas']}")
    print(f"   time-point count: {default_config['time_points']}")
    print(f"   attack type: {default_config['attack_type']}")
    print(f"   random seed: {default_config['seed']}")
    print()

    try:
        # Implementation note.
        manager = ExperimentManager(
            config_name='STANDARD',
            save_dir=args.save_dir
        )

        # Implementation note.
        history, reputation_change = manager.run_strategy_test(
            strategy_name=selected_strategy,
            n_time_points=default_config['time_points'],
            n_na=default_config['nas']
        )

        print(f"\n Policy test complete!")
        print(f" Reputation change: {reputation_change:+.2f}")
        print(f" results saved to: {manager.save_dir}")

        return 0

    except KeyboardInterrupt:
        print("\n Policy test interrupted by user")
        return 1
    except Exception as e:
        print(f"\n Policy test failed: {e}")
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
