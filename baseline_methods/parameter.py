#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parameter handling.
Parameter handling.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


# ============================================================================
# Training-loop detail.
# ============================================================================

@dataclass
class TrainingConfig:
    # Training-loop detail.
    # Training-loop detail.
    N_EPISODES: int = 50  # Training-loop detail.
    N_TIME_POINTS: int = 200  # Implementation note.
    N_NA: int = 20  # Implementation note.
    SELECTED_NA_COUNT: int = 5  # Selection logic.
    EXECUTION_CYCLES: int = 50  # Implementation note.

    # Randomness and reproducibility settings.
    RANDOM_SEED: int = 42  # Randomness and reproducibility settings.


# ============================================================================
# State handling.
# ============================================================================

@dataclass
class NAStateConfig:
    # State handling.
    # Reputation update.
    REPUTATION_MIN: float = 3300.0  # Reputation update.
    REPUTATION_MAX: float = 10000.0  # Reputation update.
    REPUTATION_THRESHOLD: float = 6600.0  # Reputation update.

    # Success-rate handling.
    SUCCESS_RATE_MIN: float = 0.0  # Success-rate handling.
    SUCCESS_RATE_MAX: float = 1.0  # Success-rate handling.
    UNIFORM_SUCCESS_RATE: float = 0.85  # Success-rate handling.

    # Delay-related calculation.
    DELAY_LEVEL_MIN: float = 0.0  # Delay-related calculation.
    DELAY_LEVEL_MAX: float = 1.0  # Delay-related calculation.
    DELAY_LEVEL_RANGE: Tuple[float, float] = (0.05, 0.3)  # Delay-related calculation.

    # Load-balancing hunger update.
    HUNGER_MIN: float = 0.0  # Load-balancing hunger update.
    HUNGER_MAX: float = 1.0  # Load-balancing hunger update.
    HUNGER_INITIAL_RANGE: Tuple[float, float] = (0.0, 0.5)  # Load-balancing hunger update.

    # Malicious-node handling.
    MALICIOUS_ATTACK_ENABLED: bool = True  # Malicious-node handling.
    MALICIOUS_ATTACK_TYPE: str = 'TMA'  # Malicious-node handling.
    MALICIOUS_ATTACK_INDICES: List[int] = None  # Malicious-node handling.
    MALICIOUS_RATIO: float = 0.3  # Malicious-node handling.


# ============================================================================
# Implementation note.
# ============================================================================

@dataclass
class EnvironmentConfig:
    # Parameter handling.
    # Parameter handling.
    MAX_STEPS: int = 200  # Implementation note.
    TRANSACTIONS_PER_STEP: int = 1  # Implementation note.
    WINDOW_SIZE: int = 50  # Sliding-window update.

    # Implementation note.
    NA_INIT_MODE: str = 'two_groups'  # Randomness and reproducibility settings.

    # Load-balancing hunger update.
    HUNGER_GROWTH_SCALE: float = 10.0  # Load-balancing hunger update.
    HUNGER_GROWTH_LOG_BASE: float = 11.0  # Implementation note.


# ============================================================================
# Implementation note.
# ============================================================================

@dataclass
class ReputationConfig:
    # Parameter handling.
    # Parameter handling.
    SUCCESS_REWARD_MULTIPLIER: float = 20.0  # Success-rate handling.
    FAILURE_PENALTY_MULTIPLIER: float = 100.0  # Implementation note.

    # Implementation note.
    LOW_REP_WEIGHTS: Tuple[float, float, float] = (0.4, 0.4, 0.2)  # Load-balancing hunger update.
    HIGH_REP_WEIGHTS: Tuple[float, float, float] = (0.4, 0.2, 0.4)  # Load-balancing hunger update.


# ============================================================================
# Sliding-window update.
# ============================================================================

@dataclass
class WindowConfig:
    # Sliding-window update.
    # Sliding-window update.
    WINDOW_SIZE: int = 50  # Sliding-window update.
    PACK_INTERVAL: int = 5  # Implementation note.
    MIN_TRANSACTIONS: int = 10  # Implementation note.

    # Implementation note.
    USE_LINEAR_WEIGHTS: bool = True  # Implementation note.
    WEIGHT_DECAY: float = 0.9  # Implementation note.


# ============================================================================
# Implementation note.
# ============================================================================

@dataclass
class StrategyConfig:
    # Parameter handling.
    # Selection logic.
    HIGH_REPUTATION_COUNT: int = 3  # Selection logic.
    LOW_REPUTATION_COUNT: int = 2  # Selection logic.

    # Parameter handling.
    BALANCE_WEIGHT: float = 0.5  # Implementation note.

    # Parameter handling.
    REPUTATION_WEIGHT: float = 0.3  # Implementation note.
    SUCCESS_RATE_WEIGHT: float = 0.3  # Success-rate handling.
    HUNGER_WEIGHT: float = 0.2  # Load-balancing hunger update.
    LATENCY_WEIGHT: float = 0.2  # Delay-related calculation.


# ============================================================================
# Visualization handling.
# ============================================================================

@dataclass
class VisualizationConfig:
    # Visualization handling.
    # Visualization handling.
    FONT_SIZE: int = 10  # Font configuration.
    FIGURE_SIZE: Tuple[int, int] = (16, 12)  # Visualization handling.
    LINE_ALPHA: float = 0.8  # Implementation note.
    LINE_WIDTH: float = 1.5  # Implementation note.


# ============================================================================
# Implementation note.
# ============================================================================

class GlobalConfig:
    """
    Implementation note.
    Parameter handling.
    """

    def __init__(self):
        # Implementation note.
        self.training = TrainingConfig()
        self.na_state = NAStateConfig()
        self.environment = EnvironmentConfig()
        self.reputation = ReputationConfig()
        self.window = WindowConfig()
        self.strategy = StrategyConfig()
        self.visualization = VisualizationConfig()

        # Malicious-node handling.
        if self.na_state.MALICIOUS_ATTACK_INDICES is None:
            # Malicious-node handling.
            self.na_state.MALICIOUS_ATTACK_INDICES = []

    def to_dict(self) -> Dict:
        # Implementation note.
        return {
            'training': self.training.__dict__,
            'na_state': self.na_state.__dict__,
            'environment': self.environment.__dict__,
            'reputation': self.reputation.__dict__,
            'window': self.window.__dict__,
            'strategy': self.strategy.__dict__
        }

    def print_config(self):
        # Implementation note.
        print(" Current configuration parameters:")
        print("=" * 50)

        configs = [
            ("Training parameters", self.training),
            ("NA state", self.na_state),
            ("Environment configuration", self.environment),
            ("Reputation system", self.reputation),
            ("Time window", self.window),
            ("Strategy configuration", self.strategy)
        ]

        for name, config in configs:
            print(f"\n{name}:")
            for key, value in config.__dict__.items():
                print(f"  {key}: {value}")

    def get_environment_params(self) -> Dict:
        # Parameter handling.
        return {
            'n_na': self.training.N_NA,
            'max_steps': self.environment.MAX_STEPS,
            'selected_na_count': self.training.SELECTED_NA_COUNT,
            'transactions_per_step': self.environment.TRANSACTIONS_PER_STEP,
            'window_size': self.environment.WINDOW_SIZE,
            'reputation_min': self.na_state.REPUTATION_MIN,
            'reputation_max': self.na_state.REPUTATION_MAX,
            'reputation_threshold': self.na_state.REPUTATION_THRESHOLD,
            'na_init_mode': self.environment.NA_INIT_MODE,
            'uniform_success_rate': self.na_state.UNIFORM_SUCCESS_RATE,
            'delay_level_range': self.na_state.DELAY_LEVEL_RANGE,
            'malicious_attack_enabled': self.na_state.MALICIOUS_ATTACK_ENABLED,
            'malicious_attack_type': self.na_state.MALICIOUS_ATTACK_TYPE,
            'malicious_attack_indices': self.na_state.MALICIOUS_ATTACK_INDICES,
            'hunger_growth_scale': self.environment.HUNGER_GROWTH_SCALE,
            'hunger_growth_log_base': self.environment.HUNGER_GROWTH_LOG_BASE
        }

    def get_strategy_params(self) -> Dict:
        # Parameter handling.
        return {
            'high_reputation_count': self.strategy.HIGH_REPUTATION_COUNT,
            'low_reputation_count': self.strategy.LOW_REPUTATION_COUNT,
            'balance_weight': self.strategy.BALANCE_WEIGHT,
            'reputation_weight': self.strategy.REPUTATION_WEIGHT,
            'success_rate_weight': self.strategy.SUCCESS_RATE_WEIGHT,
            'hunger_weight': self.strategy.HUNGER_WEIGHT,
            'latency_weight': self.strategy.LATENCY_WEIGHT
        }

    def get_test_params(self) -> Dict:
        # Parameter handling.
        return {
            'n_time_points': self.training.N_TIME_POINTS,
            'n_na': self.training.N_NA,
            'selected_na_count': self.training.SELECTED_NA_COUNT,
            'execution_cycles': self.training.EXECUTION_CYCLES,
            'random_seed': self.training.RANDOM_SEED
        }


# ============================================================================
# Implementation note.
# ============================================================================

def get_standard_config() -> GlobalConfig:
    # Implementation note.
    return GlobalConfig()


def get_high_malicious_config() -> GlobalConfig:
    # Malicious-node handling.
    config = GlobalConfig()
    # Malicious-node handling.
    config.na_state.OSA_ATTACK_INDICES = [5, 6, 7, 8]
    return config


def get_fast_adaptation_config() -> GlobalConfig:
    # Implementation note.
    config = GlobalConfig()
    # Sliding-window update.
    config.window.WINDOW_SIZE = 20
    config.environment.WINDOW_SIZE = 20
    return config


# Implementation note.
CONFIG_SCENARIOS = {
    'STANDARD': get_standard_config,
    'HIGH_MALICIOUS': get_high_malicious_config,
    'FAST_ADAPTATION': get_fast_adaptation_config
}


def get_config(scenario: str = 'STANDARD') -> GlobalConfig:
    """
    Implementation note.

    Args:
        Implementation note.

    Returns:
        Implementation note.
    """
    if scenario in CONFIG_SCENARIOS:
        return CONFIG_SCENARIOS[scenario]()
    else:
        print(f"Warning: Unknown configuration scenario: {scenario},using standard configuration")
        return get_standard_config()


if __name__ == '__main__':
    # Implementation note.
    config = GlobalConfig()
    config.print_config()
