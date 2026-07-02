"""Centralized checkpoint paths for selector and scheduler models."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_ROOT = PROJECT_ROOT / "models"

SELECTOR_FULL = MODELS_ROOT / "selector_full"
SELECTOR_NORMAL = MODELS_ROOT / "selector_normal"
SELECTOR_ABLATION_NO_SLIDEWINDOW = MODELS_ROOT / "selector_ablation_no_slidewindow"
SELECTOR_ABLATION_NO_HUNGER = MODELS_ROOT / "selector_ablation_no_hunger"
SELECTOR_BASELINE_BALANCE = MODELS_ROOT / "selector_baseline_balance"

SCHEDULER_FULL = MODELS_ROOT / "scheduler_full"
SCHEDULER_ABLATION = MODELS_ROOT / "scheduler_ablation"

SELECTOR_POLICY_FILENAME = "policy_net_state_dict.pth"
SELECTOR_INFO_FILENAME = "model_info.pth"
SCHEDULER_POLICY_FILENAME = "scheduler_policy_net_state_dict.pth"
SCHEDULER_INFO_FILENAME = "scheduler_model_info.json"


def selector_policy_path(variant_dir: Path) -> Path:
    return variant_dir / SELECTOR_POLICY_FILENAME


def selector_info_path(variant_dir: Path) -> Path:
    return variant_dir / SELECTOR_INFO_FILENAME


def scheduler_policy_path(scheduler_dir: Path) -> Path:
    return scheduler_dir / SCHEDULER_POLICY_FILENAME


def scheduler_info_path(scheduler_dir: Path) -> Path:
    return scheduler_dir / SCHEDULER_INFO_FILENAME


SELECTOR_ALIASES: dict[str, Path] = {
    "models": SELECTOR_FULL,
    "selector_full": SELECTOR_FULL,
    "full": SELECTOR_FULL,
    "models_normal": SELECTOR_NORMAL,
    "selector_normal": SELECTOR_NORMAL,
    "normal": SELECTOR_NORMAL,
    "models_ablation_no_slidewindow": SELECTOR_ABLATION_NO_SLIDEWINDOW,
    "selector_ablation_no_slidewindow": SELECTOR_ABLATION_NO_SLIDEWINDOW,
    "models_ablation_no_hunger": SELECTOR_ABLATION_NO_HUNGER,
    "selector_ablation_no_hunger": SELECTOR_ABLATION_NO_HUNGER,
    "models_baseline_balance": SELECTOR_BASELINE_BALANCE,
    "selector_baseline_balance": SELECTOR_BASELINE_BALANCE,
}

SCHEDULER_ALIASES: dict[str, Path] = {
    "models_scheduler": SCHEDULER_FULL,
    "scheduler_full": SCHEDULER_FULL,
    "models_scheduler copy": SCHEDULER_ABLATION,
    "scheduler_ablation": SCHEDULER_ABLATION,
}


def resolve_selector_dir(name: str) -> Path:
    key = name.strip()
    if not key:
        return SELECTOR_FULL
    resolved = SELECTOR_ALIASES.get(key)
    if resolved is None:
        candidate = MODELS_ROOT / key
        if candidate.is_dir():
            return candidate
        raise ValueError(
            f"Unknown selector model directory: {name!r}. "
            f"Expected one of: {', '.join(sorted(SELECTOR_ALIASES))}"
        )
    return resolved


def resolve_scheduler_dir(name: str) -> Path:
    key = name.strip()
    if not key:
        return SCHEDULER_FULL
    resolved = SCHEDULER_ALIASES.get(key)
    if resolved is None:
        candidate = MODELS_ROOT / key
        if candidate.is_dir():
            return candidate
        raise ValueError(
            f"Unknown scheduler model directory: {name!r}. "
            f"Expected one of: {', '.join(sorted(SCHEDULER_ALIASES))}"
        )
    return resolved


def selector_dir_for_ca_scale_profile(profile: str) -> Path:
    normalized = str(profile).strip().lower().replace("-", "_")
    if normalized in ("models_normal", "normal", "plain_tm", "dpki_style"):
        return SELECTOR_NORMAL
    if normalized in ("full_tm", "full", "models", "selector_full"):
        return SELECTOR_FULL
    raise ValueError(
        f"Unsupported ca_scale_profile: {profile!r}; available: full_tm, models_normal"
    )
