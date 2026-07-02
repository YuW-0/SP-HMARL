#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visualization handling.
=====================================

Implementation note.
Implementation note.
Visualization handling.
Implementation note.

Implementation note.
    python plot_results.py --file results/comparison_results.json --output results/plots
    Visualization handling.
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, FuncFormatter
from pathlib import Path
from typing import Optional
from datetime import datetime
import pandas as pd
import matplotlib.font_manager as fm

# Font configuration.
font_dir = Path(__file__).resolve().parent.parent / 'font'
_loaded_times_new_roman = False
for font_name in ('times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf'):
    font_path = font_dir / font_name
    if font_path.is_file():
        try:
            fm.fontManager.addfont(str(font_path))
            _loaded_times_new_roman = True
        except Exception as exc:
            print(f"Warning: Font load failed {font_path.name}: {exc}")

_plot_font_family = 'Times New Roman' if _loaded_times_new_roman else 'DejaVu Serif'
plt.rcParams['font.family'] = _plot_font_family
plt.rcParams['font.serif'] = [_plot_font_family]
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['axes.unicode_minus'] = False


def _times_new_roman_rc() -> dict:
    return {
        'font.family': _plot_font_family,
        'font.serif': [_plot_font_family],
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'axes.unicode_minus': False,
    }

# Implementation note.
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class ResultPlotter:
    def __init__(self, result_file):
        self.result_file = Path(result_file)
        with open(self.result_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        # Implementation note.
        self.test_info = self.data.get('test_info', {})
        self.n_time_points = self.test_info.get('n_time_points', 100)
        self.n_na = self.test_info.get('n_na', 50)
        self.seed = self.test_info.get('seed', 42)

    def _available_actions(self, output_dir: Path):
        # Visualization handling.
        output_dir = Path(output_dir)
        available_actions = []

        available_actions.append({
            'name': 'Strategy comparison charts (Comparison Charts)',
            'func': self._plot_comparison_charts,
            'args': (self.data.get('strategies', {}), self.data.get('malicious_counts', []), output_dir, self.n_na)
        })

        available_actions.append({
            'name': 'Attack robustness charts (Attack Robustness)',
            'func': self._plot_attack_robustness_charts,
            'args': (self.data, output_dir)
        })

        available_actions.append({
            'name': 'DRL cold/warm start charts (DRL Cold/Warm Charts)',
            'func': self._plot_drl_cold_warm_charts,
            'args': (self.data.get('results', {}), self.data.get('malicious_counts', []), output_dir, self.n_na)
        })

        available_actions.append({
            'name': 'CA scale sensitivity experiment (CA Scale Sensitivity)',
            'func': self._plot_ca_scale_sensitivity_charts,
            'args': (self.data, output_dir)
        })

        available_actions.append({
            'name': 'Committee size sensitivity experiment (Committee Size Sensitivity)',
            'func': self._plot_committee_size_sensitivity_charts,
            'args': (self.data, output_dir)
        })

        available_actions.append({
            'name': 'DRL slide-window ablation charts (DRL Slide Window Ablation Charts)',
            'func': self._plot_drl_slidewindow_ablation_charts,
            'args': (self.data.get('strategies', {}), self.data.get('malicious_counts', []), output_dir, self.n_na)
        })

        ablation_default_dir = Path(__file__).resolve().parent / 'strategy_comparison' / 'ablation_ci'

        def _run_ablation_charts_from_menu(_unused_output_dir):
            print(f"\nAblation data directory: {ablation_default_dir}")
            ok = run_ablation_plots(str(ablation_default_dir))
            if not ok:
                print(
                    "Hint: run the counterfactual ablation experiment in main.py first, or ensure "
                    f"{ablation_default_dir / 'ablation_manifest.json'} exists with completed eval entries."
                )

        available_actions.append({
            'name': 'Counterfactual ablation charts (Counterfactual Ablation)',
            'func': _run_ablation_charts_from_menu,
            'args': (output_dir,),
        })

        if self._has_honest_condition_metrics():
            available_actions.append({
                'name': 'Honest-CA performance and Pareto charts (Honest-CA & Pareto)',
                'func': self._plot_honest_condition_charts,
                'args': (output_dir,),
            })

        return available_actions

    def _has_honest_condition_metrics(self) -> bool:
        for strategy in self.data.get('strategies', {}).values():
            if not isinstance(strategy, dict):
                continue
            for metrics in strategy.get('metrics', []):
                if isinstance(metrics, dict) and 'honest_selected_success_rate' in metrics:
                    return True
        return False

    def plot_all(self, output_dir):
        # Visualization handling.
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"output directory: {output_dir}")

        if self.data.get('experiment_type') == 'committee_size_sensitivity':
            self._plot_committee_size_sensitivity_charts(self.data, output_dir)
            return

        available_actions = self._available_actions(output_dir)
        if not available_actions:
            print("warning: Unrecognized data format; cannot generate charts")
            return

        print("\n=== Available chart types ===")
        for i, action in enumerate(available_actions):
            print(f"{i + 1}. {action['name']}")
        print(f"{len(available_actions) + 1}. Generate all charts (Generate All)")
        print("q. exit (Exit)")

        while True:
            try:
                choice = input("\nplease enterchoice number (Enter choice, q to exit): ").strip().lower()
                if not choice:
                    continue

                if choice == 'q':
                    print("Exited")
                    return

                choice_idx = int(choice)
                if 1 <= choice_idx <= len(available_actions):
                    action = available_actions[choice_idx - 1]
                    print(f"\ngenerating: {action['name']}...")
                    action['func'](*action['args'])
                    print("complete!")
                elif choice_idx == len(available_actions) + 1:
                    print("\nGenerating all charts...")
                    for action in available_actions:
                        action['func'](*action['args'])
                    print("allcomplete!")
                else:
                    print("Invalid option; please try again")
            except ValueError:
                print("please entera valid numberor q exit")
            except KeyboardInterrupt:
                print("\nInterrupted by user")
                return

    def _plot_ca_scale_sensitivity_charts(self, sensitivity_data, output_dir):
        test_info = sensitivity_data.get('test_info', {})
        scales = test_info.get('scales', [400, 1000, 2500, 5200, 6000])
        malicious_ratios = test_info.get('malicious_ratios', list(range(0, 55, 5)))
        strategy_name = str(test_info.get('ca_scale_strategy') or '').strip()

        results = sensitivity_data.get('results', {})
        if not results:
            print("wrong: missingCAscale sensitivity experimentdata")
            return False
        if not strategy_name:
            first_scale_data = next(iter(results.values()), {})
            if isinstance(first_scale_data, dict):
                strategy_name = str(first_scale_data.get('strategy') or 'tm')
            else:
                strategy_name = 'tm'
        strategy_name = strategy_name or 'tm'

        display_names = {
            'tm': 'TM',
            'scheduler_selector': 'SP-HMARL'
        }
        json_display_names = test_info.get('strategy_display_names', {})
        if isinstance(json_display_names, dict):
            display_names.update({
                str(name): str(label)
                for name, label in json_display_names.items()
                if label is not None
            })
        display_names['scheduler_selector'] = 'SP-HMARL'
        strategy_display_name = str(
            test_info.get('strategy_display_name')
            or display_names.get(strategy_name, strategy_name.replace('_', ' ').title())
        )
        strategy_file_suffix = ''.join(
            ch if ch.isalnum() or ch in ('_', '-') else '_'
            for ch in strategy_name.lower()
        ).strip('_') or 'tm'

        axis_configs = {
            'malicious_na_selection_rate': {
                'title': '',
                'ylabel': 'Malicious CA\nSelection Rate (%)'
            },
            'avg_delay_level': {
                'title': '',
                'ylabel': 'Average latency level'
            },
            'reputation_change': {
                'title': '',
                'ylabel': 'Reputation Delta'
            },
            'avg_success_rate': {
                'title': '',
                'ylabel': 'Success Rate (%)'
            }
        }

        label_fontsize = 34
        tick_fontsize = 24
        title_fontsize = 30
        legend_fontsize = 24

        plt.rcParams.update({
            'font.family': ['Times New Roman', 'serif'],
            'font.serif': ['Times New Roman', 'Times', 'serif'],
            'font.size': label_fontsize,
            'axes.titlesize': title_fontsize,
            'axes.labelsize': label_fontsize,
            'xtick.labelsize': tick_fontsize,
            'ytick.labelsize': tick_fontsize,
            'legend.fontsize': legend_fontsize,
            'pdf.fonttype': 42,
            'ps.fonttype': 42,
        })

        generated_any = False

        markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*', 'h', 'p']
        _ca_scale_colors = plt.rcParams['axes.prop_cycle'].by_key().get('color', [])
        if not _ca_scale_colors:
            _ca_scale_colors = [plt.cm.tab10(i) for i in range(10)]

        for metric_key, axis_cfg in axis_configs.items():
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.set_title(axis_cfg['title'])
            ax.set_ylabel(axis_cfg['ylabel'])
            ax.grid(True, linestyle='--', alpha=0.3)

            legend_handles = {}

            for scale_idx, n_na in enumerate(scales):
                scale_key = str(n_na)
                scale_data = results.get(scale_key, {})
                metrics_list = scale_data.get('metrics', [])
                if not metrics_list:
                    continue

                y_values = []
                ci_values = None

                ci_list = scale_data.get('metrics_ci95')
                if isinstance(ci_list, list) and len(ci_list) == len(metrics_list):
                    ci_values = []

                for m_idx, metrics in enumerate(metrics_list):
                    if metrics is None:
                        y_values.append(np.nan)
                        if ci_values is not None:
                            ci_values.append(np.nan)
                        continue

                    if metric_key == 'malicious_na_selection_rate':
                        y_values.append(metrics['malicious_na_selection_rate'] * 100)
                    elif metric_key == 'avg_delay_level':
                        y_values.append(metrics['avg_delay_level'])
                    elif metric_key == 'reputation_change':
                        y_values.append(metrics['reputation_change'])
                    elif metric_key == 'avg_success_rate':
                        y_values.append(metrics['avg_success_rate'] * 100)

                    if ci_values is not None:
                        ci_metrics = ci_list[m_idx]
                        if ci_metrics is None:
                            ci_values.append(np.nan)
                        else:
                            if metric_key == 'malicious_na_selection_rate':
                                ci_values.append(ci_metrics['malicious_na_selection_rate'] * 100)
                            elif metric_key == 'avg_delay_level':
                                ci_values.append(ci_metrics['avg_delay_level'])
                            elif metric_key == 'reputation_change':
                                ci_values.append(ci_metrics['reputation_change'])
                            elif metric_key == 'avg_success_rate':
                                ci_values.append(ci_metrics['avg_success_rate'] * 100)

                if not y_values:
                    continue

                x_arr = np.asarray(malicious_ratios[:len(y_values)], dtype=float)
                y_arr = np.asarray(y_values, dtype=float)
                color = _ca_scale_colors[scale_idx % len(_ca_scale_colors)]

                if ci_values is not None:
                    c_arr = np.asarray(ci_values, dtype=float)
                    c_safe = np.nan_to_num(c_arr, nan=0.0, posinf=0.0, neginf=0.0)
                    lo = y_arr - c_safe
                    hi = y_arr + c_safe
                    ax.fill_between(
                        x_arr, lo, hi, alpha=0.22, color=color, linewidth=0, zorder=1
                    )

                label = f"M={n_na}"
                line, = ax.plot(
                    x_arr,
                    y_arr,
                    linewidth=2,
                    linestyle='-',
                    marker=markers[scale_idx % len(markers)],
                    markersize=6,
                    label=label,
                    color=color,
                    zorder=2,
                )
                legend_handles[label] = line

            if legend_handles:
                if metric_key == 'avg_delay_level':
                    ax.legend(
                        list(legend_handles.values()),
                        list(legend_handles.keys()),
                        loc='upper left',
                    )
                else:
                    ax.legend(list(legend_handles.values()), list(legend_handles.keys()))

            if metric_key in ('avg_success_rate', 'malicious_na_selection_rate'):
                ax.set_ylim(0, 100)

            xtick_values = list(range(0, 55, 5))
            ax.set_xlabel('Malicious CA Ratio (%)')
            ax.set_xticks(xtick_values)
            ax.set_xticklabels([f"{v}" for v in xtick_values])
            ax.tick_params(axis='both', labelbottom=True)
            ax.set_xlim(0, 50)

            plt.tight_layout()
            chart_file = output_dir / f'ca_scale_sensitivity_{strategy_file_suffix}_{metric_key}.pdf'
            plt.savefig(chart_file, bbox_inches='tight')
            plt.close(fig)
            print(f"generated charts ({strategy_display_name}): {chart_file}")
            generated_any = True

        return generated_any

    def _plot_committee_size_sensitivity_charts(self, sensitivity_data, output_dir):
        """Plot committee-size sensitivity charts with M,k labels."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        test_info = sensitivity_data.get('test_info', {})
        scales = test_info.get('scales', [400, 1000, 2500, 5200, 6000])
        malicious_ratios = test_info.get('malicious_ratios', list(range(0, 55, 5)))
        committee_map = test_info.get('committee_base_k_by_scale') or {}
        results = sensitivity_data.get('results', {})
        if not results:
            print("wrong: missingcommittee scale sensitivityexperimentdata")
            return False

        axis_configs = {
            'malicious_na_selection_rate': {
                'ylabel': 'Malicious CA\nSelection Rate (%)',
                'filename': 'committee_size_sensitivity_malicious_na_selection_rate.pdf',
            },
            'avg_success_rate': {
                'ylabel': 'Success Rate (%)',
                'filename': 'committee_size_sensitivity_avg_success_rate.pdf',
            },
            'avg_delay_level': {
                'ylabel': 'Average latency level',
                'filename': 'committee_size_sensitivity_avg_delay_level.pdf',
            },
        }

        label_fontsize = 34
        tick_fontsize = 24
        legend_fontsize = 20
        plt.rcParams.update({
            'font.family': ['Times New Roman', 'serif'],
            'font.serif': ['Times New Roman', 'Times', 'serif'],
            'font.size': label_fontsize,
            'axes.labelsize': label_fontsize,
            'xtick.labelsize': tick_fontsize,
            'ytick.labelsize': tick_fontsize,
            'legend.fontsize': legend_fontsize,
            'pdf.fonttype': 42,
            'ps.fonttype': 42,
        })

        markers = ['o', 's', '^', 'D', 'v', 'P', 'X', '*', 'h', 'p']
        colors = plt.rcParams['axes.prop_cycle'].by_key().get('color', [])
        if not colors:
            colors = [plt.cm.tab10(i) for i in range(10)]

        generated_any = False
        for metric_key, axis_cfg in axis_configs.items():
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.set_ylabel(axis_cfg['ylabel'])
            ax.grid(True, linestyle='--', alpha=0.3)

            legend_handles = {}
            for scale_idx, n_na in enumerate(scales):
                scale_key = str(n_na)
                scale_data = results.get(scale_key, {})
                metrics_list = scale_data.get('metrics', [])
                if not metrics_list:
                    continue

                y_values = []
                ci_values = None
                ci_list = scale_data.get('metrics_ci95')
                if isinstance(ci_list, list) and len(ci_list) == len(metrics_list):
                    ci_values = []

                for m_idx, metrics in enumerate(metrics_list):
                    if metrics is None:
                        y_values.append(np.nan)
                        if ci_values is not None:
                            ci_values.append(np.nan)
                        continue
                    if metric_key in ('malicious_na_selection_rate', 'avg_success_rate'):
                        y_values.append(float(metrics[metric_key]) * 100.0)
                    else:
                        y_values.append(float(metrics[metric_key]))

                    if ci_values is not None:
                        ci_metrics = ci_list[m_idx]
                        if ci_metrics is None:
                            ci_values.append(np.nan)
                        elif metric_key in ('malicious_na_selection_rate', 'avg_success_rate'):
                            ci_values.append(float(ci_metrics[metric_key]) * 100.0)
                        else:
                            ci_values.append(float(ci_metrics[metric_key]))

                if not y_values:
                    continue

                x_arr = np.asarray(malicious_ratios[:len(y_values)], dtype=float)
                y_arr = np.asarray(y_values, dtype=float)
                color = colors[scale_idx % len(colors)]

                if ci_values is not None:
                    c_arr = np.asarray(ci_values, dtype=float)
                    c_safe = np.nan_to_num(c_arr, nan=0.0, posinf=0.0, neginf=0.0)
                    ax.fill_between(
                        x_arr,
                        y_arr - c_safe,
                        y_arr + c_safe,
                        alpha=0.22,
                        color=color,
                        linewidth=0,
                        zorder=1,
                    )

                k_val = scale_data.get('committee_base_k')
                if k_val is None:
                    k_val = committee_map.get(str(n_na), committee_map.get(int(n_na), 'NA'))
                label = f"M={n_na}, k={k_val}"
                line, = ax.plot(
                    x_arr,
                    y_arr,
                    linewidth=2,
                    linestyle='-',
                    marker=markers[scale_idx % len(markers)],
                    markersize=6,
                    label=label,
                    color=color,
                    zorder=2,
                )
                legend_handles[label] = line

            if legend_handles:
                if metric_key == 'avg_delay_level':
                    ax.legend(
                        list(legend_handles.values()),
                        list(legend_handles.keys()),
                        loc='upper left',
                        bbox_to_anchor=(0.02, 0.98),
                        borderaxespad=0.0,
                    )
                else:
                    ax.legend(list(legend_handles.values()), list(legend_handles.keys()))
            if metric_key in ('avg_success_rate', 'malicious_na_selection_rate'):
                ax.set_ylim(0, 100)
            xtick_values = list(range(0, 55, 5))
            ax.set_xlabel('Malicious CA Ratio (%)')
            ax.set_xticks(xtick_values)
            ax.set_xticklabels([f"{v}" for v in xtick_values])
            ax.set_xlim(0, 50)

            plt.tight_layout()
            chart_file = output_dir / axis_cfg['filename']
            plt.savefig(chart_file, bbox_inches='tight')
            plt.close(fig)
            print(f"Generated committee scale sensitivity chart: {chart_file}")
            generated_any = True

        return generated_any

    def _plot_comparison_charts(self, strategy_data, malicious_counts, comparison_dir, n_na):
        # Visualization handling.

        if not strategy_data or not malicious_counts:
            print(" missingplotting data")
            return False

        primary_strategy_order = [
            'random', 'reputation', 'weighted', 'lints', 'psg', 'ddqn',
            'rdrs_selector', 'scheduler_selector'
        ]
        legacy_strategy_order = [
            'balanced', 'hunger', 'round_robin', 'adaptive', 'multi_criteria',
            'ga', 'tm'
        ]
        hidden_strategy_names = {'selector_only'}
        strategy_order = (
            [name for name in primary_strategy_order if name in strategy_data]
            + [name for name in legacy_strategy_order if name in strategy_data]
            + [
                name for name in strategy_data.keys()
                if (
                    name not in primary_strategy_order
                    and name not in legacy_strategy_order
                    and name not in hidden_strategy_names
                )
            ]
        )

        strategy_colors = {
            'random': '#1f77b4',          # blue
            'reputation': '#ff7f0e',      # orange
            'balanced': '#2ca02c',        # green
            'hunger': '#d62728',          # red
            'weighted': '#9467bd',        # purple
            'lints': '#7f7f7f',           # grey
            'round_robin': '#8c564b',     # brown
            'adaptive': '#e377c2',        # pink
            'multi_criteria': '#bcbd22',  # olive
            'psg': '#17becf',             # cyan
            'ga': '#ff1493',              # deep pink
            'tm': '#e41a1c',              # bright red
            'ddqn': '#000000',            # black
            'selector_only': '#4c566a',   # slate
            'rdrs_selector': '#e41a1c',   # bright red
            'scheduler_selector': '#1b9e77'  # green
        }

        strategy_markers = {
            'random': 'o',          # circle
            'reputation': 's',      # square
            'balanced': '^',        # triangle_up
            'hunger': 'v',          # triangle_down
            'weighted': 'D',        # diamond
            'lints': '>',           # triangle_right
            'round_robin': 'p',     # pentagon
            'adaptive': '*',        # star
            'multi_criteria': 'h',  # hexagon
            'psg': 'X',             # x filled
            'ga': 'P',              # plus filled
            'tm': '*',               # star
            'ddqn': 'd',             # thin diamond
            'selector_only': 'D',    # diamond
            'rdrs_selector': '*',    # star
            'scheduler_selector': 'P'  # plus filled
        }

        axis_configs = {
            'malicious_na_selection_rate': {
                'title': '',
                'ylabel': 'Malicious CA\nSelection Rate (%)'
            },
            'avg_delay_level': {
                'title': '',
                'ylabel': 'Average latency level'
            },
            'reputation_change': {
                'title': '',
                'ylabel': 'Reputation Delta'
            },
            'avg_success_rate': {
                'title': '',
                'ylabel': 'Success Rate (%)'
            }
        }

        ratio_values = [count / n_na * 100 for count in malicious_counts]
        x_values = ratio_values

        display_names = {
            'random': 'Random',
            'weighted': 'Weighted',
            'lints': 'LinTS',
            'round_robin': 'Round_Robin',
            'reputation': 'Reputation',
            'psg': 'PSG',
            'ga': 'GA',
            'tm': 'TM',
            'ddqn': 'DRL-DPKI',
            'selector_only': 'Selector-only',
            'rdrs_selector': 'RDRS + Selector',
            'scheduler_selector': 'SP-HMARL'
        }
        json_display_names = self.test_info.get('strategy_display_names', {})
        if isinstance(json_display_names, dict):
            display_names.update({
                str(name): str(label)
                for name, label in json_display_names.items()
                if label is not None
            })
        display_names['scheduler_selector'] = 'SP-HMARL'

        generated_any = False

        label_fontsize = 18
        tick_fontsize = 16
        title_fontsize = 20
        legend_fontsize = 14

        plt.rcParams.update({
            'font.family': ['Times New Roman', 'serif'],
            'font.serif': ['Times New Roman', 'Times', 'serif'],
            'font.size': label_fontsize,
            'axes.titlesize': title_fontsize,
            'axes.labelsize': label_fontsize,
            'xtick.labelsize': tick_fontsize,
            'ytick.labelsize': tick_fontsize,
            'legend.fontsize': legend_fontsize,
            'pdf.fonttype': 42,
            'ps.fonttype': 42,
        })

        for metric_key, axis_cfg in axis_configs.items():
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.set_title(axis_cfg['title'], fontsize=title_fontsize)
            ax.set_ylabel(axis_cfg['ylabel'], fontsize=label_fontsize)
            if metric_key == 'avg_delay_level':
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
            ax.grid(True, linestyle='--', alpha=0.3)

            legend_handles = {}

            for strategy_name in strategy_order:
                if strategy_name not in strategy_data:
                    continue

                # Implementation note.
                result_data = strategy_data[strategy_name]
                if result_data is None:
                    continue

                metrics_list = result_data.get('metrics', [])
                if not metrics_list:
                    continue

                y_values = []
                ci_values = None

                ci_list = result_data.get('metrics_ci95')
                if isinstance(ci_list, list) and len(ci_list) == len(metrics_list):
                    ci_values = []

                for idx, metrics in enumerate(metrics_list):
                    if metrics is None:
                        y_values.append(np.nan)
                        if ci_values is not None:
                            ci_values.append(np.nan)
                        continue

                    if metric_key == 'malicious_na_selection_rate':
                        y_values.append(metrics['malicious_na_selection_rate'] * 100)
                    elif metric_key == 'avg_delay_level':
                        y_values.append(metrics['avg_delay_level'])
                    elif metric_key == 'reputation_change':
                        y_values.append(metrics['reputation_change'])
                    elif metric_key == 'avg_success_rate':
                        y_values.append(metrics['avg_success_rate'] * 100)

                    if ci_values is not None:
                        ci_metrics = ci_list[idx]
                        if ci_metrics is None:
                            ci_values.append(np.nan)
                        else:
                            if metric_key == 'malicious_na_selection_rate':
                                ci_values.append(ci_metrics['malicious_na_selection_rate'] * 100)
                            elif metric_key == 'avg_delay_level':
                                ci_values.append(ci_metrics['avg_delay_level'])
                            elif metric_key == 'reputation_change':
                                ci_values.append(ci_metrics['reputation_change'])
                            elif metric_key == 'avg_success_rate':
                                ci_values.append(ci_metrics['avg_success_rate'] * 100)

                if not y_values:
                    continue

                display_name = display_names.get(
                    strategy_name,
                    strategy_name.replace('_', ' ').title()
                )

                color = strategy_colors.get(strategy_name)

                line, = ax.plot(
                    x_values[:len(y_values)],
                    y_values,
                    marker=strategy_markers.get(strategy_name, 'o'),
                    linewidth=2,
                    label=display_name,
                    color=color
                )
                legend_handles[display_name] = line

                if ci_values is not None:
                    y_arr = np.array(y_values, dtype=float)
                    ci_arr = np.array(ci_values, dtype=float)
                    mask = np.isfinite(y_arr) & np.isfinite(ci_arr)
                    if np.any(mask):
                        x_arr = np.array(x_values[:len(y_values)], dtype=float)
                        lower = y_arr - ci_arr
                        upper = y_arr + ci_arr
                        ax.fill_between(
                            x_arr,
                            lower,
                            upper,
                            where=mask,
                            interpolate=True,
                            color=color,
                            alpha=0.15,
                            linewidth=0
                        )

            if legend_handles:
                legend_display_order = [
                    display_names.get(name, name.replace('_', ' ').title())
                    for name in strategy_order
                    if display_names.get(name, name.replace('_', ' ').title()) in legend_handles
                ]
                legend_lines = [legend_handles[name] for name in legend_display_order]
                if metric_key == 'malicious_na_selection_rate':
                    ax.legend(legend_lines, legend_display_order, loc='upper left', fontsize=legend_fontsize)
                else:
                    ax.legend(legend_lines, legend_display_order, fontsize=legend_fontsize)

            if metric_key in ('avg_success_rate', 'malicious_na_selection_rate'):
                ax.set_ylim(0, 100)

            # Implementation note.
            xtick_values = list(range(0, 55, 5))
            ax.set_xlabel('Malicious CA Ratio (%)', fontsize=label_fontsize)
            ax.set_xticks(xtick_values)
            ax.set_xticklabels([f"{v}" for v in xtick_values], fontsize=tick_fontsize)
            ax.tick_params(axis='both', labelsize=tick_fontsize, labelbottom=True)
            ax.set_xlim(0, 50)

            plt.tight_layout()
            chart_file = comparison_dir / f'comparison_charts_{metric_key}.pdf'
            plt.savefig(chart_file, bbox_inches='tight')
            plt.close(fig)
            print(f"generated charts: {chart_file}")
            generated_any = True

        return generated_any

    def _plot_honest_condition_charts(self, output_dir):
        """Plot honest-CA conditional performance and security-performance Pareto panels."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        strategies = self.data.get('strategies', {})
        malicious_counts = self.data.get('malicious_counts', [])
        if not strategies or not malicious_counts or not self._has_honest_condition_metrics():
            print(" missingnormal-CA condition performance data")
            return False

        strategy_order = [
            name for name in (
                'random', 'reputation', 'weighted', 'lints', 'psg', 'ddqn',
                'rdrs_selector', 'scheduler_selector'
            )
            if name in strategies
        ]
        display_names = {
            'random': 'Random',
            'reputation': 'Reputation',
            'weighted': 'Weighted',
            'lints': 'LinTS',
            'psg': 'PSG',
            'ddqn': 'DRL-DPKI',
            'rdrs_selector': 'RDRS + Selector',
            'scheduler_selector': 'SP-HMARL',
        }
        display_names.update({
            str(name): str(label)
            for name, label in self.test_info.get('strategy_display_names', {}).items()
        })
        colors = {
            'random': '#1f77b4',
            'reputation': '#ff7f0e',
            'weighted': '#9467bd',
            'lints': '#7f7f7f',
            'psg': '#17becf',
            'ddqn': '#000000',
            'rdrs_selector': '#e41a1c',
            'scheduler_selector': '#1b9e77',
        }
        markers = {
            'random': 'o',
            'reputation': 's',
            'weighted': 'D',
            'lints': '>',
            'psg': 'X',
            'ddqn': 'd',
            'rdrs_selector': '*',
            'scheduler_selector': 'P',
        }
        ratios = np.asarray(malicious_counts, dtype=float) / float(self.n_na) * 100.0

        csv_rows = []
        for strategy_name in strategy_order:
            block = strategies.get(strategy_name) or {}
            metrics_list = block.get('metrics', [])
            std_list = block.get('metrics_std', [])
            ci_list = block.get('metrics_ci95', [])
            for idx, metrics in enumerate(metrics_list):
                if not isinstance(metrics, dict):
                    continue
                std_metrics = std_list[idx] if idx < len(std_list) and std_list[idx] else {}
                ci_metrics = ci_list[idx] if idx < len(ci_list) and ci_list[idx] else {}
                csv_rows.append({
                    'strategy': strategy_name,
                    'strategy_display_name': display_names.get(strategy_name, strategy_name),
                    'malicious_count': int(malicious_counts[idx]),
                    'malicious_ratio': float(ratios[idx] / 100.0),
                    'honest_selected_success_rate': metrics.get('honest_selected_success_rate'),
                    'honest_selected_success_rate_std': std_metrics.get('honest_selected_success_rate'),
                    'honest_selected_success_rate_ci95': ci_metrics.get('honest_selected_success_rate'),
                    'honest_selected_avg_delay_level': metrics.get('honest_selected_avg_delay_level'),
                    'honest_selected_avg_delay_level_std': std_metrics.get('honest_selected_avg_delay_level'),
                    'honest_selected_avg_delay_level_ci95': ci_metrics.get('honest_selected_avg_delay_level'),
                    'malicious_na_selection_rate': metrics.get('malicious_na_selection_rate'),
                    'malicious_na_selection_rate_ci95': ci_metrics.get('malicious_na_selection_rate'),
                    'avg_success_rate': metrics.get('avg_success_rate'),
                    'avg_success_rate_ci95': ci_metrics.get('avg_success_rate'),
                    'avg_delay_level': metrics.get('avg_delay_level'),
                    'avg_committee_size': metrics.get('avg_committee_size'),
                    'honest_transaction_count': metrics.get('honest_transaction_count'),
                })
        pd.DataFrame(csv_rows).to_csv(
            output_dir / 'honest_condition_metrics.csv',
            index=False,
            encoding='utf-8-sig',
        )

        line_specs = [
            (
                'honest_selected_success_rate',
                'Honest CA Success Rate (%)',
                100.0,
                'comparison_charts_honest_avg_success_rate',
            ),
            (
                'honest_selected_avg_delay_level',
                'Honest CA Delay Level',
                1.0,
                'comparison_charts_honest_avg_delay_level',
            ),
        ]
        for metric_key, ylabel, scale, filename in line_specs:
            fig, ax = plt.subplots(figsize=(8, 6))
            for strategy_name in strategy_order:
                block = strategies.get(strategy_name) or {}
                metrics_list = block.get('metrics', [])
                ci_list = block.get('metrics_ci95', [])
                y_values = np.asarray([
                    np.nan if not isinstance(metrics, dict) or metrics.get(metric_key) is None
                    else float(metrics[metric_key]) * scale
                    for metrics in metrics_list
                ], dtype=float)
                ci_values = np.asarray([
                    np.nan if idx >= len(ci_list) or not ci_list[idx]
                    or ci_list[idx].get(metric_key) is None
                    else float(ci_list[idx][metric_key]) * scale
                    for idx in range(len(metrics_list))
                ], dtype=float)
                color = colors[strategy_name]
                ax.plot(
                    ratios[:len(y_values)],
                    y_values,
                    color=color,
                    marker=markers[strategy_name],
                    linewidth=2,
                    label=display_names[strategy_name],
                )
                mask = np.isfinite(y_values) & np.isfinite(ci_values)
                if np.any(mask):
                    ax.fill_between(
                        ratios[:len(y_values)],
                        y_values - ci_values,
                        y_values + ci_values,
                        where=mask,
                        interpolate=True,
                        color=color,
                        alpha=0.15,
                        linewidth=0,
                    )
            ax.set_xlabel('Malicious CA Ratio (%)')
            ax.set_ylabel(ylabel)
            ax.set_xlim(0, 50)
            ax.set_xticks(range(0, 55, 5))
            if metric_key == 'honest_selected_success_rate':
                finite_values = []
                for strategy_name in strategy_order:
                    for metrics in (strategies.get(strategy_name) or {}).get('metrics', []):
                        if isinstance(metrics, dict) and metrics.get(metric_key) is not None:
                            finite_values.append(float(metrics[metric_key]) * scale)
                if finite_values:
                    lower = max(0.0, np.floor(min(finite_values) - 3.0))
                    upper = min(100.0, np.ceil(max(finite_values) + 3.0))
                    ax.set_ylim(lower, upper)
            ax.grid(True, linestyle='--', alpha=0.3)
            ax.legend(fontsize=11, ncol=2)
            fig.tight_layout()
            fig.savefig(output_dir / f'{filename}.pdf', bbox_inches='tight')
            fig.savefig(output_dir / f'{filename}.png', dpi=300, bbox_inches='tight')
            plt.close(fig)

        panel_ratios = (10, 30, 50)
        panel_indices = []
        for ratio in panel_ratios:
            matches = np.flatnonzero(np.isclose(ratios, float(ratio)))
            if matches.size == 0:
                raise ValueError(f"Pareto panel ratio {ratio}% is absent from result data")
            panel_indices.append(int(matches[0]))

        delays = []
        for idx in panel_indices:
            for strategy_name in strategy_order:
                metrics = strategies[strategy_name]['metrics'][idx]
                if isinstance(metrics, dict) and metrics.get('avg_delay_level') is not None:
                    delays.append(float(metrics['avg_delay_level']))
        delay_min = min(delays)
        delay_max = max(delays)
        if np.isclose(delay_min, delay_max):
            delay_max = delay_min + 1e-9
        norm = plt.Normalize(delay_min, delay_max)
        cmap = plt.get_cmap('viridis_r')

        fig, axes = plt.subplots(1, 3, figsize=(16, 5.6), sharey=True)
        legend_handles = []
        for ax, ratio, idx in zip(axes, panel_ratios, panel_indices):
            for strategy_name in strategy_order:
                block = strategies[strategy_name]
                metrics = block['metrics'][idx]
                ci_metrics = (
                    block.get('metrics_ci95', [])[idx]
                    if idx < len(block.get('metrics_ci95', [])) else {}
                ) or {}
                if not isinstance(metrics, dict):
                    continue
                x = float(metrics['malicious_na_selection_rate']) * 100.0
                y = float(metrics['avg_success_rate']) * 100.0
                delay = float(metrics['avg_delay_level'])
                committee_size = float(metrics.get('avg_committee_size') or 0.0)
                xerr = float(ci_metrics.get('malicious_na_selection_rate') or 0.0) * 100.0
                yerr = float(ci_metrics.get('avg_success_rate') or 0.0) * 100.0
                ax.errorbar(
                    x, y, xerr=xerr, yerr=yerr,
                    fmt='none', ecolor='#777777', elinewidth=0.9, capsize=2, alpha=0.7,
                )
                ax.scatter(
                    x, y,
                    s=70.0 + 55.0 * committee_size,
                    c=[delay],
                    cmap=cmap,
                    norm=norm,
                    marker=markers[strategy_name],
                    edgecolors='black',
                    linewidths=0.7,
                    zorder=3,
                )
            ax.set_title(f'Malicious CA Ratio = {ratio}%')
            ax.set_xlabel('Malicious CA Selection Rate (%)')
            ax.grid(True, linestyle='--', alpha=0.3)
        axes[0].set_ylabel('Overall Success Rate (%)')
        for strategy_name in strategy_order:
            legend_handles.append(plt.Line2D(
                [0], [0],
                marker=markers[strategy_name],
                color='none',
                markerfacecolor='#bdbdbd',
                markeredgecolor='black',
                markersize=9,
                label=display_names[strategy_name],
            ))
        fig.legend(
            handles=legend_handles,
            loc='lower center',
            ncol=4,
            fontsize=10,
            bbox_to_anchor=(0.39, 0.01),
        )
        committee_size_handles = [
            plt.scatter(
                [], [],
                s=70.0 + 55.0 * committee_size,
                facecolor='#bdbdbd',
                edgecolor='black',
                linewidth=0.7,
                label=f'{committee_size:g}',
            )
            for committee_size in (3.0, 4.0, 5.0)
        ]
        fig.legend(
            handles=committee_size_handles,
            title='Avg. Committee Size',
            loc='lower center',
            ncol=3,
            fontsize=9,
            title_fontsize=9,
            bbox_to_anchor=(0.81, 0.01),
        )
        scalar_mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        scalar_mappable.set_array([])
        colorbar = fig.colorbar(
            scalar_mappable,
            ax=axes.ravel().tolist(),
            fraction=0.022,
            pad=0.035,
        )
        colorbar.set_label('Overall average latency level')
        fig.subplots_adjust(left=0.07, right=0.88, bottom=0.25, top=0.90, wspace=0.18)
        fig.savefig(output_dir / 'security_success_pareto.pdf', bbox_inches='tight')
        fig.savefig(output_dir / 'security_success_pareto.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

        print(f"Generated normal-CA performance and Pareto charts: {output_dir}")
        return True

    def _plot_attack_robustness_charts(self, robustness_data, output_dir):
        """Plot grouped bars for attack-type robustness results."""
        if not robustness_data or robustness_data.get('experiment_type') != 'attack_type_robustness':
            print(" missingattack-type robustness experiment data")
            return False

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        test_info = robustness_data.get('test_info', {})
        strategies = robustness_data.get('strategies', {})
        attack_scenarios = (
            robustness_data.get('attack_scenarios')
            or test_info.get('attack_scenarios')
            or ['ME', 'OSA', 'OOA', 'TMA', 'Mixed']
        )
        attack_display_labels = {
            'OSA': 'OOA-P',
            'OOA': 'OOA-H',
        }
        if not strategies or not attack_scenarios:
            print(" attack robustness data is empty")
            return False

        strategy_order = [
            name for name in [
                'random', 'reputation', 'weighted', 'lints', 'psg', 'ddqn',
                'rdrs_selector', 'scheduler_selector'
            ]
            if name in strategies
        ]
        if not strategy_order:
            print(" not foundplottable policy")
            return False

        display_names = {
            'random': 'Random',
            'reputation': 'Reputation',
            'weighted': 'Weighted',
            'lints': 'LinTS',
            'psg': 'PSG',
            'ddqn': 'DRL-DPKI',
            'rdrs_selector': 'RDRS + Selector',
            'scheduler_selector': 'SP-HMARL',
        }
        json_display_names = test_info.get('strategy_display_names', {})
        if isinstance(json_display_names, dict):
            display_names.update({
                str(name): str(label)
                for name, label in json_display_names.items()
                if label is not None
            })
        display_names['scheduler_selector'] = 'SP-HMARL'

        strategy_colors = {
            'random': '#1f77b4',
            'reputation': '#ff7f0e',
            'weighted': '#9467bd',
            'lints': '#7f7f7f',
            'psg': '#17becf',
            'ddqn': '#000000',
            'rdrs_selector': '#e41a1c',
            'scheduler_selector': '#1b9e77',
        }
        strategy_bar_colors = {
            'random': '#478fc2',
            'reputation': '#ff9639',
            'weighted': '#a985ca',
            'lints': '#969696',
            'psg': '#3fc8d6',
            'ddqn': '#2e2e2e',
            'rdrs_selector': '#e94345',
            'scheduler_selector': '#44af8f',
        }
        metric_configs = [
            (
                'malicious_na_selection_rate',
                'Malicious CA\nSelection Rate (%)',
                True,
                'attack_robustness_malicious_na_selection_rate.pdf',
            ),
            (
                'avg_success_rate',
                'Success Rate (%)',
                True,
                'attack_robustness_avg_success_rate.pdf',
            ),
            (
                'avg_delay_level',
                'Average latency level',
                False,
                'attack_robustness_avg_delay_level.pdf',
            ),
        ]

        plt.rcParams.update({
            **_times_new_roman_rc(),
            'font.size': 26,
            'axes.labelsize': 38,
            'axes.titlesize': 38,
            'xtick.labelsize': 32,
            'ytick.labelsize': 32,
            'legend.fontsize': 20,
        })

        x = np.arange(len(attack_scenarios), dtype=float)
        n_strategies = len(strategy_order)
        bar_width = min(0.15, 0.75 / max(1, n_strategies))
        offsets = (np.arange(n_strategies) - (n_strategies - 1) / 2.0) * bar_width

        generated_files = []
        for metric_key, ylabel, as_percent, filename in metric_configs:
            fig, ax = plt.subplots(figsize=(13.5, 8.0), facecolor='white')
            ax.set_facecolor('white')
            legend_handles = []
            legend_labels = []
            metric_top = 0.0

            for s_idx, strategy_name in enumerate(strategy_order):
                result_data = strategies.get(strategy_name) or {}
                metrics_list = result_data.get('metrics', [])
                ci_list = result_data.get('metrics_ci95', [])

                values = []
                ci_values = []
                for idx, _attack_label in enumerate(attack_scenarios):
                    metrics = metrics_list[idx] if idx < len(metrics_list) else None
                    if metrics is None:
                        values.append(np.nan)
                    else:
                        raw = float(metrics.get(metric_key, np.nan))
                        values.append(raw * 100.0 if as_percent else raw)

                    ci_metrics = ci_list[idx] if idx < len(ci_list) else None
                    if ci_metrics is None:
                        ci_values.append(np.nan)
                    else:
                        raw_ci = float(ci_metrics.get(metric_key, np.nan))
                        ci_values.append(raw_ci * 100.0 if as_percent else raw_ci)

                for value, ci_value in zip(values, ci_values):
                    if np.isfinite(value):
                        ci_for_limit = ci_value if np.isfinite(ci_value) else 0.0
                        metric_top = max(metric_top, value + ci_for_limit)

                bars = ax.bar(
                    x + offsets[s_idx],
                    values,
                    width=bar_width,
                    yerr=ci_values,
                    capsize=2.5,
                    color=strategy_bar_colors.get(strategy_name, strategy_colors.get(strategy_name)),
                    edgecolor=strategy_colors.get(strategy_name, '#444444'),
                    linewidth=0.45,
                    label=display_names.get(strategy_name, strategy_name),
                )
                if len(bars):
                    legend_handles.append(bars[0])
                    legend_labels.append(display_names.get(strategy_name, strategy_name))

            ax.set_ylabel(ylabel, fontsize=38, labelpad=12)
            ax.set_xticks(x)
            ax.set_xticklabels([
                attack_display_labels.get(str(value), str(value))
                for value in attack_scenarios
            ], fontsize=32)
            ax.tick_params(axis='both', which='major', labelsize=32, pad=8)
            ax.grid(True, axis='y', linestyle='--', alpha=0.3)
            if metric_key == 'malicious_na_selection_rate':
                ax.set_ylim(0, min(110.0, max(50.0, metric_top * 1.35)))
            elif metric_key == 'avg_success_rate':
                ax.set_ylim(0, min(105.0, max(100.0, metric_top * 1.08)))
            elif metric_top > 0:
                ax.set_ylim(0, metric_top * 1.45)

            if legend_handles:
                legend_loc = 'lower center' if metric_key == 'avg_success_rate' else 'upper center'
                legend_anchor_y = 0.04 if metric_key == 'avg_success_rate' else 0.98
                ax.legend(
                    legend_handles,
                    legend_labels,
                    loc=legend_loc,
                    ncol=min(len(legend_labels), 4),
                    frameon=True,
                    framealpha=0.92,
                    facecolor='white',
                    edgecolor='#cccccc',
                    bbox_to_anchor=(0.5, legend_anchor_y),
                    fontsize=20,
                )

            plt.tight_layout()
            chart_file = output_dir / filename
            plt.savefig(chart_file, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            generated_files.append(chart_file)
            print(f"generated charts: {chart_file}")

        legacy_chart_file = output_dir / 'attack_robustness_grouped_bars.pdf'
        if legacy_chart_file.exists():
            legacy_chart_file.unlink()
            print(f"Deleted old triple-panel chart: {legacy_chart_file}")

        return True

    def _plot_drl_slidewindow_ablation_charts(self, strategy_data, malicious_counts, comparison_dir, n_na):
        if not strategy_data or not malicious_counts:
            print(" missingplotting data")
            return False

        strategy_order = ['drl_full', 'drl_ablation_no_slidewindow']

        display_names = {
            'drl_full': 'DRL-DPKI (Full)',
            'drl_ablation_no_slidewindow': 'DRL-DPKI (w/o temporal sliding window)'
        }

        strategy_colors = {
            'drl_full': '#000000',
            'drl_ablation_no_slidewindow': '#d62728'
        }

        strategy_markers = {
            'drl_full': 'd',
            'drl_ablation_no_slidewindow': 'o'
        }

        axis_configs = {
            'malicious_na_selection_rate': {
                'title': '',
                'ylabel': 'Malicious CA\nSelection Rate (%)'
            },
            'avg_delay_level': {
                'title': '',
                'ylabel': 'Average latency level'
            },
            'reputation_change': {
                'title': '',
                'ylabel': 'Reputation Delta'
            },
            'avg_success_rate': {
                'title': '',
                'ylabel': 'Success Rate (%)'
            }
        }

        ratio_values = [count / n_na * 100 for count in malicious_counts]
        x_values = ratio_values

        generated_any = False

        label_fontsize = 40
        tick_fontsize = 30
        title_fontsize = 30
        legend_fontsize = 24

        plt.rcParams.update({
            'font.family': ['Times New Roman', 'serif'],
            'font.serif': ['Times New Roman', 'Times', 'serif'],
            'font.size': label_fontsize,
            'font.weight': 'normal',
            'axes.titlesize': title_fontsize,
            'axes.titleweight': 'normal',
            'axes.labelsize': label_fontsize,
            'axes.labelweight': 'normal',
            'xtick.labelsize': tick_fontsize,
            'ytick.labelsize': tick_fontsize,
            'legend.fontsize': legend_fontsize,
            'pdf.fonttype': 42,
            'ps.fonttype': 42
        })

        for metric_key, axis_cfg in axis_configs.items():
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.set_ylabel(axis_cfg['ylabel'], fontsize=label_fontsize, fontweight='normal')
            ax.grid(True, linestyle='--', alpha=0.3)

            legend_handles = {}

            for strategy_name in strategy_order:
                if strategy_name not in strategy_data:
                    continue

                result_data = strategy_data[strategy_name]
                if result_data is None:
                    continue

                metrics_list = result_data.get('metrics', [])
                if not metrics_list:
                    continue

                y_values = []
                ci_values = None

                ci_list = result_data.get('metrics_ci95')
                if isinstance(ci_list, list) and len(ci_list) == len(metrics_list):
                    ci_values = []

                for idx, metrics in enumerate(metrics_list):
                    if metrics is None:
                        y_values.append(np.nan)
                        if ci_values is not None:
                            ci_values.append(np.nan)
                        continue

                    if metric_key == 'malicious_na_selection_rate':
                        y_values.append(metrics['malicious_na_selection_rate'] * 100)
                    elif metric_key == 'avg_delay_level':
                        y_values.append(metrics['avg_delay_level'])
                    elif metric_key == 'reputation_change':
                        y_values.append(metrics['reputation_change'])
                    elif metric_key == 'avg_success_rate':
                        y_values.append(metrics['avg_success_rate'] * 100)

                    if ci_values is not None:
                        ci_metrics = ci_list[idx]
                        if ci_metrics is None:
                            ci_values.append(np.nan)
                        else:
                            if metric_key == 'malicious_na_selection_rate':
                                ci_values.append(ci_metrics['malicious_na_selection_rate'] * 100)
                            elif metric_key == 'avg_delay_level':
                                ci_values.append(ci_metrics['avg_delay_level'])
                            elif metric_key == 'reputation_change':
                                ci_values.append(ci_metrics['reputation_change'])
                            elif metric_key == 'avg_success_rate':
                                ci_values.append(ci_metrics['avg_success_rate'] * 100)

                if not y_values:
                    continue

                display_name = display_names.get(strategy_name, strategy_name.replace('_', ' ').title())
                color = strategy_colors.get(strategy_name)

                line, = ax.plot(
                    x_values[:len(y_values)],
                    y_values,
                    marker=strategy_markers.get(strategy_name, 'o'),
                    linewidth=2,
                    label=display_name,
                    color=color
                )
                legend_handles[display_name] = line

                if ci_values is not None:
                    y_arr = np.array(y_values, dtype=float)
                    ci_arr = np.array(ci_values, dtype=float)
                    mask = np.isfinite(y_arr) & np.isfinite(ci_arr)
                    if np.any(mask):
                        x_arr = np.array(x_values[:len(y_values)], dtype=float)
                        lower = y_arr - ci_arr
                        upper = y_arr + ci_arr
                        ax.fill_between(
                            x_arr,
                            lower,
                            upper,
                            where=mask,
                            interpolate=True,
                            color=color,
                            alpha=0.15,
                            linewidth=0
                        )

            if legend_handles:
                if metric_key == 'malicious_na_selection_rate':
                    ax.legend(list(legend_handles.values()), list(legend_handles.keys()), loc='upper left', fontsize=legend_fontsize)
                else:
                    ax.legend(list(legend_handles.values()), list(legend_handles.keys()), fontsize=legend_fontsize)

            if metric_key in ('avg_success_rate', 'malicious_na_selection_rate'):
                ax.set_ylim(0, 100)

            xtick_values = list(range(0, 55, 5))
            ax.set_xlabel('Malicious CA Ratio (%)', fontsize=label_fontsize + 4, fontweight='normal')
            ax.set_xticks(xtick_values)
            ax.set_xticklabels([f"{v}" for v in xtick_values], fontsize=tick_fontsize)
            ax.tick_params(axis='both', labelsize=tick_fontsize, labelbottom=True)
            ax.set_xlim(0, 50)

            plt.tight_layout()
            chart_file = comparison_dir / f'slidewindow_ablation_{metric_key}.pdf'
            plt.savefig(chart_file, bbox_inches='tight')
            plt.close(fig)
            print(f"generated charts: {chart_file}")
            generated_any = True

        if not generated_any:
            print("warning: not foundtime sliding-window ablation comparisonexperimentdata (requires strategies to contain drl_full / drl_ablation_no_slidewindow)")

        return generated_any

    def _plot_comparison_table_from_data(self, comparison_dir):
        # Implementation note.
        strategy_data = self.data.get('strategies', {})
        if not strategy_data:
            return

        display_names = {
            'random': 'Random',
            'weighted': 'Weighted',
            'lints': 'LinTS',
            'round_robin': 'Round_Robin',
            'reputation': 'Reputation',
            'psg': 'PSG',
            'ga': 'GA',
            'tm': 'TM',
            'ddqn': 'DRL-DPKI',
            'selector_only': 'Selector-only',
            'rdrs_selector': 'RDRS + Selector',
            'scheduler_selector': 'SP-HMARL'
        }
        json_display_names = self.test_info.get('strategy_display_names', {})
        if isinstance(json_display_names, dict):
            display_names.update({
                str(name): str(label)
                for name, label in json_display_names.items()
                if label is not None
            })
        display_names['scheduler_selector'] = 'SP-HMARL'

        final_table_data = []
        for strategy_name, data in strategy_data.items():
            if not data or not data.get('metrics'):
                continue
            final_metrics = data['metrics'][-1]
            if final_metrics is None:
                continue
            final_table_data.append({
                'Strategy Name': display_names.get(strategy_name, strategy_name.replace('_', ' ').title()),
                'Malicious NA Selections': final_metrics['malicious_na_selection_count'],
                'Malicious NA Rate': f"{final_metrics['malicious_na_selection_rate']:.1%}",
                'Average latency level': f"{final_metrics['avg_delay_level']:.3f}",
                'Reputation Change': f"{final_metrics['reputation_change']:+.1f}",
                'Average Success Rate': f"{final_metrics['avg_success_rate']:.1%}"
            })

        if final_table_data:
            self._plot_comparison_table(final_table_data, comparison_dir, self.n_time_points, self.n_na, self.seed)

    def _plot_comparison_table(self, table_data, comparison_dir, n_time_points, n_na, seed):
        # Visualization handling.
        if not table_data:
            print(" No available data to generate comparison table")
            return False

        # Visualization handling.
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.axis('tight')
        ax.axis('off')

        # Implementation note.
        headers = ['Strategy Name', 'Malicious NA Selections', 'Malicious NA Rate', 'Average latency level', 'Reputation Change', 'Average Success Rate']
        cell_data = []

        for row in table_data:
            cell_data.append([
                row['Strategy Name'],
                str(row['Malicious NA Selections']),
                row['Malicious NA Rate'],
                row['Average latency level'],
                row['Reputation Change'],
                row['Average Success Rate']
            ])

        # Implementation note.
        table = ax.table(cellText=cell_data,
                        colLabels=headers,
                        cellLoc='center',
                        loc='center')

        # Implementation note.
        table.auto_set_font_size(False)
        table.set_fontsize(16)
        table.scale(1.2, 2)

        # Implementation note.
        for i in range(len(headers)):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')

        for i in range(1, len(cell_data) + 1):
            for j in range(len(headers)):
                if i % 2 == 0:
                    table[(i, j)].set_facecolor('#F5F5F5')
                else:
                    table[(i, j)].set_facecolor('#FFFFFF')

                # Implementation note.
                if j == 4:  # Reputation update.
                    change_str = cell_data[i-1][j]
                    if '+' in change_str:
                        table[(i, j)].set_facecolor('#E8F5E8')
                    elif '-' in change_str:
                        table[(i, j)].set_facecolor('#FFE8E8')

        # Implementation note.
        title = f'Strategy Comparison Summary\n'
        title += f'NA Count: {n_na}, Time Points: {n_time_points}, Seed: {seed}\n'
        title += f'Test Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'
        plt.title(title, fontsize=20, fontweight='bold', pad=20)

        table_file = comparison_dir / 'comparison_table.png'
        plt.savefig(table_file, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Generated table: {table_file}")
        return True

    def _plot_drl_cold_warm_charts(self, results, malicious_counts, comparison_dir, n_na):
        # Visualization handling.

        if not results or not malicious_counts:
             print("wrong: missingDRLmessagewarm startplotting data")
             return

        axis_configs = {
            'malicious_na_selection_rate': {
                'title': '',
                'ylabel': 'Malicious CA\nSelection Rate (%)'
            },
            'avg_delay_level': {
                'title': '',
                'ylabel': 'Average latency level'
            },
            'reputation_change': {
                'title': '',
                'ylabel': 'Reputation Delta'
            },
            'avg_success_rate': {
                'title': '',
                'ylabel': 'Success Rate (%)'
            }
        }

        ratio_values = [count / n_na * 100 for count in malicious_counts]
        x_values = ratio_values

        display_names = {
            'cold': 'Cold Start',
            'warm': 'Warm Start'
        }

        colors = {
            'cold': '#1f77b4',  # blue
            'warm': '#ff7f0e'   # orange
        }

        markers = {
            'cold': 'o',  # circle
            'warm': '^'   # triangle_up
        }

        # Times New Roman and vector fonts
        plt.rcParams.update({
            'font.family': ['Times New Roman', 'serif'],
            'font.serif': ['Times New Roman', 'Times', 'serif'],
            'font.size': 18,
            'axes.titlesize': 20,
            'axes.labelsize': 18,
            'xtick.labelsize': 16,
            'ytick.labelsize': 16,
            'legend.fontsize': 14,
            'pdf.fonttype': 42,
            'ps.fonttype': 42,
        })

        for metric_key, axis_cfg in axis_configs.items():
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.set_title(axis_cfg['title'], fontsize=20)
            ax.set_ylabel(axis_cfg['ylabel'], fontsize=18)
            ax.grid(True, linestyle='--', alpha=0.3)

            legend_handles = {}

            for mode_key in ['cold', 'warm']:
                metrics_list = results.get(mode_key, {}).get('metrics', [])
                if not metrics_list:
                    continue

                y_values = []
                for metrics in metrics_list:
                    if metrics is None:
                        y_values.append(np.nan)
                    else:
                        if metric_key == 'malicious_na_selection_rate':
                            y_values.append(metrics['malicious_na_selection_rate'] * 100)
                        elif metric_key == 'avg_delay_level':
                            y_values.append(metrics['avg_delay_level'])
                        elif metric_key == 'reputation_change':
                            y_values.append(metrics['reputation_change'])
                        elif metric_key == 'avg_success_rate':
                            y_values.append(metrics['avg_success_rate'] * 100)

                if not y_values:
                    continue

                line, = ax.plot(
                    x_values[:len(y_values)],
                    y_values,
                    marker=markers.get(mode_key, 'o'),
                    linewidth=2,
                    label=display_names.get(mode_key, mode_key.title()),
                    color=colors.get(mode_key)
                )
                legend_handles[mode_key] = line

            if legend_handles:
                ax.legend(list(legend_handles.values()), [display_names[k] for k in legend_handles.keys()], fontsize=16)

            if metric_key in ('avg_success_rate', 'malicious_na_selection_rate'):
                ax.set_ylim(0, 100)

            # Implementation note.
            xtick_values = list(range(0, 55, 5))
            ax.set_xlabel('Malicious CA Ratio (%)', fontsize=18)
            ax.set_xticks(xtick_values)
            ax.set_xticklabels([f"{v}" for v in xtick_values], fontsize=16)
            ax.tick_params(axis='both', labelsize=16, labelbottom=True)
            ax.set_xlim(0, 50)

            plt.tight_layout()
            chart_file = comparison_dir / f'drl_cold_warm_{metric_key}.pdf'
            plt.savefig(chart_file, bbox_inches='tight')
            plt.close(fig)
            print(f"generated charts: {chart_file}")

# --- Counterfactual ablation plots ---

ABLATION_MODULE_NAMES_MAP = {0: 'T', 1: 'S'}
ABLATION_MODULE_LABELS = {
    'T': 'Taint-memory',
    'S': 'Scheduler Module',
}
ABLATION_MODULE_SIDE = {'T': 'inference', 'S': 'inference'}
ABLATION_SWCS_WEIGHTS = {'w_sec': 0.5, 'w_perf': 0.3, 'w_delay': 0.2}
ABLATION_RESULT_STRATEGY = 'scheduler_selector'


def _ablation_config_caption() -> str:
    """Footnote for figures: meaning of 2-bit config IDs (e.g. 00, 11). English only."""
    return (
        "Config ID: two bits left-to-right T,S — "
        "T: historical taint-memory; "
        "S: scheduler module. "
        "Each bit 0=off, 1=on. Examples: 00=all off; 11=all on; 10=taint-memory on, scheduler off."
    )


def _ablation_incremental_caption() -> str:
    return (
        "Marginal gain: SWCS(module on) - SWCS(same setting with module off), "
        "averaged over valid paired configurations.\n"
        + _ablation_config_caption()
    )


def _darken_rgba(rgba, factor: float):
    """Darken an (R,G,B,A) color toward black; ``factor`` in (0, 1]."""
    t = tuple(rgba)
    r = float(t[0])
    g = float(t[1])
    b = float(t[2])
    a = float(t[3]) if len(t) > 3 else 1.0
    f = float(factor)
    return (max(0.0, min(1.0, r * f)), max(0.0, min(1.0, g * f)), max(0.0, min(1.0, b * f)), a)


def _ablation_boxplot_footnote(n_repeats: int, pct_slice: int) -> str:
    """Compact figure note for publication-style Scheduler-Selector metric boxplots."""
    nr = int(n_repeats) if n_repeats else 0
    rep_part = (
        f"Each box uses up to {nr} independent stochastic evaluation repeats "
        if nr > 0
        else "Each box reflects available independent evaluation repeats "
    )
    return (
        rep_part
        + f"(malicious CA fraction {pct_slice}%). "
        "Boxes: quartiles; median: horizontal rule; whiskers: most extreme points within ±1.5×IQR (Tukey). "
        "Jittered markers: every repeat (horizontal offset for visibility only). "
        "Each ablation id uses a distinct color. "
        "TS: bit1=T (taint-memory), bit2=S (scheduler module; off uses Selector-only)."
    )


def _compute_swcs(metrics, weights=None):
    w = weights or ABLATION_SWCS_WEIGHTS
    return (w['w_sec'] * (1.0 - float(metrics.get('malicious_na_selection_rate', 0)))
            + w['w_perf'] * float(metrics.get('avg_success_rate', 0))
            + w['w_delay'] * (1.0 - float(metrics.get('avg_delay_level', 0))))


def _ablation_parse_config(cid):
    if not (isinstance(cid, str) and len(cid) == 2 and all(c in '01' for c in cid)):
        raise ValueError(f"Invalid ablation config id {cid!r} (expected 2-char TS)")
    return {ABLATION_MODULE_NAMES_MAP[i]: cid[i] == '1' for i in range(2)}


def run_ablation_plots(ablation_dir: str) -> bool:
    """Generate heatmaps and stats from ablation experiment results.

    Returns True on success, False if manifest missing or nothing to plot.
    """
    base = Path(ablation_dir)
    manifest_path = base / 'ablation_manifest.json'
    if not manifest_path.exists():
        print(f"Error: manifest not found: {manifest_path}. Run ablation eval or set --ablation-dir.")
        return False

    with open(manifest_path) as f:
        manifest = json.load(f)

    meta = manifest.get('experiment_meta', {})
    swcs_weights = meta.get('swcs_weights', ABLATION_SWCS_WEIGHTS)
    malicious_ratios = meta.get('malicious_ratios', [0.1, 0.2, 0.3, 0.4])
    n_na = meta.get('n_na', 20)
    malicious_counts = [int(round(n_na * r)) for r in malicious_ratios]

    configs_data = manifest.get('configs', {})
    completed_configs = sorted(
        cid for cid, info in configs_data.items() if info.get('eval_status') == 'completed'
    )
    # Drop legacy 3/4-bit folder names; only 2-bit TS is supported for Scheduler-Selector ablation.
    completed_configs = [
        cid for cid in completed_configs
        if isinstance(cid, str) and len(cid) == 2 and all(ch in '01' for ch in cid)
    ]

    if not completed_configs:
        print(
            "No completed 2-bit TS ablation configs in manifest "
            "(legacy entries ignored). Run ablation eval for 00..11."
        )
        return False

    # Sync malicious ratios from eval JSON (manifest may be older than eval grid, e.g. 50% row).
    for _cid in completed_configs:
        _p = base / _cid / 'eval' / 'comparison_results.json'
        if _p.exists():
            with open(_p) as _f:
                _sample = json.load(_f)
            _counts = _sample.get('malicious_counts', [])
            _n = int(_sample.get('test_info', {}).get('n_na', n_na))
            if _counts:
                malicious_counts = [int(x) for x in _counts]
                malicious_ratios = [float(mc) / float(_n) for mc in malicious_counts]
                n_na = _n
            break

    config_swcs = {}
    config_metrics_raw = {}
    config_metrics_repeats = {}

    for cid in completed_configs:
        eval_file = base / cid / 'eval' / 'comparison_results.json'
        if not eval_file.exists():
            continue
        with open(eval_file) as f:
            data = json.load(f)

        strategy_block = data.get('strategies', {}).get(ABLATION_RESULT_STRATEGY, {})
        strategy_metrics = strategy_block.get('metrics', [])
        strategy_by_repeat = strategy_block.get('metrics_by_repeat', [])
        data_malicious_counts = data.get('malicious_counts', [])

        swcs_by_ratio = {}
        raw_by_ratio = {}
        repeats_by_ratio = {}
        for mc, ratio in zip(malicious_counts, malicious_ratios):
            if mc in data_malicious_counts:
                idx = data_malicious_counts.index(mc)
                if idx < len(strategy_metrics) and strategy_metrics[idx] is not None:
                    m = strategy_metrics[idx]
                    swcs_by_ratio[ratio] = _compute_swcs(m, swcs_weights)
                    raw_by_ratio[ratio] = m
                    if idx < len(strategy_by_repeat) and strategy_by_repeat[idx]:
                        repeats_by_ratio[ratio] = strategy_by_repeat[idx]
        config_swcs[cid] = swcs_by_ratio
        config_metrics_raw[cid] = raw_by_ratio
        config_metrics_repeats[cid] = repeats_by_ratio

    charts_dir = base / 'charts'
    charts_dir.mkdir(parents=True, exist_ok=True)

    _plot_absolute_heatmap(completed_configs, malicious_ratios, config_swcs, charts_dir)
    _plot_incremental_heatmap(completed_configs, malicious_ratios, config_swcs, charts_dir)
    _plot_ablation_metric_boxplots(
        completed_configs,
        malicious_ratios,
        config_metrics_raw,
        config_metrics_repeats,
        charts_dir,
    )
    _run_significance_tests(completed_configs, malicious_ratios, config_swcs, config_metrics_raw, base)

    print(f"\n Ablation charts saved to {charts_dir}")
    print(f" Stats saved to {base / 'stats'}")
    return True


def _plot_absolute_heatmap(configs, ratios, swcs_data, out_dir):
    """Absolute performance heatmap: rows=configs, cols=malicious ratios, color=SWCS."""
    matrix = []
    annot = []
    for cid in configs:
        row = []
        annot_row = []
        for r in ratios:
            val = swcs_data.get(cid, {}).get(r, np.nan)
            row.append(val)
            annot_row.append(f'{val:.3f}' if not np.isnan(val) else '')
        matrix.append(row)
        annot.append(annot_row)

    matrix = np.array(matrix, dtype=float)
    col_labels = [f'{int(r*100)}%' for r in ratios]

    with plt.rc_context(_times_new_roman_rc()):
        fig, ax = plt.subplots(figsize=(max(6, len(ratios) * 1.5 + 2), max(6, len(configs) * 0.45 + 2)))
        im = ax.imshow(matrix, aspect='auto', cmap='RdYlGn', vmin=np.nanmin(matrix) * 0.95,
                       vmax=np.nanmax(matrix) * 1.02)

        ax.set_xticks(range(len(col_labels)))
        ax.set_xticklabels(col_labels)
        ax.set_yticks(range(len(configs)))
        ax.set_yticklabels(configs, fontsize=9)
        ax.set_xlabel('Malicious CA ratio (%)')
        ax.set_ylabel('Ablation config ID')
        ax.set_title('Absolute Performance (SWCS)')

        for i in range(len(configs)):
            for j in range(len(ratios)):
                if annot[i][j]:
                    ax.text(j, i, annot[i][j], ha='center', va='center', fontsize=8,
                            color='white' if matrix[i, j] < np.nanmedian(matrix) else 'black')

        fig.colorbar(im, ax=ax, label='SWCS', shrink=0.8)
        fig.tight_layout(rect=[0, 0.14, 1, 0.98])
        fig.text(0.5, 0.01, _ablation_config_caption(), ha='center', va='bottom', fontsize=8,
                 transform=fig.transFigure)
        fig.savefig(str(out_dir / 'absolute_performance_heatmap.png'), dpi=200, bbox_inches='tight')
        fig.savefig(str(out_dir / 'absolute_performance_heatmap.pdf'), bbox_inches='tight')
        plt.close(fig)
    print(f"  Saved absolute_performance_heatmap")


def _plot_incremental_heatmap(configs, ratios, swcs_data, out_dir):
    """Incremental contribution heatmap: rows=modules (T,S), cols=malicious ratios."""
    modules = ['T', 'S']

    gain_matrix = np.zeros((len(modules), len(ratios)), dtype=float)
    std_matrix = np.zeros((len(modules), len(ratios)), dtype=float)

    for m_idx, mod in enumerate(modules):
        bit_pos = m_idx
        for r_idx, ratio in enumerate(ratios):
            gains = []
            for cid in configs:
                if cid[bit_pos] == '1':
                    partner = list(cid)
                    partner[bit_pos] = '0'
                    partner_id = ''.join(partner)
                    val_with = swcs_data.get(cid, {}).get(ratio, np.nan)
                    val_without = swcs_data.get(partner_id, {}).get(ratio, np.nan)
                    if not (np.isnan(val_with) or np.isnan(val_without)):
                        gains.append(val_with - val_without)
            if gains:
                gain_matrix[m_idx, r_idx] = float(np.mean(gains))
                std_matrix[m_idx, r_idx] = float(np.std(gains, ddof=1)) if len(gains) > 1 else 0.0

    col_labels = [f'{int(r*100)}%' for r in ratios]
    row_labels = [f'{mod} ({ABLATION_MODULE_LABELS[mod]})' for mod in modules]

    with plt.rc_context(_times_new_roman_rc()):
        fig, ax = plt.subplots(figsize=(max(6, len(ratios) * 1.8 + 2), 3.8))
        vabs = max(abs(np.nanmin(gain_matrix)), abs(np.nanmax(gain_matrix)), 0.01)
        im = ax.imshow(gain_matrix, aspect='auto', cmap='RdYlGn', vmin=-vabs, vmax=vabs)

        ax.set_xticks(range(len(col_labels)))
        ax.set_xticklabels(col_labels)
        ax.set_yticks(range(len(modules)))
        ax.set_yticklabels(row_labels, fontsize=9)
        ax.set_xlabel('Malicious CA ratio (%)')
        ax.set_ylabel('Module')
        ax.set_title('Incremental Contribution (Marginal SWCS Gain)')

        for i in range(len(modules)):
            for j in range(len(ratios)):
                val = gain_matrix[i, j]
                s = std_matrix[i, j]
                txt = f'{val:+.3f}\n±{s:.3f}' if s > 0 else f'{val:+.3f}'
                ax.text(j, i, txt, ha='center', va='center', fontsize=7,
                        color='white' if abs(val) > vabs * 0.6 else 'black')

        fig.colorbar(im, ax=ax, label='SWCS Gain', shrink=0.8)
        fig.tight_layout(rect=[0, 0.18, 1, 0.98])
        fig.text(0.5, 0.01, _ablation_incremental_caption(), ha='center', va='bottom', fontsize=7,
                 transform=fig.transFigure)
        fig.savefig(str(out_dir / 'incremental_contribution_heatmap.png'), dpi=200, bbox_inches='tight')
        fig.savefig(str(out_dir / 'incremental_contribution_heatmap.pdf'), bbox_inches='tight')
        plt.close(fig)
    print(f"  Saved incremental_contribution_heatmap")


def _plot_ablation_metric_boxplots(configs, ratios, raw_data, repeats_data, out_dir):
    """Boxplots of Scheduler-Selector sub-metrics across evaluation repeats.

    Expects ``strategies.scheduler_selector.metrics_by_repeat`` from ablation eval
    (main.py). If missing, falls back to the aggregated mean as a single-point distribution.

    If 50% malicious ratio is missing in data, falls back to the closest ratio in ``ratios``.
    """
    metric_keys = [
        'malicious_na_selection_rate',
        'avg_success_rate',
        'avg_delay_level',
        'reputation_change',
    ]
    metric_panel_titles = [
        'Malicious CA selection rate',
        'Average success rate',
        'Average latency level',
        'Reputation Delta',
    ]
    percent_metric_keys = {'malicious_na_selection_rate', 'avg_success_rate', 'avg_delay_level'}

    target_ratio = 0.5
    if target_ratio not in ratios:
        if ratios:
            target_ratio = min(ratios, key=lambda r: abs(float(r) - 0.5))
            print(
                f"  [ablation_metric_boxplots] No exact 50% malicious ratio in data; "
                f"using {int(round(float(target_ratio) * 100))}% instead. "
                f"Re-run ablation eval with 0.50 in main.py for 50% slice."
            )
        else:
            print("  [ablation_metric_boxplots] No malicious ratios; skipping boxplots.")
            return

    pct = int(round(float(target_ratio) * 100))
    repeats_data = repeats_data or {}

    # Sample size (repeat count) inferred from available per-repeat metrics.
    n_repeats_inferred = 0
    for cid in configs:
        rows = (repeats_data.get(cid) or {}).get(target_ratio)
        if rows:
            n_repeats_inferred = max(n_repeats_inferred, len(rows))

    n_cfg = max(len(configs), 1)
    # ~double-column readable width for metric panels (inches).
    fig_w = max(12.4, min(20.5, 2.95 * len(metric_keys) + max(7.8, n_cfg * 0.92)))
    fig_h = max(4.2, min(7.8, n_cfg * 0.52 + 2.95))

    # Publication-oriented Matplotlib overrides (localized to this figure).
    axis_label_fs = 16.5
    tick_label_fs = 12.5

    pub_rc = {
        **_times_new_roman_rc(),
        'font.size': 9.5,
        'axes.titlesize': 10,
        'axes.titleweight': 'normal',
        'axes.labelsize': axis_label_fs,
        'axes.labelweight': 'normal',
        'xtick.labelsize': tick_label_fs,
        'ytick.labelsize': tick_label_fs,
        'legend.fontsize': 9,
        'axes.linewidth': 0.9,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'lines.linewidth': 1.0,
        'grid.linewidth': 0.55,
        'grid.alpha': 0.32,
        'figure.dpi': 120,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    }

    used_mean_fallback = False
    axes_list = []

    accent_median = '#0D1117'

    x = np.arange(len(configs), dtype=float)
    box_width = min(0.58, max(0.36, 0.78 / max(n_cfg, 1)))

    # One distinct color per ablation config (Set2 has up to 8 named colors; tab10 fallback for more).
    _cmap_box = plt.colormaps.get_cmap('Set2' if n_cfg <= 8 else 'tab10')
    _box_colors = [_cmap_box(i / max(n_cfg, 1)) for i in range(n_cfg)]

    def _series_for_metric(mkey):
        nonlocal used_mean_fallback
        scale = 100.0 if mkey in percent_metric_keys else 1.0
        series_list = []
        for cid in configs:
            rows = (repeats_data.get(cid) or {}).get(target_ratio)
            if rows and len(rows) > 0:
                arr = np.array([float(r.get(mkey, 0.0)) for r in rows], dtype=float) * scale
            else:
                used_mean_fallback = True
                m = raw_data.get(cid, {}).get(target_ratio)
                v = float(m.get(mkey, 0.0)) * scale if m else 0.0
                arr = np.array([v], dtype=float)
            series_list.append(arr[np.isfinite(arr)])
        return series_list

    def _draw_metric_boxplot(ax, mkey, panel_title, show_xlabel: bool):
        # Same jitter pattern in every panel when repeat counts match (easier cross-panel read).
        rng_pts = np.random.default_rng(7913)
        series_list = _series_for_metric(mkey)

        bp = ax.boxplot(
            series_list,
            positions=x,
            widths=box_width,
            patch_artist=True,
            manage_ticks=False,
            showfliers=False,
            whis=1.5,
            medianprops={'color': accent_median, 'linewidth': 1.45},
            whiskerprops={'color': '#4A5568', 'linewidth': 0.95, 'linestyle': '-'},
            capprops={'color': '#4A5568', 'linewidth': 0.95},
        )

        for bi, patch in enumerate(bp['boxes']):
            fc = _box_colors[bi]
            patch.set_facecolor(fc)
            patch.set_alpha(0.88)
            patch.set_edgecolor(_darken_rgba(fc, 0.62))
            patch.set_linewidth(1.0)

        # Overlay every repeat as a jittered point (same hue as its box).
        for bi, xi in enumerate(x):
            arr = series_list[bi]
            if arr.size == 0:
                continue
            fc = _box_colors[bi]
            ec = _darken_rgba(fc, 0.45)
            jitter = (rng_pts.random(arr.size) - 0.5) * box_width * 0.52
            ax.scatter(
                xi + jitter,
                arr,
                s=21,
                c=[fc],
                edgecolors=[ec],
                linewidths=0.55,
                alpha=0.92,
                zorder=6,
                clip_on=False,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(configs, rotation=40, ha='right', fontsize=tick_label_fs)
        if show_xlabel:
            ax.set_xlabel(
                'Counterfactual ablation id (bits: TS)',
                fontsize=axis_label_fs,
                labelpad=8,
            )

        ylabel = f'{panel_title} (%)' if mkey in percent_metric_keys else panel_title
        ax.set_ylabel(ylabel, fontsize=axis_label_fs, labelpad=9)
        ax.tick_params(axis='y', which='major', labelsize=tick_label_fs)

        flat = np.concatenate([s for s in series_list if s.size]) if series_list else np.array([])
        if flat.size:
            if mkey in percent_metric_keys:
                ymax = float(np.nanmax(flat)) * 1.10
                ax.set_ylim(0.0, max(10.0, ymax))
            else:
                ymin = float(np.nanmin(flat))
                ymax = float(np.nanmax(flat))
                span = max(1.0, ymax - ymin)
                ax.set_ylim(ymin - 0.10 * span, ymax + 0.10 * span)
        else:
            ax.set_ylim(0.0, 100.0 if mkey in percent_metric_keys else 1.0)

        ax.yaxis.set_major_formatter(FuncFormatter(lambda yv, _pos: f'{yv:.0f}'))
        ax.grid(axis='y', linestyle='--', color='#BFC5CE', linewidth=plt.rcParams['grid.linewidth'],
                alpha=float(plt.rcParams['grid.alpha']), zorder=0)
        ax.set_axisbelow(True)

    with plt.rc_context(pub_rc):
        fig, axes = plt.subplots(
            1, len(metric_keys),
            figsize=(fig_w, fig_h),
            sharey=False,
            constrained_layout=False,
        )
        if len(metric_keys) == 1:
            axes = [axes]
        axes_list = list(axes)

        for panel_i, ax in enumerate(axes_list):
            mkey = metric_keys[panel_i]
            pt = metric_panel_titles[panel_i]
            _draw_metric_boxplot(ax, mkey, pt, show_xlabel=(panel_i == 1))

        rep_note = (
            f' ({n_repeats_inferred} independent stochastic repeats per configuration).'
            if n_repeats_inferred > 0
            else ''
        )
        fig.suptitle(
            f'SP-HMARL metrics at malicious CA fraction {pct}% (by ablation){rep_note}',
            fontsize=11,
            weight='bold',
            y=1.015,
            ha='center',
            va='baseline',
        )

        foot = _ablation_boxplot_footnote(n_repeats_inferred, pct)
        fig.text(
            0.50, 0.02,
            foot,
            ha='center',
            va='top',
            fontsize=6.85,
            transform=fig.transFigure,
            linespacing=1.42,
            color='#2D3748',
        )

        plt.tight_layout(rect=[0, 0.16, 1, 0.90], pad=1.05, h_pad=1.9, w_pad=1.5)

        out_png = out_dir / 'ablation_metric_boxplots.png'
        out_pdf = out_dir / 'ablation_metric_boxplots.pdf'
        fig.savefig(str(out_png), bbox_inches='tight', pad_inches=0.03)
        fig.savefig(str(out_pdf), bbox_inches='tight', pad_inches=0.03)
        plt.close(fig)

        split_outputs = []
        for mkey, pt in zip(metric_keys, metric_panel_titles):
            fig_single, ax_single = plt.subplots(figsize=(max(4.8, n_cfg * 1.05 + 2.2), 4.2))
            _draw_metric_boxplot(ax_single, mkey, pt, show_xlabel=True)
            fig_single.tight_layout(rect=[0, 0.02, 1, 0.98], pad=1.05)
            safe_key = mkey.replace('malicious_na_selection_rate', 'malicious_selection_rate')
            out_single = out_dir / f'ablation_metric_boxplot_{safe_key}.pdf'
            fig_single.savefig(str(out_single), bbox_inches='tight', pad_inches=0.03)
            plt.close(fig_single)
            split_outputs.append(out_single.name)

    if used_mean_fallback:
        print(
            "  [ablation_metric_boxplots] Some configs lack strategies.scheduler_selector.metrics_by_repeat "
            "(legacy eval JSON); used aggregated mean only. Re-run ablation eval for real boxes."
        )

    print(f"  Saved ablation_metric_boxplots (malicious {pct}%) -> ablation_metric_boxplots.png/pdf")
    print(f"  Saved split ablation metric boxplots -> {', '.join(split_outputs)}")


def _run_significance_tests(configs, ratios, swcs_data, raw_data, base_dir):
    """Save SWCS deltas between 00 (baseline), 11 (full), and available TS configs."""
    from scipy import stats as sp_stats

    stats_dir = base_dir / 'stats'
    stats_dir.mkdir(parents=True, exist_ok=True)

    results = {'pairs': [], 'meta': {'configs': configs, 'ratios': ratios}}

    baseline = '00'
    full = '11'
    comparisons = []

    if baseline in configs and full in configs:
        comparisons.append((baseline, full))
    for cid in configs:
        if cid != baseline and cid in configs:
            comparisons.append((baseline, cid))

    for cid_a, cid_b in comparisons:
        for ratio in ratios:
            vals_a = swcs_data.get(cid_a, {}).get(ratio)
            vals_b = swcs_data.get(cid_b, {}).get(ratio)
            if vals_a is None or vals_b is None:
                continue

            pair_entry = {
                'config_a': cid_a, 'config_b': cid_b,
                'ratio': ratio,
                'swcs_a': vals_a, 'swcs_b': vals_b,
                'delta': vals_b - vals_a,
            }

            raw_a = raw_data.get(cid_a, {}).get(ratio)
            raw_b = raw_data.get(cid_b, {}).get(ratio)
            if raw_a and raw_b:
                for mkey in ['malicious_na_selection_rate', 'avg_success_rate', 'avg_delay_level']:
                    pair_entry[f'{mkey}_a'] = float(raw_a.get(mkey, 0))
                    pair_entry[f'{mkey}_b'] = float(raw_b.get(mkey, 0))

            results['pairs'].append(pair_entry)

    out_path = stats_dir / 'significance_tests.json'
    with open(str(out_path), 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"  Saved significance_tests.json ({len(results['pairs'])} pairs)")


def _pick_latest_strategy_results_json(script_dir: Path) -> Optional[Path]:
    # Implementation note.
    strat_dir = script_dir / 'strategy_comparison'
    candidates = []
    for p in strat_dir.rglob('*_results.json'):
        if 'strategy_results' in p.parts:
            continue
        try:
            candidates.append((p.stat().st_mtime, p))
        except OSError:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _pick_default_ca_scale_results_json(script_dir: Path) -> Optional[Path]:
    # Selection logic.
    ca_base = script_dir / 'strategy_comparison' / 'ca_scale_sensitivity'
    default_path = ca_base / 'ca_scale_sensitivity_results_scheduler_selector.json'
    if default_path.is_file():
        return default_path

    candidates = []
    for p in ca_base.rglob('ca_scale_sensitivity_results*.json'):
        if 'strategy_results' in p.parts:
            continue
        try:
            candidates.append((p.stat().st_mtime, p))
        except OSError:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _pick_default_committee_size_results_json(script_dir: Path) -> Optional[Path]:
    # Selection logic.
    committee_base = script_dir / 'strategy_comparison' / 'committee_size_sensitivity'
    default_path = committee_base / 'committee_size_sensitivity_results_scheduler_selector.json'
    if default_path.is_file():
        return default_path

    candidates = []
    for p in committee_base.rglob('committee_size_sensitivity_results*.json'):
        if 'strategy_results' in p.parts:
            continue
        try:
            candidates.append((p.stat().st_mtime, p))
        except OSError:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _pick_default_attack_robustness_json(script_dir: Path) -> Optional[Path]:
    # Malicious-node handling.
    attack_base = script_dir / 'strategy_comparison' / 'attack_robustness'
    default_path = attack_base / 'attack_robustness_results.json'
    if default_path.is_file():
        return default_path

    candidates = []
    for p in attack_base.rglob('*attack*robustness*.json'):
        if 'strategy_results' in p.parts:
            continue
        try:
            candidates.append((p.stat().st_mtime, p))
        except OSError:
            continue
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def _select_general_result_json(script_dir: Path) -> Optional[str]:
    # Sliding-window update.
    print('\nSelect policy-comparison / DRL / slide-window or other experiment result JSON:')
    print('   1. automatically select strategy_comparison latest under *_results.json(skip strategy_results/)')
    print('   2. manual input JSON full path')
    print('   q. return to previous menu')

    while True:
        try:
            choice = input('\nplease enteroption (1-2 or q): ').strip().lower()
            if choice == 'q':
                return None
            if choice == '1':
                picked = _pick_latest_strategy_results_json(script_dir)
                if picked is None:
                    print('not foundavailable *_results.json,choose 2 to specify manually or run the experiment first.')
                    continue
                print(f'selected(message): {picked}')
                return str(picked.resolve())
            if choice == '2':
                raw = input('please enter JSON full file path: ').strip().strip('"\'')
                if not raw:
                    continue
                p = Path(raw).expanduser()
                if p.is_file():
                    print(f'selected: {p.resolve()}')
                    return str(p.resolve())
                print(f'file does not exist: {p}')
                continue
            print('invalid input,please enter 1,2 or q')
        except KeyboardInterrupt:
            print('\ncancelled')
            return None


def _interactive_select_ca_scale_json(script_dir: Path) -> Optional[str]:
    # Selection logic.
    picked = _pick_default_ca_scale_results_json(script_dir)
    if picked is not None:
        print(f'\n[CAscale sensitivity]automatically selected result JSON: {picked}')
        return str(picked.resolve())

    print('\n[CAscale sensitivity]not founddefaultresult JSON.')
    print('   1. manual input JSON full path')
    print('   q. return to previous menu')

    while True:
        try:
            choice = input('\nplease enteroption (1 or q): ').strip().lower()
            if choice == 'q':
                return None
            if choice == '1':
                raw = input('please enter JSON full file path: ').strip().strip('"\'')
                if not raw:
                    continue
                p = Path(raw).expanduser()
                if p.is_file():
                    print(f'selected: {p.resolve()}')
                    return str(p.resolve())
                print(f'file does not exist: {p}')
                continue
            print('invalid input,please enter 1 or q')
        except KeyboardInterrupt:
            print('\ncancelled')
            return None


def _interactive_select_committee_size_json(script_dir: Path) -> Optional[str]:
    # Selection logic.
    picked = _pick_default_committee_size_results_json(script_dir)
    if picked is not None:
        print(f'\n[committee scale sensitivity]automatically selected result JSON: {picked}')
        return str(picked.resolve())

    print('\n[committee scale sensitivity]not founddefaultresult JSON.')
    print('   1. manual input JSON full path')
    print('   q. return to previous menu')

    while True:
        try:
            choice = input('\nplease enteroption (1 or q): ').strip().lower()
            if choice == 'q':
                return None
            if choice == '1':
                raw = input('please enter JSON full file path: ').strip().strip('"\'')
                if not raw:
                    continue
                p = Path(raw).expanduser()
                if p.is_file():
                    print(f'selected: {p.resolve()}')
                    return str(p.resolve())
                print(f'file does not exist: {p}')
                continue
            print('invalid input,please enter 1 or q')
        except KeyboardInterrupt:
            print('\ncancelled')
            return None


def _interactive_select_attack_robustness_json(script_dir: Path) -> Optional[str]:
    # Malicious-node handling.
    picked = _pick_default_attack_robustness_json(script_dir)
    if picked is not None:
        print(f'\n[attack-type robustness]automatically selected result JSON: {picked}')
        return str(picked.resolve())

    print('\n[attack-type robustness]not founddefaultresult JSON.')
    print('   1. manual input JSON full path')
    print('   q. return to previous menu')

    while True:
        try:
            choice = input('\nplease enteroption (1 or q): ').strip().lower()
            if choice == 'q':
                return None
            if choice == '1':
                raw = input('please enter JSON full file path: ').strip().strip('"\'')
                if not raw:
                    continue
                p = Path(raw).expanduser()
                if p.is_file():
                    print(f'selected: {p.resolve()}')
                    return str(p.resolve())
                print(f'file does not exist: {p}')
                continue
            print('invalid input,please enter 1 or q')
        except KeyboardInterrupt:
            print('\ncancelled')
            return None


def run_interactive_chart_first(script_dir: Path, output_dir_arg: Optional[str]) -> None:
    # Visualization handling.
    general_json: Optional[str] = None

    menu_labels = [
        'Strategy comparison charts (Comparison Charts)',
        'Attack robustness charts (Attack Robustness)',
        'DRL cold/warm start charts (DRL Cold/Warm Charts)',
        'CA scale sensitivity experiment (CA Scale Sensitivity)',
        'Committee size sensitivity experiment (Committee Size Sensitivity)',
        'DRL slide-window ablation charts (DRL Slide Window Ablation Charts)',
        'Counterfactual ablation charts (Counterfactual Ablation)',
    ]

    def resolve_out(base_path: Optional[str]) -> Path:
        if output_dir_arg:
            p = Path(output_dir_arg)
            p.mkdir(parents=True, exist_ok=True)
            return p
        if base_path:
            return Path(base_path).resolve().parent
        return script_dir / 'strategy_comparison'

    ablation_default_dir = script_dir / 'strategy_comparison' / 'ablation_ci'

    while True:
        print("\n=== Available chart types ===")
        for i, label in enumerate(menu_labels, start=1):
            print(f"{i}. {label}")
        print("8. Generate all charts (Generate All)")
        print("q. exit (Exit)")

        try:
            choice = input("\nplease enterchoice number (Enter choice, q to exit): ").strip().lower()
        except KeyboardInterrupt:
            print("\nInterrupted by user")
            return
        if not choice:
            continue
        if choice == 'q':
            print("Exited")
            return
        try:
            choice_idx = int(choice)
        except ValueError:
            print("please entera valid numberor q exit")
            continue

        if choice_idx == 2:
            attack_path = _interactive_select_attack_robustness_json(script_dir)
            if attack_path is None:
                continue
            out = resolve_out(attack_path)
            print(f"output directory: {out}")
            plotter = ResultPlotter(attack_path)
            print(f"\ngenerating: {menu_labels[1]}...")
            plotter._plot_attack_robustness_charts(plotter.data, out)
            print("complete!")
            continue

        if choice_idx == 4:
            ca_path = _interactive_select_ca_scale_json(script_dir)
            if ca_path is None:
                continue
            out = resolve_out(ca_path)
            print(f"output directory: {out}")
            plotter = ResultPlotter(ca_path)
            print(f"\ngenerating: {menu_labels[3]}...")
            plotter._plot_ca_scale_sensitivity_charts(plotter.data, out)
            print("complete!")
            continue

        if choice_idx == 5:
            committee_path = _interactive_select_committee_size_json(script_dir)
            if committee_path is None:
                continue
            out = resolve_out(committee_path)
            print(f"output directory: {out}")
            plotter = ResultPlotter(committee_path)
            print(f"\ngenerating: {menu_labels[4]}...")
            plotter._plot_committee_size_sensitivity_charts(plotter.data, out)
            print("complete!")
            continue

        if choice_idx == 7:
            out = resolve_out(None)
            print(f"output directory: {out}")

            def _run_ablation_local(_unused_output_dir):
                print(f"\nAblation data directory: {ablation_default_dir}")
                ok = run_ablation_plots(str(ablation_default_dir))
                if not ok:
                    print(
                        "Hint: run the counterfactual ablation experiment in main.py first, or ensure "
                        f"{ablation_default_dir / 'ablation_manifest.json'} exists with completed eval entries."
                    )

            print(f"\ngenerating: {menu_labels[6]}...")
            _run_ablation_local(out)
            print("complete!")
            continue

        if choice_idx not in (1, 3, 6, 8):
            print("Invalid option; please try again")
            continue

        if general_json is None:
            g = _select_general_result_json(script_dir)
            if g is None:
                continue
            general_json = g

        plotter = ResultPlotter(general_json)
        out = resolve_out(general_json)
        out.mkdir(parents=True, exist_ok=True)
        print(f"output directory: {out}")
        actions = plotter._available_actions(out)

        if choice_idx == 8:
            print("\nGenerating all charts...")
            for action in actions:
                action['func'](*action['args'])
            print("allcomplete!")
            continue

        idx_map = {1: 0, 3: 2, 6: 5}
        action = actions[idx_map[choice_idx]]
        print(f"\ngenerating: {action['name']}...")
        action['func'](*action['args'])
        print("complete!")


def main():
    parser = argparse.ArgumentParser(description='Generate plots from experiment results')
    parser.add_argument('--file', type=str, required=False, help='Path to the results JSON file')
    parser.add_argument('--output', type=str, default=None, help='Directory to save plots (default: same as JSON file directory)')
    parser.add_argument('--ablation', action='store_true',
                       help='Generate ablation heatmaps from ablation_ci/ results')
    parser.add_argument('--ablation-dir', type=str, default=None,
                       help='Path to ablation_ci directory (default: strategy_comparison/ablation_ci)')
    parser.add_argument('--honest-condition-plots', action='store_true',
                       help='Generate only honest-CA conditional and Pareto figures')

    args = parser.parse_args()

    if args.ablation:
        ablation_dir = args.ablation_dir
        if ablation_dir is None:
            ablation_dir = str(Path(__file__).parent / 'strategy_comparison' / 'ablation_ci')
        if not run_ablation_plots(ablation_dir):
            sys.exit(1)
        return

    script_dir = Path(__file__).resolve().parent
    result_file = args.file
    if result_file is None:
        if sys.stdin.isatty():
            run_interactive_chart_first(script_dir, args.output)
            return
        else:
            default_dir = script_dir / 'strategy_comparison'
            candidates = []
            for p in default_dir.rglob('*_results.json'):
                if 'strategy_results' in p.parts:
                    continue
                try:
                    candidates.append((p.stat().st_mtime, p))
                except OSError:
                    continue
            if candidates:
                candidates.sort(key=lambda x: x[0], reverse=True)
                result_file = str(candidates[0][1].resolve())
                print(f'no file specified(non-interactive terminal):automatically selected latest *_results.json(skipped strategy_results/): {result_file}')
            else:
                print('wrong: no file specifiedand no available *_results.json')
                parser.print_help()
                sys.exit(1)

    if not os.path.exists(result_file):
        print(f"wrong: filenot found: {result_file}")
        sys.exit(1)

    output_dir = args.output
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(result_file))

    plotter = ResultPlotter(result_file)
    if args.honest_condition_plots:
        if not plotter._plot_honest_condition_charts(output_dir):
            sys.exit(1)
        return
    plotter.plot_all(output_dir)

if __name__ == "__main__":
    main()
