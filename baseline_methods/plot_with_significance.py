import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.ticker import FormatStrFormatter
from scipy.stats import wilcoxon
from pathlib import Path

# Load fonts
script_dir = Path(__file__).resolve().parent
font_dir = script_dir.parent / 'font'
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

label_fontsize = 18
tick_fontsize = 16
title_fontsize = 20
legend_fontsize = 14

plt.rcParams.update({
    'font.family': _plot_font_family,
    'font.serif': [_plot_font_family],
    'font.size': label_fontsize,
    'axes.titlesize': title_fontsize,
    'axes.labelsize': label_fontsize,
    'xtick.labelsize': tick_fontsize,
    'ytick.labelsize': tick_fontsize,
    'legend.fontsize': legend_fontsize,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.unicode_minus': False,
})

def plot_with_significance():
    json_path = script_dir / 'strategy_comparison' / 'honest_condition_ci' / 'comparison_results.json'
    output_dir = script_dir.parent / 'ww2' / 'w2_paper_assets_sig'
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {json_path}")
    with open(json_path) as f:
        data = json.load(f)

    malicious_counts = data['malicious_counts']
    n_na = data['test_info']['n_na']
    x_values = [count / n_na * 100 for count in malicious_counts]

    strategy_data = data['strategies']

    strategy_order = [
        'random', 'reputation', 'weighted', 'lints', 'psg', 'ddqn',
        'rdrs_selector', 'scheduler_selector'
    ]

    strategy_colors = {
        'random': '#1f77b4',
        'reputation': '#ff7f0e',
        'weighted': '#9467bd',
        'lints': '#7f7f7f',
        'psg': '#17becf',
        'ddqn': '#000000',
        'rdrs_selector': '#e41a1c',
        'scheduler_selector': '#1b9e77'
    }

    strategy_markers = {
        'random': 'o',
        'reputation': 's',
        'weighted': 'D',
        'lints': '>',
        'psg': 'X',
        'ddqn': 'd',
        'rdrs_selector': '*',
        'scheduler_selector': 'P'
    }

    display_names = {
        'random': 'Random',
        'weighted': 'Weighted',
        'lints': 'LinTS',
        'reputation': 'Reputation',
        'psg': 'PSG',
        'ddqn': 'DRL-DPKI',
        'rdrs_selector': 'RDRS + Selector',
        'scheduler_selector': 'SP-HMARL'
    }

    metrics = {
        'malicious_na_selection_rate': {
            'ylabel': 'Malicious CA\nSelection Rate (%)',
            'scale': 100.0,
            'ylim': (0, 100)
        },
        'avg_success_rate': {
            'ylabel': 'Success Rate (%)',
            'scale': 100.0,
            'ylim': (0, 100)
        },
        'avg_delay_level': {
            'ylabel': 'Average latency level',
            'scale': 1.0,
            'ylim': None
        }
    }

    # Extract repeat values for statistical tests
    ss_repeats = strategy_data['scheduler_selector']['metrics_by_repeat']
    ddqn_repeats = strategy_data['ddqn']['metrics_by_repeat']
    rdrs_repeats = strategy_data['rdrs_selector']['metrics_by_repeat']

    for metric_key, config in metrics.items():
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.grid(True, linestyle='--', alpha=0.3)

        scale = config['scale']
        legend_handles = {}

        # First, plot all strategies
        for name in strategy_order:
            if name not in strategy_data or strategy_data[name] is None:
                continue

            res = strategy_data[name]
            metrics_list = res.get('metrics', [])
            ci_list = res.get('metrics_ci95', [])

            y_values = []
            ci_values = []

            for idx, m in enumerate(metrics_list):
                if m is None:
                    y_values.append(np.nan)
                    ci_values.append(np.nan)
                else:
                    y_values.append(m[metric_key] * scale)
                    if ci_list and idx < len(ci_list) and ci_list[idx] is not None:
                        ci_values.append(ci_list[idx][metric_key] * scale)
                    else:
                        ci_values.append(0.0)

            display_name = display_names.get(name, name)
            color = strategy_colors.get(name)

            line, = ax.plot(
                x_values[:len(y_values)],
                y_values,
                marker=strategy_markers.get(name, 'o'),
                linewidth=2,
                label=display_name,
                color=color,
                zorder=3 if name == 'scheduler_selector' else 2
            )
            legend_handles[display_name] = line

            if ci_values:
                y_arr = np.array(y_values, dtype=float)
                ci_arr = np.array(ci_values, dtype=float)
                mask = np.isfinite(y_arr) & np.isfinite(ci_arr)
                if np.any(mask):
                    x_arr = np.array(x_values[:len(y_values)], dtype=float)
                    ax.fill_between(
                        x_arr,
                        y_arr - ci_arr,
                        y_arr + ci_arr,
                        where=mask,
                        interpolate=True,
                        color=color,
                        alpha=0.15,
                        linewidth=0,
                        zorder=1
                    )

        # Calculate Wilcoxon p-values for scheduler_selector vs ddqn
        # And scheduler_selector vs rdrs_selector
        # We will add asterisk above the scheduler_selector marker if significant against ddqn (our primary baseline)
        ss_y_vals = []
        ss_ci_vals = []
        ss_res = strategy_data['scheduler_selector']
        for idx, m in enumerate(ss_res.get('metrics', [])):
            if m is not None:
                ss_y_vals.append(m[metric_key] * scale)
                if ss_res.get('metrics_ci95') and idx < len(ss_res['metrics_ci95']) and ss_res['metrics_ci95'][idx] is not None:
                    ss_ci_vals.append(ss_res['metrics_ci95'][idx][metric_key] * scale)
                else:
                    ss_ci_vals.append(0.0)
            else:
                ss_y_vals.append(np.nan)
                ss_ci_vals.append(0.0)

        # Plot significance markers
        # Determine y limits for placing markers
        y_min, y_max = ax.get_ylim()
        if config['ylim'] is not None:
            ax.set_ylim(config['ylim'])
            y_min, y_max = config['ylim']
        
        y_range = y_max - y_min
        marker_offset = y_range * 0.04  # Position above the point or above CI

        for idx, x_val in enumerate(x_values):
            if idx >= len(ss_repeats) or idx >= len(ddqn_repeats):
                continue
            
            # Extract repeat values
            ss_vals = [r[metric_key] * scale for r in ss_repeats[idx]]
            ddqn_vals = [r[metric_key] * scale for r in ddqn_repeats[idx]]
            
            diff = np.array(ss_vals) - np.array(ddqn_vals)
            if np.all(diff == 0):
                p_val = 1.0
            else:
                _, p_val = wilcoxon(ss_vals, ddqn_vals)

            # Check significance
            sig_text = ""
            if p_val < 0.01:
                sig_text = "**"
            elif p_val < 0.05:
                sig_text = "*"

            if sig_text:
                # Place significance marker slightly above the point or the top of its CI band
                y_pos = ss_y_vals[idx] + ss_ci_vals[idx] + marker_offset
                
                # Boundary check to ensure it doesn't go off the plot
                if y_pos > y_max - y_range * 0.05:
                    y_pos = ss_y_vals[idx] - ss_ci_vals[idx] - marker_offset - y_range * 0.03
                
                ax.text(
                    x_val,
                    y_pos,
                    sig_text,
                    ha='center',
                    va='center',
                    color='#000000',
                    fontsize=20,
                    weight='bold',
                    zorder=5
                )

        # Add textbox to explain the significance symbols
        ax.text(
            0.95, 0.05, 
            '* p < 0.05, ** p < 0.01 (vs. DRL-DPKI)', 
            transform=ax.transAxes, 
            ha='right', 
            va='bottom', 
            fontsize=12, 
            color='#000000', 
            bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.85, ec='#d3d3d3')
        )

        ax.set_ylabel(config['ylabel'], fontsize=label_fontsize)
        ax.set_xlabel('Malicious CA Ratio (%)', fontsize=label_fontsize)
        
        if metric_key == 'avg_delay_level':
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

        # Set X-axis ticks
        xtick_values = list(range(0, 55, 5))
        ax.set_xticks(xtick_values)
        ax.set_xticklabels([f"{v}" for v in xtick_values], fontsize=tick_fontsize)
        ax.tick_params(axis='both', labelsize=tick_fontsize, labelbottom=True)
        ax.set_xlim(0, 50)

        # Legend ordering
        legend_display_order = [
            display_names.get(name, name)
            for name in strategy_order
            if display_names.get(name, name) in legend_handles
        ]
        legend_lines = [legend_handles[name] for name in legend_display_order]
        
        if metric_key == 'malicious_na_selection_rate':
            ax.legend(legend_lines, legend_display_order, loc='upper left', fontsize=legend_fontsize)
        else:
            ax.legend(legend_lines, legend_display_order, fontsize=legend_fontsize)

        plt.tight_layout()
        chart_file_pdf = output_dir / f'comparison_charts_{metric_key}.pdf'
        plt.savefig(chart_file_pdf, bbox_inches='tight')
        plt.close(fig)
        print(f"Generated significance plot: {chart_file_pdf}")

if __name__ == "__main__":
    plot_with_significance()
