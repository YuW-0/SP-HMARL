#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visualize NA performance test data.
Generates a performance analysis chart from the exported timing JSON.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import os


def load_performance_data(json_file):
    """Load performance data from a JSON file."""
    with open(json_file, 'r', encoding='utf-8') as f:
        return json.load(f)


def setup_chart_font():
    """Configure fonts for chart rendering."""
    fonts = ['DejaVu Sans', 'Arial', 'Microsoft YaHei']
    for font in fonts:
        try:
            plt.rcParams['font.sans-serif'] = [font]
            plt.rcParams['axes.unicode_minus'] = False
            break
        except Exception:
            continue


def create_performance_chart(data):
    """Create the performance curve chart."""
    setup_chart_font()

    rounds = data['rounds']
    round_numbers = data['roundNumbers']
    avg_na_times = data['avgNATimes']

    plt.figure(figsize=(12, 8))

    plt.plot(
        round_numbers,
        avg_na_times,
        marker='s',
        linewidth=1.8,
        markersize=6,
        label='Per-round average NA execution time',
        color='#2ca02c',
    )

    avg_na_execution_time = data['averages']['naTime']
    plt.axhline(
        y=avg_na_execution_time,
        color='#2ca02c',
        linestyle='--',
        linewidth=2,
        label=f'Average per-round execution time: {avg_na_execution_time:.2f}ms',
        alpha=0.8,
    )

    plt.xlabel('Round', fontsize=12, fontweight='bold')
    plt.ylabel('Time (ms)', fontsize=12, fontweight='bold')
    plt.title(f'NA Performance Test Results - {rounds} Rounds', fontsize=14, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.legend(loc='upper right', fontsize=10, framealpha=0.9)
    plt.xlim(0.5, rounds + 0.5)
    plt.ylim(0, max(avg_na_times) * 1.1)
    plt.xticks(range(1, rounds + 1))

    avg_data = data['averages']
    stats_text = f"""Average Statistics
Per-NA execution time: {avg_data['naTime']:.2f}ms
NA count: {data['naCount']}
Test rounds: {rounds}"""

    plt.text(
        0.02,
        0.98,
        stats_text,
        transform=plt.gca().transAxes,
        fontsize=9,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
    )

    plt.tight_layout()
    return plt


def main():
    """Run chart generation."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    json_file = os.path.join(script_dir, 'performance-data.json')

    if not os.path.exists(json_file):
        print(f"Error: data file not found: {json_file}")
        print("Run na-batch-rotation.js first to generate the data file.")
        return

    try:
        print("Loading performance data...")
        data = load_performance_data(json_file)

        print("Generating performance curve chart...")
        chart = create_performance_chart(data)

        output_file = os.path.join(script_dir, 'na_performance_chart.png')
        chart.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

        print(f"Performance curve chart generated: {output_file}")
        print(f"Chart contains {data['rounds']} rounds of test data.")
        print("The chart shows the NA execution-time curve and the average baseline.")

        # chart.show()
    except Exception as e:
        print(f"Error while generating chart: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()