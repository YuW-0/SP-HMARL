import json
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

# Load fonts
script_dir = Path(__file__).resolve().parent
font_dir = script_dir.parent.parent.parent / 'font'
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

def plot_trend():
    json_path = script_dir / 'results' / 'governance_gas_results.json'
    output_dir = script_dir.parent.parent.parent / 'ww2' / 'w2_paper_assets'
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {json_path}")
    with open(json_path) as f:
        data = json.load(f)

    # Extract dynamic k gas values
    k_values = [3, 5, 7, 9]
    gas_values = []
    
    raw_samples = data['rawSamples']
    for k in k_values:
        key = f'consistencyMarking_k{k}'
        samples = raw_samples[key]
        # Calculate mean
        mean_gas = sum(samples) / len(samples)
        gas_values.append(mean_gas / 1e6) # Convert to million gas

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.grid(True, linestyle='--', alpha=0.3)

    # Plot line
    ax.plot(
        k_values,
        gas_values,
        marker='o',
        linewidth=2.5,
        color='#1b9e77', # Harmonious green matching SP-HMARL
        markersize=8,
        label='submitVote() Gas Cost'
    )

    # Add labels on the points
    for k, gas in zip(k_values, gas_values):
        ax.annotate(
            f"{gas:.3f}M",
            (k, gas),
            textcoords="offset points",
            xytext=(0, 10),
            ha='center',
            fontsize=12,
            weight='bold'
        )

    ax.set_ylabel('Gas Consumption (Million)', fontsize=label_fontsize)
    ax.set_xlabel('Committee Size (k)', fontsize=label_fontsize)
    ax.set_title('Gas Consumption vs. Committee Size', fontsize=title_fontsize, pad=15)
    
    # Customize axes
    ax.set_xticks(k_values)
    ax.set_xlim(2, 10)
    ax.set_ylim(0, max(gas_values) * 1.25)
    
    plt.tight_layout()
    chart_file_pdf = output_dir / 'gas_scalability_trend.pdf'
    plt.savefig(chart_file_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f"Generated gas scalability trend plot: {chart_file_pdf}")

if __name__ == "__main__":
    plot_trend()
