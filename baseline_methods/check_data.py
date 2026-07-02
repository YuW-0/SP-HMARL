import json
import numpy as np
from scipy.stats import wilcoxon
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

json_path = PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'honest_condition_ci' / 'comparison_results.json'
with open(json_path) as f:
    data = json.load(f)

malicious_counts = data['malicious_counts']
n_na = data['test_info']['n_na']
x_values = [count / n_na * 100 for count in malicious_counts]
strategy_data = data['strategies']

ss_repeats = strategy_data['scheduler_selector']['metrics_by_repeat']
ddqn_repeats = strategy_data['ddqn']['metrics_by_repeat']
metrics = ['malicious_na_selection_rate', 'avg_success_rate', 'avg_delay_level']

ss_res = strategy_data['scheduler_selector']

for metric_key in metrics:
    scale = 100.0 if metric_key != 'avg_delay_level' else 1.0
    print(f'Metric: {metric_key}')
    ss_y_vals = []
    ss_ci_vals = []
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

    for idx, x_val in enumerate(x_values):
        if idx >= len(ss_repeats) or idx >= len(ddqn_repeats):
            continue
        ss_vals = [r[metric_key] * scale for r in ss_repeats[idx]]
        ddqn_vals = [r[metric_key] * scale for r in ddqn_repeats[idx]]
        diff = np.array(ss_vals) - np.array(ddqn_vals)
        if np.all(diff == 0):
            p_val = 1.0
        else:
            try:
                _, p_val = wilcoxon(ss_vals, ddqn_vals)
            except Exception as e:
                p_val = 1.0
        
        sig_text = ''
        if p_val < 0.01:
            sig_text = '**'
        elif p_val < 0.05:
            sig_text = '*'
        
        print(f'  x={x_val}%, y_marker={ss_y_vals[idx]:.2f}, p_val={p_val:.5f}, sig={sig_text}')
