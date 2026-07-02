import json
import numpy as np
import pandas as pd
from pathlib import Path
import os
import sys

# Add current directory to path so main can be imported
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import (
    ExperimentManager,
    STRATEGY_DISPLAY_NAMES,
    NAConfig,
    create_baseline_environment,
    set_all_seeds
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def process_file(json_path: Path):
    print(f"\n==========================================")
    print(f"Processing: {json_path}")
    print(f"==========================================")
    
    if not json_path.exists():
        print(f"File not found: {json_path}")
        return
        
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    test_info = data['test_info']
    n_time_points = test_info['n_time_points']
    n_na = test_info['n_na']
    seed = test_info['seed']
    attack_type = test_info.get('attack_type', 'TMA')
    
    # Initialize ExperimentManager
    comparison_dir = json_path.parent
    manager = ExperimentManager(
        config_name='STRATEGY_COMPARISON_CI',
        save_dir=str(comparison_dir)
    )
    
    base_env_params = manager.config.get_environment_params()
    base_env_params['n_na'] = n_na
    base_env_params['malicious_attack_type'] = attack_type
    
    scenarios = data['scenarios']
    malicious_counts = data['malicious_counts']
    
    # Set up keys to save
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
    
    psg_results = {
        'metrics': [],
        'reputation_changes': [],
        'metrics_std': [],
        'metrics_ci95': [],
        'metrics_by_repeat': [],
    }
    
    # Run simulation for PSG
    for scenario_idx, scenario in enumerate(scenarios):
        malicious_count = scenario['malicious_count']
        repeats_list = scenario['repeats']
        repeats = len(repeats_list)
        
        print(f"\nMalicious Count: {malicious_count}")
        print("-" * 30)
        
        per_repeat_metrics = []
        
        for repeat_idx, repeat in enumerate(repeats_list):
            repeat_id = repeat['repeat_id']
            scenario_seed = repeat['scenario_seed']
            malicious_indices = [int(x) for x in repeat['malicious_indices']]
            malicious_attack_type_map = {int(k): v for k, v in repeat['malicious_attack_type_map'].items()}
            
            print(f"\r  Testing psg | repeat {repeat_idx + 1}/{repeats}", end='', flush=True)
            
            # Setup environment configuration
            set_all_seeds(scenario_seed)
            scenario_params = base_env_params.copy()
            scenario_params['malicious_attack_enabled'] = malicious_count > 0
            scenario_params['malicious_attack_indices'] = malicious_indices.copy()
            scenario_params['malicious_attack_type_map'] = malicious_attack_type_map.copy()
            
            na_config = NAConfig(**scenario_params)
            
            try:
                # Run strategy test
                history, _ = manager.run_strategy_test(
                    strategy_name='psg',
                    n_time_points=n_time_points,
                    n_na=n_na,
                    na_config=na_config,
                    save_visuals=False,
                    warmup_first_round=True,
                    collect_tenure_inputs=False,
                    warmup_cache_key=(
                        f"compare_all_ci|n_na={int(n_na)}|tp={int(n_time_points)}|"
                        f"seed={int(scenario_seed)}|attack={attack_type}|strategy=psg|"
                        f"attack_map={json.dumps(repeat['malicious_attack_type_map'], sort_keys=True, ensure_ascii=True)}"
                    ),
                    strategy_seed=scenario_seed,
                )
                
                metrics = manager._calculate_strategy_metrics(
                    history,
                    'psg',
                    malicious_indices,
                    scenario_seed,
                    scenario_params
                )
                per_repeat_metrics.append(metrics)
                
            except Exception as e:
                print(f"\nError in repeat {repeat_id}: {e}")
                per_repeat_metrics.append(None)
                
        print() # New line
        
        valid_metrics = [m for m in per_repeat_metrics if m is not None]
        if not valid_metrics:
            psg_results['metrics'].append(None)
            psg_results['reputation_changes'].append(None)
            psg_results['metrics_std'].append(None)
            psg_results['metrics_ci95'].append(None)
            psg_results['metrics_by_repeat'].append([])
            continue
            
        psg_results['metrics_by_repeat'].append(valid_metrics)
        
        mean_metrics = {'strategy_name': 'psg'}
        std_metrics = {'strategy_name': 'psg'}
        ci95_metrics = {'strategy_name': 'psg'}
        
        for key in numeric_keys:
            values = np.array(
                [float(m[key]) for m in valid_metrics if m.get(key) is not None],
                dtype=float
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
            
        psg_results['metrics'].append(mean_metrics)
        psg_results['reputation_changes'].append(mean_metrics['reputation_change'])
        psg_results['metrics_std'].append(std_metrics)
        psg_results['metrics_ci95'].append(ci95_metrics)
        
    # Update strategy data
    data['strategies']['psg'] = psg_results
    
    # Save back updated JSON
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Updated JSON saved to: {json_path}")
    
    # Generate updated CSV
    available_strategies = {
        name: s_data for name, s_data in data['strategies'].items()
        if s_data and any(metric is not None for metric in s_data['metrics'])
    }
    
    csv_rows = []
    for strategy_name, s_data in available_strategies.items():
        for malicious_count, metrics in zip(malicious_counts, s_data['metrics']):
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
    if not csv_df.empty:
        csv_df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        print(f"Updated CSV saved to: {csv_file}")
    else:
        print("No CSV data generated.")

def main():
    ci_json = PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'ci' / 'comparison_results.json'
    honest_json = PROJECT_ROOT / 'baseline_methods' / 'strategy_comparison' / 'honest_condition_ci' / 'comparison_results.json'
    
    process_file(ci_json)
    process_file(honest_json)

if __name__ == '__main__':
    main()
