import optuna
import pandas as pd
import numpy as np
import json
import logging
import argparse
import sys
from models.logic_gp import LogicGP
from sklearn.metrics import mean_squared_error

# Configure Optuna logging
optuna.logging.set_verbosity(optuna.logging.INFO)

def objective(trial, history_df, window_size):
    """
    Optuna Objective Function.
    Evaluates a specific GP configuration (structural + hyperparams)
    by backtesting on recent history data.
    """
    
    # 1. Structural Learning: Select Kernel Type
    kernel_type = trial.suggest_categorical('kernel_type', 
        ['RBF', 'Matern', 'RationalQuadratic', 'ExpSineSquared', 'DotProduct', 'RBF_Periodic'])
    
    # 2. Hyperparameter Tuning based on Kernel Type
    params = {}
    
    # Global Noise Level (GP Alpha)
    params['noise_level'] = trial.suggest_float('noise_level', 1e-5, 1.0, log=True)
    # Global Amplitude
    params['amplitude'] = trial.suggest_float('amplitude', 0.1, 10.0, log=True)
    
    if kernel_type == 'RBF':
        params['length_scale'] = trial.suggest_float('rbf_length_scale', 0.1, 50.0)
        
    elif kernel_type == 'Matern':
        params['length_scale'] = trial.suggest_float('matern_length_scale', 0.1, 50.0)
        params['nu'] = trial.suggest_categorical('matern_nu', [0.5, 1.5, 2.5])
        
    elif kernel_type == 'RationalQuadratic':
        params['length_scale'] = trial.suggest_float('rq_length_scale', 0.1, 50.0)
        params['alpha'] = trial.suggest_float('rq_alpha', 0.01, 10.0)
        
    elif kernel_type == 'ExpSineSquared':
        params['length_scale'] = trial.suggest_float('ess_length_scale', 0.1, 50.0)
        params['periodicity'] = trial.suggest_float('ess_periodicity', 1.0, 20.0)
        
    elif kernel_type == 'DotProduct':
        params['sigma_0'] = trial.suggest_float('dp_sigma_0', 0.1, 10.0)
        
    elif kernel_type == 'RBF_Periodic':
        params['ls_rbf'] = trial.suggest_float('comp_ls_rbf', 0.1, 50.0)
        params['ls_p'] = trial.suggest_float('comp_ls_p', 0.1, 50.0)
        params['p'] = trial.suggest_float('comp_p', 1.0, 20.0)
        
    # 3. Instantiate Model
    model = LogicGP(kernel_type=kernel_type, kernel_params=params)
    
    # 4. Backtest / Validation
    # Use global dataframe passed via constraints or arguments
    df = history_df
    
    # Training set grows: [0..T] -> Predict T+1
    # We use the LAST 'window_size' rows for training at each step
    
    validation_steps = 50 # Evaluate on last 50 draws
    start_idx = len(df) - validation_steps
    if start_idx < 0:
        start_idx = 0
        
    errors = []
    
    # Optimization: Pre-calculate indices to avoid repeated logic
    cols = ['N1','N2','N3','N4','N5','N6']
    
    for i in range(start_idx, len(df)):
        # Sliding Window Training
        current_window_size = window_size
        window_start = max(0, i - current_window_size)
        
        train_df = df.iloc[window_start:i]
        actual_row = df.iloc[i]
        
        if len(train_df) < 10: # Minimum history needed
            continue

        try:
            # Predict probabilities (means)
            predicted_means = model.predict_detailed_proba(train_df)
            
            # Actuals (Binary Mask)
            actual_mask = [0] * 6
            nums = [actual_row[c] for c in cols if c in actual_row and pd.notna(actual_row[c])]
            
            for n in nums:
                idx = model._get_range_index(int(n))
                if idx != -1:
                    actual_mask[idx] = 1
                    
            # Calculate RMSE for this draw across 6 ranges
            rmse = np.sqrt(mean_squared_error(actual_mask, predicted_means))
            errors.append(rmse)
        except Exception as e:
            # Penalty for crashing
            return 10.0
        
    if not errors:
        return 10.0

    # Objective: Minimize Average RMSE
    avg_rmse = np.mean(errors)
    return avg_rmse

def run_optimization():
    parser = argparse.ArgumentParser(description="Optimize Gaussian Process Metrics")
    parser.add_argument("--trials", type=int, default=100, help="Number of trials to run")
    parser.add_argument("--window", type=int, default=150, help="History window size (speed vs accuracy)")
    parser.add_argument("--storage", type=str, default="sqlite:///gp_optimization.db", help="Database URL for persistence")
    parser.add_argument("--study-name", type=str, default="lotto_gp_optimization", help="Name of the study")
    parser.add_argument("--jobs", type=int, default=1, help="Number of parallel jobs (-1 for all CPUs)")
    
    args = parser.parse_args()
    
    print(f"🚀 Starting GP Optimization")
    print(f"   Trials: {args.trials}")
    print(f"   Window: {args.window}")
    print(f"   Storage: {args.storage}")
    print(f"   Jobs: {args.jobs}")
    
    # Load Data Once
    print("Loading History...")
    try:
        df = pd.read_csv('history.csv')
        print(f"Loaded {len(df)} draws.")
    except Exception as e:
        print(f"Error loading history.csv: {e}")
        sys.exit(1)
    
    # Define wrapper to pass data
    def func(trial):
        return objective(trial, df, args.window)
    
    # Create/Load Study
    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=True,
        direction='minimize'
    )
    
    print(f"Resuming study '{args.study_name}'. Existing trials: {len(study.trials)}")
    
    # Run Optimization
    try:
        study.optimize(func, n_trials=args.trials, n_jobs=args.jobs)
    except KeyboardInterrupt:
        print("\nOptimization interrupted by user. Saving progress...")
    
    print("\n✅ Optimization Batch Complete!")
    print(f"Best RMSE: {study.best_value}")
    print(f"Best Params: {study.best_params}")
    
    # Save JSON Config
    best_trial = study.best_trial
    final_config = {
        "kernel_type": best_trial.params['kernel_type'],
        "params": {}
    }
    
    for k, v in best_trial.params.items():
        if k != 'kernel_type':
            clean_key = k
            prefixes = ['rbf_', 'matern_', 'rq_', 'ess_', 'dp_', 'comp_']
            for p in prefixes:
                if k.startswith(p):
                    clean_key = k.replace(p, '')
                    break
            final_config['params'][clean_key] = v
            
    with open('best_gp_config.json', 'w') as f:
        json.dump(final_config, f, indent=4)
    print("💾 Updated best_gp_config.json")

if __name__ == "__main__":
    run_optimization()
