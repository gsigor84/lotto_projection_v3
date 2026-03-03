import pandas as pd
import sys
import os
import json
import numpy as np
from models.logic_gp import LogicGP

def main():
    print("🚀 Lottery GP Prediction Engine 🚀")
    print("="*40)
    
    # 1. Load History
    print("Loading History...")
    try:
        df = pd.read_csv('history.csv')
        df['Date'] = pd.to_datetime(df['Date'])
        print(f"Loaded {len(df)} draws. Last draw: {df.iloc[-1]['Date'].strftime('%Y-%m-%d')}")
    except Exception as e:
        print(f"Error loading history.csv: {e}")
        return

    # 2. Load Best Configuration
    config_path = 'best_gp_config.json'
    print(f"Loading Optimized Config: {config_path}")
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        kernel_type = config.get('kernel_type', 'RBF')
        params = config.get('params', {})
        print(f"Winning Kernel: {kernel_type}")
        print(f"Params: {params}")
        
    except Exception as e:
        print(f"Error loading config: {e}. Falling back to defaults.")
        kernel_type = 'RBF'
        params = {}

    # 3. Initialize Model
    print("\nInitializing Gaussian Process Logic...")
    model = LogicGP(kernel_type=kernel_type, kernel_params=params)
    
    # 4. Predict
    print("Training models and predicting next draw...")
    # LogicGP.predict returns a binary mask [0, 1, 1, 0, ...]
    prediction_mask = model.predict(df)
    
    # Get detailed probabilities for transparency
    probs = model.predict_detailed_proba(df)
    
    print("\n" + "="*40)
    print("🔮 PREDICTION RESULTS 🔮")
    print("="*40)
    
    ranges = ["01-10", "11-20", "21-30", "31-40", "41-50", "51-59"]
    ranges_tuples = [(1,10),(11,20),(21,30),(31,40),(41,50),(51,59)]
    
    total_count = 0
    
    for i in range(6):
        r_name = ranges[i]
        is_hit = prediction_mask[i]
        prob = probs[i]
        
        # Determine status
        if is_hit:
            status = "✅ ACTIVE  (1+ Number)"
            total_count += 1
        else:
            status = "❌ EMPTY"
            
        # Visual Bar for probability
        bar_len = int(prob * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        
        print(f"Range {r_name} | Score: {prob:.4f} | {bar} | {status}")
        
    print("-" * 40)
    print(f"Projected Total Active Ranges: {total_count}")
    print(f"Recommendation: Pick numbers mainly from the ✅ ACTIVE ranges.")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()
