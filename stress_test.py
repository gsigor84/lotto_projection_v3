import pandas as pd
import numpy as np
import random
import sys
import os
from collections import Counter

# Add current directory to path
sys.path.append(os.getcwd())

from models.logic_xgboost import LogicXGBoost

def classify_anomaly(mask):
    active_indices = [i for i, x in enumerate(mask) if x == 1]
    active_count = len(active_indices)
    
    if active_count == 1:
        return "Single Cluster"
    elif active_count == 2:
        if 0 in active_indices and 5 in active_indices:
            return "Polarized"
        else:
            return "Double Cluster"
    else:
        return f"Other ({active_count} active)"

def main():
    print("Loading History...")
    try:
        df = pd.read_csv('history.csv')
        results = []
        
        print("\n=== STARTING 20-RUN STRESS TEST ===")
        print(f"{'Run':<5} | {'Type':<20} | {'Shape':<20}")
        print("-" * 50)
        
        for i in range(20):
            # Vary seed for diversity
            seed = random.randint(1, 10000)
            model = LogicXGBoost(seed=seed)
            
            # Predict
            mask, probs = model.predict_detailed(df)
            
            # Classify
            anomaly_type = classify_anomaly(mask)
            results.append(anomaly_type)
            
            # Print row
            shape_str = str(mask)
            print(f"{i+1:<5} | {anomaly_type:<20} | {shape_str:<20}")
            
        # Summary
        print("\n=== SUMMARY STATISTICS ===")
        counts = Counter(results)
        total = len(results)
        
        for k, v in counts.items():
            pct = (v / total) * 100
            print(f"{k}: {v} ({pct:.1f}%)")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
