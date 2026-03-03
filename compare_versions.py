
import pandas as pd
import numpy as np
import sys
import os

# Ensure we can import modules
sys.path.append(os.getcwd())

from models.logic_xgboost import LogicXGBoost
from models.logic_xgboost_legacy import LogicXGBoostLegacy

def get_prediction_string(mask, probs):
    ranges = ["01-10", "11-20", "21-30", "31-40", "41-50", "51-59"]
    counts = [0] * 6
    active_indices = [i for i, x in enumerate(mask) if x == 1]
    
    # 1. Base Assignment
    for idx in active_indices:
        counts[idx] = 1
        
    remaining_numbers = 6 - sum(counts)
    
    # 2. Distribute Remaining
    if remaining_numbers > 0:
        active_probs = [(probs[i], i) for i in active_indices]
        # Sort by Prob DESC
        active_probs.sort(key=lambda x: x[0], reverse=True)
        
        for i in range(remaining_numbers):
            target_idx = active_probs[i % len(active_probs)][1]
            counts[target_idx] += 1
            
    result = {}
    for r in range(6):
        count = counts[r]
        if count == 0:
             result[ranges[r]] = "❌ (Skipped)"
        else:
             result[ranges[r]] = f"✅ {count} Num"
             
    return result

def compare():
    print("Loading History...")
    try:
        df = pd.read_csv('history.csv')
        print(f"Loaded {len(df)} draws. Last draw: {df.iloc[-1]['Date']}\n")
        
        # --- Run Legacy Model ---
        print("Running LEGACY Model (No Activations)...")
        model_legacy = LogicXGBoostLegacy(seed=42)
        mask_legacy, probs_legacy = model_legacy.predict_detailed(df)
        res_legacy = get_prediction_string(mask_legacy, probs_legacy)
        
        # --- Run New Model ---
        print("Running NEW Model (With Protection & Bonus)...")
        model_new = LogicXGBoost(seed=42)
        mask_new, probs_new = model_new.predict_detailed(df)
        res_new = get_prediction_string(mask_new, probs_new)
        
        # --- Display Comparison ---
        print("\n" + "="*60)
        print(f"{'RANGE':<10} | {'LEGACY (Old Logic)':<20} | {'NEW (Fixed Logic)':<20}")
        print("="*60)
        
        ranges = ["01-10", "11-20", "21-30", "31-40", "41-50", "51-59"]
        for r_name in ranges:
            leg = res_legacy.get(r_name, "")
            new = res_new.get(r_name, "")
            
            # Highlight differences
            diff_mark = " "
            if leg != new:
                diff_mark = "*"
            
            print(f"{r_name:<10} | {leg:<20} | {new:<20} {diff_mark}")
            
        print("="*60)
        print("* = Difference detected")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    compare()
