import pandas as pd
import sys
import os
import numpy as np

# Ensure we can import modules from current directory
sys.path.append(os.getcwd())

from models.logic_xgboost import LogicXGBoost

def main():
    print("Loading History...")
    try:
        df = pd.read_csv('history.csv')
        
        # Backtrack Feature
        if len(sys.argv) > 1:
            try:
                backtrack = int(sys.argv[1])
                if backtrack > 0:
                    print(f"Make-Believe Mode: Ignoring last {backtrack} draws.")
                    df = df.iloc[:-backtrack]
            except ValueError:
                pass
                
        print(f"Loaded {len(df)} draws. Last draw: {df.iloc[-1]['Date']}")
        
        print("\nRunning LogicXGBoost (Detailed Mode)...")
        # Use Seed 42 as the Representative Model
        model = LogicXGBoost(seed=42)
        mask, probs = model.predict_detailed(df)
        
        # --- BUILD COUNT DISTRIBUTION ---
        range_bounds = [(1,10),(11,20),(21,30),(31,40),(41,50),(51,59)]
        cols = ['N1','N2','N3','N4','N5','N6']
        
        # Count how many numbers land in each range over last 50 draws
        last_50 = df.tail(50)
        avg_counts = np.zeros(6)
        for _, row in last_50.iterrows():
            for col in cols:
                val = row[col]
                for i, (lo, hi) in enumerate(range_bounds):
                    if lo <= val <= hi:
                        avg_counts[i] += 1
                        break
        avg_counts /= len(last_50)  # average count per range
        
        # Zero out empty ranges, then round to distribute exactly 6 numbers
        weighted = avg_counts * np.array(mask, dtype=float)
        if weighted.sum() > 0:
            weighted = weighted / weighted.sum() * 6.0
        
        # Smart rounding: floor first, then assign remainders to highest fractional parts
        count_dist = np.floor(weighted).astype(int)
        remainder = 6 - count_dist.sum()
        fractional = weighted - count_dist
        # Only give remainders to active ranges
        for _ in range(int(remainder)):
            candidates = [(fractional[i], i) for i in range(6) if mask[i] == 1]
            if candidates:
                _, best_idx = max(candidates)
                count_dist[best_idx] += 1
                fractional[best_idx] = -1  # used up
        
        count_dist = count_dist.tolist()
        
        # --- OUTPUT ---
        ranges = ["01-10", "11-20", "21-30", "31-40", "41-50", "51-59"]
        
        print("\n=== 🔮 RANGE STRUCTURE PREDICTION 🔮 ===")
        print(f"Goal: Predict which ranges are ACTIVE (1) or EMPTY (0).")
        print(f"Mask: {mask}")
        
        print("\n--- DETAILED BREAKDOWN ---")
        for r in range(6):
            status = "✅ ACTIVE" if mask[r] == 1 else "❌ EMPTY"
            prob = probs[r]
            confidence = f"{prob*100:.1f}%"
            print(f"Range {ranges[r]}: {status} (Confidence: {confidence})")
            
        print("\n" + "="*40)
        print(f"👺 FINAL MASK: {mask}")
        print("="*40)
        
        print("\n=== 🎯 RANGE COUNT DISTRIBUTION 🎯 ===")
        print(f"Goal: Predict HOW MANY numbers land in each range (sum = 6).")
        print(f"Distribution: {count_dist}")
        
        print("\n--- DETAILED BREAKDOWN ---")
        for r in range(6):
            count = count_dist[r]
            if count == 0:
                bar = "❌ EMPTY"
            else:
                bar = "🔢 " * count + f"({count})"
            print(f"Range {ranges[r]}: {bar}")
            
        print("\n" + "="*40)
        print(f"🎲 FINAL DISTRIBUTION: {count_dist}")
        print("="*40 + "\n")

        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
