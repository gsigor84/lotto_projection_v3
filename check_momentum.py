
import pandas as pd
import numpy as np
import sys
import os

# Ensure we can import modules
sys.path.append(os.getcwd())

def get_range_index(num):
    ranges = [(1,10),(11,20),(21,30),(31,40),(41,50),(51,59)]
    for i, (start,end) in enumerate(ranges):
        if start <= num <= end:
            return i
    return -1

def check_momentum():
    print("Loading History for Momentum Check...")
    try:
        df = pd.read_csv('history.csv')
        # Use columns including Bonus
        cols = [c for c in ['N1','N2','N3','N4','N5','N6','Bonus'] if c in df.columns]
        
        # Get last 20 rows
        last_20 = df.tail(20)
        print(f"Analyzing last 20 draws (Count: {len(last_20)})")
        
        recent_masks = []
        for _, row in last_20.iterrows():
            mask = [0]*6
            for col in cols:
                val = row[col]
                idx = get_range_index(val)
                if idx != -1:
                    mask[idx] = 1
            recent_masks.append(mask)
        
        recent_masks = np.array(recent_masks)
        
        ranges = ["01-10", "11-20", "21-30", "31-40", "41-50", "51-59"]
        
        print("\n--- MOMENTUM / HEAT REPORT (Last 20 Draws) ---")
        print(f"{'Range':<10} | {'Heat (Count)':<12} | {'% Active':<10} | {'Status'}")
        print("-" * 50)
        
        protected_count = 0
        
        for r in range(6):
            col20 = recent_masks[:, r]
            heat_long = col20.sum()
            pct = (heat_long / 20) * 100
            
            is_protected = heat_long >= 16
            status = "🛡️ PROTECTED" if is_protected else "Normal"
            
            if is_protected:
                protected_count += 1
                
            print(f"{ranges[r]:<10} | {heat_long:<12} | {pct:<9.1f}% | {status}")
            
        print("-" * 50)
        if protected_count > 0:
            print(f"✅ PASS: {protected_count} Range(s) meet the Momentum Criteria (>=16).")
        else:
            print("ℹ️ INFO: No ranges currently meet the Momentum Criteria (>=16).")
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check_momentum()
