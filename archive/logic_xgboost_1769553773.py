import random
import itertools
import collections
from models.base_model import BaseModel
import xgboost as xgb
import numpy as np
import pandas as pd

class LogicXGBoost(BaseModel):
    def __init__(self, seed=42):
        self.seed = seed
        self.gatekeepers = {}
        self.ranges = [(1,10),(11,20),(21,30),(31,40),(41,50),(51,59)]

    def _get_range_index(self, num):
        for i, (start,end) in enumerate(self.ranges):
            if start <= num <= end:
                return i
        return -1

    def train(self, history: pd.DataFrame):
        try:
            cols = [c for c in ['N1','N2','N3','N4','N5','N6'] if c in history.columns]
            range_targets = []
            for _, row in history.iterrows():
                mask = [0]*6
                for col in cols:
                    val = row[col]
                    idx = self._get_range_index(val)
                    if idx != -1:
                        mask[idx] = 1
                range_targets.append(mask)
            range_targets = np.array(range_targets)
            N = len(history)
            if N < 50:
                return

            X_gate = []
            y_gate = []
            # Use sliding window to build features and labels
            for i in range(20, N-1):
                past20 = range_targets[i-20:i]
                past5 = range_targets[i-5:i]
                features = []
                for r in range(6):
                    col20 = past20[:, r]
                    col5 = past5[:, r]

                    zero_streak = 0
                    for v in reversed(col20):
                        if v == 0:
                            zero_streak += 1
                        else:
                            break

                    hit_streak = 0
                    for v in reversed(col20):
                        if v == 1:
                            hit_streak += 1
                        else:
                            break

                    heat_short = col5.sum()
                    heat_long = col20.sum()

                    features.extend([hit_streak, zero_streak, heat_short, heat_long])

                X_gate.append(features)
                y_gate.append(range_targets[i+1])

            X_gate = np.array(X_gate)
            y_gate = np.array(y_gate)

            self.gatekeepers = {}
            # Train separate classifiers per range with balanced weights
            for r in range(6):
                y_r = y_gate[:, r]
                if len(np.unique(y_r)) <= 1:
                    continue
                pos = np.sum(y_r==1)
                neg = np.sum(y_r==0)
                wpos = max(1, neg / max(1, pos))
                clf = xgb.XGBClassifier(
                    n_estimators=300,
                    max_depth=4,
                    use_label_encoder=False,
                    eval_metric='logloss',
                    verbosity=0,
                    random_state=self.seed,
                    scale_pos_weight=wpos
                )
                clf.fit(X_gate, y_r)
                self.gatekeepers[r] = clf

        except Exception as e:
            print(f"Training Error: {e}")

    def predict_detailed(self, history: pd.DataFrame) -> tuple[list[int], list[float]]:
        try:
            if not self.gatekeepers:
                self.train(history)
            cols = [c for c in ['N1','N2','N3','N4','N5','N6'] if c in history.columns]
            last_20 = history.tail(20)
            recent_masks = []
            for _, row in last_20.iterrows():
                mask = [0]*6
                for col in cols:
                    val = row[col]
                    idx = self._get_range_index(val)
                    if idx != -1:
                        mask[idx] = 1
                recent_masks.append(mask)
            recent_masks = np.array(recent_masks)
            if len(recent_masks) < 20:
                pad = np.zeros((20 - len(recent_masks), 6), dtype=int)
                recent_masks = np.vstack([pad, recent_masks])
            
            features = []
            past20 = recent_masks
            past5 = recent_masks[-5:]
            
            for r in range(6):
                col20 = past20[:, r]
                col5 = past5[:, r]
                
                zero_streak = 0
                for v in reversed(col20):
                    if v == 0:
                        zero_streak += 1
                    else:
                        break
                
                hit_streak = 0
                for v in reversed(col20):
                    if v == 1:
                        hit_streak += 1
                    else:
                        break
                    
                heat_short = col5.sum()
                heat_long = col20.sum()
                
                features.extend([hit_streak, zero_streak, heat_short, heat_long])
            
            features = np.array(features).reshape(1, -1)
            
            result_mask = []
            probs = []
            
            for r in range(6):
                clf = self.gatekeepers.get(r)
                if clf is not None:
                    prob = clf.predict_proba(features)[0][1]
                    probs.append(prob)
                    fx = features[0]
                    base_idx = r * 4
                    zero_streak = fx[base_idx + 1]
                    long_heat = fx[base_idx + 3]
                    
                    # --- BLACK SWAN PROTOCOL ENABLED ---
                    # Target: Statistical Outliers (Tiers 1, 2, 3)
                    # We want to LOWER Entropy -> Increase Polarization.
                    # Standard "Safe" patterns (4-5 active ranges) are now discarded.
                    
                    predicted = 1 if prob > 0.5 else 0 
                    result_mask.append(predicted)
                else:
                    result_mask.append(0) # Default to 0 for missing models to encourage sparsity
                    probs.append(0.0)
            
            # Count Active Ranges
            active_count = result_mask.count(1)
            active_indices = [i for i, x in enumerate(result_mask) if x == 1]
            
            # Create Candidate based on Probs (Outlier focused)
            # We want to force the mask into a "Black Swan" shape.
            
            # Sort ranges by confidence (strength of signal)
            ranked_indices = sorted(range(6), key=lambda k: probs[k], reverse=True)
            
            # --- TIER LOGIC ENFORCEMENT ---
            # We will force the result to be one of the anomalies.
            
            # Tier 1: Single Cluster (1 Active) or Two Heavy (2 Active)
            # Tier 2: Polarized (Edges Active, Middle Empty)
            # Tier 3: Sparse (3 Active)
            
            # LOGIC:
            # If current prediction is "Healthy" (4+ active), we MUST collapse it.
            # We will select the Top N ranges where N is {1, 2, 3} based on a weighted randomness skewed to extremes.
            
            import random
            # Weighted choice for active count: favors 1 and 2 (Tier 1/2)
            # 1 Active: 30%, 2 Active: 40%, 3 Active: 20%, 4 Active (Polarized only): 10%
            target_active = random.choices([1, 2, 3, 4], weights=[30, 40, 20, 10], k=1)[0]
            
            final_mask = [0] * 6
            
            if target_active == 1:
                # Tier 1: All mass in one range. Pick the absolute strongest signal.
                final_mask[ranked_indices[0]] = 1
                
            elif target_active == 2:
                # Tier 1/2: Two heavy clusters. Pick top 2.
                # OR check for Polarization (First and Last)
                if (0 in ranked_indices[:2]) and (5 in ranked_indices[:2]):
                    # Extreme Polarization
                    final_mask[0] = 1
                    final_mask[5] = 1
                else:
                    # Generic Clusters
                    final_mask[ranked_indices[0]] = 1
                    final_mask[ranked_indices[1]] = 1
                    
            elif target_active == 3:
                # Tier 3: Suspicious/Sparse. Pick top 3.
                for i in range(3):
                    final_mask[ranked_indices[i]] = 1
                    
            elif target_active == 4:
                # Special Case: Near-empty mid (Tier 2/3 variant)
                # Force Empty Middle (Ranges 2,3 i.e., indices 2,3)
                # Ensure indices 2 and 3 are ZERO.
                
                # Active candidates excluding 2 and 3
                candidates = [i for i in ranked_indices if i not in [2, 3]]
                # Take top 4 from the remainder
                for i in candidates[:4]:
                    final_mask[i] = 1
                    
            return final_mask, probs
            
        except Exception as e:
            print(f"Model Crash: {e}")
            return [1, 1, 1, 1, 1, 1], []

    def predict(self, history: pd.DataFrame) -> list[int]:
        mask, _ = self.predict_detailed(history)
        return mask