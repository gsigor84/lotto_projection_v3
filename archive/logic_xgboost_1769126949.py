import random
import itertools
import collections
import xgboost as xgb
import numpy as np
import pandas as pd
from models.base_model import BaseModel

class LogicXGBoost(BaseModel):
    def __init__(self):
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
            for i in range(20, N-1):
                features = []
                past20 = range_targets[i-20:i]
                past5 = range_targets[i-5:i]
                
                for r in range(6):
                    col20 = past20[:, r]
                    col5 = past5[:, r]
                    
                    # Clue 2: Zero Streak (Wake Up Metric)
                    zero_streak = 0
                    for v in reversed(col20):
                        if v == 0: zero_streak += 1
                        else: break
                    
                    # Clue 1: Hit Streak (Exhaustion Metric)
                    hit_streak = 0
                    for v in reversed(col20):
                        if v == 1: hit_streak += 1
                        else: break
                        
                    # Clue 3: Short-Term Heat (Acceleration)
                    heat_short = col5.sum()
                    
                    # Clue 4: Long-Term Heat (Saturation)
                    heat_long = col20.sum()
                    
                    features.extend([hit_streak, zero_streak, heat_short, heat_long])
                X_gate.append(features)
                y_gate.append(range_targets[i+1])

            X_gate = np.array(X_gate)
            y_gate = np.array(y_gate)
            self.gatekeepers = {}
            for r in range(6):
                y_r = y_gate[:, r]
                if len(np.unique(y_r)) <= 1:
                    continue
                clf = xgb.XGBClassifier(
                    n_estimators=300,
                    max_depth=4,
                    use_label_encoder=False,
                    eval_metric='logloss',
                    verbosity=0,
                    random_state=42,
                    scale_pos_weight=max(1, np.sum(y_r==0)/max(1,np.sum(y_r==1)))
                )
                clf.fit(X_gate, y_r)
                self.gatekeepers[r] = clf

        except Exception as e:
            print(f"Training Error: {e}")

    def predict(self, history: pd.DataFrame) -> list[int]:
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
                
                # Zero Streak
                zero_streak = 0
                for v in reversed(col20):
                    if v == 0: zero_streak += 1
                    else: break
                
                # Hit Streak
                hit_streak = 0
                for v in reversed(col20):
                    if v == 1: hit_streak += 1
                    else: break
                    
                # Short Heat
                heat_short = col5.sum()
                
                # Long Heat
                heat_long = col20.sum()
                
                features.extend([hit_streak, zero_streak, heat_short, heat_long])
                
            features = np.array(features).reshape(1, -1)

            result_mask = []
            probs = [] # Store raw probabilities for The Coordinator
            
            for r in range(6):
                clf = self.gatekeepers.get(r, None)
                if clf is not None:
                    prob = clf.predict_proba(features)[0][1]
                    probs.append(prob)
                    
                    # Dynamic Thresholds
                    # Features vector shape: (1, 24). Access row 0.
                    fx = features[0] 
                    base_idx = r * 4
                    
                    # Extract Features: [Hit, Zero, Short, Long]
                    zero_streak = fx[base_idx + 1]
                    long_heat = fx[base_idx + 3]

                    threshold = 0.3
                    if zero_streak >= 5:            # Long zero streak
                        threshold = 0.15
                    elif long_heat <= 5:            # Low freq
                        threshold = 0.18
                    elif long_heat >= 15:           # Overheated
                        threshold = 0.4
                        
                    predicted = 1 if prob > threshold else 0
                    result_mask.append(predicted)
                else:
                    result_mask.append(1)
                    probs.append(1.0)

            # --- THE COORDINATOR ---
            # Rule: We must have at least 1 Zero.
            if sum(result_mask) == 6:
                # Find the weakest link (lowest probability of being Active)
                if probs:
                    weakest_link_idx = probs.index(min(probs))
                    result_mask[weakest_link_idx] = 0

            return result_mask

        except Exception as e:
            print(f"Model Crash: {e}")
            return [1, 1, 1, 1, 1, 1]