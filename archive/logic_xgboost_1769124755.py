import pandas as pd
import numpy as np
import xgboost as xgb
from models.base_model import BaseModel
import random

class LogicXGBoost(BaseModel):
    def __init__(self):
        self.gatekeepers = {}  # Dict to store 6 binary classifiers
        self.ranges = [
            (1, 10), (11, 20), (21, 30), 
            (31, 40), (41, 50), (51, 59)
        ]
        
    def _get_range_index(self, num):
        """Returns 0-5 for the range index of a number."""
        for i, (start, end) in enumerate(self.ranges):
            if start <= num <= end:
                return i
        return -1

    def train(self, history: pd.DataFrame):
        try:
            # --- STAGE 1: TRAIN GATEKEEPERS (Binary Classifiers) ---
            # Prepare data: For each draw, which ranges were active (1) or empty (0)?
            
            # 1. Build Target Matrix (Rows=Draws, Cols=6 Ranges)
            range_targets = []
            cols = [c for c in ['N1','N2','N3','N4','N5','N6'] if c in history.columns]
            
            for _, row in history.iterrows():
                mask = [0] * 6
                for col in cols:
                    val = row[col]
                    idx = self._get_range_index(val)
                    if idx != -1:
                        mask[idx] = 1
                range_targets.append(mask)
            
            range_targets = np.array(range_targets)
            
            # 2. Build Features for Gatekeepers
            # Feature: Range Saturation (How many times active in last 5 draws?)
            # Feature: Zero Streak (How many consecutive zeros?)
            X_gate = []
            
            train_limit = len(history) - 1
            valid_indices = range(10, train_limit)
            
            for i in valid_indices:
                features = []
                past_10 = range_targets[i-10:i] # Shape (10, 6)
                
                for r in range(6):
                    # Streak: count trailing zeros
                    col_data = past_10[:, r]
                    streak = 0
                    for val in reversed(col_data):
                        if val == 0: streak += 1
                        else: break
                    features.append(streak)
                    
                    # Saturation: sum of last 10
                    features.append(sum(col_data))
                    
                X_gate.append(features)
                
            X_gate = np.array(X_gate)
            
            # Train 6 independent models
            for r in range(6):
                y_r = range_targets[10:train_limit, r] # Shifted targets
                # Only train if we have mixed classes
                if len(set(y_r)) > 1: 
                    clf = xgb.XGBClassifier(
                        n_estimators=50, 
                        max_depth=3, 
                        eval_metric='logloss',
                        use_label_encoder=False
                    )
                    clf.fit(X_gate, y_r)
                    self.gatekeepers[r] = clf

        except Exception as e:
            print(f"Training Error: {e}")

    def predict(self, history: pd.DataFrame) -> list[int]:
        try:
            # 1. Lazy Train
            if not self.gatekeepers:
                self.train(history)
            
            # 2. Build Features for Current Draw Inference
            # Reconstruct the last 10 draws stats
            cols = [c for c in ['N1','N2','N3','N4','N5','N6'] if c in history.columns]
            last_10_draws = history.tail(10)
            
            recent_masks = []
            for _, row in last_10_draws.iterrows():
                mask = [0] * 6
                for col in cols:
                    val = row[col]
                    idx = self._get_range_index(val)
                    if idx != -1:
                        mask[idx] = 1
                recent_masks.append(mask)
            
            recent_masks = np.array(recent_masks)
            
            input_features = []
            for r in range(6):
                col_data = recent_masks[:, r]
                # Streak
                streak = 0
                for val in reversed(col_data):
                    if val == 0: streak += 1
                    else: break
                input_features.append(streak)
                # Saturation
                input_features.append(sum(col_data))
            
            input_features = np.array(input_features).reshape(1, -1)
            
            # 3. Predict The structure (The Gatekeeper)
            range_mask = []
            for r in range(6):
                if r in self.gatekeepers:
                    # Predict probability of being ACTIVE (1)
                    prob = self.gatekeepers[r].predict_proba(input_features)[0][1]
                    is_active = 1 if prob > 0.5 else 0
                    range_mask.append(is_active)
                else:
                    range_mask.append(1) # Default open
            
            # Safety: Ensure at least one is open
            if sum(range_mask) == 0:
                range_mask = [1, 1, 1, 1, 1, 1]

            return range_mask

        except Exception as e:
            print(f"Model Crash: {e}")
            return [1, 1, 1, 1, 1, 1]