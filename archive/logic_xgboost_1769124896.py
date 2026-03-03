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
            if N < 20:
                return
            
            X_gate = []
            y_gate = []
            for i in range(10, N-1):
                features = []
                past10 = range_targets[i-10:i]
                for r in range(6):
                    col = past10[:, r]
                    streak = 0
                    for v in reversed(col):
                        if v == 0:
                            streak += 1
                        else:
                            break
                    features.append(streak)
                    features.append(col.sum())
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
                    n_estimators=50,      # Slightly more trees for stability
                    max_depth=4,          # Moderate depth for better learning
                    use_label_encoder=False,
                    eval_metric='logloss',
                    verbosity=0,
                    random_state=42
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
            last_10 = history.tail(10)
            recent_masks = []
            for _, row in last_10.iterrows():
                mask = [0]*6
                for col in cols:
                    val = row[col]
                    idx = self._get_range_index(val)
                    if idx != -1:
                        mask[idx] = 1
                recent_masks.append(mask)
            recent_masks = np.array(recent_masks)
            if len(recent_masks) < 10:
                pad = np.zeros((10 - len(recent_masks), 6), dtype=int)
                recent_masks = np.vstack([pad, recent_masks])
            features = []
            for r in range(6):
                col = recent_masks[:, r]
                streak = 0
                for v in reversed(col):
                    if v == 0:
                        streak += 1
                    else:
                        break
                features.append(streak)
                features.append(col.sum())
            features = np.array(features).reshape(1, -1)

            result_mask = []
            for r in range(6):
                clf = self.gatekeepers.get(r, None)
                if clf is not None:
                    prob = clf.predict_proba(features)[0][1]
                    # Use a slightly lower threshold to catch more positives safely
                    result_mask.append(1 if prob > 0.4 else 0)
                else:
                    # Default to 1 to avoid false negatives
                    result_mask.append(1)

            if sum(result_mask) == 0:
                return [1,1,1,1,1,1]
            return result_mask

        except Exception as e:
            print(f"Model Crash: {e}")
            return [1,1,1,1,1,1]