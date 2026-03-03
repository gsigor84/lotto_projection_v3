import random
import itertools
import collections
from models.base_model import BaseModel
import xgboost as xgb
import numpy as np
import pandas as pd

class LogicXGBoost:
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
                # Not enough data, skip training
                return
            
            X_gate = []
            y_gate = []
            for i in range(20, N-1):
                features = []
                past20 = range_targets[i-20:i]
                for r in range(6):
                    col = past20[:, r]
                    # Calculate longest zero streak at the end (max gap)
                    streak = 0
                    for v in reversed(col):
                        if v == 0:
                            streak += 1
                        else:
                            break
                    # Frequency of active in past window
                    freq = col.sum()
                    # Ratio of active in past window
                    ratio = freq / 20
                    features.append(streak)
                    features.append(freq)
                    features.append(ratio)
                X_gate.append(features)
                y_gate.append(range_targets[i+1])

            X_gate = np.array(X_gate)
            y_gate = np.array(y_gate)
            self.gatekeepers = {}
            # Train one classifier per range
            for r in range(6):
                y_r = y_gate[:, r]
                if len(np.unique(y_r)) <= 1:
                    continue
                clf = xgb.XGBClassifier(
                    n_estimators=100,
                    max_depth=3,
                    use_label_encoder=False,
                    eval_metric='logloss',
                    verbosity=0,
                    random_state=42,
                    scale_pos_weight=max(1, np.sum(y_r==0)/max(1,np.sum(y_r==1))) # handle imbalance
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
            for r in range(6):
                col = recent_masks[:, r]
                streak = 0
                for v in reversed(col):
                    if v == 0:
                        streak += 1
                    else:
                        break
                freq = col.sum()
                ratio = freq / 20
                features.append(streak)
                features.append(freq)
                features.append(ratio)
            features = np.array(features).reshape(1, -1)

            result_mask = []
            for r in range(6):
                clf = self.gatekeepers.get(r, None)
                if clf is not None:
                    prob = clf.predict_proba(features)[0][1]
                    # Lower threshold for predicting empty to identify zeros better
                    predicted = 1 if prob > 0.25 else 0
                    result_mask.append(predicted)
                else:
                    # If missing classifier, assume active
                    result_mask.append(1)

            # If all zero (unlikely), revert to all ones (baseline)
            if sum(result_mask) == 0:
                return [1,1,1,1,1,1]
            return result_mask

        except Exception as e:
            print(f"Model Crash: {e}")
            return [1,1,1,1,1,1]