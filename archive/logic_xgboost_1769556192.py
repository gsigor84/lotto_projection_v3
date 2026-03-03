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
            for r in range(6):
                y_r = y_gate[:, r]
                if len(np.unique(y_r)) <= 1:
                    continue
                pos = np.sum(y_r==1)
                neg = np.sum(y_r==0)
                wpos = max(1, neg / max(1, pos))
                clf = xgb.XGBClassifier(
                    n_estimators=800,
                    max_depth=5,
                    use_label_encoder=False,
                    eval_metric='logloss',
                    verbosity=0,
                    random_state=self.seed,
                    scale_pos_weight=wpos,
                    learning_rate=0.025,
                    subsample=0.9,
                    colsample_bytree=0.9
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
            probs = []
            for r in range(6):
                clf = self.gatekeepers.get(r)
                if clf is not None:
                    prob = clf.predict_proba(features)[0][1]
                    # sharpen probability to better distinguish
                    prob = prob ** 1.6
                    probs.append(prob)
                else:
                    probs.append(0.01)

            # Sort indices by probability descending
            ranked_indices = sorted(range(6), key=lambda k: probs[k], reverse=True)

            # Pick at least two zeros and at least one one, favoring zeros aggressively
            # We want sparsity: default all ones but then set zeros aggressive
            mask = [1]*6

            # Force at least two zeros in lowest probability ranges
            zero_candidates = ranked_indices[-3:]  # 3 lowest prob indices
            for idx in zero_candidates:
                mask[idx] = 0

            # Now, for top 3 indices, keep as ones if prob>0.5 else zero
            for idx in ranked_indices[:3]:
                if probs[idx] < 0.4:
                    mask[idx] = 0

            # If mask all ones (safe bet) forcibly zero one random low prob position to avoid penalty
            if sum(mask) == 6:
                low_idx = ranked_indices[-1]
                mask[low_idx] = 0

            # Enforce no mask is all zeros (no active range at all)
            if sum(mask) == 0:
                top_idx = ranked_indices[0]
                mask[top_idx] = 1

            # Final mask returned
            final_mask = [1 if val else 0 for val in mask]
            return final_mask
        except Exception:
            return [1,1,1,1,1,1]