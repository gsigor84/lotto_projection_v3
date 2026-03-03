import itertools
import collections
from models.base_model import BaseModel
import xgboost as xgb
import numpy as np
import pandas as pd
import random

class LogicXGBoost:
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
                else:
                    probs.append(0.0)

            ranked_indices = sorted(range(6), key=lambda k: probs[k], reverse=True)
            
            # Determine thresholds dynamically to be stricter than 0.5
            # Use median probability as a cutoff floor to reduce false positives
            median_prob = np.median(probs)
            cutoff = max(0.5, median_prob)

            # Build preliminary mask by thresholding probs
            prelim_mask = [1 if p >= cutoff else 0 for p in probs]

            # Count active ranges
            active_count = sum(prelim_mask)

            # To beat baseline always predicting all ones, must detect zeros carefully
            # If all 6 predicted active, we try to zero out 2 least confident
            if active_count == 6:
                zero_candidates = ranked_indices[-2:] # two with lowest probability
                final_mask = prelim_mask.copy()
                for idx in zero_candidates:
                    final_mask[idx] = 0
            else:
                # If active_count is less than 4, trust prelim_mask as is for sparsity
                # If active_count between 4-5, try to zero out some to increase sparsity
                final_mask = prelim_mask.copy()
                if 4 <= active_count <= 5:
                    # Zero out the lowest confidence to enforce stricter sparsity
                    zero_candidates = ranked_indices[-(active_count-3):]
                    for idx in zero_candidates:
                        final_mask[idx] = 0
                # If active_count < 4, keep as is for high precision on zero detection

            # Ensure final_mask has at least 1 active range to avoid empty prediction
            if sum(final_mask) == 0:
                # Pick top probability index as active
                final_mask[ranked_indices[0]] = 1
            
            return final_mask, probs

        except Exception as e:
            print(f"Model Crash: {e}")
            return [1, 1, 1, 1, 1, 1], []

    def predict(self, history: pd.DataFrame) -> list[int]:
        try:
            mask, _ = self.predict_detailed(history)
            return mask
        except Exception:
            return [1,1,1,1,1,1]