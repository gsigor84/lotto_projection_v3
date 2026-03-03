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
                    random_state=42,
                    scale_pos_weight=wpos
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

                    # Adjusted thresholds to better detect true zeros
                    threshold = 0.3
                    if zero_streak >= 10:
                        threshold = 0.04
                    elif zero_streak >= 8:
                        threshold = 0.07
                    elif zero_streak >= 5:
                        threshold = 0.12
                    elif long_heat <= 3:
                        threshold = 0.10
                    elif long_heat >= 22:
                        threshold = 0.60
                    elif long_heat >= 18:
                        threshold = 0.48

                    predicted = 1 if prob > threshold else 0
                    result_mask.append(predicted)
                else:
                    result_mask.append(1)
                    probs.append(1.0)

            zeros_count = result_mask.count(0)

            # Must have exactly 2 zeros if possible to beat baseline
            if zeros_count == 0 and probs:
                weakest_idx = probs.index(min(probs))
                result_mask[weakest_idx] = 0
                zeros_count = 1

            if zeros_count > 2:
                zero_indices = [i for i, v in enumerate(result_mask) if v == 0]
                zero_probs = [(probs[i], i) for i in zero_indices]
                zero_probs.sort()  # Keep zeros with lowest activation probs (most certain zeros)
                for _, idx in zero_probs[2:]:
                    result_mask[idx] = 1
                zeros_count = 2

            # If only 1 zero, try to set a second zero if any low prob available
            if zeros_count == 1 and probs:
                candidates = [(p,i) for i,p in enumerate(probs) if result_mask[i] == 1]
                candidates.sort()
                if candidates and candidates[0][0] < 0.25:
                    result_mask[candidates[0][1]] = 0

            # Final safety check to keep exactly 2 zeros if dataset allows
            zeros_count = result_mask.count(0)
            if zeros_count > 2:
                # force back to 2 zeros max
                zero_indices = [i for i, v in enumerate(result_mask) if v == 0]
                for idx in zero_indices[2:]:
                    result_mask[idx] = 1
            elif zeros_count < 1:
                # force one zero minimum
                weakest_idx = probs.index(min(probs)) if probs else 0
                result_mask[weakest_idx] = 0

            return result_mask

        except Exception as e:
            print(f"Model Crash: {e}")
            return [1, 1, 1, 1, 1, 1]