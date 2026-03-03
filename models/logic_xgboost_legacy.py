import random
import itertools
import collections
from models.base_model import BaseModel
import xgboost as xgb
import numpy as np
import pandas as pd
import json
import os

class MCMCPhysics:
    def __init__(self, history: pd.DataFrame):
        self.history = history
        self.valid_range = list(range(1, 60))  # 1-59

    def get_heat_map(self):
        """
        Logic 2 (Heat Map): Calculate global frequency with Recency Physics.
        """
        cols = [c for c in ['N1','N2','N3','N4','N5','N6','Bonus'] if c in self.history.columns]
        
        # New: Recency Physics (Time-Weighted)
        # Last 100 draws get 2.0x weight.
        # Older draws get 1.0x weight.
        
        heat_map = collections.defaultdict(float)
        
        total_draws = len(self.history)
        cutoff_index = total_draws - 100
        if cutoff_index < 0:
            cutoff_index = 0
            
        # Iterate rows
        for idx, row in self.history.iterrows():
            weight = 2.0 if idx >= cutoff_index else 1.0
            
            for col in cols:
                val = row[col]
                if pd.notna(val) and val > 0:
                    heat_map[int(val)] += weight
                    
        return heat_map


    def get_locked_numbers(self):
        """
        Logic 1 (Iron Rule): Scan the last 10 draws.
        If a number appears >= 3 times, add it to a locked_numbers set.
        These are immutable anchors.
        """
        last_10 = self.history.tail(10)
        # Fix: Iron Rule respects Positional Structure (Slots), so IGNORE Bonus Ball
        cols = [c for c in ['N1','N2','N3','N4','N5','N6'] if c in self.history.columns]
        recent_numbers = last_10[cols].values.flatten()
        recent_numbers = [int(n) for n in recent_numbers if pd.notna(n) and n > 0]
        
        counts = collections.Counter(recent_numbers)
        # Explicitly >= 3
        return {num for num, count in counts.items() if count >= 3}



    def run_walker(self, steps=20000):
        """
        Logic 2 (The Walker): Metropolis-Hastings MCMC.
        """
        locked = self.get_locked_numbers()
        heat_map = self.get_heat_map()
        
        # Start with random valid ticket containing locked numbers
        current_ticket = list(locked)
        remaining_slots = 6 - len(current_ticket)
        
        # Fill remaining slots with random non-locked numbers
        available = [n for n in self.valid_range if n not in locked]
        if remaining_slots > 0:
            current_ticket.extend(random.sample(available, remaining_slots))
        elif remaining_slots < 0:
             # Should practically not happen unless >6 locked, but handle safely
            current_ticket = current_ticket[:6]
            
        current_ticket = sorted(current_ticket)
        
        # Helper to calculate Total Heat
        def get_total_heat(ticket):
            return sum(heat_map[n] for n in ticket)
            
        current_heat = get_total_heat(current_ticket)
        
        # Tracking Best Ticket (Optimize Mode)
        best_ticket = list(current_ticket)
        max_heat = current_heat
        
        print(f"DEBUG: MCMC Walker Start. Locked: {locked}")
        burn_in = 2000

        # The Walk
        for step in range(steps):
            # Proposal: Swap a non-locked number
            proposal = list(current_ticket)
            
            # Pick a random slot to try swapping
            swappable_indices = [i for i, n in enumerate(proposal) if n not in locked]
            
            if not swappable_indices:
                # If all locked, can't walk
                break
                
            idx_to_swap = random.choice(swappable_indices)
            old_val = proposal[idx_to_swap]
            
            # Pick new value not in proposal
            valid_new = [n for n in self.valid_range if n not in proposal]
            if not valid_new: 
                break
            new_val = random.choice(valid_new)
            
            proposal[idx_to_swap] = new_val
            
            # Calculate Heat
            proposal_heat = get_total_heat(proposal)
            
            # Metropolis Acceptance Criteria
            # We want to MAXIMIZE heat, so we accept if proposal_heat > current_heat
            # Or with probability based on ratio
            if proposal_heat > current_heat:
                current_ticket = proposal
                current_heat = proposal_heat
            else:
                # Acceptance probability
                # Avoid division by zero, though heat sum shouldn't be 0
                if current_heat > 0:
                    alpha = proposal_heat / current_heat
                    if random.random() < alpha:
                        current_ticket = proposal
                        current_heat = proposal_heat
            
            # Burn-in and Best Ticket Tracking
            if step >= burn_in:
                if current_heat > max_heat:
                    max_heat = current_heat
                    best_ticket = list(current_ticket)
                        
        print(f"DEBUG: MCMC Walker Finished. Steps: {steps}. Burn-in: {burn_in}. Final Heat: {current_heat}. Max Heat: {max_heat}")
        return sorted(best_ticket)


class LogicXGBoostLegacy(BaseModel):
    def __init__(self, seed=42):
        self.seed = seed
        self.gatekeepers = {}
        self.ranges = [(1,10),(11,20),(21,30),(31,40),(41,50),(51,59)]
        self.mcmc_candidates = []

    def _get_range_index(self, num):
        for i, (start,end) in enumerate(self.ranges):
            if start <= num <= end:
                return i
        return -1

    def train(self, history: pd.DataFrame):
        try:
            # FIX 1: Include Bonus Ball
            cols = [c for c in ['N1','N2','N3','N4','N5','N6','Bonus'] if c in history.columns]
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
            
            # FIX 1: Include Bonus Ball
            cols = [c for c in ['N1','N2','N3','N4','N5','N6','Bonus'] if c in history.columns]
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
            protected_indices = set()

            # Load MCMC Physics Engine
            print("DEBUG: Initializing MCMC Physics Engine (Legacy)...")
            phys = MCMCPhysics(history)
            hot_candidates = phys.run_walker()
            self.mcmc_candidates = hot_candidates
            print(f"DEBUG: MCMC Candidates Generated: {hot_candidates}")

            
            # Density Counting
            range_counts = collections.defaultdict(int)
            for cand in hot_candidates:
                idx = self._get_range_index(cand)
                if idx != -1:
                    range_counts[idx] += 1
            
            print(f"DEBUG: Density Map: {dict(range_counts)}")

            for r in range(6):
                clf = self.gatekeepers.get(r)
                if clf is not None:
                    prob = clf.predict_proba(features)[0][1]
                    
                    # FIX 3: Density-Based Hybrid Boost
                    # Applied BEFORE Iron Rule logic
                    count = range_counts[r]
                    
                    if count >= 2:
                        # Hot Cluster: Nuclear Boost
                        prob += 3.0
                        protected_indices.add(r)
                        print(f">>> [HYBRID] Rate {r} (Count: {count}) -> 🔥 NUCLEAR BOOST (+3.0)")
                    else:
                        # Weak/Empty: Aggressive Penalty (Strict Mode)
                        prob -= 3.0
                        print(f">>> [HYBRID] Rate {r} (Count: {count}) -> ❄️ STRICT PENALTY (-3.0)")
                    
                    probs.append(prob)
                    fx = features[0]
                    base_idx = r * 4
                    zero_streak = fx[base_idx + 1]
                    long_heat = fx[base_idx + 3]
                    
                    # FIX 2: Fixed Point Failure / Protection Rule
                    # If >80% active in last 20 (>=16), MUST include.
                    if long_heat >= 16:
                        # BAYESIAN VETO: If Density is 0, Iron Rule cannot save it.
                        if count == 0:
                            print(f">>> [IRON RULE] 🚫 VETOED Range {r} (Heat: {long_heat} but Density: 0)")
                        else:
                            protected_indices.add(r)
                            print(f">>> [IRON RULE] Protected Range {r} (Heat: {long_heat})")

                    threshold = 0.3
                    if zero_streak >= 10:
                        threshold = 0.04
                    elif zero_streak >= 8:
                        threshold = 0.07
                    elif zero_streak >= 5:
                        threshold = 0.12
                    elif long_heat <= 3:
                        threshold = 0.10
                    elif long_heat >= 18:
                        threshold = 0.48
                    
                    predicted = 1 if prob > threshold else 0
                    
                    # Force protected to 1
                    if r in protected_indices:
                        predicted = 1
                        
                    result_mask.append(predicted)
                else:
                    # Default safe prediction for missing models
                    result_mask.append(1)
                    probs.append(1.0)
            
            zeros_count = result_mask.count(0)
            
            # Enforce exactly 2 zeros (empty ranges) to maximize score
            # BUT: Respect protected_indices AND Boosted Ranges (treat as quasi-protected)
            
            if zeros_count == 0 and probs:
                # Find weakest UNPROTECTED
                candidates = [(probs[i], i) for i in range(6) if i not in protected_indices]
                if candidates:
                    curr_min_prob, weakest_idx = min(candidates)
                    result_mask[weakest_idx] = 0
                    zeros_count = 1
            
            if zeros_count > 2:
                # Too many zeros (too few ranges). Needs to turn zeros -> ones.
                # This is safe vs protection (turning 0 to 1).
                zero_indices = [i for i, v in enumerate(result_mask) if v == 0]
                zero_probs = [(probs[i], i) for i in zero_indices]
                zero_probs.sort()  # retain zeros with lowest probabilities
                # Keep the 2 lowest prob zeros, turn others to 1
                for _, idx in zero_probs[2:]:
                    result_mask[idx] = 1
                zeros_count = 2
            
            if zeros_count == 1 and probs:
                # Try to add another zero if confident, but ONLY from UNPROTECTED
                candidates = [(probs[i],i) for i in range(6) if result_mask[i] == 1 and i not in protected_indices]
                candidates.sort() # lowest prob first
                
                # Aggressively target 2nd zero. Only keep 1-Zero if VERY CONFIDENT (> 0.85)
                # If the lowest prob candidate is < 0.85, kill it.
                if candidates and candidates[0][0] < 0.85:
                    result_mask[candidates[0][1]] = 0
                    zeros_count += 1
            
            # Final clamp to exactly 2 zeros (if possible)
            zeros_count = result_mask.count(0)
            if zeros_count > 2:
                zero_indices = [i for i, v in enumerate(result_mask) if v == 0]
                for idx in zero_indices[2:]:
                    result_mask[idx] = 1
            elif zeros_count < 1:
                # Need to kill one more, only UNPROTECTED
                candidates = [(probs[i], i) for i in range(6) if i not in protected_indices]
                if candidates:
                    _, weakest_idx = min(candidates)
                    result_mask[weakest_idx] = 0
            
            # Fix 1: Ensure Clean Python Ints for Return
            result_mask = [int(x) for x in result_mask]
            
            return result_mask, probs
            
        except Exception as e:
            print(f"Model Crash: {e}")
            return [1, 1, 1, 1, 1, 1], []

    def predict(self, history: pd.DataFrame) -> list[int]:
        mask, _ = self.predict_detailed(history)
        return mask
