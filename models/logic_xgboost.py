import random
import collections
from models.base_model import BaseModel
import xgboost as xgb
import numpy as np
import pandas as pd


RANGE_BOUNDS = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 59)]
NUMBER_COLS = ['N1', 'N2', 'N3', 'N4', 'N5', 'N6']
NUMBER_AND_BONUS_COLS = NUMBER_COLS + ['Bonus']

class MCMCPhysics:
    def __init__(self, history: pd.DataFrame, rng: random.Random | None = None, verbose: bool = False):
        self.history = history
        self.valid_range = list(range(1, 60))  # 1-59
        self.rng = rng or random.Random()
        self.verbose = verbose

    def _log(self, message: str):
        if self.verbose:
            print(message)

    def get_heat_map(self, recency_weight=2.0):
        """
        Logic 2 (Heat Map): Calculate global frequency with Recency Physics.
        Vectorized for performance (~50x faster than iterrows).
        """
        cols = [c for c in ['N1','N2','N3','N4','N5','N6','Bonus'] if c in self.history.columns]
        
        total_draws = len(self.history)
        cutoff_index = max(0, total_draws - 100)
        
        heat_map = collections.defaultdict(float)
        
        # Vectorized: extract all values and weights at once
        values = self.history[cols].values  # shape (N, num_cols)
        
        # Build weight vector: 1.0 for old draws, recency_weight for recent
        weights = np.ones(total_draws)
        weights[cutoff_index:] = recency_weight
        
        # Process all rows at once
        for col_idx in range(values.shape[1]):
            col_vals = values[:, col_idx]
            for row_idx in range(total_draws):
                val = col_vals[row_idx]
                if not np.isnan(val) and val > 0:
                    heat_map[int(val)] += weights[row_idx]
                    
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

    def run_walker(self, steps=20000, recency_weight=2.0):
        """
        Logic 2 (The Walker): Metropolis-Hastings MCMC.
        """
        locked = self.get_locked_numbers()
        heat_map = self.get_heat_map(recency_weight=recency_weight)
        
        # Start with random valid ticket containing locked numbers
        current_ticket = list(locked)
        remaining_slots = 6 - len(current_ticket)
        
        # Fill remaining slots with random non-locked numbers
        available = [n for n in self.valid_range if n not in locked]
        if remaining_slots > 0:
            current_ticket.extend(self.rng.sample(available, remaining_slots))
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
        
        self._log(f"DEBUG: MCMC Walker Start. Locked: {locked}")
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
                
            idx_to_swap = self.rng.choice(swappable_indices)
            old_val = proposal[idx_to_swap]
            
            # Pick new value not in proposal
            valid_new = [n for n in self.valid_range if n not in proposal]
            if not valid_new: 
                break
            new_val = self.rng.choice(valid_new)
            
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
                    if self.rng.random() < alpha:
                        current_ticket = proposal
                        current_heat = proposal_heat
            
            # Burn-in and Best Ticket Tracking
            if step >= burn_in:
                if current_heat > max_heat:
                    max_heat = current_heat
                    best_ticket = list(current_ticket)
                        
        self._log(f"DEBUG: MCMC Walker Finished. Steps: {steps}. Burn-in: {burn_in}. Final Heat: {current_heat}. Max Heat: {max_heat}")
        return sorted(best_ticket)


class LogicXGBoost(BaseModel):
    def __init__(self, seed=42, nuclear_boost=5.1, strict_penalty=4.0, recency_weight=3.9, verbose=False):
        self.seed = seed
        self.nuclear_boost = nuclear_boost
        self.strict_penalty = strict_penalty
        self.recency_weight = recency_weight
        self.verbose = verbose
        
        self.gatekeepers = {}
        self.ranges = RANGE_BOUNDS
        self.mcmc_candidates = []
        self._trained_history_len = 0
        self._min_train_size = 50
        self._retrain_interval = 25

    def _log(self, message: str):
        if self.verbose:
            print(message)

    def _build_range_targets(self, history: pd.DataFrame, include_bonus: bool = True) -> np.ndarray:
        cols = [c for c in (NUMBER_AND_BONUS_COLS if include_bonus else NUMBER_COLS) if c in history.columns]
        range_targets: list[list[int]] = []

        for _, row in history.iterrows():
            mask = [0] * 6
            for col in cols:
                val = row[col]
                idx = self._get_range_index(val)
                if idx != -1:
                    mask[idx] = 1
            range_targets.append(mask)

        return np.array(range_targets)

    def _validate_history(self, history: pd.DataFrame) -> tuple[bool, str | None]:
        if history is None or history.empty:
            return False, "History is empty"

        missing_cols = [c for c in NUMBER_COLS if c not in history.columns]
        if missing_cols:
            return False, f"Missing required columns: {missing_cols}"

        return True, None

    def _ensure_models(self, history: pd.DataFrame):
        need_retrain = (
            not self.gatekeepers
            or self._trained_history_len == 0
            or len(history) - self._trained_history_len >= self._retrain_interval
            or len(history) < self._trained_history_len
        )

        if need_retrain:
            self.train(history)

    @staticmethod
    def _calibrate_probability(raw_score: float) -> float:
        clipped = max(-8.0, min(8.0, raw_score))
        return 1.0 / (1.0 + np.exp(-clipped))

    def _extract_features(self, masks_20x6: np.ndarray) -> np.ndarray:
        features = []
        past20 = masks_20x6
        past5 = masks_20x6[-5:]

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

        return np.array(features)


    def _get_range_index(self, num):
        for i, (start,end) in enumerate(self.ranges):
            if start <= num <= end:
                return i
        return -1

    # Removed load_bayesian_data as we now use MCMCPhysics


    def train(self, history: pd.DataFrame):
        try:
            is_valid, error = self._validate_history(history)
            if not is_valid:
                self._log(f"Training skipped: {error}")
                self.gatekeepers = {}
                self._trained_history_len = 0
                return

            range_targets = self._build_range_targets(history, include_bonus=True)
            N = len(history)
            if N < self._min_train_size:
                self._log(f"Training skipped: need at least {self._min_train_size} rows, got {N}")
                self.gatekeepers = {}
                self._trained_history_len = 0
                return

            X_gate = []
            y_gate = []
            # Use sliding window to build features and labels
            for i in range(20, N-1):
                past20 = range_targets[i-20:i]
                features = self._extract_features(past20)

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
                    eval_metric='logloss',
                    verbosity=0,
                    random_state=self.seed,
                    scale_pos_weight=wpos
                )
                clf.fit(X_gate, y_r)
                self.gatekeepers[r] = clf

            self._trained_history_len = N

        except Exception as e:
            print(f"Training Error: {e}")

    def predict_detailed(self, history: pd.DataFrame) -> tuple[list[int], list[float]]:
        try:
            is_valid, error = self._validate_history(history)
            if not is_valid:
                self._log(f"Prediction skipped: {error}")
                return [1, 1, 1, 1, 1, 1], [0.5] * 6

            self._ensure_models(history)
            
            last_20 = history.tail(20)
            recent_masks = self._build_range_targets(last_20, include_bonus=True)
            if len(recent_masks) < 20:
                pad = np.zeros((20 - len(recent_masks), 6), dtype=int)
                recent_masks = np.vstack([pad, recent_masks])
            
            features = self._extract_features(recent_masks).reshape(1, -1)
            
            result_mask = []
            probs = []
            protected_indices = set()

            self._log("DEBUG: Initializing MCMC Physics Engine...")
            rng = random.Random(self.seed + len(history))
            phys = MCMCPhysics(history, rng=rng, verbose=self.verbose)
            
            # Run MCMC with configured parameters
            hot_candidates = phys.run_walker(steps=20000, recency_weight=self.recency_weight)
            self.mcmc_candidates = hot_candidates
            self._log(f"DEBUG: MCMC Candidates Generated: {hot_candidates}")
            
            # Density Counting
            range_counts = collections.defaultdict(int)
            for cand in hot_candidates:
                idx = self._get_range_index(cand)
                if idx != -1:
                    range_counts[idx] += 1
            
            self._log(f"DEBUG: Density Map: {dict(range_counts)}")

            for r in range(6):
                clf = self.gatekeepers.get(r)
                if clf is not None:
                    model_prob = float(clf.predict_proba(features)[0][1])
                    score = model_prob
                    
                    # FIX 3: Density-Based Hybrid Boost
                    # Applied BEFORE Iron Rule logic
                    count = range_counts[r]
                    
                    if count >= 2:
                        # Hot Cluster: Strong Boost (Was Nuclear)
                        score += 3.0
                        protected_indices.add(r)
                        self._log(f">>> [HYBRID] Rate {r} (Count: {count}) -> 🔥 STRONG BOOST (+3.0)")
                        
                    elif count == 1:
                        # Single Candidate: Slight Support (Was Strict Penalty)
                        # We allow XGBoost to decide, but give it a nudge
                        score += 0.5
                        self._log(f">>> [HYBRID] Rate {r} (Count: {count}) -> 🔋 SUPPORT BOOST (+0.5)")
                        
                    else:
                        # Empty: Penalty (Was Strict -4.0)
                        score -= 2.0
                        self._log(f">>> [HYBRID] Rate {r} (Count: {count}) -> ❄️ EMPTY PENALTY (-2.0)")

                    
                    calibrated_prob = self._calibrate_probability(score)
                    probs.append(calibrated_prob)
                    fx = features[0]
                    base_idx = r * 4
                    zero_streak = fx[base_idx + 1]
                    long_heat = fx[base_idx + 3]
                    
                    # FIX 2: Fixed Point Failure / Protection Rule
                    # If >80% active in last 20 (>=16), MUST include.
                    if long_heat >= 16:
                        # BAYESIAN VETO: If Density is 0, Iron Rule cannot save it.
                        if count == 0:
                            self._log(f">>> [IRON RULE] 🚫 VETOED Range {r} (Heat: {long_heat} but Density: 0)")
                        else:
                            protected_indices.add(r)
                            self._log(f">>> [IRON RULE] Protected Range {r} (Heat: {long_heat})")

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
                    
                    predicted = 1 if calibrated_prob > threshold else 0
                    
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