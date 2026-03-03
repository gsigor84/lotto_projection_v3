import pandas as pd
import random
from collections import Counter
from models.base_model import BaseModel
import numpy as np

class LogicGemini(BaseModel):
    def predict(self, history: pd.DataFrame) -> list[int]:
        total_numbers = 59
        numbers_per_draw = 6

        if history.empty or len(history) < 50:
            return sorted(random.sample(range(1, total_numbers + 1), numbers_per_draw))

        # Use up to last 200 draws for more stable long-term stats but emphasize recent draws
        max_draws = min(len(history), 200)
        recent_draws = history.tail(max_draws)

        # Extract all numbers into numpy array for efficient processing
        # Filter for only numeric columns (N1 through N6)
        cols = ['N1', 'N2', 'N3', 'N4', 'N5', 'N6']
        # Ensure we only check columns that actually exist
        cols = [c for c in cols if c in recent_draws.columns]
        
        all_numbers = recent_draws[cols].values.astype(int)
        flat_numbers = all_numbers.flatten()

        # Calculate frequencies using rolling windows for multiple scales
        # Convert history DataFrame (each row is one draw) to numpy array for efficiency
        freq_array = np.zeros((max_draws, total_numbers + 1), dtype=int)
        for i, row in enumerate(all_numbers):
            for num in row:
                freq_array[i, num] += 1

        # Rolling sums for last 10, 30, 60, 100 draws (if available)
        def rolling_freq(window):
            if max_draws < window:
                return freq_array.sum(axis=0)
            return freq_array[-window:].sum(axis=0)

        freq_10 = rolling_freq(10)
        freq_30 = rolling_freq(30)
        freq_60 = rolling_freq(60)
        freq_100 = rolling_freq(100)

        # Normalize frequencies by window size and numbers per draw
        norm_10 = freq_10 / 10 / numbers_per_draw
        norm_30 = freq_30 / 30 / numbers_per_draw
        norm_60 = freq_60 / 60 / numbers_per_draw
        norm_100 = freq_100 / 100 / numbers_per_draw

        # Momentum metrics: recent freq changes between windows
        momentum_10_30 = norm_10 - norm_30
        momentum_30_60 = norm_30 - norm_60
        momentum_60_100 = norm_60 - norm_100

        base_freq = 1 / total_numbers  # baseline uniform frequency per number (~0.0169)

        # Identify hot numbers based on:
        # High normalized freq in last 10 draws compared to longer windows
        # Positive momentum and recent increasing trend
        hot_scores = {}
        cold_scores = {}
        neutral_scores = {}

        for num in range(1, total_numbers + 1):
            f10 = norm_10[num]
            f30 = norm_30[num]
            f60 = norm_60[num]
            m10_30 = momentum_10_30[num]
            m30_60 = momentum_30_60[num]
            m60_100 = momentum_60_100[num]

            # Hot if freq high in last 10, significantly above longer averages, with positive recent momentum
            if f10 > base_freq * 2.0 and f10 > f30 + 0.05 and m10_30 > 0.02 and m30_60 > 0:
                hot_scores[num] = (f10, m10_30, m30_60)
            # Cold if freq very low recently and negative momentums, indicating potential rebound numbers
            elif f10 < base_freq * 0.7 and m10_30 < -0.02 and m30_60 < -0.01:
                cold_scores[num] = (f10, m10_30, m30_60)
            else:
                # Neutral: score by stability (freq close to base freq) and moderate momentum
                stability_score = 1 - abs(f10 - base_freq)  # closer to base freq is better
                momentum_score = 1 - abs(m10_30)           # lower momentum magnitude is better (stable)
                neutral_scores[num] = (stability_score, momentum_score)

        # Sort hot numbers by combined momentum and freq descending
        hot_sorted = sorted(hot_scores.keys(), key=lambda n: (hot_scores[n][1] + hot_scores[n][2], hot_scores[n][0]), reverse=True)
        # Sort cold numbers by increasing freq (lowest first) to pick rebound candidates
        cold_sorted = sorted(cold_scores.keys(), key=lambda n: (cold_scores[n][1], cold_scores[n][0]))
        # Sort neutral by stability + low momentum descending
        neutral_sorted = sorted(neutral_scores.keys(), key=lambda n: (neutral_scores[n][0] + neutral_scores[n][1]), reverse=True)

        picks = []

        # Strategy:
        # Pick 3 hot numbers (highest confidence)
        hot_to_pick = min(3, len(hot_sorted))
        if hot_to_pick > 0:
            picks.extend(random.sample(hot_sorted[:hot_to_pick * 3], hot_to_pick))

        # Pick 2 stable neutral numbers (steady performers)
        neutral_to_pick = min(2, len(neutral_sorted))
        if neutral_to_pick > 0:
            picks.extend(random.sample(neutral_sorted[:neutral_to_pick * 4], neutral_to_pick))

        # Pick 1 cold number that shows signs of momentum improving from coldest
        cold_candidates = [num for num in cold_sorted if momentum_10_30[num] > -0.05]
        cold_to_pick = 1 if cold_candidates else 0
        if cold_to_pick > 0:
            picks.extend(random.sample(cold_candidates[:3], cold_to_pick))

        # Fill remaining picks by best available neutral and hot candidates avoiding duplicates
        remaining = numbers_per_draw - len(picks)
        combined_pool = [n for n in hot_sorted + neutral_sorted + cold_sorted if n not in picks]

        if remaining > 0:
            picks.extend(random.sample(combined_pool[:remaining * 5], remaining))

        # Final safeguard: Fill with random numbers if fewer than needed
        while len(picks) < numbers_per_draw:
            candidate = random.randint(1, total_numbers)
            if candidate not in picks:
                picks.append(candidate)

        return sorted(picks)