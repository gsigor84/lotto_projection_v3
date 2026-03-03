import pandas as pd
import random
from models.base_model import BaseModel
import numpy as np

class LogicGemini(BaseModel):
    def predict(self, history: pd.DataFrame) -> list[int]:
        total_numbers = 59
        numbers_per_draw = 6

        if history.empty or len(history) < 50:
            return sorted(random.sample(range(1, total_numbers + 1), numbers_per_draw))

        # Use last 150 draws for balanced recent and medium-term info
        max_draws = min(len(history), 150)
        recent_draws = history.tail(max_draws)

        cols = ['N1', 'N2', 'N3', 'N4', 'N5', 'N6']
        cols = [c for c in cols if c in recent_draws.columns]
        all_numbers = recent_draws[cols].values.astype(int)

        # Frequency array: rows=draws, cols=numbers, count occurrences
        freq_array = np.zeros((max_draws, total_numbers + 1), dtype=int)
        for i, row in enumerate(all_numbers):
            for num in row:
                freq_array[i, num] += 1

        def rolling_freq(window):
            if max_draws < window:
                return freq_array.sum(axis=0)
            return freq_array[-window:].sum(axis=0)

        # Calculate rolling frequencies for recent windows
        freq_5 = rolling_freq(5)
        freq_15 = rolling_freq(15)
        freq_50 = rolling_freq(50)

        # Normalize frequencies
        norm_5 = freq_5 / 5 / numbers_per_draw
        norm_15 = freq_15 / 15 / numbers_per_draw
        norm_50 = freq_50 / 50 / numbers_per_draw

        base_freq = 1 / total_numbers

        # Momentum: change of normalized freq between windows
        momentum_5_15 = norm_5 - norm_15
        momentum_15_50 = norm_15 - norm_50

        hot_candidates = {}
        cold_candidates = {}
        stable_candidates = {}

        for num in range(1, total_numbers + 1):
            f5 = norm_5[num]
            f15 = norm_15[num]
            f50 = norm_50[num]
            m5_15 = momentum_5_15[num]
            m15_50 = momentum_15_50[num]

            # Hot: strong recent freq, higher than medium & long term, positive momentum
            if f5 > base_freq * 1.8 and f5 > f15 + 0.04 and m5_15 > 0.015:
                hot_candidates[num] = (f5, m5_15)
                continue

            # Cold: very low freq recently, negative momentum but showing slight increase last 5 draws (possible rebound)
            # So pick cold numbers which are low freq but positive short momentum
            if f5 < base_freq * 0.5 and m5_15 > 0.005:
                cold_candidates[num] = (f5, m5_15)
                continue

            # Stable: freq near base freq with low momentum magnitude
            stability_score = 1 - abs(f15 - base_freq)
            momentum_score = 1 - abs(m5_15)
            stable_candidates[num] = (stability_score, momentum_score)

        # Sort candidates
        hot_sorted = sorted(hot_candidates.keys(), key=lambda n: (hot_candidates[n][1] + hot_candidates[n][0]), reverse=True)
        cold_sorted = sorted(cold_candidates.keys(), key=lambda n: (cold_candidates[n][1] - cold_candidates[n][0]), reverse=True)
        stable_sorted = sorted(stable_candidates.keys(), key=lambda n: (stable_candidates[n][0] + stable_candidates[n][1]), reverse=True)

        picks = []

        # Pick hot numbers first (3)
        hot_to_pick = min(3, len(hot_sorted))
        if hot_to_pick > 0:
            picks.extend(random.sample(hot_sorted[:hot_to_pick * 3], hot_to_pick))

        # Pick cold "rebound" numbers (2)
        cold_to_pick = min(2, len(cold_sorted))
        if cold_to_pick > 0:
            picks.extend(random.sample(cold_sorted[:cold_to_pick * 4], cold_to_pick))

        # Pick stable numbers (1)
        stable_to_pick = 1
        stable_candidates = [n for n in stable_sorted if n not in picks]
        if stable_candidates and stable_to_pick > 0:
            picks.extend(random.sample(stable_candidates[:stable_to_pick * 4], stable_to_pick))

        # Fill remaining picks with best of hot, cold and stable avoiding duplicates
        remaining = numbers_per_draw - len(picks)
        combined_pool = [n for n in hot_sorted + cold_sorted + stable_sorted if n not in picks]

        if remaining > 0 and combined_pool:
            picks.extend(random.sample(combined_pool[:remaining * 5], remaining))

        # Final safeguard: fill random unique picks
        while len(picks) < numbers_per_draw:
            candidate = random.randint(1, total_numbers)
            if candidate not in picks:
                picks.append(candidate)

        return sorted(picks)