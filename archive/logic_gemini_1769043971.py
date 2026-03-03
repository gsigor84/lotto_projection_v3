import pandas as pd
import random
from models.base_model import BaseModel
import numpy as np

class LogicGemini(BaseModel):
    def predict(self, history: pd.DataFrame) -> list[int]:
        total_numbers = 59
        numbers_per_draw = 6
        cols = ['N1', 'N2', 'N3', 'N4', 'N5', 'N6']
        cols = [c for c in cols if c in history.columns]

        # Early return random picks if insufficient data
        if history.empty or len(history) < 50:
            return sorted(random.sample(range(1, total_numbers + 1), numbers_per_draw))

        draws = history[cols].values.astype(int)

        # Compute frequency for entire history
        freq_full = np.zeros(total_numbers + 1, dtype=int)
        for draw in draws:
            for num in draw:
                freq_full[num] += 1

        # Function to compute frequency in recent window
        def freq_in_window(window_size):
            recent_draws = history.tail(window_size)[cols].values.astype(int)
            freq = np.zeros(total_numbers + 1, dtype=int)
            for d in recent_draws:
                for n in d:
                    freq[n] += 1
            return freq

        window_sizes = [50, 30, 20, 10, 5]
        freq_windows = {w: freq_in_window(w) for w in window_sizes}

        # Rolling averages normalized by respective window sizes
        rolling_avgs = {w: freq_windows[w] / w for w in window_sizes}

        # Derive momentum as difference between shortest (5) and longest (50) window averages
        momentum = rolling_avgs[5] - rolling_avgs[50]

        # Instead of static percentile thresholds, define adaptive thresholds to select hot/cold
        freq_5 = freq_windows[5]
        # Select hot numbers that appear frequently in last 5 draws and have positive momentum
        threshold_hot = max(np.percentile(freq_5[1:], 80), 1)
        hot_numbers = [
            (num, freq_5[num], momentum[num])
            for num in range(1, total_numbers + 1)
            if freq_5[num] >= threshold_hot and momentum[num] > 0
        ]
        hot_numbers.sort(key=lambda x: (x[2], x[1]), reverse=True)  # momentum then freq

        # Cold numbers are those with overall low frequency but recent spike in momentum
        threshold_cold = np.percentile(freq_full[1:], 30)
        cold_candidates = [
            (num, freq_full[num], momentum[num])
            for num in range(1, total_numbers + 1)
            if freq_full[num] <= threshold_cold and momentum[num] > 0.02
        ]
        cold_candidates.sort(key=lambda x: (x[2], -x[1]), reverse=True)  # momentum then low freq

        # Stable numbers: those near average freq and low momentum absolute
        avg_freq = numbers_per_draw * len(history) / total_numbers
        stable_numbers = [
            (num, -abs(freq_full[num] - avg_freq))
            for num in range(1, total_numbers + 1)
            if abs(momentum[num]) <= 0.02 and abs(freq_full[num] - avg_freq) <= avg_freq * 0.25
        ]
        stable_numbers.sort(key=lambda x: x[1], reverse=True)  # closest to avg freq preferred

        picks = []

        # Enhanced Strategy:
        # 1. Pick top 2 hot numbers with strongest momentum and frequency
        for num, _, _ in hot_numbers[:2]:
            if num not in picks:
                picks.append(num)
            if len(picks) == numbers_per_draw:
                break

        # 2. Add 2 cold rebound candidates with notable momentum to capture recent uptrend
        if len(picks) < numbers_per_draw:
            for num, _, _ in cold_candidates[:2]:
                if num not in picks:
                    picks.append(num)
                if len(picks) == numbers_per_draw:
                    break

        # 3. Fill 1 or 2 spots with stable numbers to balance picks
        if len(picks) < numbers_per_draw:
            for num, _ in stable_numbers:
                if num not in picks:
                    picks.append(num)
                if len(picks) == numbers_per_draw:
                    break

        # 4. If still short, pick numbers appearing frequently in last 10 draws but not picked yet
        freq_10 = freq_windows[10]
        freq_sorted_10 = np.argsort(freq_10)[::-1]
        for num in freq_sorted_10:
            if num == 0 or num in picks:
                continue
            picks.append(num)
            if len(picks) == numbers_per_draw:
                break

        # 5. Final fallback: random unique picks to fill remaining spots
        while len(picks) < numbers_per_draw:
            candidate = random.randint(1, total_numbers)
            if candidate not in picks:
                picks.append(candidate)

        return sorted(picks)