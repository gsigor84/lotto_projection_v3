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

        # If insufficient history, return random picks
        if history.empty or len(history) < 40:
            return sorted(random.sample(range(1, total_numbers + 1), numbers_per_draw))

        # Use recent 50 draws for frequency and pattern analysis
        recent_draws = history.tail(50)
        draws_array = recent_draws[cols].values.astype(int)

        # Count occurrence of each number in last 50 draws
        freq_50 = np.zeros(total_numbers + 1, dtype=int)
        for draw in draws_array:
            for num in draw:
                freq_50[num] += 1

        # Calculate rolling average frequency over last 50 draws (expected freq ~ 6*50/59 ~5.08)
        base_freq = numbers_per_draw * 50 / total_numbers

        # Identify hot numbers by high frequency in last 20 draws and positive recent momentum
        last_20 = recent_draws.tail(20)[cols].values.astype(int)
        freq_20 = np.zeros(total_numbers + 1, dtype=int)
        for draw in last_20:
            for num in draw:
                freq_20[num] += 1

        # Identify momentum as change in frequency from last 20 to last 10 draws
        last_10 = recent_draws.tail(10)[cols].values.astype(int)
        freq_10 = np.zeros(total_numbers + 1, dtype=int)
        for draw in last_10:
            for num in draw:
                freq_10[num] += 1

        momentum = freq_10 - (freq_20 / 2)  # compare last 10 freq to half of last 20 freq to detect acceleration

        hot_candidates = []
        cold_candidates = []
        stable_candidates = []

        # Define thresholds for hot and cold picks dynamically based on distribution
        freq_threshold_hot = np.percentile(freq_20[1:], 85)  # top 15%
        freq_threshold_cold = np.percentile(freq_50[1:], 25)  # bottom 25%

        for num in range(1, total_numbers + 1):
            f20 = freq_20[num]
            f50 = freq_50[num]
            m = momentum[num]

            # Hot: High recent frequency and positive momentum
            if f20 >= freq_threshold_hot and m > 0:
                hot_candidates.append((num, f20, m))
                continue

            # Cold: Low overall frequency but positive momentum (potential rebound)
            if f50 <= freq_threshold_cold and m > 0:
                cold_candidates.append((num, f50, m))
                continue

            # Stable: Frequency close to average (within 10%) and low momentum
            freq_deviation = abs(f50 - base_freq)
            if freq_deviation <= base_freq * 0.1 and abs(m) <= 1:
                stable_candidates.append((num, -freq_deviation, -abs(m)))

        # Sort hot candidates by frequency and momentum descending
        hot_candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
        # Sort cold candidates by frequency ascending (fewer freq better) and momentum descending
        cold_candidates.sort(key=lambda x: ( -x[1], x[2]), reverse=True)
        # Sort stable candidates by closeness to average freq and minimal momentum
        stable_candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)

        picks = []

        # Pick 3 hot numbers max
        for num, _, _ in hot_candidates[:3]:
            if num not in picks:
                picks.append(num)
            if len(picks) == numbers_per_draw:
                break

        # Pick 2 cold numbers max
        if len(picks) < numbers_per_draw:
            for num, _, _ in cold_candidates[:2]:
                if num not in picks:
                    picks.append(num)
                if len(picks) == numbers_per_draw:
                    break

        # Fill remainder with stable numbers
        if len(picks) < numbers_per_draw:
            for num, _, _ in stable_candidates:
                if num not in picks:
                    picks.append(num)
                if len(picks) == numbers_per_draw:
                    break

        # If still not enough picks, fill with most frequent numbers overall excluding already picked
        if len(picks) < numbers_per_draw:
            freq_50_sorted = np.argsort(freq_50)[::-1]
            for num in freq_50_sorted:
                if num == 0 or num in picks:
                    continue
                picks.append(num)
                if len(picks) == numbers_per_draw:
                    break

        # Final safeguard: ensure unique picks
        picks = list(dict.fromkeys(picks))
        while len(picks) < numbers_per_draw:
            candidate = random.randint(1, total_numbers)
            if candidate not in picks:
                picks.append(candidate)

        return sorted(picks)