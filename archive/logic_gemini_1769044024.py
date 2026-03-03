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

        # If insufficient data, pick random unique numbers
        if history.empty or len(history) < 50:
            return sorted(random.sample(range(1, total_numbers + 1), numbers_per_draw))

        draws = history[cols].values.astype(int)

        # Frequency arrays for numbers (index 1 to total_numbers)
        freq_full = np.zeros(total_numbers + 1, dtype=int)
        for draw in draws:
            freq_full[draw] += 1

        # Define windows for recent trends in order: 10, 20, 30, 50 draws
        window_sizes = [10, 20, 30, 50]
        freq_windows = {}
        for w in window_sizes:
            recent_draws = history.tail(w)[cols].values.astype(int)
            freq = np.zeros(total_numbers + 1, dtype=int)
            for draw in recent_draws:
                freq[draw] += 1
            freq_windows[w] = freq

        # Calculate normalized frequencies (probabilities) for each window
        norm_freqs = {w: freq_windows[w] / w for w in window_sizes}

        # Compute momentum as differences between consecutive normalized frequencies (shorter minus longer)
        # This highlights numbers gaining or losing popularity recently
        momentum_10_20 = norm_freqs[10] - norm_freqs[20]
        momentum_20_30 = norm_freqs[20] - norm_freqs[30]
        momentum_30_50 = norm_freqs[30] - norm_freqs[50]

        # Combine momentum metrics with weighted sum emphasizing most recent change
        momentum_score = 0.5 * momentum_10_20 + 0.3 * momentum_20_30 + 0.2 * momentum_30_50

        # Average frequency over full history
        avg_freq = numbers_per_draw * len(history) / total_numbers

        # Define number groups:
        # Hot: high freq in last 10 draws and strongly positive momentum
        threshold_hot_freq = np.percentile(freq_windows[10][1:], 75)
        threshold_hot_momentum = 0.005  # Small positive momentum threshold
        hot_numbers = [
            (num, freq_windows[10][num], momentum_score[num])
            for num in range(1, total_numbers + 1)
            if freq_windows[10][num] >= threshold_hot_freq and momentum_score[num] > threshold_hot_momentum
        ]
        hot_numbers.sort(key=lambda x: (x[2], x[1]), reverse=True)  # first momentum then freq

        # Cold: low overall freq but recent momentum spike (possible rebound candidates)
        threshold_cold_freq = np.percentile(freq_full[1:], 30)
        threshold_cold_momentum = 0.01  # momentum should be clearly positive
        cold_numbers = [
            (num, freq_full[num], momentum_score[num])
            for num in range(1, total_numbers + 1)
            if freq_full[num] <= threshold_cold_freq and momentum_score[num] > threshold_cold_momentum
        ]
        cold_numbers.sort(key=lambda x: (x[2], -x[1]), reverse=True)  # momentum desc, freq asc

        # Stable: frequency near average, momentum near zero (consistent picks)
        max_freq_deviation = avg_freq * 0.15
        stable_numbers = [
            (num, -abs(freq_full[num] - avg_freq))
            for num in range(1, total_numbers + 1)
            if abs(freq_full[num] - avg_freq) <= max_freq_deviation and abs(momentum_score[num]) <= 0.002
        ]
        stable_numbers.sort(key=lambda x: x[1], reverse=True) # closest to avg freq first

        picks = set()

        # Strategy:
        # 1. Pick up to 3 hot numbers strongest in momentum and freq
        for num, _, _ in hot_numbers[:3]:
            if len(picks) == numbers_per_draw:
                break
            picks.add(num)

        # 2. Pick up to 2 cold rebound candidates to capture emerging numbers
        for num, _, _ in cold_numbers:
            if len(picks) == numbers_per_draw:
                break
            if num not in picks:
                picks.add(num)
                if len(picks) == numbers_per_draw:
                    break

        # 3. Fill remainder with stable numbers closest to average frequency
        for num, _ in stable_numbers:
            if len(picks) == numbers_per_draw:
                break
            if num not in picks:
                picks.add(num)

        # 4. If still short, add numbers frequently appearing in last 20 draws but not yet picked
        freq_20 = freq_windows[20]
        freq_order_20 = np.argsort(freq_20)[::-1]
        for num in freq_order_20:
            if num == 0 or num in picks:
                continue
            picks.add(num)
            if len(picks) == numbers_per_draw:
                break

        # 5. Final fallback: random unique picks
        while len(picks) < numbers_per_draw:
            candidate = random.randint(1, total_numbers)
            if candidate not in picks:
                picks.add(candidate)

        return sorted(picks)