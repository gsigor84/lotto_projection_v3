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

        # Return random picks if insufficient history
        if history.empty or len(history) < 50:
            return sorted(random.sample(range(1, total_numbers + 1), numbers_per_draw))

        recent_draws = history[cols].values.astype(int)

        # Frequency over full history
        freq_full = np.zeros(total_numbers + 1, dtype=int)
        for draw in recent_draws:
            for num in draw:
                freq_full[num] += 1

        # Calculate rolling windows frequencies and trends
        def freq_in_window(window_size):
            draws = history.tail(window_size)[cols].values.astype(int)
            freq = np.zeros(total_numbers + 1, dtype=int)
            for draw in draws:
                for num in draw:
                    freq[num] += 1
            return freq

        window_sizes = [50, 30, 20, 10]
        freq_windows = {w: freq_in_window(w) for w in window_sizes}

        # Calculate rolling averages and recent changes to capture momentum
        rolling_avgs = {}
        for w in window_sizes:
            rolling_avgs[w] = freq_windows[w] / w

        # Momentum: difference between shortest and longest window averages
        momentum = rolling_avgs[10] - rolling_avgs[50]

        # Identify hot numbers: high recent average (top 15 percentile) and positive momentum
        freq_10 = freq_windows[10]
        threshold_hot_freq = np.percentile(freq_10[1:], 85)
        
        hot_numbers = []
        for num in range(1, total_numbers + 1):
            if freq_10[num] >= threshold_hot_freq and momentum[num] > 0:
                hot_numbers.append((num, freq_10[num], momentum[num]))
        hot_numbers.sort(key=lambda x: (x[2], x[1]), reverse=True)  # Prioritize momentum then freq

        # Identify cold rebound candidates: low frequency overall but recent positive momentum
        threshold_cold_freq = np.percentile(freq_full[1:], 25)
        cold_numbers = []
        for num in range(1, total_numbers + 1):
            if freq_full[num] <= threshold_cold_freq and momentum[num] > 0:
                cold_numbers.append((num, freq_full[num], momentum[num]))
        cold_numbers.sort(key=lambda x: (x[2], -x[1]), reverse=True)  # Prioritize momentum then low freq

        # Identify stable numbers: frequency near average and low momentum
        avg_freq_full = numbers_per_draw * len(history) / total_numbers
        stable_numbers = []
        for num in range(1, total_numbers + 1):
            freq_dev = abs(freq_full[num] - avg_freq_full)
            if freq_dev <= avg_freq_full * 0.2 and abs(momentum[num]) <= 0.05:
                stable_numbers.append((num, -freq_dev))
        stable_numbers.sort(key=lambda x: x[1], reverse=True)  # closer to avg freq preferred

        picks = []

        # Strategy:
        # 1. Pick top 3 hot numbers (if any)
        for num, _, _ in hot_numbers[:3]:
            if num not in picks:
                picks.append(num)
            if len(picks) == numbers_per_draw:
                break

        # 2. Then pick 2 cold rebound candidates
        if len(picks) < numbers_per_draw:
            for num, _, _ in cold_numbers[:2]:
                if num not in picks:
                    picks.append(num)
                if len(picks) == numbers_per_draw:
                    break

        # 3. Then fill with stable numbers close to average frequency
        if len(picks) < numbers_per_draw:
            for num, _ in stable_numbers:
                if num not in picks:
                    picks.append(num)
                if len(picks) == numbers_per_draw:
                    break

        # 4. If still short, pick from overall most frequent numbers (excluding already chosen)
        if len(picks) < numbers_per_draw:
            freq_sorted = np.argsort(freq_full)[::-1]
            for num in freq_sorted:
                if num == 0 or num in picks:
                    continue
                picks.append(num)
                if len(picks) == numbers_per_draw:
                    break

        # 5. Final safeguard: fill with random unique numbers if needed
        picks = list(dict.fromkeys(picks))
        while len(picks) < numbers_per_draw:
            candidate = random.randint(1, total_numbers)
            if candidate not in picks:
                picks.append(candidate)

        return sorted(picks)