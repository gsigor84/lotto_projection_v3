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
        if history.empty or len(history) < 50:
            return sorted(random.sample(range(1, total_numbers + 1), numbers_per_draw))

        recent_draws = history.tail(50)[cols].values.astype(int)

        # Frequency count across different windows
        def count_freq(draws):
            freq = np.zeros(total_numbers + 1, dtype=int)
            for draw in draws:
                for num in draw:
                    freq[num] += 1
            return freq

        freq_50 = count_freq(recent_draws)
        freq_30 = count_freq(history.tail(30)[cols].values.astype(int))
        freq_20 = count_freq(history.tail(20)[cols].values.astype(int))
        freq_10 = count_freq(history.tail(10)[cols].values.astype(int))

        # Calculate base expected frequency
        base_freq_50 = numbers_per_draw * 50 / total_numbers  # ~5.08
        base_freq_30 = numbers_per_draw * 30 / total_numbers  # ~3.05
        base_freq_20 = numbers_per_draw * 20 / total_numbers  # ~2.03
        base_freq_10 = numbers_per_draw * 10 / total_numbers  # ~1.02

        # Momentum: recent acceleration trends
        momentum_50_20 = freq_20 - (freq_50 * 20 / 50)  # freq change last 20 vs expected from 50
        momentum_30_10 = freq_10 - (freq_30 * 10 / 30)  # freq change last 10 vs expected from 30

        # Identify hot numbers:
        # recent high freq in last 10 AND positive momentum both windows (new rising hot)
        hot_numbers = []
        for num in range(1, total_numbers + 1):
            if freq_10[num] >= base_freq_10 * 1.5 and momentum_50_20[num] > 0 and momentum_30_10[num] > 0:
                hot_numbers.append((num, freq_10[num], momentum_30_10[num]))

        hot_numbers.sort(key=lambda x: (x[1], x[2]), reverse=True)

        # Identify cold numbers:
        # Low freq in last 50 but showing positive recent momentum -> possible rebound
        cold_numbers = []
        low_freq_thresh_50 = np.percentile(freq_50[1:], 30)
        for num in range(1, total_numbers + 1):
            if freq_50[num] <= low_freq_thresh_50 and momentum_30_10[num] > 0:
                cold_numbers.append((num, freq_50[num], momentum_30_10[num]))

        cold_numbers.sort(key=lambda x: ( -x[1], x[2]), reverse=True)

        # Stable numbers:
        # Frequencies close to base freq in last 50 draws, and low momentum variation
        stable_numbers = []
        for num in range(1, total_numbers + 1):
            freq_dev = abs(freq_50[num] - base_freq_50)
            mom_avg = (abs(momentum_50_20[num]) + abs(momentum_30_10[num])) / 2
            if freq_dev <= base_freq_50 * 0.15 and mom_avg <= 1:
                stable_numbers.append((num, -freq_dev, -mom_avg))

        stable_numbers.sort(key=lambda x: (x[1], x[2]), reverse=True)

        picks = []

        # Pick up to 3 hot numbers prioritized by momentum and frequency
        for num, _, _ in hot_numbers[:3]:
            if num not in picks:
                picks.append(num)
            if len(picks) == numbers_per_draw:
                break

        # Then pick up to 2 cold numbers with positive momentum
        if len(picks) < numbers_per_draw:
            for num, _, _ in cold_numbers[:2]:
                if num not in picks:
                    picks.append(num)
                if len(picks) == numbers_per_draw:
                    break

        # Then fill with stable numbers closest to average frequency & momentum
        if len(picks) < numbers_per_draw:
            for num, _, _ in stable_numbers:
                if num not in picks:
                    picks.append(num)
                if len(picks) == numbers_per_draw:
                    break

        # If still not enough, pick from overall most frequent excluding existing picks
        if len(picks) < numbers_per_draw:
            freq_50_sorted = np.argsort(freq_50)[::-1]
            for num in freq_50_sorted:
                if num == 0 or num in picks:
                    continue
                picks.append(num)
                if len(picks) == numbers_per_draw:
                    break

        # Final safeguard: fill with random unique numbers if needed
        picks = list(dict.fromkeys(picks))
        while len(picks) < numbers_per_draw:
            candidate = random.randint(1, total_numbers)
            if candidate not in picks:
                picks.append(candidate)

        return sorted(picks)