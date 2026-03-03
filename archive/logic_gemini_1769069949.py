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
        num_draws = len(history)

        # Frequency of numbers in the entire history
        freq_full = np.zeros(total_numbers + 1, dtype=int)
        for draw in draws:
            freq_full[draw] += 1

        # Calculate rolling frequency in last N draws for several windows
        window_sizes = [5, 10, 20, 30]
        freq_windows = {}
        for w in window_sizes:
            recent_draws = history.tail(w)[cols].values.astype(int)
            freq = np.zeros(total_numbers + 1, dtype=int)
            for draw in recent_draws:
                freq[draw] += 1
            freq_windows[w] = freq

        # Compute recent trends as difference ratios between shorter and longer windows where applicable
        # Use 5 vs 20, 10 vs 30 as momentum indicators
        # Use Laplace smoothing for zero counts to avoid division errors
        laplace = 1

        def momentum(short_w, long_w):
            short_freq = freq_windows.get(short_w)
            long_freq = freq_windows.get(long_w)
            if short_freq is None or long_freq is None:
                return np.zeros(total_numbers + 1)
            return (short_freq + laplace) / (short_w + laplace*(total_numbers+1)) - (long_freq + laplace) / (long_w + laplace*(total_numbers+1))

        mom_5_20 = momentum(5, 20)
        mom_10_30 = momentum(10, 30)

        # Aggregate momentum score emphasizing most recent trends
        momentum_score = mom_5_20 * 0.6 + mom_10_30 * 0.4

        # Basic frequencies as probability estimate
        prob_full = (freq_full + laplace) / (num_draws * numbers_per_draw + laplace*(total_numbers+1))

        # Detect hot numbers: high frequency in last 10 draws and positive momentum
        hot_threshold_freq = np.percentile(freq_windows[10][1:], 70)
        hot_numbers = []
        for num in range(1, total_numbers + 1):
            if freq_windows[10][num] >= hot_threshold_freq and momentum_score[num] > 0:
                hot_numbers.append((num, momentum_score[num], freq_windows[10][num]))
        hot_numbers.sort(key=lambda x: (x[1], x[2]), reverse=True)  # momentum then frequency

        # Detect cold rebound candidates: low freq overall but positive recent momentum (5 vs 20)
        cold_threshold_freq = np.percentile(freq_full[1:], 35)
        cold_numbers = []
        for num in range(1, total_numbers + 1):
            if freq_full[num] <= cold_threshold_freq and mom_5_20[num] > 0.02:
                cold_numbers.append((num, mom_5_20[num], freq_full[num]))
        cold_numbers.sort(key=lambda x: (x[1], -x[2]), reverse=True)  # momentum desc, frequency asc

        # Stable numbers: very close to overall mean freq with near zero momentum (consistent picks)
        avg_freq = numbers_per_draw * num_draws / total_numbers
        max_deviation = avg_freq * 0.1
        stable_numbers = []
        for num in range(1, total_numbers + 1):
            freq_dev = abs(freq_full[num] - avg_freq)
            mom_abs = abs(momentum_score[num])
            if freq_dev <= max_deviation and mom_abs <= 0.005:
                stable_numbers.append((num, -freq_dev))
        stable_numbers.sort(key=lambda x: x[1])  # closest deviation first

        picks = set()

        # Strategy:
        # 1. Pick up to 3 hot numbers (strong recent momentum and freq)
        for num, _, _ in hot_numbers[:3]:
            if len(picks) == numbers_per_draw:
                break
            picks.add(num)

        # 2. Pick up to 2 cold rebound numbers, potential emerging picks
        for num, _, _ in cold_numbers:
            if len(picks) == numbers_per_draw:
                break
            if num not in picks:
                picks.add(num)

        # 3. Fill remaining with stable numbers to maintain consistency
        for num, _ in stable_numbers:
            if len(picks) == numbers_per_draw:
                break
            if num not in picks:
                picks.add(num)

        # 4. If still short, consider balanced picks: numbers that appear moderately often overall but have mild positive momentum
        balanced_candidates = []
        for num in range(1, total_numbers + 1):
            freq_ok = (avg_freq * 0.5 <= freq_full[num] <= avg_freq * 1.5)
            mom_pos = momentum_score[num] > 0
            if freq_ok and mom_pos and num not in picks:
                balanced_candidates.append((num, momentum_score[num], freq_full[num]))
        balanced_candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
        for num, _, _ in balanced_candidates:
            if len(picks) == numbers_per_draw:
                break
            picks.add(num)

        # 5. Final fallback: add numbers with highest recent frequencies in last 20 draws not yet picked
        freq_20 = freq_windows[20]
        freq_order_20 = np.argsort(freq_20)[::-1]
        for num in freq_order_20:
            if num == 0 or num in picks:
                continue
            picks.add(num)
            if len(picks) == numbers_per_draw:
                break

        # 6. Random fill if needed
        while len(picks) < numbers_per_draw:
            candidate = random.randint(1, total_numbers)
            if candidate not in picks:
                picks.add(candidate)
            if len(picks) == numbers_per_draw:
                break

        if len(picks) > numbers_per_draw:
            picks = set(list(picks)[:numbers_per_draw])
            
        return sorted(picks)