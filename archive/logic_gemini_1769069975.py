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

        # If insufficient data, return random unique picks
        if history.empty or len(history) < 50:
            return sorted(random.sample(range(1, total_numbers + 1), numbers_per_draw))

        draws = history[cols].values.astype(int)
        num_draws = len(history)

        # Frequency of each number over entire history
        freq_full = np.zeros(total_numbers + 1, dtype=int)
        for draw in draws:
            freq_full[draw] += 1

        # Rolling frequency windows to capture recent trends
        window_sizes = [5, 10, 20]
        freq_windows = {}
        for w in window_sizes:
            recent_draws = history.tail(w)[cols].values.astype(int)
            freq = np.zeros(total_numbers + 1, dtype=int)
            for draw in recent_draws:
                freq[draw] += 1
            freq_windows[w] = freq

        # Laplace smoothing to avoid zero divisions
        laplace = 1

        # Calculate smoothed relative frequency for windows
        def rel_freq(freq_arr, window):
            return (freq_arr + laplace) / (window * numbers_per_draw + laplace * (total_numbers + 1))

        rel_freq_5 = rel_freq(freq_windows[5], 5)
        rel_freq_10 = rel_freq(freq_windows[10], 10)
        rel_freq_20 = rel_freq(freq_windows[20], 20)
        rel_freq_full = rel_freq(freq_full, num_draws)

        # Momentum signals based on rate of change between windows
        momentum_5_10 = rel_freq_5 - rel_freq_10
        momentum_10_20 = rel_freq_10 - rel_freq_20

        # Combine momentum signals giving more weight to the most recent window difference
        combined_momentum = momentum_5_10 * 0.7 + momentum_10_20 * 0.3

        # Normalize momentum for selection criteria
        combined_momentum = combined_momentum[1:]  # ignore index 0 (no number 0)
        freq_10 = freq_windows[10][1:]
        freq_full_nums = freq_full[1:]

        avg_freq = num_draws * numbers_per_draw / total_numbers

        # Identify hot numbers: high freq last 10 draws and strong positive momentum
        hot_cutoff_freq = np.percentile(freq_10, 75)
        hot_indices = [i+1 for i, (f, m) in enumerate(zip(freq_10, combined_momentum)) if f >= hot_cutoff_freq and m > 0.003]

        # Identify cold rebound numbers: low total freq but significant recent positive momentum
        cold_cutoff_freq = np.percentile(freq_full_nums, 30)
        cold_indices = [i+1 for i, (f, m) in enumerate(zip(freq_full_nums, combined_momentum)) if f <= cold_cutoff_freq and m > 0.01]

        # Identify stable numbers: freq close to avg and low momentum (stable historically and recently)
        stable_indices = [i+1 for i, (f, m) in enumerate(zip(freq_full_nums, combined_momentum)) if abs(f - avg_freq) <= avg_freq*0.1 and abs(m) <= 0.003]

        # Balanced candidates: moderate freq and moderate positive momentum
        balanced_indices = [i+1 for i, (f, m) in enumerate(zip(freq_full_nums, combined_momentum)) 
                            if (avg_freq*0.5 <= f <= avg_freq*1.5) and m > 0]

        picks = set()

        # Strategy:
        # 1. Pick 2 hottest numbers with highest combined momentum
        hot_candidates = sorted(hot_indices, key=lambda x: combined_momentum[x-1], reverse=True)[:5]
        for num in hot_candidates:
            if len(picks) < 2:
                picks.add(num)

        # 2. Pick 2 cold rebound numbers potentially emerging
        cold_candidates = sorted(cold_indices, key=lambda x: combined_momentum[x-1], reverse=True)[:5]
        for num in cold_candidates:
            if len(picks) < 4 and num not in picks:
                picks.add(num)

        # 3. Pick 1 stable number
        stable_candidates = sorted(stable_indices, key=lambda x: abs(freq_full[x]-avg_freq))
        for num in stable_candidates:
            if len(picks) < 5 and num not in picks:
                picks.add(num)
                break

        # 4. Add best balanced candidate to round out final pick
        balanced_candidates_sorted = sorted(balanced_indices, key=lambda x: combined_momentum[x-1], reverse=True)
        for num in balanced_candidates_sorted:
            if len(picks) < 6 and num not in picks:
                picks.add(num)
                break

        # 5. Final fallback: fill with highest frequency numbers from last 20 draws
        if len(picks) < 6:
            freq_20 = freq_windows[20]
            freq_order_20 = np.argsort(freq_20)[::-1]
            for num in freq_order_20:
                if num == 0 or num in picks:
                    continue
                picks.add(num)
                if len(picks) == 6:
                    break

        # 6. Random fill if still short
        while len(picks) < 6:
            candidate = random.randint(1, total_numbers)
            if candidate not in picks:
                picks.add(candidate)

        return sorted(picks)