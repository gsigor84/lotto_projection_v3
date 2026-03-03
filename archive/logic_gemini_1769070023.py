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

        # Return random if insufficient data
        if history.empty or len(history) < 50:
            return sorted(random.sample(range(1, total_numbers + 1), numbers_per_draw))

        draws = history[cols].values.astype(int)
        num_draws = len(history)

        # Calculate frequency of each number over entire history
        freq_full = np.zeros(total_numbers + 1, dtype=int)
        for draw in draws:
            freq_full[draw] += 1

        # Define rolling windows to capture recent performance and momentum
        windows = [5, 10, 20]

        freq_windows = {}
        for w in windows:
            recent_draws = history.tail(w)[cols].values.astype(int)
            freq = np.zeros(total_numbers + 1, dtype=int)
            for draw in recent_draws:
                freq[draw] += 1
            freq_windows[w] = freq

        # Laplace smoothing to avoid zero divisions
        laplace = 1

        def rel_freq(freq_arr, window):
            return (freq_arr + laplace) / (window * numbers_per_draw + laplace * (total_numbers + 1))

        # Calculate relative frequencies for windows
        rel_freqs = {w: rel_freq(freq_windows[w], w) for w in windows}
        rel_freq_full = rel_freq(freq_full, num_draws)

        # Calculate momentum: change of relative frequency over time, weighted towards most recent windows
        momentum = (
            (rel_freqs[5] - rel_freqs[10]) * 0.6 +
            (rel_freqs[10] - rel_freqs[20]) * 0.3 +
            (rel_freqs[20] - rel_freq_full) * 0.1
        )

        # Remove zero index (number 0)
        freq_full = freq_full[1:]
        momentum = momentum[1:]
        rel_freq_full = rel_freq_full[1:]
        freq_20 = freq_windows[20][1:]

        avg_freq = num_draws * numbers_per_draw / total_numbers

        # Strategy improvements:
        # 1) Pick 2 strong momentum and relatively frequent numbers (hot and trending up)
        hot_momentum_indices = np.where((momentum > 0.005) & (rel_freq_full > rel_freq_full.mean()))[0] + 1
        hot_momentum_scores = {num: momentum[num-1] for num in hot_momentum_indices}

        # 2) Pick 2 cold rebound candidates: low historic frequency but strong positive momentum and recent gains
        cold_rebound_indices = np.where((freq_full < np.percentile(freq_full, 30)) & (momentum > 0.02))[0] + 1
        cold_rebound_scores = {num: momentum[num-1] for num in cold_rebound_indices}

        # 3) Pick 2 stable strong frequency numbers with low momentum (steady performers)
        stable_indices = np.where((abs(freq_full - avg_freq) < avg_freq * 0.15) & (abs(momentum) < 0.003))[0] + 1
        stable_scores = {num: freq_full[num-1-1] for num in stable_indices}  # freq_full offset by 1 index

        picks = set()

        # Select 2 hot momentum numbers
        hot_candidates_sorted = sorted(hot_momentum_scores.items(), key=lambda x: x[1], reverse=True)
        for num, score in hot_candidates_sorted:
            if len(picks) < 2:
                picks.add(num)
            else:
                break

        # Select 2 cold rebound numbers
        cold_candidates_sorted = sorted(cold_rebound_scores.items(), key=lambda x: x[1], reverse=True)
        for num, score in cold_candidates_sorted:
            if len(picks) < 4 and num not in picks:
                picks.add(num)
            if len(picks) >= 4:
                break

        # Select 2 stable numbers by frequency proximity to avg_freq
        stable_candidates_sorted = sorted(stable_scores.items(), key=lambda x: abs(x[1] - avg_freq))
        for num, score in stable_candidates_sorted:
            if len(picks) < 6 and num not in picks:
                picks.add(num)
            if len(picks) >= 6:
                break

        # If less than 6 picks due to lack of candidates, fill from highest freq in last 20 draws prioritizing momentum
        if len(picks) < 6:
            combined_score = freq_20 * (momentum + abs(momentum)*0.5)  # reward positive momentum
            candidate_order = np.argsort(combined_score)[::-1] + 1
            for num in candidate_order:
                if len(picks) >= 6:
                    break
                if num not in picks:
                    picks.add(num)

        # Still fallback random fill if needed (very unlikely)
        while len(picks) < 6:
            candidate = random.randint(1, total_numbers)
            if candidate not in picks:
                picks.add(candidate)

        return sorted(picks)