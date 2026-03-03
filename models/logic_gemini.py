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

        # If insufficient history, fallback random picks
        if history.empty or len(history) < 30:
            return sorted(random.sample(range(1, total_numbers + 1), numbers_per_draw))

        draws = history[cols].values.astype(int)
        num_draws = len(history)

        # Count frequency of each number in entire history
        freq_all = np.zeros(total_numbers + 1, dtype=int)
        for draw in draws:
            freq_all[draw] += 1

        # Calculate frequencies in recent windows to capture short-term trends
        recent_windows = [10, 20, 30]  # recent windows with varying lengths
        freq_windows = {}
        for w in recent_windows:
            recent_draws = history.tail(w)[cols].values.astype(int)
            freq = np.zeros(total_numbers + 1, dtype=int)
            for draw in recent_draws:
                freq[draw] += 1
            freq_windows[w] = freq

        # Compute relative frequencies with Laplace smoothing
        laplace = 1
        def rel_freq(freq_arr, window):
            return (freq_arr + laplace) / (window * numbers_per_draw + laplace * (total_numbers + 1))

        rel_freq_all = rel_freq(freq_all, num_draws)
        rel_freq_recent = {w: rel_freq(freq_windows[w], w) for w in recent_windows}

        # Calculate momentum signals as differences between recent windows' relative frequencies
        # Weight more recent windows more heavily
        momentum = (
            (rel_freq_recent[10] - rel_freq_recent[30]) * 0.6 +
            (rel_freq_recent[20] - rel_freq_recent[30]) * 0.3 +
            (rel_freq_recent[30] - rel_freq_all) * 0.1
        )

        # Remove zero index for convenience
        freq_all = freq_all[1:]
        momentum = momentum[1:]
        rel_freq_all = rel_freq_all[1:]
        freq_10 = freq_windows[10][1:]
        freq_20 = freq_windows[20][1:]
        freq_30 = freq_windows[30][1:]

        avg_freq_all = num_draws * numbers_per_draw / total_numbers

        picks = set()

        # Strategy:
        # 1) Identify hot trending numbers: momentum strong positive and recent freq above median
        hot_threshold_momentum = 0.006
        median_recent_freq = np.median(rel_freq_recent[10][1:])
        hot_hot_candidates = np.where((momentum > hot_threshold_momentum) & (rel_freq_recent[10][1:] > median_recent_freq))[0] + 1

        # 2) Identify rebound cold numbers: historically underpicked but gaining momentum recently
        low_freq_threshold = np.percentile(freq_all, 30)
        rebound_candidates = np.where((freq_all < low_freq_threshold) & (momentum > 0.015))[0] + 1

        # 3) Stable core numbers: freq close to avg freq and low momentum (steady performers)
        stable_candidates = np.where((np.abs(freq_all - avg_freq_all) < avg_freq_all * 0.1) & (np.abs(momentum) < 0.002))[0] + 1

        # Selection count per category: prioritize hot & rebound candidates, fill rest with stable
        picks_needed = numbers_per_draw

        # Select up to 3 hot trending numbers (if available)
        hot_scores = {num: momentum[num - 1] for num in hot_hot_candidates}
        hot_sorted = sorted(hot_scores.items(), key=lambda x: x[1], reverse=True)
        for num, score in hot_sorted:
            if len(picks) < 3:
                picks.add(num)
            else:
                break

        # Select up to 2 rebound numbers
        rebound_scores = {num: momentum[num - 1] for num in rebound_candidates if num not in picks}
        rebound_sorted = sorted(rebound_scores.items(), key=lambda x: x[1], reverse=True)
        for num, score in rebound_sorted:
            if len(picks) < 5:
                picks.add(num)
            else:
                break

        # Select stable numbers for remaining spots
        stable_scores = {num: freq_all[num - 1] for num in stable_candidates if num not in picks}
        stable_sorted = sorted(stable_scores.items(), key=lambda x: abs(x[1] - avg_freq_all))
        for num, score in stable_sorted:
            if len(picks) < numbers_per_draw:
                picks.add(num)
            else:
                break

        # If still less than needed, fill with top recent freq numbers weighted by momentum (favor positive momentum)
        if len(picks) < numbers_per_draw:
            combined_score = (freq_10 * (1 + np.maximum(momentum,0)*2))
            candidate_order = np.argsort(combined_score)[::-1] + 1
            for num in candidate_order:
                if len(picks) >= numbers_per_draw:
                    break
                if num not in picks:
                    picks.add(num)

        # Final safety fallback random selection (very unlikely)
        while len(picks) < numbers_per_draw:
            candidate = random.randint(1, total_numbers)
            if candidate not in picks:
                picks.add(candidate)

        return sorted(picks)