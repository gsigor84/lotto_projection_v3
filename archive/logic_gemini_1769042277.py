import pandas as pd
import random
from collections import Counter
from models.base_model import BaseModel

class LogicGemini(BaseModel):
    def predict(self, history: pd.DataFrame) -> list[int]:
        # Fallback: if not enough data, return random picks
        if history.empty or len(history) < 30:
            return sorted(random.sample(range(1, 60), 6))

        # Use the last 100 draws or all if less
        recent_draws = history.tail(100)

        # Extract all numbers from recent draws into a list
        numbers = []
        for col in recent_draws.columns:
            numbers.extend(recent_draws[col].tolist())

        total_numbers = 59
        draws_count = len(recent_draws)
        numbers_per_draw = 6

        # Frequency count for all numbers in the last 100 draws
        freq = Counter(numbers)

        # Calculate rolling average frequencies over windows of 10 draws to detect trends
        rolling_freqs = {num: [] for num in range(1, total_numbers + 1)}
        draws_array = recent_draws.values
        window_size = 10

        for start in range(draws_count - window_size + 1):
            window_nums = draws_array[start:start + window_size].flatten()
            window_count = Counter(window_nums)
            for num in range(1, total_numbers + 1):
                rolling_freqs[num].append(window_count.get(num, 0))

        # Determine recent trend slopes (increasing or decreasing frequency over windows)
        trend_scores = {}
        for num, freqs in rolling_freqs.items():
            if len(freqs) < 2:
                trend_scores[num] = 0
                continue
            # Simple linear trend: last freq - first freq
            trend_scores[num] = freqs[-1] - freqs[0]

        # Calculate expected average frequency per number
        expected_freq = (draws_count * numbers_per_draw) / total_numbers

        # Define hot numbers as those with frequency above expected and positive/upward trend
        hot_numbers = [num for num in range(1, total_numbers + 1)
                       if freq[num] > expected_freq * 1.1 and trend_scores[num] > 0]

        # Cold numbers are below expected frequency and trend decreasing or flat
        cold_numbers = [num for num in range(1, total_numbers + 1)
                        if freq[num] < expected_freq * 0.9 and trend_scores[num] <= 0]

        # Neutral are others
        neutral_numbers = [num for num in range(1, total_numbers + 1)
                           if num not in hot_numbers and num not in cold_numbers]

        # Sort hot by descending frequency and trend score combined (weighted)
        hot_numbers_sorted = sorted(hot_numbers, key=lambda n: (freq[n], trend_scores[n]), reverse=True)
        # Sort cold by ascending frequency and trend score combined (weighted)
        cold_numbers_sorted = sorted(cold_numbers, key=lambda n: (freq[n], trend_scores[n]))

        picks = []

        # Pick 2 hot numbers with strongest upward trends (most frequent & increasing)
        hot_pick_count = min(2, len(hot_numbers_sorted))
        if hot_pick_count > 0:
            picks.extend(random.sample(hot_numbers_sorted, hot_pick_count))

        # Pick 2 cold numbers with lowest freq and flat or downward trend, as a rebound bet
        cold_pick_count = min(2, len(cold_numbers_sorted))
        if cold_pick_count > 0:
            picks.extend(random.sample(cold_numbers_sorted, cold_pick_count))

        # Fill 2 remaining picks from neutral numbers with a bias towards those with mild upward trends
        neutral_with_trend = [(num, trend_scores[num]) for num in neutral_numbers]
        neutral_with_trend.sort(key=lambda x: x[1], reverse=True)  # highest upward trend first

        neutral_candidates = [num for num, trend in neutral_with_trend]

        remaining_count = 6 - len(picks)
        if remaining_count > 0:
            # If enough neutral numbers, pick randomly from top half by trend score
            if len(neutral_candidates) >= remaining_count:
                top_half = neutral_candidates[: max(len(neutral_candidates)//2, remaining_count)]
                picks.extend(random.sample(top_half, remaining_count))
            else:
                picks.extend(neutral_candidates)

        # If less than 6 picks due to shortage, fill randomly without duplicates
        while len(picks) < 6:
            candidate = random.randint(1, 59)
            if candidate not in picks:
                picks.append(candidate)

        return sorted(picks)