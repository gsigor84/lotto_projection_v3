import pandas as pd
import random
from collections import Counter, deque
from models.base_model import BaseModel

class LogicGemini(BaseModel):
    def predict(self, history: pd.DataFrame) -> list[int]:
        total_numbers = 59
        numbers_per_draw = 6

        # Fallback to random picks if insufficient data
        if history.empty or len(history) < 40:
            return sorted(random.sample(range(1, total_numbers + 1), numbers_per_draw))

        # Consider the most recent 100 draws or fewer if less available
        draws_to_consider = min(len(history), 100)
        recent_draws = history.tail(draws_to_consider)

        # Create frequency counts for sliding windows of multiple sizes for multi-scale trend detection
        windows = [10, 20, 40]  # Short, medium, and longer windows
        freqs_by_window = {}
        for w in windows:
            if draws_to_consider >= w:
                window_draws = recent_draws.tail(w).values.flatten()
                freqs_by_window[w] = Counter(window_draws)
            else:
                freqs_by_window[w] = Counter()

        # Calculate normalized frequencies for each window size for every number
        norm_freqs = {w: {num: freqs_by_window[w].get(num, 0) / w for num in range(1, total_numbers + 1)} for w in windows}

        # Use rolling average frequency trend: freq_10 (shortest) vs freq_40 (longest) as a momentum indicator
        momentum = {}
        for num in range(1, total_numbers + 1):
            short_freq = norm_freqs[10].get(num, 0)
            long_freq = norm_freqs[40].get(num, 0)
            # positive momentum means increasing appearance rate recently
            momentum[num] = short_freq - long_freq

        # Base expected frequency over all draws: average picks per number
        expected_freq = (draws_to_consider * numbers_per_draw) / total_numbers

        # Identify hot, cold, and neutral sets with a more robust definition using multiple windows and momentum
        hot_numbers = []
        cold_numbers = []
        neutral_numbers = []

        for num in range(1, total_numbers + 1):
            freq_20 = norm_freqs[20].get(num, 0)
            freq_40 = norm_freqs[40].get(num, 0)
            m = momentum[num]

            # Define thresholds relative to expected frequency normalized per draw (numbers picked per draw is 6)
            high_freq_thresh = expected_freq / draws_to_consider * 1.3
            low_freq_thresh = expected_freq / draws_to_consider * 0.7

            # We treat freq_20 more than expected and momentum > 0.02 as hot
            if freq_20 > high_freq_thresh and m > 0.015:
                hot_numbers.append(num)
            # Cold if freq_20 below low threshold and momentum < -0.015
            elif freq_20 < low_freq_thresh and m < -0.015:
                cold_numbers.append(num)
            else:
                neutral_numbers.append(num)

        # Sort hot by momentum descending then freq_20 descending
        hot_numbers_sorted = sorted(hot_numbers, key=lambda n: (momentum[n], norm_freqs[20].get(n, 0)), reverse=True)
        # Sort cold by momentum ascending then freq_20 ascending (most negative momentum first)
        cold_numbers_sorted = sorted(cold_numbers, key=lambda n: (momentum[n], norm_freqs[20].get(n, 0)))
        # Neutral sorted by absolute momentum ascending (least momentum first - stable numbers)
        neutral_numbers_sorted = sorted(neutral_numbers, key=lambda n: abs(momentum[n]))

        picks = []

        # Strategy:
        # 2 picks from hot numbers (strongest momentum)
        hot_pick_count = min(2, len(hot_numbers_sorted))
        if hot_pick_count > 0:
            picks.extend(random.sample(hot_numbers_sorted[:max(hot_pick_count * 3, hot_pick_count)], hot_pick_count))

        # 2 picks from neutral numbers which are stable (least momentum change) as consistent candidates
        neutral_pick_count = min(2, len(neutral_numbers_sorted))
        if neutral_pick_count > 0:
            picks.extend(random.sample(neutral_numbers_sorted[:max(neutral_pick_count * 3, neutral_pick_count)], neutral_pick_count))

        # 1 pick from cold numbers with the least negative momentum (cold but potentially rebounding)
        cold_candidates = [num for num in cold_numbers_sorted if momentum[num] > -0.03]
        cold_pick_count = 1 if cold_candidates else 0
        if cold_pick_count > 0:
            picks.extend(random.sample(cold_candidates[:max(cold_pick_count * 3, cold_pick_count)], cold_pick_count))

        # Remaining picks filled from hot numbers if any left, else neutral, else random
        remaining = numbers_per_draw - len(picks)
        pool = hot_numbers_sorted + neutral_numbers_sorted + cold_numbers_sorted
        pool = [num for num in pool if num not in picks]

        if remaining > 0 and pool:
            picks.extend(random.sample(pool[:max(remaining * 3, remaining)], remaining))

        # Fill any remaining picks randomly ensuring no duplicates
        while len(picks) < numbers_per_draw:
            candidate = random.randint(1, total_numbers)
            if candidate not in picks:
                picks.append(candidate)

        return sorted(picks)