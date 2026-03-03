import pandas as pd
import random
from collections import Counter
from models.base_model import BaseModel

class LogicGemini(BaseModel):
    def predict(self, history: pd.DataFrame) -> list[int]:
        total_numbers = 59
        numbers_per_draw = 6

        # If insufficient data, fallback to random picks
        if history.empty or len(history) < 40:
            return sorted(random.sample(range(1, total_numbers + 1), numbers_per_draw))

        # Consider latest 100 draws or fewer if unavailable
        draws_to_consider = min(len(history), 100)
        recent_draws = history.tail(draws_to_consider)

        # Flatten recent draw numbers into a list
        recent_numbers = recent_draws.values.flatten()

        # Frequency count for all recent draws
        freq_all = Counter(recent_numbers)

        # Frequency for last 20 draws (short term)
        short_window = 20
        recent_short = recent_draws.tail(short_window).values.flatten()
        freq_short = Counter(recent_short)

        # Frequency for last 50 draws (medium term)
        mid_window = 50
        recent_mid = recent_draws.tail(mid_window).values.flatten()
        freq_mid = Counter(recent_mid)

        # Frequency for last 100 draws (long term, equal to draws_to_consider)
        freq_long = freq_all

        # Normalize frequencies by number of draws in each window
        norm_freq_short = {num: freq_short.get(num, 0) / short_window for num in range(1, total_numbers + 1)}
        norm_freq_mid = {num: freq_mid.get(num, 0) / mid_window for num in range(1, total_numbers + 1)}
        norm_freq_long = {num: freq_long.get(num, 0) / draws_to_consider for num in range(1, total_numbers + 1)}

        # Compute momentum as difference between short and mid frequencies (more responsive than 10 vs 40)
        momentum = {num: norm_freq_short[num] - norm_freq_mid[num] for num in range(1, total_numbers + 1)}

        # Base average frequency per draw: 6 picks / 59 numbers ~ 0.1017
        base_freq = numbers_per_draw / total_numbers

        hot_numbers = []
        cold_numbers = []
        neutral_numbers = []

        # Classify numbers using better thresholds and patterns
        for num in range(1, total_numbers + 1):
            f_short = norm_freq_short[num]
            f_mid = norm_freq_mid[num]
            f_long = norm_freq_long[num]
            m = momentum[num]

            # Detect hot numbers:
            # Recently appearing significantly more than mid and long term frequency indicates hot streak
            if f_short > base_freq * 1.4 and f_short > f_mid + 0.05 and m > 0.03:
                hot_numbers.append(num)
            # Detect cold numbers:
            # Numbers appearing less recently than mid-term and with negative momentum
            elif f_short < base_freq * 0.7 and f_short < f_mid - 0.03 and m < -0.02:
                cold_numbers.append(num)
            else:
                neutral_numbers.append(num)

        # Sort hot numbers: primarily by highest momentum then by short freq descending
        hot_numbers_sorted = sorted(hot_numbers, key=lambda n: (momentum[n], norm_freq_short[n]), reverse=True)
        # Sort cold numbers: by lowest momentum ascending then short freq ascending
        cold_numbers_sorted = sorted(cold_numbers, key=lambda n: (momentum[n], norm_freq_short[n]))
        # Neutral sorted by closeness to base frequency and smallest absolute momentum (stable)
        neutral_numbers_sorted = sorted(neutral_numbers, key=lambda n: (abs(norm_freq_short[n] - base_freq), abs(momentum[n])))

        picks = []

        # Strategy:
        # 3 picks from hot numbers to leverage recent strong momentum picks
        hot_pick_count = min(3, len(hot_numbers_sorted))
        if hot_pick_count > 0:
            picks.extend(random.sample(hot_numbers_sorted[:max(hot_pick_count * 3, hot_pick_count)], hot_pick_count))

        # 2 picks from neutral stable numbers close to average freq (steady performers)
        neutral_pick_count = min(2, len(neutral_numbers_sorted))
        if neutral_pick_count > 0:
            picks.extend(random.sample(neutral_numbers_sorted[:max(neutral_pick_count * 4, neutral_pick_count)], neutral_pick_count))

        # 1 pick from cold numbers that appear to be rebounding (momentum just below zero but not very negative)
        cold_candidates = [num for num in cold_numbers_sorted if momentum[num] > -0.04]
        cold_pick_count = 1 if cold_candidates else 0
        if cold_pick_count > 0:
            picks.extend(random.sample(cold_candidates[:max(cold_pick_count * 3, cold_pick_count)], cold_pick_count))

        # Fill remaining picks by blending top candidates from all groups emphasizing stable and hot
        remaining = numbers_per_draw - len(picks)
        combined_pool = hot_numbers_sorted + neutral_numbers_sorted + cold_numbers_sorted
        combined_pool = [num for num in combined_pool if num not in picks]

        if remaining > 0 and combined_pool:
            picks.extend(random.sample(combined_pool[:max(remaining * 4, remaining)], remaining))

        # Safeguard: fill with random unique numbers if not enough picks
        while len(picks) < numbers_per_draw:
            candidate = random.randint(1, total_numbers)
            if candidate not in picks:
                picks.append(candidate)

        return sorted(picks)