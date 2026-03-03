import pandas as pd
import random
from collections import Counter
from models.base_model import BaseModel

class LogicGemini(BaseModel):
    def predict(self, history: pd.DataFrame) -> list[int]:
        # If not enough data, fallback to random picks
        if history.empty or len(history) < 30:
            return sorted(random.sample(range(1, 60), 6))

        total_numbers = 59
        numbers_per_draw = 6
        draws_to_consider = min(len(history), 100)

        recent_draws = history.tail(draws_to_consider)

        # Flatten all recent numbers to list
        all_nums = recent_draws.values.flatten()

        # Frequency count over recent draws
        freq = Counter(all_nums)

        # Calculate frequencies in last 20 draws vs prior 80 draws to find recent surges/drops
        last_20 = recent_draws.tail(20).values.flatten()
        prev_80 = recent_draws.head(max(draws_to_consider - 20, 0)).values.flatten()

        freq_20 = Counter(last_20)
        freq_prev = Counter(prev_80)

        # Determine numbers increasing or decreasing sharply: delta frequency normalized by window size
        delta_freq = {}
        for num in range(1, total_numbers + 1):
            prev_count = freq_prev.get(num, 0)/max(draws_to_consider - 20,1)
            last_count = freq_20.get(num, 0)/20
            delta_freq[num] = last_count - prev_count

        # Expected avg freq per number over entire sample
        expected_freq = (draws_to_consider * numbers_per_draw) / total_numbers

        # Define hot numbers:
        # High frequency in last 20 draws (above expected freq * 1.15) and positive delta freq
        # These signify recent momentum as well as high baseline freq
        hot_numbers = [num for num in range(1, total_numbers + 1)
                       if freq_20.get(num, 0) > expected_freq * 1.15 and delta_freq[num] > 0]

        # Cold numbers: low frequency in last 20 draws (below expected freq * 0.85) and negative delta freq
        cold_numbers = [num for num in range(1, total_numbers + 1)
                        if freq_20.get(num, 0) < expected_freq * 0.85 and delta_freq[num] < 0]

        # Neutral numbers are others
        neutral_numbers = [num for num in range(1, total_numbers + 1)
                           if num not in hot_numbers and num not in cold_numbers]

        # Sort hot numbers by combining last 20 freq and delta frequency descending
        hot_numbers_sorted = sorted(hot_numbers, key=lambda n: (freq_20.get(n,0), delta_freq[n]), reverse=True)
        # Sort cold numbers by ascending frequency then delta frequency (lowest freq, most negative delta first)
        cold_numbers_sorted = sorted(cold_numbers, key=lambda n: (freq_20.get(n,0), delta_freq[n]))

        picks = []

        # Strategy:
        # 3 picks from hot numbers with strongest recent momentum
        hot_pick_count = min(3, len(hot_numbers_sorted))
        if hot_pick_count > 0:
            picks.extend(random.sample(hot_numbers_sorted, hot_pick_count))

        # 2 picks from cold numbers assuming potential rebound but picking those closest to neutral (less extremely cold)
        # pick cold numbers with delta freq closest to zero but negative (to avoid too cold)
        cold_candidates = sorted(cold_numbers_sorted, key=lambda n: abs(delta_freq[n]))
        cold_pick_count = min(2, len(cold_candidates))
        if cold_pick_count > 0:
            picks.extend(random.sample(cold_candidates[:max(len(cold_candidates)//2, cold_pick_count)], cold_pick_count))

        # Final pick from neutral numbers sorted by small positive delta_freq (potential emerging hot)
        neutral_candidates = [num for num in neutral_numbers if delta_freq[num] >= 0]
        neutral_candidates_sorted = sorted(neutral_candidates, key=lambda n: delta_freq[n], reverse=True)
        remaining = 6 - len(picks)
        if remaining > 0 and neutral_candidates_sorted:
            picks.extend(random.sample(neutral_candidates_sorted[:max(len(neutral_candidates_sorted)//2, remaining)], remaining))

        # If still less than 6 picks due to shortages, fill with random from full range without duplicates
        while len(picks) < 6:
            candidate = random.randint(1, 59)
            if candidate not in picks:
                picks.append(candidate)

        return sorted(picks)