import pandas as pd
import random
from models.base_model import BaseModel
import numpy as np

class LogicGemini(BaseModel):
    def predict(self, history: pd.DataFrame) -> list[int]:
        total_numbers = 59
        numbers_per_draw = 6

        if history.empty or len(history) < 40:
            return sorted(random.sample(range(1, total_numbers + 1), numbers_per_draw))

        cols = ['N1', 'N2', 'N3', 'N4', 'N5', 'N6']
        cols = [c for c in cols if c in history.columns]

        # Use last 100 draws to balance recency and sample size
        recent_draws = history.tail(100)
        all_numbers = recent_draws[cols].values.astype(int)

        # Frequency count of each number in last 100 draws
        freq_100 = np.zeros(total_numbers + 1, dtype=int)
        for draw in all_numbers:
            for num in draw:
                freq_100[num] += 1

        # Calculate frequencies for last 10 and last 30 draws for momentum and short-term trend
        last_10 = recent_draws.tail(10)[cols].values.astype(int)
        freq_10 = np.zeros(total_numbers + 1, dtype=int)
        for draw in last_10:
            for num in draw:
                freq_10[num] += 1

        last_30 = recent_draws.tail(30)[cols].values.astype(int)
        freq_30 = np.zeros(total_numbers + 1, dtype=int)
        for draw in last_30:
            for num in draw:
                freq_30[num] += 1

        base_freq = numbers_per_draw / total_numbers  # approx expected count per 30 draws: 6*30/59 = ~3.05

        # Compute normalized frequencies per draw window
        norm_10 = freq_10 / 10
        norm_30 = freq_30 / 30
        norm_100 = freq_100 / 100

        # Momentum indicators: short term vs medium term
        momentum_10_30 = norm_10 - norm_30
        momentum_30_100 = norm_30 - norm_100

        hot_candidates = []
        cold_candidates = []
        stable_candidates = []

        for num in range(1, total_numbers + 1):
            f10 = norm_10[num]
            f30 = norm_30[num]
            f100 = norm_100[num]
            m10_30 = momentum_10_30[num]
            m30_100 = momentum_30_100[num]

            # Hot if frequency in last 10 draws significantly above expectation,
            # and momentum confirms increasing trend
            if f10 > base_freq * 1.5 and m10_30 > 0.05:
                hot_candidates.append((num, f10, m10_30))
                continue

            # Cold if frequency low across all windows and momentum slightly positive for potential rebound
            if f100 < base_freq * 0.3 and m10_30 > 0.01:
                cold_candidates.append((num, f10, m10_30))
                continue

            # Stable: numbers whose frequencies are close to base_freq with small momentum magnitudes
            freq_deviation = abs(f30 - base_freq)
            momentum_abs = abs(m10_30)
            if freq_deviation < base_freq * 0.3 and momentum_abs < 0.05:
                stable_candidates.append((num, -freq_deviation, -momentum_abs))

        # Sort candidates: hots by combined freq + momentum descending
        hot_candidates.sort(key=lambda x: x[1] + x[2], reverse=True)
        # Cold candidates favor those with lowest freq and slight momentum bumps
        cold_candidates.sort(key=lambda x: (x[1] * -1) + x[2], reverse=True)
        # Stable candidates by minimal freq deviation and momentum (less deviation better)
        stable_candidates.sort(key=lambda x: (x[1] + x[2]), reverse=True)

        picks = []

        # Pick up to 3 hot numbers prioritizing strongest momentum and freq
        hot_to_pick = min(3, len(hot_candidates))
        picks.extend([num for num, _, _ in hot_candidates[:hot_to_pick]])

        # Pick up to 2 cold numbers on potential rebound
        cold_to_pick = min(2, len(cold_candidates))
        picks.extend([num for num, _, _ in cold_candidates[:cold_to_pick]])

        # Fill remaining picks with stable candidates
        stable_to_pick = numbers_per_draw - len(picks)
        stable_to_pick = min(stable_to_pick, len(stable_candidates))
        picks.extend([num for num, _, _ in stable_candidates[:stable_to_pick]])

        # If still less than required picks, fill by most frequent in last 100 draws excluding already picked
        if len(picks) < numbers_per_draw:
            remaining_needed = numbers_per_draw - len(picks)
            freq_100_indices = np.argsort(freq_100)[::-1]  # descending order
            for num in freq_100_indices:
                if num == 0:
                    continue
                if num not in picks:
                    picks.append(num)
                    if len(picks) >= numbers_per_draw:
                        break

        # Final safeguard: ensure unique, fill random if necessary
        picks = list(dict.fromkeys(picks))  # remove duplicates
        while len(picks) < numbers_per_draw:
            candidate = random.randint(1, total_numbers)
            if candidate not in picks:
                picks.append(candidate)

        return sorted(picks)