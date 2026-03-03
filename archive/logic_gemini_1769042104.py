import pandas as pd
import random
from collections import Counter
from models.base_model import BaseModel

class LogicGemini(BaseModel):
    def predict(self, history: pd.DataFrame) -> list[int]:
        # If history is empty or too small, fallback to random prediction
        if history.empty or len(history) < 20:
            return sorted(random.sample(range(1, 60), 6))
        
        # Use last 50 draws or all if less
        recent_draws = history.tail(50)
        
        # Flatten all numbers drawn in recent draws into a single list
        numbers = []
        for col in recent_draws.columns:
            numbers.extend(recent_draws[col].tolist())
        
        # Frequency counter of numbers in recent draws
        count = Counter(numbers)
        
        # Calculate expected frequency if uniform distribution (total draws * 6 numbers / 59)
        draws_count = len(recent_draws)
        expected_freq = draws_count * 6 / 59
        
        # Separate hot, neutral, and cold numbers based on frequency deviation
        hot_numbers = [num for num, freq in count.items() if freq > expected_freq * 1.2]  # significantly above expected
        cold_numbers = [num for num in range(1, 60) if count[num] < expected_freq * 0.8]  # significantly below expected
        neutral_numbers = [num for num in range(1, 60) if num not in hot_numbers and num not in cold_numbers]

        # Sort hot numbers by frequency descending
        hot_numbers_sorted = [num for num, freq in count.most_common() if num in hot_numbers]
        # Sort cold numbers by frequency ascending
        cold_numbers_sorted = sorted(cold_numbers, key=lambda n: count[n])

        picks = []

        # Strategy:
        #  - Pick 3 top hot numbers (if available) - numbers currently trending upwards
        #  - Pick 2 cold numbers that are least drawn to catch possible "rebound"
        #  - Pick 1 neutral number randomly to balance
        
        # Pick hot numbers
        hot_pick_count = min(3, len(hot_numbers_sorted))
        picks.extend(random.sample(hot_numbers_sorted, hot_pick_count) if hot_pick_count > 0 else [])

        # Pick cold numbers
        cold_pick_count = min(2, len(cold_numbers_sorted))
        picks.extend(random.sample(cold_numbers_sorted, cold_pick_count) if cold_pick_count > 0 else [])

        # Pick remaining from neutral numbers to fill the 6
        remaining_count = 6 - len(picks)
        if remaining_count > 0:
            picks.extend(random.sample(neutral_numbers, remaining_count) if len(neutral_numbers) >= remaining_count else neutral_numbers)
        
        # If still less than 6 due to shortage in categories, fill randomly ensuring no duplicates
        while len(picks) < 6:
            candidate = random.randint(1, 59)
            if candidate not in picks:
                picks.append(candidate)
        
        return sorted(picks)