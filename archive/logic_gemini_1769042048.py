import pandas as pd
import random
from collections import Counter
from models.base_model import BaseModel

class LogicGemini(BaseModel):
    def predict(self, history: pd.DataFrame) -> list[int]:
        # If history is empty or too small, fallback to random prediction
        if history.empty or len(history) < 10:
            return sorted(random.sample(range(1, 60), 6))
        
        # Consider last 30 draws or all if less
        recent_draws = history.tail(30)
        
        # Flatten all numbers drawn in recent draws into a list
        numbers = []
        for col in recent_draws.columns:
            numbers.extend(recent_draws[col].tolist())
        
        # Count frequency of each number in recent draws (hot numbers)
        count = Counter(numbers)
        
        # Identify top 10 hot numbers
        hot_numbers = [num for num, freq in count.most_common(10)]
        
        # Identify cold numbers (numbers appearing less or not at all in recent draws)
        all_numbers = set(range(1, 60))
        cold_candidates = list(all_numbers - set(numbers))
        
        # Pick 4 from hot numbers and 2 from cold numbers (mixed strategy)
        pick_hot = random.sample(hot_numbers, 4) if len(hot_numbers) >=4 else hot_numbers
        pick_cold = random.sample(cold_candidates, 6 - len(pick_hot)) if len(cold_candidates) >= (6 - len(pick_hot)) else cold_candidates
        
        picks = pick_hot + pick_cold
        
        # If still fewer than 6 numbers, fill randomly from full range
        while len(picks) < 6:
            candidate = random.randint(1, 59)
            if candidate not in picks:
                picks.append(candidate)
        
        return sorted(picks)