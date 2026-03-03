import pandas as pd
import numpy as np
import xgboost as xgb
from models.base_model import BaseModel
from datetime import timedelta

class LogicXGBoost(BaseModel):
    def __init__(self):
        self.model = None

    def prepare_features(self, history: pd.DataFrame):
        """
        Creates a dataset where each row is a draw, and features are 
        calculated from the *previous* 18 draws.
        Target: The numbers drawn in the current row.
        """
        data = []
        
        # We need at least 18 past draws to make a prediction
        if len(history) < 19:
            return pd.DataFrame(), pd.Series()

        # Iterate through history, starting from index 18
        # We want to predict row `i` using `i-18` to `i-1`
        
        # Optimization: Pre-calculate counts? 
        # For simplicity/clarity, we iterate.
        
        # Flatten history for global frequency checks if needed, 
        # but here we need rolling windows.
        
        # Let's frame this as a multi-label classification or regression?
        # Simpler approach: Train a binary classifier for EACH number 1..59?
        # Or a single regressor predicting "probability"?
        
        # Single Regressor approach:
        # Rows = (Date, NumberCandidate)
        # Features = Freq in last 18, Gap, etc.
        # Target = 1 if NumberCandidate in Draw, 0 else.
        
        processed_rows = []
        
        # We only use the last N draws for training to keep it fast for this demo
        # or use all available history?
        # Using all is safer for generalization.
        
        for i in range(18, len(history)):
            current_draw = history.iloc[i]
            past_window = history.iloc[i-18:i]
            
            # The actual winning numbers
            target_numbers = set([
                current_draw['N1'], current_draw['N2'], current_draw['N3'], 
                current_draw['N4'], current_draw['N5'], current_draw['N6']
            ])
            
            # Count frequencies in window
            # Flatten window numbers
            all_past_nums = past_window[['N1','N2','N3','N4','N5','N6']].values.flatten()
            counts = pd.Series(all_past_nums).value_counts()
            
            for num in range(1, 60):
                # Features
                freq_18 = counts.get(num, 0)
                
                # Gap: How many draws since this number appeared?
                # Find last index in window where num appeared
                # This is a bit expensive in a loop, but ok for prototype
                
                # Create row
                processed_rows.append({
                    'number': num,
                    'freq_18': freq_18,
                    'is_winner': 1 if num in target_numbers else 0
                })
                
        return pd.DataFrame(processed_rows)

    def train(self, history: pd.DataFrame):
        df = self.prepare_features(history)
        if df.empty:
            return

        X = df[['number', 'freq_18']]
        y = df['is_winner']
        
        self.model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=50)
        self.model.fit(X, y)

    def predict(self, history: pd.DataFrame) -> list[int]:
        # 1. Train on available history (Retraining every time? Slow but mimics 'online' learning)
        # For the Arena, valid strategy is to train on ALL history before the split?
        # Wrapper `predict` gets `history` up to current date.
        
        # To be realistic: Train once or periodically? 
        # The Abstract Base Model `predict` receives `history`. 
        # If we train from scratch every draw, it's very slow (O(N^2)).
        # Simple Hack: Train only on last 100 draws? Or assumes model is pre-trained.
        
        # For this prototype, let's train on the LAST 50 draws available in history
        # to predict the next one. This keeps it fast enough for the loop.
        
        training_subset = history.tail(100) # Use last 100 draws to train
        self.train(training_subset)
        
        if not self.model:
            return list(range(1, 7)) # Fail safe

        # 2. Build features for the NEXT draw (using last 18 of history)
        last_18 = history.tail(18)
        all_past_nums = last_18[['N1','N2','N3','N4','N5','N6']].values.flatten()
        counts = pd.Series(all_past_nums).value_counts()
        
        candidates = []
        for num in range(1, 60):
            candidates.append({
                'number': num,
                'freq_18': counts.get(num, 0)
            })
            
        X_pred = pd.DataFrame(candidates)[['number', 'freq_18']]
        probs = self.model.predict(X_pred)
        
        # 3. Pick top 6
        # Combine probabilities with number
        results = list(zip(range(1, 60), probs))
        results.sort(key=lambda x: x[1], reverse=True)
        
        prediction = [x[0] for x in results[:6]]
        return sorted(prediction)
