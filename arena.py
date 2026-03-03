import pandas as pd
import importlib
import sys
from datetime import datetime

class Arena:
    def __init__(self, data_path='history.csv'):
        self.data = self.load_data(data_path)
        
    def load_data(self, filepath):
        """Loads and parses the lottery history data."""
        try:
            df = pd.read_csv(filepath)
            df['Date'] = pd.to_datetime(df['Date'])
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return pd.DataFrame()

    def score_prediction(self, prediction, actual_row):
        """
        Scores a Range Prediction.
        Prediction: [1, 0, 1, 1, 0, 1] (Predicted Mask)
        Actual: [N1, N2, ..., N6] (Actual Numbers)
        """
        ranges = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 59)]
        
        # 1. Convert Actual Numbers to Truth Mask
        actual_mask = [0] * 6
        numbers = list(actual_row)
        for num in numbers:
            for i, (start, end) in enumerate(ranges):
                if start <= num <= end:
                    actual_mask[i] = 1
                    
        # 2. Compare Mask
        # Prediction might be [1,1,1...] or ints. 
        # Check if prediction is a valid mask (len 6, values 0/1)
        if len(prediction) != 6:
            return 0 
            
        matches = 0
        for p, a in zip(prediction, actual_mask):
            if p == a:
                matches += 1
                
        # Score = Number of correct Range Assessments (0-6)
        # 0 = Completely wrong structure
        # 6 = Perfect structure matching the draw
        return matches

    def backtest(self, model_class, start_year=2015, end_year=2025):
        """
        Runs the model against historical data.
        Returns total score and average score.
        """
        total_score = 0
        iterations = 0
        
        # Filter data for the simulation period
        mask = (self.data['Date'].dt.year >= start_year) & (self.data['Date'].dt.year < end_year)
        test_data = self.data.loc[mask].reset_index(drop=True)
        
        # We need history *before* the prediction date to feed the model
        # So we iterate through the test data
        
        # Instantiate model ONCE before the loop
        try:
            model = model_class()
        except Exception as e:
            print(f"Failed to instantiate model: {e}")
            return -1

        for index, row in test_data.iterrows():
            # Get data up to this point
            current_date = row['Date']
            history_subset = self.data[self.data['Date'] < current_date]
            
            if history_subset.empty:
                continue

            try:
                prediction = model.predict(history_subset)
                
                # Actual numbers
                actual = [row['N1'], row['N2'], row['N3'], row['N4'], row['N5'], row['N6']]
                
                # Anti-Cheat / Validation
                if len(prediction) != 6:
                    print(f"Disqualified: Model predicted {len(prediction)} numbers (Required: 6)")
                    return -1

                score = self.score_prediction(prediction, actual)
                total_score += score
                iterations += 1
            except Exception as e:
                # If model crashes, penalty
                print(f"Model crashed on {current_date}: {e}")
                return -1 # Severe penalty for crashing

        avg_score = total_score / iterations if iterations > 0 else 0
        return total_score, avg_score

if __name__ == "__main__":
    # Test run
    from models.logic_xgboost import LogicXGBoost
    arena = Arena()
    print("Starting Backtest (LogicXGBoost - Autonomous MCMC)...")
    # Run slightly longer test for better sample size, but be mindful of MCMC speed
    score, avg = arena.backtest(LogicXGBoost, start_year=2024, end_year=2025) 

    print(f"Backtest Complete. Total Score: {score}, Avg: {avg}")
