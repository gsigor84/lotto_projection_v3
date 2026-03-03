import pandas as pd
import numpy as np
import xgboost as xgb
from models.base_model import BaseModel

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
        
        if len(history) < 19:
            return pd.DataFrame()
        
        for i in range(18, len(history)):
            current_draw = history.iloc[i]
            past_window = history.iloc[i-18:i]
            target_numbers = set([
                current_draw['N1'], current_draw['N2'], current_draw['N3'], 
                current_draw['N4'], current_draw['N5'], current_draw['N6']
            ])
            all_past_nums = past_window[['N1','N2','N3','N4','N5','N6']].values.flatten()
            counts = pd.Series(all_past_nums).value_counts()
            
            # Additional features:
            # Gap since last occurrence (in draws)
            last_occurrence = {}
            for num in range(1, 60):
                last_pos = None
                for idx in range(17, -1, -1):
                    draw_nums = past_window.iloc[idx][['N1','N2','N3','N4','N5','N6']].values
                    if num in draw_nums:
                        last_pos = idx
                        break
                gap = 18 if last_pos is None else (18 - last_pos)
                
                freq_18 = counts.get(num, 0)
                
                data.append({
                    'number': num,
                    'freq_18': freq_18,
                    'gap': gap,
                    'is_winner': 1 if num in target_numbers else 0
                })
        
        return pd.DataFrame(data)

    def train(self, history: pd.DataFrame):
        df = self.prepare_features(history)
        if df.empty:
            self.model = None
            return
        
        X = df[['number', 'freq_18', 'gap']]
        y = df['is_winner']
        
        self.model = xgb.XGBClassifier(
            objective='binary:logistic',
            n_estimators=100,
            max_depth=5,
            eval_metric='logloss',
            random_state=42)
        
        self.model.fit(X, y)

    def predict(self, history: pd.DataFrame) -> list[int]:
        """
        Improved prediction strategy:
        - Train on recent 100 draws incorporating frequency and gap features.
        - Predict probability of each number being drawn next.
        - Combine model prediction with recent hot/cold heuristic:
          * Hot numbers: appeared > avg freq in last 20 draws
          * Cold numbers: not appeared in last 20 draws
        - Use weighted probabilities to pick top 6 numbers.
        """
        if len(history) < 20:
            # Not enough data, fallback to random pick
            return sorted(np.random.choice(range(1, 60), 6, replace=False).tolist())
        
        # Optimization: Only train if not already trained
        if self.model is None:
            recent_100 = history.tail(100)
            self.train(recent_100)
        
        if self.model is None:
            return sorted(np.random.choice(range(1, 60), 6, replace=False).tolist())
        
        last_18 = history.tail(18)
        last_20 = history.tail(20)

        # Frequencies in last 20 draws for heuristic
        recent_nums = last_20[['N1','N2','N3','N4','N5','N6']].values.flatten()
        freq_20 = pd.Series(recent_nums).value_counts().to_dict()
        avg_freq_20 = np.mean(list(freq_20.values())) if freq_20 else 0

        all_past_nums = last_18[['N1','N2','N3','N4','N5','N6']].values.flatten()
        counts_18 = pd.Series(all_past_nums).value_counts()

        candidates = []
        for num in range(1, 60):
            freq_18 = counts_18.get(num, 0)

            # Gap since last occurrence in last 18 draws
            gap = 18
            for idx in range(17, -1, -1):
                draw_nums = last_18.iloc[idx][['N1','N2','N3','N4','N5','N6']].values
                if num in draw_nums:
                    gap = 18 - idx
                    break

            candidates.append({
                'number': num,
                'freq_18': freq_18,
                'gap': gap,
            })

        X_pred = pd.DataFrame(candidates)[['number', 'freq_18', 'gap']]
        model_probs = self.model.predict_proba(X_pred)[:,1]

        weighted_scores = []
        for i, row in X_pred.iterrows():
            num = row['number']
            model_prob = model_probs[i]

            # Heuristic weight adjustments
            freq_last_20 = freq_20.get(num, 0)
            # Hot numbers boost (+10-20% probability)
            if freq_last_20 > avg_freq_20:
                weight = 1.15
            # Cold numbers penalize (-10-20%)
            elif freq_last_20 == 0:
                weight = 0.85
            else:
                weight = 1.0

            # Slight penalty for large gaps to favor recent appearance
            gap_penalty = max(0.7, 1 - (row['gap'] / 25))  # gap from 0 to ~18, scale penalty

            final_score = model_prob * weight * gap_penalty
            weighted_scores.append((num, final_score))

        weighted_scores.sort(key=lambda x: x[1], reverse=True)
        prediction = [num for num, score in weighted_scores[:6]]

        return sorted(prediction)