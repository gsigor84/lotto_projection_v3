class MirageGuard:
    def __init__(self, threshold_ratio=0.5):
        self.threshold_ratio = threshold_ratio

    def detect_mirage(self, train_score, holdout_score):
        """
        Detects if a model is 'hallucinating' success (overfitting).
        
        Args:
            train_score: Average score on training data.
            holdout_score: Average score on holdout data.
            
        Returns:
            bool: True if it's a Mirage (reject), False if safe.
        """
        if train_score == 0:
            return False 
            
        # Example logic: If holdout performance drops by more than 50% compared to training
        ratio = holdout_score / train_score
        
        if ratio < self.threshold_ratio:
            return True # It failed to generalize
            
        return False
