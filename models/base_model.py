from abc import ABC, abstractmethod
import pandas as pd

class BaseModel(ABC):
    @abstractmethod
    def predict(self, history: pd.DataFrame) -> list[int]:
        """
        Predicts the next lottery numbers based on history.
        Args:
            history: DataFrame containing past draws.
        Returns:
            list[int]: Predicted numbers.
        """
        pass
