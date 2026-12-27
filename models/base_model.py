from abc import ABC, abstractmethod


class BaseModel(ABC):
    """Common interface every model in the pool (RF/GRU/LSTM/BiLSTM) implements."""

    name = "base"

    @abstractmethod
    def train(self, train_df, val_df=None, scaler=None, scale_cols=None):
        ...

    @abstractmethod
    def predict(self, df, scaler=None, scale_cols=None):
        """Returns (y_true, y_pred) as numpy arrays."""
        ...
