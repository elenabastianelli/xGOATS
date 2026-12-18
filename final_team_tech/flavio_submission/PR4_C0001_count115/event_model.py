"""Task 3 (optional, not done by the team in TT2): official baseline, always no shot and no foul."""
import numpy as np


class EventModel:
    def __init__(self, submission_dir):
        pass

    def predict(self, tracking):
        return np.zeros(2, dtype=np.int64)
