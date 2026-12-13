"""
Author: Štefan Ftorek, 2026
The original author is David Drtil,
this is a newly created module from a previous implementation
"""

from passive.passive_analyzer import PassiveAnalyzer
from passive.spatial_analyzer.ucf_detector import get_ucf_detector

class SpatialAnalyzer(PassiveAnalyzer):
    # Default configuration constants
    DEFAULT_QUEUE_SIZE = 4
    
    def __init__(self, queue_size: int, device: str):
        super().__init__(queue_size, device)
        self.detector = get_ucf_detector(device)

    def predict(self, passive_input):
        tensor = passive_input.get("passive_face_input")
        if tensor is None:
            return None
        return self.detector.predict(tensor.to(self.device))