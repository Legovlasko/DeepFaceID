"""
Author: Štefan Ftorek, 2026
The original author is David Drtil,
this is a newly created module from a previous implementation
"""


from passive.passive_analyzer import PassiveAnalyzer
from passive.temporal_analyzer.cvit_detector import get_cvit_detector, WINDOW_SIZE, INFERENCE_STEP, FAKE_THRESHOLD


class TemporalAnalyzer(PassiveAnalyzer):
    # Default configuration constants
    DEFAULT_QUEUE_SIZE = 8
    
    def __init__(self, queue_size: int, device: str):
        super().__init__(queue_size, device)
        self.detector = get_cvit_detector(device)
        self._frame_buffer: list = []  # accumulates tensors for sliding window
        self._frames_since_last = 0    # frames received since last prediction

    def predict(self, passive_input):
        tensor = passive_input.get("cvit_face_tensor")
        if tensor is None:
            return None

        self._frame_buffer.append(tensor)
        self._frames_since_last += 1

        if len(self._frame_buffer) < WINDOW_SIZE:
            return None

        if self._frames_since_last < INFERENCE_STEP:
            return None

        # Sliding window: use last WINDOW_SIZE frames, predict every INFERENCE_STEP
        self._frames_since_last = 0
        score = self.detector.predict_window(self._frame_buffer[-WINDOW_SIZE:])
        self._frame_buffer = self._frame_buffer[-WINDOW_SIZE:]  # trim for memory
        return score

    def reset(self):
        super().reset()
        self._frame_buffer = []
        self._frames_since_last = 0
        
    # This method has been moved from PassiveRunner to TemporalAnalyzer, since it is directly related to the CViT2 detector
    def get_temporal_window_stats(self) -> tuple[float, int, int] | None:
        buf = self.get_score_buffer()
        if not buf:
            return None
        windows = [v for _, v in sorted(buf.items())]
        return max(windows), sum(1 for m in windows if m >= FAKE_THRESHOLD), len(windows)
    
