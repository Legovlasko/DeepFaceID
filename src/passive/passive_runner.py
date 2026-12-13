"""
Original author: David Drtil
Original project: DeepFaceID
License: MIT

Modified by: Štefan Ftorek, 2026
Future Modifications:
- Configurable detector selection
- Dynamic analyzer initialization
- Generalized result collection
"""

import torch
from collections import deque
from dataclasses import dataclass
from passive.passive_analyzer import PassiveAnalyzer, AnalyzerResult
from passive.spatial_analyzer.spatial_analyzer import SpatialAnalyzer
from passive.frequency_analyzer.frequency_analyzer import FrequencyAnalyzer
from passive.temporal_analyzer.temporal_analyzer import TemporalAnalyzer
from passive.detector_profiles import DetectorProfile, BASELINE_PROFILE
from passive.analyzer_registry import ANALYZER_CLASSES

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

PASSIVE_WEIGHTS = {'spatial': 0.8, 'frequency': 0.0, 'temporal': 0.2}


@dataclass
class PassiveResult:
    spatial: AnalyzerResult
    frequency: AnalyzerResult
    temporal: AnalyzerResult
    score_cur: float = None
    score_avg: float = None
    score_max: float = None
    score_smooth: float = None

    def __post_init__(self):
        self.score_cur = self._weighted('current_score', PASSIVE_WEIGHTS)
        self.score_avg = self._weighted('avg_score', PASSIVE_WEIGHTS)
        self.score_max = self._weighted('max_score', PASSIVE_WEIGHTS)

    def _weighted(self, attr, weights):
        total, weight = 0.0, 0.0
        for key, w in weights.items():
            score = getattr(getattr(self, key), attr)
            if score is not None:
                total += score * w
                weight += w
        return total / weight if weight else None

class PassiveRunner:
    def __init__(self, detector_profile: DetectorProfile = BASELINE_PROFILE):
        """self.spatial = SpatialAnalyzer(queue_size=4, device=DEVICE)
        self.frequency = FrequencyAnalyzer(queue_size=4, device=DEVICE)
        self.temporal = TemporalAnalyzer(queue_size=8, device=DEVICE)"""
        
        self.detector_profile = detector_profile
        self._workers: dict[str, PassiveAnalyzer] = {}
        
        for detector_name in self.detector_profile.enabled_detectors:
            analyzer_class = ANALYZER_CLASSES[detector_name]
            new_worker = analyzer_class(queue_size=analyzer_class.DEFAULT_QUEUE_SIZE, device=DEVICE)
            self._workers[detector_name] = new_worker
        
        # Temporary attribute assignments to keep backwards compatibility
        self.spatial = self._workers["ucf"]
        self.temporal = self._workers["cvit2"]
        
        # Temporary frequency analyzer assignment for compatibility, frequency is unsupported in detector profiles
        self.frequency = FrequencyAnalyzer(queue_size=4, device=DEVICE)
        self._workers["frequency"] = self.frequency
        
        self._score_window = deque(maxlen=5)    # smooth window

    def start(self):
        for worker in self._workers.values():
            worker.start()

    def submit(self, passive_input):
        if passive_input.get("passive_face_input") is not None:
            self.spatial.submit(passive_input)
            self.frequency.submit(passive_input)
        if passive_input.get("cvit_face_tensor") is not None:
            self.temporal.submit(passive_input)

    def get_passive_result(self):
        spatial = self.spatial.get_result()
        frequency = self.frequency.get_result(ref_frame=spatial.current_frame)
        temporal = self.temporal.get_result(ref_frame=spatial.current_frame)
        result = PassiveResult(spatial=spatial, frequency=frequency, temporal=temporal)
        if result.score_cur is not None:
            self._score_window.append(result.score_cur)
        if self._score_window:
            result.score_smooth = sum(self._score_window) / len(self._score_window)
        return result

    def stop(self):
        for worker in self._workers.values():
            worker.stop()

    def reset(self):
        for worker in self._workers.values():
            worker.reset()
        self._score_window.clear()

    # This method serves as a forwarder to LivenessDetectionEngine to keep support for now
    def get_temporal_window_stats(self):
        return self.temporal.get_temporal_window_stats()

    # TODO: Some method to get the combined detector score should be added,
    # This would be used directly in LivenessDetectionEngine for decisions