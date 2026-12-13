"""
Author: Štefan Ftorek, 2026
"""

from passive.passive_analyzer import PassiveAnalyzer
from passive.spatial_analyzer.spatial_analyzer import SpatialAnalyzer
from passive.temporal_analyzer.temporal_analyzer import TemporalAnalyzer
from passive.frequency_analyzer.frequency_analyzer import FrequencyAnalyzer

# This is a registry containing the identificators of registered
# detector modules mapped to their adapter classes
ANALYZER_CLASSES: dict[str, type[PassiveAnalyzer]] = {
    "ucf": SpatialAnalyzer,
    "cvit2": TemporalAnalyzer,
    # "frequency": FrequencyAnalyzer, # This analyzer is unregistered so far, since it is a stub
}