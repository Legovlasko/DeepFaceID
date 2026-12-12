"""
Author: Štefan Ftorek, 2026
"""

from dataclasses import dataclass
import math

# Immutable set of supported detectors
SUPPORTED_DETECTORS: frozenset[str] = frozenset({"ucf", "cvit2"})

# Supported policies with their corresponding detector set
POLICY_DETECTORS: dict[str, frozenset[str]] = {
    "original": frozenset({"ucf", "cvit2"}),
    "ucf_only": frozenset({"ucf"}),
}

@dataclass(frozen=True)
class DetectorProfile:
    """
    Data class used to represent a loaded detector profile.
    The 2 main profiles to be supported are UCF-only and UCF+CViT2.
    """
    name: str
    enabled_detectors: tuple[str, ...]
    score_weights: dict[str, float]
    decision_policy: str    # specifies how to make the final verdict. The calculation changes based on active detectors.
 
    def __post_init__(self) -> None:
        """
        Validates fields of a DetectorProfile object
        """
        if not self.name.strip():
            raise ValueError("Detector profile name cannot be empty.")
        
        if len(self.enabled_detectors) == 0:
            raise ValueError("No detectors specified for a profile")
        
        unique_detectors = set(self.enabled_detectors) # Make a set of all detectors to detect duplicates. Duplicated values will be reduced to just one in a set
        if len(unique_detectors) != len(self.enabled_detectors):
            raise ValueError("Duplicate detectors defined in the profile")
        
        # Set difference to detect unsupported detectors
        unsupported_detectors = unique_detectors - SUPPORTED_DETECTORS
        if unsupported_detectors:
            raise ValueError(
                f"Unsupported detectors: {sorted(unsupported_detectors)}"
            )
        
        # Get all keys to detect wrong keys compared to detectors
        if set(self.score_weights) != unique_detectors:
            raise ValueError(
                "Score weights must correspond to enabled detectors."
            )
            
        # Test each weight value
        for detector, weight in self.score_weights.items():
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(
                    f"Invalid score weight for detector '{detector}': {weight}"
                )
             
        # At least some weight must be positive to get a valid score   
        if not any(weight > 0 for weight in self.score_weights.values()):
            raise ValueError("At least one score weight must be positive.")

        # Check if there is a valid set of detectors to be used with the policy,
        # otherwise the policy is unsupported
        required_detectors = POLICY_DETECTORS.get(self.decision_policy)
        if required_detectors is None:
            raise ValueError(
                f"Unknown decision policy {self.decision_policy!r}. "
                f"Available policies: {sorted(POLICY_DETECTORS)}"
            )

        # If these don't match, it means that the policy is not supported for this detector combination
        if unique_detectors != required_detectors:
            raise ValueError(
                f"Decision policy {self.decision_policy!r} requires exactly "
                f"{sorted(required_detectors)}, got {sorted(unique_detectors)}."
            )

BASELINE_PROFILE = DetectorProfile(
    # Default detector profile used by the original app,
    # uses UCF + CViT2
    name="baseline",
    enabled_detectors=("ucf", "cvit2"),
    score_weights={"ucf": 0.8, "cvit2": 0.2},
    decision_policy="original",
)

UCF_ONLY_PROFILE = DetectorProfile(
    # Experimental detector profile which only uses the UCF spatial analyzer
    name="ucf_only",
    enabled_detectors=("ucf",),
    score_weights={"ucf": 1.0},
    decision_policy="ucf_only",
)

DETECTOR_PROFILES = {
    BASELINE_PROFILE.name: BASELINE_PROFILE,
    UCF_ONLY_PROFILE.name: UCF_ONLY_PROFILE,
}
