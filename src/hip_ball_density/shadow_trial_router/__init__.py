"""Shadow (canary) trial routing: dual-run policies without mutating production weights."""

from .contracts import (
    ShadowBatchResult,
    ShadowPipelineReport,
    ShadowTrialConfig,
    ShadowTrialError,
    UnderburnWarning,
)
from .service import ShadowTrialRouter

__all__ = [
    "ShadowBatchResult",
    "ShadowPipelineReport",
    "ShadowTrialConfig",
    "ShadowTrialError",
    "ShadowTrialRouter",
    "UnderburnWarning",
]
