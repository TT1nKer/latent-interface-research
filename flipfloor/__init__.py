"""flipfloor: how many per-start flips would any small change to a policy cause?

Compare a policy update against perturbations of matched size that carry none of its content,
on the same paired starts, before attributing regressions or fixes to the update.
"""
from .report import FlipReport, flip_report, pooled_lift

__all__ = ["FlipReport", "flip_report", "pooled_lift", "matched_noise", "function_size"]
__version__ = "0.2.0"


def __getattr__(name):
    # torch is only needed to build perturbations, not to score outcome tables.
    if name in ("matched_noise", "function_size"):
        from . import noise
        return getattr(noise, name)
    raise AttributeError(name)
