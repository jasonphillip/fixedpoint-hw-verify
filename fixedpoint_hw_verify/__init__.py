"""Fixed-point hardware verification tasks with exact integer answers, and their CPU grader.

The grader, the numerical reference, the task generator and the frozen task data
need only `pydantic`. The Verifiers v1 taskset needs the optional `verifiers`
extra, so it is imported on first use and not at package import.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fixedpoint_hw_verify.taskset import FixedPointHWVerifyTaskset

__version__ = "0.1.3"
__all__ = ["FixedPointHWVerifyTaskset"]


def __getattr__(name: str) -> object:
    if name != "FixedPointHWVerifyTaskset":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        from fixedpoint_hw_verify.taskset import FixedPointHWVerifyTaskset
    except ModuleNotFoundError as exc:
        if exc.name != "verifiers" and not (exc.name or "").startswith("verifiers."):
            raise
        raise ImportError(
            "FixedPointHWVerifyTaskset needs the Verifiers framework. "
            "Install it with: pip install 'fixedpoint-hw-verify[verifiers]'"
        ) from exc
    globals()[name] = FixedPointHWVerifyTaskset
    return FixedPointHWVerifyTaskset
