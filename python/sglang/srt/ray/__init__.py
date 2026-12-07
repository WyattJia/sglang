import os as _os
import sys as _sys

from sglang.srt.environ import envs as _early_envs

# Arm CUPTI HES inside Ray worker processes before RayEngine -> Engine ->
# scheduler imports touch torch/Mamba/FLA CUDA queries.
if _early_envs.SGLANG_CUPTI_HES.get() and (
    "RAY_RAYLET_PID" in _os.environ
    or (bool(_sys.argv) and "default_worker" in _sys.argv[0])
):
    from sglang.srt.observability.cupti_hes import (
        arm_cupti_hes_early as _arm_cupti_hes_early,
    )

    _arm_cupti_hes_early()

from sglang.srt.ray.engine import RayEngine  # isort: skip

__all__ = ["RayEngine"]
