"""Extra hook for shot_render.py on CPU-only GitHub Actions runners.
Switches Cycles device to CPU if no GPU is available, while preserving
all flicker-lock settings (seed=0, no adaptive sampling, OIDN, no motion blur).
"""
import bpy

sc = bpy.context.scene
pr = bpy.context.preferences.addons["cycles"].preferences
has_gpu = False
try:
    pr.get_devices()
    has_gpu = any(d.type in {"OPTIX", "CUDA", "HIP", "ONEAPI"} and d.use for d in pr.devices)
except Exception:
    has_gpu = False

if not has_gpu:
    sc.cycles.device = "CPU"
    print("SHOTR extra cpu_fallback: no GPU detected, switched Cycles to CPU", flush=True)
else:
    print("SHOTR extra cpu_fallback: GPU available, keeping GPU", flush=True)
