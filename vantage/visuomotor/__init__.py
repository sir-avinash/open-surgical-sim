"""Classical visuomotor controller for NeedleRings (OpenCV, NumPy, SciPy only).

This package must stay importable without the simulator: it imports nothing from `surgical_sim`.
The controller process loads it as a top-level package named `visuomotor` from the `vantage/` directory, so that
neither `surgical_sim` nor `vantage` is importable inside it.
"""
