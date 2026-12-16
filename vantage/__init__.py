"""vantage: viewpoint-variation tasks, oracles, validation and dataset tooling built on `surgical_sim`.

`vantage` depends on `surgical_sim` (the simulator); `surgical_sim` never imports `vantage`. This module imports nothing
heavy so that the vision-only controller in `vantage.visuomotor` can be inspected without the simulator.
"""
__version__ = '0.1.0'
