"""Experimental Dev GauzeRetrieveRL candidate; rigid gauze, not cloth.

Source contact gates and task contracts are preserved. Newton contact response
and bounded-weld integration remain experimental, without trajectory parity.
"""
from .gauze_retrieve import GauzeRetrieve
from .dev_psm_rl import DevPsmRLMixin
from surgical_sim.backends.coupled_motor import CoupledContactMotor


class DevGauzeRetrieve(DevPsmRLMixin,GauzeRetrieve):
    ASSET_SOURCE='dev'
    TRAY_FLOATING=True

    def __init__(self,seed=None,attachment='bounded',controller_factory=CoupledContactMotor):
        super().__init__(seed=seed,attachment=attachment,controller_factory=controller_factory)
