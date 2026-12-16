"""Playback rates from the registered tasks' source physics ticks per action."""
from fractions import Fraction


def action_frame_rate(task_id):
    # ActiveTrack adds ten target-motion ticks after the 24 control ticks.
    if task_id=='ActiveTrack-v0':return Fraction(240,34)
    if task_id in ('ECMReach-v0','MisOrient-v0','StaticTrack-v0'):return 10
    return 5  # PSM tasks advance 48 ticks at 240 Hz per action.
