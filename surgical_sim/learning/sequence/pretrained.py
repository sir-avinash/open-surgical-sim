"""Pinned Dev experiment initialization, including its unused loaded heads."""
from .goal_conditioned import GoalConditionedDecisionTransformer
from .model_loader import PretrainedModelBuilder


def initialize_pretrained(root, task, index, state_dim, goal_dim, act_dim, *, max_length=100):
    """Load the source backbone and initialize fresh task heads as experiment() does.

    The source loads all twelve saved task modules but comments out their injection.
    Retaining that load also retains its validation and random-number consumption.
    This is initialization for a new optimizer, not training checkpoint resume.
    """
    backbone, _unused_task_modules = PretrainedModelBuilder.build(
        str(root), task, index, 1000, 128, state_dim, goal_dim, act_dim)
    return GoalConditionedDecisionTransformer(
        state_dim, goal_dim, act_dim, 128, max_length=max_length, max_ep_len=1000,
        GPT_backbone=backbone)
