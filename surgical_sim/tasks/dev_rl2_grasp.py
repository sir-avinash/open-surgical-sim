"""Pinned psm_env_RL_2 physical contact decisions, including its child mismatch.

This is a source contract, not yet a registered PegTransferRL runtime. Source
callbacks compute a frame from a contacted rigid object but constrain obj_id;
callers must retain that distinction rather than silently relabeling a grasp.
"""
from dataclasses import dataclass


def common_rigid_contacts(left,right,rigid_ids):
    rigid=set(rigid_ids)
    # Preserve the original Python set-intersection selection semantics.
    return list(set(body for body in left if body in rigid)&set(body for body in right if body in rigid))


@dataclass(frozen=True)
class AttachmentDecision:
    operation:str
    frame_body:int|None=None
    child_body:int|None=None
    max_force:float|None=None


def attachment_decision(left,right,rigid_ids,*,selected_object,activated,
                        has_constraint,requirement_met,block_gripper=False,
                        has_object=True,contact_approx=False):
    if block_gripper or not has_object or activated<0:return AttachmentDecision('skip')
    common=common_rigid_contacts(left,right,rigid_ids)
    if not has_constraint:
        if requirement_met and common:
            return AttachmentDecision('create',int(common[-1]),int(selected_object),30.)
        return AttachmentDecision('skip')
    if not common and not contact_approx:return AttachmentDecision('release')
    return AttachmentDecision('retain')
