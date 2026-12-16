"""Unregistered Dev NeedleRingsFullDof matrix-step variant, without device I/O."""
from .needle_rings import NeedleRings,NeedleRingsAttachment


class FullDofAttachment(NeedleRingsAttachment):
    def command(self,arm,grip,contacts,*,blocked=False,approximate=False,tip_distance=float('inf')):
        if approximate:
            return super().command(arm,grip,contacts,blocked=blocked,approximate=True,tip_distance=tip_distance)
        if blocked:return
        if grip>=0:self.release(arm)
        elif self.activated<0 and all(set(jaw)&self.rigid_ids for jaw in contacts):
            # Unlike the RL base, full-DoF activation does not require the
            # jaws to touch the same body. Attachment creation still does.
            self.activated=arm

    def release(self,arm,*,blocked=False):
        if blocked or self.activated!=arm:return
        self.activated=-1
        if self.constraint_id is None:return
        try:
            identifier=self.constraint_id
            self.events.append(('remove_attempt',identifier))
            attachment=self.live.get(identifier)
            if attachment is not None:attachment.release();del self.live[identifier]
            self.constraint_id=None
        except Exception as error:
            self.events.append(('release_error',type(error).__name__))


class NeedleRingsFullDof(NeedleRings):
    ATTACHMENT_CLASS=FullDofAttachment

    def step_matrix(self,right_action,right_orientation,left_action,left_orientation):
        """Advance one source-duration step with absolute RCM-tip rotations.

        Four-component actions carry world translation increments and a jaw
        angle. This interface is separate from the inherited ten-value oracle
        path; it does not connect to haptic devices or simulate force feedback.
        """
        self.command_full_dof(right_action,right_orientation,left_action,left_orientation)
        return self._finish_step([right_action[3],left_action[3]])
