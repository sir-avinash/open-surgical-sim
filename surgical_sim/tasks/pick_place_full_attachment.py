"""Pinned single-arm full-DoF attachment: selected frame, contacted child."""
from surgical_sim.envs.needle_rings_full_dof import FullDofAttachment


class PickPlaceFullAttachment(FullDofAttachment):
    def update(self,height,goal_height,contacts,*,blocked=False,has_object=True,approximate=False):
        if blocked or not has_object or self.activated<0:return
        common=self.common_objects(contacts)
        if self.constraint_id is None:
            if self._height_requirement(height,goal_height) and common:
                # psm_env_full computes the frame from obj_id but attaches
                # the last common-contact body. This differs from the RL base.
                child=common[-1]
                attachment=self.factory(self.activated,self.object_id,child,self.MAX_FORCE)
                identifier=self.next_id;self.next_id+=1
                self.live[identifier]=attachment;self.constraint_id=identifier
                self.events.append(('attach',identifier,self.activated,self.object_id,child))
        elif not common and not approximate:self.release(self.activated)
