"""Pinned psm_env_pegboard attachment semantics for original Pick and Place."""
from surgical_sim.envs.needle_rings_full_dof import FullDofAttachment


class PickPlaceOrgAttachment(FullDofAttachment):
    """Both parent frame and attached child use the common-contact object."""
    MAX_FORCE=2.

    def update(self,height,goal_height,contacts,*,blocked=False,has_object=True,approximate=False):
        if blocked or not has_object or self.activated<0:return
        common=self.common_objects(contacts)
        if self.constraint_id is None:
            if self._height_requirement(height,goal_height) and common:
                child=common[-1]
                attachment=self.factory(self.activated,child,child,self.MAX_FORCE)
                identifier=self.next_id;self.next_id+=1
                self.live[identifier]=attachment;self.constraint_id=identifier
                self.events.append(('attach',identifier,self.activated,child,child))
        elif not common and not approximate:self.release(self.activated)
