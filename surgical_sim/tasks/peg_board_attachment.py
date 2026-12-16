"""Pinned Dev Peg Board shared-gripper attachment lifecycle.

IDs belong only to this source-task registry, never Newton's internal joints.
The source uses the last set-intersection member for the parent frame while
always attaching the selected task object. Release visits every earlier ID;
missing IDs are harmless (Bullet logs a warning but does not raise).
"""
class PegBoardAttachment:
    MAX_FORCE = 30.

    def __init__(self, factory, collision_filter, rigid_ids, object_id, scale=5.):
        self.factory = factory
        self.collision_filter = collision_filter
        self.rigid_ids = set(rigid_ids)
        self.object_id = object_id
        self.scale = scale
        self.activated = -1
        self.constraint_id = None
        self.next_id = 1
        self.live = {}
        self.events = []

    def common_objects(self, contacts):
        return list((set(contacts[0]) & self.rigid_ids) &
                    (set(contacts[1]) & self.rigid_ids))

    def release(self, arm, *, blocked=False):
        if blocked or self.activated != arm:
            return
        self.activated = -1
        if self.constraint_id is None:
            return
        try:
            for identifier in range(1, self.constraint_id + 1):
                self.events.append(('remove_attempt', identifier))
                attachment = self.live.get(identifier)
                if attachment is not None:
                    attachment.release()
                    del self.live[identifier]
            self.constraint_id = None
        except Exception as error:
            # Like the source: activation clears first, the stale slot remains,
            # and the callback will subsequently skip this inactive gripper.
            self.events.append(('release_error', type(error).__name__))

    def command(self, arm, grip, contacts, *, blocked=False,
                approximate=False, tip_distance=float('inf')):
        if blocked:
            return
        if grip >= 0:
            self.release(arm)
        elif self.activated < 0:
            if approximate:
                if tip_distance < .002 * self.scale:
                    self.activated = arm
                    self.collision_filter(arm, False)
            elif self.common_objects(contacts):
                self.activated = arm

    def _height_requirement(self,height,goal_height):
        return height > goal_height + .01 * self.scale

    def update(self, height, goal_height, contacts, *, blocked=False,
               has_object=True, approximate=False):
        """Contacts is a pair of jaw-body-ID lists for the active arm."""
        if blocked or not has_object or self.activated < 0:
            return
        common = self.common_objects(contacts)
        if self.constraint_id is None:
            if self._height_requirement(height,goal_height) and common:
                attachment = self.factory(self.activated, common[-1],
                                          self.object_id, self.MAX_FORCE)
                identifier = self.next_id
                self.next_id += 1
                self.live[identifier] = attachment
                self.constraint_id = identifier
                self.events.append(('attach', identifier, self.activated, common[-1], self.object_id))
        elif not common and not approximate:
            self.release(self.activated)

    def close(self):
        for attachment in tuple(self.live.values()):
            attachment.release()
        self.live.clear()
        self.constraint_id = None
        self.activated = -1
