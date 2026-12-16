"""Dev MatchBoardRL attachment lifecycle, including its activation quirks.

The task callback may attach without activation. Opening releases only when
the inherited activation flag is set; contact-loss release leaves that flag
unchanged. These behaviors follow the pinned source, not a generic grasper.
"""
from .match_board_rl import attachment_eligible


class MatchBoardAttachment:
    def __init__(self,factory,collision_filter,initial_height,scale=5.):
        self.factory=factory;self.collision_filter=collision_filter
        self.initial_height=initial_height;self.scale=scale
        self.activated=-1;self.attachment=None

    def release_constraint(self,*,blocked=False):
        if blocked or self.attachment is None:return
        self.attachment.release()
        self.attachment=None
        self.collision_filter(True)

    def command(self,grip,contacts,*,blocked=False,approximate=False,tip_distance=float('inf')):
        if blocked:return
        if grip<0:
            if self.activated<0:
                if approximate:
                    if tip_distance<.002*self.scale:
                        self.activated=0
                        self.collision_filter(False)
                elif all(contacts):self.activated=0
        elif self.activated==0:
            self.activated=-1
            self.release_constraint()

    def update(self,height,contacts,*,blocked=False,has_object=True,approximate=False,haptic=False):
        if blocked or not has_object:return
        if self.attachment is None:
            if attachment_eligible(height,self.initial_height,approximate=approximate,haptic=haptic,scale=self.scale):
                self.attachment=self.factory()
        elif not any(contacts) and not approximate:self.release_constraint()

    def close(self):
        self.release_constraint()
        self.activated=-1
