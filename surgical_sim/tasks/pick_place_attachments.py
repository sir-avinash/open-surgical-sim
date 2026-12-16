"""Pinned PickAndPlaceRL attachment lifecycle, including range-release quirks.

Logical IDs cover source task attachments only, not Newton's internal joint
constraints. Scene owners must not mix untracked source-created constraints
with this compatibility registry.
"""
class PickPlaceAttachments:
    def __init__(self,factory,initial_heights,scale=5.):
        self.factory=factory;self.initial_heights=tuple(initial_heights);self.scale=scale
        self.slots=[None,None];self.live={};self.next_id=1;self.events=[];self.history=[]

    def _remove(self,identifier):
        attachment=self.live.pop(identifier,None)
        if attachment is not None:attachment.release()

    def release(self,index):
        identifier=self.slots[index]
        if identifier is None:return
        if index==0:
            self._remove(identifier);self.slots[0]=None
        else:
            for i in range(1,identifier+1):self._remove(i)
            # Source leaves a stale second slot if later constraints survive.
            if not self.live:self.slots[1]=None
        self.events.append({'event':'release','object':index,'id':identifier})

    def command(self,grip,*,blocked=False):
        if not blocked and grip>=0:
            self.release(0);self.release(1)

    def update(self,heights,contacts,grip,*,blocked=False,has_object=True,approximate=False,haptic=False):
        if blocked or not has_object:return
        for index in range(2):
            if self.slots[index] is None:
                eligible=(grip is None or grip<0) and (approximate or haptic or heights[index]>self.initial_heights[index]+.005*self.scale)
                if eligible:
                    identifier=self.next_id;self.next_id+=1
                    self.live[identifier]=self.factory(index)
                    self.history.append(self.live[identifier])
                    self.slots[index]=identifier
                    self.events.append({'event':'attach','object':index,'id':identifier})
            elif not contacts[index] and not approximate:
                self.release(index)

    def close(self):
        for attachment in tuple(self.live.values()):attachment.release()
        self.live.clear();self.slots[:]=[None,None]
