"""Original Peg Board contacted-object lifecycle with variant height gate."""
from .pick_place_org_attachment import PickPlaceOrgAttachment
from .peg_board_org import attachment_height_met


class PegBoardOrgAttachment(PickPlaceOrgAttachment):
    def __init__(self,*args,variant='original',**kwargs):
        attachment_height_met(0,0,variant=variant)
        self.variant=variant
        super().__init__(*args,**kwargs)

    def _height_requirement(self,height,goal_height):
        return attachment_height_met(height,goal_height,variant=self.variant,scale=self.scale)
