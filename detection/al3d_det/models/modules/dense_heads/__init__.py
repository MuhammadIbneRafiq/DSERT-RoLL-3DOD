
from .anchor_head_single import AnchorHeadSingle
from .anchor_head_template import AnchorHeadTemplate
from .centerpoint_head import CenterHead
from .centerpoint_head_iou import CenterHeadIOU
from .voxelnext_head import VoxelNeXtHead
from .hednet_center_head import HEDNetCenterHead
__all__ = {
    'AnchorHeadTemplate': AnchorHeadTemplate,
    'AnchorHeadSingle': AnchorHeadSingle,
    'CenterHead': CenterHead,
    'CenterHeadIOU': CenterHeadIOU,
    'VoxelNeXtHead': VoxelNeXtHead,
    'HEDNetCenterHead': HEDNetCenterHead,
}
