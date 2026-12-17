from .mean_vfe import MeanVFE
from .dynamic_mean_vfe import DynamicMeanVFE, DynamicMeanVFERadar
from .backbone3d import Backbone3D
from .backbone3d_align import Backbone3D_align, Backbone3D_align_radar, Backbone3D_align_radar_only, LidarRadarUnion, LidarRadarUnionPass
from .voxelnext_backbone import VoxelResBackBone8xVoxelNeXt
from .hednet_backbone import HEDNet
from .dynamic_voxel_vfe import DynamicVoxelVFE
__all__ = {
    'MeanVFE': MeanVFE,
    'DynamicMeanVFE': DynamicMeanVFE,
    'DynamicMeanVFERadar': DynamicMeanVFERadar,
    'Backbone3D': Backbone3D,
    'Backbone3D_align': Backbone3D_align,
    'Backbone3D_align_radar': Backbone3D_align_radar,
    'Backbone3D_align_radar_only':Backbone3D_align_radar_only,
    'LidarRadarUnion': LidarRadarUnion,
    'LidarRadarUnionPass': LidarRadarUnionPass,
    'VoxelResBackBone8xVoxelNeXt': VoxelResBackBone8xVoxelNeXt,
    'HEDNet': HEDNet,
    'DynamicVoxelVFE': DynamicVoxelVFE,
}