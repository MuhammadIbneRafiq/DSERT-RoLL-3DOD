"""
DynamicVoxelVFE (PointNet over the points of each voxel, voxelized on the GPU), the VFE of HEDNet's configs. Ported
from github.com/zhanggang001/HEDNet commit 8694e7f (pcdet/models/backbones_3d/vfe/dynamic_voxel_vfe.py and
PFNLayerV2 from dynamic_pillar_vfe.py, Apache-2.0). Parameter names and computation are the authors'.

Changes from the original, none of which change what it computes:
- The merged voxel key is int64 (the original uses int32: batch_idx * X*Y*Z overflows int32 for large grids or batches,
  merging points into wrong voxels), as this repo's DynamicMeanVFE does. Identical wherever int32 does not overflow.
- torch_scatter is used when installed (it is on Snellius); otherwise the same max/mean in plain PyTorch.

Input per point: (batch_idx, x, y, z, f...) -> features [x, y, z, f..., x - voxel point mean (3), x - voxel centre (3)]
(USE_ABSLOTE_XYZ: True), so the first linear layer has 3 + k + 6 inputs for k extra point channels.
"""
import torch
import torch.nn as nn

try:
    import torch_scatter
except Exception:
    torch_scatter = None


def scatter_max(src, index):
    if torch_scatter is not None:
        return torch_scatter.scatter_max(src, index, dim=0)[0]
    num = int(index.max().item()) + 1 if index.numel() else 0
    out = src.new_zeros((num, src.shape[1]))
    return out.scatter_reduce(0, index[:, None].expand_as(src), src, reduce='amax', include_self=False)


def scatter_mean(src, index):
    if torch_scatter is not None:
        return torch_scatter.scatter_mean(src, index, dim=0)
    num = int(index.max().item()) + 1 if index.numel() else 0
    total = src.new_zeros((num, src.shape[1])).index_add_(0, index, src)
    count = torch.bincount(index, minlength=num).clamp_(min=1).unsqueeze(1).to(src.dtype)
    return total / count


class PFNLayerV2(nn.Module):
    def __init__(self, in_channels, out_channels, use_norm=True, last_layer=False):
        super().__init__()

        self.last_vfe = last_layer
        self.use_norm = use_norm
        if not self.last_vfe:
            out_channels = out_channels // 2

        if self.use_norm:
            self.linear = nn.Linear(in_channels, out_channels, bias=False)
            self.norm = nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01)
        else:
            self.linear = nn.Linear(in_channels, out_channels, bias=True)

        self.relu = nn.ReLU()

    def forward(self, inputs, unq_inv):
        x = self.linear(inputs)
        x = self.norm(x) if self.use_norm else x
        x = self.relu(x)
        x_max = scatter_max(x, unq_inv)

        if self.last_vfe:
            return x_max
        else:
            x_concatenated = torch.cat([x, x_max[unq_inv, :]], dim=1)
            return x_concatenated


class DynamicVoxelVFE(nn.Module):
    def __init__(self, model_cfg, num_point_features, voxel_size, grid_size, point_cloud_range, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg

        self.use_norm = self.model_cfg.USE_NORM
        self.with_distance = self.model_cfg.WITH_DISTANCE
        self.use_absolute_xyz = self.model_cfg.USE_ABSLOTE_XYZ
        num_point_features += 6 if self.use_absolute_xyz else 3
        if self.with_distance:
            num_point_features += 1

        self.num_filters = self.model_cfg.NUM_FILTERS
        assert len(self.num_filters) > 0
        num_filters = [num_point_features] + list(self.num_filters)

        pfn_layers = []
        for i in range(len(num_filters) - 1):
            in_filters = num_filters[i]
            out_filters = num_filters[i + 1]
            pfn_layers.append(
                PFNLayerV2(in_filters, out_filters, self.use_norm, last_layer=(i >= len(num_filters) - 2))
            )
        self.pfn_layers = nn.ModuleList(pfn_layers)

        self.voxel_x = voxel_size[0]
        self.voxel_y = voxel_size[1]
        self.voxel_z = voxel_size[2]
        self.x_offset = self.voxel_x / 2 + point_cloud_range[0]
        self.y_offset = self.voxel_y / 2 + point_cloud_range[1]
        self.z_offset = self.voxel_z / 2 + point_cloud_range[2]

        self.scale_xyz = int(grid_size[0] * grid_size[1] * grid_size[2])
        self.scale_yz = int(grid_size[1] * grid_size[2])
        self.scale_z = int(grid_size[2])

        self.grid_size = torch.tensor(grid_size).cuda()
        self.voxel_size = torch.tensor(voxel_size).cuda()
        self.point_cloud_range = torch.tensor(point_cloud_range).cuda()

    def get_output_feature_dim(self):
        return self.num_filters[-1]

    def forward(self, batch_dict, **kwargs):
        points = batch_dict['points']  # (batch_idx, x, y, z, f...)

        points_coords = torch.floor(
            (points[:, [1, 2, 3]] - self.point_cloud_range[[0, 1, 2]]) / self.voxel_size[[0, 1, 2]]).int()
        mask = ((points_coords >= 0) & (points_coords < self.grid_size[[0, 1, 2]])).all(dim=1)
        points = points[mask]
        points_coords = points_coords[mask]
        points_xyz = points[:, [1, 2, 3]].contiguous()

        pc = points_coords.long()
        merge_coords = points[:, 0].long() * self.scale_xyz + \
            pc[:, 0] * self.scale_yz + \
            pc[:, 1] * self.scale_z + \
            pc[:, 2]

        unq_coords, unq_inv, unq_cnt = torch.unique(merge_coords, return_inverse=True, return_counts=True, dim=0)

        points_mean = scatter_mean(points_xyz, unq_inv)
        f_cluster = points_xyz - points_mean[unq_inv, :]

        f_center = torch.zeros_like(points_xyz)
        f_center[:, 0] = points_xyz[:, 0] - (points_coords[:, 0].to(points_xyz.dtype) * self.voxel_x + self.x_offset)
        f_center[:, 1] = points_xyz[:, 1] - (points_coords[:, 1].to(points_xyz.dtype) * self.voxel_y + self.y_offset)
        f_center[:, 2] = points_xyz[:, 2] - (points_coords[:, 2].to(points_xyz.dtype) * self.voxel_z + self.z_offset)

        if self.use_absolute_xyz:
            features = [points[:, 1:], f_cluster, f_center]
        else:
            features = [points[:, 4:], f_cluster, f_center]

        if self.with_distance:
            points_dist = torch.norm(points[:, 1:4], 2, dim=1, keepdim=True)
            features.append(points_dist)
        features = torch.cat(features, dim=-1)

        for pfn in self.pfn_layers:
            features = pfn(features, unq_inv)

        # generate voxel coordinates
        voxel_coords = torch.stack((torch.div(unq_coords, self.scale_xyz, rounding_mode='trunc'),
                                    torch.div(unq_coords % self.scale_xyz, self.scale_yz, rounding_mode='trunc'),
                                    torch.div(unq_coords % self.scale_yz, self.scale_z, rounding_mode='trunc'),
                                    unq_coords % self.scale_z), dim=1)
        voxel_coords = voxel_coords[:, [0, 3, 2, 1]].int()

        batch_dict['pillar_features'] = batch_dict['voxel_features'] = features
        batch_dict['voxel_coords'] = voxel_coords

        return batch_dict
