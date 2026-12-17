"""
HEDNet backbone (Zhang et al., "HEDNet: A Hierarchical Encoder-Decoder Network for 3D Object Detection in Point
Clouds", NeurIPS 2023), ported from the authors' code: github.com/zhanggang001/HEDNet, commit 8694e7f
(pcdet/models/backbones_3d/hednet.py and pcdet/models/model_utils/hednet_utils.py, Apache-2.0).

Sparse 3D stem + SED layers (sparse encoder-decoder) -> height compression (two strided convs along z, then the
z slices are stacked as channels) -> DED layers (dense 2D encoder-decoder). Writes spatial_features_2d (B, 128, H/8,
W/8) for a CenterHead, as in the authors' hednet_1f_*_waymo.yaml (MODEL.NAME CenterPoint, no MAP_TO_BEV and no
BACKBONE_2D: the backbone does both).

Only the dense model (class HEDNet) is ported; SparseHEDNet (SAFDNet's backbone) is not. Classes, parameter names and
computation are the authors'; the only change is the imports (spconv directly, as voxelnext_backbone.py does).
Kept as in the original on purpose:
- DEDLayer builds its first encoder stage with nn.ModuleList(nn.Sequential(...)), which unpacks the Sequential, so
  the first stage's blocks are separate entries of encoder (and of feats). The decoder still adds the right skip
  connections (feats[:-1][::-1] starts at the last-but-one level). Changing it would rename parameters.
- The voxel grid needs X/8 and Y/8 divisible by 4 (two stride-2 levels in each DED layer, whose decoder adds the
  upsampled map to the skip connection): hednet.yaml uses X [0, 76.8], Y [-76.8, 76.8] at 0.08 m -> 960 x 1920.
"""
from functools import partial

import torch.nn as nn
import spconv.pytorch as spconv


def replace_feature(out, new_features):
    return out.replace_feature(new_features)


norm_fn_1d = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
norm_fn_2d = partial(nn.BatchNorm2d, eps=1e-3, momentum=0.01)


# ---- hednet_utils.py ---------------------------------------------------------------------------------------------

def post_act_block_dense_2d(input_dim, output_dim, kernel_size, stride, padding, dilation=1, groups=1,
                            norm_fn=norm_fn_2d, conv_type='conv'):
    if conv_type == 'conv':
        conv = nn.Conv2d(input_dim, output_dim, kernel_size, stride, padding, dilation, groups=groups, bias=False)
    elif conv_type == 'deconv':
        conv = nn.ConvTranspose2d(input_dim, output_dim, stride, stride, groups=groups, bias=False)
    else:
        raise NotImplementedError
    return nn.Sequential(conv, norm_fn(output_dim), nn.ReLU())


def post_act_block_sparse_2d(input_dim, output_dim, kernel_size, stride=1, padding=0, norm_fn=norm_fn_1d,
                             conv_type='subm', indice_key=None):
    if conv_type == 'subm':
        conv = spconv.SubMConv2d(input_dim, output_dim, kernel_size, bias=False, indice_key=indice_key)
    elif conv_type == 'spconv':
        conv = spconv.SparseConv2d(input_dim, output_dim, kernel_size, stride=stride, padding=padding, bias=False,
                                   indice_key=indice_key)
    elif conv_type == 'inverseconv':
        conv = spconv.SparseInverseConv2d(input_dim, output_dim, kernel_size, indice_key=indice_key, bias=False)
    else:
        raise NotImplementedError
    return spconv.SparseSequential(conv, norm_fn(output_dim), nn.ReLU())


def post_act_block_sparse_3d(input_dim, output_dim, kernel_size, stride=1, padding=0, norm_fn=norm_fn_1d,
                             conv_type='subm', indice_key=None):
    if conv_type == 'subm':
        conv = spconv.SubMConv3d(input_dim, output_dim, kernel_size, bias=False, indice_key=indice_key)
    elif conv_type == 'spconv':
        conv = spconv.SparseConv3d(input_dim, output_dim, kernel_size, stride=stride, padding=padding, bias=False,
                                   indice_key=indice_key)
    elif conv_type == 'inverseconv':
        conv = spconv.SparseInverseConv3d(input_dim, output_dim, kernel_size, indice_key=indice_key, bias=False)
    else:
        raise NotImplementedError
    return spconv.SparseSequential(conv, norm_fn(output_dim), nn.ReLU())


class SparseBasicBlock2D(spconv.SparseModule):

    def __init__(self, dim, indice_key, norm_fn=norm_fn_1d, bias=True):
        super(SparseBasicBlock2D, self).__init__()
        self.conv1 = spconv.SubMConv2d(dim, dim, 3, 1, 1, bias=bias, indice_key=indice_key)
        self.bn1 = norm_fn(dim)
        self.conv2 = spconv.SubMConv2d(dim, dim, 3, 1, 1, bias=bias, indice_key=indice_key)
        self.bn2 = norm_fn(dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.conv1(x)
        out = out.replace_feature(self.bn1(out.features))
        out = out.replace_feature(self.relu(out.features))
        out = self.conv2(out)
        out = out.replace_feature(self.bn2(out.features))
        out = out.replace_feature(self.relu(out.features + x.features))
        return out


class SparseBasicBlock3D(spconv.SparseModule):

    def __init__(self, dim, indice_key, norm_fn=norm_fn_1d, bias=True):
        super(SparseBasicBlock3D, self).__init__()
        self.conv1 = spconv.SubMConv3d(dim, dim, 3, 1, 1, bias=bias, indice_key=indice_key)
        self.bn1 = norm_fn(dim)
        self.conv2 = spconv.SubMConv3d(dim, dim, 3, 1, 1, bias=bias, indice_key=indice_key)
        self.bn2 = norm_fn(dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.conv1(x)
        out = out.replace_feature(self.bn1(out.features))
        out = out.replace_feature(self.relu(out.features))
        out = self.conv2(out)
        out = out.replace_feature(self.bn2(out.features))
        out = out.replace_feature(self.relu(out.features + x.features))
        return out


class BasicBlock(nn.Module):

    def __init__(self, dim, groups=1, norm_fn=norm_fn_2d, downsample=False):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, 1 + int(downsample), 1, groups=groups, bias=False)
        self.bn1 = norm_fn(dim)
        self.conv2 = nn.Conv2d(dim, dim, 3, 1, 1, groups=groups, bias=False)
        self.bn2 = norm_fn(dim)
        self.relu = nn.ReLU()
        if downsample:
            self.downsample_layer = nn.Sequential(
                nn.Conv2d(dim, dim, 1, 2, 0, groups=groups, bias=False),
                norm_fn(dim),
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if hasattr(self, 'downsample_layer'):
            x = self.downsample_layer(x)
        out = self.relu(out + x)
        return out


# ---- hednet.py ---------------------------------------------------------------------------------------------------

class SEDLayer(spconv.SparseModule):

    def __init__(self, dim: int, down_kernel_size: list, down_stride: list, num_SBB: list, indice_key, xy_only=False):
        super().__init__()

        block = SparseBasicBlock2D if xy_only else SparseBasicBlock3D
        post_act_block = post_act_block_sparse_2d if xy_only else post_act_block_sparse_3d

        self.encoder = nn.ModuleList(
            [spconv.SparseSequential(
                *[block(dim, indice_key=f"{indice_key}_0") for _ in range(num_SBB[0])])]
        )

        num_levels = len(down_stride)
        for idx in range(1, num_levels):
            cur_layers = [
                post_act_block(
                    dim, dim, down_kernel_size[idx], down_stride[idx], down_kernel_size[idx] // 2,
                    conv_type='spconv', indice_key=f'spconv_{indice_key}_{idx}'),

                *[block(dim, indice_key=f"{indice_key}_{idx}") for _ in range(num_SBB[idx])]
            ]
            self.encoder.append(spconv.SparseSequential(*cur_layers))

        self.decoder = nn.ModuleList()
        self.decoder_norm = nn.ModuleList()
        for idx in range(num_levels - 1, 0, -1):
            self.decoder.append(
                post_act_block(
                    dim, dim, down_kernel_size[idx],
                    conv_type='inverseconv', indice_key=f'spconv_{indice_key}_{idx}'))
            self.decoder_norm.append(norm_fn_1d(dim))

    def forward(self, x):
        feats = []
        for conv in self.encoder:
            x = conv(x)
            feats.append(x)

        x = feats[-1]
        for deconv, norm, up_x in zip(self.decoder, self.decoder_norm, feats[:-1][::-1]):
            x = deconv(x)
            x = replace_feature(x, norm(x.features + up_x.features))
        return x


class DEDLayer(nn.Module):

    def __init__(self, dim: int, down_stride: list, num_SBB: list):
        super().__init__()

        self.encoder = nn.ModuleList(
            nn.Sequential(*[BasicBlock(dim) for _ in range(num_SBB[0])])
        )

        num_levels = len(down_stride)
        for idx in range(1, num_levels):
            cur_layers = [BasicBlock(dim, downsample=True)]
            cur_layers.extend([BasicBlock(dim) for _ in range(num_SBB[idx])])
            self.encoder.append(nn.Sequential(*cur_layers))

        self.decoder = nn.ModuleList()
        self.decoder_norm = nn.ModuleList()
        for idx in range(num_levels - 1, 0, -1):
            self.decoder.append(
                post_act_block_dense_2d(
                    dim, dim, down_stride[idx], down_stride[idx], 0, conv_type='deconv'))
            self.decoder_norm.append(norm_fn_2d(dim))

    def forward(self, x):
        feats = []
        for conv in self.encoder:
            x = conv(x)
            feats.append(x)

        for deconv, norm, up_x in zip(self.decoder, self.decoder_norm, feats[:-1][::-1]):
            x = norm(deconv(x) + up_x)
        return x


class HEDNet(nn.Module):

    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()

        self.sparse_shape = grid_size[::-1] + [1, 0, 0]

        sed_dim = model_cfg.SED_FEATURE_DIM
        sed_num_layers = model_cfg.SED_NUM_LAYERS
        sed_num_SBB = model_cfg.SED_NUM_SBB
        sed_down_kernel_size = model_cfg.SED_DOWN_KERNEL_SIZE
        sed_down_stride = model_cfg.SED_DOWN_STRIDE
        assert sed_down_stride[0] == 1
        assert len(sed_num_SBB) == len(sed_down_kernel_size) == len(sed_down_stride)

        ded_dim = model_cfg.DED_FEATURE_DIM
        ded_num_layers = model_cfg.DED_NUM_LAYERS
        ded_num_SBB = model_cfg.DED_NUM_SBB
        ded_down_stride = model_cfg.DED_DOWN_STRIDE
        assert ded_down_stride[0] == 1
        assert len(ded_num_SBB) == len(ded_down_stride)

        # Not in the original: fail at build time, with the reason, instead of a shape error in the first DED layer.
        bev = [int(grid_size[0]) // 8, int(grid_size[1]) // 8]
        total = 1
        for s in ded_down_stride:
            total *= s
        assert all(int(g) % 8 == 0 for g in grid_size[:2]) and all(b % total == 0 for b in bev), \
            'HEDNet needs X and Y voxel counts divisible by %d (8 x DED strides); grid is %s' % (8 * total, grid_size)

        post_act_block = post_act_block_sparse_3d
        self.stem = spconv.SparseSequential(
            post_act_block(input_channels, 16, 3, 1, 1, indice_key='subm1', conv_type='subm'),

            SparseBasicBlock3D(16, indice_key='stem'),
            SparseBasicBlock3D(16, indice_key='stem'),
            post_act_block(16, 32, 3, 2, 1, indice_key='spconv1', conv_type='spconv'),

            SEDLayer(32, sed_down_kernel_size, sed_down_stride, sed_num_SBB, indice_key='sedlayer2'),
            post_act_block(32, 64, 3, 2, 1, indice_key='spconv2', conv_type='spconv'),

            SEDLayer(64, sed_down_kernel_size, sed_down_stride, sed_num_SBB, indice_key='sedlayer3'),
            post_act_block(64, sed_dim, 3, (1, 2, 2), 1, indice_key='spconv3', conv_type='spconv'),
        )

        self.sed_layers = nn.ModuleList()
        for idx in range(sed_num_layers):
            layer = SEDLayer(
                sed_dim, sed_down_kernel_size, sed_down_stride, sed_num_SBB,
                indice_key=f'sedlayer{idx+4}', xy_only=kwargs.get('xy_only', False))
            self.sed_layers.append(layer)

        self.transition = spconv.SparseSequential(
            post_act_block(sed_dim, sed_dim, (3, 1, 1), (2, 1, 1), 0, indice_key='spconv4', conv_type='spconv'),
            post_act_block(sed_dim, sed_dim, (3, 1, 1), (2, 1, 1), 0, indice_key='spconv5', conv_type='spconv'),
        )

        self.ded_layers = nn.ModuleList()
        for idx in range(ded_num_layers):
            self.ded_layers.append(DEDLayer(ded_dim, ded_down_stride, ded_num_SBB))

        self.num_point_features = ded_dim
        self.init_weights()

    def init_weights(self):
        for _, m in self.named_modules():
            if isinstance(m, (nn.Conv2d, spconv.SubMConv3d, spconv.SubMConv2d)):
                nn.init.kaiming_normal_(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
                nn.init.constant_(m.weight, 1)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def to_bev(self, x):
        x = self.transition(x).dense()
        N, C, D, H, W = x.shape
        x = x.view(N, C * D, H, W)
        return x

    def forward(self, batch_dict):
        voxel_features = batch_dict['voxel_features']
        voxel_coords = batch_dict['voxel_coords']
        batch_size = batch_dict['batch_size']

        x = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )

        x = self.stem(x)
        for layer in self.sed_layers:
            x = layer(x)

        x = self.to_bev(x)
        for layer in self.ded_layers:
            x = layer(x)

        batch_dict.update({'spatial_features_2d': x})
        return batch_dict
