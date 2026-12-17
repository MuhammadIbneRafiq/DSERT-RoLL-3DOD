"""
Check that this repo's HEDNet port computes exactly what the authors' HEDNet code computes.

Builds the authors' DynamicVoxelVFE + HEDNet backbone + CenterHead (github.com/zhanggang001/HEDNet, an OpenPCDet fork)
and ours from hednet.yaml, copies our weights into theirs (strict: every parameter and buffer name and shape must
match), feeds both the same random points and GT boxes, and compares, in train mode, VFE output, backbone output (the
BEV map), head outputs, training targets and every loss term, and in eval mode, the decoded boxes, scores and labels
after NMS.

Our head gets the GT boxes with DSERT-RoLL's two extra (zero) velocity columns, the authors' head without them, so the
check also covers that our head drops them.

Needs a GPU and this repo's environment. The authors' package is not installed: --ref_root points at a HEDNet source
checkout, and only the files used here and what they import are loaded from it (plus its iou3d_nms CUDA op, built in
place). check_hednet.sbatch does the checkout, the build and this run:

    sbatch detection/tools/scripts/snellius/check_hednet.sbatch

By hand:
    cd detection/tools
    python check_hednet_vs_upstream.py --ref_root $HOME/.cache/hednet_ref   # exits 1 on any mismatch
"""
import argparse
import copy
import importlib
import os
import sys
import types

import numpy as np
import torch

from check_voxelnext_vs_openpcdet import load_cfg, compare, score_ties, boxes_in_both


def import_reference(ref_root):
    """
    The authors' VFE, backbone and head, loaded from the source tree without running pcdet's package __init__ files
    (those import every model and need all compiled ops). Packages on the import path are empty stand-ins pointing at
    the real folders; roiaware_pool3d (imported, never called here) is an empty stand-in. pcdet/ops/iou3d_nms/
    iou3d_nms_cuda*.so must have been built in place.
    """
    pkg = os.path.join(os.path.abspath(ref_root), 'pcdet')
    assert os.path.isdir(pkg), 'no pcdet/ folder in %s' % ref_root

    def stub(name, *rel):
        m = types.ModuleType(name)
        m.__path__ = [os.path.join(pkg, *rel)]
        sys.modules[name] = m
        parent, _, child = name.rpartition('.')
        if parent:
            setattr(sys.modules[parent], child, m)
        return m

    stub('pcdet')
    stub('pcdet.utils', 'utils')
    stub('pcdet.models', 'models')
    stub('pcdet.models.model_utils', 'models', 'model_utils')
    stub('pcdet.models.backbones_3d', 'models', 'backbones_3d')
    stub('pcdet.models.backbones_3d.vfe', 'models', 'backbones_3d', 'vfe')
    stub('pcdet.models.dense_heads', 'models', 'dense_heads')
    stub('pcdet.ops', 'ops')
    stub('pcdet.ops.iou3d_nms', 'ops', 'iou3d_nms')
    stub('pcdet.ops.roiaware_pool3d', 'ops', 'roiaware_pool3d')
    sys.modules['pcdet.ops.roiaware_pool3d.roiaware_pool3d_utils'] = types.ModuleType('roiaware_pool3d_utils')
    try:
        import SharedArray  # noqa: F401  (pcdet.utils.common_utils imports it; never used here)
    except ImportError:
        sys.modules['SharedArray'] = types.ModuleType('SharedArray')

    # The authors' spconv_utils sets spconv.constants.SPCONV_USE_DIRECT_TABLE = False for the whole process. This
    # repo never sets it, so training runs with spconv's default: put the default back, and both models run with it.
    import spconv
    default_table = getattr(spconv.constants, 'SPCONV_USE_DIRECT_TABLE', None)
    vfe = importlib.import_module('pcdet.models.backbones_3d.vfe.dynamic_voxel_vfe')
    bb = importlib.import_module('pcdet.models.backbones_3d.hednet')
    hd = importlib.import_module('pcdet.models.dense_heads.center_head')
    if default_table is not None:
        spconv.constants.SPCONV_USE_DIRECT_TABLE = default_table
    print('reference: HEDNet source at', ref_root, '| spconv direct table:', default_table)
    return vfe.DynamicVoxelVFE, bb.HEDNet, hd.CenterHead


def random_points(pc_range, batch_size, n_bg, n_gt, n_cls, gen, n_feat=4):
    """Background points in range plus dense point clusters inside the GT boxes (8 columns: box, class)."""
    lo = torch.tensor(pc_range[:3], dtype=torch.float32)
    hi = torch.tensor(pc_range[3:6], dtype=torch.float32)
    pts, gt = [], torch.zeros(batch_size, n_gt, 8)
    for b in range(batch_size):
        n = n_gt - b * 2  # frames with different box counts, so zero padding is exercised
        xyz = torch.stack([5 + 60 * torch.rand(n, generator=gen), -30 + 60 * torch.rand(n, generator=gen),
                           -1.0 + torch.rand(n, generator=gen)], 1)
        dims = torch.tensor([4.5, 1.9, 1.6]) * (0.6 + 0.8 * torch.rand(n, 3, generator=gen))
        rot = (torch.rand(n, 1, generator=gen) - 0.5) * 2 * np.pi
        cls = torch.randint(1, n_cls + 1, (n, 1), generator=gen).float()
        gt[b, :n] = torch.cat([xyz, dims, rot, cls], 1)
        cloud = [lo + (hi - lo) * torch.rand(n_bg, 3, generator=gen)]
        for k in range(n):
            local = (torch.rand(300, 3, generator=gen) - 0.5) * dims[k]
            c, s = torch.cos(rot[k, 0]), torch.sin(rot[k, 0])
            cloud.append(torch.stack([local[:, 0] * c - local[:, 1] * s + xyz[k, 0],
                                      local[:, 0] * s + local[:, 1] * c + xyz[k, 1], local[:, 2] + xyz[k, 2]], 1))
        cloud = torch.cat(cloud)
        feat = 8 * torch.rand(cloud.shape[0], n_feat - 3, generator=gen)
        pts.append(torch.cat([torch.full((cloud.shape[0], 1), float(b)), cloud, feat], 1))
    return torch.cat(pts), gt


@torch.no_grad()
def calibrate_bn(modules, run):
    """Set every BatchNorm's running mean/var to the statistics of one batch (train-mode pass, cumulative average)."""
    bns = [m for mod in modules for m in mod.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    for mod in modules:
        mod.train()
    run()
    for m, mom in zip(bns, momenta):
        m.momentum = mom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='cfgs/det_model_cfgs/dsert/hednet.yaml')
    ap.add_argument('--trials', type=int, default=2)
    ap.add_argument('--points', type=int, default=20000, help='random background points per frame')
    ap.add_argument('--gt', type=int, default=12, help='GT boxes in the first frame')
    ap.add_argument('--ref_root', required=True, help='HEDNet source checkout (github.com/zhanggang001/HEDNet)')
    args = ap.parse_args()

    RefVFE, RefBackbone, RefHead = import_reference(args.ref_root)
    from al3d_det.models.modules.backbone_3d.dynamic_voxel_vfe import DynamicVoxelVFE as OurVFE
    from al3d_det.models.modules.backbone_3d.hednet_backbone import HEDNet as OurBackbone
    from al3d_det.models.modules.dense_heads.hednet_center_head import HEDNetCenterHead as OurHead

    cfg, pc_range, voxel_size, grid_size = load_cfg(args.cfg)
    class_names = cfg.CLASS_NAMES
    n_feat = len(cfg.DATA_CONFIG.POINT_FEATURE_ENCODING.used_feature_list)
    print('grid', grid_size.tolist(), 'range', pc_range.tolist(), 'voxel', voxel_size.tolist())
    geo = dict(voxel_size=voxel_size, grid_size=grid_size, point_cloud_range=pc_range)

    torch.manual_seed(0)
    ours = [OurVFE(copy.deepcopy(cfg.MODEL.VFE), num_point_features=n_feat, **geo).cuda()]
    refs = [RefVFE(copy.deepcopy(cfg.MODEL.VFE), num_point_features=n_feat, **geo).cuda()]
    c_vfe = ours[0].get_output_feature_dim()
    ours.append(OurBackbone(copy.deepcopy(cfg.MODEL.BACKBONE_3D), input_channels=c_vfe, grid_size=grid_size).cuda())
    refs.append(RefBackbone(copy.deepcopy(cfg.MODEL.BACKBONE_3D), input_channels=c_vfe, grid_size=grid_size).cuda())
    head_kw = dict(input_channels=ours[1].num_point_features, num_class=len(class_names), class_names=class_names,
                   grid_size=grid_size, point_cloud_range=pc_range, voxel_size=voxel_size,
                   predict_boxes_when_training=False)
    ours.append(OurHead(copy.deepcopy(cfg.MODEL.DENSE_HEAD), **head_kw).cuda())
    refs.append(RefHead(copy.deepcopy(cfg.MODEL.DENSE_HEAD), **head_kw).cuda())

    def sync():
        # strict=True: fails loudly if any parameter or buffer name/shape differs from the authors'
        for o, r in zip(ours, refs):
            r.load_state_dict(o.state_dict(), strict=True)
    sync()
    print('weights: %d VFE + %d backbone + %d head tensors, names and shapes identical to the authors\''
          % tuple(len(o.state_dict()) for o in ours))

    failures = []
    gen = torch.Generator().manual_seed(1)
    for trial in range(args.trials):
        points, gt8 = random_points(pc_range, 2, args.points, args.gt, len(class_names), gen, n_feat)
        # DSERT-RoLL layout for our head: 7 box values, 2 zero velocity columns, class; the authors' head without them
        gt_ours = torch.cat([gt8[..., :7], torch.zeros_like(gt8[..., :2]), gt8[..., 7:]], -1)

        def run(models, gt, train):
            bd = {'batch_size': 2, 'points': points.cuda().clone(), 'gt_boxes': gt.cuda().clone()}
            with torch.set_grad_enabled(train):
                bd = models[0](bd)
                vfe_out = (bd['voxel_coords'].clone(), bd['voxel_features'].clone())
                bd = models[1](bd)
                bd = models[2](bd)
                loss = models[2].get_loss() if train else None
            return bd, vfe_out, models[2].forward_ret_dict, loss

        for mode in ('train', 'eval'):
            print('trial %d, %s mode' % (trial, mode))
            if mode == 'eval':
                # An untrained IoU branch gives values outside [-1, 1]; both heads clamp (iou + 1) / 2 to [0, 1], so
                # many scores become exactly 0 and NMS order among them is undefined. Fix the IoU output at 0.5 in
                # our head (copied into the authors' by sync below), as the VoxelNeXt check does.
                for sep_head in ours[2].heads_list:
                    with torch.no_grad():
                        sep_head.iou[-1].weight.zero_()
                        sep_head.iou[-1].bias.fill_(0.5)
                # Untrained BatchNorm statistics (mean 0, var 1) leave eval activations unnormalised, the heat-map
                # saturates and NMS faces exact score ties whose order GPU sorting leaves undefined. Give the BN layers
                # this batch's statistics, then copy all weights and statistics into the authors' model.
                calibrate_bn(ours, lambda: run(ours, gt_ours, True))
                sync()
            for m in ours + refs:
                m.train(mode == 'train')
            bo, vo, fo, lo = run(ours, gt_ours, mode == 'train')
            br, vr, fr, lr = run(refs, gt8, mode == 'train')

            compare('VFE voxel coords', vo[0], vr[0], failures, atol=0, rtol=0)
            compare('VFE voxel features', vo[1], vr[1], failures)
            compare('backbone BEV map', bo['spatial_features_2d'], br['spatial_features_2d'], failures)
            for h in range(len(fo['pred_dicts'])):
                for k in fo['pred_dicts'][h]:
                    compare('head %d %s' % (h, k), fo['pred_dicts'][h][k], fr['pred_dicts'][h][k], failures)
            if mode == 'train':
                for h in range(len(fo['pred_dicts'])):
                    for k in ('heatmaps', 'target_boxes', 'inds', 'masks', 'target_boxes_src'):
                        compare('target %d %s' % (h, k), fo['target_dicts'][k][h], fr['target_dicts'][k][h], failures)
                compare('loss total', lo[0], lr[0], failures)
                for k in sorted(lr[1]):
                    compare('loss %s' % k, torch.tensor(lo[1].get(k, float('nan'))), torch.tensor(lr[1][k]), failures)
            else:
                # Strict test of decoding + NMS: the authors' head on exactly our backbone output.
                same_input = {'batch_size': 2, 'spatial_features_2d': bo['spatial_features_2d'].clone()}
                with torch.no_grad():
                    br_same = refs[2](same_input)
                for b in range(2):
                    po, pr = bo['final_box_dicts'][b], br_same['final_box_dicts'][b]
                    print('  frame %d, same head input: %d vs %d boxes, %d exact score ties'
                          % (b, len(po['pred_boxes']), len(pr['pred_boxes']), score_ties(po)))
                    compare('frame %d pred_scores (sorted)' % b, po['pred_scores'].sort()[0],
                            pr['pred_scores'].sort()[0], failures)
                    nc = len(class_names) + 1
                    compare('frame %d label counts' % b, torch.bincount(po['pred_labels'].long(), minlength=nc),
                            torch.bincount(pr['pred_labels'].long(), minlength=nc), failures, atol=0, rtol=0)
                    for name, (p1, p2) in (('ours in authors\'', (po, pr)), ('authors\' in ours', (pr, po))):
                        found, n = boxes_in_both(p1, p2, tol=1e-4)
                        ok = found == n and len(p1['pred_boxes']) == len(p2['pred_boxes'])
                        print('  %s frame %d boxes %-21s %d of %d' % ('ok  ' if ok else 'FAIL', b, name, found, n))
                        if not ok:
                            failures.append('frame %d boxes %s: %d of %d' % (b, name, found, n))
                for b in range(2):
                    same, n = boxes_in_both(bo['final_box_dicts'][b], br['final_box_dicts'][b])
                    print('  info frame %d, whole model: %d of %d boxes also in the authors\' output '
                          '(float rounding can reorder near-tied boxes before NMS)' % (b, same, n))

    print()
    if failures:
        print('MISMATCH in %d comparisons:' % len(failures))
        for f in failures:
            print('  ' + f)
        sys.exit(1)
    print('OK: the port matches the authors\' HEDNet (VFE, backbone, head outputs, targets, losses, decoded boxes).')


if __name__ == '__main__':
    main()
