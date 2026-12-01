"""
Scaling constants for the radar feature channels (SENSOR.FEATURE_NORM), from the TRAIN split only. CPU only.

What the first 3D conv sees is the per-voxel mean of each channel (DynamicMeanVFE averages the points in a voxel, no
weights). So every statistic here is over voxels, with the model config's range and voxel size:

  * Livox intensity: mean and std over voxels. This is the input the LiDAR-pretrained intensity weights were trained on.
  * each radar field (default power, doppler): mean and std over voxels.

Written to the JSON (read by DSERTSingleSensorDataset):

  power   -> target = Livox intensity mean / std, so power enters the intensity slot at the scale those weights expect
  doppler -> target = mean 0, std 1 (plain standardisation, as View-of-Delft's PP-Radar instructions do for radar)

The loader applies  v' = (v - mean) / std * target_std + target_mean  per point; the per-voxel mean of v' then has
exactly the target mean and std on these frames (an affine map commutes with the voxel mean).

    cd detection/tools
    python analysis/compute_channel_norm.py --data_root $HOME/data/dsert_roll \
        --out cfgs/det_dataset_cfgs/dsert_radar5_norm.json
"""
import argparse
import datetime
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from al3d_utils import common_utils  # noqa: E402
from al3d_utils.config_utils import cfg, cfg_from_list, cfg_from_yaml_file  # noqa: E402
from al3d_det.datasets import __all__ as dataset_classes  # noqa: E402


def voxel_means(pts, pc_range, voxel_size):
    """Per-voxel mean of every column after x, y, z, as DynamicMeanVFE computes it. (V, k)."""
    lo, hi = np.asarray(pc_range[:3]), np.asarray(pc_range[3:])
    pts = pts[np.all((pts[:, :3] >= lo) & (pts[:, :3] < hi), 1)]
    if len(pts) == 0:
        return np.zeros((0, pts.shape[1] - 3))
    idx = np.floor((pts[:, :3] - lo) / voxel_size).astype(np.int64)
    _, inv, cnt = np.unique(idx, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    sums = np.zeros((len(cnt), pts.shape[1] - 3))
    np.add.at(sums, inv, pts[:, 3:].astype(np.float64))
    return sums / cnt[:, None]


def describe(x):
    p = np.percentile(x, [1, 5, 50, 95, 99])
    return {'n_voxels': int(x.size), 'mean': float(x.mean()), 'std': float(x.std()), 'min': float(x.min()),
            'p1': float(p[0]), 'p5': float(p[1]), 'p50': float(p[2]), 'p95': float(p[3]), 'p99': float(p[4]),
            'max': float(x.max())}


def collect(sensor, feature, args, logger):
    """Per-voxel feature means over a fixed random sample of train frames. (V, k), plus the frame count."""
    cfg_from_yaml_file(args.cfg_file, cfg)
    sets = ['DATA_CONFIG.DATA_PATH', args.data_root, 'DATA_CONFIG.SENSOR.NAME', sensor,
            'DATA_CONFIG.SENSOR.FEATURE', feature, 'DATA_CONFIG.SENSOR.FEATURE_NORM', 'None']
    cfg_from_list(sets, cfg)
    voxel_size = np.asarray([p for p in cfg.DATA_CONFIG.DATA_PROCESSOR
                             if p.NAME.startswith('transform_points_to_voxels')][0].VOXEL_SIZE)
    ds = dataset_classes[cfg.DATA_CONFIG.DATASET](dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
                                                  root_path=None, training=True, logger=logger)
    assert not ds.feature_norm, 'statistics must come from unscaled values'
    rng = np.random.default_rng(args.seed)
    n = min(len(ds.infos), args.num_frames)
    idxs = sorted(rng.choice(len(ds.infos), size=n, replace=False).tolist())
    out = []
    for k, i in enumerate(idxs):
        _, pts_list, _ = ds.get_infos_and_points([i])
        out.append(voxel_means(pts_list[0][:-1], ds.point_cloud_range, voxel_size))   # [:-1] drops the sentinel
        if (k + 1) % 100 == 0:
            logger.info('%s: %d / %d frames' % (sensor, k + 1, n))
    return np.concatenate(out), n, ds.point_cloud_range.tolist(), voxel_size.tolist(), len(ds.infos)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--cfg_file', default='cfgs/det_model_cfgs/dsert/voxelnext.yaml',
                    help='model config whose range and voxel size the statistics use')
    ap.add_argument('--radar_fields', default='power+doppler')
    ap.add_argument('--matched_field', default='power', help='radar field mapped to the Livox intensity scale')
    ap.add_argument('--num_frames', type=int, default=1000, help='random train frames per sensor (fixed seed)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    logger = common_utils.create_logger()

    livox, n_l, pc_range, voxel_size, n_train = collect('livox', 'intensity', args, logger)
    radar, n_r, _, _, _ = collect('radar', args.radar_fields, args, logger)
    fields = args.radar_fields.split('+')
    assert args.matched_field in fields, '--matched_field must be one of %s' % fields

    intensity = describe(livox[:, 0])
    out = {'created': datetime.datetime.now().isoformat(timespec='seconds'),
           'split': 'train', 'train_frames_total': n_train, 'frames_sampled': {'livox': n_l, 'radar': n_r},
           'sample_seed': args.seed, 'cfg_file': args.cfg_file, 'point_cloud_range': pc_range,
           'voxel_size': voxel_size, 'statistic': 'over voxels of the per-voxel mean (what the first conv sees)',
           'formula': "v' = (v - mean) / std * target_std + target_mean",
           'livox_intensity': intensity, 'fields': {}}
    for j, f in enumerate(fields):
        d = describe(radar[:, j])
        if f == args.matched_field:
            d.update(target_mean=intensity['mean'], target_std=intensity['std'], target='livox intensity')
        else:
            d.update(target_mean=0.0, target_std=1.0, target='standardised')
        out['fields'][f] = d

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(out, fh, indent=2)

    def row(name, d):
        return ('  %-16s n=%-9d mean %9.4f  std %9.4f  | p1 %9.3f  p50 %9.3f  p99 %9.3f  max %9.3f'
                % (name, d['n_voxels'], d['mean'], d['std'], d['p1'], d['p50'], d['p99'], d['max']))
    print('\nper-voxel statistics, train split (%d Livox / %d radar frames of %d):' % (n_l, n_r, n_train))
    print(row('livox intensity', intensity))
    for f, d in out['fields'].items():
        print(row('radar ' + f, d) + '  -> target mean %.4f std %.4f (%s)' % (d['target_mean'], d['target_std'], d['target']))
    print('\nwritten: %s' % os.path.abspath(args.out))


if __name__ == '__main__':
    main()
