"""
Add an ego-motion compensated Doppler field to every DSERT-RoLL radar frame, in a new data root.

DSERT-RoLL radar files hold x, y, z, power, doppler, where doppler is the RELATIVE radial velocity (m/s, negative =
coming closer). View-of-Delft ships, next to it, v_r_compensated: "the absolute (i.e. ego motion compensated) radial
velocity of the point" (VoD docs/SENSORS_AND_DATA.md); nuScenes ships vx_comp, vy_comp, "the velocities in m/s
compensated by the ego motion" (nuscenes-devkit utils/data_classes.py, RadarPointCloud). Neither devkit publishes how
they were computed. This script uses the definition: the radar measures v_r = (v_point - v_radar) . r_hat, so

    doppler_comp = doppler + v_radar . r_hat

r_hat = unit vector from the radar to the point (the radar's own frame), v_radar = the radar's velocity over the ground.
Standing objects come out ~0.

Where v_radar comes from (--ego):
  doppler (default): fitted per frame from the radar's own Doppler, the instantaneous radar ego-motion estimate
      (Kellner et al., "Instantaneous ego-motion estimation using Doppler radar", ITSC 2013,
      doi:10.1109/ITSC.2013.6728341; open-source version: REVE, github.com/christopherdoer/reve,
      radar_ego_velocity_estimator.cpp, which fits doppler against r_hat by least squares with RANSAC inliers, then
      refits on the inliers): least squares of doppler = -v_radar . r_hat over the points that fit it
      (the static scene), re-fitted 4 times with a shrinking inlier band (1.0, 0.5, 0.3, 0.3 m/s). v is fitted in the
      Livox x-y plane (2 unknowns: the car drives in that plane; the radar is tilted, so its own z is not flat). The fit
      starts from the pose velocity, so it locks onto the static scene and not onto traffic. If fewer than
      MIN_INLIERS points fit, or it differs from the poses by more than MAX_POSE_DIFF, the frame uses the poses.
  pose: from the per-frame poses in label.pkl (central difference of the frames before and after; first / last frame
      of a drive: one-sided), plus turn rate x the radar's position on the car. Checked on the sample drives: the pose
      steps jitter by 2-4 cm (+-0.4 m/s) and in one drive read ~0.4 m/s below the Doppler, so only ~20-65% of the
      points come out within 0.2 m/s of standing (the doppler fit: ~93%).

Output: OUT_ROOT/ImageSets (copied), OUT_ROOT/processed_data/<Weather>/<drive>/label.pkl (copied) and
.../RADAR_Tilted/<frame>.npy with the fields x, y, z, power, doppler (unchanged, bit-identical) + doppler_comp.
Train on it with DATA_ROOT=OUT_ROOT and INPUT_FEATURE=doppler_comp (train_single_sensor.sbatch); nothing else changes.
The source data is only read.

    python make_radar_doppler_comp.py --src SRC_ROOT --out OUT_ROOT                 # every drive
    python make_radar_doppler_comp.py --src SRC_ROOT --out OUT_ROOT --smallest     # only the smallest drive (a test)
    python make_radar_doppler_comp.py --src SRC_ROOT --out OUT_ROOT --drive 2025_04_15_07_10_51 --show 10
"""
import argparse
import glob
import os
import pickle
import shutil
import sys

import numpy as np
from scipy.spatial.transform import Rotation

RADAR_DIR = 'RADAR_Tilted'
STILL = 0.2              # m/s, for the printed check only
INLIER_BANDS = [1.0, 0.5, 0.3, 0.3]   # m/s, the doppler fit's inlier band per round
MIN_INLIERS = 20         # fewer static points than this: the frame uses the poses
MAX_POSE_DIFF = 1.5      # m/s: a doppler fit further than this from the poses is not trusted (the poses are used)
WARN_STILL = 80.0        # summary: flag a drive whose points are less than this % within STILL of standing
WARN_POSES = 0.10        # summary: flag a drive with more than this share of its frames on the pose fallback


def inverse_T(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def radar_to_livox(cal):
    """4x4 radar -> Livox, built the same way as DSERTSingleSensorDataset.sensor_to_livox (calibration[A][B] = A -> B)."""
    src, lv = cal.get('Radar', {}), cal.get('Livox', {})
    if 'Livox' in src:
        return np.asarray(src['Livox'], float)
    if 'Radar' in lv:
        return inverse_T(np.asarray(lv['Radar'], float))
    common = [k for k in src if k in lv]
    via = 'Thermal_L' if 'Thermal_L' in common else common[0]
    return inverse_T(np.asarray(lv[via], float)) @ np.asarray(src[via], float)


def body_to_radar(cal, body):
    """4x4 transform from the poses' body frame to the radar frame. body = 'Livox', or 'IMU' (IMU -> RGB_L -> Livox)."""
    livox_to_radar = inverse_T(radar_to_livox(cal))
    if body == 'Livox':
        return livox_to_radar
    return livox_to_radar @ inverse_T(np.asarray(cal['Livox']['RGB_L'], float)) @ np.asarray(cal['IMU']['RGB_L'], float)


def ego_motion(infos):
    """Per frame (label.pkl order): velocity v (3,) m/s and turn rate w (3,) rad/s in the poses' body frame.
    A pose is body -> world (the drive's first frame is the identity)."""
    T = np.array([np.asarray(i['pose'], float) for i in infos])
    t = np.array([i['time_stamp'] for i in infos], float) / 1e9
    v, w = np.full((len(T), 3), np.nan), np.full((len(T), 3), np.nan)
    for k in range(len(T)):
        a, b = max(k - 1, 0), min(k + 1, len(T) - 1)
        if a < b:
            v[k] = T[k][:3, :3].T @ (T[b][:3, 3] - T[a][:3, 3]) / (t[b] - t[a])
            w[k] = Rotation.from_matrix(T[a][:3, :3].T @ T[b][:3, :3]).as_rotvec() / (t[b] - t[a])
    return v, w


def radar_velocity(v, w, cal, body):
    """The radar's own velocity over the ground, in radar axes: v + w x (radar position in the body frame)."""
    B2R = body_to_radar(cal, body)
    return B2R[:3, :3] @ (v + np.cross(w, inverse_T(B2R)[:3, 3]))


def doppler_comp(xyz, doppler, v_radar):
    r_hat = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    return doppler + r_hat @ v_radar


def doppler_ego(xyz, doppler, livox_to_radar_rot, v_start):
    """The radar's velocity (radar axes) fitted from its own Doppler: least squares of doppler = -v . r_hat over the
    inliers, v = livox_to_radar_rot[:, :2] @ (vx, vy) (motion in the Livox x-y plane). Returns v, number of inliers."""
    r_hat = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    A = -r_hat @ livox_to_radar_rot[:, :2]                     # doppler = A @ (vx, vy) for a static point
    v, n = v_start, 0
    for band in INLIER_BANDS:
        inl = np.abs(doppler + r_hat @ v) < band
        n = int(inl.sum())
        if n < MIN_INLIERS:
            return v, n
        v = livox_to_radar_rot[:, :2] @ np.linalg.lstsq(A[inl], doppler[inl], rcond=None)[0]
    return v, int((np.abs(doppler + r_hat @ v) < INLIER_BANDS[-1]).sum())


def add_field(raw, comp):
    """The original structured array with doppler_comp appended (float32). The original fields are copied unchanged."""
    dt = np.dtype(raw.dtype.descr + [('doppler_comp', '<f4')])
    out = np.zeros(raw.shape, dt)
    for n in raw.dtype.names:
        out[n] = raw[n]
    out['doppler_comp'] = comp
    return out


def process_drive(src_root, out_root, rel, body, ego, show):
    """rel = '<Weather>/<drive>'. Writes the drive's radar files with doppler_comp; returns per-frame check rows."""
    z = pickle.load(open(os.path.join(src_root, 'processed_data', rel, 'label.pkl'), 'rb'))
    cal = z['meta']['calibration']
    L2R = inverse_T(radar_to_livox(cal))[:3, :3]                 # Livox axes -> radar axes
    v, w = ego_motion(z['info'])
    out_dir = os.path.join(out_root, 'processed_data', rel)
    os.makedirs(os.path.join(out_dir, RADAR_DIR), exist_ok=True)
    shutil.copy2(os.path.join(src_root, 'processed_data', rel, 'label.pkl'), os.path.join(out_dir, 'label.pkl'))
    rows = []
    for r, info in enumerate(z['info']):
        src = os.path.join(src_root, 'processed_data', info['sensor']['radar_path'])
        dst = os.path.join(out_root, 'processed_data', info['sensor']['radar_path'])
        raw = np.load(src)
        if raw.size == 0 or raw.dtype.names is None:
            # an empty frame (sometimes saved without field names): keep it empty, with the new fields
            empty = np.zeros(0, [(n, '<f4') for n in ['x', 'y', 'z', 'power', 'doppler', 'doppler_comp']])
            np.save(dst, raw if raw.size else empty)
            rows.append(dict(frame=r, points=0))
            continue
        raw = raw.reshape(-1)
        xyz = np.stack([raw['x'], raw['y'], raw['z']], -1).astype(float)
        dop = raw['doppler'].astype(float)
        ok = np.linalg.norm(xyz, axis=1) > 0                       # (0,0,0) has no direction: comp = raw doppler
        v_pose = radar_velocity(v[r], w[r], cal, body)
        if not np.isfinite(v_pose).all():                          # a one-frame drive: no pose velocity
            v_pose = np.zeros(3)
        v_dop, n_inl = doppler_ego(xyz[ok], dop[ok], L2R, v_pose)
        trusted = n_inl >= MIN_INLIERS and np.linalg.norm(v_dop - v_pose) <= MAX_POSE_DIFF
        source = 'doppler' if ego == 'doppler' and trusted else 'pose'
        v_rad = v_dop if source == 'doppler' else v_pose
        comp = dop.copy()
        comp[ok] = doppler_comp(xyz[ok], dop[ok], v_rad)
        np.save(dst, add_field(raw, comp.astype(np.float32)))

        back = np.load(dst)                                         # read back: original fields bit-identical
        assert all(np.array_equal(back[n], raw[n], equal_nan=True) for n in raw.dtype.names), dst
        assert np.array_equal(back['doppler_comp'], comp.astype(np.float32)), dst
        still = lambda vv, d=dop: 100 * np.mean(np.abs(doppler_comp(xyz[ok], d[ok], vv)) < STILL)
        rows.append(dict(frame=r, points=len(raw), source=source, inliers=n_inl,
                         speed_pose=np.linalg.norm(v_pose), speed_doppler=np.linalg.norm(v_dop),
                         turn=np.degrees(np.linalg.norm(w[r])) if np.isfinite(w[r]).all() else 0.0,
                         still_raw=100 * np.mean(np.abs(dop) < STILL), still_pose=still(v_pose),
                         still_doppler=still(v_dop), still=100 * np.mean(np.abs(comp) < STILL),
                         still_flipped=still(v_rad, -dop)))         # wrong Doppler sign: should look much worse

        if r == show:
            i = int(np.flatnonzero(ok)[0])
            rng = np.linalg.norm(xyz[i])
            print('\n  worked example, %s frame %d (%s), point %d:' % (rel, r, os.path.basename(src), i))
            print('    point (radar frame: x right, y forward, z up) = %s, doppler = %.4f m/s'
                  % (np.round(xyz[i], 4), dop[i]))
            print('    poses (frames %d, %d): v_radar = %s, |v| = %.3f m/s'
                  % (max(r - 1, 0), min(r + 1, len(z['info']) - 1), np.round(v_pose, 4), np.linalg.norm(v_pose)))
            print('    Doppler fit (%d inliers): v_radar = %s, |v| = %.3f m/s  -> used: %s'
                  % (n_inl, np.round(v_dop, 4), np.linalg.norm(v_dop), source))
            print('    range = %.4f m, r_hat = %s, v_radar . r_hat = %.4f' % (rng, np.round(xyz[i] / rng, 4),
                                                                        v_rad @ (xyz[i] / rng)))
            print('    doppler_comp = %.4f + %.4f = %.4f m/s (written: %.4f)'
                  % (dop[i], v_rad @ (xyz[i] / rng), dop[i] + v_rad @ (xyz[i] / rng), back['doppler_comp'][i]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True, help='DSERT-RoLL root (holds processed_data/ and, if present, ImageSets/)')
    ap.add_argument('--out', required=True, help='new root to write (must not be --src)')
    ap.add_argument('--drive', nargs='*', default=None, help='only these drive folder names')
    ap.add_argument('--smallest', action='store_true', help='only the drive with the fewest radar frames')
    ap.add_argument('--ego', default='doppler', choices=['doppler', 'pose'], help='where v_radar comes from (see top)')
    ap.add_argument('--pose-frame', default='Livox', choices=['Livox', 'IMU'],
                    help="frame label.pkl's poses are in (not documented; Livox fit better on the sample drives)")
    ap.add_argument('--show', type=int, default=10, help='print a worked example for this frame of each drive (-1: none)')
    args = ap.parse_args()
    src, out = os.path.abspath(args.src), os.path.abspath(args.out)
    assert src != out, '--out must be a new folder, not the source data'

    drives = sorted(os.path.relpath(os.path.dirname(p), os.path.join(src, 'processed_data')).replace('\\', '/')
                    for p in glob.glob(os.path.join(src, 'processed_data', '*', '*', 'label.pkl')))
    if args.drive:
        drives = [d for d in drives if d.split('/')[-1] in args.drive]
    if args.smallest:
        drives = [min(drives, key=lambda d: len(os.listdir(os.path.join(src, 'processed_data', d, RADAR_DIR))))]
    assert drives, 'no drives found under %s/processed_data/<Weather>/<drive>/label.pkl' % src
    if os.path.isdir(os.path.join(src, 'ImageSets')):
        shutil.copytree(os.path.join(src, 'ImageSets'), os.path.join(out, 'ImageSets'), dirs_exist_ok=True)

    print('%d drive(s), ego velocity from %s (poses as %s poses), writing to %s'
          % (len(drives), args.ego, args.pose_frame, out))
    allrows, drive_stats = [], {}
    for n, rel in enumerate(drives):
        rows = process_drive(src, out, rel, args.pose_frame, args.ego, args.show)
        allrows += rows
        full = [r for r in rows if r['points']]
        m = lambda key: np.mean([r[key] for r in full]) if full else np.nan
        drive_stats[rel] = dict(frames=len(rows), frames_with_points=len(full), still=m('still'),
                                on_poses=sum(r['source'] == 'pose' for r in full))
        print('[%d/%d] %s: %d frames (%d empty, %d on poses), speed median %.2f m/s | points within %.1f m/s of '
              'standing: raw %.1f%%, poses %.1f%%, Doppler fit %.1f%%, written %.1f%% (sign flipped %.1f%%)'
              % (n + 1, len(drives), rel, len(rows), len(rows) - len(full), sum(r['source'] == 'pose' for r in full),
                 np.median([r['speed_doppler'] for r in full]) if full else np.nan, STILL,
                 m('still_raw'), m('still_pose'), m('still_doppler'), m('still'), m('still_flipped')))
    if len(drives) == 1:
        print('\n  frame  points  used     inliers  |v| poses  |v| Doppler  still%% raw  poses  Doppler  written  flipped')
        for r in allrows:
            if r['points']:
                print('  %5d  %6d  %-7s  %7d  %9.2f  %11.2f  %10.1f  %5.1f  %7.1f  %7.1f  %7.1f'
                      % (r['frame'], r['points'], r['source'], r['inliers'], r['speed_pose'], r['speed_doppler'],
                         r['still_raw'], r['still_pose'], r['still_doppler'], r['still'], r['still_flipped']))
    print('\ndone: %d frames written under %s/processed_data' % (len(allrows), out))
    sys.exit(summary(src, out, drive_stats))


def summary(src, out, drive_stats):
    """Whole-run check. Hard failures (exit 1): a frame listed in label.pkl without a written radar file, or a written
    file without doppler_comp. Warnings (exit 0, listed): drives where the compensation looks weak."""
    missing, bad = [], []
    for rel in drive_stats:
        z = pickle.load(open(os.path.join(out, 'processed_data', rel, 'label.pkl'), 'rb'))
        for info in z['info']:
            p = os.path.join(out, 'processed_data', info['sensor']['radar_path'])
            if not os.path.exists(p):
                missing.append(p)
                continue
            a = np.load(p, mmap_mode='r')
            if a.size and (a.dtype.names is None or 'doppler_comp' not in a.dtype.names):
                bad.append(p)
    warn = {rel: s for rel, s in drive_stats.items()
            if s['frames_with_points'] and (s['still'] < WARN_STILL or s['on_poses'] > WARN_POSES * s['frames_with_points'])}
    n_frames = sum(s['frames'] for s in drive_stats.values())
    n_pose = sum(s['on_poses'] for s in drive_stats.values())
    stills = np.array([s['still'] for s in drive_stats.values() if s['frames_with_points']])
    print('\n==================== SUMMARY ====================')
    print('drives: %d, frames: %d (%d empty), frames on the pose fallback: %d (%.2f%%)'
          % (len(drive_stats), n_frames, sum(s['frames'] - s['frames_with_points'] for s in drive_stats.values()),
             n_pose, 100 * n_pose / max(n_frames, 1)))
    if len(stills):
        print('points within %.1f m/s of standing after compensation, per drive: median %.1f%%, worst %.1f%%, best %.1f%%'
              % (STILL, np.median(stills), stills.min(), stills.max()))
    print('frames in label.pkl without a written radar file: %d; written files without doppler_comp: %d'
          % (len(missing), len(bad)))
    for p in (missing + bad)[:20]:
        print('   ', p)
    if warn:
        print('WARNING: %d drive(s) to look at (still < %.0f%% or > %.0f%% of frames on the poses; a long stop in traffic '
              'or a scene full of moving cars can cause this):' % (len(warn), WARN_STILL, 100 * WARN_POSES))
        for rel, s in sorted(warn.items(), key=lambda kv: kv[1]['still']):
            print('    %-45s still %.1f%%, %d / %d frames on the poses'
                  % (rel, s['still'], s['on_poses'], s['frames_with_points']))
    ok = not missing and not bad
    print('RESULT: %s' % ('OK, every frame written with doppler_comp' + (' (see the warnings above)' if warn else '')
                          if ok else 'FAILED, see above'))
    return 0 if ok else 1


if __name__ == '__main__':
    main()
