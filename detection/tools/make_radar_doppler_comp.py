"""
Add an ego-motion compensated Doppler field to every DSERT-RoLL radar frame, in a new data root.

DSERT-RoLL radar files hold x, y, z, power, doppler, where doppler is the RELATIVE radial velocity (m/s, negative =
coming closer). View-of-Delft ships, next to it, v_r_compensated: "the absolute (i.e. ego motion compensated) radial
velocity of the point" (VoD docs/SENSORS_AND_DATA.md); nuScenes ships vx_comp, vy_comp, "the velocities in m/s
compensated by the ego motion" (nuscenes-devkit utils/data_classes.py, RadarPointCloud). Neither devkit publishes how
they were computed. This script uses the definition: the radar measures v_r = (v_point - v_radar) . r_hat, so

    doppler_comp = doppler + v_radar . r_hat

r_hat = unit vector from the radar to the point (the radar's own frame), v_radar = the radar's velocity over the ground.
Standing objects come out ~0. Checked against RadarScenes, which ships raw vr and the authors' vr_compensated: with
their odometry as v_radar this formula reproduces vr_compensated within 0.026 m/s on 135k detections.

Where v_radar comes from (--ego):
  doppler (default): fitted per frame from the radar's own Doppler, the instantaneous radar ego-motion estimate
      (Kellner et al., "Instantaneous ego-motion estimation using Doppler radar", ITSC 2013,
      doi:10.1109/ITSC.2013.6728341; open-source version: REVE, github.com/christopherdoer/reve,
      radar_ego_velocity_estimator.cpp: least squares of the Doppler against r_hat over RANSAC inliers, then refit).
      Here:
      1) start: a grid of car velocities (GRID_VX x GRID_VY, m/s, in the Livox x-y plane: the car drives in that plane;
         the radar is tilted, so its own z is not flat); the one most points agree with (|doppler + v . r_hat| <
         GRID_BAND) wins. Radar only, like REVE's RANSAC, but deterministic. The poses play no part.
      2) least squares of doppler = -v . r_hat over the points that fit, re-fitted with a shrinking inlier band
         (INLIER_BANDS).
      3) a frame where fewer than MIN_INLIERS points fit (sparse frames, e.g. heavy snow) takes the fitted velocity of
         the good frames of the same drive, interpolated in time, if one lies within FILL_MAX_GAP seconds; otherwise
         the poses.
      The poses are only reported next to the fit: in some drives they are wrong (e.g. Fog/2025_04_16_07_19_22, where
      they jump 15.3 -> 17.4 -> 19.3 m/s within 0.2 s and no radar point fits them).
  pose: from the per-frame poses in label.pkl (central difference of the frames before and after; first / last frame
      of a drive: one-sided), plus turn rate x the radar's position on the car. On the sample drives the pose steps
      jitter by 2-4 cm (+-0.4 m/s), so only ~20-65% of the points come out within 0.2 m/s of standing (fit: ~93%).

Output: OUT_ROOT/ImageSets (copied), OUT_ROOT/processed_data/<Weather>/<drive>/label.pkl (copied) and
.../RADAR_Tilted/<frame>.npy with the fields x, y, z, power, doppler (unchanged, bit-identical) + doppler_comp.
Train on it with DATA_ROOT=OUT_ROOT and INPUT_FEATURE=doppler_comp (train_single_sensor.sbatch); nothing else changes.
The source data is only read. Re-running overwrites the drives it processes.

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
STILL = 0.2                                   # m/s, for the printed checks only
GRID_VX = np.arange(-10.0, 45.01, 0.5)        # m/s, start grid: forward speed (Livox x)
GRID_VY = np.arange(-3.0, 3.01, 0.5)          # m/s, start grid: sideways speed (Livox y)
GRID_BAND = 0.5                               # m/s, a point agrees with a grid velocity within this
INLIER_BANDS = [1.0, 0.5, 0.3, 0.3]           # m/s, the least-squares inlier band per round
MIN_INLIERS = 20                              # fewer points fitting than this: velocity from neighbouring frames
FILL_MAX_GAP = 1.0                            # s: neighbouring good frames used only within this time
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


def grid_start(xyz, doppler, livox_to_radar_rot):
    """The grid velocity (radar axes) most points agree with, and how many agree. Radar only."""
    r_hat = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    A = -r_hat @ livox_to_radar_rot[:, :2]                     # doppler = A @ (vx, vy) for a static point
    U = np.stack(np.meshgrid(GRID_VX, GRID_VY, indexing='ij'), -1).reshape(-1, 2)
    votes = (np.abs(doppler[:, None] - A @ U.T) < GRID_BAND).sum(0)
    best = int(np.argmax(votes))
    return livox_to_radar_rot[:, :2] @ U[best], int(votes[best])


def doppler_ego(xyz, doppler, livox_to_radar_rot, v_start=None):
    """The radar's velocity (radar axes) fitted from its own Doppler: least squares of doppler = -v . r_hat over the
    inliers, v = livox_to_radar_rot[:, :2] @ (vx, vy). Starts from v_start, or (None) from grid_start (radar only).
    Returns v, number of inliers (within the last band)."""
    if v_start is None:
        v_start, _ = grid_start(xyz, doppler, livox_to_radar_rot)
    r_hat = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    A = -r_hat @ livox_to_radar_rot[:, :2]
    v = v_start
    for band in INLIER_BANDS:
        inl = np.abs(doppler + r_hat @ v) < band
        if inl.sum() < MIN_INLIERS:
            break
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
    """rel = '<Weather>/<drive>'. Writes the drive's radar files with doppler_comp; returns per-frame check rows.
    Pass 1 fits every frame, pass 2 fills the frames without a good fit and writes."""
    z = pickle.load(open(os.path.join(src_root, 'processed_data', rel, 'label.pkl'), 'rb'))
    cal, infos = z['meta']['calibration'], z['info']
    L2R = inverse_T(radar_to_livox(cal))[:3, :3]                 # Livox axes -> radar axes
    v, w = ego_motion(infos)
    t = np.array([i['time_stamp'] for i in infos], float) / 1e9
    out_dir = os.path.join(out_root, 'processed_data', rel)
    os.makedirs(os.path.join(out_dir, RADAR_DIR), exist_ok=True)
    shutil.copy2(os.path.join(src_root, 'processed_data', rel, 'label.pkl'), os.path.join(out_dir, 'label.pkl'))

    # ---- pass 1: read and fit every frame --------------------------------------------------------------------
    frames = []
    for r, info in enumerate(infos):
        raw = np.load(os.path.join(src_root, 'processed_data', info['sensor']['radar_path']))
        f = dict(r=r, raw=raw, v_pose=radar_velocity(v[r], w[r], cal, body))
        if not np.isfinite(f['v_pose']).all():                   # a one-frame drive: no pose velocity
            f['v_pose'] = np.zeros(3)
        if raw.size and raw.dtype.names is not None:
            raw = f['raw'] = raw.reshape(-1)
            xyz = np.stack([raw['x'], raw['y'], raw['z']], -1).astype(float)
            ok = np.linalg.norm(xyz, axis=1) > 0                 # (0,0,0) has no direction: comp = raw doppler
            f.update(xyz=xyz, ok=ok, dop=raw['doppler'].astype(float))
            if ok.sum() >= MIN_INLIERS:
                f['v_fit'], f['inliers'] = doppler_ego(xyz[ok], f['dop'][ok], L2R)
            else:
                f['v_fit'], f['inliers'] = f['v_pose'], 0
        frames.append(f)

    # ---- pass 2: the velocity each frame uses -----------------------------------------------------------------
    good = [f['r'] for f in frames if f.get('inliers', 0) >= MIN_INLIERS]
    for f in frames:
        if 'dop' not in f:
            continue
        if ego == 'pose':
            f['v_rad'], f['source'] = f['v_pose'], 'pose'
        elif f['inliers'] >= MIN_INLIERS:
            f['v_rad'], f['source'] = f['v_fit'], 'doppler'
        elif good and np.min(np.abs(t[good] - t[f['r']])) <= FILL_MAX_GAP:
            vg = np.array([frames[g]['v_fit'] for g in good])
            f['v_rad'] = np.array([np.interp(t[f['r']], t[good], vg[:, c]) for c in range(3)])
            f['source'] = 'nearby'
        else:
            f['v_rad'], f['source'] = f['v_pose'], 'pose'

    # ---- write and check ---------------------------------------------------------------------------------------
    rows = []
    for f in frames:
        r, raw = f['r'], f['raw']
        dst = os.path.join(out_root, 'processed_data', infos[r]['sensor']['radar_path'])
        if 'dop' not in f:
            # an empty frame (sometimes saved without field names): keep it empty, with the new fields
            empty = np.zeros(0, [(n, '<f4') for n in ['x', 'y', 'z', 'power', 'doppler', 'doppler_comp']])
            np.save(dst, raw if raw.size else empty)
            rows.append(dict(frame=r, points=0))
            continue
        xyz, ok, dop, v_rad = f['xyz'], f['ok'], f['dop'], f['v_rad']
        comp = dop.copy()
        comp[ok] = doppler_comp(xyz[ok], dop[ok], v_rad)
        np.save(dst, add_field(raw, comp.astype(np.float32)))
        back = np.load(dst)                                         # read back: original fields bit-identical
        assert all(np.array_equal(back[n], raw[n], equal_nan=True) for n in raw.dtype.names), dst
        assert np.array_equal(back['doppler_comp'], comp.astype(np.float32)), dst
        still = lambda vv, d=dop: 100 * np.mean(np.abs(doppler_comp(xyz[ok], d[ok], vv)) < STILL)
        rows.append(dict(frame=r, points=len(raw), source=f['source'], inliers=f['inliers'],
                         speed_pose=np.linalg.norm(f['v_pose']), speed_used=np.linalg.norm(v_rad),
                         pose_diff=np.linalg.norm(v_rad - f['v_pose']),
                         still_raw=100 * np.mean(np.abs(dop) < STILL), still_pose=still(f['v_pose']),
                         still=100 * np.mean(np.abs(comp) < STILL),
                         still_flipped=still(v_rad, -dop)))         # wrong Doppler sign: should look much worse
        if r == show:
            i = int(np.flatnonzero(ok)[0])
            rng = np.linalg.norm(xyz[i])
            print('\n  worked example, %s frame %d (%s), point %d:' % (rel, r, os.path.basename(dst), i))
            print('    point (radar frame: x right, y forward, z up) = %s, doppler = %.4f m/s'
                  % (np.round(xyz[i], 4), dop[i]))
            print('    poses (frames %d, %d): v_radar = %s, |v| = %.3f m/s'
                  % (max(r - 1, 0), min(r + 1, len(infos) - 1), np.round(f['v_pose'], 4), np.linalg.norm(f['v_pose'])))
            print('    used (%s, %d inliers): v_radar = %s, |v| = %.3f m/s'
                  % (f['source'], f['inliers'], np.round(v_rad, 4), np.linalg.norm(v_rad)))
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
        count = lambda s: sum(r['source'] == s for r in full)
        drive_stats[rel] = dict(frames=len(rows), frames_with_points=len(full), still=m('still'),
                                on_poses=count('pose'), nearby=count('nearby'),
                                pose_far=sum(r['pose_diff'] > 1.0 for r in full))
        print('[%d/%d] %s: %d frames (%d empty; velocity: %d fit, %d from nearby frames, %d poses), speed median '
              '%.2f m/s, poses > 1 m/s off in %d frames | points within %.1f m/s of standing: raw %.1f%%, with the '
              'poses %.1f%%, written %.1f%% (sign flipped %.1f%%)'
              % (n + 1, len(drives), rel, len(rows), len(rows) - len(full), count('doppler'), count('nearby'),
                 count('pose'), np.median([r['speed_used'] for r in full]) if full else np.nan,
                 drive_stats[rel]['pose_far'], STILL, m('still_raw'), m('still_pose'), m('still'), m('still_flipped')))
    if len(drives) == 1:
        print('\n  frame  points  used     inliers  |v| poses  |v| used  still%% raw  poses  written  flipped')
        for r in allrows:
            if r['points']:
                print('  %5d  %6d  %-7s  %7d  %9.2f  %8.2f  %10.1f  %5.1f  %7.1f  %7.1f'
                      % (r['frame'], r['points'], r['source'], r['inliers'], r['speed_pose'], r['speed_used'],
                         r['still_raw'], r['still_pose'], r['still'], r['still_flipped']))
    print('\ndone: %d frames written under %s/processed_data' % (len(allrows), out))
    sys.exit(summary(out, drive_stats))


def summary(out, drive_stats):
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
    tot = lambda k: sum(s[k] for s in drive_stats.values())
    n_frames = tot('frames')
    stills = np.array([s['still'] for s in drive_stats.values() if s['frames_with_points']])
    print('\n==================== SUMMARY ====================')
    print('drives: %d, frames: %d (%d empty); velocity from nearby frames: %d (%.2f%%), from the poses: %d (%.2f%%); '
          'poses > 1 m/s off the radar in %d frames'
          % (len(drive_stats), n_frames, n_frames - tot('frames_with_points'), tot('nearby'),
             100 * tot('nearby') / max(n_frames, 1), tot('on_poses'), 100 * tot('on_poses') / max(n_frames, 1),
             tot('pose_far')))
    if len(stills):
        print('points within %.1f m/s of standing after compensation, per drive: median %.1f%%, worst %.1f%%, best %.1f%%'
              % (STILL, np.median(stills), stills.min(), stills.max()))
    print('frames in label.pkl without a written radar file: %d; written files without doppler_comp: %d'
          % (len(missing), len(bad)))
    for p in (missing + bad)[:20]:
        print('   ', p)
    if warn:
        print('WARNING: %d drive(s) to look at (still < %.0f%% or > %.0f%% of frames on the poses; a car standing in '
              'traffic, a scene full of moving cars or heavy snow can cause this):'
              % (len(warn), WARN_STILL, 100 * WARN_POSES))
        for rel, s in sorted(warn.items(), key=lambda kv: kv[1]['still']):
            print('    %-45s still %.1f%%, %d / %d frames on the poses, %d from nearby frames'
                  % (rel, s['still'], s['on_poses'], s['frames_with_points'], s['nearby']))
    ok = not missing and not bad
    print('RESULT: %s' % ('OK, every frame written with doppler_comp' + (' (see the warnings above)' if warn else '')
                          if ok else 'FAILED, see above'))
    return 0 if ok else 1


if __name__ == '__main__':
    main()
