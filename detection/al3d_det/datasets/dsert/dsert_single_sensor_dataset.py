import json
import os

import numpy as np

from .dsert_dataset import DSERTTrainingDataset


# Per sensor: its name in info['calibration'] (None = auto-detect), its key in info['sensor'] (None = auto-detect,
# falling back to swapping FOLDER into the Livox path), the per-point feature used as the 4th channel, and how
# that feature is rescaled.
SENSOR_DEFAULTS = {
    'livox': dict(CALIB_NAME='Livox', PATH_KEY='livox_path', FOLDER='LIDAR_LIVOX_Tilted',
                  FEATURE='intensity', INTENSITY_TRANSFORM='none'),
    'ouster': dict(CALIB_NAME=None, PATH_KEY=None, FOLDER='LIDAR_OUSTER_Tilted_90_degree',
                   FEATURE='intensity', INTENSITY_TRANSFORM='log1p'),
    'radar': dict(CALIB_NAME='Radar', PATH_KEY='radar_path', FOLDER='RADAR_Tilted',
                  FEATURE='doppler', INTENSITY_TRANSFORM='none'),
}
LIVOX_FOLDER = 'LIDAR_LIVOX_Tilted'
FEATURE_FALLBACKS = ['intensity', 'reflectivity', 'signal', 'doppler']
# SENSOR.FEATURE: none -> the 4th channel is all zeros, so the model sees x, y, z only (geometry-only ablation)
NO_FEATURE = ('none', 'zeros', 'xyz')
# SENSOR.FEATURE with '+' (e.g. power+doppler) -> one channel per stored field, in that order, after x, y, z. Every
# field must exist (no fallback), and POINT_FEATURE_ENCODING is set to match, so the model gets 3 + k input channels.
FEATURE_SEP = '+'


def sentinel_point(num_features):
    """Placeholder point at (10, 0, 0) with all features 0, so downstream tensors are never empty."""
    p = np.zeros((1, 3 + num_features), dtype=np.float32)
    p[0, 0] = 10.0
    return p


SENTINEL_POINT = sentinel_point(1)


class DSERTSingleSensorDataset(DSERTTrainingDataset):
    """
    DSERT frames with points from a single sensor (DATA_CONFIG.SENSOR.NAME: livox | ouster | radar),
    transformed into the Livox frame, which is where the boxes are annotated.

    `points_radar` is always a single placeholder point. The augmentors expect the key to exist, and the
    single-sensor model never reads it, so nothing from the real radar reaches a LiDAR run.
    """

    def __init__(self, dataset_cfg, class_names, root_path, training=True, logger=None):
        sensor_cfg = dataset_cfg.get('SENSOR', {})
        self.sensor_name = str(sensor_cfg.get('NAME', 'livox')).lower()
        if self.sensor_name not in SENSOR_DEFAULTS:
            raise ValueError('SENSOR.NAME must be one of %s, got %s' % (list(SENSOR_DEFAULTS), self.sensor_name))
        self.sensor_opts = dict(SENSOR_DEFAULTS[self.sensor_name])
        # 'auto' (or null) keeps the per-sensor default, which for Ouster means auto-detect.
        self.sensor_opts.update({k: v for k, v in sensor_cfg.items() if k != 'NAME' and v not in (None, 'auto')})
        self._derive_path_from_livox = False
        self._feature_name = None
        # Several stored fields as feature channels: fixed list, model input width follows from it.
        self._multi_features = None
        if FEATURE_SEP in str(self.sensor_opts['FEATURE']):
            self._multi_features = [f.strip() for f in str(self.sensor_opts['FEATURE']).split(FEATURE_SEP) if f.strip()]
            feats = ['x', 'y', 'z'] + self._multi_features
            dataset_cfg.POINT_FEATURE_ENCODING.used_feature_list = feats
            dataset_cfg.POINT_FEATURE_ENCODING.src_feature_list = feats
        self.num_feature_channels = len(self._multi_features) if self._multi_features else 1
        self._sentinel = sentinel_point(self.num_feature_channels)
        self.feature_norm = self._load_feature_norm(self.sensor_opts.get('FEATURE_NORM'))
        super().__init__(dataset_cfg, class_names, root_path, training, logger)
        if len(self.infos) > 0:
            self._resolve_sensor(self.infos[0])

    def _resolve_sensor(self, info):
        """Pick the sensor's file key and calibration name once, and log the choice so it can be checked."""
        sensor = info['sensor']
        if self.sensor_opts.get('PATH_KEY') is None:
            candidates = [k for k in sensor if self.sensor_name in k.lower() and sensor[k]]
            if candidates:
                self.sensor_opts['PATH_KEY'] = candidates[0]
            elif LIVOX_FOLDER in str(sensor.get('livox_path', '')):
                self._derive_path_from_livox = True
            else:
                raise KeyError('No %s path in info["sensor"] (keys: %s). Set DATA_CONFIG.SENSOR.PATH_KEY.'
                               % (self.sensor_name, list(sensor)))
        elif self.sensor_opts['PATH_KEY'] not in sensor:
            raise KeyError('SENSOR.PATH_KEY=%s not in info["sensor"] (keys: %s)'
                           % (self.sensor_opts['PATH_KEY'], list(sensor)))

        calib = info['calibration']
        if self.sensor_opts.get('CALIB_NAME') is None:
            candidates = [k for k in calib if self.sensor_name in str(k).lower()]
            if not candidates:
                raise KeyError('No %s entry in info["calibration"] (keys: %s). Set DATA_CONFIG.SENSOR.CALIB_NAME.'
                               % (self.sensor_name, list(calib)))
            self.sensor_opts['CALIB_NAME'] = candidates[0]
        T = self.sensor_to_livox(info)

        # Load the first frame here, in the main process: it fails fast on a wrong path and fixes the feature
        # field before the dataset is pickled into dataloader workers (which drop the logger).
        first_path = os.path.join(self.data_path, self.sensor_rel_path(info))
        if not os.path.exists(first_path):
            raise FileNotFoundError('%s frame not found: %s' % (self.sensor_name, first_path))
        raw = np.load(first_path)
        names = raw.dtype.names
        if self._multi_features:
            missing = [f for f in self._multi_features if f not in (names or ())]
            if missing:
                raise KeyError('SENSOR.FEATURE=%s: %s points have no field(s) %s (fields: %s)'
                               % (self.sensor_opts['FEATURE'], self.sensor_name, missing, names))
        elif names is not None or self._xyz_only():
            self._feature_name = self._pick_feature(names or ())

        if self.logger is not None:
            if self._multi_features:
                self.logger.info('%s points: feature channels %s (model input x, y, z + %d)'
                                 % (self.sensor_name, self._multi_features, len(self._multi_features)))
            if self.feature_norm:
                for f, n in self.feature_norm.items():
                    self.logger.info('feature scaling %s: (v - %.6g) / %.6g * %.6g + %.6g   [from %s]'
                                     % (f, n['mean'], n['std'], n['target_std'], n['target_mean'],
                                        self.sensor_opts['FEATURE_NORM']))
            if self._xyz_only():
                self.logger.info('%s points: SENSOR.FEATURE=%s, the 4th channel is all zeros (x, y, z only)'
                                 % (self.sensor_name, self.sensor_opts['FEATURE']))
            elif not self._multi_features and names is not None and self._feature_name != self.sensor_opts['FEATURE']:
                self.logger.warning('%s points have fields %s; using "%s" as the 4th channel'
                                    % (self.sensor_name, names, self._feature_name or 'zeros'))
            path_desc = ('derived from livox_path by swapping in %s' % self.sensor_opts['FOLDER']
                         if self._derive_path_from_livox else 'info["sensor"]["%s"]' % self.sensor_opts['PATH_KEY'])
            channels = '+'.join(self._multi_features) if self._multi_features else (self._feature_name or 'zeros')
            self.logger.info('Single-sensor dataset: sensor=%s, path=%s, calib=%s, feature channel(s)=%s, intensity transform=%s'
                             % (self.sensor_name, path_desc, self.sensor_opts['CALIB_NAME'],
                                channels, self.sensor_opts['INTENSITY_TRANSFORM']))
            self.logger.info('%s -> Livox transform (first frame):\n%s' % (self.sensor_name, np.array2string(T, precision=4)))

    def _xyz_only(self):
        return str(self.sensor_opts['FEATURE']).lower() in NO_FEATURE

    def _load_feature_norm(self, path):
        """
        SENSOR.FEATURE_NORM: JSON written by tools/analysis/compute_channel_norm.py. For each loaded feature field
        listed under "fields", the loader applies  v' = (v - mean) / std * target_std + target_mean  per point.
        Fields not loaded are ignored; loaded fields not listed stay unscaled. None = no scaling (earlier runs).
        """
        if not path or str(path).lower() in ('none', 'null'):
            return {}
        if not os.path.isabs(path):
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'tools', path)
        if not os.path.isfile(path):
            raise FileNotFoundError('SENSOR.FEATURE_NORM file not found: %s (make it with '
                                    'tools/analysis/compute_channel_norm.py)' % path)
        with open(path) as f:
            fields = json.load(f)['fields']
        loaded = self._multi_features or [str(self.sensor_opts['FEATURE'])]
        norm = {}
        for name in loaded:
            if name in fields:
                n = {k: float(fields[name][k]) for k in ('mean', 'std', 'target_mean', 'target_std')}
                assert n['std'] > 0, 'FEATURE_NORM %s: std must be > 0' % name
                norm[name] = n
        if not norm:
            raise KeyError('SENSOR.FEATURE_NORM=%s lists none of the loaded fields %s' % (path, loaded))
        return norm

    def _feature_channel_names(self):
        """Stored field per feature column (column 3, 4, ...)."""
        return self._multi_features or [self._feature_name or '']

    def _apply_feature_norm(self, pts):
        for j, name in enumerate(self._feature_channel_names()):
            n = self.feature_norm.get(name)
            if n is not None:
                pts[:, 3 + j] = (pts[:, 3 + j] - n['mean']) / n['std'] * n['target_std'] + n['target_mean']
        return pts

    def _pick_feature(self, names):
        """The stored field used as the 4th channel ('' = zeros): SENSOR.FEATURE, else the first fallback present."""
        if self._xyz_only():
            return ''
        wanted = [self.sensor_opts['FEATURE']] + FEATURE_FALLBACKS
        return next((f for f in wanted if f in names), '')

    def sensor_rel_path(self, info):
        if self._derive_path_from_livox:
            return info['sensor']['livox_path'].replace(LIVOX_FOLDER, self.sensor_opts['FOLDER'])
        return info['sensor'][self.sensor_opts['PATH_KEY']]

    def sensor_to_livox(self, info):
        """4x4 transform from the sensor frame to the Livox frame. calibration[A][B] is the A -> B transform."""
        calib = info['calibration']
        name = self.sensor_opts['CALIB_NAME']
        if name == 'Livox':
            return np.eye(4)
        src = calib.get(name, {})
        livox = calib.get('Livox', {})
        src = src if isinstance(src, dict) else {}
        livox = livox if isinstance(livox, dict) else {}
        if 'Livox' in src:
            return self._as_T(src['Livox'])
        if name in livox:
            return self.inverse_T(self._as_T(livox[name]))
        # Chain through a frame both sensors are calibrated to, the same way the fusion dataset maps radar.
        common = [k for k in src if k in livox]
        if not common:
            raise KeyError('Cannot build %s -> Livox: calibration["%s"] has %s, calibration["Livox"] has %s'
                           % (name, name, list(src), list(livox)))
        via = 'Thermal_L' if 'Thermal_L' in common else common[0]
        return self.inverse_T(self._as_T(livox[via])) @ self._as_T(src[via])

    @staticmethod
    def _as_T(m):
        T = np.asarray(m, dtype=np.float64)
        assert T.shape == (4, 4), 'expected a 4x4 transform, got shape %s' % (T.shape,)
        return T

    def load_sensor_points(self, path):
        """Returns (N, 3 + k) float32 points [x, y, z, feature(s)] in the sensor's own frame (k = 1 unless
        SENSOR.FEATURE lists several fields)."""
        raw = np.load(path)
        if raw.size == 0:
            # A frame with no returns (common for radar) is saved as an empty array, sometimes without field names.
            return np.zeros((0, 3 + self.num_feature_channels), dtype=np.float32)
        if self._multi_features:
            if raw.dtype.names is None:
                raise ValueError('SENSOR.FEATURE=%s needs named fields, but %s has none' % (self.sensor_opts['FEATURE'], path))
            raw = raw.reshape(-1)
            pts = np.stack([raw['x'], raw['y'], raw['z']] + [raw[f] for f in self._multi_features], -1)
        elif raw.dtype.names is not None:
            if self._feature_name is None:
                self._feature_name = self._pick_feature(raw.dtype.names)
            feat = raw[self._feature_name] if self._feature_name else np.zeros(raw.shape[0])
            pts = np.stack([raw['x'], raw['y'], raw['z'], feat], -1)
        else:
            arr = raw.reshape(-1, raw.shape[-1])
            feat = arr[:, 3] if (arr.shape[1] > 3 and not self._xyz_only()) else np.zeros(arr.shape[0])
            pts = np.concatenate([arr[:, :3], feat[:, None]], -1)
        pts = pts.astype(np.float32)
        # Organized LiDAR scans (Ouster) store missing returns as zeros or NaNs.
        keep = np.isfinite(pts).all(1) & (np.abs(pts[:, :3]).sum(1) > 0)
        return pts[keep]

    def _transform_feature(self, feat):
        mode = self.sensor_opts['INTENSITY_TRANSFORM']
        if mode == 'none':
            return feat
        if mode == 'log1p':
            # Ouster intensity reaches tens of thousands, past what fp16 activations handle well.
            return np.log1p(np.maximum(feat, 0.0))
        raise ValueError('Unknown INTENSITY_TRANSFORM %s' % mode)

    def get_infos_and_points(self, idx_list):
        infos, points, points_radar = [], [], []
        for i in idx_list:
            info = self.infos[i]
            pts = self.load_sensor_points(os.path.join(self.data_path, self.sensor_rel_path(info)))
            T = self.sensor_to_livox(info)
            pts[:, :3] = (pts[:, :3].astype(np.float64) @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
            pts[:, 3] = self._transform_feature(pts[:, 3])
            if self.feature_norm:
                pts = self._apply_feature_norm(pts)

            # Same sentinel as the fusion dataset, so downstream tensors are never empty.
            infos.append(info)
            points.append(np.concatenate([pts, self._sentinel], 0))
            points_radar.append(SENTINEL_POINT.copy())
        return infos, points, points_radar
