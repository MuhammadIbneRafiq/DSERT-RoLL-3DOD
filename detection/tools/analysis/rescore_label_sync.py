"""Re-score an existing result.pkl with the label-sync fix (GitHub issue Chohoonhee/DSERT-RoLL-3DOD#2), no inference.

A result.pkl made before the fix holds one prediction per val frame, on the frames as released. The fix
(dsert_dataset.LABEL_SYNC_FIXES) keeps the out-of-step sensor's files and takes the labels from the next frame, so
every corrected frame's input file is one the model already saw. This script matches each corrected frame to the old
prediction made on the same input file, then runs the dataset's own evaluation (the official protocol) twice:
labels as released (must reproduce the old log) and labels fixed.

Run from detection/tools with the run's config and sensor, like test.py:
    python analysis/rescore_label_sync.py --cfg_file cfgs/det_model_cfgs/dsert/voxelnext.yaml \\
        --result ../output/det_model_cfgs/dsert/voxelnext/vnx_livox_s1/eval/eval_with_train/epoch_20/val/result.pkl \\
        --set DATA_CONFIG.DATA_PATH $DATA_ROOT DATA_CONFIG.SENSOR.NAME livox
Writes <result dir>/label_sync_rescore.txt and .json next to the result.pkl (or --out).
"""
import argparse
import copy
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # detection/tools (for al3d_* via the env)

from al3d_utils import common_utils
from al3d_utils.config_utils import cfg, cfg_from_list, cfg_from_yaml_file
from al3d_det.datasets import __all__ as DATASETS


def build(dataset_cfg, class_names, fix, logger):
    c = copy.deepcopy(dataset_cfg)
    c.LABEL_SYNC_FIX = fix
    return DATASETS[c.DATASET](dataset_cfg=c, class_names=class_names, root_path=None, training=False, logger=logger)


def input_key(ds, info):
    """The file the model read for this frame."""
    if hasattr(ds, 'sensor_rel_path'):
        return ds.sensor_rel_path(info)
    return info['sensor']['livox_path']           # fusion dataset: Livox points (radar follows the same frame index)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cfg_file', required=True)
    ap.add_argument('--result', required=True, help='result.pkl written before the fix')
    ap.add_argument('--out', default=None, help='output prefix (default: <result dir>/label_sync_rescore)')
    ap.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER)
    a = ap.parse_args()

    cfg_from_yaml_file(a.cfg_file, cfg)
    if a.set_cfgs:
        cfg_from_list(a.set_cfgs, cfg)
    logger = common_utils.create_logger(None)
    det = pickle.load(open(a.result, 'rb'))

    old = build(cfg.DATA_CONFIG, cfg.CLASS_NAMES, False, logger)
    assert len(det) == len(old.infos), ('result.pkl has %d frames, the val split as released %d: not a full-val '
                                        'result of this config/sensor' % (len(det), len(old.infos)))
    by_input = {}
    for d, info in zip(det, old.infos):
        assert (str(d['sequence_name']), int(d['frame_id'])) == (str(info['sequence_name']), int(info['sample_idx'])), \
            'result.pkl frame order differs from the dataset order'
        by_input[input_key(old, info)] = d

    new = build(cfg.DATA_CONFIG, cfg.CLASS_NAMES, True, logger)
    det_new = []
    for info in new.infos:
        d = copy.deepcopy(by_input[input_key(new, info)])
        d['frame_id'] = info['sample_idx']
        det_new.append(d)

    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.result)), 'label_sync_rescore')
    text, res = [], {}
    for name, ds, dets in (('as_released', old, det), ('fixed', new, det_new)):
        s, r = ds.evaluation(copy.deepcopy(dets), cfg.CLASS_NAMES)
        text.append('#################### labels %s (%d frames) ####################\n%s' % (name, len(dets), s))
        res[name] = r
    # The re-paired drive on its own, from the per-sequence results.
    for drive in new.label_sync_applied:
        for name in res:
            for w, seqs in res[name]['per_sequence_by_weather'].items():
                for seq, m in seqs.items():
                    if seq.endswith(drive):
                        text.append('[%s, labels %s] %s' % (seq, name, json.dumps(m, sort_keys=True)))
    open(out + '.txt', 'w').write('\n'.join(text) + '\n')
    json.dump(res, open(out + '.json', 'w'), indent=1, default=float)
    print('\n'.join(text))
    print('written: %s.txt / .json' % out)


if __name__ == '__main__':
    main()
