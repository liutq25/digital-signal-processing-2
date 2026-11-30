"""Post-hoc frequency/curvature diagnostics; truth is used for evaluation only."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from benchmark_refined import DIRECTORY


def main():
    rows = json.loads((DIRECTORY/'confirmation_metrics.json').read_text(encoding='utf-8'))
    result = dict(protocol='Post-hoc diagnostic, not a preregistered detection statistic. '
                  'Hungarian matching by min distance to conjugate center frequencies; accept distance<=0.5 cycles/image. '
                  'Signs of all five phase parameters change together. Ground truth is never fed to restoration.', methods={})
    for method in ('Quadratic', 'Refined'):
        records = []; truth_count = 0; detected_count = 0; missed = 0; false = 0
        initial_fail = 0; joint_fail = 0
        for row in rows:
            if row['mode'] != 'random_quadratic':
                continue
            truth, peaks = row['truth'], row['peaks'][method]
            truth_count += len(truth); detected_count += len(peaks)
            initial_fail += sum(not p['optimizer_success'] for p in peaks)
            joint_fail += int(any(not p.get('joint_optimizer_success', True) for p in peaks))
            if not peaks:
                missed += len(truth)
                continue
            a = np.array([[p['ky'], p['kx']] for p in truth]); b = np.array([[p['ky'], p['kx']] for p in peaks])
            positive = np.linalg.norm(a[:, None]-b[None, :], axis=2)
            negative = np.linalg.norm(a[:, None]+b[None, :], axis=2)
            cost = np.minimum(positive, negative)
            ii, jj = linear_sum_assignment(cost); matched = 0
            for i, j in zip(ii, jj):
                if cost[i, j] > .5:
                    continue
                matched += 1; sign = 1 if positive[i, j] <= negative[i, j] else -1
                records.append(dict(image=row['image'], seed=row['seed'], truth_index=int(i), peak_index=int(j),
                    center_error=float(cost[i, j]),
                    curvature_mae=float(np.mean([abs(truth[i][k]-sign*peaks[j][k]) for k in ('qyy','qxx','qxy')])),
                    amplitude_mae=float(np.mean(np.abs(np.array(truth[i]['amplitude'])-peaks[j]['amplitude_rgb'])))))
            missed += len(truth)-matched; false += len(peaks)-matched
        result['methods'][method] = dict(truth_components=truth_count, detected_components=detected_count,
            matched=len(records), missed=missed, unmatched_detections=false,
            matched_fraction=len(records)/truth_count,
            matched_center_error_mean=float(np.mean([r['center_error'] for r in records])),
            matched_center_error_max=float(max(r['center_error'] for r in records)),
            matched_curvature_mae=float(np.mean([r['curvature_mae'] for r in records])),
            matched_amplitude_mae=float(np.mean([r['amplitude_mae'] for r in records])),
            initial_optimizer_failures=initial_fail, observations_with_joint_failure=joint_fail,
            records=records)
    (DIRECTORY/'parameter_diagnostics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({name:{k:v for k, v in info.items() if k != 'records'} for name, info in result['methods'].items()}, indent=2))


if __name__ == '__main__':
    main()
