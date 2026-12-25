"""Run an individual simulation or analyze a local binary voxel map."""
import argparse
import json
from pathlib import Path
import numpy as np

from .geometry import FAMILIES, mask
from .solver import solve, bounds
from .validation import derivative


def load_phase(path):
    array = np.load(path, allow_pickle=False)
    if not isinstance(array, np.ndarray) or array.ndim != 3:
        raise ValueError('Expected a 3D .npy array')
    if min(array.shape) < 2 or max(array.shape) > 128:
        raise ValueError('Each axis must have 2 to 128 voxels')
    if not np.isin(array, [0, 1]).all():
        raise ValueError('Phase labels must be zero or one')
    return array.astype(bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='3D binary .npy with equal voxel spacing')
    parser.add_argument('--family', choices=FAMILIES, default='fibrous')
    parser.add_argument('--size', type=int, default=24)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--phi', type=float, default=.5)
    parser.add_argument('--contrast', type=float, default=16.)
    parser.add_argument('--output', type=Path, help='new directory for the analysis')
    args = parser.parse_args()
    if not 1 <= args.contrast <= 100:
        parser.error('contrast must lie in [1,100]')
    if not 6 <= args.size <= 128 or args.seed < 0 or not 0 < args.phi < 1:
        parser.error('use 6..128 cells, nonnegative seed, and 0 < phi < 1')
    if args.output and args.output.exists():
        parser.error('use a new output directory to protect earlier runs')
    phase = (load_phase(args.input) if args.input else
             mask(args.size, args.seed, args.family, args.phi))
    k = np.where(phase, float(args.contrast), 1.)
    solution = solve(k)
    eigenvalues = np.linalg.eigvalsh((solution.tensor + solution.tensor.T)/2)
    stats = dict(shape=list(k.shape), fraction=float(phase.mean()),
                 contrast=args.contrast, bounds=bounds(k),
                 tensor=solution.tensor.tolist(), eigenvalues=eigenvalues.tolist(),
                 anisotropy=float(eigenvalues[-1]/eigenvalues[0]),
                 dKdiag_dcontrast=derivative(k, phase, solution).tolist(),
                 iterations=[len(h)-1 for h in solution.histories],
                 flux_balance=solution.residual, work_error=solution.work_error,
                 reciprocity=solution.reciprocity)
    report = json.dumps(stats, indent=2)
    if args.output:
        args.output.mkdir(parents=True)
        (args.output/'summary.json').write_text(report)
        np.save(args.output/'phase.npy', phase)
        np.savez_compressed(args.output/'solution.npz', tensor=solution.tensor,
                            corrector=solution.correctors, flux=solution.flux)
    print(report)


if __name__ == '__main__':
    main()
