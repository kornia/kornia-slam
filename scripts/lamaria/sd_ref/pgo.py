"""SLAM Dunk rebuild: pose graph on the seed with the revisit edges (paper Table 5).

usage: pgo.py SEED FRONT EDGES OUT [--no-edges]

Nodes: the keyframes of FRONT.tracks.npz (kf_ns) at their SEED poses (world_from_body).
Odometry edges between consecutive keyframes from the seed: sigma_t = 0.02 step + 3 mm,
sigma_r = 0.03 deg sqrt(dt / 0.3). Revisit edges from EDGES.npz (revisit.py; b_from_a):
0.005 rad, 0.15 m, Cauchy loss on the whitened residual. First keyframe held fixed.
Uses COLMAP's RelativePosePriorCost (parameters i_from_world, prior i_from_j, residual rotation
then translation). Writes OUT (keyframe poses, world_from_body); `kornia-slam densify` takes it
to every image.
"""
import argparse

import numpy as np
import pycolmap
import pyceres
from scipy.spatial.transform import Rotation

SIG_R, SIG_T = 0.005, 0.15
RELATIVE = pycolmap._core.cost_functions.RelativePosePriorCost


def mat(q, t):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = Rotation.from_quat(q).as_matrix(), t
    return m


def rigid(m):
    return pycolmap.Rigid3d(pycolmap.Rotation3d(Rotation.from_matrix(m[:3, :3]).as_quat()), m[:3, 3].copy())


def odometry_cov(step, dt):
    sr, st = np.deg2rad(0.03) * np.sqrt(dt / 0.3), 0.02 * step + 0.003
    return np.diag([sr**2] * 3 + [st**2] * 3)


def solve(ns, world_from, edges, iters=100):
    """world_from: (n, 4, 4) seed keyframe poses; edges: [(i, j, i_from_j)]. Returns solved poses."""
    blocks = []
    for m in world_from:
        inv = np.linalg.inv(m)
        blocks.append((Rotation.from_matrix(inv[:3, :3]).as_quat(), inv[:3, 3].copy()))
    prob = pyceres.Problem()
    for k in range(len(ns) - 1):
        rel = np.linalg.inv(world_from[k]) @ world_from[k + 1]
        cov = odometry_cov(np.linalg.norm(rel[:3, 3]), (ns[k + 1] - ns[k]) * 1e-9)
        prob.add_residual_block(RELATIVE(cov, rigid(rel)), None, [*blocks[k], *blocks[k + 1]])
    loop_cov = np.diag([SIG_R**2] * 3 + [SIG_T**2] * 3)
    for i, j, rel in edges:
        prob.add_residual_block(RELATIVE(loop_cov, rigid(rel)), pyceres.CauchyLoss(1.0), [*blocks[i], *blocks[j]])
    for q, _ in blocks:
        prob.set_manifold(q, pyceres.EigenQuaternionManifold())
    prob.set_parameter_block_constant(blocks[0][0])
    prob.set_parameter_block_constant(blocks[0][1])
    opts = pyceres.SolverOptions()
    opts.linear_solver_type = pyceres.LinearSolverType.SPARSE_NORMAL_CHOLESKY
    opts.max_num_iterations = iters
    opts.num_threads = 2
    summary = pyceres.SolverSummary()
    pyceres.solve(opts, prob, summary)
    out = np.array([np.linalg.inv(mat(q, t)) for q, t in blocks])
    return out, summary


def main():
    ap = argparse.ArgumentParser()
    for name in ("seed", "front", "edges", "out"):
        ap.add_argument(name)
    ap.add_argument("--no-edges", action="store_true")
    args = ap.parse_args()
    ns = np.load(f"{args.front}.tracks.npz")["kf_ns"]
    seed = {int(r[0]): mat(r[4:8], r[1:4]) for r in np.loadtxt(args.seed)}
    world_from = np.array([seed[int(t)] for t in ns])
    index = {int(t): k for k, t in enumerate(ns)}
    e = np.load(f"{args.edges}.npz")
    edges = [] if args.no_edges else [(index[int(b)], index[int(a)], z)
                                      for a, b, z in zip(e["a_ns"], e["b_ns"], e["b_from_a"])]
    solved, s = solve(ns, world_from, edges)
    moved = np.linalg.norm(solved[:, :3, 3] - world_from[:, :3, 3], axis=1)
    with open(args.out, "w") as f:
        for t, m in zip(ns, solved):
            q = Rotation.from_matrix(m[:3, :3]).as_quat()
            f.write(f"{int(t)} " + " ".join(f"{v:.9f}" for v in (*m[:3, 3], *q)) + "\n")
    print(f"[sd_pgo] keyframes={len(ns)} revisit_edges={len(edges)} cost {s.initial_cost:.1f} -> {s.final_cost:.1f} "
          f"iterations={s.num_successful_steps + s.num_unsuccessful_steps} termination={s.termination_type} moved_med={np.median(moved):.3f} "
          f"moved_max={moved.max():.3f} m -> {args.out}")


if __name__ == "__main__":
    main()
