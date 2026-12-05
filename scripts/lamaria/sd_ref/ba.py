"""SLAM Dunk rebuild: reduced visual-inertial bundle adjustment in pyceres (paper §3, Table 5).

usage: ba.py DATA SEQ SEED FRONT OUT [--edges EDGES] [--passes N] [--factory JSON]
env: LAMARIA_REPO, a cvg/lamaria checkout (MIT): its RefinementCallback stops each pass.

Keyframes are FRONT.tracks.npz's (kf_ns), initialised at SEED (world_from_imu, every kf stamp
must be in SEED). imu0 is rectified with the Aria factory record first. Landmarks are re-triangulated at SEED with frontend.py's rule. States: keyframe
rig_from_world (rig = imu0) and ImuState (velocity, accel bias, gyro bias); landmarks; gravity
direction (norm 9.806 fixed); cam_from_rig of both cameras (§3: one camera calibration); both
focal pairs (fx, fy), principal points held. First keyframe held.
Factors (Table 5): COLMAP RigReprojErrorCost (PINHOLE with the pinhole_calibrations K, pixels);
PreintegratedImuMeasurementCost between consecutive keyframes (block order as LaMAria
optim/residual.py), gyro 5e-4, accel 3e-3, bias walks of 2e-5 rad/s and 0.005 m/s^2 per 5 s chunk;
bias priors b_g 0.002 and b_a 0.4 on the mean; focal 0.5 px absolute, fx - fy 0.05 px; stereo
baseline 0.5 mm; revisit edges (EDGES.npz from revisit.py) at 0.005 rad / 0.15 m with Cauchy.
Passes: 1 Huber 1 px, then observations above 3 px removed (landmarks keep >= 2); 2 Cauchy with
scale 1.4826 x median residual clipped to [0.45, 1.5] px; 3 calibration frozen, removed observations
within 0.8 px recovered, SIFT-scale precision weights. Preintegration re-run at the current biases
between passes. Ceres sparse Schur, <= 250 iterations and 598 s per pass, LaMAria's
RefinementCallback stops when steps fall below 10 um and 1e-7 rad.
Fills (paper silent or chunk-based): biases per keyframe with the chunk walk spread as a density
(sigma / sqrt(5 s)); the absolute bias and focal priors split over the states so their total
information equals one prior on the mean; adaptive Cauchy scale set once per pass; SIFT weight
sigma = keypoint size / median size (px).
Writes OUT (keyframe world_from_imu); `kornia-slam densify` takes it to every image.
"""
import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pycolmap
import pyceres
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if not os.environ.get("LAMARIA_REPO"):
    sys.exit("ba.py: set LAMARIA_REPO to a cvg/lamaria checkout (it imports lamaria.pipeline.optim.callback)")
sys.path.insert(0, os.environ["LAMARIA_REPO"])
from lamaria.pipeline.optim.callback import RefinementCallback  # noqa: E402
from pgo import RELATIVE, SIG_R, SIG_T, mat, rigid  # noqa: E402

logging.getLogger("lamaria").setLevel(logging.WARNING)
COST = pycolmap._core.cost_functions
MODEL = pycolmap.CameraModelId.PINHOLE
GYRO, ACCEL, G = 5e-4, 3e-3, 9.806
CHUNK_S, WALK_G, WALK_A, ABS_G, ABS_A = 5.0, 2e-5, 0.005, 0.002, 0.4
SIG_F, SIG_FXY, SIG_BASE = 0.5, 0.05, 5e-4
TRI_RAD, MIN_PARALLAX = 0.008, np.deg2rad(1.0)  # frontend.py's landmark rule
HUBER_PX, DROP_PX, RECOVER_PX, CAUCHY_RANGE = 1.0, 3.0, 0.8, (0.45, 1.5)
ITERS, PASS_S = 250, 598.0


class Prior(pyceres.CostFunction):
    """Whitened scalar functions of one or more blocks, numeric Jacobians (a handful of residuals)."""

    def __init__(self, fn, sizes, n):
        pyceres.CostFunction.__init__(self)
        self.fn = fn
        self.set_num_residuals(n)
        self.set_parameter_block_sizes(sizes)

    def Evaluate(self, parameters, residuals, jacobians):
        x = [np.array(p, float) for p in parameters]
        r = self.fn(*x)
        residuals[:] = r
        if jacobians is not None:
            for b, jac in enumerate(jacobians):
                if jac is None:
                    continue
                j = np.zeros((len(r), len(x[b])))
                for k in range(len(x[b])):
                    y = [v.copy() for v in x]
                    y[b][k] += 1e-7
                    j[:, k] = (self.fn(*y) - r) / 1e-7
                jac[:] = j.ravel()
        return True


def landmark(origins, dirs):
    """frontend.landmark on precomputed rays: (xyz, kept mask) or (None, mask)."""
    keep = np.ones(len(origins), bool)
    for _ in range(2):
        if keep.sum() < 2:
            return None, keep
        p = np.eye(3)[None] - dirs[keep][:, :, None] * dirs[keep][:, None, :]
        x = np.linalg.lstsq(p.sum(0), (p @ origins[keep][:, :, None]).sum(0)[:, 0], rcond=None)[0]
        v = x - origins
        cos = (v * dirs).sum(1) / np.maximum(np.linalg.norm(v, axis=1), 1e-12)
        keep = (np.arccos(np.clip(cos, -1, 1)) <= TRI_RAD) & ((v * dirs).sum(1) > 0)
    rays = v[keep] / np.linalg.norm(v[keep], axis=1)[:, None]
    if keep.sum() < 2 or np.arccos(np.clip((rays @ rays.T).min(), -1, 1)) < MIN_PARALLAX:
        return None, keep
    return x, keep


def rectify(rows, factory):
    """Aria factory model of imu-right, as datasets/lamaria.rs ImuRectification::apply_all:
    real = R^-1 (raw - b) per sensor; stamps move to device time by the gyro clock offset and
    the accelerometer is resampled at its own offset. rows: (t_s, gyro xyz, accel xyz), raw."""
    imu = next(i for i in factory["ImuCalibrations"] if i["Label"] == "imu-right")
    acc, gyr = imu["Accelerometer"], imu["Gyroscope"]
    lead = acc["TimeOffsetSec_Device_Accel"] - gyr["TimeOffsetSec_Device_Gyro"]
    t = rows[:, 0]
    a = np.c_[[np.interp(t + lead, t, rows[:, 4 + k]) for k in range(3)]].T
    out = np.empty_like(rows)
    out[:, 0] = t - gyr["TimeOffsetSec_Device_Gyro"]
    for cols, raw, s in ((slice(1, 4), rows[:, 1:4], gyr), (slice(4, 7), a, acc)):
        out[:, cols] = (raw - s["Bias"]["Offset"]) @ np.linalg.inv(np.array(s["Model"]["RectificationMatrix"])).T
    return out


def imu_calibration(dt_chunk=CHUNK_S):
    c = pycolmap.ImuCalibration()
    c.gravity_magnitude, c.imu_rate = G, 1000.0
    c.gyro_noise_density, c.acc_noise_density = GYRO, ACCEL
    c.gyro_bias_random_walk_sigma = WALK_G / np.sqrt(dt_chunk)
    c.acc_bias_random_walk_sigma = WALK_A / np.sqrt(dt_chunk)
    c.acc_saturation_max, c.gyro_saturation_max = 8 * G, 17.45
    return c


def preintegrate(rows, ts, calib):
    """rows: (t_s, gyro xyz, accel xyz) at 1 kHz; one measurement per consecutive keyframe pair."""
    ms = pycolmap.ImuMeasurements([pycolmap.ImuMeasurement(r[0], r[4:7], r[1:4]) for r in rows])
    out = []
    for t1, t2 in zip(ts[:-1], ts[1:]):
        m = pycolmap.PreintegratedImuMeasurement(pycolmap.ImuPreintegrationOptions(), calib, t1, t2)
        m.add_measurements(ms.get_measurements_contain_edge(t1, t2))
        out.append(m)
    return out


class Graph:
    def __init__(self, ns, world_from, tracks, cams, params, imu_rows):
        """world_from (n, 4, 4); tracks: (kp_kf, kp_cam, kp_px, kp_bear, kp_size, obs_track, obs_kp);
        cams: body_from_cam (2, 4, 4); params: pinhole fx fy cx cy per camera."""
        self.ns, self.n = ns, len(ns)
        self.pose = [rigid(np.linalg.inv(m)) for m in world_from]  # rig_from_world
        ts = (ns - ns[0]) * 1e-9
        self.ts = ts
        vel = np.gradient(world_from[:, :3, 3], ts, axis=0)
        self.state = []
        for v in vel:
            s = pycolmap.ImuState()
            s.set_velocity(v)
            self.state.append(s)
        self.cam = [rigid(np.linalg.inv(m)) for m in cams]
        self.extrinsic0 = [np.linalg.inv(m) for m in cams]
        self.factory = [np.array(p, float) for p in params]
        self.params = [p.copy() for p in self.factory]
        self.base0 = np.linalg.norm(cams[1][:3, 3] - cams[0][:3, 3])
        t_imu = imu_rows[::50, 0] - ns[0] * 1e-9
        inside = (t_imu >= 0) & (t_imu <= ts[-1])
        at = np.searchsorted(ts, t_imu[inside], side="right") - 1
        acc_w = np.einsum("nij,nj->ni", world_from[at, :3, :3], imu_rows[::50][inside, 4:7])
        self.gravity = -np.mean(acc_w, 0) / np.linalg.norm(np.mean(acc_w, 0))  # direction, refined
        self.imu_from_rig, self.log_scale = pycolmap.Rigid3d(), np.zeros(1)
        self.imu_rows = imu_rows
        self.calib = imu_calibration()
        self.integrate()
        kf, cam, px, bear, size, obs_track, obs_kp = tracks
        self.kp_kf, self.kp_cam, self.kp_px, self.kp_size = kf, cam, px, size
        self.size_med = np.median(size)
        order = np.argsort(obs_track, kind="stable")
        split = np.flatnonzero(np.diff(obs_track[order])) + 1
        self.points, self.obs = [], []  # obs: list of keypoint index arrays, aligned with points
        for g in np.split(obs_kp[order], split):
            rw = np.array([world_from[kf[i], :3, :3] for i in g])
            pw = np.array([world_from[kf[i], :3, 3] for i in g])
            rc, pc = cams[cam[g], :3, :3], cams[cam[g], :3, 3]
            o = np.einsum("nij,nj->ni", rw, pc) + pw
            d = np.einsum("nij,nj->ni", rw, np.einsum("nij,nj->ni", rc, bear[g]))
            x, keep = landmark(o, d)
            if x is not None:
                self.points.append(np.array(x, float))
                self.obs.append(g[keep])
        self.removed = [np.zeros(0, int) for _ in self.points]

    def integrate(self):
        self.pre = preintegrate(self.imu_rows, self.ns * 1e-9, self.calib)

    def reintegrate(self):
        for m, s in zip(self.pre, self.state[:-1]):
            m.reintegrate(np.asarray(s.data)[3:9].copy())

    def reproj(self, k, cov=None):
        """Cost of keypoint k against its landmark."""
        uv = self.kp_px[k]
        return COST.RigReprojErrorCost(MODEL, uv) if cov is None else COST.RigReprojErrorCost(MODEL, cov, uv)

    def blocks(self, k, p):
        pose = self.pose[self.kp_kf[k]]
        c = self.kp_cam[k]
        return [self.cam[c].rotation.quat, self.cam[c].translation, pose.rotation.quat, pose.translation,
                self.points[p], self.params[c]]

    def pixel_error(self, k, p):
        return np.linalg.norm(self.reproj(k).evaluate(*[np.array(b, float) for b in self.blocks(k, p)])[0])

    def residuals(self):
        """Pixel residual norm per observation, one array per landmark."""
        return [np.array([self.pixel_error(k, p) for k in ks]) for p, ks in enumerate(self.obs)]

    def calibration_priors(self, prob):
        keep = []
        for c in range(2):
            f0 = self.factory[c][:2].copy()
            keep.append(Prior(lambda x, f0=f0: np.array([(x[0] - f0[0]) / SIG_F, (x[1] - f0[1]) / SIG_F,
                                                         (x[0] - x[1] - f0[0] + f0[1]) / SIG_FXY]), [len(self.params[c])], 3))
            prob.add_residual_block(keep[-1], None, [self.params[c]])
        def centre(q, t):
            return -Rotation.from_quat(q).as_matrix().T @ t

        def baseline(q0, t0, q1, t1):
            return np.array([(np.linalg.norm(centre(q1, t1) - centre(q0, t0)) - self.base0) / SIG_BASE])
        keep.append(Prior(baseline, [4, 3, 4, 3], 1))
        prob.add_residual_block(keep[-1], None, [b for c in self.cam for b in (c.rotation.quat, c.translation)])
        return keep

    def build(self, loss, freeze_calib, weights, edges):
        prob, keep = pyceres.Problem(), []
        for p, ks in enumerate(self.obs):
            for k in ks:
                cov = None if not weights else np.eye(2) * (self.kp_size[k] / self.size_med) ** 2
                prob.add_residual_block(self.reproj(k, cov), loss, self.blocks(k, p))
        for i, m in enumerate(self.pre):
            prob.add_residual_block(pycolmap.PreintegratedImuMeasurementCost(m), None,
                                    [self.imu_from_rig.rotation.quat, self.imu_from_rig.translation, self.log_scale,
                                     self.gravity, self.pose[i].rotation.quat, self.pose[i].translation,
                                     self.state[i].data, self.pose[i + 1].rotation.quat, self.pose[i + 1].translation,
                                     self.state[i + 1].data])
        cov = np.diag([1e8] * 3 + [(ABS_A * np.sqrt(self.n * CHUNK_S / max(self.ts[-1], CHUNK_S))) ** 2] * 3
                      + [(ABS_G * np.sqrt(self.n)) ** 2] * 3)
        for s in self.state:
            prob.add_residual_block(pyceres.factors.NormalPrior(np.zeros(9), cov), None, [s.data])
        if not freeze_calib:  # constant blocks need no prior (and pyceres segfaults on an all-constant Python cost)
            keep = self.calibration_priors(prob)
        loop_cov = np.diag([SIG_R**2] * 3 + [SIG_T**2] * 3)
        for i, j, rel in edges:
            prob.add_residual_block(RELATIVE(loop_cov, rigid(rel)), pyceres.CauchyLoss(1.0),
                                    [self.pose[i].rotation.quat, self.pose[i].translation,
                                     self.pose[j].rotation.quat, self.pose[j].translation])
        for pose in self.pose:
            prob.set_manifold(pose.rotation.quat, pyceres.EigenQuaternionManifold())
        for c in self.cam:
            prob.set_manifold(c.rotation.quat, pyceres.EigenQuaternionManifold())
        prob.set_manifold(self.gravity, pyceres.SphereManifold(3))
        for b in (self.pose[0].rotation.quat, self.pose[0].translation, self.imu_from_rig.rotation.quat,
                  self.imu_from_rig.translation, self.log_scale):
            prob.set_parameter_block_constant(b)
        for c in range(2):
            size = len(self.params[c])
            prob.set_manifold(self.params[c], pyceres.SubsetManifold(size, list(range(2, size))))
            if freeze_calib:
                prob.set_parameter_block_constant(self.params[c])
        if freeze_calib:
            for c in self.cam:
                prob.set_parameter_block_constant(c.rotation.quat)
                prob.set_parameter_block_constant(c.translation)
        return prob, keep

    def solve(self, loss, freeze_calib=False, weights=False, edges=()):
        prob, keep = self.build(loss, freeze_calib, weights, edges)
        opts = pyceres.SolverOptions()
        opts.linear_solver_type = pyceres.LinearSolverType.SPARSE_SCHUR
        opts.max_num_iterations, opts.max_solver_time_in_seconds, opts.num_threads = ITERS, PASS_S, 2
        opts.update_state_every_iteration = True
        cb = RefinementCallback(self.pose, min_pose_change=(np.rad2deg(1e-7), 1e-5))
        opts.callbacks = [cb]
        summary = pyceres.SolverSummary()
        pyceres.solve(opts, prob, summary)
        del prob  # before the loss and the Python priors it points to (random segfault otherwise)
        return summary

    def drop_above(self, px):
        """Removes observations above px (kept in self.removed) and landmarks left with < 2."""
        res, drop = self.residuals(), 0
        for p in range(len(self.obs)):
            bad = res[p] > px
            self.removed[p], self.obs[p] = np.concatenate([self.removed[p], self.obs[p][bad]]), self.obs[p][~bad]
            drop += int(bad.sum())
        alive = [p for p in range(len(self.obs)) if len(self.obs[p]) >= 2]
        self.points, self.obs = [self.points[p] for p in alive], [self.obs[p] for p in alive]
        self.removed = [self.removed[p] for p in alive]
        return drop, len(alive)

    def world_from(self):
        return np.array([np.linalg.inv(mat(p.rotation.quat, p.translation)) for p in self.pose])


def run_passes(g, passes, edges, log):
    for k in range(passes):
        tic = time.perf_counter()
        if k == 0:
            s = g.solve(pyceres.HuberLoss(HUBER_PX), edges=edges)
            drop, alive = g.drop_above(DROP_PX)
            note = f"dropped={drop} landmarks={alive}"
        elif k == 1:
            med = np.median(np.concatenate(g.residuals()))
            g.scale = float(np.clip(1.4826 * med, *CAUCHY_RANGE))
            s = g.solve(pyceres.CauchyLoss(g.scale), edges=edges)
            note = f"cauchy_scale={g.scale:.3f}px"
        else:
            back = 0
            for p in range(len(g.obs)):
                if len(g.removed[p]):
                    ok = np.array([g.pixel_error(i, p) for i in g.removed[p]]) <= RECOVER_PX
                    g.obs[p] = np.concatenate([g.obs[p], g.removed[p][ok]])
                    back += int(ok.sum())
            s = g.solve(pyceres.CauchyLoss(getattr(g, "scale", 1.0)), freeze_calib=True, weights=True, edges=edges)
            note = f"recovered={back}"
        g.reintegrate()
        r = np.concatenate(g.residuals())
        log(f"[sd_ba] pass {k + 1} {note} obs={len(r)} reproj_med={np.median(r):.3f}px "
            f"cost {s.initial_cost:.4g} -> {s.final_cost:.4g} iterations={s.num_successful_steps + s.num_unsuccessful_steps} "
            f"termination={s.termination_type} wall={time.perf_counter() - tic:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    for name in ("data", "seq", "seed", "front", "out"):
        ap.add_argument(name)
    ap.add_argument("--edges")
    ap.add_argument("--factory", help="Aria factory record (default DATA/../factory/SEQ.factory.json)")
    ap.add_argument("--passes", type=int, default=3)
    args = ap.parse_args()
    tic = time.perf_counter()
    z = np.load(f"{args.front}.tracks.npz")
    ns = z["kf_ns"]
    seed = {int(r[0]): mat(r[4:8], r[1:4]) for r in np.loadtxt(args.seed)}
    world_from = np.array([seed[int(t)] for t in ns])
    if "model" not in z or str(z["model"]) != "pinhole":
        sys.exit(f"ba.py: {args.front}.tracks.npz is not a pinhole front (frontend.py)")
    cal = json.load(open(f"{args.data}/{args.seq}/pinhole_calibrations/{args.seq}.json"))
    imu = np.loadtxt(f"{args.data}/{args.seq}/asl/{args.seq}/aria/imu0/data.csv", delimiter=",", comments="#")
    imu = imu[(imu[:, 0] >= ns[0] - 2e8) & (imu[:, 0] <= ns[-1] + 2e8)]
    imu[:, 0] *= 1e-9  # columns: t, gyro xyz, accel xyz (ASL); the export ships raw samples
    imu = rectify(imu, json.load(open(args.factory or f"{args.data}/../factory/{args.seq}.factory.json")))
    g = Graph(ns, world_from, (z["kp_kf"], z["kp_cam"], z["kp_px"], z["kp_bear"], z["kp_size"], z["obs_track"], z["obs_kp"]),
              z["cam_from"], [cal[f"cam{c}"]["params"] for c in range(2)], imu)
    edges = []
    if args.edges:
        e, index = np.load(f"{args.edges}.npz"), {int(t): k for k, t in enumerate(ns)}
        edges = [(index[int(b)], index[int(a)], m) for a, b, m in zip(e["a_ns"], e["b_ns"], e["b_from_a"])]
    print(f"[sd_ba] model=pinhole keyframes={g.n} landmarks={len(g.points)} obs={sum(len(o) for o in g.obs)} imu_rows={len(imu)} "
          f"revisit_edges={len(edges)} arms={vars(args)} gravity0={np.round(g.gravity, 3).tolist()} setup={time.perf_counter() - tic:.0f}s",
          flush=True)
    run_passes(g, args.passes, edges, lambda s: print(s, flush=True))
    solved = g.world_from()
    moved = np.linalg.norm(solved[:, :3, 3] - world_from[:, :3, 3], axis=1)
    bias = np.array([np.asarray(s.data)[3:9] for s in g.state])
    with open(args.out, "w") as f:
        for t, m in zip(ns, solved):
            q = Rotation.from_matrix(m[:3, :3]).as_quat()
            f.write(f"{int(t)} " + " ".join(f"{v:.9f}" for v in (*m[:3, 3], *q)) + "\n")
    c0, c1 = (np.linalg.inv(mat(c.rotation.quat, c.translation))[:3, 3] for c in g.cam)
    turn = [np.degrees(Rotation.from_matrix(mat(c.rotation.quat, c.translation)[:3, :3] @ e[:3, :3].T).magnitude())
            for c, e in zip(g.cam, g.extrinsic0)]
    print(f"[sd_ba] moved_med={np.median(moved):.3f} moved_max={moved.max():.3f}m "
          f"focal_delta={[round(float(v), 3) for c in range(2) for v in g.params[c][:2] - g.factory[c][:2]]}px "
          f"baseline_delta={1e3 * (np.linalg.norm(c1 - c0) - g.base0):.3f}mm extrinsic_turn={np.round(turn, 3).tolist()}deg "
          f"cam0_shift={1e3 * np.linalg.norm(c0 - np.linalg.inv(g.extrinsic0[0])[:3, 3]):.1f}mm gravity={np.round(g.gravity, 4).tolist()} "
          f"ba_span={np.ptp(bias[:, :3], 0).max():.4f} bg_span={np.ptp(bias[:, 3:], 0).max():.2e} "
          f"wall={time.perf_counter() - tic:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
