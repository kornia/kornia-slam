use std::collections::VecDeque;
use std::str::FromStr;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};

use kornia_3d::camera::PinholeCamera;
use kornia_3d::pose::{Pose3d, TriangulationConfig};
use kornia_algebra::Vec3F64;
use kornia_factors::wheel_odometry::WheelOdomFactor;

use crate::features::{Descriptor, RBrief};
use crate::mapping::ba::online_calibration::OnlineCalibrationState;
use crate::mapping::ba::outlier_erase::{self, EraseReport};
use crate::mapping::ba::{
    LocalBaParams, local_window_for, run_local_ba_with, run_local_inertial_ba_calibrated,
    run_local_inertial_ba_with,
};
use crate::mapping::keyframe_mapping::{KeyframeGrowthPlan, KeyframeGrowthResult, grow_keyframe};
use crate::mapping::map::{BaSnapshot, BaUpdate, BaUpdateError, LocalBaMergeResult, Map};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LocalMappingMode {
    /// On the tracking thread, before the frame result is returned.
    Synchronous,
    /// On a background worker.
    #[default]
    Asynchronous,
}

impl FromStr for LocalMappingMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "sync" | "synchronous" => Ok(Self::Synchronous),
            "async" | "asynchronous" => Ok(Self::Asynchronous),
            _ => Err(format!(
                "invalid local-mapping mode '{value}'; expected sync or async"
            )),
        }
    }
}

pub struct KeyframeJob {
    pub imu_initialized: bool,
    pub imu_t_bc: Option<Pose3d>,
    pub gravity_world: Vec3F64,
    pub local_ba: LocalBaParams,
    /// PnP inliers the keyframe was tracked with, 0 when not tracked; selects
    /// [`LargeWindow`](crate::mapping::ba::LargeWindow).
    pub tracked_inliers: usize,
    /// Wheel factors local VI-BA adds, keyed by `Frame::idx`; empty without
    /// wheels. Visual-only BA ignores them.
    pub wheel_factors: Vec<WheelOdomFactor>,
}

impl KeyframeJob {
    /// The local-BA settings this job solves with: the large window applies
    /// to VI-BA only, as ORB-SLAM3's `LocalInertialBA`.
    fn ba_params(&self) -> LocalBaParams {
        if self.imu_initialized && self.local_ba.large_window_applies(self.tracked_inliers) {
            self.local_ba.large()
        } else {
            self.local_ba
        }
    }
}

fn capture_local_window(map: &Map, job: &KeyframeJob) -> BaSnapshot {
    map.ba_snapshot(&local_window_for(map, &job.ba_params(), []))
}

fn solve_snapshot(
    snapshot: BaSnapshot,
    camera: &PinholeCamera,
    job: &KeyframeJob,
    calibration: &OnlineCalibrationState,
) -> BaUpdate {
    let params = job.ba_params();
    if job.imu_initialized && params.online_calibration.is_enabled() {
        run_local_inertial_ba_calibrated(
            snapshot,
            camera,
            job.imu_t_bc,
            job.gravity_world,
            &job.wheel_factors,
            &[],
            &params,
            calibration,
        )
    } else if job.imu_initialized {
        run_local_inertial_ba_with(
            snapshot,
            camera,
            job.imu_t_bc,
            job.gravity_world,
            &job.wheel_factors,
            &[],
            &params,
        )
    } else {
        run_local_ba_with(snapshot, camera, &params)
    }
}

/// What became of the local-BA updates merged into the map since local mapping started.
///
/// An asynchronous solve still running when this is read is not counted yet, so two runs of the
/// same input can differ by the last one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct BaWritebackCounters {
    /// Updates merged into the map.
    pub ba_merges: u64,
    /// Updates refused, e.g. for a world frame that changed during the solve.
    pub ba_merges_refused: u64,
    /// Keyframe states written by merges, solved and carried to newer keyframes.
    pub ba_keyframes_corrected: u64,
    pub ba_keyframes_propagated: u64,
    pub ba_map_points_updated: u64,
    /// The outlier erase after each merge: links tested and unlinked, of the
    /// newest keyframe too, landmarks retired and links already gone.
    pub erase_tested: u64,
    pub erase_unlinked: u64,
    pub erase_tested_newest: u64,
    pub erase_unlinked_newest: u64,
    pub erase_landmarks_retired: u64,
    pub erase_stale_links: u64,
}

impl BaWritebackCounters {
    fn record(&mut self, merged: &Result<LocalBaMergeResult, BaUpdateError>) {
        let Ok(merged) = merged else {
            self.ba_merges_refused += 1;
            return;
        };
        let count = |n: usize| n as u64;
        let propagated = merged
            .keyframe_corrections
            .iter()
            .filter(|correction| correction.propagated)
            .count();
        self.ba_merges += 1;
        self.ba_keyframes_corrected += count(merged.keyframe_corrections.len() - propagated);
        self.ba_keyframes_propagated += count(propagated);
        self.ba_map_points_updated += count(merged.map_points_updated);
        let erase = &merged.erase;
        self.erase_tested += count(erase.tested);
        self.erase_unlinked += count(erase.unlinked);
        self.erase_tested_newest += count(erase.tested_newest);
        self.erase_unlinked_newest += count(erase.unlinked_newest);
        self.erase_landmarks_retired += count(erase.landmarks_retired);
        self.erase_stale_links += count(erase.stale_links);
    }
}

/// Locked only with no map guard held, so the worker and tracking never wait on each other
/// through it.
fn record_merge(
    counters: &Mutex<BaWritebackCounters>,
    merged: &Result<LocalBaMergeResult, BaUpdateError>,
) {
    counters
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .record(merged);
}

pub struct LocalMapping {
    backend: LocalMappingBackend,
}

enum LocalMappingBackend {
    Synchronous {
        map: Arc<Mutex<Map>>,
        camera: PinholeCamera,
        results: Mutex<Vec<LocalBaMergeResult>>,
        growth_results: Mutex<Vec<GrowthOutcome>>,
        /// The online calibration the next solve starts from; boxed, as it
        /// dwarfs the asynchronous variant.
        calibration: Box<Mutex<CarriedCalibration>>,
        ba_counters: Mutex<BaWritebackCounters>,
    },
    Asynchronous {
        handle: LocalMappingHandle,
        publication_gate: Arc<Mutex<()>>,
    },
}

/// The coordinator's writeback decision, shared by both backends.
///
/// Culling runs under the caller's map lock, immediately after an accepted
/// merge and before the result is published, so a completed result is never
/// observable ahead of its cleanup. A refused snapshot — one whose world epoch
/// no longer matches — publishes nothing and must therefore cull nothing; nor
/// does it erase the outliers its solve found.
fn merge_and_cull(
    map: &mut Map,
    mut update: BaUpdate,
) -> Result<LocalBaMergeResult, BaUpdateError> {
    let links = std::mem::take(&mut update.outlier_links);
    let tested = update.erase_tested;
    let mut merged = map.apply_ba_update(update)?;
    merged.erase = EraseReport {
        tested: tested.tested,
        tested_newest: tested.tested_newest,
        ..outlier_erase::erase(map, &links)
    };
    crate::mapping::culling::cull_landmarks(map);
    Ok(merged)
}

/// The online calibration estimate the worker carries, with the map's reset
/// count of the snapshots it was formed on.
#[derive(Debug, Default)]
struct CarriedCalibration {
    map_resets: u64,
    estimate: OnlineCalibrationState,
}

impl CarriedCalibration {
    /// The estimate a solve of `snapshot` starts from: after a reset the
    /// estimate of the old map would anchor the new one through its step
    /// prior, so the factory calibration. The count is the snapshot's, read
    /// with its capture, so a job made before a reset cannot carry it over.
    fn for_snapshot(&mut self, snapshot: &BaSnapshot) -> &OnlineCalibrationState {
        if snapshot.map_resets() != self.map_resets {
            *self = Self {
                map_resets: snapshot.map_resets(),
                estimate: OnlineCalibrationState::default(),
            };
        }
        &self.estimate
    }
}

/// [`merge_and_cull`], keeping the calibration estimate `update` carries only
/// if the merge is accepted, as the boundary prior is.
fn merge_keeping_calibration(
    map: &mut Map,
    mut update: BaUpdate,
    calibration: &mut OnlineCalibrationState,
) -> Result<LocalBaMergeResult, BaUpdateError> {
    let next = update.online_calibration.take();
    let merged = merge_and_cull(map, update);
    if merged.is_ok()
        && let Some(next) = next
    {
        *calibration = next;
    }
    merged
}

impl LocalMapping {
    pub fn new(mode: LocalMappingMode, map: Arc<Mutex<Map>>, camera: PinholeCamera) -> Self {
        let backend = match mode {
            LocalMappingMode::Synchronous => LocalMappingBackend::Synchronous {
                map,
                camera,
                results: Mutex::new(Vec::new()),
                growth_results: Mutex::new(Vec::new()),
                calibration: Box::default(),
                ba_counters: Mutex::default(),
            },
            LocalMappingMode::Asynchronous => {
                let publication_gate = Arc::new(Mutex::new(()));
                let handle = LocalMappingHandle::spawn(map, Arc::clone(&publication_gate), camera);
                LocalMappingBackend::Asynchronous {
                    handle,
                    publication_gate,
                }
            }
        };
        Self { backend }
    }

    pub fn publication_gate(&self) -> Option<Arc<Mutex<()>>> {
        match &self.backend {
            LocalMappingBackend::Asynchronous {
                publication_gate, ..
            } => Some(Arc::clone(publication_gate)),
            LocalMappingBackend::Synchronous { .. } => None,
        }
    }

    pub fn submit(&self, job: KeyframeJob) -> bool {
        match &self.backend {
            LocalMappingBackend::Synchronous {
                map,
                camera,
                results,
                calibration,
                ba_counters,
                ..
            } => {
                let snapshot = capture_local_window(
                    &map.lock().unwrap_or_else(|poisoned| poisoned.into_inner()),
                    &job,
                );
                let mut calibration = calibration
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let start = calibration.for_snapshot(&snapshot);
                let update = solve_snapshot(snapshot, camera, &job, start);
                // Cull under the same lock as the merge, so a completed result
                // is never observable before cleanup. A rejected snapshot culls
                // nothing.
                let merged = merge_keeping_calibration(
                    &mut map.lock().unwrap_or_else(|poisoned| poisoned.into_inner()),
                    update,
                    &mut calibration.estimate,
                );
                record_merge(ba_counters, &merged);
                if let Ok(result) = merged {
                    results
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .push(result);
                }
                true
            }
            LocalMappingBackend::Asynchronous { handle, .. } => handle.submit(job),
        }
    }

    /// Grows `job`'s keyframe: inline in synchronous mode, else queued to the
    /// worker ahead of any BA. A full queue or a stopped worker hands the job
    /// back.
    pub(crate) fn submit_growth(&self, job: GrowthJob) -> GrowthSubmission {
        match &self.backend {
            LocalMappingBackend::Synchronous {
                map,
                camera,
                growth_results,
                ..
            } => {
                let outcome = job.run(map, camera);
                growth_results
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push(outcome);
                GrowthSubmission::Accepted { queued: 0 }
            }
            LocalMappingBackend::Asynchronous { handle, .. } => handle.submit_growth(job),
        }
    }

    /// Blocks until no growth job is queued or running; returns at once in
    /// synchronous mode and once the worker has stopped.
    pub(crate) fn wait_for_growth(&self) {
        if let LocalMappingBackend::Asynchronous { handle, .. } = &self.backend {
            handle.wait_for_growth();
        }
    }

    /// Stops the worker as a panic in it would.
    #[cfg(test)]
    pub(crate) fn stop_worker_for_test(&self) {
        if let LocalMappingBackend::Asynchronous { handle, .. } = &self.backend {
            handle.stop();
        }
    }

    /// The growth finished since the last call, in submission order.
    pub(crate) fn drain_growth(&self) -> Vec<GrowthOutcome> {
        match &self.backend {
            LocalMappingBackend::Synchronous { growth_results, .. } => std::mem::take(
                &mut *growth_results
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
            ),
            LocalMappingBackend::Asynchronous { handle, .. } => handle.drain_growth(),
        }
    }

    /// Drops the queued growth and any result not yet drained, for a map that
    /// was cleared: their keyframes are gone.
    pub(crate) fn clear_growth(&self) {
        match &self.backend {
            LocalMappingBackend::Synchronous { growth_results, .. } => growth_results
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clear(),
            LocalMappingBackend::Asynchronous { handle, .. } => handle.clear_growth(),
        }
    }

    /// Always idle in synchronous mode, which grows and solves inside the call.
    #[cfg(test)]
    pub(crate) fn load(&self) -> MappingLoad {
        match &self.backend {
            LocalMappingBackend::Synchronous { .. } => MappingLoad::default(),
            LocalMappingBackend::Asynchronous { handle, .. } => handle.load(),
        }
    }

    /// Queues `result` as if a synchronous job had produced it.
    #[cfg(test)]
    pub(crate) fn push_result_for_test(&self, result: LocalBaMergeResult) {
        if let LocalMappingBackend::Synchronous { results, .. } = &self.backend {
            results
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(result);
        }
    }

    /// Tallies of the local-BA merges so far.
    pub fn ba_writeback_counters(&self) -> BaWritebackCounters {
        let counters = match &self.backend {
            LocalMappingBackend::Synchronous { ba_counters, .. } => ba_counters,
            LocalMappingBackend::Asynchronous { handle, .. } => &*handle.ba_counters,
        };
        *counters
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn drain_results(&self) -> Vec<LocalBaMergeResult> {
        match &self.backend {
            LocalMappingBackend::Synchronous { results, .. } => std::mem::take(
                &mut *results
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
            ),
            LocalMappingBackend::Asynchronous { handle, .. } => handle.drain_results(),
        }
    }
}

/// Most growth jobs the worker holds queued, and most it runs in a row while
/// a BA waits: past it tracking grows inline, so a worker slower than the
/// keyframe rate slows tracking instead of starving BA.
pub(crate) const MAX_QUEUED_GROWTH: usize = 4;

/// What became of a submitted [`GrowthJob`].
pub(crate) enum GrowthSubmission {
    /// Grown inline (synchronous mapping) or queued to the worker; `queued`
    /// jobs wait in the queue with it, 0 when synchronous.
    Accepted { queued: usize },
    /// The queue is full; the caller grows the job.
    Full(GrowthJob),
    /// The worker has stopped; the caller grows the job.
    Stopped(GrowthJob),
}

/// How the keyframe-growth queue of `keyframe_growth: Mapping` kept up.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct GrowthQueueCounters {
    /// Growth jobs accepted by local mapping.
    pub growth_queued: u64,
    /// Jobs refused by a full queue and grown on the tracking thread.
    pub growth_queue_full: u64,
    /// Most jobs waiting in the queue at once.
    pub growth_queue_max: u64,
    /// Most frames between a keyframe and the frame its growth came back on.
    pub growth_lag_frames_max: u64,
}

impl GrowthQueueCounters {
    pub(crate) fn record(&mut self, submission: &GrowthSubmission) {
        match submission {
            GrowthSubmission::Accepted { queued } => {
                self.growth_queued += 1;
                self.growth_queue_max = self.growth_queue_max.max(*queued as u64);
            }
            GrowthSubmission::Full(_) => self.growth_queue_full += 1,
            GrowthSubmission::Stopped(_) => {}
        }
    }

    pub(crate) fn note_lag(&mut self, frames: usize) {
        self.growth_lag_frames_max = self.growth_lag_frames_max.max(frames as u64);
    }
}

/// One keyframe's growth and forward fusion, queued by
/// [`KeyframeGrowth::Mapping`](crate::mapping::KeyframeGrowth::Mapping).
pub(crate) struct GrowthJob {
    pub plan: KeyframeGrowthPlan,
    pub match_config: <RBrief as Descriptor>::MatchConfig,
    pub triangulation_config: TriangulationConfig,
    pub min_baseline_ratio: f64,
}

impl GrowthJob {
    fn run(self, map: &Mutex<Map>, camera: &PinholeCamera) -> GrowthOutcome {
        let keyframe_idx = self.plan.keyframe_idx;
        let result = grow_keyframe(
            map,
            self.plan,
            camera,
            &self.match_config,
            &self.triangulation_config,
            self.min_baseline_ratio,
        );
        GrowthOutcome {
            keyframe_idx,
            result,
            generation: 0,
        }
    }
}

/// A finished [`GrowthJob`].
pub(crate) struct GrowthOutcome {
    pub keyframe_idx: usize,
    pub result: KeyframeGrowthResult,
    /// The queue generation it was submitted in; a reset discards the older ones.
    generation: u64,
}

/// Local mapping's load; the growth tests wait on it.
#[cfg(test)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct MappingLoad {
    /// A growth job is running or waits for the worker.
    pub busy: bool,
    /// Growth jobs the worker has finished since it started; only grows.
    pub growth_finished: u64,
    /// `growth_finished` when the worker first took a BA job.
    pub first_ba_after_growth: Option<u64>,
}

#[derive(Default)]
struct PendingState {
    latest: Option<KeyframeJob>,
    /// FIFO, drained before `latest`, so a keyframe grows before its BA.
    growth: VecDeque<GrowthJob>,
    growth_generation: u64,
    growing: bool,
    /// Growth jobs run in a row while `latest` waited.
    growth_while_ba_waits: usize,
    #[cfg(test)]
    growth_finished: u64,
    #[cfg(test)]
    first_ba_after_growth: Option<u64>,
    shutdown: bool,
}

#[derive(Default)]
struct PendingJob {
    state: Mutex<PendingState>,
    ready: Condvar,
    /// Signalled when a growth job finishes or the worker stops.
    growth_done: Condvar,
}

struct WorkerExit {
    pending: Arc<PendingJob>,
}

impl Drop for WorkerExit {
    fn drop(&mut self) {
        let mut state = self
            .pending
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.shutdown = true;
        state.latest = None;
        state.growth.clear();
        state.growing = false;
        self.pending.ready.notify_all();
        self.pending.growth_done.notify_all();
    }
}

struct LocalMappingHandle {
    pending: Arc<PendingJob>,
    ba_counters: Arc<Mutex<BaWritebackCounters>>,
    results: mpsc::Receiver<LocalBaMergeResult>,
    growth_results: mpsc::Receiver<GrowthOutcome>,
    join_handle: Option<JoinHandle<()>>,
}

impl LocalMappingHandle {
    fn spawn(
        map: Arc<Mutex<Map>>,
        publication_gate: Arc<Mutex<()>>,
        camera: PinholeCamera,
    ) -> Self {
        let pending = Arc::new(PendingJob::default());
        let worker_pending = Arc::clone(&pending);
        let ba_counters = Arc::new(Mutex::new(BaWritebackCounters::default()));
        let worker_ba_counters = Arc::clone(&ba_counters);
        let (result_sender, results) = mpsc::channel();
        let (growth_sender, growth_results) = mpsc::channel();

        let join_handle = thread::Builder::new()
            .name("kornia-local-mapping".into())
            .spawn(move || {
                let _worker_exit = WorkerExit {
                    pending: Arc::clone(&worker_pending),
                };
                // The online calibration the next solve starts from.
                let mut calibration = CarriedCalibration::default();
                loop {
                    let job = {
                        let mut state = worker_pending
                            .state
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        while state.latest.is_none() && state.growth.is_empty() && !state.shutdown {
                            state = worker_pending
                                .ready
                                .wait(state)
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                        }
                        if state.shutdown {
                            break;
                        }
                        // Growth runs ahead of BA, but not without end while a
                        // BA waits.
                        let ba_due = state.latest.is_some()
                            && (state.growth.is_empty()
                                || state.growth_while_ba_waits >= MAX_QUEUED_GROWTH);
                        if !ba_due && let Some(growth) = state.growth.pop_front() {
                            if state.latest.is_some() {
                                state.growth_while_ba_waits += 1;
                            }
                            state.growing = true;
                            Err((growth, state.growth_generation))
                        } else {
                            let Some(job) = state.latest.take() else {
                                continue;
                            };
                            state.growth_while_ba_waits = 0;
                            #[cfg(test)]
                            {
                                let finished = state.growth_finished;
                                state.first_ba_after_growth.get_or_insert(finished);
                            }
                            Ok(job)
                        }
                    };
                    let job = match job {
                        Ok(job) => job,
                        Err((growth, generation)) => {
                            // Map lock only, never the publication gate: the
                            // tracking thread holds the gate for a whole frame.
                            let outcome = GrowthOutcome {
                                generation,
                                ..growth.run(&map, &camera)
                            };
                            // Sent before the job counts as done, so a caller
                            // that waited for it finds its outcome.
                            let sent = growth_sender.send(outcome).is_ok();
                            {
                                let mut state = worker_pending
                                    .state
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                                state.growing = false;
                                #[cfg(test)]
                                {
                                    state.growth_finished += 1;
                                }
                            }
                            worker_pending.growth_done.notify_all();
                            if !sent {
                                break;
                            }
                            continue;
                        }
                    };

                    // The gate makes compound keyframe publication atomic to local
                    // mapping. The map lock is held only to copy the local window.
                    let snapshot = {
                        let _publication = publication_gate
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        capture_local_window(
                            &map.lock().unwrap_or_else(|poisoned| poisoned.into_inner()),
                            &job,
                        )
                    };

                    let start = calibration.for_snapshot(&snapshot);
                    let update = solve_snapshot(snapshot, &camera, &job, start);

                    // Merge is short and cannot interleave with keyframe publication
                    // or a world-frame transformation. Epoch mismatch rejects stale BA.
                    let should_stop = {
                        let _publication = publication_gate
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        let merged = merge_keeping_calibration(
                            &mut map.lock().unwrap_or_else(|poisoned| poisoned.into_inner()),
                            update,
                            &mut calibration.estimate,
                        );
                        record_merge(&worker_ba_counters, &merged);
                        merged.is_ok_and(|result| result_sender.send(result).is_err())
                    };
                    if should_stop {
                        break;
                    }
                }
            })
            .expect("failed to spawn local-mapping worker");

        Self {
            pending,
            ba_counters,
            results,
            growth_results,
            join_handle: Some(join_handle),
        }
    }

    fn submit_growth(&self, job: GrowthJob) -> GrowthSubmission {
        let mut state = self
            .pending
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.shutdown {
            return GrowthSubmission::Stopped(job);
        }
        if state.growth.len() >= MAX_QUEUED_GROWTH {
            return GrowthSubmission::Full(job);
        }
        state.growth.push_back(job);
        self.pending.ready.notify_one();
        GrowthSubmission::Accepted {
            queued: state.growth.len(),
        }
    }

    fn wait_for_growth(&self) {
        let mut state = self
            .pending
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while (state.growing || !state.growth.is_empty()) && !state.shutdown {
            state = self
                .pending
                .growth_done
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    #[cfg(test)]
    fn stop(&self) {
        self.pending
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .shutdown = true;
        self.pending.ready.notify_all();
    }

    fn drain_growth(&self) -> Vec<GrowthOutcome> {
        let generation = self
            .pending
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .growth_generation;
        self.growth_results
            .try_iter()
            .filter(|outcome| outcome.generation == generation)
            .collect()
    }

    fn clear_growth(&self) {
        let mut state = self
            .pending
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.growth.clear();
        state.growth_generation += 1;
    }

    #[cfg(test)]
    fn load(&self) -> MappingLoad {
        let state = self
            .pending
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        MappingLoad {
            busy: state.growing || !state.growth.is_empty(),
            growth_finished: state.growth_finished,
            first_ba_after_growth: state.first_ba_after_growth,
        }
    }

    /// Replaces any not-yet-started BA with the newest request.
    fn submit(&self, job: KeyframeJob) -> bool {
        let mut state = self
            .pending
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.shutdown {
            return false;
        }
        state.latest = Some(job);
        self.pending.ready.notify_one();
        true
    }

    fn drain_results(&self) -> Vec<LocalBaMergeResult> {
        self.results.try_iter().collect()
    }
}

impl Drop for LocalMappingHandle {
    fn drop(&mut self) {
        {
            let mut state = self
                .pending
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.shutdown = true;
            state.latest = None;
            state.growth.clear();
        }
        self.pending.ready.notify_one();

        if let Some(handle) = self.join_handle.take()
            && handle.join().is_err()
        {
            // A fault, not solver chatter: always reported, since a host's
            // panic hook may not write the panic itself to stderr.
            eprintln!("kornia-slam: local-mapping worker panicked; mapping had stopped");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use kornia_3d::camera::PinholeCamera;
    use kornia_algebra::Vec3F64;

    use super::{
        BaUpdateError, KeyframeJob, LocalBaParams, LocalMapping, LocalMappingBackend,
        LocalMappingMode,
    };
    use crate::mapping::map::{InertialAlignment, KeyframeVelocity, Map};
    use kornia_algebra::SO3F64;
    use kornia_sensors::imu::ImuBias;

    fn test_camera() -> PinholeCamera {
        PinholeCamera {
            fx: 200.0,
            fy: 200.0,
            cx: 320.0,
            cy: 240.0,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        }
    }

    fn visual_job() -> KeyframeJob {
        KeyframeJob {
            imu_initialized: false,
            imu_t_bc: None,
            gravity_world: Vec3F64::ZERO,
            local_ba: LocalBaParams::default(),
            tracked_inliers: 0,
            wheel_factors: Vec::new(),
        }
    }

    /// The large window is a VI-BA setting: a strongly tracked keyframe gets
    /// it only once the IMU is initialized, and a default job never does.
    #[test]
    fn a_strongly_tracked_inertial_job_solves_in_the_large_window() {
        use crate::mapping::ba::LargeWindow;
        let local_ba = LocalBaParams {
            large_window: LargeWindow::Enabled {
                min_tracked_inliers: 100,
                active_keyframes: 25,
                max_iterations: 4,
                initial_lambda: 1e-2,
            },
            ..LocalBaParams::default()
        };
        let job = |imu_initialized, tracked_inliers| KeyframeJob {
            imu_initialized,
            local_ba,
            tracked_inliers,
            ..visual_job()
        };
        assert_eq!(job(true, 101).ba_params(), local_ba.large());
        assert_eq!(job(true, 100).ba_params(), local_ba);
        assert_eq!(job(false, 101).ba_params(), local_ba);
        let default = KeyframeJob {
            imu_initialized: true,
            tracked_inliers: 10_000,
            ..visual_job()
        };
        assert_eq!(default.ba_params(), LocalBaParams::default());
    }

    /// An inertial job's wheel factors reach local VI-BA: one claiming 1 m
    /// between the two newest keyframes, 0.2 m apart, changes the solve.
    #[test]
    fn an_inertial_job_solves_with_its_wheel_factors() {
        use crate::mapping::ba::tests::cruise_map;
        use kornia_3d::pose::Pose3d;
        use kornia_algebra::Mat3F64;
        use kornia_factors::wheel_odometry::{WheelOdomFactor, WheelOdomMeasurement};
        use kornia_sensors::wheel::PlanarMotion;
        let gravity = Vec3F64::new(0.0, 9.81, 0.0);
        let ids: Vec<usize> = cruise_map(gravity, Vec3F64::ZERO, 5)
            .keyframes()
            .iter()
            .map(|kf| kf.frame.idx)
            .collect();
        let solved = |wheel_factors: Vec<WheelOdomFactor>| {
            let map = Arc::new(Mutex::new(cruise_map(gravity, Vec3F64::ZERO, 5)));
            let mapping = LocalMapping::new(
                LocalMappingMode::Synchronous,
                Arc::clone(&map),
                test_camera(),
            );
            assert!(mapping.submit(KeyframeJob {
                imu_initialized: true,
                gravity_world: gravity,
                wheel_factors,
                ..visual_job()
            }));
            map.lock().unwrap().state_fingerprint_for_test()
        };
        let motion = PlanarMotion {
            delta: [1.0, 0.0, 0.0],
            covariance: Mat3F64::from_diagonal(Vec3F64::new(1e-4, 1e-4, 1e-4)),
        };
        let factor = WheelOdomFactor::new(
            ids[3],
            ids[4],
            WheelOdomMeasurement::new(motion),
            Pose3d::IDENTITY,
            Pose3d::IDENTITY,
            None,
        );
        assert_ne!(solved(vec![factor]), solved(Vec::new()));
    }

    #[test]
    fn parses_local_mapping_modes_and_aliases() {
        assert_eq!(
            LocalMappingMode::from_str("sync").unwrap(),
            LocalMappingMode::Synchronous
        );
        assert_eq!(
            LocalMappingMode::from_str("synchronous").unwrap(),
            LocalMappingMode::Synchronous
        );
        assert_eq!(
            LocalMappingMode::from_str("async").unwrap(),
            LocalMappingMode::Asynchronous
        );
        assert_eq!(
            LocalMappingMode::from_str("asynchronous").unwrap(),
            LocalMappingMode::Asynchronous
        );
    }

    #[test]
    fn rejects_disabled_local_mapping_mode() {
        let error = LocalMappingMode::from_str("disabled").unwrap_err();
        assert!(error.contains("expected sync or async"));
    }

    #[test]
    fn synchronous_mode_finishes_the_job_before_submit_returns() {
        let mapping = LocalMapping::new(
            LocalMappingMode::Synchronous,
            Arc::new(Mutex::new(Map::new())),
            test_camera(),
        );

        assert!(mapping.publication_gate().is_none());
        assert!(mapping.submit(visual_job()));
        assert_eq!(mapping.drain_results().len(), 1);
    }

    #[test]
    fn asynchronous_mode_completes_the_job_on_the_worker() {
        let mapping = LocalMapping::new(
            LocalMappingMode::Asynchronous,
            Arc::new(Mutex::new(Map::new())),
            test_camera(),
        );

        assert!(mapping.publication_gate().is_some());
        assert!(mapping.submit(visual_job()));

        let LocalMappingBackend::Asynchronous { handle, .. } = &mapping.backend else {
            unreachable!("asynchronous mode selected the wrong backend");
        };
        handle
            .results
            .recv_timeout(Duration::from_secs(2))
            .expect("local-mapping worker did not publish a result");
    }

    /// A map holding one landmark that fails the culling policy, with a live
    /// association, so cleanup is observable.
    fn map_with_a_cullable_landmark() -> (Arc<Mutex<Map>>, usize) {
        use crate::features::{Features, RBrief};
        use crate::frame::Frame;
        use crate::mapping::map::{Keyframe, LandmarkSeed, ObservationKey};
        use kornia_3d::pose::Pose3d;
        use kornia_image::ImageSize;

        let mut map = Map::new();
        map.insert_keyframe(Keyframe::from_frame(Frame {
            idx: 0,
            features: Features {
                keypoints_xy: vec![[10.0, 10.0]],
                orientations: Some(vec![0.0]),
                descriptors: vec![RBrief([0u8; 32])],
                octaves: vec![0],
            },
            pose_world_to_cam: Pose3d::IDENTITY,
            image_size: ImageSize {
                width: 640,
                height: 480,
            },
            keypoint_colors: vec![[0; 3]],
            u_right: Vec::new(),
            depth: Vec::new(),
            keypoints_undist: Vec::new(),
            keypoints_raw: Vec::new(),
            rig: Default::default(),
        }))
        .unwrap();
        let doomed = map
            .insert_landmark(LandmarkSeed {
                position: Vec3F64::new(0.0, 0.0, 5.0),
                color: [0; 3],
                reference: ObservationKey {
                    keyframe_idx: 0,
                    feature_idx: 0,
                },
            })
            .unwrap();
        // Seen often, matched rarely: below the found-ratio threshold.
        map.set_tracking_stats_for_test(doomed, 10, 1);
        (Arc::new(Mutex::new(map)), doomed)
    }

    /// Culling runs under the same lock as the merge, so by the time a result
    /// is observable the retirement and its two-sided cleanup have happened.
    #[test]
    fn synchronous_completion_implies_cleanup_is_already_done() {
        let (map, doomed) = map_with_a_cullable_landmark();
        let mapping = LocalMapping::new(
            LocalMappingMode::Synchronous,
            Arc::clone(&map),
            test_camera(),
        );

        assert!(mapping.submit(visual_job()));
        assert_eq!(mapping.drain_results().len(), 1);

        let map = map.lock().unwrap();
        assert!(map.map_points()[doomed].culled, "retired before completion");
        // Retirement is logical: the landmark keeps its records.
        assert!(map.map_points()[doomed].is_observed_by(0));
        assert_eq!(
            map.get_keyframe(0).unwrap().map_point(0),
            None,
            "the keyframe side was cleaned up too"
        );
    }

    #[test]
    fn asynchronous_completion_implies_cleanup_is_already_done() {
        let (map, doomed) = map_with_a_cullable_landmark();
        let mapping = LocalMapping::new(
            LocalMappingMode::Asynchronous,
            Arc::clone(&map),
            test_camera(),
        );

        assert!(mapping.submit(visual_job()));
        let LocalMappingBackend::Asynchronous { handle, .. } = &mapping.backend else {
            unreachable!("asynchronous mode selected the wrong backend");
        };
        handle
            .results
            .recv_timeout(Duration::from_secs(2))
            .expect("local-mapping worker did not publish a result");

        let map = map.lock().unwrap();
        assert!(map.map_points()[doomed].culled);
        assert_eq!(map.get_keyframe(0).unwrap().map_point(0), None);
    }

    /// An epoch-rejected snapshot publishes nothing, so it must not cull
    /// either — the live map is left exactly as it was.
    /// Through the coordinator's own decision, not `apply_ba_update`
    /// directly: a test that bypassed `merge_and_cull` would pass even if the
    /// worker culled after every refused merge.
    #[test]
    fn the_coordinator_does_not_cull_after_a_refused_merge() {
        let (map, doomed) = map_with_a_cullable_landmark();
        let snapshot = map.lock().unwrap().full_ba_snapshot().into_update();
        // Advance the world frame through a valid public correction, so the
        // snapshot belongs to an older epoch. Raw scale/rotation are private
        // precisely because they leave geometry stale.
        map.lock()
            .unwrap()
            .apply_inertial_alignment(InertialAlignment {
                scale: 2.0,
                rotation: SO3F64::IDENTITY,
                keyframe_velocities: vec![KeyframeVelocity {
                    keyframe_idx: 0,
                    velocity_world: Vec3F64::ZERO,
                }],
                bias: ImuBias::default(),
            })
            .expect("a valid alignment advances the world epoch");

        let merged = super::merge_and_cull(&mut map.lock().unwrap(), snapshot);

        assert!(
            matches!(merged, Err(BaUpdateError::ObsoleteWorldFrame)),
            "an older-epoch snapshot is refused"
        );
        let map = map.lock().unwrap();
        assert!(!map.map_points()[doomed].culled, "no cull after a refusal");
        assert_eq!(map.get_keyframe(0).unwrap().map_point(0), Some(doomed));
    }

    /// A refused merge, silent before, is counted; an accepted one adds its
    /// erase report.
    #[test]
    fn ba_writeback_counters_tally_merges_refusals_and_erases() {
        use super::BaWritebackCounters;
        use crate::mapping::ba::outlier_erase::{ErasedTested, OutlierLink};
        use crate::mapping::map::ObservationKey;

        let (map, doomed) = map_with_a_cullable_landmark();
        let mut update = map.lock().unwrap().full_ba_snapshot().into_update();
        update.outlier_links = vec![OutlierLink {
            key: ObservationKey {
                keyframe_idx: 0,
                feature_idx: 0,
            },
            landmark: doomed,
            newest: true,
        }];
        update.erase_tested = ErasedTested {
            tested: 3,
            tested_newest: 1,
        };
        let mut counters = BaWritebackCounters::default();
        let merged = super::merge_and_cull(&mut map.lock().unwrap(), update);
        let corrected = merged.as_ref().unwrap().keyframe_corrections.len() as u64;
        let points = merged.as_ref().unwrap().map_points_updated as u64;
        counters.record(&merged);
        counters.record(&Err(BaUpdateError::ObsoleteWorldFrame));

        assert_eq!(
            counters,
            BaWritebackCounters {
                ba_merges: 1,
                ba_merges_refused: 1,
                ba_keyframes_corrected: corrected,
                ba_map_points_updated: points,
                erase_tested: 3,
                erase_unlinked: 1,
                erase_tested_newest: 1,
                erase_unlinked_newest: 1,
                erase_landmarks_retired: 1,
                ..Default::default()
            }
        );
    }

    #[test]
    fn ba_writeback_counters_count_merges_in_both_modes() {
        for mode in [
            LocalMappingMode::Synchronous,
            LocalMappingMode::Asynchronous,
        ] {
            let mapping = LocalMapping::new(mode, Arc::new(Mutex::new(Map::new())), test_camera());
            assert!(mapping.submit(visual_job()));
            if let LocalMappingBackend::Asynchronous { handle, .. } = &mapping.backend {
                // Counted before the result is sent.
                handle
                    .results
                    .recv_timeout(Duration::from_secs(2))
                    .expect("local-mapping worker did not publish a result");
            }
            assert_eq!(mapping.ba_writeback_counters().ba_merges, 1, "{mode:?}");
        }
    }

    /// The outliers a refused update found are not erased either.
    #[test]
    fn the_coordinator_does_not_erase_after_a_refused_merge() {
        use crate::mapping::ba::outlier_erase::OutlierLink;
        use crate::mapping::map::ObservationKey;

        let (map, doomed) = map_with_a_cullable_landmark();
        let mut update = map.lock().unwrap().full_ba_snapshot().into_update();
        update.outlier_links = vec![OutlierLink {
            key: ObservationKey {
                keyframe_idx: 0,
                feature_idx: 0,
            },
            landmark: doomed,
            newest: true,
        }];
        map.lock()
            .unwrap()
            .apply_inertial_alignment(InertialAlignment {
                scale: 2.0,
                rotation: SO3F64::IDENTITY,
                keyframe_velocities: vec![KeyframeVelocity {
                    keyframe_idx: 0,
                    velocity_world: Vec3F64::ZERO,
                }],
                bias: ImuBias::default(),
            })
            .expect("a valid alignment advances the world epoch");

        let merged = super::merge_and_cull(&mut map.lock().unwrap(), update);

        assert!(matches!(merged, Err(BaUpdateError::ObsoleteWorldFrame)));
        let map = map.lock().unwrap();
        assert_eq!(map.get_keyframe(0).unwrap().map_point(0), Some(doomed));
        assert!(map.map_points()[doomed].is_observed_by(0));
    }

    /// The worker keeps the calibration estimate a solve carries only when its
    /// merge is accepted, as it keeps the boundary prior.
    #[test]
    fn the_calibration_estimate_is_kept_only_after_an_accepted_merge() {
        use crate::mapping::ba::calibration_states::{Calibration, Layout};
        use crate::mapping::ba::online_calibration::{
            OnlineCalibrationConfig, OnlineCalibrationState, RotationSlicePrior,
        };

        let config = OnlineCalibrationConfig {
            camera_rotation: Some(RotationSlicePrior {
                step_sigma_deg: 0.05,
                value_sigma_deg: 1.0,
            }),
            ..OnlineCalibrationConfig::default()
        };
        let solved = OnlineCalibrationState::default().advanced(
            &config,
            &Layout::online(&config, 1),
            &Calibration {
                values: vec![0.01, 0.0, 0.0],
            },
            false,
        );
        let (map, _) = map_with_a_cullable_landmark();
        let carrying = || {
            let mut update = map.lock().unwrap().full_ba_snapshot().into_update();
            update.online_calibration = Some(solved.clone());
            update
        };
        let refused = carrying();
        map.lock()
            .unwrap()
            .apply_inertial_alignment(InertialAlignment {
                scale: 2.0,
                rotation: SO3F64::IDENTITY,
                keyframe_velocities: vec![KeyframeVelocity {
                    keyframe_idx: 0,
                    velocity_world: Vec3F64::ZERO,
                }],
                bias: ImuBias::default(),
            })
            .expect("a valid alignment advances the world epoch");
        let mut calibration = OnlineCalibrationState::default();
        let merged =
            super::merge_keeping_calibration(&mut map.lock().unwrap(), refused, &mut calibration);
        assert!(matches!(merged, Err(BaUpdateError::ObsoleteWorldFrame)));
        assert_eq!(calibration, OnlineCalibrationState::default());

        let accepted = carrying();
        let merged =
            super::merge_keeping_calibration(&mut map.lock().unwrap(), accepted, &mut calibration);
        assert!(merged.is_ok());
        assert_eq!(calibration, solved);
    }

    /// The synchronous worker's estimate after each job, as `solves()`; a
    /// `true` notes a tracking reset on the map before that job.
    fn solves_after(jobs: Vec<(bool, KeyframeJob)>) -> Vec<usize> {
        use crate::mapping::ba::tests::cruise_map;
        let gravity = Vec3F64::new(0.0, 9.81, 0.0);
        let map = Arc::new(Mutex::new(cruise_map(gravity, Vec3F64::ZERO, 5)));
        let mapping = LocalMapping::new(
            LocalMappingMode::Synchronous,
            Arc::clone(&map),
            test_camera(),
        );
        jobs.into_iter()
            .map(|(reset, job)| {
                if reset {
                    map.lock().unwrap().note_reset();
                }
                assert!(mapping.submit(job));
                let LocalMappingBackend::Synchronous { calibration, .. } = &mapping.backend else {
                    unreachable!("a synchronous worker");
                };
                calibration.lock().unwrap().estimate.solves()
            })
            .collect()
    }

    /// Each job starts from the estimate the previous accepted solve left, and
    /// a job whose snapshot follows a reset from the factory calibration, even
    /// one made before the reset.
    #[test]
    fn the_worker_hands_the_estimate_to_the_next_job_until_a_reset() {
        use crate::mapping::ba::tests::rotation_state;
        let job = || KeyframeJob {
            imu_initialized: true,
            gravity_world: Vec3F64::new(0.0, 9.81, 0.0),
            local_ba: LocalBaParams {
                online_calibration: rotation_state(),
                ..LocalBaParams::default()
            },
            ..visual_job()
        };
        assert_eq!(
            solves_after(vec![(false, job()), (false, job()), (true, job())]),
            [1, 2, 1]
        );
    }

    /// An accepted merge erases the listed links before the cull, and reports
    /// it with the solve's tested counts.
    #[test]
    fn the_coordinator_erases_after_an_accepted_merge() {
        use crate::mapping::ba::outlier_erase::{ErasedTested, OutlierLink};
        use crate::mapping::map::ObservationKey;

        let (map, doomed) = map_with_a_cullable_landmark();
        let mut update = map.lock().unwrap().full_ba_snapshot().into_update();
        update.outlier_links = vec![OutlierLink {
            key: ObservationKey {
                keyframe_idx: 0,
                feature_idx: 0,
            },
            landmark: doomed,
            newest: true,
        }];
        update.erase_tested = ErasedTested {
            tested: 3,
            tested_newest: 1,
        };

        let merged = super::merge_and_cull(&mut map.lock().unwrap(), update).unwrap();

        assert_eq!(
            (
                merged.erase.tested,
                merged.erase.tested_newest,
                merged.erase.unlinked,
                merged.erase.unlinked_newest,
                merged.erase.landmarks_retired,
            ),
            (3, 1, 1, 1, 1)
        );
        let map = map.lock().unwrap();
        assert_eq!(map.get_keyframe(0).unwrap().map_point(0), None);
        assert!(map.map_points()[doomed].culled);
    }

    /// A malformed result is refused at the same seam, and a refusal must not
    /// cull: the coordinator publishes nothing, so it cleans up nothing.
    #[test]
    fn the_coordinator_does_not_cull_after_an_invalid_numerical_update() {
        let (map, doomed) = map_with_a_cullable_landmark();
        let mut update = map.lock().unwrap().full_ba_snapshot().into_update();
        update.map_points[doomed].x = f64::NAN;

        let merged = super::merge_and_cull(&mut map.lock().unwrap(), update);

        assert_eq!(
            merged.unwrap_err(),
            BaUpdateError::NonFiniteLandmark {
                landmark_idx: doomed
            },
        );
        let map = map.lock().unwrap();
        assert!(
            !map.map_points()[doomed].culled,
            "an invalid update must not cull"
        );
        assert_eq!(map.get_keyframe(0).unwrap().map_point(0), Some(doomed));
    }

    /// The same seam on the accepting side: an accepted merge culls, even when
    /// it published no numerical change.
    #[test]
    fn the_coordinator_culls_after_an_accepted_merge() {
        let (map, doomed) = map_with_a_cullable_landmark();
        let snapshot = map.lock().unwrap().full_ba_snapshot().into_update();

        let merged = super::merge_and_cull(&mut map.lock().unwrap(), snapshot);

        assert!(merged.is_ok(), "a current-epoch snapshot is accepted");
        assert_eq!(
            merged.expect("accepted").map_points_updated,
            0,
            "nothing moved, so the merge published no change"
        );
        let map = map.lock().unwrap();
        assert!(
            map.map_points()[doomed].culled,
            "culling still runs after an accepted no-op merge"
        );
        assert_eq!(map.get_keyframe(0).unwrap().map_point(0), None);
    }
}
