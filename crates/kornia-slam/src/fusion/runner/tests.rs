use super::*;
use crate::planar::world::{Normal, World, motion, steps_along};

/// A run of a robot in a [`World`].
struct Drive {
    world: World,
    runner: FusionRunner,
    truth: PlanarMotion,
    noise: Normal,
    time: f64,
    /// What the wheels count per metre while `y` is below 1, and per radian.
    /// Elsewhere the floor does not slip: a slip all around a ring cancels.
    scale: [f64; 2],
    searches: Vec<(KeyframeId, LoopSearch)>,
    corrections: Vec<Correction>,
    last: Option<FusionUpdate>,
    /// Where each keyframe really was.
    keyframe_truths: Vec<Pose3d>,
    /// What the wheels counted since the last scan.
    unseen: PlanarMotion,
}

const WHEEL_METRES: f64 = 0.04;
const WHEEL_RADIANS: f64 = 0.03;

impl Drive {
    fn new(world: World, start: [f64; 3], config: FusionConfig) -> Self {
        Self {
            world,
            runner: FusionRunner::new(config).unwrap(),
            truth: motion(start, 0.0, 0.0),
            noise: Normal(5),
            time: 0.0,
            scale: [1.05, 1.02],
            searches: Vec::new(),
            corrections: Vec::new(),
            last: None,
            keyframe_truths: Vec::new(),
            unseen: PlanarMotion::IDENTITY,
        }
    }

    /// Drives on without a scan.
    fn roll(&mut self, step: [f64; 3]) {
        self.truth = self.truth.compose(&motion(step, 0.0, 0.0));
        self.time += 0.1;
        let slips = self.truth.delta[1] < 1.0;
        let metres = if slips { self.scale[0] } else { 1.0 };
        let wheels = [step[0] * metres, 0.0, step[2] * self.scale[1]];
        let metres = WHEEL_METRES * step[0].abs().sqrt() + 1e-4;
        let radians = WHEEL_RADIANS * (step[2].abs() + 0.3 * step[0].abs()).sqrt() + 1e-4;
        self.unseen = self.unseen.compose(&motion(wheels, metres, radians));
    }

    fn scan(&mut self, step: [f64; 3]) {
        self.roll(step);
        let scan = self
            .world
            .scan(self.truth.delta, self.time, 0.01, &mut self.noise);
        let wheels = std::mem::replace(&mut self.unseen, PlanarMotion::IDENTITY);
        self.last = Some(self.runner.process_scan(&scan, &wheels).unwrap());
        let made = self.runner.scans().last();
        let made = made.map_or(0, |scan| scan.id.index as usize + 1);
        if made > self.keyframe_truths.len() {
            self.keyframe_truths.push(self.truth.delta_pose());
        }
        assert_eq!(made, self.keyframe_truths.len());
    }

    /// Distance of the worst accepted loop from the truth, never from the
    /// solved graph: a false loop would fold that until it agrees.
    fn worst_loop(&self) -> f64 {
        let mut worst = 0.0f64;
        for (_, search) in &self.searches {
            if let LoopSearch::Closed(found) = search {
                let truth = |id: KeyframeId| self.keyframe_truths[id.index as usize];
                let (from, to) = (truth(found.edge.from), truth(found.edge.to));
                let relative = from.inverse().compose(&to);
                worst = worst.max(distance(&found.edge.relative, &relative));
            }
        }
        worst
    }

    fn close_loops(&mut self) {
        let Some(task) = self.runner.loop_task() else {
            return;
        };
        let result = task.run().unwrap();
        self.searches.extend(result.searches.iter().copied());
        self.corrections.extend(self.runner.apply(result).unwrap());
    }

    fn follow(&mut self, corners: &[[f64; 2]]) {
        for step in steps_along(corners, 0.25, 0.2) {
            self.scan(step);
            self.close_loops();
        }
    }

    /// Drives on until a loop is found, and does not apply it.
    fn until_loop(&mut self, corners: &[[f64; 2]]) -> LoopResult {
        for step in steps_along(corners, 0.25, 0.2) {
            self.scan(step);
            let result = self.runner.loop_task().map(|task| task.run().unwrap());
            if let Some(result) = result.filter(|result| result.solved.is_some()) {
                return result;
            }
        }
        panic!("no loop");
    }

    /// Distance of the base, after the last correction, from `truth`.
    fn pose_error(&self, truth: &Pose3d) -> f64 {
        (self.runner.pose.translation - truth.translation).length()
    }

    fn closed(&self) -> usize {
        let closed = |s: &&(KeyframeId, LoopSearch)| matches!(s.1, LoopSearch::Closed(_));
        self.searches.iter().filter(closed).count()
    }
}

/// A bare corridor 2 m wide around a block.
fn ring() -> World {
    World::default()
        .with_box([-1.0, -1.0], [25.0, 9.0])
        .with_box([1.0, 1.0], [23.0, 7.0])
}

const RING: [[f64; 2]; 6] = [
    [0.0, 0.0],
    [24.0, 0.0],
    [24.0, 8.0],
    [0.0, 8.0],
    [0.0, 0.0],
    [6.0, 0.0],
];

/// Two rooms alike to the last chair, side by side on a corridor, seen in the
/// same order from the same places.
fn two_rooms(apart: f64) -> World {
    let mut world = World::default()
        .with_wall([-2.0, -1.5], [apart + 8.0, -1.5])
        .with_wall([-2.0, -1.5], [-2.0, 0.5])
        .with_wall([apart + 8.0, -1.5], [apart + 8.0, 0.5])
        .with_wall([-2.0, 0.5], [2.0, 0.5])
        .with_wall([3.0, 0.5], [apart + 2.0, 0.5])
        .with_wall([apart + 3.0, 0.5], [apart + 8.0, 0.5]);
    for x in [0.0, apart] {
        world = world
            .with_wall([x, 0.5], [x, 5.0])
            .with_wall([x, 5.0], [x + 6.0, 5.0])
            .with_wall([x + 6.0, 5.0], [x + 6.0, 0.5])
            .with_box([x + 0.4, 3.0], [x + 1.4, 3.6])
            .with_box([x + 4.2, 1.2], [x + 4.6, 2.4])
            .with_box([x + 3.6, 4.4], [x + 5.0, 5.0]);
    }
    world
}

fn tour_of(x: f64) -> [[f64; 2]; 6] {
    [
        [x + 2.5, -0.5],
        [x + 2.5, 2.2],
        [x + 3.2, 3.4],
        [x + 1.8, 2.2],
        [x + 2.5, 1.2],
        [x + 2.5, -0.5],
    ]
}

fn without_loops() -> FusionConfig {
    FusionConfig {
        loops: None,
        ..Default::default()
    }
}

#[test]
fn a_ring_corridor_is_closed() {
    let start = [0.0; 3];
    let mut open = Drive::new(ring(), start, without_loops());
    open.follow(&RING);
    let mut drive = Drive::new(ring(), start, FusionConfig::default());
    drive.follow(&RING);
    let truth = drive.truth.delta_pose();
    let (before, after) = (open.pose_error(&truth), drive.pose_error(&truth));
    println!(
        "ring: {before:.3} m without loops, {after:.4} m with {} loops, {:?}",
        drive.closed(),
        drive.corrections.first()
    );
    assert!(before > 0.15, "the drift is only {before} m");
    assert!(drive.closed() > 0);
    assert!(after <= 0.05, "{after} m");
    assert!(drive.worst_loop() < 0.1, "{}", drive.worst_loop());
}

#[test]
fn two_rooms_alike_close_no_loop() {
    let start = [2.5, -0.5, 0.0];
    let mut corners = tour_of(0.0).to_vec();
    corners.extend(tour_of(7.0));
    let mut drive = Drive::new(two_rooms(7.0), start, FusionConfig::default());
    drive.follow(&corners);
    let mut open = Drive::new(two_rooms(7.0), start, without_loops());
    open.follow(&corners);
    let start = motion(start, 0.0, 0.0).delta_pose();
    let truth = start.inverse().compose(&drive.truth.delta_pose());
    println!(
        "two rooms: {:.3} m without loops, {:.3} m with {}, worst loop {:.3} m",
        open.pose_error(&truth),
        drive.pose_error(&truth),
        drive.closed(),
        drive.worst_loop()
    );
    let room = |id: KeyframeId| drive.keyframe_truths[id.index as usize].translation.x > 5.0;
    let in_second = drive.searches.iter().filter(|(id, _)| room(*id)).count();
    assert!(in_second > 20);
    for (id, search) in &drive.searches {
        if let LoopSearch::Closed(found) = search {
            assert_eq!(room(found.edge.from), room(*id), "{id:?} {found:?}");
        }
    }
    assert!(drive.worst_loop() < 0.02, "{}", drive.worst_loop());
}

fn distance(a: &Pose3d, b: &Pose3d) -> f64 {
    (a.translation - b.translation).length()
}

/// The solve runs on another thread while scans go on: what came meanwhile
/// moves with the rest, and the motion between two scans stays as it was.
#[test]
fn a_correction_that_comes_late_moves_the_newer_keyframes_too() {
    let mut drive = Drive::new(ring(), [0.0; 3], FusionConfig::default());
    let mut late = None;
    for step in steps_along(&RING, 0.25, 0.2) {
        drive.scan(step);
        if let Some((_, waited)) = &mut late {
            *waited += 1;
            if *waited == 8 {
                break;
            }
        } else if let Some(task) = drive.runner.loop_task() {
            let result = std::thread::spawn(|| task.run()).join().unwrap().unwrap();
            late = result.solved.is_some().then_some((result, 0));
        }
    }
    let known = late
        .as_ref()
        .unwrap()
        .0
        .solved
        .as_ref()
        .unwrap()
        .poses
        .len();
    let before = drive.runner.keyframes().to_vec();
    assert!(before.len() > known + 2, "nothing came meanwhile");
    let last = drive.last.unwrap();
    let correction = drive.runner.apply(late.unwrap().0).unwrap().unwrap();
    assert!(correction.closed == 1 && correction.shift > 0.05);
    assert!(correction.largest_shift >= 0.9 * correction.shift);
    let after = drive.runner.keyframes();
    for pair in (known - 1..before.len()).collect::<Vec<_>>().windows(2) {
        let step =
            |poses: &[(KeyframeId, Pose3d)]| poses[pair[0]].1.inverse().compose(&poses[pair[1]].1);
        assert!(distance(&step(&before), &step(after)) < 1e-9);
    }
    let moved = after[known - 1].1.compose(&before[known - 1].1.inverse());
    assert!(distance(&moved.compose(&last.pose), &drive.runner.pose) < 1e-9);
    assert!((distance(&last.pose, &drive.runner.pose) - correction.shift).abs() < 1e-9);

    drive.scan([0.05, 0.0, 0.0]);
    let next = drive.last.unwrap();
    assert!(distance(&next.pose, &drive.runner.pose) < 1e-12);
    assert!(distance(&next.pose, &moved.compose(&last.pose)) < 0.1);
    let odometry = drive.runner.odometry.delta_pose();
    assert!(distance(&next.map_from_odom.compose(&odometry), &next.pose) < 1e-9);
}

/// Each late correction turns the newer keyframes by one more product of
/// rotations, and the next one starts from them: the rounding must not add up.
#[test]
fn many_late_corrections_leave_the_poses_rigid() {
    let start = [2.5, -0.5, 0.0];
    let config = FusionConfig {
        loop_spacing: 0.0,
        ..Default::default()
    };
    let mut drive = Drive::new(two_rooms(7.0), start, config);
    let mut late: Option<(LoopResult, usize)> = None;
    let mut corrections = 0;
    for step in (0..8).flat_map(|_| steps_along(&tour_of(0.0), 0.25, 0.2)) {
        drive.scan(step);
        late = match late {
            Some((result, 5)) => {
                corrections += usize::from(drive.runner.apply(result).unwrap().is_some());
                None
            }
            Some((result, waited)) => Some((result, waited + 1)),
            None => drive.runner.loop_task().map(|t| (t.run().unwrap(), 0)),
        };
    }
    // Without the cleaning the graph refuses the poses of the twentieth.
    assert!(corrections >= 22, "only {corrections}");
    let poses = drive.runner.keyframes().iter().map(|k| k.1);
    let worst = poses.map(|p| p.rotation_defect()).fold(0.0, f64::max);
    assert!(worst < 1e-13, "{worst:e} after {corrections}");
}

#[test]
fn a_result_that_cannot_be_applied_moves_nothing() {
    let mut drive = Drive::new(ring(), [0.0; 3], FusionConfig::default());
    drive.follow(&[[0.0, 0.0], [1.0, 0.0]]);
    let before = drive.runner.keyframes().to_vec();
    assert!(before.len() > 2);
    let mut poses = before.clone();
    poses[0].1.translation.x += 0.1;
    poses[1].1.rotation *= 1.1;
    let result = LoopResult {
        searches: Vec::new(),
        solved: Some(Solved {
            poses,
            closed: None,
            dropped: Vec::new(),
            retired: Vec::new(),
            iterations: 1,
        }),
        state: Arc::clone(&drive.runner.state),
    };
    let refused = drive.runner.apply(result).unwrap_err();
    let id = before[1].0;
    assert!(
        matches!(refused, FusionError::Graph(GraphError::InvalidPose(i)) if i == id),
        "{refused}"
    );
    assert_eq!(drive.runner.keyframes()[0].1, before[0].1);
}

#[test]
fn a_result_is_applied_once_and_to_its_own_runner() {
    let mut drive = Drive::new(ring(), [0.0; 3], FusionConfig::default());
    let result = drive.until_loop(&RING);
    let mut other = Drive::new(ring(), [0.0; 3], without_loops());
    other.follow(&RING);
    let before = other.runner.keyframes().to_vec();
    assert!(before.len() >= drive.runner.keyframes().len());
    assert_eq!(other.runner.apply(result.clone()).unwrap(), None);
    assert_eq!(other.runner.keyframes(), before);

    let correction = drive.runner.apply(result.clone()).unwrap().unwrap();
    assert_eq!((correction.closed, correction.dropped), (1, 0));
    let edges = drive.runner.graph().edges().count();
    assert_eq!(drive.runner.apply(result).unwrap(), None);
    assert_eq!(drive.runner.graph().edges().count(), edges);
}

#[test]
fn a_loop_that_a_solve_dropped_leaves_the_graph() {
    let mut drive = Drive::new(ring(), [0.0; 3], FusionConfig::default());
    drive.follow(&[[0.0, 0.0], [1.0, 0.0]]);
    let wrong = edge(0, 2, on_line(5.0), EdgeKind::Loop);
    let graph = Arc::make_mut(&mut drive.runner.graph);
    let wrong = graph.add_edge(wrong, EdgeKernel::LEAST_SQUARES).unwrap();
    let result = LoopResult {
        searches: Vec::new(),
        solved: Some(Solved {
            poses: drive.runner.keyframes().to_vec(),
            closed: None,
            dropped: vec![wrong],
            retired: Vec::new(),
            iterations: 1,
        }),
        state: Arc::clone(&drive.runner.state),
    };
    let correction = drive.runner.apply(result).unwrap().unwrap();
    assert_eq!((correction.closed, correction.dropped), (0, 1));
    assert!(drive.runner.graph().edges().all(|(id, _)| id != wrong));
}

/// A task over a chain of keyframes 1 m apart on a line, without scans.
fn task_on_a_line(nodes: usize) -> LoopTask {
    let mut graph = PoseGraph::new(Manifold::Planar).unwrap();
    for i in 0..nodes {
        graph.add_keyframe(id(i), on_line(i as f64)).unwrap();
        if i > 0 {
            let step = edge(i - 1, i, on_line(1.0), EdgeKind::Odometry);
            graph.add_edge(step, EdgeKernel::LEAST_SQUARES).unwrap();
        }
    }
    LoopTask {
        closer: LoopCloser::new(LoopConfig::default(), 0.01, 0.03).unwrap(),
        from: 0,
        held: Vec::new(),
        graph: Arc::new(graph),
        scans: Arc::new(Vec::new()),
        config: FusionConfig::default(),
        state: Arc::new(()),
    }
}

fn id(index: usize) -> KeyframeId {
    KeyframeId {
        source: SourceId(0),
        index: index as u64,
    }
}

fn on_line(x: f64) -> Pose3d {
    motion([x, 0.0, 0.0], 0.0, 0.0).delta_pose()
}

fn edge(from: usize, to: usize, relative: Pose3d, kind: EdgeKind) -> Edge {
    let information = WheelOdomMeasurement::new(motion([0.0; 3], 0.01, 0.01))
        .information()
        .unwrap();
    Edge::new(id(from), id(to), relative, information, kind)
}

#[test]
fn a_loop_that_others_contradict_is_taken_out() {
    let good = |from, to| edge(from, to, on_line((to - from) as f64 + 0.02), EdgeKind::Loop);
    let wrong = edge(3, 28, on_line(23.0), EdgeKind::Loop);
    let task = |loops: &[Edge]| {
        let mut task = task_on_a_line(30);
        let kernel = task.config.loop_kernel;
        let graph = Arc::make_mut(&mut task.graph);
        let ids: Vec<_> = loops
            .iter()
            .map(|&edge| graph.add_edge(edge, kernel).unwrap())
            .collect();
        (task, ids)
    };

    // A new one that is wrong never gets in.
    let solved = task(&[good(0, 25), good(5, 29)]).0.solve(wrong).unwrap();
    assert!(solved.closed.is_none() && solved.dropped.is_empty());
    let (_, end) = solved.poses[29];
    assert!((end.translation.x - 29.0).abs() < 0.05);

    // One that is in the graph already leaves it.
    let (task, ids) = task(&[wrong, good(0, 25), good(5, 29)]);
    let solved = task.solve(good(1, 27)).unwrap();
    assert!(solved.closed.is_some());
    assert_eq!(solved.dropped, [ids[0]]);
}

/// Two front ends that disagree along the chain, and a loop that fits neither:
/// the solve bends the chain, but no loop was closed.
#[test]
fn a_rejected_loop_moves_nothing() {
    let mut task = task_on_a_line(30);
    let graph = Arc::make_mut(&mut task.graph);
    for i in 1..30 {
        let other = edge(i - 1, i, on_line(1.01), EdgeKind::Odometry);
        graph.add_edge(other, EdgeKernel::LEAST_SQUARES).unwrap();
    }
    let wrong = edge(3, 28, on_line(20.0), EdgeKind::Loop);
    assert!(task.close(wrong).unwrap().is_none());

    let mut task = task_on_a_line(30);
    let kernel = task.config.loop_kernel;
    let graph = Arc::make_mut(&mut task.graph);
    for from in [0, 1, 2] {
        let good = edge(from, 25 + from, on_line(25.0), EdgeKind::Loop);
        graph.add_edge(good, kernel).unwrap();
    }
    let good = edge(4, 29, on_line(25.0), EdgeKind::Loop);
    assert!(task.close(good).unwrap().unwrap().closed.is_some());
}

#[test]
fn refuses_a_bad_configuration() {
    type Change = fn(&mut FusionConfig);
    let changes: [(Change, &str); 6] = [
        (|c| c.loop_spacing = f64::NAN, "loop_spacing"),
        (|c| c.wheel_kernel.scale = f64::NAN, "wheel_kernel"),
        (|c| c.loop_kernel.scale = 0.0, "loop_kernel"),
        (|c| c.max_loop_error = f64::NAN, "max_loop_error"),
        (|c| c.max_loop_error = -1.0, "max_loop_error"),
        (|c| c.max_iterations = 0, "max_iterations"),
    ];
    for (change, name) in changes {
        let mut config = FusionConfig::default();
        change(&mut config);
        let refused = FusionRunner::new(config).err();
        assert_eq!(refused, Some(FusionError::InvalidConfig(name)));
    }
}

/// The wheels slip by 30 cm and 17 degrees: the scans hold the chain, and the wheels of that
/// step lose their say.
#[test]
fn a_slip_of_the_wheels_does_not_bend_the_chain() {
    let start = [2.5, 2.2, 0.0];
    let mut drive = Drive::new(two_rooms(7.0), start, FusionConfig::default());
    for step in steps_along(&[[2.5, 2.2], [3.3, 2.2], [3.3, 3.2]], 0.1, 0.1) {
        drive.scan(step);
    }
    let slip = motion([0.3, 0.0, 0.3], 0.01, 0.01);
    drive.time += 0.1;
    let scan = drive
        .world
        .scan(drive.truth.delta, drive.time, 0.01, &mut drive.noise);
    drive.runner.process_scan(&scan, &slip).unwrap();
    // They were off by 30 of their sigmas; now by no more than two.
    let (_, wheels) = drive.runner.graph().edges().last().unwrap();
    assert!(planar_part(&wheels.information).x_axis.x * 0.3f64.powi(2) < 4.0);
    for step in steps_along(&[[3.3, 3.2], [3.3, 2.2]], 0.1, 0.1) {
        drive.scan(step);
    }
    let front_end = drive.runner.keyframes().to_vec();
    Arc::make_mut(&mut drive.runner.graph).solve(100).unwrap();
    for ((_, before), (_, after)) in front_end.iter().zip(drive.runner.keyframes()) {
        assert!(
            distance(before, after) < 0.02,
            "{}",
            distance(before, after)
        );
    }
}

/// The covariance of the wheels is on the axes before the motion, the edge on
/// those after it.
#[test]
fn a_slip_is_judged_on_the_axes_of_the_edge() {
    let mut wheels = motion([0.0, 0.0, std::f64::consts::FRAC_PI_2], 0.0, 0.0);
    // Sure to a millimetre along the old x, and to 10 cm across it.
    wheels.covariance = Mat3F64::from_diagonal(Vec3F64::new(1e-6, 1e-2, 1e-4));
    let growth = |x: f64, y: f64| {
        let off = motion([x, y, 0.0], 0.0, 0.0).delta_pose();
        let edge = edge(0, 1, wheels.delta_pose().compose(&off), EdgeKind::Odometry);
        slipped(&wheels, &edge).covariance.z_axis.z / wheels.covariance.z_axis.z
    };
    assert_eq!(growth(0.1, 0.0), 1.0);
    let sigmas = 0.1f64.powi(2) / (1e-6 + 1e-4);
    assert!((growth(0.0, 0.1) - sigmas / 3.0).abs() < 0.01);
}

/// Where the scan fixes the pose the wheels hold their own motion, a second
/// opinion. Along a corridor the lidar's pose rests on them, so they hold that.
#[test]
fn the_wheels_hold_what_the_scan_leaves_open() {
    let wheel_turns = |world, start| {
        let mut drive = Drive::new(world, start, without_loops());
        drive.scale = [1.0, 1.3];
        for _ in 0..4 {
            drive.scan([0.25, 0.0, 0.1]);
        }
        let edges: Vec<Edge> = drive.runner.graph().edges().map(|(_, e)| *e).collect();
        assert_eq!(edges.len(), 2 * (drive.runner.keyframes().len() - 1));
        // Of each pair the scan's comes first.
        let turns = edges.chunks(2).map(|pair| planar_of(&pair[1].relative)[2]);
        turns.collect::<Vec<f64>>()
    };
    let in_room = wheel_turns(two_rooms(7.0), [2.0, 2.2, 0.0]);
    assert!(in_room.len() == 3 && in_room.iter().all(|turn| (turn - 0.13).abs() < 1e-9));
    let in_corridor = wheel_turns(ring(), [12.0, 0.0, -0.1]);
    assert!(in_corridor.len() == 3 && in_corridor.iter().all(|turn| (turn - 0.1).abs() < 0.01));
}

/// Another front end joins by the wheels between its keyframes and the lidar's.
#[test]
fn a_second_source_joins_the_graph() {
    let mut runner = FusionRunner::new(FusionConfig::default()).unwrap();
    let world = two_rooms(7.0);
    let mut noise = Normal(1);
    let step = motion([0.15, 0.0, 0.0], 0.01, 0.01);
    let mut truth = motion([2.0, 2.2, 0.0], 0.0, 0.0);
    let other = |index| KeyframeId {
        source: SourceId(4),
        index,
    };
    let mut last = Pose3d::IDENTITY;
    for i in 0..8 {
        let time = f64::from(i);
        truth = truth.compose(&step);
        if i % 2 == 0 {
            let scan = world.scan(truth.delta, time, 0.01, &mut noise);
            runner.process_scan(&scan, &step).unwrap();
            continue;
        }
        // Its world starts elsewhere than the lidar's.
        let pose = on_line(5.0 + 0.15 * time);
        let mut update = FrontEndUpdate::new(time, pose, crate::fusion::Health::Tracked);
        let index = u64::from(i as u32 / 2);
        update.keyframe = Some(Keyframe::new(other(index), time, pose, ()));
        if index > 0 {
            let relative = last.inverse().compose(&pose);
            let mut edge = edge(0, 1, relative, EdgeKind::Odometry);
            (edge.from, edge.to) = (other(index - 1), other(index));
            update.edge = Some(edge);
        }
        last = pose;
        runner.process_update(&update, &step).unwrap();
    }
    assert!(runner.scans().len() >= 4);
    let mut graph = runner.graph().clone();
    graph.solve(50).unwrap();
    let start = graph.pose(id(0)).unwrap();
    for index in 0..4 {
        let pose = graph.pose(other(index)).unwrap();
        let ahead = start.inverse().compose(&pose).translation;
        let expected = 0.15 * (2 * index + 1) as f64;
        assert!((ahead.x - expected).abs() < 0.03, "{ahead:?} {expected}");
    }

    // A bad edge is refused; the wheels hold its keyframe.
    let mut update = FrontEndUpdate::new(8.5, last, crate::fusion::Health::Tracked);
    update.keyframe = Some(Keyframe::new(other(50), 8.5, last, ()));
    let mut bad = edge(0, 1, on_line(f64::NAN), EdgeKind::Odometry);
    (bad.from, bad.to) = (other(3), other(50));
    update.edge = Some(bad);
    assert!(matches!(
        runner.process_update(&update, &step),
        Err(FusionError::Graph(GraphError::InvalidRelativePose { .. }))
    ));
    runner.graph().clone().solve(50).unwrap();

    let mut update = FrontEndUpdate::new(9.0, last, crate::fusion::Health::Tracked);
    update.keyframe = Some(Keyframe::new(id(99), 9.0, last, ()));
    let own = runner.process_update(&update, &step);
    assert_eq!(own, Err(FusionError::OwnSource(SourceId(0))));
    update.keyframe = None;
    let nan = motion([f64::NAN, 0.0, 0.0], 0.01, 0.01);
    assert_eq!(
        runner.process_update(&update, &nan),
        Err(FusionError::NonFiniteMotion)
    );
}

/// Wheels may claim to know a direction exactly, or as good as. Their edge must
/// hold the keyframe all the same: one that hangs free stops every later solve.
#[test]
fn wheels_that_claim_to_be_exact_still_hold_a_keyframe() {
    let node = |index: u64| {
        let (time, pose) = (index as f64, on_line(0.15 * index as f64));
        let source = SourceId(4);
        let mut update = FrontEndUpdate::new(time, pose, crate::fusion::Health::Tracked);
        update.keyframe = Some(Keyframe::new(KeyframeId { source, index }, time, pose, ()));
        update
    };
    let by = |covariance| PlanarMotion {
        covariance,
        ..motion([0.15, 0.0, 0.0], 0.0, 0.0)
    };
    let variances = |x, y, yaw| Mat3F64::from_diagonal(Vec3F64::new(x, y, yaw));
    for exact in [
        Mat3F64::ZERO,
        variances(1e-4, 0.0, 1e-4),
        variances(1e-2, 1e-2, 1e-18),
    ] {
        let mut runner = FusionRunner::new(FusionConfig::default()).unwrap();
        for index in 0..3 {
            runner.process_update(&node(index), &by(exact)).unwrap();
        }
        let mut graph = runner.graph().clone();
        assert!(graph.solve(50).is_ok(), "{exact:?}");
    }

    let mut skew = variances(1e-4, 1e-4, 1e-4);
    skew.y_axis.x = 5e-5;
    for bad in [variances(1e-4, -1e-4, 1e-4), skew] {
        let mut runner = FusionRunner::new(FusionConfig::default()).unwrap();
        let refused = Err(FusionError::MotionCovariance);
        assert_eq!(runner.process_update(&node(0), &by(bad)), refused);
        assert!(runner.keyframes().is_empty());
        assert_eq!(runner.odometry, PlanarMotion::IDENTITY);
    }
}

/// A front end that is lost adds no keyframe, whatever it sees. After a reset it
/// maps the new place, and the wheels join that to the old one.
#[test]
fn a_reset_maps_a_place_that_no_scan_can_join_to_the_last() {
    use crate::planar::PlanarStatus;
    let mut drive = Drive::new(two_rooms(7.0), [2.0, 2.2, 0.0], without_loops());
    drive.scale = [1.0, 1.0];
    let run = |drive: &mut Drive, scans: usize, metres: f64| {
        for _ in 0..scans {
            drive.scan([metres, 0.0, 0.0]);
        }
        (
            drive.last.unwrap().planar.status,
            drive.runner.scans().len(),
        )
    };
    let (_, before) = run(&mut drive, 4, 0.15);
    drive.world = World::default().with_box([0.8, 1.2], [4.1, 3.3]);
    let lost = run(&mut drive, 8, 0.02);
    assert_eq!(lost, (PlanarStatus::Lost, before));

    drive.runner.reset().unwrap();
    let (status, after) = run(&mut drive, 8, 0.05);
    assert_eq!(status, PlanarStatus::Tracked);
    assert!(after >= before + 2, "{after} {before}");
    let truth = drive.keyframe_truths[0]
        .inverse()
        .compose(&drive.truth.delta_pose());
    let first = drive.runner.keyframes()[0].1;
    let error = distance(&first.inverse().compose(&drive.runner.pose), &truth);
    assert!(error < 0.03, "{error}");
    drive.runner.graph().clone().solve(50).unwrap();
}

/// The new map starts where the wheels put the base in the corrected map, and
/// what they counted up to there is no prior for it.
#[test]
fn a_reset_starts_from_the_wheels_in_the_corrected_map() {
    let mut drive = Drive::new(two_rooms(7.0), [2.0, 2.2, 0.0], without_loops());
    drive.scale = [1.0, 1.0];
    for _ in 0..3 {
        drive.scan([0.25, 0.0, 0.0]);
    }
    let shift = motion([0.0, 0.5, 0.0], 0.0, 0.0).delta_pose();
    let graph = Arc::make_mut(&mut drive.runner.graph);
    for (id, pose) in graph.keyframes().to_vec() {
        graph.set_pose(id, shift.compose(&pose)).unwrap();
    }
    let ahead = [0.3, 0.0, 0.0];
    let idle: FrontEndUpdate<()> =
        FrontEndUpdate::new(drive.time, Pose3d::IDENTITY, crate::fusion::Health::Tracked);
    drive
        .runner
        .process_update(&idle, &motion(ahead, 0.01, 0.01))
        .unwrap();
    drive.truth = drive.truth.compose(&motion(ahead, 0.0, 0.0));
    let (_, last) = *drive.runner.keyframes().last().unwrap();
    let expected = last.compose(&on_line(0.3));

    drive.runner.reset().unwrap();
    assert!(distance(&drive.runner.pose, &expected) < 1e-9);
    drive.scan([0.0; 3]);
    let (_, new) = *drive.runner.keyframes().last().unwrap();
    assert!(distance(&new, &expected) < 1e-3, "{new:?} {expected:?}");
    assert!(distance(&drive.last.unwrap().pose, &expected) < 1e-3);
    // The front end's own world starts there too, without the wheels twice.
    let scan = drive.runner.scans().last().unwrap();
    assert!(distance(&scan.pose, &expected) < 1e-3);
}

/// Around in the first of [`two_rooms`], and back.
const ROUND: [[f64; 2]; 5] = [[2.5, 2.2], [3.2, 3.4], [1.8, 2.2], [2.5, 1.2], [2.5, 2.2]];

/// Round after round in one room: a loop only to what the front end let go.
#[test]
fn a_loop_counts_each_scan_once() {
    let mut config = FusionConfig::default();
    config.planar.buffer_scans = 20;
    let mut drive = Drive::new(two_rooms(7.0), [2.5, 2.2, 0.0], config);
    drive.follow(&[ROUND; 4].concat());
    let mut closed = 0;
    for (id, search) in &drive.searches {
        if let LoopSearch::Closed(found) = search {
            closed += 1;
            assert!(id.index - found.edge.from.index > 20, "{found:?}");
        }
    }
    assert!(closed > 1, "{closed}");
}

/// The scans after a loop see the same walls again, also when a task comes late
/// and has many scans to look at.
#[test]
fn a_loop_is_closed_once_per_spacing() {
    let mut config = FusionConfig::default();
    config.planar.buffer_scans = 20;
    let mut drive = Drive::new(two_rooms(7.0), [2.5, 2.2, 0.0], config);
    for step in steps_along(&[ROUND; 3].concat(), 0.25, 0.2) {
        drive.scan(step);
    }
    drive.close_loops();
    assert_eq!(drive.closed(), 1);
    let (_, last) = drive.searches.last().unwrap();
    assert!(matches!(last, LoopSearch::Closed(_)), "{last:?}");

    let mut driven = 0.0;
    while driven < 0.9 {
        drive.scan([0.0, 0.0, 0.25]);
        drive.scan([0.25, 0.0, 0.0]);
        assert!(drive.runner.loop_task().is_none(), "after {driven} m");
        driven += 0.25;
        drive.scan([-0.25, 0.0, 0.0]);
        driven += 0.25;
    }
    drive.scan([0.25, 0.0, 0.0]);
    assert!(drive.runner.loop_task().is_some());
}

/// A round without scans on wheels that turn 3 % too far, then a new map in the wrong
/// place: the round before puts it right, soon after the start.
#[test]
fn a_loop_corrects_a_runner_that_starts_again() {
    let run = |config| {
        let mut drive = Drive::new(two_rooms(7.0), [2.5, 2.2, 0.0], config);
        let steps = steps_along(&[ROUND; 3].concat(), 0.25, 0.2);
        let round = steps_along(&ROUND, 0.25, 0.2).len();
        for (k, &step) in steps.iter().enumerate() {
            if k < round || k >= 2 * round {
                drive.scale = [1.0, 1.0];
                drive.scan(step);
                drive.close_loops();
            } else {
                drive.scale = [1.0, 1.03];
                drive.roll(step);
                if k + 1 == 2 * round {
                    drive.runner.reset().unwrap();
                }
            }
        }
        let first = drive.keyframe_truths[0].inverse();
        let error = drive.pose_error(&first.compose(&drive.truth.delta_pose()));
        (error, drive)
    };
    let (off, _) = run(without_loops());
    let (on, drive) = run(FusionConfig::default());
    println!(
        "a new start: {off:.3} m off, {on:.3} m with {} loops",
        drive.closed()
    );
    assert!(off > 0.05, "the drift is only {off} m");
    assert!(on < 0.02, "{on}");
    assert!(drive.worst_loop() < 0.05, "{}", drive.worst_loop());
}

/// Round and round one room. Without it the runner keeps every keyframe; with
/// it, those of about one round, and the pose is no worse.
#[test]
fn covered_keyframes_retire() {
    let start = [2.5, -0.5, 0.0];
    let run = |retire_covered, rounds: usize| {
        let config = FusionConfig {
            retire_covered,
            ..Default::default()
        };
        let mut drive = Drive::new(two_rooms(7.0), start, config);
        let mut sizes = Vec::new();
        let mut errors = Vec::new();
        let corners = tour_of(0.0)[1..].repeat(rounds);
        let steps = steps_along(&[&tour_of(0.0)[..1], &corners].concat(), 0.25, 0.2);
        for round in steps.chunks(steps.len().div_ceil(rounds)) {
            for &step in round {
                drive.scan(step);
                drive.close_loops();
                let runner = &drive.runner;
                let ids = runner.scans().iter().map(|scan| scan.id);
                assert!(ids.eq(runner.keyframes().iter().map(|&(id, _)| id)));
                for retired in runner.retired() {
                    assert!(runner.graph().pose(retired.heir).is_some());
                    assert!(runner.graph().pose(retired.keyframe).is_none());
                    assert!(retired.heir_from_keyframe.translation.length() < 0.2);
                }
            }
            let start = motion(start, 0.0, 0.0).delta_pose();
            let truth = start.inverse().compose(&drive.truth.delta_pose());
            errors.push(drive.pose_error(&truth));
            sizes.push((
                drive.runner.scans().len(),
                drive.runner.graph().edges().count(),
            ));
        }
        println!("{retire_covered}: {errors:.4?} m, {sizes:?}");
        let first = drive.runner.scans().iter();
        let first = first.filter(|scan| scan.id.index < sizes[0].0 as u64);
        assert!(
            2 * first.count() > sizes[0].0,
            "the first round holds the map"
        );
        (sizes, errors)
    };
    let ((all, before), (some, after)) = (run(false, 10), run(true, 30));
    let one = all[0].0;
    assert!(all[9].0 > 9 * one, "{all:?}");
    assert!(
        some.iter()
            .all(|&(scans, edges)| scans < 3 * one && edges < 3 * scans),
        "{some:?}"
    );
    assert!(after.iter().all(|&error| error < 0.015), "{after:?}");
    assert!(before.iter().all(|&error| error < 0.015), "{before:?}");
}

/// The keyframes that came while the search ran are the ones to look at next,
/// each against the same map as before, whatever left the list ahead of them.
#[test]
fn keyframes_that_come_during_a_search_keep_their_turn() {
    let config = FusionConfig {
        retire_covered: true,
        loop_spacing: 0.0,
        ..Default::default()
    };
    let mut drive = Drive::new(two_rooms(7.0), [2.5, -0.5, 0.0], config);
    let waiting = |runner: &FusionRunner| {
        let id = |at: usize| runner.scans[at].id;
        let maps: Vec<_> = runner.held.iter().map(|&held| id(held)).collect();
        let next: Vec<_> = (runner.searched..runner.scans.len()).map(id).collect();
        (next, maps)
    };
    let mut late: Option<(LoopResult, usize)> = None;
    let mut seen = 0;
    for step in (0..8).flat_map(|_| steps_along(&tour_of(0.0), 0.25, 0.2)) {
        drive.scan(step);
        late = match late {
            Some((result, 5)) => {
                let before = waiting(&drive.runner);
                let corrected = drive.runner.apply(result).unwrap().is_some();
                assert_eq!(waiting(&drive.runner), before);
                let shifted = corrected && !drive.runner.retired().is_empty();
                seen += usize::from(shifted && !before.0.is_empty());
                None
            }
            Some((result, waited)) => Some((result, waited + 1)),
            None => drive.runner.loop_task().map(|t| (t.run().unwrap(), 0)),
        };
    }
    assert!(seen >= 3, "only {seen}");
}
