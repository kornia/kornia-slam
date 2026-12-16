//! `--tracks-out` and `--tracks-in` against the run file's pipeline.

use argh::FromArgs;
use kornia_slam::odometry::VioPipeline;

use super::*;

fn parse(args: &[&str]) -> Args {
    Args::from_args(&["kornia-slam"], args).unwrap()
}

/// `--tracks-out` and `--tracks-in` need a `Vio` run, and `--tracks-in`
/// goes with `frontend: Inject` only: each needs the other.
#[test]
fn track_flags_need_a_vio_run() {
    let refuse =
        |all: &[&str], pipeline: &PipelineDefinition| refuse_pipeline_flags(&parse(all), pipeline);
    let flow = PipelineDefinition::Vio(VioPipeline::default());
    let inject = PipelineDefinition::Vio(VioPipeline {
        frontend: VioFrontend::Inject,
        ..VioPipeline::default()
    });
    let orb = PipelineDefinition::default();
    let out = ["--config", "r.ron", "--tracks-out", "t.txt"];
    let replay = ["--config", "r.ron", "--tracks-in", "t.txt"];
    assert!(refuse(&out, &flow).is_ok());
    assert!(refuse(&replay, &inject).is_ok());
    for (all, pipeline, needle) in [
        (&out[..], &orb, "--tracks-out needs pipeline: Vio"),
        (&replay[..], &orb, "--tracks-in needs pipeline: Vio"),
        (&replay[..], &flow, "--tracks-in needs frontend: Inject"),
        (&["--config", "r.ron"][..], &inject, "needs --tracks-in"),
    ] {
        let error = refuse(all, pipeline).unwrap_err();
        assert!(error.contains(needle), "{all:?}: {error}");
    }
}
