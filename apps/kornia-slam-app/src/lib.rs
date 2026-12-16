//! Library half of the `kornia-slam` application: run files, frame sources,
//! the Vio run, trajectory and session files, `session-build` and `densify`.

pub mod config;
pub mod datasets;
pub mod densify;
mod npz;
pub mod pace;
pub mod session;
pub mod session_build;
pub mod source;
mod tracks;
pub mod trajectory;
mod utils;
pub mod vio;

// Public only for the `kornia-slam` binary.
#[doc(hidden)]
pub mod run;
#[doc(hidden)]
pub mod summary;
#[doc(hidden)]
pub mod trace;
#[doc(hidden)]
pub mod tui;
