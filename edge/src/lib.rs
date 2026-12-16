//! lineside-edge: an edge node for visual part inspection on a conveyor.
//!
//! Camera -> Roboflow model -> tracking and verdicts, with drift monitoring
//! and an active learning loop back into Roboflow. See `docs/ARCHITECTURE.md`.

pub mod api;
pub mod codec;
pub mod config;
pub mod detect;
pub mod draw;
pub mod drift;
pub mod events;
pub mod frame;
pub mod hist;
pub mod imgstats;
pub mod pipeline;
pub mod rng;
pub mod source;
pub mod spool;
pub mod state;
pub mod tracker;
pub mod uploader;

pub use config::Config;
pub use pipeline::Node;
