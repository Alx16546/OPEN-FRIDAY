//! Safe local automation tools. Every side effect here is reachable only through the
//! allowlisted [`crate::core::parser::AssistantAction`] enum via the executor.

pub mod clipboard;
pub mod launcher;
pub mod notes;
pub mod power;
pub mod telemetry;
