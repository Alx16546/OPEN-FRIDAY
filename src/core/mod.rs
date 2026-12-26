//! Core assistant logic: LLM streaming client, strict action parser, allowlisted executor,
//! shared channel messages, and the background orchestrator worker.

pub mod client;
pub mod executor;
pub mod messages;
pub mod parser;
pub mod worker;
