//! Core assistant logic: LLM streaming client, embedded local AI engine, strict action
//! parser, allowlisted executor, shared channel messages, and the background orchestrator worker.

pub mod client;
pub mod embedded;
pub mod executor;
pub mod messages;
pub mod parser;
pub mod worker;
