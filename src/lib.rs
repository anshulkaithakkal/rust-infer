//! A from-scratch CPU inference engine for GPT-2.
//!
//! The engine is built so that every optimisation has an answer key: the plain
//! scalar path is checked against PyTorch, and each faster path is checked
//! against the one before it.

pub mod attention;
pub mod bench;
pub mod cli;
pub mod download;
pub mod model;
pub mod ops;
pub mod safetensors;
pub mod sampler;
pub mod session;
pub mod sha256;
pub mod tokenizer;
pub mod xray;
