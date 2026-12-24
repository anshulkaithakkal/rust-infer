//! A from-scratch CPU inference engine for GPT-2.
//!
//! The engine is built so that every optimisation has an answer key: the plain
//! scalar path is checked against PyTorch, and each faster path is checked
//! against the one before it.

pub mod cli;
pub mod ops;
pub mod safetensors;
pub mod tokenizer;
