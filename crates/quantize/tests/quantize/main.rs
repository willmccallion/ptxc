//! Calibrators, weight quantization and the QDQ model, on hand-built models.

#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

mod calibrators;
mod gathered;
mod int4;
mod models;
mod qdq;
mod sites;
mod smooth_quant;
mod weights;
mod weights_only;
