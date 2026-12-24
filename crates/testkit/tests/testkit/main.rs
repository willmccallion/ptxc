//! The testkit through its public API.

#![allow(clippy::unwrap_used, clippy::panic, reason = "test code: a panic is a test failure")]

mod banks;
mod bounded;
mod compare;
mod convolution;
mod data;
mod families;
mod generate;
mod golden;
mod models;
mod onnx_tests;
mod outputs;
mod ptxas;
mod reading;
mod reference;
mod shrink;
mod softmax_sum;
mod sums;
mod tensorized;
