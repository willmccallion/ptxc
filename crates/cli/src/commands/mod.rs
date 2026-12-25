//! One module per subcommand.

pub(crate) mod chat;
mod check_model;
mod compile;
mod conformance;
mod fuzz;
mod inspect;
mod profile;
mod quantize;
mod rank;
mod run;
mod runner;
mod tune;

use crate::args::{Args, Command};
use std::process::ExitCode;

/// Runs the subcommand `args` names.
pub(crate) fn run(args: &Args) -> anyhow::Result<ExitCode> {
    match &args.command {
        Command::Chat(chat) => chat::run(chat),
        Command::Compile(compile) => compile::run(compile),
        Command::Run(run) => run::run(run),
        Command::Profile(profile) => profile::run(profile),
        Command::Conformance(conformance) => conformance::run(conformance),
        Command::Fuzz(fuzz) => fuzz::run(fuzz),
        Command::FuzzExport(export) => fuzz::export::run(export),
        Command::FuzzOrt(ort) => fuzz::ort::run(ort),
        Command::CheckModel(check) => check_model::run(check),
        Command::CheckQuantized(check) => check_model::quantized::run(check),
        Command::Tune(tune) => tune::run(tune),
        Command::Rank(rank) => rank::run(rank),
        Command::Quantize(quantize) => quantize::run(quantize),
    }
}
