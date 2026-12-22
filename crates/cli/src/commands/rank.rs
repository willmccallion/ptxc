//! `ptxc rank`: how well the roofline and the learned cost model rank a
//! model's tuning records, on workloads held out of the learned model's
//! training, at GPU 0's rates.

use crate::args::RankArgs;
use crate::commands::compile::lowered;
use crate::commands::tune::read_log;
use crate::ui;
use ptxc_autotune::{device_rates, ranking, tasks};
use ptxc_cuda::{DeviceOrdinal, Driver};
use ptxc_onnx::ImportOptions;
use std::process::ExitCode;

/// Reports each cost model's τ on `args.tuning_db`'s held-out records.
pub(crate) fn run(args: &RankArgs) -> anyhow::Result<ExitCode> {
    ui::section("Rank");
    ui::header("Model", &args.model.display().to_string());
    let symbolic_dims = args.dims.iter().cloned().collect();
    let compilation =
        lowered(&args.model, ImportOptions { symbolic_dims, ..ImportOptions::default() })?;
    let target = *compilation.target();
    let tasks = tasks(compilation.workloads());
    let records = read_log(&args.tuning_db)?;
    let specs = Driver::load()?.device(DeviceOrdinal::new(0))?.specs()?;
    let rates = device_rates(specs, target.throughput());
    let (ranking, stale) = ranking(&tasks, &records, (target, rates), args.hold_out_every);
    for record in &stale {
        ui::warning(&record.to_string());
    }
    let tau =
        |tau: Option<f64>| tau.map_or_else(|| "undefined".to_owned(), |tau| format!("{tau:.3}"));
    ui::stat("Trained on", &format!("{} records", ranking.trained));
    ui::stat("Held out", &format!("{} records", ranking.held_out));
    ui::stat("Learned τ", &tau(ranking.learned));
    ui::stat("Roofline τ", &tau(ranking.roofline));
    Ok(ExitCode::SUCCESS)
}
