#![no_main]
#![no_std]

mod lenet;

use ariel_os::debug::{exit, log::info, ExitCode};
#[cfg(any(feature = "run", feature = "run_many"))]
use ariel_os::bench::benchmark;

#[ariel_os::task(autostart)]
async fn main() {
    info!(
        "Hello from main()! Running on a {} board.",
        ariel_os::buildinfo::BOARD
    );

    #[cfg(feature = "train")]
    {
        lenet::training::train_and_export();
        exit(ExitCode::SUCCESS);
    }

    #[cfg(feature = "run")]
    {
        info!("mode=run: loading inference state");
        let state = lenet::inference::InferenceState::load();
        info!("mode=run: loaded inference state");
        let mut pred: i64 = -1;
        let ticks = benchmark(1, || {
            pred = state.predict_class();
        });
        match ticks {
            Ok(time_per_iteration) => {
                info!(
                    "predicted_class={} inference_time_per_iteration={}",
                    pred, time_per_iteration
                );
            }
            Err(err) => {
                info!("benchmark error: {}", err);
            }
        }
        exit(ExitCode::SUCCESS);
    }

    #[cfg(feature = "run_many")]
    {
        info!("mode=run_many: loading inference state");
        let state = lenet::inference::InferenceState::load();
        info!("mode=run_many: loaded inference state");
        let mut pred: i64 = -1;
        let ticks = benchmark(500, || {
            pred = state.predict_class();
        });
        match ticks {
            Ok(time_per_iteration) => {
                info!(
                    "predicted_class={} inference_time_per_iteration={}",
                    pred, time_per_iteration
                );
            }
            Err(err) => {
                info!("benchmark error: {}", err);
            }
        }
        exit(ExitCode::SUCCESS);
    }
}
