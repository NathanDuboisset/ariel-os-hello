#[cfg(feature = "train")]
use super::data::{INPUT_ELEMS, INPUT_FILENAME, MODEL_FILENAME};
#[cfg(feature = "train")]
use super::model::LeNet5;

// Training is only intended to run on native where we have filesystem access.
#[cfg(all(feature = "train", context = "native"))]
pub fn train_and_export() {
    extern crate std;
    extern crate alloc;

    use std::fs;
    use std::path::PathBuf;
    use std::sync::Arc;

    use burn::backend::{Autodiff, NdArray};
    use burn::data::dataloader::DataLoaderBuilder;
    use burn::data::dataloader::Dataset;
    use burn::data::dataset::transform::PartialDataset;
    use burn::data::dataset::vision::{MnistDataset, MnistItem};
    use burn::optim::AdamWConfig;
    use burn::prelude::Module;
    use burn::record::{BinBytesRecorder, FullPrecisionSettings};
    use burn::record::Recorder;
    use burn::tensor::backend::Backend;
    use burn::train::{Learner, SupervisedTraining};

    use super::data::{MnistBatch, MnistBatcher};

    type InnerBackend = NdArray;
    type TrainBackend = Autodiff<InnerBackend>;

    // Small defaults for quick iteration.
    const TRAIN_SAMPLES: usize = 10_000;
    const VALID_SAMPLES: usize = 2_000;
    const BATCH_SIZE: usize = 64;
    const NUM_WORKERS: usize = 4;
    const SEED: u64 = 42;
    const NUM_EPOCHS: usize = 1;
    const LEARNING_RATE: f64 = 1e-3;

    // Prepare artifacts folder under the Cargo manifest.
    let artifacts_dir: PathBuf = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts");
    fs::create_dir_all(&artifacts_dir).expect("failed to create artifacts directory");

    // Export a fixed input blob containing 784 f32 values (all ones).
    let mut input_bytes: alloc::vec::Vec<u8> =
        alloc::vec::Vec::with_capacity(INPUT_ELEMS * 4);
    input_bytes.resize(INPUT_ELEMS * 4, 0u8);
    for i in 0..INPUT_ELEMS {
        let off = i * 4;
        input_bytes[off..off + 4].copy_from_slice(&1.0f32.to_le_bytes());
    }
    fs::write(
        artifacts_dir.join(INPUT_FILENAME),
        input_bytes,
    )
    .expect("failed to write input1.bin");

    // Training directory (for Burn's internal logs/checkpoints).
    let training_dir = artifacts_dir.join("burn-train");
    let _ = fs::remove_dir_all(&training_dir);
    fs::create_dir_all(&training_dir).expect("failed to create training directory");

    let device = <InnerBackend as Backend>::Device::default();
    TrainBackend::seed(&device, SEED);

    // Model (autodiff backend for training).
    let model = LeNet5::<TrainBackend>::new(&device);

    // MNIST dataset.
    let dataset_train_original = Arc::new(MnistDataset::train());
    let total = dataset_train_original.len();
    let train_end = TRAIN_SAMPLES.min(total);
    let valid_start = train_end;
    let valid_end = (TRAIN_SAMPLES + VALID_SAMPLES).min(total);

    let dataset_train = PartialDataset::new(
        dataset_train_original.clone(),
        0,
        train_end,
    );
    let dataset_valid = PartialDataset::new(
        dataset_train_original,
        valid_start,
        valid_end,
    );

    let dataloader_train = DataLoaderBuilder::<
        TrainBackend,
        MnistItem,
        MnistBatch<TrainBackend>,
    >::new(MnistBatcher::default())
    .batch_size(BATCH_SIZE)
    .shuffle(SEED)
    .num_workers(NUM_WORKERS)
    .build(dataset_train);

    let dataloader_valid = DataLoaderBuilder::<
        InnerBackend,
        MnistItem,
        MnistBatch<InnerBackend>,
    >::new(MnistBatcher::default())
    .batch_size(BATCH_SIZE)
    .num_workers(NUM_WORKERS)
    .build(dataset_valid);

    let optimizer = AdamWConfig::new()
        .with_cautious_weight_decay(true)
        .with_weight_decay(5e-5);

    let training = SupervisedTraining::new(
        &training_dir,
        dataloader_train,
        dataloader_valid,
    )
    .num_epochs(NUM_EPOCHS);

    let learner = Learner::new(model, optimizer.init(), LEARNING_RATE);
    let result = training.launch(learner);

    // Serialize the trained model into portable record bytes.
    let recorder = BinBytesRecorder::<FullPrecisionSettings>::new();
    let record_bytes = recorder
        .record(result.model.into_record(), ())
        .expect("failed to serialize model record");

    fs::write(
        artifacts_dir.join(MODEL_FILENAME),
        record_bytes,
    )
    .expect("failed to write lenet_model.bin");
}

// When training is not available, keep a dummy function so other modules can compile.
#[cfg(not(all(feature = "train", context = "native")))]
pub fn train_and_export() {}

