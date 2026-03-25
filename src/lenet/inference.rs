#[cfg(any(feature = "run", feature = "run_many"))]
mod enabled {
    use super::super::data::input_tensor_from_bytes;
    use super::super::model::LeNet5;
    use ariel_os::debug::log::info;
    use burn::backend::NdArray;
    use burn::record::NoStdInferenceRecorder;
    use burn::record::Recorder;
    use burn::tensor::backend::Backend;
    use burn::tensor::Tensor;
    use burn::module::Module as BurnModule;

    type B = NdArray;

    const MODEL_BYTES: &[u8] =
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/artifacts/lenet_model.bin"));
    const INPUT_BYTES: &[u8] =
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/artifacts/input1.bin"));

    pub struct InferenceState {
        model: LeNet5<B>,
        input: Tensor<B, 3>,
    }

    impl InferenceState {
        pub fn load() -> Self {
            info!("lenet: load() start");
            let device = <B as Backend>::Device::default();

            let recorder = NoStdInferenceRecorder::new();
            info!("lenet: loading model record ({} bytes)", MODEL_BYTES.len());
            let record = match recorder.load::<<LeNet5<B> as BurnModule<B>>::Record>(
                MODEL_BYTES,
                &device,
            ) {
                Ok(r) => r,
                Err(_e) => {
                    // `RecorderError` doesn't implement `defmt::Format`, so we can't print it here.
                    info!("lenet: failed to load model record");
                    panic!("lenet: model record load failed");
                }
            };

            info!("lenet: init model + load_record()");
            let model = LeNet5::<B>::new(&device).load_record(record);
            info!("lenet: parsing input ({} bytes)", INPUT_BYTES.len());
            let input = input_tensor_from_bytes::<B>(INPUT_BYTES, &device);

            info!("lenet: load() done");
            Self { model, input }
        }

        pub fn predict_class(&self) -> i64 {
            // Note: `forward` takes an owned tensor, so we clone the fixed input.
            let logits = self.model.forward(self.input.clone());
            let pred = logits.argmax(1);
            pred.into_scalar() as i64
        }
    }
}

#[cfg(any(feature = "run", feature = "run_many"))]
pub use enabled::InferenceState;

