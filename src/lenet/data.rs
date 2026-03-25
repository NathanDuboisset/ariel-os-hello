use burn::tensor::{backend::Backend, Tensor};

pub const INPUT_SHAPE_3D: [usize; 3] = [1, 28, 28];
pub const INPUT_ELEMS: usize = 28 * 28;

pub const MODEL_FILENAME: &str = "lenet_model.bin";
pub const INPUT_FILENAME: &str = "input1.bin";

pub fn parse_f32_array_from_le_bytes<const N: usize>(bytes: &[u8]) -> [f32; N] {
    if bytes.len() != N * 4 {
        panic!("invalid f32 blob length");
    }

    let mut out = [0f32; N];
    let mut i = 0usize;
    while i < N {
        let j = i * 4;
        let chunk = [bytes[j], bytes[j + 1], bytes[j + 2], bytes[j + 3]];
        out[i] = f32::from_le_bytes(chunk);
        i += 1;
    }
    out
}

pub fn input_tensor_from_bytes<B: Backend>(bytes: &[u8], device: &B::Device) -> Tensor<B, 3> {
    let flat: [f32; INPUT_ELEMS] = parse_f32_array_from_le_bytes::<INPUT_ELEMS>(bytes);
    let t = Tensor::<B, 1>::from_data(flat, device);
    t.reshape(INPUT_SHAPE_3D)
}

pub fn ones_input_tensor<B: Backend>(device: &B::Device) -> Tensor<B, 3> {
    Tensor::<B, 3>::ones(INPUT_SHAPE_3D, device)
}

// ---- MNIST batching (train mode only) ----

#[cfg(feature = "train")]
mod mnist_batch {
    extern crate std;

    use super::{INPUT_SHAPE_3D};
    use burn::data::dataloader::batcher::Batcher;
    use burn::data::dataset::vision::{MnistDataset, MnistItem};
    use burn::tensor::{Int, backend::Backend, Tensor};

    #[derive(Clone, Debug, Default)]
    pub struct MnistBatcher {}

    #[derive(Clone, Debug)]
    pub struct MnistBatch<B: Backend> {
        pub images: Tensor<B, 3>,
        pub targets: Tensor<B, 1, Int>,
    }

    impl<B> Batcher<B, MnistItem, MnistBatch<B>> for MnistBatcher
    where
        B: Backend,
    {
        fn batch(&self, items: std::vec::Vec<MnistItem>, device: &B::Device) -> MnistBatch<B> {
            let images_per_item: std::vec::Vec<Tensor<B, 3>> = items
                .iter()
                .map(|item| {
                    let img_2d = Tensor::<B, 2>::from_data(item.image, device);
                    let img_3d = img_2d.reshape(INPUT_SHAPE_3D);
                    // Keep the same normalization constants as the Burn MNIST example.
                    ((img_3d / 255.0f32) - 0.1307f32) / 0.3081f32
                })
                .collect();

            let images = Tensor::cat(images_per_item, 0);

            let targets_per_item: std::vec::Vec<Tensor<B, 1, Int>> = items
                .iter()
                .map(|item| Tensor::<B, 1, Int>::from_data([item.label as i64], device))
                .collect();
            let targets = Tensor::cat(targets_per_item, 0);

            MnistBatch { images, targets }
        }
    }

    // Re-export dataset type so training.rs can use it without repeating paths.
    pub type Mnist = MnistDataset;
}

#[cfg(feature = "train")]
pub use mnist_batch::{MnistBatch, MnistBatcher};

