use burn::nn::conv::Conv2dConfig;
use burn::nn::pool::{AvgPool2d, AvgPool2dConfig};
use burn::nn::{LinearConfig, PaddingConfig2d, Relu};
use burn::tensor::{backend::Backend, Tensor};

#[derive(burn::module::Module, Debug)]
pub struct LeNet5<B: Backend> {
    conv1: burn::nn::conv::Conv2d<B>,
    pool1: AvgPool2d,
    conv2: burn::nn::conv::Conv2d<B>,
    pool2: AvgPool2d,
    fc1: burn::nn::Linear<B>,
    fc2: burn::nn::Linear<B>,
    fc3: burn::nn::Linear<B>,
    activation: Relu,
}

impl<B: Backend> LeNet5<B> {
    pub fn new(device: &B::Device) -> Self {
        // MNIST input is 28x28.
        // conv5x5(valid) => 24x24, avgpool2x2 => 12x12
        // conv5x5(valid) => 8x8,  avgpool2x2 => 4x4
        // Flatten: 16 * 4 * 4 = 256
        let conv1 = Conv2dConfig::new([1, 6], [5, 5])
            .with_padding(PaddingConfig2d::Valid)
            .init(device);
        let pool1 = AvgPool2dConfig::new([2, 2])
            .with_strides([2, 2])
            .with_padding(PaddingConfig2d::Valid)
            .init();

        let conv2 = Conv2dConfig::new([6, 16], [5, 5])
            .with_padding(PaddingConfig2d::Valid)
            .init(device);
        let pool2 = AvgPool2dConfig::new([2, 2])
            .with_strides([2, 2])
            .with_padding(PaddingConfig2d::Valid)
            .init();

        let fc1 = LinearConfig::new(256, 120).init(device);
        let fc2 = LinearConfig::new(120, 84).init(device);
        let fc3 = LinearConfig::new(84, 10).init(device);

        Self {
            conv1,
            pool1,
            conv2,
            pool2,
            fc1,
            fc2,
            fc3,
            activation: Relu::new(),
        }
    }

    pub fn forward(&self, input: Tensor<B, 3>) -> Tensor<B, 2> {
        let [batch_size, height, width] = input.dims();

        let x = input.reshape([batch_size, 1, height, width]);
        let x = self.activation.forward(self.conv1.forward(x));
        let x = self.pool1.forward(x);

        let x = self.activation.forward(self.conv2.forward(x));
        let x = self.pool2.forward(x);

        let [batch_size, channels, height, width] = x.dims();
        let x = x.reshape([batch_size, channels * height * width]);

        let x = self.activation.forward(self.fc1.forward(x));
        let x = self.activation.forward(self.fc2.forward(x));
        self.fc3.forward(x)
    }
}

#[cfg(feature = "train")]
mod training_impls {
    use super::LeNet5;
    use crate::lenet::data::MnistBatch;
    use burn::nn::loss::CrossEntropyLossConfig;
    use burn::tensor::backend::AutodiffBackend;
    use burn::train::{ClassificationOutput, InferenceStep, TrainOutput, TrainStep};

    impl<B> LeNet5<B>
    where
        B: burn::tensor::backend::Backend,
    {
        fn forward_classification(&self, item: MnistBatch<B>) -> ClassificationOutput<B> {
            let targets = item.targets;
            let output = self.forward(item.images);
            let loss = CrossEntropyLossConfig::new()
                .init(&output.device())
                .forward(output.clone(), targets.clone());

            ClassificationOutput::new(loss, output, targets)
        }
    }

    impl<B> TrainStep for LeNet5<B>
    where
        B: AutodiffBackend,
    {
        type Input = MnistBatch<B>;
        type Output = ClassificationOutput<B>;

        fn step(&self, item: Self::Input) -> TrainOutput<Self::Output> {
            let output = self.forward(item.images);
            let targets = item.targets;

            let loss = CrossEntropyLossConfig::new()
                .init(&output.device())
                .forward(output.clone(), targets.clone());

            let grads = loss.backward();

            let output = ClassificationOutput::new(loss, output, targets);
            TrainOutput::new(self, grads, output)
        }
    }

    impl<B> InferenceStep for LeNet5<B>
    where
        B: burn::tensor::backend::Backend,
    {
        type Input = MnistBatch<B>;
        type Output = ClassificationOutput<B>;

        fn step(&self, item: Self::Input) -> Self::Output {
            self.forward_classification(item)
        }
    }
}

