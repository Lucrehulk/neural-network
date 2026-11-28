// Neural Network logic.
pub const INPUTS: usize = 53;
pub const INPUT_SCALARS: [f32; INPUTS] = [1.0; 53];
pub const OUTPUTS: usize = 2;
pub const HIDDEN_LAYERS: usize = 3;
pub const NEURONS_PER_HIDDEN_LAYER: usize = 64;
pub const NUDGE: f32 = 0.05;

// [LOW, HIGH) bounds for weights and biases to be initially randomly set to for a network.
pub const WEIGHTS_AND_BIASES_LOW: f32 = -0.25;
pub const WEIGHTS_AND_BIASES_HIGH: f32 = 0.25;

// File location to write and read from.
pub const NETWORK_FILE: &str = "./network.bin";
