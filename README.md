# neural-network

A custom-built backpropagation neural network that can learn using both supervised learning and delayed-credit models.

The configuration for the network can be found in `config/constants.rs`.

## Overview

Upon being built, a network randomly selects values for each of its weights and biases in `[WEIGHTS_AND_BIASES_LOW, WEIGHTS_AND_BIASES_HIGH)` from the config.

The network uses the sigmoid activation function and a mean squared error cost. Inputs are scaled by multiplying each raw input by its matching entry in `INPUT_SCALARS` (set in `config/constants.rs`, all `1.0` by default). This is simple to use, but not as effective for skewed or uncentered input data.

Note that `process` does **not** scale inputs for you. Call `Network::scale_inputs` first if you want scaling applied.

## Training

The user can train the network in either a supervised or a delayed-credit manner.

### Supervised

In a supervised scenario, you already know the correct expected answer when you perform the forward pass, so you can backpropagate immediately. Use:

```rust
network.full_process(inputs: [f32; INPUTS], expected: [f32; OUTPUTS])
```

This performs the full forward pass and then the backpropagation.

### Delayed-credit

If the expected values are not known immediately after processing, call `process` first and keep its result until the expected values are determined:

```rust
let result = network.process(inputs);
// ... later, once the expected values are known ...
network.backpropagate(&result, expected);
```

`process(inputs: [f32; INPUTS])` returns a `Vec<Vec<f32>>` holding the activations of every layer (or hence the outputs of every neuron), which backpropagation requires. Entry `0` is the inputs themselves, entries `1..` are each layer's outputs in order, and the last entry is the final output. You must pass this whole structure to `backpropagate`. `expected` is the list of ideal output values that the cost calculation compares the network's outputs against.

## Saving and loading

`export_network` writes every layer's weights and then its biases to `NETWORK_FILE` as raw little-endian `f32` values as a bin file. `import_network` reads the file back and replaces the network's weights and biases with the ones from the file. 

## Callable functions of `Network`

| Function | Signature | Description |
| --- | --- | --- |
| `Network::new` | `() -> Network` | Builds a network with all weights and biases randomly set in `[WEIGHTS_AND_BIASES_LOW, WEIGHTS_AND_BIASES_HIGH)`. |
| `Network::with_range` | `(low: f32, high: f32) -> Network` | Same as `new`, but with a custom `[low, high)` range. |
| `Network::scale_inputs` | `(inputs: [f32; INPUTS]) -> [f32; INPUTS]` | Associated function (no instance needed). Multiplies each input by its `INPUT_SCALARS` entry. |
| `Network::process` | `(&self, inputs: [f32; INPUTS]) -> Vec<Vec<f32>>` | Forward pass. Returns the activations of every layer, starting with the inputs. The last entry is the final output. |
| `Network::backpropagate` | `(&mut self, activations: &[Vec<f32>], expected: [f32; OUTPUTS])` | Computes the gradients from the stored activations and the expected outputs, then performs one gradient-descent step on all weights and biases. |
| `Network::full_process` | `(&mut self, inputs: [f32; INPUTS], expected: [f32; OUTPUTS])` | `process` followed immediately by `backpropagate`. For supervised training. |
| `Network::export_network` | `(&self) -> io::Result<()>` | Writes the weights and biases to `NETWORK_FILE` as raw binary. Does not modify the network. |
| `Network::import_network` | `(&mut self) -> io::Result<()>` | Reads `NETWORK_FILE` and replaces the network's weights and biases. Errors if the file size does not match the current dimensions. |
