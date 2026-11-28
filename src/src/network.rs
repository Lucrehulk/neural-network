use std::fs;
use std::io;

use rand::RngExt;
use crate::config::constants::*;
use crate::config::helpers::*;

// One network layer.
struct Layer {
    number_inputs: usize,
    number_outputs: usize,
    weights: Vec<f32>,
    biases: Vec<f32>,
}

pub struct Network {
    // Entire layers size is hidden layers + 1 output layer,
    // we do not count input layers since they have no input flowing in,
    // we only want layers for which we need to calculate the activation of.
    layers: Vec<Layer>,
}

// Builds an [input, output] array for each layer.
fn build_layers_inputs_and_outputs() -> Vec<[usize; 2]> {
    // First build a vector of neuron counts per layer:
    // [INPUTS, ...HIDDEN_LAYERS, OUTPUTS]
    let mut neurons_per_layer = vec![INPUTS];
    neurons_per_layer.extend(std::iter::repeat(NEURONS_PER_HIDDEN_LAYER).take(HIDDEN_LAYERS));
    neurons_per_layer.push(OUTPUTS);
    
    // Iterate over the neurons count vector in two windows, 
    // then build a new vector that conjoins
    // each two consecutive neurons count vector entries 
    // to make the [inputs, outputs] counts for each layer.
    neurons_per_layer.windows(2).map(|w| [w[0], w[1]]).collect()
}

impl Network {
    // Build a random starting set of weights and biases.
    pub fn new() -> Self {
        Self::with_range(WEIGHTS_AND_BIASES_LOW, WEIGHTS_AND_BIASES_HIGH)
    }

    // Select all weights and biases randomly within [low, high).
    pub fn with_range(low: f32, high: f32) -> Self {
        let mut rng = rand::rng();
        // Builds the inputs and outputs for each layer, those are number_inputs and number_outputs.
        let layers = build_layers_inputs_and_outputs().into_iter()
            .map(|[number_inputs, number_outputs]| Layer {
                number_inputs,
                number_outputs,
                // For each input there is a weight, and this repeats for each output, 
                // so there are number_inputs * number_outputs weights.
                weights: (0..number_inputs * number_outputs).map(|_| rng.random_range(low..high)).collect(),
                // There is only a single bias for each neuron, so there's number_outputs biases.
                biases: (0..number_outputs).map(|_| rng.random_range(low..high)).collect(),
            }).collect();
        Network { layers }
    }

    // Normalize each raw input by scaling it by its INPUT_SCALARS entry,
    // though this is not as effective when the mean of the input is not centered.
    // For simplicity, though, we will use this method.
    pub fn scale_inputs(inputs: [f32; INPUTS]) -> [f32; INPUTS] {
        let mut scaled = [0.0; INPUTS];
        for i in 0..INPUTS {
            scaled[i] = inputs[i] * INPUT_SCALARS[i];
        }
        scaled
    }

    // A full process of passing in inputs and generating the outputs. 
    pub fn process(&self, inputs: [f32; INPUTS]) -> Vec<Vec<f32>> {
        // Initially, the previous layer outputs are just the initial inputs,
        // so we initialize it to that. These previous outputs become the current inputs.
        let mut previous_layer_outputs: Vec<f32> = inputs.to_vec();

        // Remember every layer's output, starting with the inputs themselves.
        let mut all_outputs: Vec<Vec<f32>> = vec![previous_layer_outputs.clone()];

        for layer in &self.layers {
            let mut output = Vec::with_capacity(layer.number_outputs);

            // Compute sigmoid(Σ_k (w_jk * i_k) + b_j).
            // The previous layer's outputs are our inputs for this layer,
            // and sigmoid is our activation function.
            for n in 0..layer.number_outputs {
                // Slice the weights for our current neuron using n*s..(n+1)*s indexing.
                let neuron_weights = &layer.weights[n * layer.number_inputs..(n + 1) * layer.number_inputs];
                // Initialize the sum with the bias.
                let mut sum = layer.biases[n];
                // Sum the products of weight * input by zipping them together into a
                // single iterator of (weight, input) pairs.
                for (weight, input) in neuron_weights.iter().zip(&previous_layer_outputs) {
                    sum += weight * input;
                }
                // Apply the activation function and push the output.
                output.push(sigmoid(sum));
            }

            previous_layer_outputs = output;
            // Save a copy of this layer's output, which we need for backpropagation.
            all_outputs.push(previous_layer_outputs.clone());
        }

        // Return the entire list so we can perform backpropagation, the last entry
        // contains the final output values.
        all_outputs
    }

    // Backpropagate and perform gradient-descent to adjust weights and biases,
    // which teaches the network the correct neurons to fire.
    pub fn backpropagate(&mut self, activations: &[Vec<f32>], expected: [f32; OUTPUTS]) {
        let num_layers = self.layers.len();

        // deltas[l][j] = ∂C / ∂Z_j for neuron j at layer l. 
        // The idea is that, given the formula Z_j = Σ_k (w_jk * i_k) + b_j
        // and calculating its partial derivatives with respect to w_jk and b_j,
        // you get i_k and 1 respectively, which can then be plugged into
        // this chain rule:
        // ∂C/∂w_jk = (∂C/∂Z_j) * (∂Z_j/∂w_jk) = delta_j * i_k
        // ∂C/∂b_j = (∂C/∂Z_j) * (∂Z_j/∂b_j) = delta_j * 1 = delta_j
        // Our goal is to then adjust each w_jk and b_j in the negative of their gradients,
        // which gives the direction of steepest descent for the cost/error--hence
        // (locally) minimizing error and improving accuracy.
        // Note that cost is an error measurement between the actual and expected outputs:
        // C = 1/N * Σ_{k=0}^{N - 1} (a_k − e_k)²
        let mut deltas: Vec<Vec<f32>> = vec![Vec::new(); num_layers];

        // outputs = last layer of the activations.
        let outputs = &activations[num_layers];
        
        // To get the delta for the final output neurons, we know we can directly calculate 
        // the cost from outputs by applying the mean square difference to those outputs:
        
        // C = 1/N * Σ_{k=0}^{N - 1} (a_k − e_k)²,
        // a_k = sigmoid(Z_k) ->
        // C = 1/N * Σ_{k=0}^{N - 1} (sigmoid(Z_k) − e_k)²
        
        // Derivating cost with respect to Z_j, where j ∈ [0, N - 1]:
        
        // only the sigma sum term with Z_j remains, all others disappear ->
        // ∂C / ∂Z_j = ∂(1/N * (sigmoid(Z_j) - e_j)²) / ∂Z_j, applying chain rule ->
        // ∂C / ∂Z_j = 2/N * (sigmoid(Z_j) - e_j) * sigmoid'(Z_j), or
        // since sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x)),
        // ∂C / ∂Z_j = 2/N * (sigmoid(Z_j) - e_j) * sigmoid(Z_j) * (1 - sigmoid(Z_j)).
        
        // Map the last index of deltas (which is the last layer, or hence outputs),
        // to the individual delta_j = (2/N) * (a_j - e_j) * a_j * (1 - a_j)
        // for each neuron j. 
        deltas[num_layers - 1] = (0..OUTPUTS).map(|j| {
            (2.0 / OUTPUTS as f32) * (outputs[j] - expected[j]) * sigmoid_derivative(outputs[j])
        }).collect();

        // Now we must find the delta for the hidden layers. Unlike the output layer,
        // we cannot calculate the direct cost and derivative it to find the delta.
        // Instead, we will "backpropagate" by going into each earlier layer, and calculating
        // the error it contributed to the layer ahead of it. delta[l][j] =  ∂C / ∂Z_j,
        // but for the non-output layer, C cannot directly depend on Z_j. The fix is
        // to apply the chain rule so that we not have to directly compute this derivative:

        // ∂C / ∂Z_j = ∂C/∂{output_j} * ∂{output_j}/∂Z_j. 
        // By definition, the output at neuron j, output_j = sigmoid(Z_j),
        // so ∂{output_j}/∂Z_j = sigmoid'(Z_j) = sigmoid(Z_j) * (1 - sigmoid(Z_j)).

        // We need to find ∂C/∂{output_j}. To do this, we can use the chain rule again,
        // and apply it to how the output for a neuron affects all other paths in the next
        // layer that use it, because derivatives exhibit linearity the derivative can be applied
        // to each individual term of the sigma sum: 
        // ∂C/∂{output_j} = Σ_n ∂C/∂Z_n * ∂Z_n/∂{output_j}, where Z_n is some arbitrary
        // weighted sum term in the next layer. By definition, ∂C/∂Z_n is the delta for 
        // a given neuron n, which is in the next layer. so it is just delta_n:
        // ∂C/∂{output_j} = Σ_n delta_n * ∂Z_n/∂{output_j}. Now ∂Z_n/∂{output_j} is simple,
        // because output_j in the previous layer is an input into Z_n in this layer, 
        // so only the weighted sum term with output_j is left for this derivative, meaning 
        // the derivative becomes: ∂Z_n/∂{output_j} = ∂/∂{output_j} (output_j * w_nj) = w_nj. 
        // Combining everything together then:
        // delta_j = ∂C/∂{output_j} * ∂{output_j}/∂Z_j = 
        // (Σ_n delta_n * w_nj) * sigmoid(Z_j) * (1 - sigmoid(Z_j)),
        // where each n indexes a neuron in the next layer, and j is the target neuron.

        // Iterate over each next layer from the output layer.
        for l in (0..num_layers - 1).rev() {
            // The next layer that is fed into.
            let next = &self.layers[l + 1];
            // The outputs of this layer, and inputs to the next layer.
            let layer_outputs = &activations[l + 1]; 
            let mut layer_deltas = Vec::with_capacity(self.layers[l].number_outputs);

            for j in 0..self.layers[l].number_outputs {
                // From the formula, we know our n_sum, 
                // Σ_n delta_n * w_nj = ∂C/∂{output_j}. We compute this.
                let mut n_sum = 0.0;
                for n in 0..next.number_outputs {
                    n_sum += next.weights[n * next.number_inputs + j] * deltas[l + 1][n];
                }
                // Multiply ∂C/∂{output_j} by ∂{output_j}/∂Z_j = sigmoid'(Z_j) = 
                // sigmoid(Z_j) * (1 - sigmoid(Z_j)) to get the total delta for this neuron.
                let a = layer_outputs[j];
                layer_deltas.push(n_sum * a * (1.0 - a));
            }
            deltas[l] = layer_deltas;
        }

        // Now correct every weight and bias by performing gradient descent.
        // Move in the direction of the negative gradient. This is the direction of steepest 
        // descent for C, which hence minimizes the error/cost locally, and by extension 
        // improves the accuracy of the neural network. We previously found:
        // ∂C/∂w_jk = (∂C/∂Z_j) * (∂Z_j/∂w_jk) = delta_j * i_k
        // ∂C/∂b_j = (∂C/∂Z_j) * (∂Z_j/∂b_j) = delta_j * 1 = delta_j
        // Our goal is to move some small step in the opposite direction of these
        // derivatives/gradients, meaning we can multiply our NUDGE (or learning rate) constant
        // to these partial derivatives, and subtract that amount from weight/bias so as to 
        // move the weight/bias in the opposite direction of what would increase cost or error.
        // Hence, for weights we take w_jk' = w_jk - NUDGE * delta_j * i_k, and for biases
        // b_j' = b_j - NUDGE * delta_j. 

        for (l, layer) in self.layers.iter_mut().enumerate() {
            // The previous outputs, or current inputs going into layer l.
            let previous_outputs = &activations[l];
            for j in 0..layer.number_outputs {
                let delta = deltas[l][j]; 
                // The weights of neuron j are indexed via j*s..(j+1)*s slicing. 
                let row = &mut layer.weights[j * layer.number_inputs..(j + 1) * layer.number_inputs];

                // Zip the weight w_jk, and the current input i_k together so they're in
                // a tuple pair, then perform w_jk' = w_jk - NUDGE * delta_j * i_k.
                for (weight, current_input) in row.iter_mut().zip(previous_outputs) {
                    *weight -= NUDGE * delta * current_input;
                }
                // Perform b_j' = b_j - NUDGE * delta_j for the neuron's bias.
                layer.biases[j] -= NUDGE * delta;
            }
        }
    }

    // Full process is for if you know all of your expected/ideal results before an input pass
    // process is made. Your expected results are deterministic, and you can therefore perform
    // backpropagation as soon as you calculate your outputs. If, however, the application is one
    // where your expected or target results will be known in the future, you cannot use this
    // as the backpropagation can only be computed once the actual target is known.
    pub fn full_process(&mut self, inputs: [f32; INPUTS], expected: [f32; OUTPUTS]) {
        let activations = self.process(inputs);
        self.backpropagate(&activations, expected)
    }

    // Write raw little-endian f32s to NETWORK_FILE per layer, all weights then all biases.
    pub fn export_network(&self) -> io::Result<()> {
        let total: usize = self.layers.iter().map(|l| l.weights.len() + l.biases.len()).sum();
        let mut bytes = Vec::with_capacity(total * 4);

        for layer in &self.layers {
            for v in layer.weights.iter().chain(&layer.biases) {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }

        fs::write(NETWORK_FILE, bytes)
    }

    // Read raw little-endian f32s from NETWORK_FILE and replace the weights and biases.
    pub fn import_network(&mut self) -> io::Result<()> {
        let bytes = fs::read(NETWORK_FILE)?;
        let dims = build_layers_inputs_and_outputs();

        let expected_floats: usize = dims.iter().map(|[i, o]| i * o + o).sum();
        if bytes.len() != expected_floats * 4 {
            return Err(bad(format!(
                "file size mismatch: expected {} bytes, got {}",
                expected_floats * 4,
                bytes.len()
            )));
        }

        let mut floats = bytes.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));

        let layers = dims.into_iter().map(|[number_inputs, number_outputs]| Layer {
            number_inputs,
            number_outputs,
            weights: floats.by_ref().take(number_inputs * number_outputs).collect(),
            biases: floats.by_ref().take(number_outputs).collect(),
        }).collect();

        self.layers = layers;
        Ok(())
    }
}
