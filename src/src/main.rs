// This is just an example demonstration of the neural network's application. 

use neural_network::network::Network;
use neural_network::config::constants::*;
use rand::RngExt;

// Number of steps to, interval of steps to report, and number of test samples to produce. 
const TRAIN_STEPS: usize = 200000;
const REPORT_EVERY: usize = 20000;
const TEST_SAMPLES: usize = 2000;

// Random inputs in [0, 1) are generated. The goal is for the network to 
// output 0 if inputs[0] > inputs[1], and otherwise output 1.
fn make_sample() -> ([f32; INPUTS], [f32; OUTPUTS]) {
    let mut rng = rand::rng();
    let mut inputs = [0.0f32; INPUTS];
    for v in inputs.iter_mut() {
        *v = rng.random_range(0.0..1.0);
    }

    let expected = if inputs[0] > inputs[1] { [1.0, 0.0] } else { [0.0, 1.0] };
    (Network::scale_inputs(inputs), expected)
}

// Calculate the fraction of fresh samples where the strongest output neuron 
// is the correct one, hence giving overall correct accuracy assuming we simply
// select the neuron with the strongest output.
fn accuracy(net: &Network) -> f32 {
    let mut correct = 0;
    for _ in 0..TEST_SAMPLES {
        let (inputs, expected) = make_sample();

        // The outputs are the last layer of the network after processing inputs.
        let activations = net.process(inputs);
        let outputs = activations.last().unwrap();

        let predicted = if outputs[0] > outputs[1] { 0 } else { 1 };
        let target = if expected[0] > expected[1] { 0 } else { 1 };
        if predicted == target {
            correct += 1;
        }
    }
    correct as f32 / TEST_SAMPLES as f32
}

fn main() -> std::io::Result<()> {
    let mut net = Network::new();
    println!("untrained accuracy: {:.1}%", accuracy(&net) * 100.0);

    // Train the neural network by generating inputs and expected outputs, and
    // since this is supervised learning we can run full_process to backpropagate the
    // result.
    for step in 1..=TRAIN_STEPS {
        let (inputs, expected) = make_sample();
        net.full_process(inputs, expected);

        if step % REPORT_EVERY == 0 {
            println!("step {step}: accuracy {:.1}%", accuracy(&net) * 100.0);
        }
    }

    // Save the trained network.
    net.export_network()?;
    println!("exported network to {NETWORK_FILE}");

    // Load in a brand new random network and test it.
    let mut loaded = Network::new();
    println!("fresh random network accuracy: {:.1}%", accuracy(&loaded) * 100.0);

    // Import our trained network and apply it to our currently random one, then test it.
    loaded.import_network()?;
    println!("after import accuracy: {:.1}%", accuracy(&loaded) * 100.0);

    Ok(())
}
