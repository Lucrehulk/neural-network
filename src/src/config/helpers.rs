use std::io;

// Our activation function for the network.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// We'll need to compute the sigmoid's derivative in order to perform gradient-descent.
pub fn sigmoid_derivative(sigmoid_x: f32) -> f32 {
    sigmoid_x * (1.0 - sigmoid_x)
}

// File logic helpers

pub fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

pub fn next_line<'a>(lines: &mut std::str::Lines<'a>) -> io::Result<&'a str> {
    lines.next().ok_or_else(|| bad("unexpected end of file"))
}