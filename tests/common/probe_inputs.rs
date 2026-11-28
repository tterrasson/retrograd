//! Deterministic inputs shared by CPU-to-device operation probes.

/// Generates deterministic f32 values in [-range, range] using xorshift64*.
pub fn pseudo_random(n: usize, seed: u64, range: f32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
            // The top 24 bits fit exactly in an f32.
            let unit = (bits as f32) / 16_777_216.0;
            (unit * 2.0 - 1.0) * range
        })
        .collect()
}

/// Turns each row into a softmax distribution.
pub fn softmax_rows(values: &[f32], width: usize) -> Vec<f32> {
    assert_eq!(values.len() % width, 0);
    let mut output = values.to_vec();
    for row in output.chunks_exact_mut(width) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for value in row.iter_mut() {
            *value = (*value - max).exp();
        }
        let sum = row.iter().sum::<f32>();
        for value in row {
            *value /= sum;
        }
    }
    output
}
