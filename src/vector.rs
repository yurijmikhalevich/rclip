//! The stored form of image embeddings: a scale and one signed byte per dimension, a quarter of the size of 32-bit
//! floats. Search quantizes its query the same way and scores with integer multiply-adds, which is faster too; the
//! rounding changes search results less than the differences between Core ML and ONNX Runtime do.

use crate::model::VECTOR_SIZE;

/// A little-endian float32 scale, then one byte per dimension.
pub const ENCODED_LEN: usize = 4 + VECTOR_SIZE;

pub fn encode(embedding: &[f32]) -> Vec<u8> {
  let (scale, values) = quantize(embedding.iter().map(|value| f64::from(*value)));
  (scale as f32).to_le_bytes().into_iter().chain(values.into_iter().flat_map(i8::to_le_bytes)).collect()
}

/// A query quantized like the embeddings it scores.
pub struct Query {
  scale: f64,
  values: [i8; VECTOR_SIZE],
}

impl Query {
  pub fn new(features: &[f64]) -> Self {
    let (scale, values) = quantize(features.iter().copied());
    Query { scale, values }
  }

  /// The dot product of the query with an [`encode`]d embedding.
  pub fn score(&self, embedding: &[u8]) -> f64 {
    debug_assert_eq!(embedding.len(), ENCODED_LEN);
    let scale = f32::from_le_bytes(embedding[..4].try_into().expect("four bytes"));
    let values = &embedding[4..];
    let sum: i32 =
      self.values.iter().zip(values).map(|(a, b)| i32::from(*a) * i32::from(i8::from_le_bytes([*b]))).sum();
    f64::from(sum) * self.scale * f64::from(scale)
  }
}

/// Scales the values so that the largest magnitude becomes 127 and rounds them; returns the scale that undoes it.
fn quantize(values: impl Iterator<Item = f64> + Clone) -> (f64, [i8; VECTOR_SIZE]) {
  let scale = values.clone().fold(0.0, |max: f64, value| max.max(value.abs())) / 127.0;
  let mut quantized = [0; VECTOR_SIZE];
  if scale > 0.0 {
    for (quantized, value) in quantized.iter_mut().zip(values) {
      *quantized = (value / scale).round() as i8;
    }
  }
  (scale, quantized)
}

#[cfg(test)]
mod tests {
  use super::*;

  fn unit_vector(seed: f64) -> Vec<f64> {
    let values: Vec<f64> = (0..VECTOR_SIZE).map(|i| (i as f64 * seed).sin()).collect();
    let norm = values.iter().map(|value| value * value).sum::<f64>().sqrt();
    values.iter().map(|value| value / norm).collect()
  }

  #[test]
  fn encodes_into_a_scale_and_a_byte_per_dimension() {
    let embedding: Vec<f32> = unit_vector(0.37).iter().map(|value| *value as f32).collect();
    assert_eq!(encode(&embedding).len(), ENCODED_LEN);
  }

  #[test]
  fn scores_like_the_dot_product_of_the_unquantized_vectors() {
    for (a, b) in [(0.37, 0.41), (0.11, 0.9), (1.3, 1.3)] {
      let (query, embedding) = (unit_vector(a), unit_vector(b));
      let exact: f64 = query.iter().zip(&embedding).map(|(a, b)| a * b).sum();
      let embedding: Vec<f32> = embedding.iter().map(|value| *value as f32).collect();
      let score = Query::new(&query).score(&encode(&embedding));
      assert!((score - exact).abs() < 0.005, "{score} vs {exact}");
    }
  }

  #[test]
  fn scores_zero_vectors_as_zero() {
    let zero = encode(&[0.0; VECTOR_SIZE]);
    assert_eq!(Query::new(&unit_vector(0.37)).score(&zero), 0.0);
    assert_eq!(Query::new(&[0.0; VECTOR_SIZE]).score(&encode(&[1.0; VECTOR_SIZE])), 0.0);
  }
}
