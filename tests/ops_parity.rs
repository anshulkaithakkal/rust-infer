//! Compares each operation with values computed by PyTorch.
//! Regenerate the fixture with `python tools/make_ops_fixture.py`.

use rust_infer::ops;
use rust_infer::safetensors::{SafeTensors, Tensor};

const TOLERANCE: f32 = 1e-5;

fn load(name: &str) -> Tensor {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/ops.safetensors"
    );
    SafeTensors::open(path).unwrap().tensor(name).unwrap()
}

#[track_caller]
fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        // Written so that NaN fails too.
        let close = (a - e).abs() <= TOLERANCE;
        assert!(close, "element {i}: got {a}, PyTorch says {e}");
    }
}

#[test]
fn linear_matches() {
    let (x, w, b) = (load("linear.x"), load("linear.w"), load("linear.b"));
    let expected = load("linear.out");
    // GPT-2 files store weights as inputs x outputs, so flip them first.
    let w = ops::transpose(&w.data, w.shape[0], w.shape[1]);
    let mut out = vec![0.0; expected.data.len()];
    ops::linear(&mut out, &x.data, &w, &b.data);
    assert_close(&out, &expected.data);
}

#[test]
fn softmax_matches() {
    let mut x = load("softmax.x");
    for row in x.data.chunks_exact_mut(x.shape[1]) {
        ops::softmax(row);
    }
    assert_close(&x.data, &load("softmax.out").data);
}

#[test]
fn layer_norm_matches() {
    let mut x = load("norm.x");
    let (scale, shift) = (load("norm.scale"), load("norm.shift"));
    for row in x.data.chunks_exact_mut(x.shape[1]) {
        ops::layer_norm(row, &scale.data, &shift.data, 1e-5);
    }
    assert_close(&x.data, &load("norm.out").data);
}

#[test]
fn gelu_matches() {
    let mut x = load("gelu.x");
    ops::gelu(&mut x.data);
    assert_close(&x.data, &load("gelu.out").data);
}
