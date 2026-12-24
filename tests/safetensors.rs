//! Damaged weight files must give an error, never a crash or wrong numbers.

use std::path::PathBuf;

use rust_infer::safetensors::SafeTensors;

/// Writes a file with the given header and data, and returns its path.
fn write(name: &str, header: &str, data: &[u8]) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.extend(data);
    std::fs::write(&path, bytes).unwrap();
    path
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn reads_the_right_bytes_for_each_tensor() {
    let header = r#"{"__metadata__":{"format":"pt"},
        "a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},
        "b":{"dtype":"F32","shape":[1,2],"data_offsets":[8,16]}}"#;
    let path = write("good", header, &floats(&[1.0, 2.0, 3.0, 4.0]));
    let file = SafeTensors::open(path).unwrap();
    assert_eq!(file.names().collect::<Vec<_>>(), ["a", "b"]);
    let b = file.tensor("b").unwrap();
    assert_eq!((b.shape, b.data), (vec![1, 2], vec![3.0, 4.0]));
    assert!(file.tensor("c").is_err());
}

#[test]
fn rejects_a_header_longer_than_the_file() {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("long");
    std::fs::write(&path, u64::MAX.to_le_bytes()).unwrap();
    assert!(SafeTensors::open(path).is_err());
}

#[test]
fn rejects_an_empty_file() {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("empty");
    std::fs::write(&path, []).unwrap();
    assert!(SafeTensors::open(path).is_err());
}

#[test]
fn rejects_offsets_past_the_end() {
    let header = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let path = write("truncated", header, &floats(&[1.0]));
    assert!(SafeTensors::open(path).is_err());
}

#[test]
fn rejects_a_shape_that_does_not_match_the_data() {
    let header = r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#;
    let path = write("shape", header, &floats(&[1.0, 2.0]));
    assert!(SafeTensors::open(path).unwrap().tensor("a").is_err());
}

#[test]
fn rejects_other_number_types() {
    let header = r#"{"a":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}"#;
    let path = write("dtype", header, &[0; 4]);
    assert!(SafeTensors::open(path).unwrap().tensor("a").is_err());
}
