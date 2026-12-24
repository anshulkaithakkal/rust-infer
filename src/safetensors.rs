//! Reads weights from the safetensors format.
//!
//! Layout: 8 bytes holding the header length (little-endian), a JSON header
//! mapping each name to its type, shape and byte range, then the raw numbers.
//! Everything in the header is checked before it is used, because a damaged
//! file should give an error, not a crash or wrong weights.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Error, ErrorKind, Read, Result, Seek, SeekFrom};
use std::path::Path;

use serde_json::Value;

/// The format's own limit on header size.
const MAX_HEADER: u64 = 100_000_000;

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Debug)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    begin: u64,
    end: u64,
}

#[derive(Debug)]
pub struct SafeTensors {
    file: File,
    data_start: u64,
    entries: BTreeMap<String, Entry>,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, message.into())
}

impl SafeTensors {
    /// Reads and checks the header. Tensor data stays on disk until asked for.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();

        let mut len = [0; 8];
        file.read_exact(&mut len)?;
        let header_len = u64::from_le_bytes(len);
        if header_len > MAX_HEADER || header_len > file_len - 8 {
            return Err(invalid(format!("header length {header_len} is too large")));
        }
        let mut header = vec![0; header_len as usize];
        file.read_exact(&mut header)?;
        let header: BTreeMap<String, Value> =
            serde_json::from_slice(&header).map_err(|e| invalid(format!("bad header: {e}")))?;

        let data_start = 8 + header_len;
        let data_len = file_len - data_start;
        let mut entries = BTreeMap::new();
        for (name, value) in header {
            if name == "__metadata__" {
                continue;
            }
            let entry = parse_entry(&value)
                .filter(|e| e.begin <= e.end && e.end <= data_len)
                .ok_or_else(|| invalid(format!("bad header entry for '{name}'")))?;
            entries.insert(name, entry);
        }
        Ok(Self {
            file,
            data_start,
            entries,
        })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Loads one `f32` tensor.
    pub fn tensor(&self, name: &str) -> Result<Tensor> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| Error::new(ErrorKind::NotFound, format!("no tensor '{name}'")))?;
        if entry.dtype != "F32" {
            return Err(invalid(format!("'{name}' is {}, not F32", entry.dtype)));
        }
        let bytes = entry.end - entry.begin;
        let expected = entry
            .shape
            .iter()
            .try_fold(4u64, |total, &n| total.checked_mul(n as u64));
        if expected != Some(bytes) {
            return Err(invalid(format!(
                "'{name}' has the wrong size for its shape"
            )));
        }

        let mut raw = vec![0; bytes as usize];
        let mut file = &self.file;
        file.seek(SeekFrom::Start(self.data_start + entry.begin))?;
        file.read_exact(&mut raw)?;
        let data = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        Ok(Tensor {
            shape: entry.shape.clone(),
            data,
        })
    }
}

fn parse_entry(value: &Value) -> Option<Entry> {
    let shape = value.get("shape")?.as_array()?;
    let [begin, end] = value.get("data_offsets")?.as_array()?.as_slice() else {
        return None;
    };
    Some(Entry {
        dtype: value.get("dtype")?.as_str()?.to_owned(),
        shape: shape
            .iter()
            .map(|n| n.as_u64().map(|n| n as usize))
            .collect::<Option<_>>()?,
        begin: begin.as_u64()?,
        end: end.as_u64()?,
    })
}
