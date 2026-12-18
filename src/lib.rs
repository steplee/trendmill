use bincode::Options;
use serde::{Deserialize, Serialize};
use std::io::{self, Read, Write};
use std::path::Path;

#[doc(hidden)]
pub mod extra;
mod embedding;

#[doc(hidden)]
pub fn decode_embedding(bytes: &[u8]) -> io::Result<serde_json::Value> {
    embedding::decode(bytes).map_err(io::Error::other)?;
    serde_json::from_slice(bytes).map_err(io::Error::other)
}

pub const MAGIC: &[u8; 8] = b"TRENDM01";
pub const LIMIT: usize = 64 * 1024 * 1024;

pub fn image_content_type(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some("image/jpeg")
    } else {
        None
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub enum Data {
    Scalar {
        avg: f64,
        min: f64,
        max: f64,
        count: u64,
    },
    Image(Vec<u8>),
    Reserved(Vec<u8>),
    Raw(f64),
    HistogramBins(Vec<f64>),
    HistogramCounts(Vec<u8>),
    SelfAttention(extra::attention::Batch),
    ImageAttention(extra::attention::LayeredBatch),
    Text { text: String, step: Option<u64> },
    EmbeddingSnapshot(Vec<u8>),
    EmbeddingImage { id: String, png: Vec<u8> },
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Record {
    pub tag: String,
    pub step: u64,
    pub data: Data,
}

pub const MAX_HISTOGRAM_BINS: usize = 4096;

pub fn valid_bins(edges: &[f64]) -> bool {
    (2..=MAX_HISTOGRAM_BINS + 1).contains(&edges.len())
        && edges.iter().all(|edge| edge.is_finite())
        && edges.windows(2).all(|pair| pair[0] < pair[1])
        && (edges[edges.len() - 1] - edges[0]).is_finite()
}

pub fn encode_counts(counts: &[u64]) -> io::Result<Vec<u8>> {
    bincode::DefaultOptions::new()
        .with_varint_encoding()
        .serialize(counts)
        .map_err(io::Error::other)
}

pub fn decode_counts(bytes: &[u8]) -> io::Result<Vec<u64>> {
    bincode::DefaultOptions::new()
        .with_varint_encoding()
        .with_limit(bytes.len() as u64)
        .deserialize(bytes)
        .map_err(io::Error::other)
}

pub fn normalized_entropy(counts: &[u64]) -> Option<f64> {
    let total = counts.iter().map(|count| *count as f64).sum::<f64>();
    if total == 0.0 {
        return None;
    }
    if counts.len() == 1 {
        return Some(0.0);
    }
    let entropy = counts
        .iter()
        .filter(|count| **count != 0)
        .map(|count| {
            let probability = *count as f64 / total;
            -probability * probability.ln()
        })
        .fold(0.0, |sum, term| sum + term);
    Some((entropy / (counts.len() as f64).ln()).clamp(0.0, 1.0))
}

pub fn valid_path(path: &str) -> bool {
    path.split('/').all(|part| {
        !part.is_empty()
            && part != "."
            && part != ".."
            && part != ".trendmill"
            && !part.contains(['\\', '\0'])
    })
}

pub fn write_record(out: &mut impl Write, record: &Record) -> io::Result<()> {
    let bytes = bincode::serialize(record).map_err(io::Error::other)?;
    if bytes.len() > LIMIT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "record too large",
        ));
    }
    out.write_all(&(bytes.len() as u32).to_le_bytes())?;
    out.write_all(&crc32fast::hash(&bytes).to_le_bytes())?;
    out.write_all(&bytes)
}

pub fn read_record(input: &mut impl Read) -> io::Result<Option<Record>> {
    let mut header = [0; 8];
    let incomplete = |err: io::Error| {
        if err.kind() == io::ErrorKind::UnexpectedEof {
            Ok(None)
        } else {
            Err(err)
        }
    };
    if let Err(err) = input.read_exact(&mut header) {
        return incomplete(err);
    }
    let length = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
    if length > LIMIT {
        return Err(io::Error::other("invalid frame length"));
    }
    let mut bytes = vec![0; length];
    if let Err(err) = input.read_exact(&mut bytes) {
        return incomplete(err);
    }
    if crc32fast::hash(&bytes) != u32::from_le_bytes(header[4..].try_into().unwrap()) {
        return Err(io::Error::other("frame checksum mismatch"));
    }
    bincode::deserialize(&bytes)
        .map(Some)
        .map_err(io::Error::other)
}

pub fn segments(dir: &Path) -> io::Result<Vec<std::path::PathBuf>> {
    let mut paths = std::fs::read_dir(dir)?
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "tml"))
        .collect::<Vec<_>>();
    paths.sort();
    Ok(paths)
}

#[cfg(feature = "python")]
mod python;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_counts_round_trip_compactly_and_normalize_entropy() {
        let counts = vec![0, 0, 32, 2, 70_000];
        let bytes = encode_counts(&counts).unwrap();
        assert!(bytes.len() < counts.len() * std::mem::size_of::<u64>());
        assert_eq!(decode_counts(&bytes).unwrap(), counts);
        assert_eq!(normalized_entropy(&[0, 0]), None);
        assert_eq!(normalized_entropy(&[8]), Some(0.0));
        assert_eq!(normalized_entropy(&[8, 0]), Some(0.0));
        assert_eq!(normalized_entropy(&[4, 4]), Some(1.0));
    }

    #[test]
    fn decodes_complete_frames_and_detects_corruption() {
        let mut bytes = Vec::new();
        write_record(
            &mut bytes,
            &Record {
                tag: "test/loss".into(),
                step: 50,
                data: Data::Scalar {
                    avg: 2.0,
                    min: 1.0,
                    max: 3.0,
                    count: 10,
                },
            },
        )
        .unwrap();
        let record = read_record(&mut bytes.as_slice()).unwrap().unwrap();
        assert_eq!(record.step, 50);
        assert!(matches!(record.data, Data::Scalar { count: 10, .. }));
        let last = bytes.len() - 1;
        assert!(read_record(&mut &bytes[..last]).unwrap().is_none());
        bytes[last] ^= 1;
        assert!(read_record(&mut bytes.as_slice()).is_err());
    }
}
