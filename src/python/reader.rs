use crate::*;
use pyo3::{
    exceptions::PyOSError,
    prelude::*,
    types::{PyBytes, PyDict},
};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufRead, BufReader},
    path::PathBuf,
};

#[pyclass]
pub(super) struct SegmentReader {
    path: PathBuf,
    input: BufReader<File>,
    bins: HashMap<String, Vec<f64>>,
    done: bool,
}

#[pymethods]
impl SegmentReader {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let (input, done) = py
            .allow_threads(|| {
                let mut input = BufReader::new(File::open(&path)?);
                // A newly created writer segment may still have a buffered header.
                if input.fill_buf()?.is_empty() {
                    return Ok((input, true));
                }
                let mut magic = [0; MAGIC.len()];
                input.read_exact(&mut magic)?;
                if &magic != MAGIC {
                    return Err(io::Error::other("invalid log header"));
                }
                Ok((input, false))
            })
            .map_err(|error| path_error(&path, error))?;
        Ok(Self {
            path,
            input,
            bins: HashMap::new(),
            done,
        })
    }

    #[pyo3(signature = (kind, tag, start, end, metadata))]
    fn next<'py>(
        &mut self,
        py: Python<'py>,
        kind: Option<&str>,
        tag: Option<&str>,
        start: Option<u64>,
        end: Option<u64>,
        metadata: bool,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        while !self.done {
            let record = py
                .allow_threads(|| read_record(&mut self.input))
                .map_err(|error| path_error(&self.path, error))?;
            let Some(Record {
                tag: name,
                step,
                data,
            }) = record
            else {
                self.done = true;
                break;
            };
            let event_kind = match &data {
                Data::HistogramBins(edges) => {
                    if kind.is_none_or(|k| k == "histogram") && tag.is_none_or(|t| t == name) {
                        if !valid_bins(edges) {
                            return Err(path_error(&self.path, "invalid histogram bin edges"));
                        }
                        self.bins.insert(name, edges.clone());
                    }
                    continue;
                }
                Data::Reserved(_) => continue,
                Data::Raw(_) | Data::Scalar { .. } => "scalar",
                Data::Text { .. } => "text",
                Data::Image(_) => "image",
                Data::HistogramCounts(_) => "histogram",
                Data::SelfAttention(_) => "self_attention",
                Data::ImageAttention(_) => "image_attention",
                Data::EmbeddingSnapshot(_) | Data::EmbeddingImage { .. } => continue,
            };
            let event_step = match &data {
                Data::Text { step, .. } => *step,
                _ => Some(step),
            };
            if kind.is_some_and(|k| k != event_kind)
                || tag.is_some_and(|t| t != name)
                || start.is_some_and(|s| event_step.is_none_or(|v| v < s))
                || end.is_some_and(|e| event_step.is_none_or(|v| v > e))
            {
                continue;
            }
            let event = PyDict::new(py);
            event.set_item("kind", event_kind)?;
            event.set_item("tag", &name)?;
            event.set_item("step", event_step)?;
            if metadata {
                return Ok(Some(event));
            }
            match data {
                Data::Raw(value) => scalar(&event, value, value, value, 1)?,
                Data::Scalar {
                    avg,
                    min,
                    max,
                    count,
                } => scalar(&event, avg, min, max, count)?,
                Data::Text { text, .. } => event.set_item("text", text)?,
                Data::Image(bytes) => {
                    let mime = image_content_type(&bytes)
                        .ok_or_else(|| path_error(&self.path, "unsupported image encoding"))?;
                    let format = if mime == "image/jpeg" { "jpeg" } else { "png" };
                    event.set_item("image", PyBytes::new(py, &bytes))?;
                    event.set_item("format", format)?;
                    if format == "png" {
                        event.set_item("png", PyBytes::new(py, &bytes))?;
                    }
                }
                Data::HistogramCounts(bytes) => {
                    let bins = self
                        .bins
                        .get(&name)
                        .ok_or_else(|| path_error(&self.path, "histogram bin edges missing"))?;
                    let counts =
                        decode_counts(&bytes).map_err(|err| path_error(&self.path, err))?;
                    if counts.len() + 1 != bins.len() {
                        return Err(path_error(&self.path, "histogram count length mismatch"));
                    }
                    event.set_item("bins", bins)?;
                    event.set_item("entropy", normalized_entropy(&counts))?;
                    event.set_item("counts", counts)?;
                }
                Data::SelfAttention(batch) => {
                    let bytes = extra::attention::response(step, batch)
                        .map_err(|err| path_error(&self.path, err))?;
                    event.set_item("payload", PyBytes::new(py, &bytes))?;
                }
                Data::ImageAttention(batch) => {
                    let bytes = extra::attention::layered_response(step, batch)
                        .map_err(|err| path_error(&self.path, err))?;
                    event.set_item("payload", PyBytes::new(py, &bytes))?;
                }
                Data::HistogramBins(_)
                | Data::Reserved(_)
                | Data::EmbeddingSnapshot(_)
                | Data::EmbeddingImage { .. } => unreachable!(),
            }
            return Ok(Some(event));
        }
        Ok(None)
    }
}

fn path_error(path: &Path, error: impl std::fmt::Display) -> PyErr {
    PyOSError::new_err(format!("{}: {error}", path.display()))
}

fn scalar(event: &Bound<'_, PyDict>, avg: f64, min: f64, max: f64, count: u64) -> PyResult<()> {
    event.set_item("avg", avg)?;
    event.set_item("min", min)?;
    event.set_item("max", max)?;
    event.set_item("count", count)
}
