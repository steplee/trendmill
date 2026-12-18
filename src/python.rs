use super::*;
mod reader;
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use std::{
    fs::{self, File, OpenOptions},
    io::BufWriter,
    sync::mpsc,
    thread,
    time::Duration,
};

#[derive(Default)]
struct Windows {
    pending: std::collections::BTreeMap<(u64, String), Vec<(u64, f64)>>,
    latest: u64,
    last_by_tag: std::collections::HashMap<String, u64>,
    dense: std::collections::BTreeSet<(u64, String)>,
}

impl Windows {
    fn push(&mut self, output: &mut impl Write, record: Record) -> io::Result<()> {
        self.latest = self.latest.max(record.step);
        if let Data::Raw(value) = record.data {
            let window = record.step / 50;
            let key = (window, record.tag.clone());
            let previous = self.last_by_tag.entry(record.tag).or_insert(record.step);
            if *previous != record.step && previous.abs_diff(record.step) < 10 {
                self.dense.insert(key.clone());
                let prior_key = (*previous / 50, key.1.clone());
                if self.pending.contains_key(&prior_key) {
                    self.dense.insert(prior_key);
                }
            }
            *previous = (*previous).max(record.step);
            self.pending
                .entry(key)
                .or_default()
                .push((record.step, value));
        } else {
            write_record(output, &record)?;
        }
        self.drain(output, false)
    }

    fn drain(&mut self, output: &mut impl Write, all: bool) -> io::Result<()> {
        while self
            .pending
            .first_key_value()
            .is_some_and(|((window, _), _)| all || *window < self.latest / 50)
        {
            let ((window, tag), mut values) = self.pending.pop_first().unwrap();
            values.sort_by_key(|(step, _)| *step);
            let dense = self.dense.remove(&(window, tag.clone()));
            // A flush can leave a single sample in a dense window. Keep its exact step.
            if values.len() > 1
                && (dense || values.windows(2).any(|pair| pair[1].0 - pair[0].0 < 10))
            {
                let count = values.len() as u64;
                let avg = values.iter().map(|(_, value)| value / count as f64).sum();
                let min = values
                    .iter()
                    .map(|(_, value)| *value)
                    .fold(f64::INFINITY, f64::min);
                let max = values
                    .iter()
                    .map(|(_, value)| *value)
                    .fold(f64::NEG_INFINITY, f64::max);
                write_record(
                    output,
                    &Record {
                        tag,
                        step: window * 50,
                        data: Data::Scalar {
                            avg,
                            min,
                            max,
                            count,
                        },
                    },
                )?;
            } else {
                for (step, value) in values {
                    write_record(
                        output,
                        &Record {
                            tag: tag.clone(),
                            step,
                            data: Data::Raw(value),
                        },
                    )?;
                }
            }
        }
        Ok(())
    }
}

enum Command {
    Records(Vec<Record>),
    Histogram {
        tag: String,
        step: u64,
        bins: Vec<f64>,
        counts: Vec<u64>,
    },
    Flush(mpsc::Sender<Result<(), String>>),
    Close,
}

#[pyclass]
struct NativeWriter {
    sender: Option<mpsc::SyncSender<Command>>,
    worker: Option<thread::JoinHandle<io::Result<()>>>,
}

fn validate_histogram(tag: &str, step: u64, bins: &[f64]) -> PyResult<()> {
    if !valid_path(tag)
        || tag.len() + MAX_HISTOGRAM_BINS * 9 + 64 > LIMIT
        || step > 9_007_199_254_740_991
        || !valid_bins(bins)
    {
        return Err(PyValueError::new_err("expected a valid tag, safe integer step, and 2 to 4097 finite, strictly increasing bin edges"));
    }
    Ok(())
}

fn runtime(error: impl ToString) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

#[pymethods]
impl NativeWriter {
    #[new]
    fn new(project_dir: &str, run_path: &str) -> PyResult<Self> {
        if !valid_path(run_path) {
            return Err(PyValueError::new_err("invalid run path"));
        }
        let dir = Path::new(project_dir).join(run_path).join(".trendmill");
        fs::create_dir_all(&dir).map_err(runtime)?;
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.join("writer.lock"))
            .map_err(runtime)?;
        fs2::FileExt::try_lock_exclusive(&lock).map_err(runtime)?;
        let next = segments(&dir)
            .map_err(runtime)?
            .last()
            .and_then(|path| path.file_stem()?.to_str()?.parse::<u64>().ok())
            .unwrap_or_default()
            .checked_add(1)
            .ok_or_else(|| runtime("segment limit reached"))?;
        let mut output = BufWriter::with_capacity(
            256 * 1024,
            OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(dir.join(format!("{next:020}.tml")))
                .map_err(runtime)?,
        );
        output.write_all(MAGIC).map_err(runtime)?;
        let (sender, receiver) = mpsc::sync_channel(64);
        let worker = thread::spawn(move || {
            let _lock: File = lock;
            let mut windows = Windows::default();
            let mut histogram_bins = std::collections::HashMap::new();
            loop {
                match receiver.recv_timeout(Duration::from_millis(200)) {
                    Ok(Command::Records(records)) => {
                        for record in records {
                            windows.push(&mut output, record)?;
                        }
                    }
                    Ok(Command::Histogram {
                        tag,
                        step,
                        bins,
                        counts,
                    }) => {
                        if histogram_bins.get(&tag) != Some(&bins) {
                            write_record(
                                &mut output,
                                &Record {
                                    tag: tag.clone(),
                                    step,
                                    data: Data::HistogramBins(bins.clone()),
                                },
                            )?;
                            histogram_bins.insert(tag.clone(), bins);
                        }
                        windows.push(
                            &mut output,
                            Record {
                                tag,
                                step,
                                data: Data::HistogramCounts(encode_counts(&counts)?),
                            },
                        )?;
                    }
                    Ok(Command::Flush(reply)) => {
                        let result = windows
                            .drain(&mut output, true)
                            .and_then(|_| output.flush())
                            .and_then(|_| output.get_ref().sync_data());
                        let _ =
                            reply.send(result.as_ref().map(|_| ()).map_err(ToString::to_string));
                        result?;
                    }
                    Ok(Command::Close) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                        windows.drain(&mut output, true)?;
                        output.flush()?;
                        return output.get_ref().sync_data();
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => output.flush()?,
                }
            }
        });
        Ok(Self {
            sender: Some(sender),
            worker: Some(worker),
        })
    }

    fn scalars(&self, py: Python<'_>, step: u64, values: Vec<(String, f64)>) -> PyResult<()> {
        if step > 9_007_199_254_740_991
            || values
                .iter()
                .any(|(tag, value)| !valid_path(tag) || !value.is_finite())
        {
            return Err(PyValueError::new_err(
                "expected valid tags, finite values and a safe integer step",
            ));
        }
        self.send(
            py,
            Command::Records(
                values
                    .into_iter()
                    .map(|(tag, value)| Record {
                        tag,
                        step,
                        data: Data::Raw(value),
                    })
                    .collect(),
            ),
        )
    }

    #[pyo3(signature = (tag, text, step=None))]
    fn text(&self, py: Python<'_>, tag: String, text: String, step: Option<u64>) -> PyResult<()> {
        if !valid_path(&tag)
            || step.is_some_and(|value| value > 9_007_199_254_740_991)
            || tag.len().saturating_add(text.len()).saturating_add(64) > LIMIT
        {
            return Err(PyValueError::new_err("invalid text record"));
        }
        self.send(
            py,
            Command::Records(vec![Record {
                tag,
                step: step.unwrap_or_default(),
                data: Data::Text { text, step },
            }]),
        )
    }

    fn image(&self, py: Python<'_>, step: u64, tag: String, image_bytes: Vec<u8>) -> PyResult<()> {
        if step > 9_007_199_254_740_991
            || !valid_path(&tag)
            || image_bytes.len() + tag.len() + 64 > LIMIT
            || image_content_type(&image_bytes).is_none()
        {
            return Err(PyValueError::new_err("invalid image record"));
        }
        self.send(
            py,
            Command::Records(vec![Record {
                tag,
                step,
                data: Data::Image(image_bytes),
            }]),
        )
    }

    fn embedding_snapshot(
        &self,
        py: Python<'_>,
        step: u64,
        tag: String,
        payload: Vec<u8>,
    ) -> PyResult<()> {
        if step > 9_007_199_254_740_991
            || !valid_path(&tag)
            || payload.len() + tag.len() + 64 > LIMIT
        {
            return Err(PyValueError::new_err("invalid embedding snapshot record"));
        }
        crate::embedding::decode(&payload).map_err(PyValueError::new_err)?;
        self.send(
            py,
            Command::Records(vec![Record {
                tag,
                step,
                data: Data::EmbeddingSnapshot(payload),
            }]),
        )
    }

    fn embedding_image(
        &self,
        py: Python<'_>,
        step: u64,
        tag: String,
        id: String,
        png: Vec<u8>,
    ) -> PyResult<()> {
        if step > 9_007_199_254_740_991
            || !valid_path(&tag)
            || id.is_empty()
            || id.len() > 256
            || id.contains(['\0', '\n', '\r'])
            || png.len() + tag.len() + id.len() + 64 > LIMIT
            || image_content_type(&png) != Some("image/png")
        {
            return Err(PyValueError::new_err("invalid embedding image record"));
        }
        self.send(
            py,
            Command::Records(vec![Record {
                tag,
                step,
                data: Data::EmbeddingImage { id, png },
            }]),
        )
    }

    fn histogram(
        &self,
        py: Python<'_>,
        step: u64,
        tag: String,
        bins: Vec<f64>,
        values: Vec<f64>,
    ) -> PyResult<()> {
        validate_histogram(&tag, step, &bins)?;
        let counts = py.allow_threads(|| {
            let mut counts = vec![0; bins.len() - 1];
            for value in values {
                if value.is_finite() && value >= bins[0] && value <= bins[bins.len() - 1] {
                    let index =
                        (bins.partition_point(|edge| *edge <= value) - 1).min(counts.len() - 1);
                    counts[index] += 1;
                }
            }
            counts
        });
        self.send(
            py,
            Command::Histogram {
                tag,
                step,
                bins,
                counts,
            },
        )
    }

    fn histogram_counts(
        &self,
        py: Python<'_>,
        step: u64,
        tag: String,
        bins: Vec<f64>,
        counts: Vec<u64>,
    ) -> PyResult<()> {
        validate_histogram(&tag, step, &bins)?;
        if counts.len() + 1 != bins.len()
            || counts.iter().map(|count| u128::from(*count)).sum::<u128>() > 9_007_199_254_740_991
        {
            return Err(PyValueError::new_err(
                "expected one nonnegative integer count per bin and a safe total",
            ));
        }
        self.send(
            py,
            Command::Histogram {
                tag,
                step,
                bins,
                counts,
            },
        )
    }

    fn self_attention(
        &self,
        py: Python<'_>,
        step: u64,
        tag: String,
        shape: (u32, u32, u32, u32, u32),
        images: Vec<Vec<u8>>,
        weights: Vec<f32>,
    ) -> PyResult<()> {
        use crate::extra::attention::{quantize, Layout};
        if !valid_path(&tag) || step > 9_007_199_254_740_991 {
            return Err(PyValueError::new_err("invalid self-attention tag or step"));
        }
        let (width, height, cell_width, cell_height, heads) = shape;
        let layout = Layout {
            width,
            height,
            cell_width,
            cell_height,
            heads,
        };
        let tag_len = tag.len();
        let batch = py
            .allow_threads(move || quantize(layout, images, weights, tag_len))
            .map_err(PyValueError::new_err)?;
        self.send(
            py,
            Command::Records(vec![Record {
                tag,
                step,
                data: Data::SelfAttention(batch),
            }]),
        )
    }

    fn image_attention(
        &self,
        py: Python<'_>,
        step: u64,
        tag: String,
        images: Vec<crate::extra::attention::ImageInput>,
        layers: Vec<crate::extra::attention::PyLayerInput>,
    ) -> PyResult<()> {
        use crate::extra::attention::{quantize_layers, Grid, Images, LayerInput, Mode};
        if !valid_path(&tag) || step > 9_007_199_254_740_991 {
            return Err(PyValueError::new_err("invalid image attention tag or step"));
        }
        let images = images
            .into_iter()
            .map(
                |((width, height, cell_width, cell_height), images)| Images {
                    grid: Grid {
                        width,
                        height,
                        cell_width,
                        cell_height,
                    },
                    images,
                },
            )
            .collect();
        let layers = layers
            .into_iter()
            .map(|(name, mode, heads, first, second)| {
                Ok(LayerInput {
                    name,
                    mode: Mode::parse(&mode)?,
                    heads,
                    matrices: [first, second],
                })
            })
            .collect::<Result<Vec<_>, &'static str>>()
            .map_err(PyValueError::new_err)?;
        let tag_len = tag.len();
        let batch = py
            .allow_threads(move || quantize_layers(images, layers, tag_len))
            .map_err(PyValueError::new_err)?;
        self.send(
            py,
            Command::Records(vec![Record {
                tag,
                step,
                data: Data::ImageAttention(batch),
            }]),
        )
    }

    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        let (reply, result) = mpsc::channel();
        self.send(py, Command::Flush(reply))?;
        py.allow_threads(move || result.recv())
            .map_err(runtime)?
            .map_err(runtime)
    }

    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        let sender = self.sender.take();
        let worker = self.worker.take();
        py.allow_threads(move || {
            if let Some(sender) = sender {
                let _ = sender.send(Command::Close);
            }
            if let Some(worker) = worker {
                worker
                    .join()
                    .map_err(|_| runtime("writer thread panicked"))?
                    .map_err(runtime)?;
            }
            Ok(())
        })
    }
}

impl NativeWriter {
    fn send(&self, py: Python<'_>, command: Command) -> PyResult<()> {
        let sender = self
            .sender
            .as_ref()
            .ok_or_else(|| runtime("writer is closed"))?;
        py.allow_threads(move || sender.send(command))
            .map_err(runtime)
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativeWriter>()?;
    module.add_class::<reader::SegmentReader>()
}
