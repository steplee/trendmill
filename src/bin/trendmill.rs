mod extra;

use _native::{
    decode_counts, decode_embedding, image_content_type, normalized_entropy, read_record,
    segments, valid_bins, Data, MAGIC,
};
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::{Html, IntoResponse},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufReader, Read, Seek},
    path::PathBuf,
    sync::{Arc, Mutex},
};
use tower_http::cors::CorsLayer;
use walkdir::WalkDir;

type Error = (StatusCode, String);
type Result<T> = std::result::Result<T, Error>;
fn bad(error: impl ToString) -> Error {
    (StatusCode::BAD_REQUEST, error.to_string())
}

#[derive(Clone, Serialize, Deserialize)]
struct Project {
    id: u64,
    path: PathBuf,
}

#[derive(Clone)]
struct App {
    live: Arc<extra::live::Live>,
    projects: Arc<Mutex<Vec<Project>>>,
    registry: PathBuf,
    index: Arc<Mutex<BTreeMap<PathBuf, Segment>>>,
}

#[derive(Clone, Serialize)]
struct Point {
    step: u64,
    avg: f64,
    min: f64,
    max: f64,
    count: u64,
}

#[derive(Clone)]
enum Value {
    Scalar(Point),
    Image,
    Text { text: String, step: Option<u64> },
    Attention,
    Histogram { bins: Arc<[f64]>, counts: Vec<u8> },
    Embedding(serde_json::Value),
    EmbeddingImage(String),
}

struct Entry {
    tag: String,
    step: u64,
    offset: u64,
    value: Value,
}

#[derive(Default)]
struct Segment {
    file_id: Option<(u64, u64)>,
    offset: u64,
    entries: Vec<Entry>,
    histogram_bins: BTreeMap<String, Arc<[f64]>>,
    error: Option<String>,
}

struct Run {
    name: String,
    files: Vec<PathBuf>,
}

fn project(app: &App, id: u64) -> Result<Project> {
    app.projects
        .lock()
        .unwrap()
        .iter()
        .find(|p| p.id == id)
        .cloned()
        .ok_or((StatusCode::NOT_FOUND, "unknown project".into()))
}

async fn projects(State(app): State<App>) -> Json<Vec<Project>> {
    Json(app.projects.lock().unwrap().clone())
}

#[derive(Deserialize)]
struct Register {
    path: PathBuf,
}

async fn register(State(app): State<App>, Json(form): Json<Register>) -> Result<Json<Project>> {
    let path = form.path.canonicalize().map_err(bad)?;
    if !path.is_dir() {
        return Err(bad("project path must be a directory"));
    }
    let mut projects = app.projects.lock().unwrap();
    if let Some(existing) = projects.iter().find(|p| p.path == path) {
        return Ok(Json(existing.clone()));
    }
    let entry = Project {
        id: projects.last().map_or(1, |p| p.id + 1),
        path,
    };
    let mut updated = projects.clone();
    updated.push(entry.clone());
    let temporary = app.registry.with_extension("tmp");
    fs::write(
        &temporary,
        serde_json::to_vec_pretty(&updated).map_err(bad)?,
    )
    .map_err(bad)?;
    fs::rename(temporary, &app.registry).map_err(bad)?;
    *projects = updated;
    Ok(Json(entry))
}

fn refresh(app: &App, project: &Project) -> Result<Vec<Run>> {
    if !project.path.is_dir() {
        return Err(bad("project directory is unavailable"));
    }
    let mut runs = Vec::new();
    let mut dirs = WalkDir::new(&project.path).sort_by_file_name().into_iter();
    while let Some(Ok(entry)) = dirs.next() {
        if !entry.file_type().is_dir() || entry.file_name() != ".trendmill" {
            continue;
        }
        dirs.skip_current_dir();
        let dir = entry.path();
        let name = dir
            .parent()
            .unwrap()
            .strip_prefix(&project.path)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let files = segments(dir).map_err(bad)?;
        runs.push(Run { name, files });
    }
    let mut index = app.index.lock().unwrap();
    for run in &runs {
        for path in &run.files {
            let segment = index.entry(path.clone()).or_default();
            if let Err(error) = tail(path, segment) {
                segment.error = Some(error.to_string());
            }
        }
    }
    Ok(runs)
}

fn tail(path: &PathBuf, segment: &mut Segment) -> std::io::Result<()> {
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    #[cfg(unix)]
    let file_id = {
        use std::os::unix::fs::MetadataExt;
        Some((metadata.dev(), metadata.ino()))
    };
    #[cfg(not(unix))]
    let file_id = None;
    if segment.file_id != file_id || metadata.len() < segment.offset {
        *segment = Segment {
            file_id,
            ..Segment::default()
        };
    }
    if segment.error.is_some() || (segment.offset != 0 && metadata.len() == segment.offset) {
        return Ok(());
    }
    let mut input = BufReader::new(file);
    if segment.offset == 0 {
        let mut magic = [0; 8];
        match input.read_exact(&mut magic) {
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(()),
            result => result?,
        }
        if &magic != MAGIC {
            return Err(std::io::Error::other("invalid log header"));
        }
        segment.offset = 8;
    }
    input.seek(std::io::SeekFrom::Start(segment.offset))?;
    while let Some(record) = read_record(&mut input)? {
        let step = record.step;
        let value = match record.data {
            Data::Raw(avg) => Some(Value::Scalar(Point {
                step,
                avg,
                min: avg,
                max: avg,
                count: 1,
            })),
            Data::Scalar {
                avg,
                min,
                max,
                count,
            } => Some(Value::Scalar(Point {
                step,
                avg,
                min,
                max,
                count,
            })),
            Data::Image(_) => Some(Value::Image),
            Data::Text { text, step } => Some(Value::Text { text, step }),
            Data::SelfAttention(_) | Data::ImageAttention(_) => Some(Value::Attention),
            Data::EmbeddingSnapshot(payload) => Some(Value::Embedding(decode_embedding(&payload)?)),
            Data::EmbeddingImage { id, .. } => Some(Value::EmbeddingImage(id)),
            Data::Reserved(_) => None,
            Data::HistogramBins(bins) => {
                if !valid_bins(&bins) {
                    return Err(std::io::Error::other("invalid histogram bin edges"));
                }
                segment
                    .histogram_bins
                    .insert(record.tag.clone(), bins.into());
                None
            }
            Data::HistogramCounts(counts) => {
                let bins = segment
                    .histogram_bins
                    .get(&record.tag)
                    .ok_or_else(|| std::io::Error::other("histogram bin edges missing"))?;
                if decode_counts(&counts)?.len() + 1 != bins.len() {
                    return Err(std::io::Error::other("histogram count length mismatch"));
                }
                Some(Value::Histogram {
                    bins: bins.clone(),
                    counts,
                })
            }
        };
        if let Some(value) = value {
            segment.entries.push(Entry {
                tag: record.tag,
                step,
                offset: segment.offset,
                value,
            });
        }
        segment.offset = input.stream_position()?;
    }
    Ok(())
}

async fn background<T: Send + 'static>(
    task: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(task).await.map_err(bad)?
}

#[derive(Serialize)]
struct Catalog {
    runs: Vec<RunInfo>,
}
#[derive(Serialize)]
struct RunInfo {
    name: String,
    scalars: BTreeSet<String>,
    images: BTreeSet<String>,
    text: BTreeSet<String>,
    text_steps: BTreeMap<String, BTreeSet<u64>>,
    image_steps: BTreeMap<String, BTreeSet<u64>>,
    histograms: BTreeSet<String>,
    histogram_steps: BTreeMap<String, BTreeSet<u64>>,
    attention: BTreeSet<String>,
    attention_steps: BTreeMap<String, BTreeSet<u64>>,
    embeddings: BTreeSet<String>,
    embedding_steps: BTreeMap<String, BTreeSet<u64>>,
    errors: Vec<String>,
}

async fn catalog(State(app): State<App>, Path(id): Path<u64>) -> Result<Json<Catalog>> {
    background(move || {
        let runs = refresh(&app, &project(&app, id)?)?;
        let index = app.index.lock().unwrap();
        Ok(Json(Catalog {
            runs: runs
                .into_iter()
                .map(|run| {
                    let mut info = RunInfo {
                        name: run.name,
                        scalars: BTreeSet::new(),
                        images: BTreeSet::new(),
                        text: BTreeSet::new(),
                        text_steps: BTreeMap::new(),
                        image_steps: BTreeMap::new(),
                        histograms: BTreeSet::new(),
                        histogram_steps: BTreeMap::new(),
                        attention: BTreeSet::new(),
                        attention_steps: BTreeMap::new(),
                        embeddings: BTreeSet::new(),
                        embedding_steps: BTreeMap::new(),
                        errors: Vec::new(),
                    };
                    for path in run.files {
                        let segment = &index[&path];
                        if let Some(error) = &segment.error {
                            info.errors.push(error.clone());
                        }
                        for entry in &segment.entries {
                            match entry.value {
                                Value::Scalar(_) => {
                                    info.scalars.insert(entry.tag.clone());
                                }
                                Value::Image => {
                                    info.images.insert(entry.tag.clone());
                                    info.image_steps
                                        .entry(entry.tag.clone())
                                        .or_default()
                                        .insert(entry.step);
                                }
                                Value::Text { step, .. } => {
                                    info.text.insert(entry.tag.clone());
                                    if let Some(step) = step {
                                        info.text_steps
                                            .entry(entry.tag.clone())
                                            .or_default()
                                            .insert(step);
                                    }
                                }
                                Value::Attention => {
                                    info.attention.insert(entry.tag.clone());
                                    info.attention_steps
                                        .entry(entry.tag.clone())
                                        .or_default()
                                        .insert(entry.step);
                                }
                                Value::Histogram { .. } => {
                                    info.histograms.insert(entry.tag.clone());
                                    info.histogram_steps
                                        .entry(entry.tag.clone())
                                        .or_default()
                                        .insert(entry.step);
                                }
                                Value::Embedding(_) => {
                                    info.embeddings.insert(entry.tag.clone());
                                    info.embedding_steps
                                        .entry(entry.tag.clone())
                                        .or_default()
                                        .insert(entry.step);
                                }
                                Value::EmbeddingImage(_) => {}
                            }
                        }
                    }
                    info
                })
                .collect(),
        }))
    })
    .await
}

#[derive(Deserialize)]
struct Series {
    run: String,
    tag: String,
    from: Option<u64>,
    to: Option<u64>,
    buckets: Option<usize>,
    offset: Option<usize>,
    #[serde(default)]
    all: bool,
    #[serde(default)]
    neighbors: bool,
}

#[derive(Serialize)]
struct Points {
    points: Vec<Point>,
    next: Option<usize>,
}

async fn scalars(
    State(app): State<App>,
    Path(id): Path<u64>,
    Json(series): Json<Vec<Series>>,
) -> Result<Json<Vec<Points>>> {
    background(move || {
        let runs = refresh(&app, &project(&app, id)?)?;
        let index = app.index.lock().unwrap();
        Ok(Json(
            series
                .into_iter()
                .map(|query| {
                    let mut before: Option<Point> = None;
                    let mut after: Option<Point> = None;
                    let mut points: Vec<_> = runs
                        .iter()
                        .filter(|run| run.name == query.run)
                        .flat_map(|run| &run.files)
                        .flat_map(|path| &index[path].entries)
                        .filter(|entry| entry.tag == query.tag)
                        .filter_map(|entry| {
                            let Value::Scalar(point) = &entry.value else {
                                return None;
                            };
                            if !query.all && point.step < query.from.unwrap_or(0) {
                                if query.neighbors
                                    && before.as_ref().is_none_or(|edge| point.step >= edge.step)
                                {
                                    before = Some(point.clone());
                                }
                                return None;
                            }
                            if !query.all && point.step > query.to.unwrap_or(u64::MAX) {
                                if query.neighbors
                                    && after.as_ref().is_none_or(|edge| point.step < edge.step)
                                {
                                    after = Some(point.clone());
                                }
                                return None;
                            }
                            Some(point.clone())
                        })
                        .collect();
                    points.sort_by_key(|point| point.step);
                    if query.all {
                        return Points { points, next: None };
                    }
                    if let Some(bucket_count) = query.buckets {
                        if let (Some(first), Some(last)) = (points.first(), points.last()) {
                            let start = query.from.unwrap_or(first.step);
                            let end = query.to.unwrap_or(last.step);
                            let width = (end - start)
                                .checked_div(bucket_count.clamp(1, 4096) as u64)
                                .unwrap()
                                + 1;
                            let mut buckets: BTreeMap<u64, Point> = BTreeMap::new();
                            for point in points {
                                let bucket = (point.step - start) / width;
                                buckets
                                    .entry(bucket)
                                    .and_modify(|prior| {
                                        let count = prior.count + point.count;
                                        prior.avg = prior.avg * (prior.count as f64 / count as f64)
                                            + point.avg * (point.count as f64 / count as f64);
                                        prior.min = prior.min.min(point.min);
                                        prior.max = prior.max.max(point.max);
                                        prior.count = count;
                                    })
                                    .or_insert(point);
                            }
                            points = buckets.into_values().collect();
                        }
                        return Points {
                            points: before.into_iter().chain(points).chain(after).collect(),
                            next: None,
                        };
                    }
                    let start = query.offset.unwrap_or_default().min(points.len());
                    let end = (start + 4096).min(points.len());
                    let next = (end < points.len()).then_some(end);
                    Points {
                        next,
                        points: before
                            .filter(|_| start == 0)
                            .into_iter()
                            .chain(points.drain(start..end))
                            .chain(after.filter(|_| next.is_none()))
                            .collect(),
                    }
                })
                .collect(),
        ))
    })
    .await
}

#[derive(Deserialize)]
struct ImageQuery {
    run: String,
    tag: String,
    step: Option<u64>,
}

async fn image(
    State(app): State<App>,
    Path(id): Path<u64>,
    Query(query): Query<ImageQuery>,
) -> Result<impl IntoResponse> {
    background(move || {
        let runs = refresh(&app, &project(&app, id)?)?;
        let index = app.index.lock().unwrap();
        let (path, entry) = runs
            .iter()
            .filter(|run| run.name == query.run)
            .flat_map(|run| &run.files)
            .flat_map(|path| index[path].entries.iter().map(move |entry| (path, entry)))
            .filter(|(_, entry)| {
                entry.tag == query.tag
                    && matches!(entry.value, Value::Image)
                    && entry.step <= query.step.unwrap_or(u64::MAX)
            })
            .max_by_key(|(_, entry)| entry.step)
            .ok_or((
                StatusCode::NOT_FOUND,
                "no image at or before that step".into(),
            ))?;
        let (path, step, offset) = (path.clone(), entry.step, entry.offset);
        drop(index);
        let mut input = BufReader::new(File::open(path).map_err(bad)?);
        input.seek(std::io::SeekFrom::Start(offset)).map_err(bad)?;
        match read_record(&mut input)
            .map_err(bad)?
            .map(|record| record.data)
        {
            Some(Data::Image(bytes)) => {
                let content_type = image_content_type(&bytes)
                    .ok_or_else(|| bad("unsupported image encoding"))?;
                Ok((
                    [
                        ("content-type", content_type.to_string()),
                        ("x-trendmill-step", step.to_string()),
                        ("cache-control", "private, max-age=600".to_string()),
                    ],
                    bytes,
                ))
            }
            _ => Err(bad("image is unavailable")),
        }
    })
    .await
}

#[derive(Deserialize)]
struct TextQuery {
    run: String,
    tag: String,
    step: Option<u64>,
}

#[derive(Serialize)]
struct TextSnapshot {
    step: Option<u64>,
    text: String,
}

async fn text(
    State(app): State<App>,
    Path(id): Path<u64>,
    Query(query): Query<TextQuery>,
) -> Result<Json<Option<TextSnapshot>>> {
    background(move || {
        let runs = refresh(&app, &project(&app, id)?)?;
        let index = app.index.lock().unwrap();
        let mut selected: Option<(u64, &str)> = None;
        let mut static_text: Option<&str> = None;
        for entry in runs
            .iter()
            .filter(|run| run.name == query.run)
            .flat_map(|run| &run.files)
            .flat_map(|path| &index[path].entries)
            .filter(|entry| entry.tag == query.tag)
        {
            let Value::Text { text, step } = &entry.value else {
                continue;
            };
            match step {
                Some(step) if query.step.is_none_or(|limit| *step <= limit) => {
                    if selected.is_none_or(|(prior, _)| *step >= prior) {
                        selected = Some((*step, text));
                    }
                }
                None => static_text = Some(text),
                _ => {}
            }
        }
        let snapshot = selected
            .map(|(step, text)| TextSnapshot { step: Some(step), text: text.to_owned() })
            .or_else(|| static_text.map(|text| TextSnapshot { step: None, text: text.to_owned() }));
        Ok(Json(snapshot))
    })
    .await
}

#[derive(Deserialize)]
struct HistogramQuery {
    run: String,
    tag: String,
    step: Option<u64>,
    #[serde(default)]
    timeline: bool,
}

#[derive(Serialize)]
struct HistogramSnapshot {
    step: u64,
    bins: Vec<f64>,
    counts: Vec<u64>,
}

#[derive(Serialize)]
struct HistogramResult {
    snapshot: Option<HistogramSnapshot>,
    entropy: Vec<Point>,
}

async fn histograms(
    State(app): State<App>,
    Path(id): Path<u64>,
    Json(queries): Json<Vec<HistogramQuery>>,
) -> Result<Json<Vec<HistogramResult>>> {
    background(move || {
        let runs = refresh(&app, &project(&app, id)?)?;
        let index = app.index.lock().unwrap();
        let results = queries
            .into_iter()
            .map(|query| {
                let mut timeline = BTreeMap::new();
                let mut latest = None;
                for entry in runs
                    .iter()
                    .filter(|run| run.name == query.run)
                    .flat_map(|run| &run.files)
                    .flat_map(|path| &index[path].entries)
                    .filter(|entry| entry.tag == query.tag)
                {
                    let Value::Histogram { bins, counts } = &entry.value else {
                        continue;
                    };
                    if query.timeline {
                        timeline.insert(entry.step, counts);
                    }
                    if entry.step <= query.step.unwrap_or(u64::MAX)
                        && latest.is_none_or(|(step, _, _)| entry.step >= step)
                    {
                        latest = Some((entry.step, bins, counts));
                    }
                }
                let snapshot = latest
                    .map(|(step, bins, counts)| -> Result<_> {
                        Ok(HistogramSnapshot {
                            step,
                            bins: bins.to_vec(),
                            counts: decode_counts(counts).map_err(bad)?,
                        })
                    })
                    .transpose()?;
                let mut entropy = Vec::new();
                for (step, counts) in timeline {
                    if let Some(avg) = normalized_entropy(&decode_counts(counts).map_err(bad)?) {
                        entropy.push(Point {
                            step,
                            avg,
                            min: avg,
                            max: avg,
                            count: 1,
                        });
                    }
                }
                Ok(HistogramResult { snapshot, entropy })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Json(results))
    })
    .await
}

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let address = args.next().unwrap_or_else(|| "0.0.0.0:7272".into());
    let registry = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "trendmill-projects.json".into()),
    );
    let projects = match fs::read(&registry) {
        Ok(bytes) => serde_json::from_slice(&bytes)?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => return Err(error.into()),
    };
    let app = App {
        live: Default::default(),
        registry,
        projects: Arc::new(Mutex::new(projects)),
        index: Default::default(),
    };
    extra::live::start(app.live.clone());
    let router = Router::new()
        .route("/api/v1/projects/{id}/live", post(extra::live::view).put(extra::live::publish))
        .route("/api/v1/projects/{id}/live/demand", get(extra::live::demand))
        .route(
            "/",
            get(|| async {
                (
                    [("cache-control", "no-cache")],
                    Html(include_str!("../../web/index.html")),
                )
            }),
        )
        .route(
            "/dashboard.js",
            get(|| async {
                (
                    [
                        ("content-type", "text/javascript; charset=utf-8"),
                        ("cache-control", "no-cache"),
                    ],
                    include_str!("../../web/dashboard.js"),
                )
            }),
        )
        .route(
            "/logo.svg",
            get(|| async {
                (
                    [("content-type", "image/svg+xml")],
                    include_str!("../../web/logo.svg"),
                )
            }),
        )
        .route("/extra/attention.js", get(extra::attention::script))
        .route("/extra/embedding.js", get(extra::embedding::script))
        .route(
            "/api/v1/projects/{id}/attention",
            get(extra::attention::snapshot),
        )
        .route("/api/v1/projects", get(projects_handler).post(register))
        .route("/api/v1/projects/{id}/catalog", get(catalog))
        .route("/api/v1/projects/{id}/scalars", post(scalars))
        .route("/api/v1/projects/{id}/image", get(image))
        .route("/api/v1/projects/{id}/embedding", get(extra::embedding::snapshot))
        .route("/api/v1/projects/{id}/embedding-image", get(extra::embedding::image))
        .route("/api/v1/projects/{id}/text", get(text))
        .route("/api/v1/projects/{id}/histograms", post(histograms))
        .layer(CorsLayer::permissive().expose_headers([
            axum::http::HeaderName::from_static("x-trendmill-step"),
            axum::http::header::ETAG,
        ]))
        .with_state(app);
    let listener = tokio::net::TcpListener::bind(&address).await?;
    eprintln!("Trendmill listening on http://{}", listener.local_addr()?);
    axum::serve(listener, router).await?;
    Ok(())
}

use projects as projects_handler;
