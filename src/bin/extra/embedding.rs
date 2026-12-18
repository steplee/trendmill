use crate::{background, bad, project, refresh, App, Result, Value};
use _native::{read_record, Data};
use axum::{
    extract::{Path, Query, State},
    http::{header, StatusCode},
    response::IntoResponse,
    Json,
};
use serde::Deserialize;
use std::{
    fs::File,
    io::{BufReader, Seek},
};

pub(in crate) async fn script() -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, "text/javascript; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        include_str!("../../../web/extra/embedding.js"),
    )
}

#[derive(Deserialize)]
pub(in crate) struct SnapshotQuery {
    run: String,
    tag: String,
    step: Option<u64>,
}

pub(in crate) async fn snapshot(
    State(app): State<App>,
    Path(project_id): Path<u64>,
    Query(query): Query<SnapshotQuery>,
) -> Result<Json<Option<serde_json::Value>>> {
    background(move || {
        let runs = refresh(&app, &project(&app, project_id)?)?;
        let index = app.index.lock().unwrap();
        let selected = runs
            .iter()
            .filter(|run| run.name == query.run)
            .flat_map(|run| &run.files)
            .flat_map(|path| index[path].entries.iter())
            .filter(|entry| entry.tag == query.tag && entry.step <= query.step.unwrap_or(u64::MAX))
            .filter_map(|entry| match &entry.value {
                Value::Embedding(snapshot) => Some((entry.step, snapshot)),
                _ => None,
            })
            .max_by_key(|(step, _)| *step)
            .map(|(step, snapshot)| serde_json::json!({"step": step, "snapshot": snapshot}));
        Ok(Json(selected))
    })
    .await
}

#[derive(Deserialize)]
pub(in crate) struct ImageQuery {
    run: String,
    tag: String,
    step: u64,
    id: String,
}

pub(in crate) async fn image(
    State(app): State<App>,
    Path(project_id): Path<u64>,
    Query(query): Query<ImageQuery>,
) -> Result<impl IntoResponse> {
    background(move || {
        let runs = refresh(&app, &project(&app, project_id)?)?;
        let index = app.index.lock().unwrap();
        let (path, entry) = runs
            .iter()
            .filter(|run| run.name == query.run)
            .flat_map(|run| &run.files)
            .flat_map(|path| index[path].entries.iter().map(move |entry| (path, entry)))
            .filter(|(_, entry)| {
                entry.tag == query.tag
                    && entry.step == query.step
                    && matches!(&entry.value, Value::EmbeddingImage(point_id) if point_id == &query.id)
            })
            .max_by_key(|(path, entry)| ((*path).clone(), entry.offset))
            .ok_or((StatusCode::NOT_FOUND, "no image for that embedding point".into()))?;
        let path = path.clone();
        let offset = entry.offset;
        drop(index);
        let mut input = BufReader::new(File::open(path).map_err(bad)?);
        input.seek(std::io::SeekFrom::Start(offset)).map_err(bad)?;
        match read_record(&mut input).map_err(bad)?.map(|record| record.data) {
            Some(Data::EmbeddingImage { id, png }) if id == query.id => Ok((
                [(header::CONTENT_TYPE, "image/png".to_string())],
                png,
            )),
            _ => Err(bad("embedding image is unavailable")),
        }
    })
    .await
}
