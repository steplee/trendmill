use crate::{background, bad, project, refresh, App, ImageQuery, Result, Value};
use _native::{extra::attention, read_record, Data};
use axum::{
    extract::{Path, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use std::{
    fs::File,
    io::{BufReader, Seek},
    time::UNIX_EPOCH,
};

pub async fn script() -> impl IntoResponse {
    (
        [
            (header::CONTENT_TYPE, "text/javascript; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        include_str!("../../../web/extra/attention.js"),
    )
}

pub async fn snapshot(
    State(app): State<App>,
    Path(id): Path<u64>,
    Query(query): Query<ImageQuery>,
    headers: HeaderMap,
) -> Result<Response> {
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
                    && matches!(entry.value, Value::Attention)
                    && entry.step <= query.step.unwrap_or(u64::MAX)
            })
            .max_by_key(|(_, entry)| entry.step)
            .ok_or((
                StatusCode::NOT_FOUND,
                "no attention at or before that step".into(),
            ))?;
        let (path, offset, step) = (path.clone(), entry.offset, entry.step);
        drop(index);

        let file = File::open(path).map_err(bad)?;
        let metadata = file.metadata().map_err(bad)?;
        let modified = metadata
            .modified()
            .ok()
            .and_then(|value| value.duration_since(UNIX_EPOCH).ok())
            .map(|value| value.as_nanos())
            .unwrap_or_default();
        let validator = format!("\"{modified:x}-{:x}-{offset:x}\"", metadata.len());
        let cache = [
            (header::ETAG, validator.as_str()),
            (header::CACHE_CONTROL, "no-cache"),
        ];
        if headers
            .get(header::IF_NONE_MATCH)
            .is_some_and(|value| value == validator.as_str())
        {
            return Ok((StatusCode::NOT_MODIFIED, cache).into_response());
        }
        let mut input = BufReader::new(file);
        input.seek(std::io::SeekFrom::Start(offset)).map_err(bad)?;
        let body = match read_record(&mut input)
            .map_err(bad)?
            .map(|record| record.data)
        {
            Some(Data::SelfAttention(batch)) => attention::response(step, batch),
            Some(Data::ImageAttention(batch)) => attention::layered_response(step, batch),
            _ => return Err(bad("attention snapshot is unavailable")),
        }
        .map_err(bad)?;
        Ok((
            cache,
            ([(header::CONTENT_TYPE, "application/octet-stream")], body),
        )
            .into_response())
    })
    .await
}
