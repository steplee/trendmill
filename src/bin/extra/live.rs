use crate::{bad, project, App, Result};
use axum::{
    body::Bytes,
    extract::{Path, Query, State},
    http::StatusCode,
    response::IntoResponse,
};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const LEASE: Duration = Duration::from_secs(4);
type Key = (u64, String, String);

#[derive(Default)]
pub(crate) struct Live(Mutex<BTreeMap<Key, Session>>);

struct Session {
    expires: Instant,
    frame: Option<Bytes>,
}

#[derive(Deserialize)]
pub(crate) struct Stream {
    run: String,
    stream: String,
}

fn key(app: &App, id: u64, stream: Stream) -> Result<Key> {
    project(app, id)?;
    if stream.run.is_empty()
        || stream.run.len() > 1024
        || stream.stream.is_empty()
        || stream.stream.len() > 128
    {
        return Err(bad("Invalid live run or stream name"));
    }
    Ok((id, stream.run, stream.stream))
}

pub(crate) fn start(live: Arc<Live>) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(LEASE);
        loop {
            interval.tick().await;
            live.0
                .lock()
                .unwrap()
                .retain(|_, session| session.expires > Instant::now());
        }
    });
}

pub(crate) async fn view(
    State(app): State<App>,
    Path(id): Path<u64>,
    Query(stream): Query<Stream>,
) -> Result<impl IntoResponse> {
    let key = key(&app, id, stream)?;
    let now = Instant::now();
    let mut sessions = app.live.0.lock().unwrap();
    if !sessions.contains_key(&key) && sessions.len() >= 64 {
        return Ok(StatusCode::SERVICE_UNAVAILABLE.into_response());
    }
    let session = sessions.entry(key).or_insert(Session {
        expires: now,
        frame: None,
    });
    if session.expires <= now {
        session.frame = None;
    }
    session.expires = now + LEASE;
    Ok(match &session.frame {
        Some(frame) => (
            [
                ("content-type", "application/json"),
                ("cache-control", "no-store"),
            ],
            frame.clone(),
        )
            .into_response(),
        None => StatusCode::NO_CONTENT.into_response(),
    })
}

pub(crate) async fn demand(
    State(app): State<App>,
    Path(id): Path<u64>,
    Query(stream): Query<Stream>,
) -> Result<impl IntoResponse> {
    let key = key(&app, id, stream)?;
    let sessions = app.live.0.lock().unwrap();
    let remaining = sessions.get(&key).map_or(0, |session| {
        session
            .expires
            .saturating_duration_since(Instant::now())
            .as_millis() as u64
    });
    Ok(([("cache-control", "no-store")], axum::Json(remaining)))
}

pub(crate) async fn publish(
    State(app): State<App>,
    Path(id): Path<u64>,
    Query(stream): Query<Stream>,
    frame: Bytes,
) -> Result<StatusCode> {
    let key = key(&app, id, stream)?;
    let mut sessions = app.live.0.lock().unwrap();
    match sessions.get_mut(&key) {
        Some(session) if session.expires > Instant::now() => {
            session.frame = Some(frame);
            Ok(StatusCode::NO_CONTENT)
        }
        _ => Ok(StatusCode::GONE),
    }
}
