use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeSet;

#[derive(Deserialize)]
pub(crate) struct Snapshot {
    pub(crate) points: Vec<Point>,
    pub(crate) pairs: Vec<[String; 2]>,
}

#[derive(Deserialize)]
#[allow(dead_code)]
pub(crate) struct Point {
    pub(crate) id: String,
    pub(crate) x: f32,
    pub(crate) y: f32,
    pub(crate) has_image: bool,
    pub(crate) metadata: serde_json::Map<String, Value>,
    pub(crate) pair_distance: Option<f32>,
}

pub(crate) fn decode(bytes: &[u8]) -> Result<Snapshot, String> {
    let snapshot: Snapshot = serde_json::from_slice(bytes).map_err(|error| error.to_string())?;
    validate(&snapshot)?;
    Ok(snapshot)
}

pub(crate) fn validate(snapshot: &Snapshot) -> Result<(), String> {
    let mut ids = BTreeSet::new();
    if snapshot.points.len() < 3 {
        return Err("an embedding snapshot needs at least three points".into());
    }
    for point in &snapshot.points {
        if point.id.is_empty()
            || point.id.len() > 256
            || point.id.contains(['\0', '\n', '\r'])
            || !point.x.is_finite()
            || !point.y.is_finite()
            || point.pair_distance.is_some_and(|distance| !distance.is_finite() || distance < 0.)
            || !ids.insert(point.id.as_str())
        {
            return Err("invalid or duplicate embedding point".into());
        }
    }
    let mut pairs = BTreeSet::new();
    let mut paired_ids = BTreeSet::new();
    for pair in &snapshot.pairs {
        if pair[0] == pair[1]
            || !ids.contains(pair[0].as_str())
            || !ids.contains(pair[1].as_str())
            || !paired_ids.insert(pair[0].as_str())
            || !paired_ids.insert(pair[1].as_str())
            || !pairs.insert(if pair[0] < pair[1] {
                (pair[0].as_str(), pair[1].as_str())
            } else {
                (pair[1].as_str(), pair[0].as_str())
            })
        {
            return Err("invalid or duplicate embedding pair".into());
        }
    }
    Ok(())
}
