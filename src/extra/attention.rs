use crate::LIMIT;
use serde::{Deserialize, Serialize};
use std::io;

#[derive(Clone, Serialize, Deserialize)]
pub struct Layout {
    pub width: u32,
    pub height: u32,
    pub cell_width: u32,
    pub cell_height: u32,
    pub heads: u32,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Affine {
    pub min: f32,
    pub max: f32,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Batch {
    pub layout: Layout,
    pub images: Vec<Vec<u8>>,
    pub transforms: Vec<Affine>,
    pub weights: Vec<u8>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Grid {
    pub width: u32,
    pub height: u32,
    pub cell_width: u32,
    pub cell_height: u32,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Images {
    pub grid: Grid,
    pub images: Vec<Vec<u8>>,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[serde(rename = "self")]
    SelfAttention,
    Cross,
    Joint,
}

impl Mode {
    pub fn parse(value: &str) -> Result<Self, &'static str> {
        match value {
            "self" => Ok(Self::SelfAttention),
            "cross" => Ok(Self::Cross),
            "joint" => Ok(Self::Joint),
            _ => Err("attention mode must be self, cross, or joint"),
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Matrix {
    pub transforms: Vec<Affine>,
    pub weights: Vec<u8>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Layer {
    pub name: String,
    pub mode: Mode,
    pub heads: u32,
    pub matrices: [Option<Matrix>; 2],
}

#[derive(Clone, Serialize, Deserialize)]
pub struct LayeredBatch {
    pub images: Vec<Images>,
    pub layers: Vec<Layer>,
}

#[cfg(feature = "python")]
pub type ImageInput = ((u32, u32, u32, u32), Vec<Vec<u8>>);
#[cfg(feature = "python")]
pub type PyLayerInput = (String, String, u32, Option<Vec<f32>>, Option<Vec<f32>>);

pub struct LayerInput {
    pub name: String,
    pub mode: Mode,
    pub heads: u32,
    pub matrices: [Option<Vec<f32>>; 2],
}

impl Grid {
    fn cells(&self) -> Option<usize> {
        if self.width == 0
            || self.height == 0
            || self.cell_width == 0
            || self.cell_height == 0
            || self.width % self.cell_width != 0
            || self.height % self.cell_height != 0
        {
            return None;
        }
        ((self.width / self.cell_width) as usize)
            .checked_mul((self.height / self.cell_height) as usize)
    }
}

pub fn quantize(
    layout: Layout,
    images: Vec<Vec<u8>>,
    values: Vec<f32>,
    tag_len: usize,
) -> Result<Batch, &'static str> {
    if images.is_empty() || layout.heads == 0 {
        return Err("expected at least one image and one head");
    }
    let cells = Grid {
        width: layout.width,
        height: layout.height,
        cell_width: layout.cell_width,
        cell_height: layout.cell_height,
    }
    .cells()
    .ok_or("cell size must divide the image dimensions")?;
    let plane = cells
        .checked_mul(cells)
        .ok_or("attention matrix is too large")?;
    let head_count = images
        .len()
        .checked_mul(layout.heads as usize)
        .ok_or("too many attention heads")?;
    if head_count.checked_mul(plane) != Some(values.len()) {
        return Err("weights must have shape [batch, heads, cells, cells]");
    }
    let encoded_size = values.len() as u128
        + head_count as u128 * 8
        + tag_len as u128
        + 128
        + images
            .iter()
            .map(|image| image.len() as u128 + 8)
            .sum::<u128>();
    if encoded_size > LIMIT as u128 {
        return Err("attention batch exceeds the 64 MiB record limit");
    }
    let Matrix {
        transforms,
        weights,
    } = quantize_matrix(values, plane)?;
    Ok(Batch {
        layout,
        images,
        transforms,
        weights,
    })
}

fn quantize_matrix(values: Vec<f32>, plane: usize) -> Result<Matrix, &'static str> {
    let mut transforms = Vec::with_capacity(values.len() / plane);
    let mut weights = Vec::with_capacity(values.len());
    for head in values.chunks_exact(plane) {
        let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
        for &value in head {
            if !value.is_finite() {
                return Err("attention weights must be finite");
            }
            min = min.min(value);
            max = max.max(value);
        }
        transforms.push(Affine { min, max });
        if min == max {
            weights.resize(weights.len() + plane, 0);
        } else {
            let scale = 255.0 / (f64::from(max) - f64::from(min));
            weights.extend(
                head.iter()
                    .map(|value| ((f64::from(*value) - f64::from(min)) * scale).round() as u8),
            );
        }
    }
    Ok(Matrix {
        transforms,
        weights,
    })
}

pub fn quantize_layers(
    images: Vec<Images>,
    layers: Vec<LayerInput>,
    tag_len: usize,
) -> Result<LayeredBatch, &'static str> {
    if !(1..=2).contains(&images.len()) || layers.is_empty() {
        return Err("expected one or two image batches and at least one layer");
    }
    let batch_size = images[0].images.len();
    let mut cells = Vec::with_capacity(images.len());
    let mut size = 128 + tag_len as u128;
    for side in &images {
        if batch_size == 0 || side.images.len() != batch_size {
            return Err("image batches must have the same nonzero length");
        }
        cells.push(
            side.grid
                .cells()
                .ok_or("cell size must divide the image dimensions")?,
        );
        size += 32
            + side
                .images
                .iter()
                .map(|image| image.len() as u128 + 8)
                .sum::<u128>();
    }
    let left = cells[0];
    let right = cells.get(1).copied();
    let mut names = std::collections::HashSet::new();
    let mut shapes = Vec::with_capacity(layers.len());
    for layer in &layers {
        if layer.name.trim().is_empty() || !names.insert(&layer.name) || layer.heads == 0 {
            return Err("layers need unique names and at least one head");
        }
        let planes = match (layer.mode, right) {
            (Mode::SelfAttention, None) => [left.checked_mul(left), None],
            (Mode::SelfAttention, Some(right)) => {
                [left.checked_mul(left), right.checked_mul(right)]
            }
            (Mode::Cross, Some(right)) => [left.checked_mul(right), right.checked_mul(left)],
            (Mode::Joint, Some(right)) => {
                let total = left
                    .checked_add(right)
                    .ok_or("attention matrix is too large")?;
                [total.checked_mul(total), None]
            }
            _ => return Err("cross and joint attention require paired images"),
        };
        if layer.matrices.iter().all(Option::is_none) {
            return Err("each layer needs at least one attention matrix");
        }
        let head_count = batch_size
            .checked_mul(layer.heads as usize)
            .ok_or("too many attention heads")?;
        size += 64 + layer.name.len() as u128;
        for (matrix, plane) in layer.matrices.iter().zip(planes) {
            if let Some(values) = matrix {
                if plane.and_then(|plane| plane.checked_mul(head_count)) != Some(values.len()) {
                    return Err("attention matrix shape does not match the layer and cell grids");
                }
                size += values.len() as u128 + head_count as u128 * 8;
            }
        }
        shapes.push(planes);
    }
    if size > LIMIT as u128 {
        return Err("attention batch exceeds the 64 MiB record limit");
    }
    let layers = layers
        .into_iter()
        .zip(shapes)
        .map(|(layer, planes)| {
            let [first, second] = layer.matrices;
            let pack = |matrix: Option<Vec<f32>>, plane: Option<usize>| {
                matrix
                    .map(|values| {
                        quantize_matrix(values, plane.expect("validated attention plane"))
                    })
                    .transpose()
            };
            Ok(Layer {
                name: layer.name,
                mode: layer.mode,
                heads: layer.heads,
                matrices: [pack(first, planes[0])?, pack(second, planes[1])?],
            })
        })
        .collect::<Result<Vec<_>, &'static str>>()?;
    Ok(LayeredBatch { images, layers })
}

pub fn response(step: u64, batch: Batch) -> io::Result<Vec<u8>> {
    #[derive(Serialize)]
    struct Header<'a> {
        step: u64,
        layout: &'a Layout,
        transforms: &'a [Affine],
        image_lengths: Vec<usize>,
    }
    let header = serde_json::to_vec(&Header {
        step,
        layout: &batch.layout,
        transforms: &batch.transforms,
        image_lengths: batch.images.iter().map(Vec::len).collect(),
    })
    .map_err(io::Error::other)?;
    let mut payloads = batch.images;
    payloads.push(batch.weights);
    Ok(pack_response(header, payloads))
}

pub fn layered_response(step: u64, batch: LayeredBatch) -> io::Result<Vec<u8>> {
    #[derive(Serialize)]
    struct Side<'a> {
        grid: &'a Grid,
        image_lengths: Vec<usize>,
    }
    #[derive(Serialize)]
    struct Plane<'a> {
        transforms: &'a [Affine],
        length: usize,
    }
    #[derive(Serialize)]
    struct LayerHeader<'a> {
        name: &'a str,
        mode: Mode,
        heads: u32,
        matrices: [Option<Plane<'a>>; 2],
    }
    #[derive(Serialize)]
    struct Header<'a> {
        step: u64,
        sides: Vec<Side<'a>>,
        layers: Vec<LayerHeader<'a>>,
    }
    let sides = batch
        .images
        .iter()
        .map(|side| Side {
            grid: &side.grid,
            image_lengths: side.images.iter().map(Vec::len).collect(),
        })
        .collect();
    let layers = batch
        .layers
        .iter()
        .map(|layer| LayerHeader {
            name: &layer.name,
            mode: layer.mode,
            heads: layer.heads,
            matrices: layer.matrices.each_ref().map(|matrix| {
                matrix.as_ref().map(|matrix| Plane {
                    transforms: &matrix.transforms,
                    length: matrix.weights.len(),
                })
            }),
        })
        .collect();
    let header = serde_json::to_vec(&Header {
        step,
        sides,
        layers,
    })
    .map_err(io::Error::other)?;
    let mut payloads = batch
        .images
        .into_iter()
        .flat_map(|side| side.images)
        .collect::<Vec<_>>();
    payloads.extend(
        batch
            .layers
            .into_iter()
            .flat_map(|layer| layer.matrices.into_iter().flatten())
            .map(|matrix| matrix.weights),
    );
    Ok(pack_response(header, payloads))
}

fn pack_response(header: Vec<u8>, payloads: Vec<Vec<u8>>) -> Vec<u8> {
    let length = payloads.iter().map(Vec::len).sum::<usize>();
    let mut body = Vec::with_capacity(4 + header.len() + length);
    body.extend_from_slice(&(header.len() as u32).to_le_bytes());
    body.extend(header);
    for payload in payloads {
        body.extend(payload);
    }
    body
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantizes_each_head_with_its_own_range() {
        let layout = Layout {
            width: 4,
            height: 2,
            cell_width: 2,
            cell_height: 2,
            heads: 2,
        };
        let batch = quantize(
            layout,
            vec![vec![1]],
            vec![0.0, 0.5, 1.0, 0.25, 0.75, 0.75, 0.75, 0.75],
            3,
        )
        .unwrap();
        assert_eq!(batch.weights, [0, 128, 255, 64, 0, 0, 0, 0]);
        assert_eq!(batch.transforms[0].min, 0.0);
        assert_eq!(batch.transforms[0].max, 1.0);
        assert_eq!(batch.transforms[1].min, 0.75);
        assert_eq!(batch.transforms[1].max, 0.75);
    }
}
