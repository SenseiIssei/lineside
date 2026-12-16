//! Replays images from a folder, e.g. a recording from a customer site.

use super::{Pacer, Source};
use crate::codec;
use crate::frame::{now_ms, Frame};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub struct Folder {
    files: Vec<PathBuf>,
    pos: usize,
    looped: bool,
    pacer: Pacer,
    seq: u64,
    dir: PathBuf,
}

impl Folder {
    pub fn open(dir: &Path, fps: f32, looped: bool) -> Result<Self> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
            .with_context(|| format!("reading {}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                matches!(
                    p.extension()
                        .and_then(|e| e.to_str())
                        .map(str::to_ascii_lowercase)
                        .as_deref(),
                    Some("jpg" | "jpeg" | "png")
                )
            })
            .collect();
        if files.is_empty() {
            bail!("no images in {}", dir.display());
        }
        files.sort();
        Ok(Self {
            files,
            pos: 0,
            looped,
            pacer: Pacer::new(fps),
            seq: 0,
            dir: dir.to_path_buf(),
        })
    }
}

impl Source for Folder {
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        if self.pos >= self.files.len() {
            if !self.looped {
                return Ok(None);
            }
            self.pos = 0;
        }
        self.pacer.wait();
        let path = &self.files[self.pos];
        self.pos += 1;
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let is_jpeg = bytes.starts_with(&[0xFF, 0xD8]);
        let img = if is_jpeg {
            codec::decode(&bytes)
        } else {
            image::load_from_memory(&bytes)
                .map(|i| i.into_rgb8())
                .map_err(Into::into)
        }
        .with_context(|| format!("decoding {}", path.display()))?;
        self.seq += 1;
        Ok(Some(Frame {
            seq: self.seq,
            captured: Instant::now(),
            ts_ms: now_ms(),
            image: img,
            jpeg: is_jpeg.then_some(bytes),
            truth: None,
        }))
    }

    fn describe(&self) -> String {
        format!(
            "folder {} ({} images)",
            self.dir.display(),
            self.files.len()
        )
    }
}
