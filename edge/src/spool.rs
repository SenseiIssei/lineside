//! Store-and-forward queue on disk for images that should reach Roboflow.
//!
//! Factory networks drop out. Images selected for labeling are written here
//! first and only deleted after the upload succeeded, so a network outage or a
//! restart loses nothing. The spool is bounded by file count and bytes; when
//! full, the oldest images go first, because the newest ones describe the
//! current problem best.
//!
//! Each item is a `.jpg` plus a `.json` sidecar with metadata. Files are
//! written to a temp name and renamed, so a crash never leaves half an image
//! that looks complete.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ItemMeta {
    pub camera_id: String,
    pub ts_ms: u64,
    pub seq: u64,
    /// Why the image was kept: `uncertain`, `drift` or `bootstrap`.
    pub reason: String,
    pub top_class: Option<String>,
    pub top_confidence: Option<f32>,
    pub model: String,
}

#[derive(Clone, Debug)]
pub struct SpoolItem {
    pub jpg: PathBuf,
    pub meta: PathBuf,
    pub bytes: u64,
}

pub struct Spool {
    dir: PathBuf,
    max_files: usize,
    max_bytes: u64,
    items: VecDeque<SpoolItem>,
    total_bytes: u64,
    dropped: u64,
}

#[derive(Clone, Debug, Serialize, Default)]
pub struct SpoolStatus {
    pub queued: usize,
    pub queued_bytes: u64,
    pub dropped_when_full: u64,
}

impl Spool {
    pub fn open(dir: &Path, max_files: usize, max_bytes: u64) -> Result<Self> {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let mut jpgs = Vec::new();
        for e in fs::read_dir(dir)? {
            let p = e?.path();
            match p.extension().and_then(|e| e.to_str()) {
                Some("tmp") => {
                    let _ = fs::remove_file(&p);
                }
                Some("jpg") => jpgs.push(p),
                _ => {}
            }
        }
        // Names start with a zero-padded timestamp, so name order is age order.
        jpgs.sort();
        let mut s = Self {
            dir: dir.to_path_buf(),
            max_files: max_files.max(1),
            max_bytes: max_bytes.max(1),
            items: VecDeque::new(),
            total_bytes: 0,
            dropped: 0,
        };
        for jpg in jpgs {
            let meta = jpg.with_extension("json");
            if !meta.exists() {
                let _ = fs::remove_file(&jpg);
                continue;
            }
            let bytes = fs::metadata(&jpg).map(|m| m.len()).unwrap_or(0);
            s.total_bytes += bytes;
            s.items.push_back(SpoolItem { jpg, meta, bytes });
        }
        s.enforce_limits();
        Ok(s)
    }

    pub fn push(&mut self, jpeg: &[u8], meta: &ItemMeta) -> Result<()> {
        let stem = format!("{:013}-{:010}", meta.ts_ms, meta.seq);
        let jpg = self.dir.join(format!("{stem}.jpg"));
        let meta_path = self.dir.join(format!("{stem}.json"));
        write_atomic(&meta_path, &serde_json::to_vec(meta)?)?;
        write_atomic(&jpg, jpeg)?;
        let bytes = jpeg.len() as u64;
        self.total_bytes += bytes;
        self.items.push_back(SpoolItem {
            jpg,
            meta: meta_path,
            bytes,
        });
        self.enforce_limits();
        Ok(())
    }

    pub fn oldest(&self) -> Option<SpoolItem> {
        self.items.front().cloned()
    }

    /// Removes an item after a successful upload. Checks the path, because the
    /// item may have been evicted while the upload was running.
    pub fn complete(&mut self, item: &SpoolItem) {
        if let Some(pos) = self.items.iter().position(|i| i.jpg == item.jpg) {
            let it = self.items.remove(pos).expect("index from position");
            self.total_bytes -= it.bytes;
            remove(&it);
        }
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn status(&self) -> SpoolStatus {
        SpoolStatus {
            queued: self.items.len(),
            queued_bytes: self.total_bytes,
            dropped_when_full: self.dropped,
        }
    }

    fn enforce_limits(&mut self) {
        while self.items.len() > self.max_files
            || (self.total_bytes > self.max_bytes && self.items.len() > 1)
        {
            let Some(it) = self.items.pop_front() else {
                break;
            };
            self.total_bytes -= it.bytes;
            self.dropped += 1;
            remove(&it);
        }
    }
}

fn remove(it: &SpoolItem) {
    let _ = fs::remove_file(&it.jpg);
    let _ = fs::remove_file(&it.meta);
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    fs::write(&tmp, data).with_context(|| format!("writing {}", tmp.display()))?;
    fs::rename(&tmp, path).with_context(|| format!("renaming to {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("lineside-spool-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn meta(seq: u64) -> ItemMeta {
        ItemMeta {
            camera_id: "t".into(),
            ts_ms: 1_700_000_000_000 + seq,
            seq,
            reason: "uncertain".into(),
            top_class: None,
            top_confidence: None,
            model: "m/1".into(),
        }
    }

    #[test]
    fn survives_restart_in_order() {
        let d = tmpdir("restart");
        {
            let mut s = Spool::open(&d, 10, 1 << 20).unwrap();
            for i in 0..3 {
                s.push(&[i as u8; 10], &meta(i)).unwrap();
            }
        }
        let s = Spool::open(&d, 10, 1 << 20).unwrap();
        assert_eq!(s.len(), 3);
        assert!(s
            .oldest()
            .unwrap()
            .jpg
            .to_string_lossy()
            .contains("0000000000.jpg"));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn evicts_oldest_when_full() {
        let d = tmpdir("full");
        let mut s = Spool::open(&d, 3, 1 << 20).unwrap();
        for i in 0..5 {
            s.push(&[0u8; 10], &meta(i)).unwrap();
        }
        assert_eq!(s.len(), 3);
        assert_eq!(s.status().dropped_when_full, 2);
        assert!(s
            .oldest()
            .unwrap()
            .jpg
            .to_string_lossy()
            .contains("0000000002"));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn byte_limit_applies() {
        let d = tmpdir("bytes");
        let mut s = Spool::open(&d, 100, 25).unwrap();
        for i in 0..5 {
            s.push(&[0u8; 10], &meta(i)).unwrap();
        }
        assert_eq!(s.len(), 2);
        assert!(s.status().queued_bytes <= 25);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn complete_removes_files() {
        let d = tmpdir("complete");
        let mut s = Spool::open(&d, 10, 1 << 20).unwrap();
        s.push(&[1u8; 10], &meta(1)).unwrap();
        let it = s.oldest().unwrap();
        s.complete(&it);
        assert!(s.is_empty());
        assert!(!it.jpg.exists() && !it.meta.exists());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn orphans_and_temp_files_are_cleaned() {
        let d = tmpdir("orphans");
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("0000000000001-0000000001.jpg"), b"x").unwrap();
        fs::write(d.join("half.tmp"), b"x").unwrap();
        let s = Spool::open(&d, 10, 1 << 20).unwrap();
        assert!(s.is_empty());
        assert!(!d.join("half.tmp").exists());
        let _ = fs::remove_dir_all(&d);
    }
}
