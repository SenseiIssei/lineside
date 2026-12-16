//! Part events: a bounded in-memory ring for the API plus an append-only JSON
//! Lines file for the record. The file rotates at a size limit, keeping one
//! previous file, so disk use is bounded too.

use crate::tracker::{PartEvent, Verdict};
use anyhow::{Context, Result};
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

pub struct EventLog {
    ring: VecDeque<PartEvent>,
    cap: usize,
    path: PathBuf,
    file: BufWriter<File>,
    bytes: u64,
    max_bytes: u64,
}

impl EventLog {
    pub fn open(dir: &Path, cap: usize, max_bytes: u64) -> Result<Self> {
        fs::create_dir_all(dir)?;
        let path = dir.join("parts.jsonl");
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("opening {}", path.display()))?;
        let bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            ring: VecDeque::with_capacity(cap),
            cap,
            path,
            file: BufWriter::new(file),
            bytes,
            max_bytes,
        })
    }

    pub fn push(&mut self, ev: PartEvent) -> Result<()> {
        let mut line = serde_json::to_vec(&ev)?;
        line.push(b'\n');
        self.file.write_all(&line)?;
        // One flush per part: a few per second at most, and a crash loses nothing.
        self.file.flush()?;
        self.bytes += line.len() as u64;
        if self.bytes > self.max_bytes {
            self.rotate()?;
        }
        if self.ring.len() == self.cap {
            self.ring.pop_front();
        }
        self.ring.push_back(ev);
        Ok(())
    }

    fn rotate(&mut self) -> Result<()> {
        self.file.flush()?;
        let old = self.path.with_extension("jsonl.1");
        let _ = fs::remove_file(&old);
        fs::rename(&self.path, &old)?;
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        self.file = BufWriter::new(file);
        self.bytes = 0;
        Ok(())
    }

    /// Newest first.
    pub fn query(&self, since_ms: u64, verdict: Option<Verdict>, limit: usize) -> Vec<PartEvent> {
        self.ring
            .iter()
            .rev()
            .filter(|e| e.ts_ms >= since_ms)
            .filter(|e| verdict.map(|v| v == e.verdict).unwrap_or(true))
            .take(limit)
            .cloned()
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(id: u64, verdict: Verdict) -> PartEvent {
        PartEvent {
            part_id: id,
            ts_ms: 1000 + id,
            verdict,
            class: "x".into(),
            vote_share: 1.0,
            mean_confidence: 0.9,
            frames_seen: 5,
        }
    }

    #[test]
    fn ring_and_rotation_are_bounded() {
        let d = std::env::temp_dir().join(format!("lineside-events-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        let mut log = EventLog::open(&d, 5, 400).unwrap();
        for i in 0..20 {
            log.push(ev(
                i,
                if i % 4 == 0 {
                    Verdict::Nok
                } else {
                    Verdict::Ok
                },
            ))
            .unwrap();
        }
        let all = log.query(0, None, 100);
        assert_eq!(all.len(), 5);
        assert_eq!(all[0].part_id, 19, "newest first");
        assert_eq!(log.query(0, Some(Verdict::Nok), 100).len(), 1);
        assert!(fs::metadata(d.join("parts.jsonl")).unwrap().len() <= 400);
        assert!(d.join("parts.jsonl.1").exists());
        let _ = fs::remove_dir_all(&d);
    }
}
