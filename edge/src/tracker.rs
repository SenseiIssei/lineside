//! Multi-object tracking and counting on a conveyor.
//!
//! Matching is greedy by IoU: all track/detection pairs above the threshold,
//! best first. Optimal assignment (Hungarian) only differs when parts overlap
//! heavily, which singulated parts on a belt do not; greedy is O(n·m log), and
//! easy to reason about on site. Its scratch lists live in the tracker, so a
//! frame allocates nothing until a new part shows up.
//!
//! A part gets a verdict once, when its center crosses the counting line. The
//! verdict is a confidence weighted vote over every frame the part was seen
//! in, so one bad frame cannot flip it.

use crate::config::{Axis, InspectionConfig};
use crate::frame::{BBox, Class, Detection};
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    Ok,
    Nok,
}

#[derive(Clone, Debug, Serialize)]
pub struct PartEvent {
    pub part_id: u64,
    pub ts_ms: u64,
    pub verdict: Verdict,
    /// Class with the highest vote.
    pub class: Class,
    /// Share of the vote for the winning side.
    pub vote_share: f32,
    pub mean_confidence: f32,
    pub frames_seen: u32,
}

struct Track {
    id: u64,
    bbox: BBox,
    last_seen: u64,
    hits: u32,
    counted: bool,
    /// (class, confidence sum, count). A part rarely gets more than 2 classes.
    votes: Vec<(Class, f32, u32)>,
}

impl Track {
    fn vote(&mut self, d: &Detection) {
        match self.votes.iter_mut().find(|(c, _, _)| *c == d.class) {
            Some(v) => {
                v.1 += d.confidence;
                v.2 += 1;
            }
            None => self.votes.push((d.class.clone(), d.confidence, 1)),
        }
    }
}

pub struct Tracker {
    cfg: InspectionConfig,
    tracks: Vec<Track>,
    next_id: u64,
    pairs: Vec<(f32, usize, usize)>,
    track_used: Vec<bool>,
    det_used: Vec<bool>,
}

impl Tracker {
    pub fn new(cfg: InspectionConfig) -> Self {
        Self {
            cfg,
            tracks: Vec::new(),
            next_id: 1,
            pairs: Vec::new(),
            track_used: Vec::new(),
            det_used: Vec::new(),
        }
    }

    pub fn active_tracks(&self) -> usize {
        self.tracks.len()
    }

    fn pos(&self, b: &BBox) -> f32 {
        match self.cfg.count_axis {
            Axis::X => b.cx,
            Axis::Y => b.cy,
        }
    }

    /// Feeds the detections of frame `seq`. Detections below `min_conf` are
    /// ignored. Returns the parts that crossed the line in this frame (an
    /// empty `Vec` does not allocate).
    pub fn update(
        &mut self,
        seq: u64,
        dets: &[Detection],
        min_conf: f32,
        ts_ms: u64,
    ) -> Vec<PartEvent> {
        // Low-confidence detections count as already used: they neither match
        // a track nor start one.
        self.det_used.clear();
        self.det_used
            .extend(dets.iter().map(|d| d.confidence < min_conf));
        self.track_used.clear();
        self.track_used.resize(self.tracks.len(), false);

        // 1. Candidate pairs above the IoU threshold, best first.
        self.pairs.clear();
        for (ti, t) in self.tracks.iter().enumerate() {
            for (di, d) in dets.iter().enumerate() {
                if self.det_used[di] {
                    continue;
                }
                let iou = t.bbox.iou(&d.bbox);
                if iou >= self.cfg.iou_match {
                    self.pairs.push((iou, ti, di));
                }
            }
        }
        self.pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

        // 2. Greedy assignment.
        let mut events = Vec::new();
        let line = self.cfg.line_position;
        for k in 0..self.pairs.len() {
            let (_, ti, di) = self.pairs[k];
            if self.track_used[ti] || self.det_used[di] {
                continue;
            }
            self.track_used[ti] = true;
            self.det_used[di] = true;
            let before = self.pos(&self.tracks[ti].bbox);
            let after = self.pos(&dets[di].bbox);
            let t = &mut self.tracks[ti];
            t.bbox = dets[di].bbox;
            t.last_seen = seq;
            t.hits += 1;
            t.vote(&dets[di]);
            if !t.counted && t.hits >= self.cfg.min_hits && before < line && after >= line {
                t.counted = true;
                events.push(Self::verdict(t, &self.cfg, ts_ms));
            }
        }

        // 3. Unmatched detections start new tracks. A part that first shows up
        //    already past the line is tracked but never counted: we did not
        //    see it arrive, so we cannot be sure it was not counted before.
        for (di, d) in dets.iter().enumerate() {
            if self.det_used[di] {
                continue;
            }
            let mut t = Track {
                id: self.next_id,
                bbox: d.bbox,
                last_seen: seq,
                hits: 1,
                counted: self.pos(&d.bbox) >= line,
                votes: Vec::with_capacity(2),
            };
            t.vote(d);
            self.next_id += 1;
            self.tracks.push(t);
        }

        // 4. Forget tracks that have been gone too long.
        let max_age = self.cfg.max_age_frames;
        self.tracks
            .retain(|t| seq.saturating_sub(t.last_seen) <= max_age);
        events
    }

    fn verdict(t: &Track, cfg: &InspectionConfig, ts_ms: u64) -> PartEvent {
        let total: f32 = t.votes.iter().map(|v| v.1).sum();
        let defect: f32 = t
            .votes
            .iter()
            .filter(|v| cfg.is_defect(&v.0))
            .map(|v| v.1)
            .sum();
        let share = if total > 0.0 { defect / total } else { 0.0 };
        let verdict = if share >= cfg.defect_vote_share {
            Verdict::Nok
        } else {
            Verdict::Ok
        };
        let class = t
            .votes
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|v| v.0.clone())
            .unwrap_or_else(|| "".into());
        let n: u32 = t.votes.iter().map(|v| v.2).sum();
        PartEvent {
            part_id: t.id,
            ts_ms,
            verdict,
            class,
            vote_share: if verdict == Verdict::Nok {
                share
            } else {
                1.0 - share
            },
            mean_confidence: if n > 0 { total / n as f32 } else { 0.0 },
            frames_seen: t.hits,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(class: &str, conf: f32, cx: f32, cy: f32) -> Detection {
        Detection {
            class: class.into(),
            confidence: conf,
            bbox: BBox {
                cx,
                cy,
                w: 0.1,
                h: 0.15,
            },
        }
    }

    fn tracker() -> Tracker {
        Tracker::new(InspectionConfig::default())
    }

    /// Moves one part from x=0.1 to x=0.9 in steps of 0.03.
    fn run_part(
        t: &mut Tracker,
        start_seq: u64,
        cy: f32,
        class_at: impl Fn(u64) -> (&'static str, f32),
    ) -> Vec<PartEvent> {
        let mut events = Vec::new();
        for i in 0..27u64 {
            let (class, conf) = class_at(i);
            let d = det(class, conf, 0.1 + 0.03 * i as f32, cy);
            events.extend(t.update(start_seq + i, &[d], 0.0, 0));
        }
        events
    }

    #[test]
    fn counts_each_part_once() {
        let mut t = tracker();
        let ev = run_part(&mut t, 0, 0.5, |_| ("part_ok", 0.9));
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].verdict, Verdict::Ok);
        assert!(ev[0].frames_seen >= 2);
    }

    #[test]
    fn defect_vote_wins_even_with_some_ok_frames() {
        let mut t = tracker();
        // Defect visible in 2 of 3 frames.
        let ev = run_part(&mut t, 0, 0.5, |i| {
            if i % 3 == 0 {
                ("part_ok", 0.8)
            } else {
                ("part_defect", 0.7)
            }
        });
        assert_eq!(ev.len(), 1);
        assert_eq!(ev[0].verdict, Verdict::Nok);
        assert_eq!(&*ev[0].class, "part_defect");
    }

    #[test]
    fn single_bad_frame_does_not_flip_a_good_part() {
        let mut t = tracker();
        let ev = run_part(&mut t, 0, 0.5, |i| {
            if i == 5 {
                ("part_defect", 0.5)
            } else {
                ("part_ok", 0.9)
            }
        });
        assert_eq!(ev[0].verdict, Verdict::Ok);
    }

    #[test]
    fn two_parts_side_by_side_are_separate() {
        let mut t = tracker();
        let mut events = Vec::new();
        for i in 0..27u64 {
            let x = 0.1 + 0.03 * i as f32;
            let dets = [det("part_ok", 0.9, x, 0.3), det("part_defect", 0.9, x, 0.7)];
            events.extend(t.update(i, &dets, 0.0, 0));
        }
        assert_eq!(events.len(), 2);
        let noks = events.iter().filter(|e| e.verdict == Verdict::Nok).count();
        assert_eq!(noks, 1);
    }

    #[test]
    fn part_appearing_after_the_line_is_not_counted() {
        let mut t = tracker();
        let mut events = Vec::new();
        for i in 0..10u64 {
            events.extend(t.update(
                i,
                &[det("part_ok", 0.9, 0.6 + 0.03 * i as f32, 0.5)],
                0.0,
                0,
            ));
        }
        assert!(events.is_empty());
    }

    #[test]
    fn short_dropout_keeps_the_track() {
        let mut t = tracker();
        let mut events = Vec::new();
        for i in 0..81u64 {
            let x = 0.1 + 0.01 * i as f32;
            // The model misses the part for three frames right at the line.
            let dets: Vec<_> = if (38..41).contains(&i) {
                vec![]
            } else {
                vec![det("part_ok", 0.9, x, 0.5)]
            };
            events.extend(t.update(i, &dets, 0.0, 0));
        }
        assert_eq!(events.len(), 1, "counted exactly once across the gap");
    }

    #[test]
    fn detections_below_min_confidence_are_ignored() {
        let mut t = tracker();
        let mut events = Vec::new();
        for i in 0..27u64 {
            let x = 0.1 + 0.03 * i as f32;
            let dets = [det("part_ok", 0.9, x, 0.3), det("part_defect", 0.2, x, 0.7)];
            events.extend(t.update(i, &dets, 0.4, 0));
        }
        assert_eq!(events.len(), 1, "the weak detection never becomes a part");
        assert_eq!(events[0].verdict, Verdict::Ok);
    }

    #[test]
    fn stale_tracks_are_dropped() {
        let mut t = tracker();
        t.update(0, &[det("part_ok", 0.9, 0.2, 0.5)], 0.0, 0);
        assert_eq!(t.active_tracks(), 1);
        t.update(100, &[], 0.0, 0);
        assert_eq!(t.active_tracks(), 0);
    }
}
