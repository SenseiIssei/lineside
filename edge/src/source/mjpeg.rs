//! MJPEG over HTTP, the lowest common denominator of IP cameras and phone
//! camera apps.
//!
//! The HTTP part is a minimal hand-written HTTP/1.0 client on a plain
//! `TcpStream`, for two reasons: HTTP/1.0 rules out chunked encoding, which
//! would otherwise splice chunk headers into JPEG data, and a socket read
//! timeout gives a clean "camera went silent" signal that triggers a
//! reconnect. Frames are cut out of the byte stream by JPEG markers instead
//! of trusting multipart headers, which vary a lot between vendors.

use super::{Pacer, Source};
use crate::codec;
use crate::frame::{now_ms, Frame};
use anyhow::{anyhow, bail, Context, Result};
use base64::Engine;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

const READ_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_BACKOFF: Duration = Duration::from_secs(30);

pub struct Mjpeg {
    url: String,
    target: Target,
    pacer: Pacer,
    conn: Option<TcpStream>,
    scanner: JpegScanner,
    read_buf: Vec<u8>,
    seq: u64,
    backoff: Duration,
}

struct Target {
    host: String,
    port: u16,
    path: String,
    auth: Option<String>,
}

impl Mjpeg {
    pub fn new(url: String, max_fps: f32) -> Self {
        let target = parse_url(&url).unwrap_or(Target {
            host: String::new(),
            port: 0,
            path: String::new(),
            auth: None,
        });
        Self {
            url,
            target,
            pacer: Pacer::new(max_fps),
            conn: None,
            scanner: JpegScanner::new(8 << 20),
            read_buf: vec![0; 64 * 1024],
            seq: 0,
            backoff: Duration::from_secs(1),
        }
    }

    fn connect(&mut self) -> Result<TcpStream> {
        let t = &self.target;
        if t.host.is_empty() {
            bail!("invalid MJPEG url {}", self.url);
        }
        let addr = (t.host.as_str(), t.port)
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| anyhow!("cannot resolve {}", t.host))?;
        let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(3))
            .with_context(|| format!("connecting to {addr}"))?;
        s.set_read_timeout(Some(READ_TIMEOUT))?;
        s.set_nodelay(true)?;
        let mut req = format!(
            "GET {} HTTP/1.0\r\nHost: {}\r\nUser-Agent: lineside-edge\r\n",
            t.path, t.host
        );
        if let Some(a) = &t.auth {
            req.push_str(&format!("Authorization: Basic {a}\r\n"));
        }
        req.push_str("\r\n");
        s.write_all(req.as_bytes())?;

        // Read the response head, hand whatever body bytes came with it to the scanner.
        let mut head = Vec::with_capacity(1024);
        let body_start = loop {
            let n = s.read(&mut self.read_buf)?;
            if n == 0 {
                bail!("camera closed the connection during the handshake");
            }
            head.extend_from_slice(&self.read_buf[..n]);
            if let Some(i) = find(&head, b"\r\n\r\n") {
                break i + 4;
            }
            if head.len() > 16 * 1024 {
                bail!("response header too large");
            }
        };
        let status = head.split(|&b| b == b'\n').next().unwrap_or_default();
        let status = String::from_utf8_lossy(status);
        if !status.contains(" 200") {
            bail!("camera answered `{}`", status.trim());
        }
        self.scanner.clear();
        self.scanner.push(&head[body_start..]);
        Ok(s)
    }
}

impl Source for Mjpeg {
    fn next_frame(&mut self) -> Result<Option<Frame>> {
        if self.conn.is_none() {
            match self.connect() {
                Ok(s) => {
                    log::info!("connected to {}", self.url);
                    self.conn = Some(s);
                    self.backoff = Duration::from_secs(1);
                }
                Err(e) => {
                    std::thread::sleep(self.backoff);
                    self.backoff = (self.backoff * 2).min(MAX_BACKOFF);
                    return Err(e.context("camera offline, retrying"));
                }
            }
        }
        loop {
            // Drain everything already buffered and keep only the newest frame:
            // after a hiccup we want the present, not a backlog.
            let mut latest = None;
            while let Some(j) = self.scanner.next_jpeg() {
                latest = Some(j);
            }
            if let Some(jpeg) = latest {
                if self.pacer.admit() {
                    let captured = Instant::now();
                    match codec::decode(&jpeg) {
                        Ok(image) => {
                            self.seq += 1;
                            return Ok(Some(Frame {
                                seq: self.seq,
                                captured,
                                ts_ms: now_ms(),
                                image,
                                jpeg: Some(jpeg),
                                truth: None,
                            }));
                        }
                        Err(e) => log::debug!("skipping undecodable frame: {e}"),
                    }
                }
            }
            let conn = self.conn.as_mut().expect("connected above");
            let n = match conn.read(&mut self.read_buf) {
                Ok(0) => {
                    self.conn = None;
                    bail!("camera closed the stream");
                }
                Ok(n) => n,
                Err(e) => {
                    self.conn = None;
                    return Err(anyhow!(e).context("camera stream stalled"));
                }
            };
            self.scanner.push(&self.read_buf[..n]);
        }
    }

    fn describe(&self) -> String {
        format!("mjpeg {}", self.url)
    }
}

fn parse_url(url: &str) -> Option<Target> {
    let rest = url.strip_prefix("http://")?;
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let (auth, hostport) = match authority.rsplit_once('@') {
        Some((userinfo, hp)) => (
            Some(base64::engine::general_purpose::STANDARD.encode(userinfo)),
            hp,
        ),
        None => (None, authority),
    };
    let (host, port) = match hostport.rsplit_once(':') {
        Some((h, p)) => (h, p.parse().ok()?),
        None => (hostport, 80),
    };
    Some(Target {
        host: host.to_string(),
        port,
        path: path.to_string(),
        auth,
    })
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Cuts complete JPEG images out of an arbitrary byte stream.
///
/// Inside JPEG entropy-coded data every 0xFF byte is followed by 0x00 or a
/// restart marker, so the end-of-image marker FF D9 only appears at the real
/// end of a baseline JPEG. Embedded EXIF thumbnails would break this, but
/// streaming cameras do not send them; a frame that fails to decode is simply
/// skipped by the caller.
pub struct JpegScanner {
    buf: Vec<u8>,
    max: usize,
}

impl JpegScanner {
    pub fn new(max: usize) -> Self {
        Self {
            buf: Vec::with_capacity(256 * 1024),
            max,
        }
    }

    pub fn clear(&mut self) {
        self.buf.clear();
    }

    pub fn push(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
        if self.buf.len() > self.max {
            // Garbage or a frame larger than any sane camera sends: start over.
            self.buf.clear();
        }
    }

    pub fn next_jpeg(&mut self) -> Option<Vec<u8>> {
        let Some(start) = find(&self.buf, &[0xFF, 0xD8, 0xFF]) else {
            // Keep the last two bytes in case a marker was split across reads.
            let keep = self.buf.len().min(2);
            self.buf.drain(..self.buf.len() - keep);
            return None;
        };
        let end = find(&self.buf[start + 2..], &[0xFF, 0xD9])? + start + 2 + 2;
        let jpeg = self.buf[start..end].to_vec();
        self.buf.drain(..end);
        Some(jpeg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_jpeg(body: u8) -> Vec<u8> {
        vec![
            0xFF, 0xD8, 0xFF, 0xE0, body, body, 0xFF, 0x00, body, 0xFF, 0xD9,
        ]
    }

    #[test]
    fn finds_frames_across_split_reads() {
        let mut stream = b"--boundary\r\nContent-Type: image/jpeg\r\n\r\n".to_vec();
        stream.extend(fake_jpeg(1));
        stream.extend(b"\r\n--boundary\r\n\r\n");
        stream.extend(fake_jpeg(2));

        let mut s = JpegScanner::new(1 << 20);
        let mut out = Vec::new();
        for chunk in stream.chunks(3) {
            s.push(chunk);
            while let Some(j) = s.next_jpeg() {
                out.push(j);
            }
        }
        assert_eq!(out, vec![fake_jpeg(1), fake_jpeg(2)]);
    }

    #[test]
    fn incomplete_frame_waits_for_more_data() {
        let mut s = JpegScanner::new(1 << 20);
        let j = fake_jpeg(9);
        s.push(&j[..6]);
        assert!(s.next_jpeg().is_none());
        s.push(&j[6..]);
        assert_eq!(s.next_jpeg(), Some(j));
    }

    #[test]
    fn parses_urls() {
        let t = parse_url("http://user:pw@192.168.2.50:8081/video").unwrap();
        assert_eq!(t.host, "192.168.2.50");
        assert_eq!(t.port, 8081);
        assert_eq!(t.path, "/video");
        assert!(t.auth.is_some());
        let t = parse_url("http://cam.local").unwrap();
        assert_eq!((t.port, t.path.as_str()), (80, "/"));
        assert!(parse_url("rtsp://cam/stream").is_none());
    }
}
