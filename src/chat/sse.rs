//! A small Server-Sent Events parser. The wire format is lines: `event: name`, `data: text`,
//! a blank line ends the event. Lines starting with `:` are comments; `id:` and `retry:` are
//! ignored. Several `data:` lines of one event are joined with `\n`.

use super::provider::SseEvent;
use std::io::{self, BufRead};

#[derive(Default)]
pub struct Parser {
    event: String,
    data: Vec<String>,
}

impl Parser {
    /// Feeds one line (without its line ending). Returns an event when a blank line completes one.
    pub fn push_line(&mut self, line: &str) -> Option<SseEvent> {
        if line.is_empty() {
            return self.take();
        }
        if line.starts_with(':') {
            return None;
        }
        let (field, value) = line.split_once(':').unwrap_or((line, ""));
        let value = value.strip_prefix(' ').unwrap_or(value);
        match field {
            "event" => self.event = value.to_string(),
            "data" => self.data.push(value.to_string()),
            _ => {} // id, retry, unknown
        }
        None
    }

    /// At end of input: an event still being built is dispatched.
    pub fn finish(&mut self) -> Option<SseEvent> {
        self.take()
    }

    fn take(&mut self) -> Option<SseEvent> {
        if self.event.is_empty() && self.data.is_empty() {
            return None;
        }
        Some(SseEvent { event: std::mem::take(&mut self.event), data: std::mem::take(&mut self.data).join("\n") })
    }
}

/// Reads events from a stream, one at a time.
pub struct Events<R> {
    reader: R,
    parser: Parser,
    done: bool,
}

pub fn events<R: BufRead>(reader: R) -> Events<R> {
    Events { reader, parser: Parser::default(), done: false }
}

impl<R: BufRead> Iterator for Events<R> {
    type Item = io::Result<SseEvent>;

    fn next(&mut self) -> Option<Self::Item> {
        while !self.done {
            let mut raw = Vec::new();
            match self.reader.read_until(b'\n', &mut raw) {
                Err(e) => {
                    self.done = true;
                    return Some(Err(e));
                }
                Ok(0) => {
                    self.done = true;
                    return self.parser.finish().map(Ok);
                }
                Ok(_) => {
                    let line = String::from_utf8_lossy(&raw);
                    let line = line.trim_end_matches(['\n', '\r']);
                    if let Some(event) = self.parser.push_line(line) {
                        return Some(Ok(event));
                    }
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor, Read};

    fn collect<R: BufRead>(reader: R) -> Vec<SseEvent> {
        events(reader).map(Result::unwrap).collect()
    }

    fn ev(event: &str, data: &str) -> SseEvent {
        SseEvent { event: event.into(), data: data.into() }
    }

    /// Returns one byte per `read`, like a slow network.
    struct OneByte(Cursor<Vec<u8>>);
    impl Read for OneByte {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = 1.min(buf.len());
            self.0.read(&mut buf[..n])
        }
    }

    const STREAM: &str = ": comment\nevent: a\ndata: 1\nid: 7\nretry: 5\n\nevent: b\ndata: x\ndata: y\n\n";

    #[test]
    fn dispatches_on_blank_line_and_joins_data() {
        assert_eq!(collect(Cursor::new(STREAM)), vec![ev("a", "1"), ev("b", "x\ny")]);
    }

    #[test]
    fn accepts_crlf() {
        let crlf = STREAM.replace('\n', "\r\n");
        assert_eq!(collect(Cursor::new(crlf)), vec![ev("a", "1"), ev("b", "x\ny")]);
    }

    #[test]
    fn final_event_without_blank_line() {
        assert_eq!(collect(Cursor::new("event: a\ndata: 1")), vec![ev("a", "1")]);
    }

    #[test]
    fn works_with_one_byte_reads() {
        let reader = BufReader::with_capacity(1, OneByte(Cursor::new(STREAM.as_bytes().to_vec())));
        assert_eq!(collect(reader), vec![ev("a", "1"), ev("b", "x\ny")]);
    }
}
