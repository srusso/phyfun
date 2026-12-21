//! The input field: text, caret, editing and message history. Pure, so tests need no window.

use super::layout::sanitize;

const PASTE_LIMIT: usize = 4000;

/// A visual line of the input: char positions `start..end` into the text.
pub type VisualLine = (usize, usize);

#[derive(Default)]
pub struct InputField {
    text: String,
    /// Caret position, in chars.
    caret: usize,
    history: Vec<String>,
    /// Which history entry is shown (an index into `history`), if one is being recalled.
    recalling: Option<usize>,
}

impl InputField {
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn caret(&self) -> usize {
        self.caret
    }

    fn len(&self) -> usize {
        self.text.chars().count()
    }

    fn byte_index(&self, char_index: usize) -> usize {
        self.text.char_indices().nth(char_index).map_or(self.text.len(), |(i, _)| i)
    }

    fn set_text(&mut self, text: String) {
        self.text = text;
        self.caret = self.len();
    }

    /// Inserts one typed character. Characters outside ASCII are mapped like replies are.
    pub fn insert_char(&mut self, c: char) {
        if c == '\n' {
            self.insert_raw("\n");
        } else if !c.is_control() {
            self.insert_raw(&sanitize(&c.to_string()));
        }
    }

    pub fn insert_newline(&mut self) {
        self.insert_raw("\n");
    }

    /// Pasted text: newlines become spaces and it is capped at 4000 chars.
    pub fn paste(&mut self, text: &str) {
        let flat: String = text
            .chars()
            .map(|c| if c == '\n' || c == '\r' || c == '\t' { ' ' } else { c })
            .filter(|c| !c.is_control())
            .take(PASTE_LIMIT)
            .collect();
        self.insert_raw(&sanitize(&flat));
    }

    fn insert_raw(&mut self, s: &str) {
        let at = self.byte_index(self.caret);
        self.text.insert_str(at, s);
        self.caret += s.chars().count();
        self.recalling = None;
    }

    pub fn backspace(&mut self) {
        if self.caret > 0 {
            self.caret -= 1;
            let at = self.byte_index(self.caret);
            self.text.remove(at);
            self.recalling = None;
        }
    }

    pub fn delete(&mut self) {
        if self.caret < self.len() {
            let at = self.byte_index(self.caret);
            self.text.remove(at);
            self.recalling = None;
        }
    }

    pub fn left(&mut self) {
        self.caret = self.caret.saturating_sub(1);
    }

    pub fn right(&mut self) {
        self.caret = (self.caret + 1).min(self.len());
    }

    /// Start of the caret's line (between newlines).
    pub fn home(&mut self) {
        let before: Vec<char> = self.text.chars().take(self.caret).collect();
        self.caret = before.iter().rposition(|&c| c == '\n').map_or(0, |i| i + 1);
    }

    pub fn end(&mut self) {
        let after = self.text.chars().skip(self.caret).position(|c| c == '\n');
        self.caret = after.map_or(self.len(), |i| self.caret + i);
    }

    fn line_of(&self, lines: &[VisualLine]) -> usize {
        // The caret at a wrap point belongs to the later line.
        lines.iter().rposition(|&(start, _)| start <= self.caret).unwrap_or(0)
    }

    /// Up: the previous visual line, or (on the first line, with nothing typed or while a
    /// recalled message is shown) an older message from the history.
    pub fn up(&mut self, lines: &[VisualLine]) {
        let line = self.line_of(lines);
        if line > 0 {
            let column = self.caret - lines[line].0;
            let (start, end) = lines[line - 1];
            self.caret = (start + column).min(end.saturating_sub(1).max(start));
        } else if self.text.is_empty() || self.recalling.is_some() {
            let next = match self.recalling {
                Some(0) => return,
                Some(i) => i - 1,
                None if self.history.is_empty() => return,
                None => self.history.len() - 1,
            };
            self.set_text(self.history[next].clone());
            self.recalling = Some(next);
        }
    }

    pub fn down(&mut self, lines: &[VisualLine]) {
        let line = self.line_of(lines);
        if line + 1 < lines.len() {
            let column = self.caret - lines[line].0;
            let (start, end) = lines[line + 1];
            let last = line + 2 == lines.len();
            self.caret = (start + column).min(if last { end } else { end.saturating_sub(1).max(start) });
        } else if let Some(i) = self.recalling {
            if i + 1 < self.history.len() {
                self.set_text(self.history[i + 1].clone());
                self.recalling = Some(i + 1);
            } else {
                self.set_text(String::new());
                self.recalling = None;
            }
        }
    }

    /// Returns the typed text and empties the field, remembering it for Up.
    pub fn take(&mut self) -> String {
        let text = self.text.trim().to_string();
        self.text.clear();
        self.caret = 0;
        self.recalling = None;
        if !text.is_empty() && self.history.last() != Some(&text) {
            self.history.push(text.clone());
        }
        text
    }
}

/// Splits the text into visual lines: at newlines, and where a line is wider than `width`
/// (preferring to break after a space).
pub fn visual_lines(text: &str, width: f32, measure: &dyn Fn(&str) -> f32) -> Vec<VisualLine> {
    let chars: Vec<char> = text.chars().collect();
    let mut lines = Vec::new();
    let mut start = 0;
    loop {
        let newline = chars[start..].iter().position(|&c| c == '\n').map(|i| start + i);
        let limit = newline.unwrap_or(chars.len());
        let mut line_start = start;
        loop {
            let mut end = line_start;
            let mut candidate = String::new();
            while end < limit {
                candidate.push(chars[end]);
                if measure(&candidate) > width && end > line_start {
                    break;
                }
                end += 1;
            }
            if end >= limit {
                lines.push((line_start, limit));
                break;
            }
            // Break after the last space on the line, if any.
            let cut = chars[line_start..end].iter().rposition(|&c| c == ' ').map_or(end, |i| line_start + i + 1);
            lines.push((line_start, cut));
            line_start = cut;
        }
        match newline {
            Some(n) => start = n + 1,
            None => break,
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(text: &str) -> InputField {
        let mut f = InputField::default();
        f.paste(text);
        f
    }

    fn ten(s: &str) -> f32 {
        s.chars().count() as f32 * 10.0
    }

    #[test]
    fn insert_at_the_caret() {
        let mut f = field("ac");
        f.left();
        f.insert_char('b');
        assert_eq!(f.text(), "abc");
        assert_eq!(f.caret(), 2);
    }

    #[test]
    fn backspace_and_delete_at_both_ends() {
        let mut f = field("ab");
        f.backspace();
        assert_eq!(f.text(), "a");
        f.delete(); // at the end: nothing
        assert_eq!(f.text(), "a");
        f.backspace();
        f.backspace(); // at the start: nothing
        assert_eq!(f.text(), "");
        let mut f = field("ab");
        f.home();
        f.backspace();
        assert_eq!(f.text(), "ab");
        f.delete();
        assert_eq!(f.text(), "b");
    }

    #[test]
    fn home_and_end_work_per_line() {
        let mut f = field("");
        for c in "ab".chars() {
            f.insert_char(c);
        }
        f.insert_newline();
        f.insert_char('c');
        f.home();
        assert_eq!(f.caret(), 3);
        f.end();
        assert_eq!(f.caret(), 4);
        f.left();
        f.left();
        f.end();
        assert_eq!(f.caret(), 2);
    }

    #[test]
    fn paste_flattens_newlines_and_caps() {
        let f = field("a\nb\r\nc");
        assert_eq!(f.text(), "a b  c");
        let f = field(&"x".repeat(5000));
        assert_eq!(f.text().len(), 4000);
    }

    #[test]
    fn typed_symbols_are_asciified() {
        let mut f = InputField::default();
        f.insert_char('γ');
        assert_eq!(f.text(), "gamma");
    }

    #[test]
    fn caret_moves_across_wrapped_lines() {
        // "aaaa bbbb cccc" at width 60 wraps as "aaaa " / "bbbb " / "cccc".
        let text = "aaaa bbbb cccc";
        let lines = visual_lines(text, 60.0, &ten);
        assert_eq!(lines, vec![(0, 5), (5, 10), (10, 14)]);
        let mut f = field(text);
        f.up(&lines);
        assert_eq!(f.caret(), 9);
        f.up(&lines);
        assert_eq!(f.caret(), 4);
        f.down(&lines);
        assert_eq!(f.caret(), 9);
    }

    #[test]
    fn caret_moves_across_newlines() {
        let text = "ab\ncd";
        let lines = visual_lines(text, 100.0, &ten);
        assert_eq!(lines, vec![(0, 2), (3, 5)]);
        let mut f = field("");
        f.insert_char('a');
        f.insert_char('b');
        f.insert_newline();
        f.insert_char('c');
        f.up(&lines);
        assert_eq!(f.caret(), 1);
    }

    #[test]
    fn history_recall_with_up_and_down() {
        let mut f = InputField::default();
        for message in ["first", "second"] {
            f.paste(message);
            assert_eq!(f.take(), message);
        }
        let lines = visual_lines("", 100.0, &ten);
        f.up(&lines);
        assert_eq!(f.text(), "second");
        f.up(&visual_lines(f.text(), 100.0, &ten));
        assert_eq!(f.text(), "first");
        f.up(&visual_lines(f.text(), 100.0, &ten)); // already the oldest
        assert_eq!(f.text(), "first");
        f.down(&visual_lines(f.text(), 100.0, &ten));
        assert_eq!(f.text(), "second");
        f.down(&visual_lines(f.text(), 100.0, &ten));
        assert_eq!(f.text(), "");
    }

    #[test]
    fn up_does_not_replace_typed_text() {
        let mut f = InputField::default();
        f.paste("old");
        f.take();
        f.paste("new");
        f.up(&visual_lines("new", 100.0, &ten));
        assert_eq!(f.text(), "new");
    }
}
