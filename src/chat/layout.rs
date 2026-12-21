//! Turning text into lines that fit the panel: ASCII-fying (the default font has no other
//! glyphs), word wrapping and a small markdown subset. Pure: text widths come from a `measure`
//! closure, so tests need no window.

pub type Measure<'a> = &'a dyn Fn(&str) -> f32;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Style {
    Normal,
    Code,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LineKind {
    Text,
    Heading,
    Code,
}

/// One display line: a marker or indent (`prefix`) and styled text.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    pub kind: LineKind,
    pub prefix: String,
    pub segments: Vec<(String, Style)>,
}

impl Line {
    fn blank() -> Self {
        Line { kind: LineKind::Text, prefix: String::new(), segments: Vec::new() }
    }

    /// The whole line as plain text.
    #[cfg(test)]
    pub fn text(&self) -> String {
        let mut text = self.prefix.clone();
        for (part, _) in &self.segments {
            text.push_str(part);
        }
        text
    }
}

/// Maps common non-ASCII symbols to ASCII, and anything else to `?`. Applied when laying text
/// out, not to the stored text, so copying gives the original.
pub fn sanitize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        let mapped = match c {
            '\n' => "\n",
            '\t' => "    ",
            c if c.is_ascii_control() => " ",
            c if c.is_ascii() => {
                out.push(c);
                continue;
            }
            'α' => "alpha",
            'β' => "beta",
            'γ' => "gamma",
            'δ' => "delta",
            'Δ' => "Delta",
            'ε' => "epsilon",
            'θ' => "theta",
            'λ' => "lambda",
            'μ' | 'µ' => "mu",
            'ν' => "nu",
            'π' => "pi",
            'ρ' => "rho",
            'σ' => "sigma",
            'τ' => "tau",
            'φ' => "phi",
            'ψ' => "psi",
            'ω' => "omega",
            'Ω' => "Omega",
            '→' => "->",
            '←' => "<-",
            '↔' => "<->",
            '≈' => "~",
            '≠' => "!=",
            '≤' => "<=",
            '≥' => ">=",
            '×' => "x",
            '·' => "*",
            '−' => "-",
            '±' => "+/-",
            '²' => "^2",
            '³' => "^3",
            '√' => "sqrt",
            '∞' => "inf",
            '°' => " deg",
            '‘' | '’' => "'",
            '“' | '”' => "\"",
            '–' | '—' => "-",
            '…' => "...",
            _ => "?",
        };
        out.push_str(mapped);
    }
    out
}

/// A word: pieces of text that may differ in style, e.g. "`foo`," is code then normal.
type Word = Vec<(String, Style)>;

fn word_text(word: &Word) -> String {
    word.iter().map(|(text, _)| text.as_str()).collect()
}

/// Appends a piece, merging it into the previous one when the style is the same.
fn push_piece(parts: &mut Vec<(String, Style)>, text: &str, style: Style) {
    match parts.last_mut() {
        Some((last, last_style)) if *last_style == style => last.push_str(text),
        _ => parts.push((text.to_string(), style)),
    }
}

/// Cuts a word that is wider than a line into pieces that fit, by characters.
fn split_word(word: &Word, width: f32, measure: Measure) -> Vec<Word> {
    let mut pieces: Vec<Word> = Vec::new();
    let mut current: Word = Vec::new();
    let mut current_text = String::new();
    for (text, style) in word {
        for c in text.chars() {
            let mut candidate = current_text.clone();
            candidate.push(c);
            if !current_text.is_empty() && measure(&candidate) > width {
                pieces.push(std::mem::take(&mut current));
                current_text.clear();
            }
            current_text.push(c);
            push_piece(&mut current, &c.to_string(), *style);
        }
    }
    if !current.is_empty() {
        pieces.push(current);
    }
    pieces
}

/// Greedy word wrap. The first line may have a different width from the rest (a bullet marker).
fn wrap_words(words: &[Word], first_width: f32, rest_width: f32, measure: Measure) -> Vec<Word> {
    let mut lines: Vec<Word> = Vec::new();
    let mut current: Word = Vec::new();
    let mut current_text = String::new();
    for word in words {
        let width = if lines.is_empty() { first_width } else { rest_width };
        let pieces = if measure(&word_text(word)) > width { split_word(word, width, measure) } else { vec![word.clone()] };
        for piece in pieces {
            let width = if lines.is_empty() { first_width } else { rest_width };
            let piece_text = word_text(&piece);
            let candidate = if current_text.is_empty() { piece_text.clone() } else { format!("{current_text} {piece_text}") };
            if !current_text.is_empty() && measure(&candidate) > width {
                lines.push(std::mem::take(&mut current));
                current_text.clear();
            }
            if !current_text.is_empty() {
                // The space takes the style of the text before it.
                let style = current.last().map_or(Style::Normal, |(_, s)| *s);
                push_piece(&mut current, " ", style);
                current_text.push(' ');
            }
            for (text, style) in &piece {
                push_piece(&mut current, text, *style);
            }
            current_text.push_str(&piece_text);
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

/// Wraps plain text, keeping explicit newlines. For notes, errors and your own messages.
pub fn wrap_plain(text: &str, width: f32, measure: Measure) -> Vec<String> {
    let mut lines = Vec::new();
    for source in sanitize(text).split('\n') {
        let words: Vec<Word> = source.split_whitespace().map(|w| vec![(w.to_string(), Style::Normal)]).collect();
        if words.is_empty() {
            lines.push(String::new());
        }
        for line in wrap_words(&words, width, width, measure) {
            lines.push(word_text(&line));
        }
    }
    lines
}

/// Removes `**bold**` and `*italic*` markers. Anything that doesn't look like emphasis is kept,
/// so "2*3" and "a * b" survive.
fn strip_emphasis(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let (mut bold_open, mut italic_open) = (false, false);
    let mut i = 0;
    while i < chars.len() {
        if chars[i] != '*' {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        if chars.get(i + 1) == Some(&'*') {
            let closes_later = chars[i + 2..].windows(2).any(|w| w == ['*', '*']);
            if bold_open || closes_later {
                bold_open = !bold_open;
                i += 2;
                continue;
            }
            out.push_str("**");
            i += 2;
            continue;
        }
        let before = if i == 0 { None } else { Some(chars[i - 1]) };
        let after = chars.get(i + 1).copied();
        let opens = !italic_open && before.is_none_or(|c| !c.is_alphanumeric()) && after.is_some_and(|c| !c.is_whitespace());
        let closes = italic_open && before.is_some_and(|c| !c.is_whitespace());
        if opens || closes {
            italic_open = !italic_open;
        } else {
            out.push('*');
        }
        i += 1;
    }
    out
}

/// Splits a line into words, with `code` spans styled and emphasis markers removed.
fn parse_inline(text: &str) -> Vec<Word> {
    let mut words: Vec<Word> = Vec::new();
    let mut current: Word = Vec::new();
    for (index, segment) in text.split('`').enumerate() {
        let (style, segment) = if index % 2 == 1 { (Style::Code, segment.to_string()) } else { (Style::Normal, strip_emphasis(segment)) };
        for c in segment.chars() {
            if c.is_whitespace() {
                if !current.is_empty() {
                    words.push(std::mem::take(&mut current));
                }
            } else {
                push_piece(&mut current, &c.to_string(), style);
            }
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

/// The text after a list marker: `("  - ", rest)` for bullets and `("  1. ", rest)` for numbers.
fn list_marker(line: &str) -> Option<(String, &str)> {
    let indent = line.len() - line.trim_start().len();
    let body = &line[indent..];
    let pad = " ".repeat(2 + indent);
    if let Some(rest) = body.strip_prefix("- ").or_else(|| body.strip_prefix("* ")) {
        return Some((format!("{pad}- "), rest));
    }
    let digits = body.chars().take_while(char::is_ascii_digit).count();
    if (1..=3).contains(&digits)
        && let Some(rest) = body[digits..].strip_prefix(". ")
    {
        return Some((format!("{pad}{}. ", &body[..digits]), rest));
    }
    None
}

fn heading(line: &str) -> Option<&str> {
    let hashes = line.chars().take_while(|&c| c == '#').count();
    if (1..=3).contains(&hashes) { line[hashes..].strip_prefix(' ') } else { None }
}

fn text_lines(kind: LineKind, first: &str, rest: &str, content: &str, width: f32, measure: Measure) -> Vec<Line> {
    let words = parse_inline(content);
    let first_width = width - measure(first);
    let rest_width = width - measure(rest);
    let wrapped = wrap_words(&words, first_width.max(1.0), rest_width.max(1.0), measure);
    if wrapped.is_empty() {
        return vec![Line { kind, prefix: first.to_string(), segments: Vec::new() }];
    }
    wrapped
        .into_iter()
        .enumerate()
        .map(|(i, segments)| Line { kind, prefix: if i == 0 { first } else { rest }.to_string(), segments })
        .collect()
}

/// Lays out a reply: paragraphs, bullets, numbered lists, headings and code blocks.
pub fn layout_markdown(raw: &str, width: f32, measure: Measure) -> Vec<Line> {
    let mut lines: Vec<Line> = Vec::new();
    let mut in_code = false;
    for source in sanitize(raw).split('\n') {
        if source.trim_start().starts_with("```") {
            in_code = !in_code;
            continue;
        }
        if in_code {
            // Kept as written; only cut when a line is wider than the panel.
            let word: Word = vec![(source.to_string(), Style::Code)];
            let pieces = if measure(source) > width { split_word(&word, width, measure) } else { vec![word] };
            for piece in pieces {
                let segments = if source.is_empty() { Vec::new() } else { piece };
                lines.push(Line { kind: LineKind::Code, prefix: String::new(), segments });
            }
        } else if source.trim().is_empty() {
            if lines.last().is_some_and(|l| l != &Line::blank()) {
                lines.push(Line::blank());
            }
        } else if let Some(content) = heading(source) {
            lines.extend(text_lines(LineKind::Heading, "", "", content, width, measure));
        } else if let Some((marker, content)) = list_marker(source) {
            let rest = " ".repeat(marker.len());
            lines.extend(text_lines(LineKind::Text, &marker, &rest, content, width, measure));
        } else {
            lines.extend(text_lines(LineKind::Text, "", "", source, width, measure));
        }
    }
    while lines.last().is_some_and(|l| l == &Line::blank()) {
        lines.pop();
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 10 px per character.
    fn ten(s: &str) -> f32 {
        s.chars().count() as f32 * 10.0
    }

    fn texts(lines: &[Line]) -> Vec<String> {
        lines.iter().map(Line::text).collect()
    }

    #[test]
    fn sanitize_maps_symbols() {
        assert_eq!(sanitize("γ = 1/√2"), "gamma = 1/sqrt2");
        assert_eq!(sanitize("a → b"), "a -> b");
        assert_eq!(sanitize("c²"), "c^2");
        assert_eq!(sanitize("20°"), "20 deg");
        assert_eq!(sanitize("“hi” — ok…"), "\"hi\" - ok...");
        assert_eq!(sanitize("fine 😀"), "fine ?");
        assert_eq!(sanitize("a\nb"), "a\nb");
    }

    #[test]
    fn lines_fit_the_width() {
        let lines = wrap_plain("the quick brown fox jumps over the lazy dog", 100.0, &ten);
        assert!(lines.len() > 1);
        assert!(lines.iter().all(|l| ten(l) <= 100.0), "{lines:?}");
        assert_eq!(lines.join(" "), "the quick brown fox jumps over the lazy dog");
    }

    #[test]
    fn long_words_are_split() {
        let lines = wrap_plain("abcdefghijklmnopqrstuvwxyz", 100.0, &ten);
        assert_eq!(lines, vec!["abcdefghij", "klmnopqrst", "uvwxyz"]);
    }

    #[test]
    fn newlines_are_kept_in_plain_text() {
        assert_eq!(wrap_plain("a\n\nb", 100.0, &ten), vec!["a", "", "b"]);
    }

    #[test]
    fn bullet_continuation_is_indented_to_the_text() {
        let lines = layout_markdown("- one two three four five six", 100.0, &ten);
        let texts = texts(&lines);
        assert!(texts[0].starts_with("  - one"));
        assert!(texts.len() > 1);
        assert!(texts[1].starts_with("    ") && !texts[1].trim_start().starts_with('-'));
        assert!(texts.iter().all(|l| ten(l) <= 100.0), "{texts:?}");
    }

    #[test]
    fn numbered_lists_and_headings() {
        let lines = layout_markdown("# Title\n1. first\n2. second", 200.0, &ten);
        assert_eq!(texts(&lines), vec!["Title", "  1. first", "  2. second"]);
        assert_eq!(lines[0].kind, LineKind::Heading);
    }

    #[test]
    fn code_fences_are_kept_as_written() {
        let lines = layout_markdown("text\n```\n  let x = 1;\n\nfoo()\n```\nafter", 300.0, &ten);
        assert_eq!(texts(&lines), vec!["text", "  let x = 1;", "", "foo()", "after"]);
        assert_eq!(lines[1].kind, LineKind::Code);
        assert_eq!(lines[4].kind, LineKind::Text);
    }

    #[test]
    fn unfinished_fence_is_code_until_the_end() {
        let lines = layout_markdown("```\nlet", 300.0, &ten);
        assert_eq!(lines[0].kind, LineKind::Code);
    }

    #[test]
    fn inline_code_keeps_its_style_across_a_wrap() {
        let lines = layout_markdown("aaaa bbbb `cc dd ee` ffff", 70.0, &ten);
        let code: Vec<&str> = lines
            .iter()
            .flat_map(|l| l.segments.iter())
            .filter(|(_, s)| *s == Style::Code)
            .map(|(t, _)| t.as_str())
            .collect();
        assert_eq!(code.join(" ").replace("  ", " "), "cc dd ee".replace("  ", " "));
        assert!(!lines.iter().any(|l| l.text().contains('`')));
    }

    #[test]
    fn emphasis_markers_are_removed_but_math_survives() {
        let lines = layout_markdown("**bold** and *it* but 2*3 and a * b", 400.0, &ten);
        assert_eq!(texts(&lines), vec!["bold and it but 2*3 and a * b"]);
    }

    #[test]
    fn blank_lines_separate_paragraphs() {
        let lines = layout_markdown("a\n\n\n\nb\n\n", 100.0, &ten);
        assert_eq!(texts(&lines), vec!["a", "", "b"]);
    }
}
