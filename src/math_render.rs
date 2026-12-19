//! Native 2D LaTeX-matematikkparser og -renderer for egui.
//!
//! Konverterer LaTeX-formler (`$$...$$`, `\[...\]`, `$...$`, `\(...\)`, `\begin{align*}...`)
//! til leselig, naturlig 2D matematisk notasjon med ekte stabile brøkstreker, integraler,
//! summer med øvre/nedre grenser, rottegn med overstrek, hevet/senket skrift, matriser
//! og strekkbare parenteser – tegnet direkte i `egui::Painter` med Windows Cambria Math.

use eframe::egui::{self, Color32, FontFamily, FontId, Pos2, Stroke, Vec2};
use std::sync::Arc;

// ============================================================================
// 1. FONT-OPPSETT (Cambria Math + Cambria Italic + Segoe UI Symbol på Windows)
// ============================================================================

pub fn math_font_family() -> FontFamily {
    FontFamily::Name(Arc::from("math"))
}

pub fn math_italic_font_family() -> FontFamily {
    FontFamily::Name(Arc::from("math_italic"))
}

/// Laster inn Windows sine innebygde matematikkfonter (`Cambria Math`, `Cambria Italic`
/// og `Segoe UI Symbol`) i egui slik at alle mattesymboler (`∫`, `∑`, `√`, `∞`, `≤`, `ℝ`, `α`, …)
/// vises skarpt og pent uten manglende tegn-bokser.
pub fn install_math_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();

    let mut math_chain: Vec<String> = Vec::new();
    let mut math_italic_chain: Vec<String> = Vec::new();
    let mut fallback_math: Vec<String> = Vec::new();

    #[cfg(windows)]
    {
        let win_fonts = std::env::var("WINDIR")
            .map(|w| std::path::PathBuf::from(w).join("Fonts"))
            .unwrap_or_else(|_| std::path::PathBuf::from(r"C:\Windows\Fonts"));

        // 1. Cambria Math (index 1 inne i cambria.ttc)
        let cambria_ttc = win_fonts.join("cambria.ttc");
        if let Ok(bytes) = std::fs::read(&cambria_ttc) {
            let mut fd = egui::FontData::from_owned(bytes);
            fd.index = 1; // index 0 = Cambria Regular, index 1 = Cambria Math
            fonts.font_data.insert("cambria_math".to_owned(), fd);
            math_chain.push("cambria_math".to_owned());
            fallback_math.push("cambria_math".to_owned());
        }

        // 2. Cambria Italic (for pene skråstilte mattevariabler som x, y, C, f)
        let cambria_italic = win_fonts.join("cambriai.ttf");
        if let Ok(bytes) = std::fs::read(&cambria_italic) {
            fonts
                .font_data
                .insert("cambria_italic".to_owned(), egui::FontData::from_owned(bytes));
            math_italic_chain.push("cambria_italic".to_owned());
        }

        // 3. Segoe UI Symbol (komplett Unicode matte/pil/symbol-fallback)
        let segoe_sym = win_fonts.join("seguisym.ttf");
        if let Ok(bytes) = std::fs::read(&segoe_sym) {
            fonts
                .font_data
                .insert("segoe_ui_symbol".to_owned(), egui::FontData::from_owned(bytes));
            math_chain.push("segoe_ui_symbol".to_owned());
            fallback_math.push("segoe_ui_symbol".to_owned());
        }
    }

    // Bygg math_italic-kjeden: Cambria Italic -> Cambria Math -> Segoe UI Symbol -> standard proporsjonal
    for f in &math_chain {
        if !math_italic_chain.contains(f) {
            math_italic_chain.push(f.clone());
        }
    }

    if let Some(prop) = fonts.families.get(&FontFamily::Proportional).cloned() {
        for f in &prop {
            if !math_chain.contains(f) {
                math_chain.push(f.clone());
            }
            if !math_italic_chain.contains(f) {
                math_italic_chain.push(f.clone());
            }
        }
    }

    // Legg til Cambria Math + Segoe UI Symbol som fallback i vanlig Proportional & Monospace også
    if !fallback_math.is_empty() {
        if let Some(prop) = fonts.families.get_mut(&FontFamily::Proportional) {
            for f in &fallback_math {
                if !prop.contains(f) {
                    prop.push(f.clone());
                }
            }
        }
        if let Some(mono) = fonts.families.get_mut(&FontFamily::Monospace) {
            for f in &fallback_math {
                if !mono.contains(f) {
                    mono.push(f.clone());
                }
            }
        }
    }

    fonts.families.insert(math_font_family(), math_chain);
    fonts
        .families
        .insert(math_italic_font_family(), math_italic_chain);

    ctx.set_fonts(fonts);
}

// ============================================================================
// 2. DOKUMENT- & MELDINGSSEGMENTERING (Kodeblokker, Display-matte, Inline-matte)
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub enum MessageBlock {
    CodeBlock { lang: String, code: String },
    DisplayMath { raw_latex: String },
    Paragraph(Vec<InlineSpan>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum InlineSpan {
    Text(String),
    Bold(String),
    InlineCode(String),
    InlineMath { raw_latex: String },
}

const DISPLAY_ENVS: &[&str] = &[
    "equation",
    "equation*",
    "align",
    "align*",
    "aligned",
    "gather",
    "gather*",
    "multline",
    "multline*",
    "eqnarray",
    "eqnarray*",
];

/// Splitter en chat-melding i kodeblokker, display-matte (`$$...$$`, `\[...\]`, `\begin{align*}...`)
/// og tekst-avsnitt med inline-matte (`$...$`, `\(...\)`).
/// Håndterer uferdige/strømmende meldinger trygt uten krasj eller flimring.
pub fn parse_message_blocks(input: &str) -> Vec<MessageBlock> {
    let mut blocks = Vec::new();
    let bytes = input.as_bytes();
    let len = input.len();
    let mut i = 0usize;
    let mut text_buf = String::new();

    let flush_text = |buf: &mut String, out: &mut Vec<MessageBlock>| {
        if buf.is_empty() {
            return;
        }
        // Splitt på tomme linjer til separate avsnitt for ryddig visning
        let raw = std::mem::take(buf);
        let trimmed_outer = raw.trim_matches('\n');
        if trimmed_outer.is_empty() {
            return;
        }
        for part in trimmed_outer.split("\n\n") {
            let p = part.trim_matches('\n');
            if !p.is_empty() {
                let spans = parse_inline_spans(p);
                if !spans.is_empty() {
                    out.push(MessageBlock::Paragraph(spans));
                }
            }
        }
    };

    while i < len {
        let rest = &input[i..];

        // 1. Fenced code block (``` ... ```) ved starten av linje (eller etter mellomrom)
        let at_line_start = i == 0 || bytes[i - 1] == b'\n';
        if at_line_start && rest.trim_start_matches(' ').starts_with("```") {
            let lead_spaces = rest.len() - rest.trim_start_matches(' ').len();
            let fence_start = i + lead_spaces;
            let after_fence = &input[fence_start + 3..];
            if let Some(nl_pos) = after_fence.find('\n') {
                let lang = after_fence[..nl_pos].trim().to_string();
                let code_start = fence_start + 3 + nl_pos + 1;
                // Finn lukkende ```
                if let Some(close_rel) = find_closing_code_fence(&input[code_start..]) {
                    flush_text(&mut text_buf, &mut blocks);
                    let code = input[code_start..code_start + close_rel]
                        .trim_end_matches('\r')
                        .trim_end_matches('\n')
                        .to_string();
                    blocks.push(MessageBlock::CodeBlock { lang, code });
                    let after_close = code_start + close_rel + 3;
                    // Hopp over resten av lukkelinjen
                    i = if let Some(n2) = input[after_close..].find('\n') {
                        after_close + n2 + 1
                    } else {
                        len
                    };
                    continue;
                }
            }
        }

        // 2. Display math: $$ ... $$ (ikke escapet \$$)
        let escaped = i > 0 && bytes[i - 1] == b'\\';
        if !escaped && rest.starts_with("$$") {
            let inner_start = i + 2;
            if let Some(end_rel) = find_unescaped_substr(&input[inner_start..], "$$") {
                let raw_latex = input[inner_start..inner_start + end_rel].trim().to_string();
                if !raw_latex.is_empty() {
                    flush_text(&mut text_buf, &mut blocks);
                    blocks.push(MessageBlock::DisplayMath { raw_latex });
                    i = inner_start + end_rel + 2;
                    continue;
                }
            }
        }

        // 3. Display math: \[ ... \]
        if rest.starts_with(r"\[") && !escaped {
            let inner_start = i + 2;
            if let Some(end_rel) = find_unescaped_substr(&input[inner_start..], r"\]") {
                let raw_latex = input[inner_start..inner_start + end_rel].trim().to_string();
                if !raw_latex.is_empty() {
                    flush_text(&mut text_buf, &mut blocks);
                    blocks.push(MessageBlock::DisplayMath { raw_latex });
                    i = inner_start + end_rel + 2;
                    continue;
                }
            }
        }

        // 4. Display math environment: \begin{equation|align|gather...} ... \end{...}
        if rest.starts_with(r"\begin{") && !escaped {
            if let Some(close_brace) = rest[7..].find('}') {
                let env_name = &rest[7..7 + close_brace];
                if DISPLAY_ENVS.contains(&env_name) {
                    let end_tag = format!(r"\end{{{}}}", env_name);
                    if let Some(end_rel) = rest.find(&end_tag) {
                        let full_end = i + end_rel + end_tag.len();
                        let raw_latex = input[i..full_end].trim().to_string();
                        flush_text(&mut text_buf, &mut blocks);
                        blocks.push(MessageBlock::DisplayMath { raw_latex });
                        i = full_end;
                        continue;
                    }
                }
            }
        }

        // Ellers legg til neste UTF-8 tegn i tekstbufferen
        let ch = rest.chars().next().unwrap();
        text_buf.push(ch);
        i += ch.len_utf8();
    }

    flush_text(&mut text_buf, &mut blocks);
    blocks
}

fn find_closing_code_fence(s: &str) -> Option<usize> {
    let mut pos = 0;
    for line in s.split_inclusive('\n') {
        if line.trim_start().starts_with("```") {
            let lead = line.len() - line.trim_start().len();
            return Some(pos + lead);
        }
        pos += line.len();
    }
    None
}

fn find_unescaped_substr(haystack: &str, needle: &str) -> Option<usize> {
    let mut start = 0;
    let bytes = haystack.as_bytes();
    while let Some(rel) = haystack[start..].find(needle) {
        let abs = start + rel;
        let mut bs = 0usize;
        let mut k = abs;
        while k > 0 && bytes[k - 1] == b'\\' {
            bs += 1;
            k -= 1;
        }
        if bs % 2 == 0 {
            return Some(abs);
        }
        start = abs + needle.len();
    }
    None
}

/// Parser inline-spans i et avsnitt: inline-kode (`` `...` ``), inline-matte (`$...$`, `\(...\)`),
/// fet skrift (`**...**`) og vanlig tekst.
pub fn parse_inline_spans(s: &str) -> Vec<InlineSpan> {
    let mut spans = Vec::new();
    let bytes = s.as_bytes();
    let len = s.len();
    let mut i = 0usize;
    let mut buf = String::new();

    let flush = |b: &mut String, out: &mut Vec<InlineSpan>| {
        if !b.is_empty() {
            out.push(InlineSpan::Text(std::mem::take(b)));
        }
    };

    while i < len {
        let rest = &s[i..];
        let escaped = i > 0 && bytes[i - 1] == b'\\';

        // 1. Inline code (`...`)
        if !escaped && rest.starts_with('`') {
            if let Some(end_rel) = rest[1..].find('`') {
                let inner = &rest[1..1 + end_rel];
                if !inner.contains('\n') {
                    flush(&mut buf, &mut spans);
                    spans.push(InlineSpan::InlineCode(inner.to_string()));
                    i += 2 + end_rel;
                    continue;
                }
            }
        }

        // 2. Inline math: \( ... \)
        if !escaped && rest.starts_with(r"\(") {
            let inner_start = i + 2;
            if let Some(end_rel) = find_unescaped_substr(&s[inner_start..], r"\)") {
                let raw_latex = s[inner_start..inner_start + end_rel].trim().to_string();
                if !raw_latex.is_empty() {
                    flush(&mut buf, &mut spans);
                    spans.push(InlineSpan::InlineMath { raw_latex });
                    i = inner_start + end_rel + 2;
                    continue;
                }
            }
        }

        // 3. Inline math: $ ... $ (beskyttet mot valuta som "$50 og $100")
        if !escaped && rest.starts_with('$') && !rest.starts_with("$$") {
            if let Some((inner, end_pos)) = try_match_inline_dollar(s, i) {
                flush(&mut buf, &mut spans);
                spans.push(InlineSpan::InlineMath {
                    raw_latex: inner.trim().to_string(),
                });
                i = end_pos;
                continue;
            }
        }

        // 4. Escapet dollar `\$` -> vis bokstavelig `$`
        if rest.starts_with(r"\$") {
            buf.push('$');
            i += 2;
            continue;
        }

        // 5. Fet tekst (**...**) så lenge den ikke inneholder matte/kode
        if !escaped && rest.starts_with("**") && !rest.starts_with("***") {
            if let Some(end_rel) = rest[2..].find("**") {
                let inner = &rest[2..2 + end_rel];
                if !inner.is_empty()
                    && !inner.contains('\n')
                    && !inner.contains('$')
                    && !inner.contains(r"\(")
                    && !inner.contains('`')
                {
                    flush(&mut buf, &mut spans);
                    spans.push(InlineSpan::Bold(inner.to_string()));
                    i += 4 + end_rel;
                    continue;
                }
            }
        }

        let ch = rest.chars().next().unwrap();
        buf.push(ch);
        i += ch.len_utf8();
    }

    flush(&mut buf, &mut spans);
    spans
}

fn try_match_inline_dollar(s: &str, open_idx: usize) -> Option<(&str, usize)> {
    let after_open = &s[open_idx + 1..];
    let first_ch = after_open.chars().next()?;
    // Åpnende '$' kan ikke følges direkte av mellomrom/linjeskift eller nytt '$'
    if first_ch.is_whitespace() || first_ch == '$' {
        return None;
    }

    let bytes = s.as_bytes();
    let mut scan = open_idx + 1;
    while scan < s.len() {
        let ch = s[scan..].chars().next()?;
        if ch == '\n' && s[scan..].starts_with("\n\n") {
            return None;
        }
        if ch == '\\' {
            // Hopp over escapet tegn (f.eks. \$)
            scan += 1;
            if let Some(next_ch) = s[scan..].chars().next() {
                scan += next_ch.len_utf8();
            }
            continue;
        }
        if ch == '$' {
            // Lukkende '$' kan ikke komme rett etter mellomrom
            let prev_byte = bytes[scan - 1];
            if prev_byte.is_ascii_whitespace() {
                return None;
            }
            // Lukkende '$' kan ikke følges rett av et tall (f.eks. "$50 til $100")
            if let Some(after_close_ch) = s[scan + 1..].chars().next() {
                if after_close_ch.is_ascii_digit() {
                    return None;
                }
            }
            let inner = &s[open_idx + 1..scan];
            if inner.trim().is_empty() {
                return None;
            }
            return Some((inner, scan + 1));
        }
        scan += ch.len_utf8();
    }
    None
}

// ============================================================================
// 3. REKURSIV LATEX-MATEMATIKK AST & PARSER
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccentKind {
    Hat,
    Bar,
    Overline,
    Underline,
    VecArrow,
    Tilde,
    Dot,
    DDot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathStyle {
    Normal,
    Upright,
    Bold,
    Blackboard,
    Calligraphic,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MathNode {
    Row(Vec<MathNode>),
    Var(String),
    Number(String),
    Op { text: String, pad_x: f32 },
    Text(String),
    Space(f32),
    Frac {
        num: Box<MathNode>,
        den: Box<MathNode>,
        draw_bar: bool,
    },
    Sqrt {
        index: Option<Box<MathNode>>,
        radicand: Box<MathNode>,
    },
    Scripts {
        base: Box<MathNode>,
        sub: Option<Box<MathNode>>,
        sup: Option<Box<MathNode>>,
        limits_above_below: bool,
    },
    BigOp {
        symbol: String,
        prefer_limits: bool,
    },
    Delim {
        left: String,
        right: String,
        body: Box<MathNode>,
    },
    Accent {
        kind: AccentKind,
        body: Box<MathNode>,
    },
    Matrix {
        left_delim: String,
        right_delim: String,
        rows: Vec<Vec<MathNode>>,
        align_right_left: bool,
    },
    Styled {
        style: MathStyle,
        body: Box<MathNode>,
    },
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Cmd(String),
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Caret,
    Underscore,
    Amp,
    Newline, // \\
    Char(char),
}

fn tokenize_latex(src: &str) -> Vec<Tok> {
    let mut toks = Vec::new();
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len();
    let mut i = 0;

    while i < n {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '{' => {
                toks.push(Tok::LBrace);
                i += 1;
            }
            '}' => {
                toks.push(Tok::RBrace);
                i += 1;
            }
            '[' => {
                toks.push(Tok::LBracket);
                i += 1;
            }
            ']' => {
                toks.push(Tok::RBracket);
                i += 1;
            }
            '^' => {
                toks.push(Tok::Caret);
                i += 1;
            }
            '_' => {
                toks.push(Tok::Underscore);
                i += 1;
            }
            '&' => {
                toks.push(Tok::Amp);
                i += 1;
            }
            '\\' => {
                i += 1;
                if i >= n {
                    break;
                }
                let next = chars[i];
                if next == '\\' {
                    toks.push(Tok::Newline);
                    i += 1;
                    // Hopp over valgfritt linjeskift-mellomrom som \\[4pt]
                    if i < n && chars[i] == '[' {
                        while i < n && chars[i] != ']' {
                            i += 1;
                        }
                        if i < n {
                            i += 1;
                        }
                    }
                } else if next.is_ascii_alphabetic() {
                    let start = i;
                    while i < n && chars[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    // Inkluder evt. stjerne i kommando (f.eks. \operatorname*)
                    if i < n && chars[i] == '*' {
                        i += 1;
                    }
                    let name: String = chars[start..i].iter().collect();
                    toks.push(Tok::Cmd(name));
                } else {
                    // Enkelt-tegn-kommando som \, \; \: \! \{ \} \| \  (mellomrom)
                    toks.push(Tok::Cmd(next.to_string()));
                    i += 1;
                }
            }
            _ => {
                toks.push(Tok::Char(c));
                i += 1;
            }
        }
    }

    toks
}

struct LatexParser {
    toks: Vec<Tok>,
    pos: usize,
    raw: String,
}

impl LatexParser {
    fn new(src: &str) -> Self {
        Self {
            toks: tokenize_latex(src),
            pos: 0,
            raw: src.to_string(),
        }
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn parse_top(&mut self) -> MathNode {
        let mut rows: Vec<Vec<MathNode>> = vec![vec![]];
        let mut cur_cell: Vec<MathNode> = Vec::new();
        let mut has_amp = false;
        let mut has_nl = false;

        while self.pos < self.toks.len() {
            match self.peek() {
                Some(Tok::Amp) => {
                    self.next();
                    has_amp = true;
                    rows.last_mut().unwrap().push(wrap_row(std::mem::take(&mut cur_cell)));
                }
                Some(Tok::Newline) => {
                    self.next();
                    has_nl = true;
                    rows.last_mut().unwrap().push(wrap_row(std::mem::take(&mut cur_cell)));
                    rows.push(Vec::new());
                }
                _ => {
                    if let Some(node) = self.parse_scripted_atom() {
                        cur_cell.push(node);
                    } else {
                        self.next();
                    }
                }
            }
        }

        if has_nl || has_amp {
            if !cur_cell.is_empty() || !rows.last().unwrap().is_empty() {
                rows.last_mut().unwrap().push(wrap_row(cur_cell));
            }
            rows.retain(|r| !r.is_empty());
            if rows.len() == 1 && rows[0].len() == 1 {
                return rows.into_iter().next().unwrap().into_iter().next().unwrap();
            }
            MathNode::Matrix {
                left_delim: String::new(),
                right_delim: String::new(),
                rows,
                align_right_left: has_amp,
            }
        } else {
            wrap_row(cur_cell)
        }
    }

    fn parse_until(&mut self, stop_at_rbrace: bool, stop_at_right_cmd: bool, stop_env: Option<&str>) -> MathNode {
        let mut items = Vec::new();
        while let Some(tok) = self.peek().cloned() {
            if stop_at_rbrace && tok == Tok::RBrace {
                self.next();
                break;
            }
            if stop_at_right_cmd && tok == Tok::Cmd("right".to_string()) {
                break;
            }
            if let Some(env) = stop_env {
                if tok == Tok::Cmd("end".to_string()) && self.peek_end_env_matches(env) {
                    break;
                }
            }
            if matches!(tok, Tok::Amp | Tok::Newline) && stop_env.is_some() {
                break;
            }
            if let Some(node) = self.parse_scripted_atom() {
                items.push(node);
            } else {
                self.next();
            }
        }
        wrap_row(items)
    }

    fn peek_end_env_matches(&self, target: &str) -> bool {
        if self.pos + 2 >= self.toks.len() {
            return false;
        }
        if self.toks[self.pos] != Tok::Cmd("end".to_string()) {
            return false;
        }
        if self.toks[self.pos + 1] != Tok::LBrace {
            return false;
        }
        let mut name = String::new();
        let mut k = self.pos + 2;
        while k < self.toks.len() {
            match &self.toks[k] {
                Tok::RBrace => return name == target,
                Tok::Char(c) => name.push(*c),
                _ => return false,
            }
            k += 1;
        }
        false
    }

    fn parse_group_as_plain_string(&mut self) -> String {
        if self.peek() == Some(&Tok::LBrace) {
            self.next();
            let mut out = String::new();
            let mut depth = 1usize;
            while let Some(tok) = self.next() {
                match tok {
                    Tok::LBrace => depth += 1,
                    Tok::RBrace => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    Tok::Char(c) => out.push(c),
                    Tok::Cmd(cmd) => {
                        if let Some(sym) = lookup_latex_symbol(&cmd) {
                            out.push_str(sym);
                        } else if cmd == " " || cmd == "," || cmd == ";" {
                            out.push(' ');
                        } else {
                            out.push_str(&cmd);
                        }
                    }
                    Tok::LBracket => out.push('['),
                    Tok::RBracket => out.push(']'),
                    Tok::Amp => out.push('&'),
                    _ => {}
                }
            }
            out
        } else if let Some(Tok::Char(c)) = self.next() {
            c.to_string()
        } else {
            String::new()
        }
    }

    /// Leser et argument: enten `{ ... }` eller ett enkelt atom (f.eks. `\frac 1 x` -> `1` og `x`).
    fn parse_arg(&mut self) -> MathNode {
        match self.peek() {
            Some(Tok::LBrace) => {
                self.next();
                self.parse_until(true, false, None)
            }
            Some(_) => self.parse_single_atom().unwrap_or_else(|| MathNode::Row(vec![])),
            None => MathNode::Row(vec![]),
        }
    }

    fn parse_optional_bracket_arg(&mut self) -> Option<MathNode> {
        if self.peek() != Some(&Tok::LBracket) {
            return None;
        }
        self.next();
        let mut items = Vec::new();
        while let Some(tok) = self.peek().cloned() {
            if tok == Tok::RBracket {
                self.next();
                break;
            }
            if let Some(node) = self.parse_scripted_atom() {
                items.push(node);
            } else {
                self.next();
            }
        }
        Some(wrap_row(items))
    }

    fn parse_delim_token(&mut self) -> String {
        match self.next() {
            Some(Tok::Char('.')) => String::new(), // \left. eller \right. (usynlig delimiter)
            Some(Tok::Char(c)) => c.to_string(),
            Some(Tok::LBracket) => "[".to_string(),
            Some(Tok::RBracket) => "]".to_string(),
            Some(Tok::Cmd(cmd)) => match cmd.as_str() {
                "{" | "lbrace" => "{".to_string(),
                "}" | "rbrace" => "}".to_string(),
                "|" | "Vert" | "lVert" | "rVert" => "‖".to_string(),
                "vert" | "lvert" | "rvert" => "|".to_string(),
                "langle" => "⟨".to_string(),
                "rangle" => "⟩".to_string(),
                "lfloor" => "⌊".to_string(),
                "rfloor" => "⌋".to_string(),
                "lceil" => "⌈".to_string(),
                "rceil" => "⌉".to_string(),
                _ => lookup_latex_symbol(&cmd).unwrap_or("").to_string(),
            },
            _ => String::new(),
        }
    }

    fn parse_scripted_atom(&mut self) -> Option<MathNode> {
        let base = self.parse_single_atom()?;
        let mut sub: Option<MathNode> = None;
        let mut sup: Option<MathNode> = None;
        let mut explicit_limits: Option<bool> = None;

        // Sjekk eventuelle \limits / \nolimits, ^, _, og ' (primtegn)
        loop {
            match self.peek() {
                Some(Tok::Cmd(c)) if c == "limits" => {
                    self.next();
                    explicit_limits = Some(true);
                }
                Some(Tok::Cmd(c)) if c == "nolimits" => {
                    self.next();
                    explicit_limits = Some(false);
                }
                Some(Tok::Underscore) => {
                    self.next();
                    sub = Some(self.parse_arg());
                }
                Some(Tok::Caret) => {
                    self.next();
                    sup = Some(self.parse_arg());
                }
                Some(Tok::Char('\'')) => {
                    let mut primes = String::new();
                    while self.peek() == Some(&Tok::Char('\'')) {
                        self.next();
                        primes.push('′');
                    }
                    let prime_node = MathNode::Op {
                        text: primes,
                        pad_x: 0.02,
                    };
                    sup = Some(match sup {
                        Some(existing) => MathNode::Row(vec![existing, prime_node]),
                        None => prime_node,
                    });
                }
                _ => break,
            }
        }

        if sub.is_some() || sup.is_some() {
            let default_limits = match &base {
                MathNode::BigOp { prefer_limits, .. } => *prefer_limits,
                MathNode::Text(t) => matches!(
                    t.as_str(),
                    "lim" | "limsup" | "liminf" | "sup" | "inf" | "max" | "min" | "arg max" | "arg min"
                ),
                _ => false,
            };
            Some(MathNode::Scripts {
                base: Box::new(base),
                sub: sub.map(Box::new),
                sup: sup.map(Box::new),
                limits_above_below: explicit_limits.unwrap_or(default_limits),
            })
        } else {
            Some(base)
        }
    }

    fn parse_single_atom(&mut self) -> Option<MathNode> {
        let tok = self.next()?;
        match tok {
            Tok::LBrace => Some(self.parse_until(true, false, None)),
            Tok::RBrace => None,
            Tok::LBracket => Some(MathNode::Op {
                text: "[".to_string(),
                pad_x: 0.04,
            }),
            Tok::RBracket => Some(MathNode::Op {
                text: "]".to_string(),
                pad_x: 0.04,
            }),
            Tok::Amp | Tok::Newline => None,
            Tok::Caret | Tok::Underscore => {
                // Frittstående ^ eller _ (f.eks. i starten av et uttrykk): fest til tom base
                let arg = self.parse_arg();
                if tok == Tok::Caret {
                    Some(MathNode::Scripts {
                        base: Box::new(MathNode::Space(0.0)),
                        sub: None,
                        sup: Some(Box::new(arg)),
                        limits_above_below: false,
                    })
                } else {
                    Some(MathNode::Scripts {
                        base: Box::new(MathNode::Space(0.0)),
                        sub: Some(Box::new(arg)),
                        sup: None,
                        limits_above_below: false,
                    })
                }
            }
            Tok::Char(c) => {
                // Samle sammenhengende sifre til ett tall-node (f.eks. `123.45`)
                if c.is_ascii_digit() {
                    let mut num = String::new();
                    num.push(c);
                    while let Some(Tok::Char(nc)) = self.peek() {
                        if nc.is_ascii_digit()
                            || (*nc == '.'
                                && matches!(
                                    self.toks.get(self.pos + 1),
                                    Some(Tok::Char(d)) if d.is_ascii_digit()
                                ))
                        {
                            num.push(*nc);
                            self.next();
                        } else {
                            break;
                        }
                    }
                    return Some(MathNode::Number(num));
                }

                if c.is_ascii_alphabetic() {
                    return Some(MathNode::Var(c.to_string()));
                }

                // Matematiske operatorer og relasjoner med behagelig luft
                let (sym, pad) = match c {
                    '-' => ("−".to_string(), 0.24),
                    '+' => ("+".to_string(), 0.24),
                    '=' => ("=".to_string(), 0.30),
                    '<' => ("<".to_string(), 0.28),
                    '>' => (">".to_string(), 0.28),
                    ',' => (",".to_string(), 0.08),
                    ';' => (";".to_string(), 0.12),
                    ':' => (":".to_string(), 0.16),
                    '|' => ("|".to_string(), 0.06),
                    '(' | ')' => (c.to_string(), 0.04),
                    '*' => ("∗".to_string(), 0.18),
                    '/' => ("/".to_string(), 0.10),
                    '!' => ("!".to_string(), 0.04),
                    _ => (c.to_string(), 0.05),
                };
                Some(MathNode::Op {
                    text: sym,
                    pad_x: pad,
                })
            }
            Tok::Cmd(cmd) => self.parse_command(&cmd),
        }
    }

    fn parse_command(&mut self, cmd: &str) -> Option<MathNode> {
        match cmd {
            // Brøker
            "frac" | "dfrac" | "tfrac" | "cfrac" => {
                let num = self.parse_arg();
                let den = self.parse_arg();
                Some(MathNode::Frac {
                    num: Box::new(num),
                    den: Box::new(den),
                    draw_bar: true,
                })
            }
            // Binomialkoeffisient \binom{n}{k}
            "binom" | "dbinom" | "tbinom" | "choose" => {
                let num = self.parse_arg();
                let den = self.parse_arg();
                Some(MathNode::Delim {
                    left: "(".to_string(),
                    right: ")".to_string(),
                    body: Box::new(MathNode::Frac {
                        num: Box::new(num),
                        den: Box::new(den),
                        draw_bar: false,
                    }),
                })
            }
            // Kvadratrot / n-te rot
            "sqrt" => {
                let idx = self.parse_optional_bracket_arg();
                let rad = self.parse_arg();
                Some(MathNode::Sqrt {
                    index: idx.map(Box::new),
                    radicand: Box::new(rad),
                })
            }
            // Strekkbare parenteser \left( ... \right)
            "left" => {
                let left = self.parse_delim_token();
                let body = self.parse_until(false, true, None);
                let right = if self.peek() == Some(&Tok::Cmd("right".to_string())) {
                    self.next();
                    self.parse_delim_token()
                } else {
                    String::new()
                };
                Some(MathNode::Delim {
                    left,
                    right,
                    body: Box::new(body),
                })
            }
            "right" => None,
            // Størrelseskommandoer for parenteser (\big, \Big, \bigg, \Bigg) -> les neste delimiter
            "big" | "Big" | "bigg" | "Bigg" | "bigl" | "bigr" | "Bigl" | "Bigr" | "biggl"
            | "biggr" | "Biggl" | "Biggr" => {
                let d = self.parse_delim_token();
                if d.is_empty() {
                    None
                } else {
                    Some(MathNode::Op {
                        text: d,
                        pad_x: 0.06,
                    })
                }
            }
            // Store operatorer (integraler, summer, produkter)
            "int" => Some(MathNode::BigOp {
                symbol: "∫".to_string(),
                prefer_limits: false,
            }),
            "iint" => Some(MathNode::BigOp {
                symbol: "∬".to_string(),
                prefer_limits: false,
            }),
            "iiint" => Some(MathNode::BigOp {
                symbol: "∭".to_string(),
                prefer_limits: false,
            }),
            "oint" => Some(MathNode::BigOp {
                symbol: "∮".to_string(),
                prefer_limits: false,
            }),
            "sum" => Some(MathNode::BigOp {
                symbol: "∑".to_string(),
                prefer_limits: true,
            }),
            "prod" => Some(MathNode::BigOp {
                symbol: "∏".to_string(),
                prefer_limits: true,
            }),
            "coprod" => Some(MathNode::BigOp {
                symbol: "∐".to_string(),
                prefer_limits: true,
            }),
            "bigcup" => Some(MathNode::BigOp {
                symbol: "⋃".to_string(),
                prefer_limits: true,
            }),
            "bigcap" => Some(MathNode::BigOp {
                symbol: "⋂".to_string(),
                prefer_limits: true,
            }),
            "bigoplus" => Some(MathNode::BigOp {
                symbol: "⨁".to_string(),
                prefer_limits: true,
            }),
            "bigotimes" => Some(MathNode::BigOp {
                symbol: "⨂".to_string(),
                prefer_limits: true,
            }),
            // Aksenter og dekorasjoner
            "hat" | "widehat" => Some(MathNode::Accent {
                kind: AccentKind::Hat,
                body: Box::new(self.parse_arg()),
            }),
            "bar" => Some(MathNode::Accent {
                kind: AccentKind::Bar,
                body: Box::new(self.parse_arg()),
            }),
            "overline" => Some(MathNode::Accent {
                kind: AccentKind::Overline,
                body: Box::new(self.parse_arg()),
            }),
            "underline" => Some(MathNode::Accent {
                kind: AccentKind::Underline,
                body: Box::new(self.parse_arg()),
            }),
            "vec" | "overrightarrow" => Some(MathNode::Accent {
                kind: AccentKind::VecArrow,
                body: Box::new(self.parse_arg()),
            }),
            "tilde" | "widetilde" => Some(MathNode::Accent {
                kind: AccentKind::Tilde,
                body: Box::new(self.parse_arg()),
            }),
            "dot" => Some(MathNode::Accent {
                kind: AccentKind::Dot,
                body: Box::new(self.parse_arg()),
            }),
            "ddot" => Some(MathNode::Accent {
                kind: AccentKind::DDot,
                body: Box::new(self.parse_arg()),
            }),
            // Overset / Underset
            "overset" | "stackrel" => {
                let top = self.parse_arg();
                let base = self.parse_arg();
                Some(MathNode::Scripts {
                    base: Box::new(base),
                    sub: None,
                    sup: Some(Box::new(top)),
                    limits_above_below: true,
                })
            }
            "underset" => {
                let bot = self.parse_arg();
                let base = self.parse_arg();
                Some(MathNode::Scripts {
                    base: Box::new(base),
                    sub: Some(Box::new(bot)),
                    sup: None,
                    limits_above_below: true,
                })
            }
            // Tekst og stilkommandoer
            "text" | "textrm" | "mbox" | "operatorname" | "operatorname*" => {
                let txt = self.parse_group_as_plain_string();
                Some(MathNode::Text(txt))
            }
            "mathrm" | "rm" => Some(MathNode::Styled {
                style: MathStyle::Upright,
                body: Box::new(self.parse_arg()),
            }),
            "mathbf" | "boldsymbol" | "bm" | "bf" => Some(MathNode::Styled {
                style: MathStyle::Bold,
                body: Box::new(self.parse_arg()),
            }),
            "mathbb" => Some(MathNode::Styled {
                style: MathStyle::Blackboard,
                body: Box::new(self.parse_arg()),
            }),
            "mathcal" | "mathscr" => Some(MathNode::Styled {
                style: MathStyle::Calligraphic,
                body: Box::new(self.parse_arg()),
            }),
            "mathit" | "it" => Some(MathNode::Styled {
                style: MathStyle::Normal,
                body: Box::new(self.parse_arg()),
            }),
            // Luft/avstand
            "," => Some(MathNode::Space(0.22)),
            ":" | ">" => Some(MathNode::Space(0.28)),
            ";" => Some(MathNode::Space(0.34)),
            " " => Some(MathNode::Space(0.32)),
            "!" => Some(MathNode::Space(-0.10)),
            "quad" => Some(MathNode::Space(0.90)),
            "qquad" => Some(MathNode::Space(1.60)),
            // Stil-hints som vi trygt ignorerer
            "displaystyle" | "textstyle" | "scriptstyle" | "scriptscriptstyle" | "nonumber"
            | "notag" | "label" => {
                if cmd == "label" {
                    let _ = self.parse_group_as_plain_string();
                }
                None
            }
            // Miljøer (\begin{pmatrix}, \begin{cases}, \begin{align*}, …)
            "begin" => self.parse_environment(),
            "end" => {
                let _ = self.parse_group_as_plain_string();
                None
            }
            // Kjente oppreiste mattefunksjoner (ln, sin, cos, lim, …)
            "ln" | "log" | "exp" | "sin" | "cos" | "tan" | "cot" | "sec" | "csc" | "arcsin"
            | "arccos" | "arctan" | "sinh" | "cosh" | "tanh" | "coth" | "lim" | "limsup"
            | "liminf" | "sup" | "inf" | "max" | "min" | "arg" | "deg" | "det" | "dim" | "gcd"
            | "hom" | "ker" | "lg" | "Pr" | "mod" | "bmod" => {
                Some(MathNode::Text(cmd.to_string()))
            }
            "pmod" => {
                let arg = self.parse_arg();
                Some(MathNode::Row(vec![
                    MathNode::Space(0.45),
                    MathNode::Delim {
                        left: "(".to_string(),
                        right: ")".to_string(),
                        body: Box::new(MathNode::Row(vec![
                            MathNode::Text("mod".to_string()),
                            MathNode::Space(0.25),
                            arg,
                        ])),
                    },
                ]))
            }
            // Alle øvrige LaTeX-symboler
            _ => {
                if let Some(sym) = lookup_latex_symbol(cmd) {
                    let pad = symbol_padding(cmd);
                    Some(MathNode::Op {
                        text: sym.to_string(),
                        pad_x: pad,
                    })
                } else {
                    // Fallback: vis ukjent kommando som ren tekst uten '\'
                    Some(MathNode::Text(cmd.to_string()))
                }
            }
        }
    }

    fn parse_environment(&mut self) -> Option<MathNode> {
        let env = self.parse_group_as_plain_string();
        // Hopp over evt. kolonne-spesifikasjon for \begin{array}{cc}
        if env == "array" && self.peek() == Some(&Tok::LBrace) {
            let _ = self.parse_group_as_plain_string();
        }

        let (left_delim, right_delim, align_rl) = match env.as_str() {
            "pmatrix" => ("(".to_string(), ")".to_string(), false),
            "bmatrix" => ("[".to_string(), "]".to_string(), false),
            "Bmatrix" => ("{".to_string(), "}".to_string(), false),
            "vmatrix" => ("|".to_string(), "|".to_string(), false),
            "Vmatrix" => ("‖".to_string(), "‖".to_string(), false),
            "cases" | "dcases" => ("{".to_string(), String::new(), false),
            "align" | "align*" | "aligned" | "eqnarray" | "eqnarray*" => {
                (String::new(), String::new(), true)
            }
            _ => (String::new(), String::new(), false),
        };

        let mut rows: Vec<Vec<MathNode>> = vec![Vec::new()];
        while self.pos < self.toks.len() {
            if self.peek_end_env_matches(&env) {
                // Konsumer \end{env}
                self.next();
                let _ = self.parse_group_as_plain_string();
                break;
            }
            let cell = self.parse_until(false, false, Some(&env));
            rows.last_mut().unwrap().push(cell);
            match self.peek() {
                Some(Tok::Amp) => {
                    self.next();
                }
                Some(Tok::Newline) => {
                    self.next();
                    rows.push(Vec::new());
                }
                _ => {}
            }
        }

        // Fjern tom siste rad hvis det var avsluttende `\\`
        if rows.len() > 1
            && rows
                .last()
                .map(|r| r.iter().all(is_empty_node))
                .unwrap_or(false)
        {
            rows.pop();
        }

        if rows.len() == 1 && rows[0].len() == 1 && left_delim.is_empty() && right_delim.is_empty() {
            return Some(rows.into_iter().next().unwrap().into_iter().next().unwrap());
        }

        let _ = &self.raw;
        Some(MathNode::Matrix {
            left_delim,
            right_delim,
            rows,
            align_right_left: align_rl,
        })
    }
}

fn is_empty_node(n: &MathNode) -> bool {
    matches!(n, MathNode::Row(v) if v.is_empty())
}

fn wrap_row(mut items: Vec<MathNode>) -> MathNode {
    if items.len() == 1 {
        items.pop().unwrap()
    } else {
        MathNode::Row(items)
    }
}

pub fn parse_latex_math(src: &str) -> MathNode {
    let mut parser = LatexParser::new(src);
    parser.parse_top()
}

fn to_math_italic_char(c: char) -> char {
    match c {
        'A'..='Z' => char::from_u32(0x1D434 + (c as u32 - 'A' as u32)).unwrap_or(c),
        'h' => '\u{210E}', // Planck constant h (standard Unicode math italic h!)
        'a'..='z' => char::from_u32(0x1D44E + (c as u32 - 'a' as u32)).unwrap_or(c),
        other => other,
    }
}

fn to_math_bold_char(c: char) -> char {
    match c {
        'A'..='Z' => char::from_u32(0x1D400 + (c as u32 - 'A' as u32)).unwrap_or(c),
        'a'..='z' => char::from_u32(0x1D41A + (c as u32 - 'a' as u32)).unwrap_or(c),
        '0'..='9' => char::from_u32(0x1D7CE + (c as u32 - '0' as u32)).unwrap_or(c),
        other => other,
    }
}

fn to_math_calligraphic_char(c: char) -> char {
    match c {
        'B' => '\u{212C}',
        'E' => '\u{2130}',
        'F' => '\u{2131}',
        'H' => '\u{210B}',
        'I' => '\u{2110}',
        'L' => '\u{2112}',
        'M' => '\u{2133}',
        'R' => '\u{211B}',
        'A'..='Z' => char::from_u32(0x1D49C + (c as u32 - 'A' as u32)).unwrap_or(c),
        other => other,
    }
}

fn to_blackboard_bold(c: char) -> char {
    match c {
        'C' => 'ℂ',
        'H' => 'ℍ',
        'N' => 'ℕ',
        'P' => 'ℙ',
        'Q' => 'ℚ',
        'R' => 'ℝ',
        'Z' => 'ℤ',
        'E' => '𝔼',
        'F' => '𝔽',
        'K' => '𝕂',
        '1' => '𝟙',
        other => other,
    }
}

fn symbol_padding(cmd: &str) -> f32 {
    match cmd {
        "le" | "leq" | "ge" | "geq" | "ne" | "neq" | "approx" | "equiv" | "sim" | "simeq"
        | "cong" | "propto" | "ll" | "gg" | "subset" | "supset" | "subseteq" | "supseteq"
        | "in" | "notin" | "ni" | "to" | "rightarrow" | "leftarrow" | "leftrightarrow"
        | "Rightarrow" | "Leftarrow" | "Leftrightarrow" | "implies" | "iff" | "mapsto"
        | "longmapsto" | "longrightarrow" | "longleftarrow" | "Longleftrightarrow" | "models"
        | "vdash" | "perp" | "parallel" => 0.30,
        "pm" | "mp" | "times" | "div" | "cdot" | "ast" | "star" | "circ" | "bullet" | "cup"
        | "cap" | "setminus" | "oplus" | "otimes" | "land" | "lor" | "wedge" | "vee" => 0.24,
        "{" | "}" | "|" | "vert" | "Vert" | "lvert" | "rvert" | "lVert" | "rVert" | "langle"
        | "rangle" | "lfloor" | "rfloor" | "lceil" | "rceil" | "prime" | "degree" => 0.04,
        _ => 0.05,
    }
}

pub fn lookup_latex_symbol(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        // Greske små bokstaver
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "epsilon" => "ϵ",
        "varepsilon" => "ε",
        "zeta" => "ζ",
        "eta" => "η",
        "theta" => "θ",
        "vartheta" => "ϑ",
        "iota" => "ι",
        "kappa" => "κ",
        "lambda" => "λ",
        "mu" => "μ",
        "nu" => "ν",
        "xi" => "ξ",
        "omicron" => "ο",
        "pi" => "π",
        "varpi" => "ϖ",
        "rho" => "ρ",
        "varrho" => "ϱ",
        "sigma" => "σ",
        "varsigma" => "ς",
        "tau" => "τ",
        "upsilon" => "υ",
        "phi" => "ϕ",
        "varphi" => "φ",
        "chi" => "χ",
        "psi" => "ψ",
        "omega" => "ω",
        // Greske store bokstaver
        "Gamma" => "Γ",
        "Delta" => "Δ",
        "Theta" => "Θ",
        "Lambda" => "Λ",
        "Xi" => "Ξ",
        "Pi" => "Π",
        "Sigma" => "Σ",
        "Upsilon" => "Υ",
        "Phi" => "Φ",
        "Psi" => "Ψ",
        "Omega" => "Ω",
        // Relasjoner og binære operatorer
        "pm" => "±",
        "mp" => "∓",
        "times" => "×",
        "div" => "÷",
        "cdot" => "·",
        "cdots" => "⋯",
        "ldots" | "dots" => "…",
        "vdots" => "⋮",
        "ddots" => "⋱",
        "ast" => "∗",
        "star" => "⋆",
        "circ" => "∘",
        "bullet" => "•",
        "oplus" => "⊕",
        "otimes" => "⊗",
        "le" | "leq" | "leqslant" => "≤",
        "ge" | "geq" | "geqslant" => "≥",
        "ne" | "neq" => "≠",
        "approx" => "≈",
        "equiv" => "≡",
        "sim" => "∼",
        "simeq" => "≃",
        "cong" => "≅",
        "propto" => "∝",
        "ll" => "≪",
        "gg" => "≫",
        "subset" => "⊂",
        "supset" => "⊃",
        "subseteq" => "⊆",
        "supseteq" => "⊇",
        "in" => "∈",
        "notin" => "∉",
        "ni" => "∋",
        "cup" => "∪",
        "cap" => "∩",
        "setminus" => "∖",
        "emptyset" | "varnothing" => "∅",
        "forall" => "∀",
        "exists" => "∃",
        "nexists" => "∄",
        "neg" | "lnot" => "¬",
        "land" | "wedge" => "∧",
        "lor" | "vee" => "∨",
        "to" | "rightarrow" => "→",
        "longrightarrow" => "⟶",
        "leftarrow" | "gets" => "←",
        "longleftarrow" => "⟵",
        "leftrightarrow" => "↔",
        "Rightarrow" | "implies" => "⇒",
        "Leftarrow" => "⇐",
        "Leftrightarrow" | "iff" => "⇔",
        "Longleftrightarrow" => "⟺",
        "mapsto" => "↦",
        "longmapsto" => "⟼",
        "uparrow" => "↑",
        "downarrow" => "↓",
        // Spesialsymboler
        "infty" => "∞",
        "partial" => "∂",
        "nabla" => "∇",
        "angle" => "∠",
        "perp" => "⊥",
        "parallel" => "∥",
        "triangle" => "△",
        "square" | "Box" => "□",
        "degree" => "°",
        "prime" => "′",
        "hbar" => "ℏ",
        "ell" => "ℓ",
        "Re" => "ℜ",
        "Im" => "ℑ",
        "aleph" => "ℵ",
        "wp" => "℘",
        "therefore" => "∴",
        "because" => "∵",
        "mid" | "vert" | "lvert" | "rvert" => "|",
        "|" | "Vert" | "lVert" | "rVert" => "‖",
        "{" | "lbrace" => "{",
        "}" | "rbrace" => "}",
        "langle" => "⟨",
        "rangle" => "⟩",
        "lfloor" => "⌊",
        "rfloor" => "⌋",
        "lceil" => "⌈",
        "rceil" => "⌉",
        "%" => "%",
        "&" => "&",
        "#" => "#",
        "_" => "_",
        "$" => "$",
        _ => return None,
    })
}

// ============================================================================
// 4. FLAT UNICODE-KONVERTERING (for enkel inline-matte i flytende tekst & tester)
// ============================================================================

/// Returnerer `true` hvis AST-et trenger ekte 2D-tegning (brøk, rottegn, store operatorer,
/// komplekse grenser/hevet/senket skrift, aksenter, matriser eller strekkbare parenteser).
pub fn needs_2d_rendering(node: &MathNode) -> bool {
    match node {
        MathNode::Frac { .. }
        | MathNode::Sqrt { .. }
        | MathNode::BigOp { .. }
        | MathNode::Accent { .. }
        | MathNode::Matrix { .. } => true,
        MathNode::Delim { body, .. } => needs_2d_rendering(body),
        MathNode::Styled { body, .. } => needs_2d_rendering(body),
        MathNode::Row(items) => items.iter().any(needs_2d_rendering),
        MathNode::Scripts {
            base,
            sub,
            sup,
            limits_above_below,
        } => {
            if *limits_above_below || needs_2d_rendering(base) {
                return true;
            }
            if let Some(s) = sub {
                if !can_render_unicode_sub(s) {
                    return true;
                }
            }
            if let Some(p) = sup {
                if !can_render_unicode_sup(p) {
                    return true;
                }
            }
            // Hvis både sub og sup samtidig (f.eks. x_i^2), ser ekte 2D-tegning mye penere ut!
            sub.is_some() && sup.is_some()
        }
        MathNode::Var(_) | MathNode::Number(_) | MathNode::Op { .. } | MathNode::Text(_) | MathNode::Space(_) => {
            false
        }
    }
}

fn to_unicode_sup_char(c: char) -> Option<char> {
    Some(match c {
        '0' => '⁰',
        '1' => '¹',
        '2' => '²',
        '3' => '³',
        '4' => '⁴',
        '5' => '⁵',
        '6' => '⁶',
        '7' => '⁷',
        '8' => '⁸',
        '9' => '⁹',
        '+' => '⁺',
        '-' | '−' => '⁻',
        '=' => '⁼',
        '(' => '⁽',
        ')' => '⁾',
        'n' => 'ⁿ',
        'i' => 'ⁱ',
        '′' => '′',
        _ => return None,
    })
}

fn to_unicode_sub_char(c: char) -> Option<char> {
    Some(match c {
        '0' => '₀',
        '1' => '₁',
        '2' => '₂',
        '3' => '₃',
        '4' => '₄',
        '5' => '₅',
        '6' => '₆',
        '7' => '₇',
        '8' => '₈',
        '9' => '₉',
        '+' => '₊',
        '-' | '−' => '₋',
        '=' => '₌',
        '(' => '₍',
        ')' => '₎',
        'a' => 'ₐ',
        'e' => 'ₑ',
        'i' => 'ᵢ',
        'j' => 'ⱼ',
        'k' => 'ₖ',
        'm' => 'ₘ',
        'n' => 'ₙ',
        'o' => 'ₒ',
        'p' => 'ₚ',
        'r' => 'ᵣ',
        's' => 'ₛ',
        't' => 'ₜ',
        'u' => 'ᵤ',
        'v' => 'ᵥ',
        'x' => 'ₓ',
        _ => return None,
    })
}

fn can_render_unicode_sup(node: &MathNode) -> bool {
    if needs_2d_rendering(node) {
        return false;
    }
    let flat = math_node_to_unicode(node);
    !flat.is_empty() && flat.chars().all(|c| c == ' ' || to_unicode_sup_char(c).is_some())
}

fn can_render_unicode_sub(node: &MathNode) -> bool {
    if needs_2d_rendering(node) {
        return false;
    }
    let flat = math_node_to_unicode(node);
    !flat.is_empty() && flat.chars().all(|c| c == ' ' || to_unicode_sub_char(c).is_some())
}

/// Konverterer et parsed `MathNode` til pen Unicode-tekst (brukes for enkel inline-matte,
/// tilgjengelighet og enhetstester).
pub fn math_node_to_unicode(node: &MathNode) -> String {
    match node {
        MathNode::Row(items) => {
            let mut out = String::new();
            for (idx, it) in items.iter().enumerate() {
                let s = math_node_to_unicode(it);
                // Legg til et lite mellomrom etter oppreist funksjon før variabel/tall (f.eks. `sin x`)
                if idx > 0 {
                    if let MathNode::Text(_) = &items[idx - 1] {
                        if matches!(it, MathNode::Var(_) | MathNode::Number(_)) {
                            out.push(' ');
                        }
                    }
                }
                out.push_str(&s);
            }
            out
        }
        MathNode::Var(v) | MathNode::Number(v) | MathNode::Text(v) => v.clone(),
        MathNode::Op { text, pad_x } => {
            if *pad_x >= 0.22 {
                format!(" {} ", text)
            } else if text == "," || text == ";" {
                format!("{} ", text)
            } else {
                text.clone()
            }
        }
        MathNode::Space(w) => {
            if *w >= 0.15 {
                " ".to_string()
            } else {
                String::new()
            }
        }
        MathNode::BigOp { symbol, .. } => format!("{} ", symbol),
        MathNode::Frac { num, den, draw_bar } => {
            let n = math_node_to_unicode(num);
            let d = math_node_to_unicode(den);
            if *draw_bar {
                format!("({})/({})", n.trim(), d.trim())
            } else {
                format!("C({}, {})", n.trim(), d.trim())
            }
        }
        MathNode::Sqrt { index, radicand } => {
            let r = math_node_to_unicode(radicand);
            if let Some(ix) = index {
                let is: String = math_node_to_unicode(ix)
                    .chars()
                    .map(|c| to_unicode_sup_char(c).unwrap_or(c))
                    .collect();
                format!("{}√({})", is, r.trim())
            } else {
                format!("√({})", r.trim())
            }
        }
        MathNode::Scripts { base, sub, sup, .. } => {
            let mut out = math_node_to_unicode(base);
            if let Some(s) = sub {
                let st = math_node_to_unicode(s);
                if st.chars().all(|c| c == ' ' || to_unicode_sub_char(c).is_some()) {
                    for c in st.chars() {
                        if c != ' ' {
                            out.push(to_unicode_sub_char(c).unwrap_or(c));
                        }
                    }
                } else {
                    out.push_str(&format!("_({})", st.trim()));
                }
            }
            if let Some(p) = sup {
                let pt = math_node_to_unicode(p);
                if pt.chars().all(|c| c == ' ' || to_unicode_sup_char(c).is_some()) {
                    for c in pt.chars() {
                        if c != ' ' {
                            out.push(to_unicode_sup_char(c).unwrap_or(c));
                        }
                    }
                } else {
                    out.push_str(&format!("^({})", pt.trim()));
                }
            }
            out
        }
        MathNode::Delim { left, right, body } => {
            format!("{}{}{}", left, math_node_to_unicode(body).trim(), right)
        }
        MathNode::Accent { kind, body } => {
            let b = math_node_to_unicode(body);
            let comb = match kind {
                AccentKind::Hat => "\u{0302}",
                AccentKind::Bar | AccentKind::Overline => "\u{0304}",
                AccentKind::Underline => "\u{0332}",
                AccentKind::VecArrow => "\u{20D7}",
                AccentKind::Tilde => "\u{0303}",
                AccentKind::Dot => "\u{0307}",
                AccentKind::DDot => "\u{0308}",
            };
            format!("{}{}", b, comb)
        }
        MathNode::Styled { style, body } => {
            let inner = math_node_to_unicode(body);
            if *style == MathStyle::Blackboard {
                inner.chars().map(to_blackboard_bold).collect()
            } else {
                inner
            }
        }
        MathNode::Matrix {
            left_delim,
            right_delim,
            rows,
            ..
        } => {
            let body: Vec<String> = rows
                .iter()
                .map(|r| {
                    r.iter()
                        .map(math_node_to_unicode)
                        .collect::<Vec<_>>()
                        .join("  ")
                })
                .collect();
            format!("{}{}{}", left_delim, body.join(" ; "), right_delim)
        }
    }
}

pub fn latex_to_unicode(src: &str) -> String {
    let raw = math_node_to_unicode(&parse_latex_math(src));
    // Rydd opp doble mellomrom
    let mut out = String::with_capacity(raw.len());
    let mut prev_sp = false;
    for c in raw.trim().chars() {
        if c == ' ' {
            if !prev_sp {
                out.push(' ');
            }
            prev_sp = true;
        } else {
            out.push(c);
            prev_sp = false;
        }
    }
    out
}

// ============================================================================
// 5. EKTE 2D BASELINE-BASERT MÅLING & VEKTOR-TEGNING I EGUI::PAINTER
// ============================================================================

struct Measured {
    width: f32,
    ascent: f32,
    descent: f32,
    kind: LaidOut,
}

impl Measured {
    fn height(&self) -> f32 {
        self.ascent + self.descent
    }
}

enum LaidOut {
    Empty,
    Galley {
        galley: Arc<egui::Galley>,
        x_off: f32,
        y_off: f32, // offset fra baseline til toppen av galley
        bold_double: bool,
    },
    Row(Vec<(f32, Measured)>),
    Frac {
        num: Box<Measured>,
        num_x: f32,
        num_baseline_y: f32,
        den: Box<Measured>,
        den_x: f32,
        den_baseline_y: f32,
        bar_y: f32,
        bar_x0: f32,
        bar_x1: f32,
        draw_bar: bool,
    },
    Sqrt {
        index: Option<(Box<Measured>, f32, f32)>,
        radicand: Box<Measured>,
        rad_x: f32,
        rad_y_top: f32,
        rad_y_bot: f32,
        hook_x: f32,
        valley_x: f32,
        overbar_x0: f32,
        overbar_x1: f32,
        stroke_w: f32,
    },
    Scripts {
        base: Box<Measured>,
        base_x: f32,
        sub: Option<(Box<Measured>, f32, f32)>, // (node, x, baseline_y_rel)
        sup: Option<(Box<Measured>, f32, f32)>,
    },
    Delim {
        left: String,
        right: String,
        left_w: f32,
        right_w: f32,
        body: Box<Measured>,
        body_x: f32,
        top_y: f32,
        bot_y: f32,
        font_size: f32,
        use_vector: bool,
        left_galley: Option<Arc<egui::Galley>>,
        right_galley: Option<Arc<egui::Galley>>,
    },
    Accent {
        kind: AccentKind,
        body: Box<Measured>,
        body_x: f32,
        accent_y: f32,
        font_size: f32,
    },
    Matrix {
        left_delim: String,
        right_delim: String,
        left_w: f32,
        right_w: f32,
        cells: Vec<(f32, f32, Measured)>, // (x, baseline_y_rel, measured)
        top_y: f32,
        bot_y: f32,
        font_size: f32,
    },
}

fn measure_galley(
    painter: &egui::Painter,
    text: String,
    family: FontFamily,
    size: f32,
    color: Color32,
) -> Arc<egui::Galley> {
    painter.layout_no_wrap(text, FontId::new(size, family), color)
}

fn measure_node(
    painter: &egui::Painter,
    node: &MathNode,
    font_size: f32,
    display_mode: bool,
    style: MathStyle,
    color: Color32,
) -> Measured {
    // Cambria Math baseline-forhold er nøyaktig 0.75 (asc=15, desc=5 ved 19px),
    // og matte-aksen (midten av +, =, brøkstrek) ligger 0.28 * font_size over grunnlinjen.
    let axis = font_size * 0.28;
    let base_ratio = 0.75f32;

    match node {
        MathNode::Space(em) => Measured {
            width: (*em * font_size).max(-font_size * 0.15),
            ascent: font_size * 0.5,
            descent: font_size * 0.1,
            kind: LaidOut::Empty,
        },

        MathNode::Var(v) => {
            let styled_text: String = match style {
                MathStyle::Upright => v.clone(),
                MathStyle::Bold => v.chars().map(to_math_bold_char).collect(),
                MathStyle::Blackboard => v.chars().map(to_blackboard_bold).collect(),
                MathStyle::Calligraphic => v.chars().map(to_math_calligraphic_char).collect(),
                MathStyle::Normal => v.chars().map(to_math_italic_char).collect(),
            };
            let fam = if styled_text == *v && style == MathStyle::Normal {
                math_italic_font_family()
            } else {
                math_font_family()
            };
            let g = measure_galley(painter, styled_text, fam, font_size, color);
            let h = g.size().y;
            let w = g.size().x + font_size * 0.03;
            let ascent = h * base_ratio;
            let descent = h - ascent;
            Measured {
                width: w,
                ascent,
                descent,
                kind: LaidOut::Galley {
                    galley: g,
                    x_off: 0.0,
                    y_off: -ascent,
                    bold_double: false,
                },
            }
        }

        MathNode::Number(num) => {
            let txt = if style == MathStyle::Bold {
                num.chars().map(to_math_bold_char).collect()
            } else {
                num.clone()
            };
            let g = measure_galley(painter, txt, math_font_family(), font_size, color);
            let h = g.size().y;
            let ascent = h * base_ratio;
            let descent = h - ascent;
            Measured {
                width: g.size().x,
                ascent,
                descent,
                kind: LaidOut::Galley {
                    galley: g,
                    x_off: 0.0,
                    y_off: -ascent,
                    bold_double: false,
                },
            }
        }

        MathNode::Text(txt) => {
            let g = measure_galley(painter, txt.clone(), math_font_family(), font_size, color);
            let h = g.size().y;
            let ascent = h * base_ratio;
            let descent = h - ascent;
            Measured {
                width: g.size().x,
                ascent,
                descent,
                kind: LaidOut::Galley {
                    galley: g,
                    x_off: 0.0,
                    y_off: -ascent,
                    bold_double: style == MathStyle::Bold,
                },
            }
        }

        MathNode::Op { text, pad_x } => {
            let g = measure_galley(painter, text.clone(), math_font_family(), font_size, color);
            let h = g.size().y;
            let pad = *pad_x * font_size;
            let ascent = h * base_ratio;
            let descent = h - ascent;
            // Komma/semikolon har luft kun på høyre side
            let (pad_l, pad_r) = if text == "," || text == ";" {
                (0.0, pad * 1.5)
            } else if text == "(" || text == "[" || text == "{" || text == "⟨" {
                (pad, 0.0)
            } else if text == ")" || text == "]" || text == "}" || text == "⟩" || text == "!" {
                (0.0, pad)
            } else {
                (pad, pad)
            };
            Measured {
                width: g.size().x + pad_l + pad_r,
                ascent,
                descent,
                kind: LaidOut::Galley {
                    galley: g,
                    x_off: pad_l,
                    y_off: -ascent,
                    bold_double: false,
                },
            }
        }

        MathNode::BigOp { symbol, .. } => {
            let is_integral = matches!(symbol.as_str(), "∫" | "∬" | "∭" | "∮");
            let op_scale = if display_mode {
                if is_integral { 1.75 } else { 1.62 }
            } else {
                1.28
            };
            let op_size = font_size * op_scale;
            let g = measure_galley(painter, symbol.clone(), math_font_family(), op_size, color);
            let h = g.size().y;
            let w = g.size().x;
            // Sentrer integral/sum/produkt nøyaktig på matte-aksen med målte Cambria Math-forhold!
            let center_frac = if is_integral { 0.45 } else { 0.52 };
            let y_off = -axis - h * center_frac;
            let top_headroom = if is_integral { font_size * 0.16 } else { 0.0 };
            let ascent = (-y_off + top_headroom).max(font_size * 0.78);
            let descent = (h + y_off).max(font_size * 0.25);
            let pad_l = font_size * 0.08;
            let pad_r = font_size * 0.18;
            Measured {
                width: w + pad_l + pad_r,
                ascent,
                descent,
                kind: LaidOut::Galley {
                    galley: g,
                    x_off: pad_l,
                    y_off,
                    bold_double: false,
                },
            }
        }

        MathNode::Row(items) => {
            if items.is_empty() {
                return Measured {
                    width: 0.0,
                    ascent: font_size * 0.7,
                    descent: font_size * 0.2,
                    kind: LaidOut::Empty,
                };
            }
            let mut x = 0.0f32;
            let mut max_asc = font_size * 0.65;
            let mut max_desc = font_size * 0.20;
            let mut laid = Vec::with_capacity(items.len());

            for (idx, it) in items.iter().enumerate() {
                // Legg til subtilt oppreist funksjons-mellomrom (f.eks. `ln |x|`, `sin x`)
                if idx > 0 {
                    if let MathNode::Text(prev_t) = &items[idx - 1] {
                        let is_fn = !prev_t.is_empty()
                            && prev_t.chars().all(|c| c.is_ascii_alphabetic());
                        if is_fn
                            && matches!(
                                it,
                                MathNode::Var(_)
                                    | MathNode::Number(_)
                                    | MathNode::Op { .. }
                                    | MathNode::Frac { .. }
                                    | MathNode::Sqrt { .. }
                                    | MathNode::Scripts { .. }
                            )
                        {
                            x += font_size * 0.14;
                        }
                    }
                    // Unngå unødvendig dobbel luft hvis minus er unær (f.eks. starten på uttrykk eller etter `=`, `(`, `+`)
                }
                let mut m = measure_node(painter, it, font_size, display_mode, style, color);
                // Sjekk unær minus (f.eks. `-x` eller `(-b)`): reduser venstre-padding!
                if let MathNode::Op { text, .. } = it {
                    if text == "−" {
                        let is_unary = idx == 0
                            || matches!(
                                &items[idx - 1],
                                MathNode::Op { text: pt, .. }
                                    if matches!(pt.as_str(), "=" | "+" | "−" | "(" | "[" | "{" | "," | "<" | ">" | "≤" | "≥" | "±" | "→")
                            )
                            || matches!(&items[idx - 1], MathNode::Space(_));
                        if is_unary {
                            let trim = font_size * 0.18;
                            m.width = (m.width - trim * 1.4).max(font_size * 0.45);
                            if let LaidOut::Galley { ref mut x_off, .. } = m.kind {
                                *x_off = (*x_off - trim).max(0.0);
                            }
                        }
                    }
                }
                max_asc = max_asc.max(m.ascent);
                max_desc = max_desc.max(m.descent);
                let cur_x = x;
                x += m.width;
                laid.push((cur_x, m));
            }

            Measured {
                width: x.max(0.0),
                ascent: max_asc,
                descent: max_desc,
                kind: LaidOut::Row(laid),
            }
        }

        MathNode::Frac { num, den, draw_bar } => {
            let child_scale = if display_mode { 0.86 } else { 0.74 };
            let child_size = (font_size * child_scale).max(10.5);
            let m_num = measure_node(painter, num, child_size, false, style, color);
            let m_den = measure_node(painter, den, child_size, false, style, color);

            let bar_pad = font_size * 0.16;
            let side_margin = font_size * 0.10;
            let content_w = m_num.width.max(m_den.width);
            let bar_w = content_w + bar_pad * 2.0;
            let total_w = bar_w + side_margin * 2.0;

            let gap_above = font_size * if *draw_bar { 0.15 } else { 0.10 };
            let gap_below = font_size * if *draw_bar { 0.16 } else { 0.10 };

            let bar_y = -axis; // relativt til baseline
            let num_baseline_y = bar_y - gap_above - m_num.descent;
            let den_baseline_y = bar_y + gap_below + m_den.ascent;

            let ascent = -(num_baseline_y - m_num.ascent);
            let descent = den_baseline_y + m_den.descent;

            let num_x = side_margin + (bar_w - m_num.width) * 0.5;
            let den_x = side_margin + (bar_w - m_den.width) * 0.5;

            Measured {
                width: total_w,
                ascent: ascent.max(font_size * 0.75),
                descent: descent.max(font_size * 0.25),
                kind: LaidOut::Frac {
                    num: Box::new(m_num),
                    num_x,
                    num_baseline_y,
                    den: Box::new(m_den),
                    den_x,
                    den_baseline_y,
                    bar_y,
                    bar_x0: side_margin,
                    bar_x1: side_margin + bar_w,
                    draw_bar: *draw_bar,
                },
            }
        }

        MathNode::Sqrt { index, radicand } => {
            let m_rad = measure_node(painter, radicand, font_size, display_mode, style, color);
            let stroke_w = (font_size * 0.068).clamp(1.0, 2.0);
            let top_pad = font_size * 0.14;
            let right_pad = font_size * 0.10;
            let left_pad = font_size * 0.08;

            let radical_w = (font_size * 0.62).max(9.0);
            let rad_y_top = -m_rad.ascent - top_pad;
            let rad_y_bot = m_rad.descent + font_size * 0.05;

            let mut idx_shift = 0.0f32;
            let mut idx_laid = None;
            let mut extra_asc = 0.0f32;
            if let Some(ix) = index {
                let ix_size = (font_size * 0.58).max(9.5);
                let m_ix = measure_node(painter, ix, ix_size, false, style, color);
                idx_shift = (m_ix.width - radical_w * 0.35).max(0.0);
                let ix_y = rad_y_top + (rad_y_bot - rad_y_top) * 0.42 - m_ix.descent;
                extra_asc = (-ix_y + m_ix.ascent).max(0.0);
                idx_laid = Some((Box::new(m_ix), left_pad, ix_y));
            }

            let hook_x = left_pad + idx_shift;
            let valley_x = hook_x + radical_w * 0.42;
            let overbar_x0 = hook_x + radical_w;
            let rad_x = overbar_x0 + font_size * 0.08;
            let overbar_x1 = rad_x + m_rad.width + right_pad * 0.6;
            let total_w = overbar_x1 + right_pad;

            let ascent = (-rad_y_top + stroke_w).max(extra_asc);
            let descent = rad_y_bot;

            Measured {
                width: total_w,
                ascent,
                descent,
                kind: LaidOut::Sqrt {
                    index: idx_laid,
                    radicand: Box::new(m_rad),
                    rad_x,
                    rad_y_top,
                    rad_y_bot,
                    hook_x,
                    valley_x,
                    overbar_x0,
                    overbar_x1,
                    stroke_w,
                },
            }
        }

        MathNode::Scripts {
            base,
            sub,
            sup,
            limits_above_below,
        } => {
            let m_base = measure_node(painter, base, font_size, display_mode, style, color);
            let script_size = (font_size * 0.68).max(10.0);
            let m_sub = sub
                .as_ref()
                .map(|s| measure_node(painter, s, script_size, false, style, color));
            let m_sup = sup
                .as_ref()
                .map(|p| measure_node(painter, p, script_size, false, style, color));

            if *limits_above_below && display_mode {
                let mut total_w = m_base.width;
                if let Some(ref s) = m_sub {
                    total_w = total_w.max(s.width);
                }
                if let Some(ref p) = m_sup {
                    total_w = total_w.max(p.width);
                }
                total_w += font_size * 0.14;
                let base_x = (total_w - m_base.width) * 0.5;
                let gap = font_size * 0.10;

                let mut ascent = m_base.ascent;
                let mut descent = m_base.descent;

                let sup_placed = m_sup.map(|p| {
                    let px = (total_w - p.width) * 0.5;
                    let py = -m_base.ascent - gap - p.descent;
                    ascent = ascent.max(-py + p.ascent);
                    (Box::new(p), px, py)
                });
                let sub_placed = m_sub.map(|s| {
                    let sx = (total_w - s.width) * 0.5;
                    let sy = m_base.descent + gap + s.ascent;
                    descent = descent.max(sy + s.descent);
                    (Box::new(s), sx, sy)
                });

                Measured {
                    width: total_w,
                    ascent,
                    descent,
                    kind: LaidOut::Scripts {
                        base: Box::new(m_base),
                        base_x,
                        sub: sub_placed,
                        sup: sup_placed,
                    },
                }
            } else {
                // Side-plasserte hevet/senket skrift (f.eks. x², e^{-x²}, ∫_0^∞, a_{i,j})
                let is_big = matches!(**base, MathNode::BigOp { .. });
                let script_x = m_base.width - if is_big { font_size * 0.06 } else { 0.0 };

                let mut ascent = m_base.ascent;
                let mut descent = m_base.descent;
                let mut script_max_w = 0.0f32;

                let sup_placed = m_sup.map(|p| {
                    let py = if is_big {
                        -m_base.ascent + p.ascent * 0.55
                    } else {
                        -(m_base.ascent * 0.52).max(font_size * 0.38) - p.descent * 0.35
                    };
                    ascent = ascent.max(-py + p.ascent);
                    script_max_w = script_max_w.max(p.width);
                    (Box::new(p), script_x + font_size * 0.04, py)
                });

                let sub_placed = m_sub.map(|s| {
                    let sy = if is_big {
                        m_base.descent - s.descent * 0.35 + font_size * 0.05
                    } else {
                        font_size * 0.28 + s.ascent * 0.35
                    };
                    descent = descent.max(sy + s.descent);
                    script_max_w = script_max_w.max(s.width);
                    (Box::new(s), script_x, sy)
                });

                // Unngå kollisjon mellom samtidig sup og sub
                let total_w = script_x + script_max_w + font_size * 0.08;
                Measured {
                    width: total_w,
                    ascent,
                    descent,
                    kind: LaidOut::Scripts {
                        base: Box::new(m_base),
                        base_x: 0.0,
                        sub: sub_placed,
                        sup: sup_placed,
                    },
                }
            }
        }

        MathNode::Delim { left, right, body } => {
            let m_body = measure_node(painter, body, font_size, display_mode, style, color);
            let h = m_body.height();
            let use_vector = h > font_size * 1.45;
            let top_y = -m_body.ascent - if use_vector { font_size * 0.08 } else { 0.0 };
            let bot_y = m_body.descent + if use_vector { font_size * 0.08 } else { 0.0 };

            let (left_w, left_galley) = if left.is_empty() {
                (0.0, None)
            } else if use_vector {
                (vector_delim_width(left, font_size), None)
            } else {
                let g = measure_galley(painter, left.clone(), math_font_family(), font_size, color);
                (g.size().x + font_size * 0.06, Some(g))
            };

            let (right_w, right_galley) = if right.is_empty() {
                (0.0, None)
            } else if use_vector {
                (vector_delim_width(right, font_size), None)
            } else {
                let g = measure_galley(painter, right.clone(), math_font_family(), font_size, color);
                (g.size().x + font_size * 0.06, Some(g))
            };

            let pad = font_size * 0.05;
            let body_x = left_w + if left_w > 0.0 { pad } else { 0.0 };
            let total_w = body_x + m_body.width + if right_w > 0.0 { pad + right_w } else { 0.0 };

            Measured {
                width: total_w,
                ascent: (-top_y).max(m_body.ascent),
                descent: bot_y.max(m_body.descent),
                kind: LaidOut::Delim {
                    left: left.clone(),
                    right: right.clone(),
                    left_w,
                    right_w,
                    body: Box::new(m_body),
                    body_x,
                    top_y,
                    bot_y,
                    font_size,
                    use_vector,
                    left_galley,
                    right_galley,
                },
            }
        }

        MathNode::Accent { kind, body } => {
            let m_body = measure_node(painter, body, font_size, display_mode, style, color);
            let accent_h = font_size * 0.24;
            let (ascent, descent, accent_y) = match kind {
                AccentKind::Underline => (
                    m_body.ascent,
                    m_body.descent + accent_h,
                    m_body.descent + font_size * 0.09,
                ),
                _ => (
                    m_body.ascent + accent_h,
                    m_body.descent,
                    -m_body.ascent - font_size * 0.08,
                ),
            };
            Measured {
                width: m_body.width,
                ascent,
                descent,
                kind: LaidOut::Accent {
                    kind: *kind,
                    body: Box::new(m_body),
                    body_x: 0.0,
                    accent_y,
                    font_size,
                },
            }
        }

        MathNode::Styled { style: st, body } => {
            measure_node(painter, body, font_size, display_mode, *st, color)
        }

        MathNode::Matrix {
            left_delim,
            right_delim,
            rows,
            align_right_left,
        } => {
            if rows.is_empty() {
                return Measured {
                    width: 0.0,
                    ascent: font_size * 0.7,
                    descent: font_size * 0.2,
                    kind: LaidOut::Empty,
                };
            }
            let num_cols = rows.iter().map(|r| r.len()).max().unwrap_or(0);
            let mut measured_rows: Vec<Vec<Measured>> = Vec::with_capacity(rows.len());
            let mut col_widths = vec![0.0f32; num_cols];
            let mut row_asc = vec![font_size * 0.65; rows.len()];
            let mut row_desc = vec![font_size * 0.25; rows.len()];

            let cell_display = *align_right_left && display_mode;
            for (ri, r) in rows.iter().enumerate() {
                let mut mr = Vec::with_capacity(r.len());
                for (ci, cell) in r.iter().enumerate() {
                    let m = measure_node(painter, cell, font_size, cell_display, style, color);
                    col_widths[ci] = col_widths[ci].max(m.width);
                    row_asc[ri] = row_asc[ri].max(m.ascent);
                    row_desc[ri] = row_desc[ri].max(m.descent);
                    mr.push(m);
                }
                measured_rows.push(mr);
            }

            let col_gap = if *align_right_left {
                font_size * 0.22
            } else {
                font_size * 0.85
            };
            let row_gap = font_size * 0.38;

            let left_w = if left_delim.is_empty() {
                0.0
            } else {
                vector_delim_width(left_delim, font_size) + font_size * 0.14
            };
            let right_w = if right_delim.is_empty() {
                0.0
            } else {
                vector_delim_width(right_delim, font_size) + font_size * 0.14
            };

            let content_w: f32 = col_widths.iter().sum::<f32>()
                + col_gap * num_cols.saturating_sub(1) as f32;
            let total_h: f32 = (0..rows.len())
                .map(|ri| row_asc[ri] + row_desc[ri])
                .sum::<f32>()
                + row_gap * rows.len().saturating_sub(1) as f32;

            // Sentrer matrisen vertikalt rundt matte-aksen
            let top_y = -axis - total_h * 0.5;
            let bot_y = top_y + total_h;

            let mut cells_out = Vec::new();
            let mut cur_y = top_y;
            for (ri, mr) in measured_rows.into_iter().enumerate() {
                let row_baseline = cur_y + row_asc[ri];
                let mut cur_x = left_w;
                for (ci, m) in mr.into_iter().enumerate() {
                    let cw = col_widths[ci];
                    let cell_x = if *align_right_left {
                        if ci % 2 == 0 {
                            cur_x + (cw - m.width) // høyrejuster venstreside av `=`
                        } else {
                            cur_x // venstrejuster høyreside av `=`
                        }
                    } else if left_delim == "{" && right_delim.is_empty() {
                        cur_x // venstrejuster i `cases`
                    } else {
                        cur_x + (cw - m.width) * 0.5 // sentrer i matriser
                    };
                    cells_out.push((cell_x, row_baseline, m));
                    cur_x += cw + col_gap;
                }
                cur_y += row_asc[ri] + row_desc[ri] + row_gap;
            }

            Measured {
                width: left_w + content_w + right_w,
                ascent: (-top_y + font_size * 0.08).max(font_size * 0.75),
                descent: (bot_y + font_size * 0.08).max(font_size * 0.25),
                kind: LaidOut::Matrix {
                    left_delim: left_delim.clone(),
                    right_delim: right_delim.clone(),
                    left_w,
                    right_w,
                    cells: cells_out,
                    top_y: top_y - font_size * 0.06,
                    bot_y: bot_y + font_size * 0.06,
                    font_size,
                },
            }
        }
    }
}

fn vector_delim_width(d: &str, font_size: f32) -> f32 {
    match d {
        "|" => (font_size * 0.28).max(5.0),
        "‖" => (font_size * 0.44).max(7.5),
        "{" | "}" => (font_size * 0.56).max(9.0),
        _ => (font_size * 0.46).max(7.5),
    }
}

fn paint_vector_delim(
    painter: &egui::Painter,
    delim: &str,
    x: f32,
    w: f32,
    y_top: f32,
    y_bot: f32,
    color: Color32,
    font_size: f32,
) {
    let stroke_w = (font_size * 0.072).clamp(1.15, 2.1);
    let stroke = Stroke::new(stroke_w, color);
    let mid_y = (y_top + y_bot) * 0.5;
    let h = (y_bot - y_top).max(1.0);

    match delim {
        "(" => {
            let steps = 14;
            let mut pts = Vec::with_capacity(steps + 1);
            let x_outer = x + w * 0.80;
            let curve_dx = w * 0.58;
            for i in 0..=steps {
                let t = i as f32 / steps as f32;
                let y = y_top + t * h;
                let s = 2.0 * t - 1.0; // -1 .. 1
                let px = x_outer - curve_dx * (1.0 - s * s).sqrt().max(0.0);
                pts.push(Pos2::new(px, y));
            }
            painter.add(egui::Shape::line(pts, stroke));
        }
        ")" => {
            let steps = 14;
            let mut pts = Vec::with_capacity(steps + 1);
            let x_outer = x + w * 0.20;
            let curve_dx = w * 0.58;
            for i in 0..=steps {
                let t = i as f32 / steps as f32;
                let y = y_top + t * h;
                let s = 2.0 * t - 1.0;
                let px = x_outer + curve_dx * (1.0 - s * s).sqrt().max(0.0);
                pts.push(Pos2::new(px, y));
            }
            painter.add(egui::Shape::line(pts, stroke));
        }
        "[" => {
            let x_l = x + w * 0.28;
            let x_r = x + w * 0.85;
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(x_r, y_top),
                    Pos2::new(x_l, y_top),
                    Pos2::new(x_l, y_bot),
                    Pos2::new(x_r, y_bot),
                ],
                stroke,
            ));
        }
        "]" => {
            let x_l = x + w * 0.15;
            let x_r = x + w * 0.72;
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(x_l, y_top),
                    Pos2::new(x_r, y_top),
                    Pos2::new(x_r, y_bot),
                    Pos2::new(x_l, y_bot),
                ],
                stroke,
            ));
        }
        "|" => {
            let cx = x + w * 0.5;
            painter.line_segment([Pos2::new(cx, y_top), Pos2::new(cx, y_bot)], stroke);
        }
        "‖" => {
            let x1 = x + w * 0.34;
            let x2 = x + w * 0.66;
            painter.line_segment([Pos2::new(x1, y_top), Pos2::new(x1, y_bot)], stroke);
            painter.line_segment([Pos2::new(x2, y_top), Pos2::new(x2, y_bot)], stroke);
        }
        "{" => {
            let x_tip = x + w * 0.16;
            let x_mid = x + w * 0.52;
            let x_end = x + w * 0.86;
            let r = (h * 0.12).min(6.0);
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(x_end, y_top),
                    Pos2::new(x_mid, y_top + r * 0.5),
                    Pos2::new(x_mid, mid_y - r),
                    Pos2::new(x_tip, mid_y),
                    Pos2::new(x_mid, mid_y + r),
                    Pos2::new(x_mid, y_bot - r * 0.5),
                    Pos2::new(x_end, y_bot),
                ],
                stroke,
            ));
        }
        "}" => {
            let x_end = x + w * 0.14;
            let x_mid = x + w * 0.48;
            let x_tip = x + w * 0.84;
            let r = (h * 0.12).min(6.0);
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(x_end, y_top),
                    Pos2::new(x_mid, y_top + r * 0.5),
                    Pos2::new(x_mid, mid_y - r),
                    Pos2::new(x_tip, mid_y),
                    Pos2::new(x_mid, mid_y + r),
                    Pos2::new(x_mid, y_bot - r * 0.5),
                    Pos2::new(x_end, y_bot),
                ],
                stroke,
            ));
        }
        "⟨" => {
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(x + w * 0.82, y_top),
                    Pos2::new(x + w * 0.22, mid_y),
                    Pos2::new(x + w * 0.82, y_bot),
                ],
                stroke,
            ));
        }
        "⟩" => {
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(x + w * 0.18, y_top),
                    Pos2::new(x + w * 0.78, mid_y),
                    Pos2::new(x + w * 0.18, y_bot),
                ],
                stroke,
            ));
        }
        "⌊" => {
            let xl = x + w * 0.30;
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(xl, y_top),
                    Pos2::new(xl, y_bot),
                    Pos2::new(x + w * 0.85, y_bot),
                ],
                stroke,
            ));
        }
        "⌋" => {
            let xr = x + w * 0.70;
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(xr, y_top),
                    Pos2::new(xr, y_bot),
                    Pos2::new(x + w * 0.15, y_bot),
                ],
                stroke,
            ));
        }
        "⌈" => {
            let xl = x + w * 0.30;
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(x + w * 0.85, y_top),
                    Pos2::new(xl, y_top),
                    Pos2::new(xl, y_bot),
                ],
                stroke,
            ));
        }
        "⌉" => {
            let xr = x + w * 0.70;
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(x + w * 0.15, y_top),
                    Pos2::new(xr, y_top),
                    Pos2::new(xr, y_bot),
                ],
                stroke,
            ));
        }
        _ => {}
    }
}

fn paint_measured(painter: &egui::Painter, m: &Measured, x: f32, baseline_y: f32, color: Color32) {
    match &m.kind {
        LaidOut::Empty => {}
        LaidOut::Galley {
            galley,
            x_off,
            y_off,
            bold_double,
        } => {
            let pos = Pos2::new(x + *x_off, baseline_y + *y_off);
            painter.galley(pos, galley.clone(), color);
            if *bold_double {
                painter.galley(Pos2::new(pos.x + 0.6, pos.y), galley.clone(), color);
            }
        }
        LaidOut::Row(children) => {
            for (cx, child) in children {
                paint_measured(painter, child, x + *cx, baseline_y, color);
            }
        }
        LaidOut::Frac {
            num,
            num_x,
            num_baseline_y,
            den,
            den_x,
            den_baseline_y,
            bar_y,
            bar_x0,
            bar_x1,
            draw_bar,
        } => {
            paint_measured(painter, num, x + *num_x, baseline_y + *num_baseline_y, color);
            paint_measured(painter, den, x + *den_x, baseline_y + *den_baseline_y, color);
            if *draw_bar {
                let y = baseline_y + *bar_y;
                painter.line_segment(
                    [Pos2::new(x + *bar_x0, y), Pos2::new(x + *bar_x1, y)],
                    Stroke::new(1.25_f32, color),
                );
            }
        }
        LaidOut::Sqrt {
            index,
            radicand,
            rad_x,
            rad_y_top,
            rad_y_bot,
            hook_x,
            valley_x,
            overbar_x0,
            overbar_x1,
            stroke_w,
        } => {
            if let Some((ix, ix_x, ix_y)) = index {
                paint_measured(painter, ix, x + *ix_x, baseline_y + *ix_y, color);
            }
            paint_measured(painter, radicand, x + *rad_x, baseline_y, color);

            let y_top = baseline_y + *rad_y_top;
            let y_bot = baseline_y + *rad_y_bot;
            let y_mid = y_top + (y_bot - y_top) * 0.56;
            let x_hook = x + *hook_x;
            let x_val = x + *valley_x;
            let x_bar0 = x + *overbar_x0;
            let x_bar1 = x + *overbar_x1;

            let stroke = Stroke::new(*stroke_w, color);
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(x_hook, y_mid + 2.0),
                    Pos2::new(x_hook + (x_val - x_hook) * 0.35, y_mid),
                    Pos2::new(x_val, y_bot),
                    Pos2::new(x_bar0, y_top),
                    Pos2::new(x_bar1, y_top),
                ],
                stroke,
            ));
        }
        LaidOut::Scripts {
            base,
            base_x,
            sub,
            sup,
        } => {
            paint_measured(painter, base, x + *base_x, baseline_y, color);
            if let Some((s, sx, sy)) = sub {
                paint_measured(painter, s, x + *sx, baseline_y + *sy, color);
            }
            if let Some((p, px, py)) = sup {
                paint_measured(painter, p, x + *px, baseline_y + *py, color);
            }
        }
        LaidOut::Delim {
            left,
            right,
            left_w,
            right_w,
            body,
            body_x,
            top_y,
            bot_y,
            font_size,
            use_vector,
            left_galley,
            right_galley,
        } => {
            if *use_vector {
                if !left.is_empty() {
                    paint_vector_delim(
                        painter,
                        left,
                        x,
                        *left_w,
                        baseline_y + *top_y,
                        baseline_y + *bot_y,
                        color,
                        *font_size,
                    );
                }
                if !right.is_empty() {
                    paint_vector_delim(
                        painter,
                        right,
                        x + m.width - *right_w,
                        *right_w,
                        baseline_y + *top_y,
                        baseline_y + *bot_y,
                        color,
                        *font_size,
                    );
                }
            } else {
                if let Some(g) = left_galley {
                    let y = baseline_y - g.size().y * 0.75;
                    painter.galley(Pos2::new(x, y), g.clone(), color);
                }
                if let Some(g) = right_galley {
                    let y = baseline_y - g.size().y * 0.75;
                    painter.galley(Pos2::new(x + m.width - g.size().x, y), g.clone(), color);
                }
            }
            paint_measured(painter, body, x + *body_x, baseline_y, color);
        }
        LaidOut::Accent {
            kind,
            body,
            body_x,
            accent_y,
            font_size,
        } => {
            paint_measured(painter, body, x + *body_x, baseline_y, color);
            let bx0 = x + *body_x;
            let bx1 = bx0 + body.width;
            let cx = (bx0 + bx1) * 0.5;
            let ay = baseline_y + *accent_y;
            let sw = (*font_size * 0.068).clamp(1.0, 1.8);
            let stroke = Stroke::new(sw, color);

            match kind {
                AccentKind::Bar | AccentKind::Overline | AccentKind::Underline => {
                    painter.line_segment([Pos2::new(bx0, ay), Pos2::new(bx1, ay)], stroke);
                }
                AccentKind::Hat => {
                    let half = (body.width * 0.42).clamp(3.0, 9.0);
                    let peak = (*font_size * 0.16).max(2.5);
                    painter.add(egui::Shape::line(
                        vec![
                            Pos2::new(cx - half, ay + peak * 0.4),
                            Pos2::new(cx, ay - peak * 0.7),
                            Pos2::new(cx + half, ay + peak * 0.4),
                        ],
                        stroke,
                    ));
                }
                AccentKind::VecArrow => {
                    let x0 = bx0.min(cx - 4.0);
                    let x1 = bx1.max(cx + 4.0);
                    painter.line_segment([Pos2::new(x0, ay), Pos2::new(x1, ay)], stroke);
                    let ah = (*font_size * 0.14).max(2.5);
                    painter.add(egui::Shape::line(
                        vec![
                            Pos2::new(x1 - ah, ay - ah * 0.7),
                            Pos2::new(x1, ay),
                            Pos2::new(x1 - ah, ay + ah * 0.7),
                        ],
                        stroke,
                    ));
                }
                AccentKind::Tilde => {
                    let half = (body.width * 0.42).clamp(3.5, 9.0);
                    let amp = (*font_size * 0.08).max(1.4);
                    painter.add(egui::Shape::line(
                        vec![
                            Pos2::new(cx - half, ay + amp),
                            Pos2::new(cx - half * 0.35, ay - amp),
                            Pos2::new(cx + half * 0.35, ay + amp),
                            Pos2::new(cx + half, ay - amp),
                        ],
                        stroke,
                    ));
                }
                AccentKind::Dot => {
                    painter.circle_filled(Pos2::new(cx, ay), sw * 0.95, color);
                }
                AccentKind::DDot => {
                    let d = (*font_size * 0.14).max(2.2);
                    painter.circle_filled(Pos2::new(cx - d, ay), sw * 0.9, color);
                    painter.circle_filled(Pos2::new(cx + d, ay), sw * 0.9, color);
                }
            }
        }
        LaidOut::Matrix {
            left_delim,
            right_delim,
            left_w,
            right_w,
            cells,
            top_y,
            bot_y,
            font_size,
        } => {
            if !left_delim.is_empty() {
                let dw = vector_delim_width(left_delim, *font_size);
                paint_vector_delim(
                    painter,
                    left_delim,
                    x,
                    dw,
                    baseline_y + *top_y,
                    baseline_y + *bot_y,
                    color,
                    *font_size,
                );
            }
            if !right_delim.is_empty() {
                let dw = vector_delim_width(right_delim, *font_size);
                paint_vector_delim(
                    painter,
                    right_delim,
                    x + m.width - dw,
                    dw,
                    baseline_y + *top_y,
                    baseline_y + *bot_y,
                    color,
                    *font_size,
                );
            }
            let _ = (left_w, right_w);
            for (cx, cy, cell) in cells {
                paint_measured(painter, cell, x + *cx, baseline_y + *cy, color);
            }
        }
    }
}

// ============================================================================
// 6. EGUI CHAT-RENDERING (Display-kort, Inline-matte, Kodeblokker & Strømming)
// ============================================================================

/// Tegner en frittstående 2D-matteformel (`$$...$$` / `\[...\]`) i et pent, rolig
/// og lettleselig formelkort med ekte Cambria Math + vektor-brøker/integraler/røtter.
pub fn render_display_math_block(ui: &mut egui::Ui, raw_latex: &str, id_salt: usize) {
    let ast = parse_latex_math(raw_latex);
    let math_color = Color32::from_rgb(238, 246, 255);
    let font_size = 19.0f32;

    let frame = egui::Frame::none()
        .fill(Color32::from_rgba_unmultiplied(30, 38, 52, 220))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(66, 86, 114)))
        .rounding(egui::Rounding::same(6.0))
        .inner_margin(egui::Margin::symmetric(14.0, 10.0));

    frame.show(ui, |ui| {
        let measured = measure_node(ui.painter(), &ast, font_size, true, MathStyle::Normal, math_color);
        let desired = Vec2::new(measured.width + 8.0, measured.height() + 4.0);
        let avail_w = ui.available_width().max(120.0);

        let paint_fn = |ui: &mut egui::Ui, m: &Measured, sz: Vec2| {
            let (rect, resp) = ui.allocate_exact_size(sz, egui::Sense::click());
            let x0 = rect.left() + 4.0;
            let baseline_y = rect.top() + 2.0 + m.ascent;
            paint_measured(ui.painter(), m, x0, baseline_y, math_color);
            if resp.clicked() {
                ui.output_mut(|o| o.copied_text = raw_latex.to_string());
            }
            resp.on_hover_text(format!("LaTeX (klikk for å kopiere):\n{}", raw_latex));
        };

        if desired.x > avail_w {
            egui::ScrollArea::horizontal()
                .id_source(("math_disp_scroll", id_salt))
                .show(ui, |ui| {
                    paint_fn(ui, &measured, desired);
                });
        } else {
            paint_fn(ui, &measured, desired);
        }
    });
}

/// Tegner en kompakt 2D-matteformel direkte inline i en tekstlinje (f.eks. `$\frac{1}{x}$`
/// eller `$\int \frac{1}{x}\,dx = \ln|x| + C$`).
fn render_inline_2d_math(ui: &mut egui::Ui, raw_latex: &str, ast: &MathNode) {
    let math_color = Color32::from_rgb(228, 242, 255);
    let font_size = 15.5f32;
    let measured = measure_node(ui.painter(), ast, font_size, false, MathStyle::Normal, math_color);
    let desired = Vec2::new(measured.width + 4.0, measured.height() + 2.0);
    let (rect, resp) = ui.allocate_exact_size(desired, egui::Sense::click());
    let x0 = rect.left() + 2.0;
    let baseline_y = rect.top() + 1.0 + measured.ascent;
    paint_measured(ui.painter(), &measured, x0, baseline_y, math_color);
    if resp.clicked() {
        ui.output_mut(|o| o.copied_text = raw_latex.to_string());
    }
    resp.on_hover_text(format!("LaTeX (klikk for å kopiere): {}", raw_latex));
}

/// Formaterer enkel inline-matte med ekte Cambria Math kursive variabler (𝑥, 𝑦, 𝐶)
/// og oppreiste funksjonsnavn/tall (ln, sin, 1, 2) for sømløs inline-visning i LayoutJob.
fn math_node_to_styled_unicode(node: &MathNode, style: MathStyle) -> String {
    match node {
        MathNode::Row(items) => {
            let mut out = String::new();
            for (idx, it) in items.iter().enumerate() {
                let s = math_node_to_styled_unicode(it, style);
                if idx > 0 {
                    if let MathNode::Text(_) = &items[idx - 1] {
                        if matches!(it, MathNode::Var(_) | MathNode::Number(_)) {
                            out.push(' ');
                        }
                    }
                }
                out.push_str(&s);
            }
            out
        }
        MathNode::Var(v) => match style {
            MathStyle::Upright => v.clone(),
            MathStyle::Bold => v.chars().map(to_math_bold_char).collect(),
            MathStyle::Blackboard => v.chars().map(to_blackboard_bold).collect(),
            MathStyle::Calligraphic => v.chars().map(to_math_calligraphic_char).collect(),
            MathStyle::Normal => v.chars().map(to_math_italic_char).collect(),
        },
        MathNode::Number(v) => {
            if style == MathStyle::Bold {
                v.chars().map(to_math_bold_char).collect()
            } else {
                v.clone()
            }
        }
        MathNode::Styled { style: st, body } => math_node_to_styled_unicode(body, *st),
        MathNode::Scripts { base, sub, sup, .. } => {
            let mut out = math_node_to_styled_unicode(base, style);
            if let Some(s) = sub {
                let st = math_node_to_unicode(s);
                for c in st.chars() {
                    if c != ' ' {
                        out.push(to_unicode_sub_char(c).unwrap_or(c));
                    }
                }
            }
            if let Some(p) = sup {
                let pt = math_node_to_unicode(p);
                for c in pt.chars() {
                    if c != ' ' {
                        out.push(to_unicode_sup_char(c).unwrap_or(c));
                    }
                }
            }
            out
        }
        MathNode::Delim { left, right, body } => {
            format!(
                "{}{}{}",
                left,
                math_node_to_styled_unicode(body, style).trim(),
                right
            )
        }
        other => math_node_to_unicode(other),
    }
}

fn has_rich_math_or_code_markup(s: &str) -> bool {
    s.contains('$')
        || s.contains(r"\(")
        || s.contains(r"\[")
        || s.contains(r"\begin{")
        || s.contains("```")
        || s.contains("**")
        || s.contains('`')
}

/// Rendrer en hel chat-melding i egui:
/// - Når `render_math == true`: viser LaTeX-formler som ekte 2D matematiske symboler,
///   brøker, integraler, summer, røtter og matriser, samt pene kodeblokker og fet tekst.
/// - Når `render_math == false`: viser original uendret råtekst.
pub fn render_chat_message(
    ui: &mut egui::Ui,
    msg: &str,
    render_math: bool,
    streaming_suffix: Option<&str>,
    msg_id: usize,
) {
    if !render_math || !has_rich_math_or_code_markup(msg) {
        if let Some(suf) = streaming_suffix {
            ui.add(
                egui::Label::new(
                    egui::RichText::new(format!("{} {}", msg, suf)).color(Color32::WHITE),
                )
                .wrap(),
            );
        } else {
            ui.add(
                egui::Label::new(egui::RichText::new(msg).color(Color32::WHITE))
                    .wrap()
                    .selectable(true),
            );
        }
        return;
    }

    let blocks = parse_message_blocks(msg);
    if blocks.is_empty() {
        if let Some(suf) = streaming_suffix {
            ui.label(egui::RichText::new(suf).color(Color32::WHITE));
        }
        return;
    }

    let last_idx = blocks.len().saturating_sub(1);
    for (b_idx, block) in blocks.into_iter().enumerate() {
        let is_last_block = b_idx == last_idx;
        match block {
            MessageBlock::CodeBlock { lang, code } => {
                egui::Frame::none()
                    .fill(Color32::from_rgb(22, 24, 30))
                    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 62, 74)))
                    .rounding(egui::Rounding::same(5.0))
                    .inner_margin(egui::Margin::symmetric(10.0, 8.0))
                    .show(ui, |ui| {
                        if !lang.is_empty() {
                            ui.label(
                                egui::RichText::new(lang)
                                    .color(Color32::from_rgb(130, 175, 225))
                                    .small()
                                    .monospace(),
                            );
                        }
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(code)
                                    .color(Color32::from_rgb(225, 232, 240))
                                    .monospace(),
                            )
                            .wrap()
                            .selectable(streaming_suffix.is_none()),
                        );
                    });
                ui.add_space(4.0);
            }

            MessageBlock::DisplayMath { raw_latex } => {
                ui.add_space(3.0);
                render_display_math_block(ui, &raw_latex, msg_id.wrapping_mul(997) ^ b_idx);
                ui.add_space(4.0);
                if is_last_block {
                    if let Some(suf) = streaming_suffix {
                        ui.label(egui::RichText::new(suf).color(Color32::from_rgb(255, 215, 0)));
                    }
                }
            }

            MessageBlock::Paragraph(spans) => {
                // Sjekk om noen inline-matte i avsnittet trenger ekte 2D-tegning (brøk/integral/rot/sum)
                let parsed_inline: Vec<(InlineSpan, Option<MathNode>)> = spans
                    .into_iter()
                    .map(|sp| match sp {
                        InlineSpan::InlineMath { ref raw_latex } => {
                            let ast = parse_latex_math(raw_latex);
                            (sp, Some(ast))
                        }
                        other => (other, None),
                    })
                    .collect();

                let has_2d_inline = parsed_inline
                    .iter()
                    .any(|(_, ast)| ast.as_ref().map(needs_2d_rendering).unwrap_or(false));

                if !has_2d_inline {
                    // Alt kan rendres i én sømløs, 100 % merkbar LayoutJob med Cambria Math for matte!
                    let mut job = egui::text::LayoutJob::default();
                    let body_size = ui.text_style_height(&egui::TextStyle::Body).max(14.0);
                    let normal_fmt = egui::TextFormat {
                        font_id: FontId::proportional(body_size),
                        color: Color32::WHITE,
                        ..Default::default()
                    };
                    let bold_fmt = egui::TextFormat {
                        font_id: FontId::proportional(body_size),
                        color: Color32::from_rgb(255, 255, 255),
                        underline: Stroke::NONE,
                        ..Default::default()
                    };
                    let code_fmt = egui::TextFormat {
                        font_id: FontId::monospace((body_size - 0.5).max(12.5)),
                        color: Color32::from_rgb(175, 225, 255),
                        background: Color32::from_rgb(36, 40, 50),
                        ..Default::default()
                    };
                    let math_fmt = egui::TextFormat {
                        font_id: FontId::new(body_size + 1.0, math_font_family()),
                        color: Color32::from_rgb(228, 242, 255),
                        ..Default::default()
                    };

                    for (sp, ast_opt) in &parsed_inline {
                        match sp {
                            InlineSpan::Text(t) => job.append(t, 0.0, normal_fmt.clone()),
                            InlineSpan::Bold(t) => {
                                let mut bf = bold_fmt.clone();
                                bf.color = Color32::from_rgb(245, 250, 255);
                                bf.extra_letter_spacing = 0.2;
                                job.append(t, 0.0, bf);
                            }
                            InlineSpan::InlineCode(c) => {
                                job.append(&format!(" {} ", c), 0.0, code_fmt.clone());
                            }
                            InlineSpan::InlineMath { raw_latex } => {
                                let uni = ast_opt
                                    .as_ref()
                                    .map(|a| {
                                        let s = math_node_to_styled_unicode(a, MathStyle::Normal);
                                        collapse_spaces(&s)
                                    })
                                    .unwrap_or_else(|| latex_to_unicode(raw_latex));
                                job.append(&uni, 0.0, math_fmt.clone());
                            }
                        }
                    }

                    if is_last_block {
                        if let Some(suf) = streaming_suffix {
                            job.append(&format!(" {}", suf), 0.0, normal_fmt);
                        }
                    }

                    ui.add(
                        egui::Label::new(job)
                            .wrap()
                            .selectable(streaming_suffix.is_none()),
                    );
                } else {
                    // Avsnittet inneholder 2D inline-matte (f.eks. `$\frac{1}{x}$` eller `$\int ...$`):
                    // Del tekst på linjeskift og render hver linje i en tett, sentrert horizontal_wrapped!
                    render_paragraph_with_2d_inline(
                        ui,
                        &parsed_inline,
                        if is_last_block { streaming_suffix } else { None },
                    );
                }
                if !is_last_block {
                    ui.add_space(4.0);
                }
            }
        }
    }
}

fn render_paragraph_with_2d_inline(
    ui: &mut egui::Ui,
    parsed_inline: &[(InlineSpan, Option<MathNode>)],
    streaming_suffix: Option<&str>,
) {
    // Del opp i visuelle linjer på eksplisitte `\n` i tekst-spans
    let mut lines: Vec<Vec<(InlineSpan, Option<MathNode>)>> = vec![Vec::new()];
    for (sp, ast) in parsed_inline {
        if let InlineSpan::Text(t) = sp {
            let mut parts = t.split('\n').peekable();
            while let Some(part) = parts.next() {
                if !part.is_empty() {
                    lines
                        .last_mut()
                        .unwrap()
                        .push((InlineSpan::Text(part.to_string()), None));
                }
                if parts.peek().is_some() {
                    lines.push(Vec::new());
                }
            }
        } else {
            lines.last_mut().unwrap().push((sp.clone(), ast.clone()));
        }
    }

    let last_line_idx = lines.len().saturating_sub(1);
    let body_size = ui.text_style_height(&egui::TextStyle::Body).max(14.0);

    for (li, line_items) in lines.into_iter().enumerate() {
        let prev_spacing = ui.spacing().item_spacing;
        ui.spacing_mut().item_spacing = Vec2::new(0.0, 4.0);
        ui.horizontal_wrapped(|ui| {
            ui.style_mut().spacing.item_spacing = Vec2::new(0.0, 4.0);
            for (sp, ast_opt) in line_items {
                match sp {
                    InlineSpan::Text(t) => {
                        // Splitt per ord slik at linjebryting skjer naturlig rundt inline 2D-matte
                        for chunk in split_preserving_spaces(&t) {
                            ui.label(egui::RichText::new(chunk).color(Color32::WHITE));
                        }
                    }
                    InlineSpan::Bold(t) => {
                        for chunk in split_preserving_spaces(&t) {
                            ui.label(
                                egui::RichText::new(chunk)
                                    .color(Color32::WHITE)
                                    .strong(),
                            );
                        }
                    }
                    InlineSpan::InlineCode(c) => {
                        ui.label(
                            egui::RichText::new(format!(" {} ", c))
                                .color(Color32::from_rgb(175, 225, 255))
                                .background_color(Color32::from_rgb(36, 40, 50))
                                .monospace(),
                        );
                    }
                    InlineSpan::InlineMath { raw_latex } => {
                        let ast = ast_opt.unwrap_or_else(|| parse_latex_math(&raw_latex));
                        if needs_2d_rendering(&ast) {
                            render_inline_2d_math(ui, &raw_latex, &ast);
                        } else {
                            let uni =
                                collapse_spaces(&math_node_to_styled_unicode(&ast, MathStyle::Normal));
                            ui.label(
                                egui::RichText::new(uni)
                                    .font(FontId::new(body_size + 1.0, math_font_family()))
                                    .color(Color32::from_rgb(228, 242, 255)),
                            );
                        }
                    }
                }
            }
            if li == last_line_idx {
                if let Some(suf) = streaming_suffix {
                    ui.label(egui::RichText::new(format!(" {}", suf)).color(Color32::WHITE));
                }
            }
        });
        ui.spacing_mut().item_spacing = prev_spacing;
    }
}

fn split_preserving_spaces(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b' ' {
            while i < bytes.len() && bytes[i] == b' ' {
                i += 1;
            }
            out.push(&s[start..i]);
            start = i;
        } else {
            let ch = s[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

fn collapse_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_sp = false;
    for c in s.trim().chars() {
        if c == ' ' {
            if !prev_sp {
                out.push(' ');
            }
            prev_sp = true;
        } else {
            out.push(c);
            prev_sp = false;
        }
    }
    out
}
