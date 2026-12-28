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
    AsciiBlock(String),
    DisplayMath { raw_latex: String },
    Heading { level: u8, spans: Vec<InlineSpan> },
    Rule,
    Paragraph(Vec<InlineSpan>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum InlineSpan {
    Text(String),
    Bold(String),
    Italic(String),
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
    "pmatrix",
    "bmatrix",
    "Bmatrix",
    "vmatrix",
    "Vmatrix",
    "matrix",
    "smallmatrix",
    "cases",
    "dcases",
    "array",
];

/// Fjerner løse/gjentatte `\end{...}`-tagger uten tilhørende åpen `\begin{...}`
/// (f.eks. fra OCR-dekoderløkker som `\begin{pmatrix} ... \end{pmatrix} \end{pmatrix} ...`).
pub fn strip_stray_end_envs(latex: &str) -> String {
    if !latex.contains(r"\end{") {
        return latex.to_string();
    }
    let mut out = String::with_capacity(latex.len());
    let mut open_envs: Vec<String> = Vec::new();
    let mut i = 0usize;
    let len = latex.len();
    let mut skipped_any = false;

    while i < len {
        let rest = &latex[i..];
        if rest.starts_with(r"\begin{") {
            if let Some(cb) = rest[7..].find('}') {
                let name = &rest[7..7 + cb];
                let tag_len = 7 + cb + 1;
                open_envs.push(name.to_string());
                out.push_str(&rest[..tag_len]);
                i += tag_len;
                continue;
            }
        }
        if rest.starts_with(r"\end{") {
            if let Some(cb) = rest[5..].find('}') {
                let name = &rest[5..5 + cb];
                let tag_len = 5 + cb + 1;
                if let Some(pos) = open_envs.iter().rposition(|e| e == name) {
                    open_envs.truncate(pos);
                    out.push_str(&rest[..tag_len]);
                } else {
                    skipped_any = true;
                    // Unngå doble mellomrom der en løs `\end{...}` ble fjernet
                    if out.ends_with(' ') && rest[tag_len..].starts_with(' ') {
                        out.pop();
                    }
                }
                i += tag_len;
                continue;
            }
        }
        let ch = rest.chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    if skipped_any {
        out.trim().to_string()
    } else {
        out
    }
}

/// Finner sluttposisjonen (relativt til `s`, som må starte med `\begin{<env_name>}`) rett etter
/// matchende `\end{<env_name>}` (støtter nøstede miljøer) pluss eventuelle umiddelbart etterfølgende
/// gjentatte løse `\end{<env_name>}` på samme linje.
fn find_matching_env_end(s: &str, env_name: &str) -> Option<usize> {
    let begin_tag = format!(r"\begin{{{}}}", env_name);
    let end_tag = format!(r"\end{{{}}}", env_name);
    if !s.starts_with(&begin_tag) {
        return None;
    }
    let mut depth = 1usize;
    let mut pos = begin_tag.len();
    while pos < s.len() && depth > 0 {
        let rest = &s[pos..];
        if rest.starts_with(&begin_tag) {
            depth += 1;
            pos += begin_tag.len();
        } else if rest.starts_with(&end_tag) {
            depth -= 1;
            pos += end_tag.len();
        } else {
            let ch = rest.chars().next().unwrap();
            pos += ch.len_utf8();
        }
    }
    if depth != 0 {
        return None;
    }
    // Sluk eventuelle direkte etterfølgende gjentatte løse `\end{<env_name>}` på samme linje
    loop {
        let rest = &s[pos..];
        let ws_len = rest.bytes().take_while(|&b| b == b' ' || b == b'\t').count();
        if rest[ws_len..].starts_with(&end_tag) {
            pos += ws_len + end_tag.len();
        } else {
            break;
        }
    }
    Some(pos)
}

fn is_known_math_word(word: &str) -> bool {
    matches!(
        word,
        "sin"
            | "cos"
            | "tan"
            | "cot"
            | "sec"
            | "csc"
            | "arcsin"
            | "arccos"
            | "arctan"
            | "sinh"
            | "cosh"
            | "tanh"
            | "coth"
            | "ln"
            | "log"
            | "exp"
            | "lim"
            | "limsup"
            | "liminf"
            | "sup"
            | "inf"
            | "max"
            | "min"
            | "arg"
            | "deg"
            | "det"
            | "dim"
            | "gcd"
            | "hom"
            | "ker"
            | "mod"
            | "grad"
            | "div"
            | "curl"
            | "rot"
            | "dt"
            | "dx"
            | "dy"
            | "dz"
            | "du"
            | "dv"
            | "dr"
            | "dS"
            | "dV"
            | "dA"
            | "ds"
            | "dT"
    )
}

/// Returnerer `true` dersom et prefiks eller suffiks på en mattelinje ser ut som matematisk
/// uttrykk (f.eks. `A(t) =`, `T =`, `dt`, `+ B = 0`, `,`) og IKKE vanlig prosasetning.
fn is_math_equation_affix(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.contains('$')
        || trimmed.contains(r"\(")
        || trimmed.contains(r"\[")
        || trimmed.contains('`')
        || trimmed.contains("://")
        || trimmed.contains(r":\")
    {
        return false;
    }
    // Tell vanlige prosa-ord (utenfor LaTeX-kommandoer som `\det`, `\vec`)
    let mut prose_words = 0usize;
    let chars: Vec<char> = trimmed.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '\\' {
            i += 1;
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            continue;
        }
        if chars[i].is_alphabetic() {
            let start = i;
            while i < chars.len() && chars[i].is_alphabetic() {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            let char_len = i - start;
            if char_len >= 3 && !is_known_math_word(&word) {
                prose_words += 1;
                // Et langt vanlig ord (f.eks. «matrisen», «beregn») tyder på prosa
                if char_len >= 5 || prose_words >= 2 {
                    return false;
                }
            }
            continue;
        }
        i += 1;
    }
    prose_words == 0
}

/// Returnerer `true` dersom strengen inneholder en utvetydig 2D LaTeX-kommando utenfor tekst.
fn contains_bare_latex_math_cmd(s: &str) -> bool {
    if !s.contains('\\') {
        return false;
    }
    const PREFIX_CMDS: &[&str] = &[
        r"\frac{",
        r"\dfrac{",
        r"\tfrac{",
        r"\cfrac{",
        r"\sqrt{",
        r"\sqrt[",
        r"\binom{",
        r"\vec{",
        r"\overrightarrow{",
        r"\hat{",
        r"\overline{",
        r"\left(",
        r"\left[",
        r"\left|",
        r"\left\{",
        r"\left\langle",
    ];
    if PREFIX_CMDS.iter().any(|c| s.contains(c)) {
        return true;
    }
    const WORD_CMDS: &[&str] = &[
        "int", "iint", "iiint", "iiiint", "oint", "oiint", "oiiint", "idotsint", "sum", "prod",
        "lim",
    ];
    let bytes = s.as_bytes();
    let mut idx = 0usize;
    while let Some(rel) = s[idx..].find('\\') {
        let abs = idx + rel;
        let start = abs + 1;
        let mut end = start;
        while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
            end += 1;
        }
        if end > start {
            let cmd = &s[start..end];
            if WORD_CMDS.contains(&cmd) {
                let next_ok = end >= bytes.len() || !bytes[end].is_ascii_alphabetic();
                if next_ok {
                    return true;
                }
            }
        }
        idx = end.max(abs + 1);
    }
    false
}

fn is_ascii_rule_line(trimmed: &str) -> bool {
    let b = trimmed.as_bytes();
    b.len() >= 3
        && b[0] == b'+'
        && b[b.len() - 1] == b'+'
        && b[1..b.len() - 1]
            .iter()
            .all(|&c| c == b'-' || c == b'=' || c == b'+')
        && b[1..b.len() - 1].iter().any(|&c| c == b'-' || c == b'=')
}

fn is_ascii_row_line(trimmed: &str) -> bool {
    let b = trimmed.as_bytes();
    b.len() >= 2 && b[0] == b'|' && b[b.len() - 1] == b'|'
}

/// Gjenkjenner en ren ASCII-tabell eller ASCII-rute ved linjestart (`+---+---+` / `| ... |` / `+===+===+`),
/// f.eks. fra OCR Strata Iterasjon 7 eller LLM-svar, slik at den rendres i skarpt fastbredde-skrifttype
/// med bevart kolonnejustering uten at LaTeX-/Markdown-parseren splitter cellene.
fn extract_ascii_grid_block(s: &str) -> Option<(usize, String)> {
    let mut pos = 0usize;
    let mut saw_first_rule = false;
    let mut row_count = 0usize;
    let mut last_closing_rule_end = 0usize;

    for raw_line in s.split_inclusive('\n') {
        let trimmed = raw_line.trim();
        if !saw_first_rule {
            if !is_ascii_rule_line(trimmed) {
                return None;
            }
            saw_first_rule = true;
            pos += raw_line.len();
            continue;
        }
        if is_ascii_rule_line(trimmed) {
            pos += raw_line.len();
            if row_count > 0 {
                last_closing_rule_end = pos;
            }
        } else if is_ascii_row_line(trimmed) {
            row_count += 1;
            pos += raw_line.len();
        } else {
            break;
        }
    }

    if row_count >= 1 && last_closing_rule_end > 0 {
        let block = s[..last_closing_rule_end]
            .trim_end_matches('\n')
            .trim_end_matches('\r')
            .to_string();
        Some((last_closing_rule_end, block))
    } else {
        None
    }
}

/// Sjekker om en enkelt frittstående linje (uten `$` / `\[`) er en ren uinnpakket LaTeX-ligning,
/// f.eks. `I = \int_{0}^{\pi} A(t) dt`.
fn is_standalone_bare_latex_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('#')
        || trimmed.starts_with('>')
        || trimmed.starts_with("- ")
        || trimmed.starts_with("* ")
        || trimmed.starts_with('|')
        || trimmed.starts_with('+')
        || trimmed.contains('$')
        || trimmed.contains(r"\(")
        || trimmed.contains(r"\[")
        || trimmed.contains('`')
        || trimmed.contains("://")
        || trimmed.contains(r":\")
    {
        return false;
    }
    contains_bare_latex_math_cmd(trimmed) && is_math_equation_affix(trimmed)
}

/// Splitter en chat-melding i kodeblokker, display-matte (`$$...$$`, `\[...\]`, `\begin{align*}...`),
/// overskrifter, skillelinjer og tekst-avsnitt med inline-matte (`$...$`, `\(...\)`).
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
        let raw = std::mem::take(buf);
        let trimmed_outer = raw.trim_matches('\n');
        if trimmed_outer.is_empty() {
            return;
        }
        for part in trimmed_outer.split("\n\n") {
            let p = part.trim_matches('\n');
            if p.is_empty() {
                continue;
            }
            push_markdown_text_chunk(p, out);
        }
    };

    while i < len {
        let rest = &input[i..];

        // 1. Fenced code block (``` ... ```) ved starten av linje (inkl. pågående uferdig strømming)
        let at_line_start = i == 0 || bytes[i - 1] == b'\n';
        if at_line_start && rest.trim_start_matches(' ').starts_with("```") {
            let lead_spaces = rest.len() - rest.trim_start_matches(' ').len();
            let fence_start = i + lead_spaces;
            let after_fence = &input[fence_start + 3..];
            if let Some(nl_pos) = after_fence.find('\n') {
                let lang = after_fence[..nl_pos].trim().to_string();
                let code_start = fence_start + 3 + nl_pos + 1;
                flush_text(&mut text_buf, &mut blocks);
                if let Some(close_rel) = find_closing_code_fence(&input[code_start..]) {
                    let code = input[code_start..code_start + close_rel]
                        .trim_end_matches('\r')
                        .trim_end_matches('\n')
                        .to_string();
                    blocks.push(MessageBlock::CodeBlock { lang, code });
                    let after_close = code_start + close_rel + 3;
                    i = if let Some(n2) = input[after_close..].find('\n') {
                        after_close + n2 + 1
                    } else {
                        len
                    };
                } else {
                    // Strømmende, uferdig kodeblokk: vis pent med en gang uten layout-hopp!
                    let code = input[code_start..]
                        .trim_end_matches('\r')
                        .to_string();
                    blocks.push(MessageBlock::CodeBlock { lang, code });
                    i = len;
                }
                continue;
            }
        }

        // 1b. Ren ASCII-tabell eller ASCII-rute (+---+---+ / | ... | / +===+===+) ved linjestart
        if at_line_start && rest.trim_start_matches(' ').starts_with('+') {
            if let Some((consumed, ascii_block)) = extract_ascii_grid_block(rest) {
                flush_text(&mut text_buf, &mut blocks);
                blocks.push(MessageBlock::AsciiBlock(ascii_block));
                i += consumed;
                continue;
            }
        }

        // 2. Display math: $$ ... $$ (ikke escapet \$$)
        let escaped = i > 0 && bytes[i - 1] == b'\\';
        if !escaped && rest.starts_with("$$") {
            let inner_start = i + 2;
            if let Some(end_rel) = find_unescaped_substr(&input[inner_start..], "$$") {
                let raw_latex = strip_stray_end_envs(input[inner_start..inner_start + end_rel].trim());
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
                let raw_latex = strip_stray_end_envs(input[inner_start..inner_start + end_rel].trim());
                if !raw_latex.is_empty() {
                    flush_text(&mut text_buf, &mut blocks);
                    blocks.push(MessageBlock::DisplayMath { raw_latex });
                    i = inner_start + end_rel + 2;
                    continue;
                }
            }
        }

        // 4. Display math environment: \begin{equation|align|gather...} ... \end{...}
        //    Matrise-/cases-miljøer blir DisplayMath når de står alene på linjestart (evt. med
        //    kort mattesuffiks), men forblir inline hvis de står midt i vanlig norsk/engelsk prosa.
        if rest.starts_with(r"\begin{") && !escaped {
            if let Some(close_brace) = rest[7..].find('}') {
                let env_name = &rest[7..7 + close_brace];
                if DISPLAY_ENVS.contains(&env_name) {
                    let is_pure_display_env = matches!(
                        env_name,
                        "equation"
                            | "equation*"
                            | "align"
                            | "align*"
                            | "aligned"
                            | "gather"
                            | "gather*"
                            | "multline"
                            | "multline*"
                            | "eqnarray"
                            | "eqnarray*"
                    );
                    if let Some(end_rel) = find_matching_env_end(rest, env_name) {
                        let mut full_end = i + end_rel;
                        let after = &input[full_end..];
                        let line_tail_len = after.find('\n').unwrap_or(after.len());
                        let line_tail = &after[..line_tail_len];
                        let cleaned_tail = strip_stray_end_envs(line_tail);
                        let tail_is_math = is_math_equation_affix(&cleaned_tail);
                        if is_pure_display_env || (at_line_start && tail_is_math) {
                            if !cleaned_tail.trim().is_empty() && tail_is_math {
                                full_end += line_tail_len;
                            }
                            let raw_latex = strip_stray_end_envs(input[i..full_end].trim());
                            flush_text(&mut text_buf, &mut blocks);
                            blocks.push(MessageBlock::DisplayMath { raw_latex });
                            i = full_end;
                            continue;
                        }
                    }
                }
            }
        }

        // 4b. Uinnpakket mattelinje ved linjestart med prefiks før `\begin{...}` (f.eks. `A(t) = \begin{pmatrix}...\end{pmatrix}`
        //     eller `T = \begin{pmatrix}...\end{pmatrix} \end{pmatrix} ... dt`)
        if at_line_start {
            let line_len = rest.find('\n').unwrap_or(rest.len());
            let line_slice = &rest[..line_len];
            if let Some(begin_rel) = line_slice.find(r"\begin{") {
                if begin_rel > 0
                    && !line_slice.contains('$')
                    && !line_slice.contains(r"\(")
                    && !line_slice.contains(r"\[")
                    && !line_slice.contains('`')
                {
                    let prefix = &line_slice[..begin_rel];
                    let from_begin = &rest[begin_rel..];
                    if let Some(cb) = from_begin[7..].find('}') {
                        let env_name = &from_begin[7..7 + cb];
                        if DISPLAY_ENVS.contains(&env_name) && is_math_equation_affix(prefix) {
                            if let Some(env_end_rel) = find_matching_env_end(from_begin, env_name) {
                                let abs_env_end = i + begin_rel + env_end_rel;
                                let after_env = &input[abs_env_end..];
                                let tail_len = after_env.find('\n').unwrap_or(after_env.len());
                                let tail_slice = &after_env[..tail_len];
                                let cleaned_tail = strip_stray_end_envs(tail_slice);
                                if is_math_equation_affix(&cleaned_tail) {
                                    let full_end = abs_env_end + tail_len;
                                    let raw_latex = strip_stray_end_envs(input[i..full_end].trim());
                                    flush_text(&mut text_buf, &mut blocks);
                                    blocks.push(MessageBlock::DisplayMath { raw_latex });
                                    i = full_end;
                                    continue;
                                }
                            }
                        }
                    }
                }
            } else if is_standalone_bare_latex_line(line_slice) {
                // 4c. Frittstående uinnpakket LaTeX-ligning (f.eks. `I = \int_{0}^{\pi} A(t) dt`)
                let raw_latex = strip_stray_end_envs(line_slice.trim());
                flush_text(&mut text_buf, &mut blocks);
                blocks.push(MessageBlock::DisplayMath { raw_latex });
                i += line_len;
                continue;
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

/// Splitter kun ut kodeblokker (for rå tekst / avskrudd Mattevisning slik at kode fremdeles
/// får fullbredde-ramme og «Kopier kode»-knapp mens all LaTeX forblir urørt råtekst).
fn parse_code_blocks_only(input: &str) -> Vec<MessageBlock> {
    let mut blocks = Vec::new();
    let bytes = input.as_bytes();
    let len = input.len();
    let mut i = 0usize;
    let mut text_buf = String::new();

    let flush_raw = |buf: &mut String, out: &mut Vec<MessageBlock>| {
        if !buf.is_empty() {
            let s = std::mem::take(buf);
            let trimmed = s.trim_matches('\n');
            if !trimmed.is_empty() {
                out.push(MessageBlock::Paragraph(vec![InlineSpan::Text(
                    trimmed.to_string(),
                )]));
            }
        }
    };

    while i < len {
        let rest = &input[i..];
        let at_line_start = i == 0 || bytes[i - 1] == b'\n';
        if at_line_start && rest.trim_start_matches(' ').starts_with("```") {
            let lead_spaces = rest.len() - rest.trim_start_matches(' ').len();
            let fence_start = i + lead_spaces;
            let after_fence = &input[fence_start + 3..];
            if let Some(nl_pos) = after_fence.find('\n') {
                let lang = after_fence[..nl_pos].trim().to_string();
                let code_start = fence_start + 3 + nl_pos + 1;
                flush_raw(&mut text_buf, &mut blocks);
                if let Some(close_rel) = find_closing_code_fence(&input[code_start..]) {
                    let code = input[code_start..code_start + close_rel]
                        .trim_end_matches('\r')
                        .trim_end_matches('\n')
                        .to_string();
                    blocks.push(MessageBlock::CodeBlock { lang, code });
                    let after_close = code_start + close_rel + 3;
                    i = if let Some(n2) = input[after_close..].find('\n') {
                        after_close + n2 + 1
                    } else {
                        len
                    };
                } else {
                    let code = input[code_start..].trim_end_matches('\r').to_string();
                    blocks.push(MessageBlock::CodeBlock { lang, code });
                    i = len;
                }
                continue;
            }
        }
        if at_line_start && rest.trim_start_matches(' ').starts_with('+') {
            if let Some((consumed, ascii_block)) = extract_ascii_grid_block(rest) {
                flush_raw(&mut text_buf, &mut blocks);
                blocks.push(MessageBlock::AsciiBlock(ascii_block));
                i += consumed;
                continue;
            }
        }
        let ch = rest.chars().next().unwrap();
        text_buf.push(ch);
        i += ch.len_utf8();
    }
    flush_raw(&mut text_buf, &mut blocks);
    blocks
}

fn push_markdown_text_chunk(chunk: &str, out: &mut Vec<MessageBlock>) {
    let mut para_lines: Vec<String> = Vec::new();
    let flush_para = |lines: &mut Vec<String>, out: &mut Vec<MessageBlock>| {
        if lines.is_empty() {
            return;
        }
        let joined = lines.join("\n");
        lines.clear();
        let spans = parse_inline_spans(&joined);
        if !spans.is_empty() {
            out.push(MessageBlock::Paragraph(spans));
        }
    };

    for raw_line in chunk.lines() {
        let trimmed = raw_line.trim();
        // Horisontal skillelinje (`---`, `***`, `___`)
        if trimmed.len() >= 3
            && (trimmed.chars().all(|c| c == '-')
                || trimmed.chars().all(|c| c == '*')
                || trimmed.chars().all(|c| c == '_'))
        {
            flush_para(&mut para_lines, out);
            out.push(MessageBlock::Rule);
            continue;
        }

        // Markdown-overskrift (`# `, `## `, `### `, `#### `)
        if let Some((lvl, heading_text)) = parse_markdown_heading_line(trimmed) {
            flush_para(&mut para_lines, out);
            let spans = parse_inline_spans(heading_text);
            if !spans.is_empty() {
                out.push(MessageBlock::Heading { level: lvl, spans });
            }
            continue;
        }

        // Rydd opp punktlister (`- tekst` / `* tekst` -> `• tekst`, innrykket -> `  ◦ tekst`)
        let normalized_line = normalize_bullet_line(raw_line);
        para_lines.push(normalized_line);
    }

    flush_para(&mut para_lines, out);
}

fn parse_markdown_heading_line(trimmed: &str) -> Option<(u8, &str)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if (1..=4).contains(&hashes) {
        let rest = &trimmed[hashes..];
        if let Some(after_sp) = rest.strip_prefix(' ') {
            let clean = after_sp.trim();
            if !clean.is_empty() {
                return Some((hashes as u8, clean));
            }
        }
    }
    None
}

fn normalize_bullet_line(line: &str) -> String {
    let lead_spaces = line.bytes().take_while(|&b| b == b' ').count();
    let rest = &line[lead_spaces..];
    if let Some(after) = rest.strip_prefix("- ").or_else(|| rest.strip_prefix("* ")) {
        let bullet = if lead_spaces >= 2 { "◦" } else { "•" };
        let indent = " ".repeat((lead_spaces / 2).min(4) * 2);
        format!("{}{} {}", indent, bullet, after)
    } else {
        line.to_string()
    }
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
/// fet skrift (`**...**`), kursiv (`*...*`) og vanlig tekst.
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

        // 1b. Uinnpakket inline LaTeX-miljø (\begin{pmatrix}...\end{pmatrix} midt i en setning)
        if !escaped && rest.starts_with(r"\begin{") {
            if let Some(cb) = rest[7..].find('}') {
                let env_name = &rest[7..7 + cb];
                if DISPLAY_ENVS.contains(&env_name) {
                    if let Some(end_rel) = find_matching_env_end(rest, env_name) {
                        let raw_latex = strip_stray_end_envs(rest[..end_rel].trim());
                        if !raw_latex.is_empty() {
                            flush(&mut buf, &mut spans);
                            spans.push(InlineSpan::InlineMath { raw_latex });
                            i += end_rel;
                            continue;
                        }
                    }
                }
            }
        }

        // 2. Inline math: \( ... \)
        if !escaped && rest.starts_with(r"\(") {
            let inner_start = i + 2;
            if let Some(end_rel) = find_unescaped_substr(&s[inner_start..], r"\)") {
                let raw_latex = strip_stray_end_envs(s[inner_start..inner_start + end_rel].trim());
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
                    raw_latex: strip_stray_end_envs(inner.trim()),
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

        // 6. Kursiv tekst (*...*) uten mellomrom ved kanten og ikke midt i ord
        if !escaped && rest.starts_with('*') && !rest.starts_with("**") {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            if prev_ok {
                if let Some(first_after) = rest[1..].chars().next() {
                    if !first_after.is_whitespace() && first_after != '*' {
                        if let Some(end_rel) = rest[1..].find('*') {
                            let inner = &rest[1..1 + end_rel];
                            let last_ok = inner
                                .chars()
                                .last()
                                .map(|c| !c.is_whitespace())
                                .unwrap_or(false);
                            if !inner.is_empty()
                                && last_ok
                                && !inner.contains('\n')
                                && !inner.contains('$')
                                && !inner.contains(r"\(")
                                && !inner.contains('`')
                            {
                                flush(&mut buf, &mut spans);
                                spans.push(InlineSpan::Italic(inner.to_string()));
                                i += 2 + end_rel;
                                continue;
                            }
                        }
                    }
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

/// Returnerer `true` dersom meldingen ser ut til å inneholde LaTeX-matematikk.
pub fn has_latex_math(msg: &str) -> bool {
    if msg.contains("$$") || msg.contains(r"\[") || msg.contains(r"\(") || msg.contains(r"\begin{") {
        return true;
    }
    if msg.contains('$') || contains_bare_latex_math_cmd(msg) {
        return parse_message_blocks(msg).iter().any(|b| match b {
            MessageBlock::DisplayMath { .. } => true,
            MessageBlock::Paragraph(sp) | MessageBlock::Heading { spans: sp, .. } => sp
                .iter()
                .any(|s| matches!(s, InlineSpan::InlineMath { .. })),
            _ => false,
        });
    }
    false
}

/// Konverterer en hel chat-melding (Markdown + LaTeX) til ren, leselig tekst med Unicode-matte
/// som enkelt kan limes inn i Word, notater eller meldinger.
pub fn message_to_plain_text(msg: &str) -> String {
    let blocks = parse_message_blocks(msg);
    let mut parts: Vec<String> = Vec::with_capacity(blocks.len());
    for block in blocks {
        match block {
            MessageBlock::CodeBlock { code, .. } => parts.push(code),
            MessageBlock::AsciiBlock(txt) => parts.push(txt),
            MessageBlock::DisplayMath { raw_latex } => parts.push(latex_to_unicode(&raw_latex)),
            MessageBlock::Heading { spans, .. } | MessageBlock::Paragraph(spans) => {
                parts.push(spans_to_plain_text(&spans));
            }
            MessageBlock::Rule => parts.push("──────────".to_string()),
        }
    }
    parts.join("\n\n")
}

fn spans_to_plain_text(spans: &[InlineSpan]) -> String {
    let mut out = String::new();
    for sp in spans {
        match sp {
            InlineSpan::Text(t) | InlineSpan::Bold(t) | InlineSpan::Italic(t) | InlineSpan::InlineCode(t) => {
                out.push_str(t);
            }
            InlineSpan::InlineMath { raw_latex } => {
                out.push_str(&latex_to_unicode(raw_latex));
            }
        }
    }
    out
}

fn spans_to_markdown_text(spans: &[InlineSpan]) -> String {
    let mut out = String::new();
    for sp in spans {
        match sp {
            InlineSpan::Text(t) => out.push_str(t),
            InlineSpan::Bold(t) => {
                out.push_str("**");
                out.push_str(t);
                out.push_str("**");
            }
            InlineSpan::Italic(t) => {
                out.push('*');
                out.push_str(t);
                out.push('*');
            }
            InlineSpan::InlineCode(c) => {
                out.push('`');
                out.push_str(c);
                out.push('`');
            }
            InlineSpan::InlineMath { raw_latex } => {
                out.push('$');
                out.push_str(raw_latex);
                out.push('$');
            }
        }
    }
    out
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

const MAX_LATEX_TOKENS: usize = 1024;
const MAX_LATEX_DEPTH: usize = 28;

fn tokenize_latex(src: &str) -> Vec<Tok> {
    let mut toks = Vec::new();
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len();
    let mut i = 0;

    while i < n && toks.len() < MAX_LATEX_TOKENS {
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
    depth: usize,
    raw: String,
}

impl LatexParser {
    fn new(src: &str) -> Self {
        Self {
            toks: tokenize_latex(src),
            pos: 0,
            depth: 0,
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
        if self.depth >= MAX_LATEX_DEPTH {
            // Dypt nøstet/uferdig LaTeX (f.eks. under lang resonnering): stopp rekursjon trygt!
            while let Some(tok) = self.peek() {
                if stop_at_rbrace && *tok == Tok::RBrace {
                    self.next();
                    break;
                }
                if stop_at_right_cmd && *tok == Tok::Cmd("right".to_string()) {
                    break;
                }
                if let Some(env) = stop_env {
                    if *tok == Tok::Cmd("end".to_string()) && self.peek_end_env_matches(env) {
                        break;
                    }
                }
                self.next();
            }
            return MathNode::Text("…".to_string());
        }
        self.depth += 1;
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
        self.depth -= 1;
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
        if self.depth >= MAX_LATEX_DEPTH {
            let _ = self.next();
            return MathNode::Text("…".to_string());
        }
        self.depth += 1;
        let res = match self.peek() {
            Some(Tok::LBrace) => {
                self.next();
                self.parse_until(true, false, None)
            }
            Some(_) => self.parse_single_atom().unwrap_or_else(|| MathNode::Row(vec![])),
            None => MathNode::Row(vec![]),
        };
        self.depth -= 1;
        res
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

                // Direkte Unicode store operatorer (`∫`, `∬`, `∭`, `⨌`, `∮`, `∯`, `∰`, `∑`, `∏`, `⋃`, `⋂`)
                if matches!(c, '∫' | '∬' | '∭' | '⨌' | '∮' | '∯' | '∰' | '∑' | '∏' | '⋃' | '⋂') {
                    return Some(MathNode::BigOp {
                        symbol: c.to_string(),
                        prefer_limits: matches!(c, '∑' | '∏' | '⋃' | '⋂'),
                    });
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
            "iiiint" => Some(MathNode::BigOp {
                symbol: "⨌".to_string(),
                prefer_limits: false,
            }),
            "oint" => Some(MathNode::BigOp {
                symbol: "∮".to_string(),
                prefer_limits: false,
            }),
            "oiint" | "varoiint" => Some(MathNode::BigOp {
                symbol: "∯".to_string(),
                prefer_limits: false,
            }),
            "oiiint" => Some(MathNode::BigOp {
                symbol: "∰".to_string(),
                prefer_limits: false,
            }),
            "idotsint" => Some(MathNode::BigOp {
                symbol: "∫⋯∫".to_string(),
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
            | "hom" | "ker" | "lg" | "Pr" | "mod" | "bmod" | "grad" | "curl" | "rot" => {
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
        if self.depth >= MAX_LATEX_DEPTH {
            return Some(MathNode::Text(format!("[{}…]", env)));
        }
        self.depth += 1;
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
            self.depth -= 1;
            return Some(rows.into_iter().next().unwrap().into_iter().next().unwrap());
        }

        let _ = &self.raw;
        self.depth -= 1;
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
        // Greske små bokstaver (komplett matematisk alfabet inkl. alle varianter)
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
        "varkappa" => "ϰ",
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
        "digamma" => "ϝ",
        // Greske store bokstaver (komplett inkl. var-varianter og latinsk-like versaler)
        "Alpha" => "Α",
        "Beta" => "Β",
        "Gamma" | "varGamma" => "Γ",
        "Delta" | "varDelta" => "Δ",
        "Epsilon" => "Ε",
        "Zeta" => "Ζ",
        "Eta" => "Η",
        "Theta" | "varTheta" => "Θ",
        "Iota" => "Ι",
        "Kappa" => "Κ",
        "Lambda" | "varLambda" => "Λ",
        "Mu" => "Μ",
        "Nu" => "Ν",
        "Xi" | "varXi" => "Ξ",
        "Omicron" => "Ο",
        "Pi" | "varPi" => "Π",
        "Rho" => "Ρ",
        "Sigma" | "varSigma" => "Σ",
        "Tau" => "Τ",
        "Upsilon" | "varUpsilon" => "Υ",
        "Phi" | "varPhi" => "Φ",
        "Chi" => "Χ",
        "Psi" | "varPsi" => "Ψ",
        "Omega" | "varOmega" => "Ω",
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
    ink_ascent: f32,
    ink_descent: f32,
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
        bar_stroke: f32,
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

/// Leser den eksakte grunnlinje-posisjonen (`y` relativt til toppen av galley) fra epaint-glypher.
fn galley_baseline_y(g: &egui::Galley, fallback_ratio: f32) -> f32 {
    g.rows
        .first()
        .and_then(|r| r.glyphs.first())
        .map(|gl| gl.pos.y)
        .unwrap_or_else(|| g.size().y * fallback_ratio)
}

/// Returnerer `(ascent, descent, ink_ascent, ink_descent)` for en enkel-linjes galley,
/// der `ink_ascent` og `ink_descent` er faktisk synlig blekkhøyde relativt til grunnlinjen.
fn galley_metrics(g: &egui::Galley, font_size: f32, fallback_ratio: f32) -> (f32, f32, f32, f32) {
    let h = g.size().y;
    let ascent = galley_baseline_y(g, fallback_ratio);
    let descent = (h - ascent).max(0.0);
    let (ink_ascent, ink_descent) = if g.mesh_bounds.is_positive() {
        let ia = (ascent - g.mesh_bounds.min.y).clamp(font_size * 0.22, ascent + 2.0);
        let id = (g.mesh_bounds.max.y - ascent).clamp(0.0, descent + 2.0);
        (ia, id)
    } else {
        (font_size * 0.55, 0.0)
    };
    (ascent, descent, ink_ascent, ink_descent)
}

fn measure_node(
    painter: &egui::Painter,
    node: &MathNode,
    font_size: f32,
    display_mode: bool,
    style: MathStyle,
    color: Color32,
) -> Measured {
    measure_node_depth(painter, node, font_size, display_mode, style, color, 0)
}

fn measure_node_depth(
    painter: &egui::Painter,
    node: &MathNode,
    font_size: f32,
    display_mode: bool,
    style: MathStyle,
    color: Color32,
    depth: usize,
) -> Measured {
    if depth >= MAX_LATEX_DEPTH {
        let g = measure_galley(painter, "…".to_string(), math_font_family(), font_size, color);
        let (ascent, descent, ink_ascent, ink_descent) = galley_metrics(&g, font_size, 0.75);
        return Measured {
            width: g.size().x,
            ascent,
            descent,
            ink_ascent,
            ink_descent,
            kind: LaidOut::Galley {
                galley: g,
                x_off: 0.0,
                y_off: -ascent,
                bold_double: false,
            },
        };
    }
    let next_depth = depth + 1;
    let measure_node = |p: &egui::Painter, n: &MathNode, fs: f32, dm: bool, st: MathStyle, col: Color32| {
        measure_node_depth(p, n, fs, dm, st, col, next_depth)
    };
    // Matte-aksen (midten av +, =, >, brøkstrek) ligger 0.28 * font_size over grunnlinjen.
    let axis = font_size * 0.28;
    let base_ratio = 0.75f32;

    match node {
        MathNode::Space(em) => Measured {
            width: (*em * font_size).max(-font_size * 0.15),
            ascent: font_size * 0.5,
            descent: font_size * 0.1,
            ink_ascent: font_size * 0.35,
            ink_descent: 0.0,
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
            let w = g.size().x + font_size * 0.03;
            let (ascent, descent, ink_ascent, ink_descent) =
                galley_metrics(&g, font_size, base_ratio);
            Measured {
                width: w,
                ascent,
                descent,
                ink_ascent,
                ink_descent,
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
            let (ascent, descent, ink_ascent, ink_descent) =
                galley_metrics(&g, font_size, base_ratio);
            Measured {
                width: g.size().x,
                ascent,
                descent,
                ink_ascent,
                ink_descent,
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
            let (ascent, descent, ink_ascent, ink_descent) =
                galley_metrics(&g, font_size, base_ratio);
            Measured {
                width: g.size().x,
                ascent,
                descent,
                ink_ascent,
                ink_descent,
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
            let pad = *pad_x * font_size;
            let (ascent, descent, ink_ascent, ink_descent) =
                galley_metrics(&g, font_size, base_ratio);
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
                ink_ascent,
                ink_descent,
                kind: LaidOut::Galley {
                    galley: g,
                    x_off: pad_l,
                    y_off: -ascent,
                    bold_double: false,
                },
            }
        }

        MathNode::BigOp { symbol, .. } => {
            let is_integral = matches!(symbol.as_str(), "∫" | "∬" | "∭" | "⨌" | "∮" | "∯" | "∰" | "∫⋯∫");
            let op_scale = if display_mode {
                if is_integral { 1.72 } else { 1.58 }
            } else {
                1.24
            };
            let op_size = font_size * op_scale;
            let g = measure_galley(painter, symbol.clone(), math_font_family(), op_size, color);
            let h = g.size().y;
            let w = g.size().x;
            // Sentrer integral/sum/produkt nøyaktig på matte-aksen
            let center_frac = if is_integral { 0.45 } else { 0.52 };
            let y_off = -axis - h * center_frac;
            let top_headroom = if is_integral { font_size * 0.14 } else { 0.0 };
            let ascent = (-y_off + top_headroom).max(font_size * 0.78);
            let descent = (h + y_off).max(font_size * 0.25);
            let (ink_ascent, ink_descent) = if g.mesh_bounds.is_positive() {
                (
                    (-(y_off + g.mesh_bounds.min.y)).max(font_size * 0.65),
                    (y_off + g.mesh_bounds.max.y).max(font_size * 0.15),
                )
            } else {
                (ascent, descent)
            };
            let pad_l = font_size * 0.06;
            let pad_r = font_size * 0.16;
            Measured {
                width: w + pad_l + pad_r,
                ascent,
                descent,
                ink_ascent,
                ink_descent,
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
                    ink_ascent: font_size * 0.5,
                    ink_descent: 0.0,
                    kind: LaidOut::Empty,
                };
            }
            let mut x = 0.0f32;
            let mut max_asc = font_size * 0.65;
            let mut max_desc = font_size * 0.20;
            let mut max_ink_asc = font_size * 0.35;
            let mut max_ink_desc = 0.0f32;
            let mut laid = Vec::with_capacity(items.len());

            for (idx, it) in items.iter().enumerate() {
                // Subtilt oppreist funksjons-mellomrom (f.eks. `ln |x|`, `sin x`),
                // men IKKE før parenteser som i `cos(t)`, `sin(x)`, `det(A)`.
                if idx > 0 {
                    if let MathNode::Text(prev_t) = &items[idx - 1] {
                        let is_fn = !prev_t.is_empty()
                            && prev_t.chars().all(|c| c.is_ascii_alphabetic());
                        let next_needs_fn_space = match it {
                            MathNode::Var(_)
                            | MathNode::Number(_)
                            | MathNode::Frac { .. }
                            | MathNode::Sqrt { .. }
                            | MathNode::Scripts { .. } => true,
                            MathNode::Op { text, .. } => !matches!(
                                text.as_str(),
                                "(" | "[" | "{" | ")" | "]" | "}" | "," | ";" | ":" | "!" | "′"
                            ),
                            _ => false,
                        };
                        if is_fn && next_needs_fn_space {
                            x += font_size * 0.14;
                        }
                    }
                }
                let mut m = measure_node(painter, it, font_size, display_mode, style, color);
                // Unær minus (f.eks. `-x` eller `(-b)`): strammere venstre-padding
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
                max_ink_asc = max_ink_asc.max(m.ink_ascent);
                max_ink_desc = max_ink_desc.max(m.ink_descent);
                let cur_x = x;
                x += m.width;
                laid.push((cur_x, m));
            }

            Measured {
                width: x.max(0.0),
                ascent: max_asc,
                descent: max_desc,
                ink_ascent: max_ink_asc,
                ink_descent: max_ink_desc,
                kind: LaidOut::Row(laid),
            }
        }

        MathNode::Frac { num, den, draw_bar } => {
            let child_scale = if display_mode { 0.88 } else { 0.80 };
            let child_size = (font_size * child_scale).max(10.5);
            let m_num = measure_node(painter, num, child_size, false, style, color);
            let m_den = measure_node(painter, den, child_size, false, style, color);

            let bar_pad = font_size * 0.14;
            let side_margin = font_size * 0.07;
            let content_w = m_num.width.max(m_den.width);
            let bar_w = content_w + bar_pad * 2.0;
            let total_w = bar_w + side_margin * 2.0;

            let gap_above = font_size * if *draw_bar { 0.14 } else { 0.10 };
            let gap_below = font_size * if *draw_bar { 0.15 } else { 0.10 };

            let bar_y = -axis; // relativt til baseline
            // Bruk faktisk synlig blekk (ink_descent/ink_ascent) for symmetrisk avstand til brøkstreken!
            let num_baseline_y = bar_y - gap_above - m_num.ink_descent;
            let den_baseline_y = bar_y + gap_below + m_den.ink_ascent;

            let ink_ascent = -(num_baseline_y - m_num.ink_ascent);
            let ink_descent = den_baseline_y + m_den.ink_descent;
            let ascent = (ink_ascent + font_size * 0.08).max(font_size * 0.72);
            let descent = (ink_descent + font_size * 0.08).max(font_size * 0.22);

            let num_x = side_margin + (bar_w - m_num.width) * 0.5;
            let den_x = side_margin + (bar_w - m_den.width) * 0.5;
            let bar_stroke = (font_size * 0.068).clamp(1.0, 1.45);

            Measured {
                width: total_w,
                ascent,
                descent,
                ink_ascent,
                ink_descent,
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
                    bar_stroke,
                    draw_bar: *draw_bar,
                },
            }
        }

        MathNode::Sqrt { index, radicand } => {
            let m_rad = measure_node(painter, radicand, font_size, display_mode, style, color);
            let stroke_w = (font_size * 0.068).clamp(1.0, 1.85);
            let top_pad = (font_size * 0.14).max(1.8);
            let right_pad = font_size * 0.07;
            let left_pad = font_size * 0.09;

            let radical_w = (font_size * 0.58).max(8.5);
            // Overstrek og rot-bunn følger faktisk synlig blekk, slik at `√2` sitter pent på grunnlinjen!
            let rad_y_top = -m_rad.ink_ascent - top_pad;
            let rad_y_bot = m_rad.ink_descent + (font_size * 0.05).max(0.7);

            let mut idx_shift = 0.0f32;
            let mut idx_laid = None;
            let mut extra_asc = 0.0f32;
            if let Some(ix) = index {
                let ix_size = (font_size * 0.58).max(9.5);
                let m_ix = measure_node(painter, ix, ix_size, false, style, color);
                idx_shift = (m_ix.width - radical_w * 0.35).max(0.0);
                let ix_y = rad_y_top + (rad_y_bot - rad_y_top) * 0.42 - m_ix.ink_descent;
                extra_asc = (-ix_y + m_ix.ink_ascent).max(0.0);
                idx_laid = Some((Box::new(m_ix), left_pad, ix_y));
            }

            let hook_x = left_pad + idx_shift;
            let valley_x = hook_x + radical_w * 0.42;
            let overbar_x0 = hook_x + radical_w;
            let rad_x = overbar_x0 + font_size * 0.08;
            let overbar_x1 = rad_x + m_rad.width + right_pad * 0.6;
            let total_w = overbar_x1 + right_pad;

            let ink_ascent = (-rad_y_top + stroke_w).max(extra_asc);
            let ink_descent = rad_y_bot + stroke_w * 0.5;
            let ascent = ink_ascent.max(m_rad.ascent);
            let descent = ink_descent.max(m_rad.descent);

            Measured {
                width: total_w,
                ascent,
                descent,
                ink_ascent,
                ink_descent,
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
                let mut ink_ascent = m_base.ink_ascent;
                let mut ink_descent = m_base.ink_descent;

                let sup_placed = m_sup.map(|p| {
                    let px = (total_w - p.width) * 0.5;
                    let py = -m_base.ink_ascent - gap - p.ink_descent;
                    ascent = ascent.max(-py + p.ascent);
                    ink_ascent = ink_ascent.max(-py + p.ink_ascent);
                    (Box::new(p), px, py)
                });
                let sub_placed = m_sub.map(|s| {
                    let sx = (total_w - s.width) * 0.5;
                    let sy = m_base.ink_descent + gap + s.ink_ascent;
                    descent = descent.max(sy + s.descent);
                    ink_descent = ink_descent.max(sy + s.ink_descent);
                    (Box::new(s), sx, sy)
                });

                Measured {
                    width: total_w,
                    ascent,
                    descent,
                    ink_ascent,
                    ink_descent,
                    kind: LaidOut::Scripts {
                        base: Box::new(m_base),
                        base_x,
                        sub: sub_placed,
                        sup: sup_placed,
                    },
                }
            } else {
                // Side-plasserte hevet/senket skrift (f.eks. x², e^{-x²}, ∫_0^π, a_{i,j})
                let is_big = matches!(**base, MathNode::BigOp { .. });
                let integral_sub_tuck = match &**base {
                    MathNode::BigOp { symbol, .. } if matches!(symbol.as_str(), "∫" | "∮") => {
                        font_size * 0.15
                    }
                    MathNode::BigOp { symbol, .. }
                        if matches!(symbol.as_str(), "∬" | "∭" | "⨌" | "∯" | "∰" | "∫⋯∫") =>
                    {
                        font_size * 0.08
                    }
                    _ => 0.0,
                };
                let script_x = m_base.width - if is_big { font_size * 0.06 } else { 0.0 };

                let mut ascent = m_base.ascent;
                let mut descent = m_base.descent;
                let mut ink_ascent = m_base.ink_ascent;
                let mut ink_descent = m_base.ink_descent;
                let mut max_right_x = m_base.width;

                let sup_placed = m_sup.map(|p| {
                    let py = if is_big {
                        -m_base.ink_ascent + p.ink_ascent * 0.45
                    } else {
                        -(m_base.ink_ascent * 0.62).max(font_size * 0.36) - p.ink_descent * 0.35
                    };
                    let px = script_x + font_size * 0.04;
                    ascent = ascent.max(-py + p.ascent);
                    ink_ascent = ink_ascent.max(-py + p.ink_ascent);
                    max_right_x = max_right_x.max(px + p.width);
                    (Box::new(p), px, py)
                });

                let sub_placed = m_sub.map(|s| {
                    let sy = if is_big {
                        m_base.ink_descent - s.ink_descent * 0.25 + font_size * 0.05
                    } else {
                        font_size * 0.24 + s.ink_ascent * 0.32
                    };
                    let sx = (script_x - integral_sub_tuck).max(font_size * 0.12);
                    descent = descent.max(sy + s.descent);
                    ink_descent = ink_descent.max(sy + s.ink_descent);
                    max_right_x = max_right_x.max(sx + s.width);
                    (Box::new(s), sx, sy)
                });

                let total_w = max_right_x + font_size * 0.06;
                Measured {
                    width: total_w,
                    ascent,
                    descent,
                    ink_ascent,
                    ink_descent,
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
            let ink_h = m_body.ink_ascent + m_body.ink_descent;
            let use_vector = ink_h > font_size * 1.25;
            let top_y = -m_body.ink_ascent - if use_vector { font_size * 0.10 } else { 0.0 };
            let bot_y = m_body.ink_descent + if use_vector { font_size * 0.10 } else { 0.0 };

            let (left_w, left_galley) = if left.is_empty() {
                (0.0, None)
            } else if use_vector {
                (vector_delim_width(left, font_size), None)
            } else {
                let g = measure_galley(painter, left.clone(), math_font_family(), font_size, color);
                (g.size().x + font_size * 0.05, Some(g))
            };

            let (right_w, right_galley) = if right.is_empty() {
                (0.0, None)
            } else if use_vector {
                (vector_delim_width(right, font_size), None)
            } else {
                let g = measure_galley(painter, right.clone(), math_font_family(), font_size, color);
                (g.size().x + font_size * 0.05, Some(g))
            };

            let pad = font_size * 0.05;
            let body_x = left_w + if left_w > 0.0 { pad } else { 0.0 };
            let total_w = body_x + m_body.width + if right_w > 0.0 { pad + right_w } else { 0.0 };
            let ink_ascent = (-top_y).max(m_body.ink_ascent);
            let ink_descent = bot_y.max(m_body.ink_descent);

            Measured {
                width: total_w,
                ascent: ink_ascent.max(m_body.ascent),
                descent: ink_descent.max(m_body.descent),
                ink_ascent,
                ink_descent,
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
            let accent_h = font_size * 0.22;
            let (ascent, descent, ink_ascent, ink_descent, accent_y) = match kind {
                AccentKind::Underline => (
                    m_body.ascent,
                    m_body.descent.max(m_body.ink_descent + accent_h),
                    m_body.ink_ascent,
                    m_body.ink_descent + accent_h,
                    m_body.ink_descent + font_size * 0.10,
                ),
                _ => (
                    m_body.ascent.max(m_body.ink_ascent + accent_h),
                    m_body.descent,
                    m_body.ink_ascent + accent_h,
                    m_body.ink_descent,
                    -m_body.ink_ascent - font_size * 0.12,
                ),
            };
            Measured {
                width: m_body.width,
                ascent,
                descent,
                ink_ascent,
                ink_descent,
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
                    ink_ascent: font_size * 0.5,
                    ink_descent: 0.0,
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
            let row_gap = font_size * 0.36;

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

            let ink_ascent = (-top_y + font_size * 0.06).max(font_size * 0.72);
            let ink_descent = (bot_y + font_size * 0.06).max(font_size * 0.22);

            Measured {
                width: left_w + content_w + right_w,
                ascent: ink_ascent,
                descent: ink_descent,
                ink_ascent,
                ink_descent,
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
    paint_measured_depth(painter, m, x, baseline_y, color, 0);
}

fn paint_measured_depth(
    painter: &egui::Painter,
    m: &Measured,
    x: f32,
    baseline_y: f32,
    color: Color32,
    depth: usize,
) {
    if depth >= MAX_LATEX_DEPTH + 4 {
        return;
    }
    let next_depth = depth + 1;
    let paint_measured = |p: &egui::Painter, node: &Measured, px: f32, py: f32, col: Color32| {
        paint_measured_depth(p, node, px, py, col, next_depth);
    };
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
            bar_stroke,
            draw_bar,
        } => {
            paint_measured(painter, num, x + *num_x, baseline_y + *num_baseline_y, color);
            paint_measured(painter, den, x + *den_x, baseline_y + *den_baseline_y, color);
            if *draw_bar {
                let y = baseline_y + *bar_y;
                painter.line_segment(
                    [Pos2::new(x + *bar_x0, y), Pos2::new(x + *bar_x1, y)],
                    Stroke::new(*bar_stroke, color),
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
            let h_rad = (y_bot - y_top).max(4.0);
            let y_mid = y_top + h_rad * 0.56;
            let tick_dy = (h_rad * 0.11).clamp(1.0, 2.2);
            let x_hook = x + *hook_x;
            let x_val = x + *valley_x;
            let x_bar0 = x + *overbar_x0;
            let x_bar1 = x + *overbar_x1;

            let stroke = Stroke::new(*stroke_w, color);
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(x_hook, y_mid + tick_dy),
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
                    let y = baseline_y - galley_baseline_y(g, 0.75);
                    painter.galley(Pos2::new(x, y), g.clone(), color);
                }
                if let Some(g) = right_galley {
                    let y = baseline_y - galley_baseline_y(g, 0.75);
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
// 6. EGUI CHAT-RENDERING (Rammeløs matte, Grunnlinje-justert inline, Kodeblokker)
// ============================================================================

const COPY_FEEDBACK_SECS: f64 = 1.8;

/// Kopierer tekst til utklippstavlen og lagrer tidspunkt i egui temp-minne
/// slik at knapper/verktøytips kan vise «✓ Kopiert!» i kort tid.
pub fn copy_with_feedback(ctx: &egui::Context, id: egui::Id, text: String) {
    ctx.copy_text(text);
    let now = ctx.input(|i| i.time);
    ctx.data_mut(|d| d.insert_temp(id, now));
    ctx.request_repaint_after(std::time::Duration::from_millis(250));
}

/// Returnerer `true` dersom denne knappen/blokken nylig ble kopiert (innen 1.8 sek).
pub fn was_recently_copied(ctx: &egui::Context, id: egui::Id) -> bool {
    let now = ctx.input(|i| i.time);
    if let Some(t) = ctx.data(|d| d.get_temp::<f64>(id)) {
        let elapsed = now - t;
        if elapsed >= 0.0 && elapsed < COPY_FEEDBACK_SECS {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
            return true;
        }
    }
    false
}

/// Enhetlig skriftstørrelse for brødtekst i chatten (faktisk fontstørrelse, ikke linjehøyde).
fn chat_body_font_size(ui: &egui::Ui) -> f32 {
    egui::TextStyle::Body.resolve(ui.style()).size.max(14.5)
}

/// Tegner en frittstående 2D-matteformel (`$$...$$` / `\[...\]`) helt uten ramme/boks,
/// rent sentrert på bakgrunnen med ekte Cambria Math + vektor-brøker/integraler/røtter.
pub fn render_display_math_block(ui: &mut egui::Ui, raw_latex: &str, id_salt: usize) {
    let ast = parse_latex_math(raw_latex);
    let math_color = Color32::from_rgb(240, 246, 255);
    let font_size = (chat_body_font_size(ui) * 1.28).clamp(17.5, 22.0);
    let measured = measure_node(ui.painter(), &ast, font_size, true, MathStyle::Normal, math_color);
    let desired = Vec2::new(measured.width + 12.0, measured.height() + 6.0);
    let avail_w = ui.available_width().max(120.0);
    let copy_id = ui.make_persistent_id(("math_disp_copy", id_salt));

    let paint_equation = |ui: &mut egui::Ui, m: &Measured, sz: Vec2, center_in_w: Option<f32>| {
        let alloc_w = center_in_w.map(|w| w.max(sz.x)).unwrap_or(sz.x);
        let (outer_rect, _) = ui.allocate_exact_size(Vec2::new(alloc_w, sz.y), egui::Sense::hover());
        let eq_left = if let Some(w) = center_in_w {
            outer_rect.left() + ((w - sz.x) * 0.5).max(8.0)
        } else {
            outer_rect.left() + 8.0
        };
        let eq_rect = egui::Rect::from_min_size(Pos2::new(eq_left, outer_rect.top()), sz);
        let resp = ui.interact(eq_rect, copy_id, egui::Sense::click());
        let x0 = eq_rect.left() + 6.0;
        let baseline_y = eq_rect.top() + 3.0 + m.ascent;
        paint_measured(ui.painter(), m, x0, baseline_y, math_color);

        if resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        if resp.clicked() {
            copy_with_feedback(ui.ctx(), copy_id, raw_latex.to_string());
        }
        let copied = was_recently_copied(ui.ctx(), copy_id);
        let tip = if copied {
            "✓ Kopiert LaTeX til utklippstavlen!".to_string()
        } else {
            format!(
                "Klikk for å kopiere LaTeX (høyreklikk for flere valg)\n{}",
                raw_latex
            )
        };
        let resp = resp.on_hover_text(tip);
        resp.context_menu(|ui| {
            if ui.button("📋 Kopier LaTeX").clicked() {
                copy_with_feedback(ui.ctx(), copy_id, raw_latex.to_string());
                ui.close_menu();
            }
            if ui.button("📝 Kopier som tekst").clicked() {
                copy_with_feedback(ui.ctx(), copy_id, latex_to_unicode(raw_latex));
                ui.close_menu();
            }
        });
    };

    if desired.x + 16.0 > avail_w {
        egui::ScrollArea::horizontal()
            .id_source(("math_disp_scroll", id_salt))
            .show(ui, |ui| {
                paint_equation(ui, &measured, desired, None);
            });
    } else {
        paint_equation(ui, &measured, desired, Some(avail_w));
    }
}

/// Lettvekts syntaksfarging for kodeblokker (Python, Rust, JS/TS, C/C++, Bash, SQL, m.fl.).
fn highlight_code_layout_job(code: &str, lang: &str, font_size: f32) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    job.wrap.max_width = f32::INFINITY;

    let mono = FontId::monospace(font_size);
    let base_fmt = egui::TextFormat {
        font_id: mono.clone(),
        color: Color32::from_rgb(226, 232, 242),
        ..Default::default()
    };
    let comment_fmt = egui::TextFormat {
        font_id: mono.clone(),
        color: Color32::from_rgb(122, 150, 132),
        ..Default::default()
    };
    let string_fmt = egui::TextFormat {
        font_id: mono.clone(),
        color: Color32::from_rgb(226, 186, 128),
        ..Default::default()
    };
    let kw_fmt = egui::TextFormat {
        font_id: mono.clone(),
        color: Color32::from_rgb(190, 150, 248),
        ..Default::default()
    };
    let num_fmt = egui::TextFormat {
        font_id: mono,
        color: Color32::from_rgb(138, 206, 238),
        ..Default::default()
    };

    let lang_l = lang.trim().to_ascii_lowercase();
    let hash_comments = matches!(
        lang_l.as_str(),
        "" | "py" | "python" | "python3" | "sh" | "bash" | "zsh" | "ps1" | "powershell" | "yaml" | "yml" | "toml" | "r"
    );
    let slash_comments = matches!(
        lang_l.as_str(),
        "rs" | "rust" | "c" | "cpp" | "c++" | "h" | "hpp" | "js" | "jsx" | "ts" | "tsx" | "java" | "cs" | "csharp" | "go" | "swift" | "kotlin" | "jsonc"
    );
    let sql_comments = lang_l == "sql";

    for (line_idx, line) in code.split('\n').enumerate() {
        if line_idx > 0 {
            job.append("\n", 0.0, base_fmt.clone());
        }
        let bytes = line.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;
        let mut plain_start = 0usize;

        let flush_plain = |job: &mut egui::text::LayoutJob, s: &str, start: usize, end: usize| {
            if end > start {
                job.append(&s[start..end], 0.0, base_fmt.clone());
            }
        };

        while i < n {
            let b = bytes[i];

            // Linjekommentarer
            if (hash_comments && b == b'#')
                || (slash_comments && b == b'/' && i + 1 < n && bytes[i + 1] == b'/')
                || (sql_comments && b == b'-' && i + 1 < n && bytes[i + 1] == b'-')
            {
                flush_plain(&mut job, line, plain_start, i);
                job.append(&line[i..], 0.0, comment_fmt.clone());
                plain_start = n;
                break;
            }

            // Strenger ("..." eller '...')
            if b == b'"' || b == b'\'' {
                let quote = b;
                let mut j = i + 1;
                while j < n {
                    if bytes[j] == b'\\' && j + 1 < n {
                        j += 2;
                        continue;
                    }
                    if bytes[j] == quote {
                        j += 1;
                        break;
                    }
                    j += 1;
                }
                flush_plain(&mut job, line, plain_start, i);
                job.append(&line[i..j], 0.0, string_fmt.clone());
                i = j;
                plain_start = j;
                continue;
            }

            // Nøkkelord / identifikatorer
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let word = &line[start..i];
                if is_code_keyword(word) {
                    flush_plain(&mut job, line, plain_start, start);
                    job.append(word, 0.0, kw_fmt.clone());
                    plain_start = i;
                }
                continue;
            }

            // Tallkonstanter (ikke del av identifikator)
            if b.is_ascii_digit()
                && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
            {
                let start = i;
                while i < n
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.' || bytes[i] == b'_')
                {
                    i += 1;
                }
                flush_plain(&mut job, line, plain_start, start);
                job.append(&line[start..i], 0.0, num_fmt.clone());
                plain_start = i;
                continue;
            }

            // Hopp over ett UTF-8 tegn trygt
            let ch = line[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
        flush_plain(&mut job, line, plain_start, n);
    }

    job
}

fn is_code_keyword(w: &str) -> bool {
    matches!(
        w,
        "def"
            | "class"
            | "import"
            | "from"
            | "as"
            | "return"
            | "if"
            | "elif"
            | "else"
            | "for"
            | "while"
            | "in"
            | "not"
            | "and"
            | "or"
            | "try"
            | "except"
            | "finally"
            | "raise"
            | "with"
            | "pass"
            | "break"
            | "continue"
            | "yield"
            | "lambda"
            | "None"
            | "True"
            | "False"
            | "fn"
            | "let"
            | "mut"
            | "pub"
            | "struct"
            | "enum"
            | "impl"
            | "trait"
            | "match"
            | "use"
            | "mod"
            | "const"
            | "static"
            | "where"
            | "async"
            | "await"
            | "function"
            | "var"
            | "int"
            | "float"
            | "double"
            | "void"
            | "bool"
            | "char"
            | "auto"
            | "self"
            | "Self"
            | "true"
            | "false"
            | "null"
            | "SELECT"
            | "FROM"
            | "WHERE"
            | "JOIN"
    )
}

/// Handling som kan utløses fra en rendret chat-melding (f.eks. kjøring av Python 3-kodeblokk).
#[derive(Debug, Clone)]
pub enum ChatRenderAction {
    RunPython { code: String },
}

/// Returnerer `true` dersom kodeblokken er Python 3 (eksplisitt språkmerke `python`/`python3`/`py`,
/// eller automatisk gjenkjent som Python 3 når språkmerke mangler).
pub fn is_python_code_block(lang: &str, code: &str) -> bool {
    let l = lang.trim().to_lowercase();
    if matches!(l.as_str(), "python" | "python3" | "py" | "py3") {
        return true;
    }
    if !l.is_empty() {
        return false;
    }
    let trimmed = code.trim();
    if trimmed.is_empty() {
        return false;
    }
    // Unngå Rust / C / C++ / JS / Java-blokker med krøllparentes-syntaks
    if trimmed.contains("fn main(")
        || trimmed.contains("#include")
        || trimmed.contains("public static void")
        || trimmed.contains("console.log(")
    {
        return false;
    }
    let has_def = trimmed.lines().any(|ln| {
        let lt = ln.trim_start();
        lt.starts_with("def ") && lt.ends_with(':')
    });
    let has_py_import = trimmed.lines().any(|ln| {
        let lt = ln.trim_start();
        lt.starts_with("import ") || (lt.starts_with("from ") && lt.contains(" import "))
    });
    let has_py_io = trimmed.contains("print(")
        || trimmed.contains("input(")
        || trimmed.contains("sys.stdin")
        || trimmed.contains("if __name__");
    has_def || (has_py_import && has_py_io) || trimmed.contains("if __name__ == \"__main__\"") || trimmed.contains("if __name__ == '__main__'")
}

/// Tegner en fullbredde kodeblokk med egen topp-linje (språk + «Kjør Python» + «Kopier kode»-knapp),
/// horisontal rulling uten ødelagt innrykk, syntaksfarging og full tekstmerking (drag + Ctrl+A/C).
fn render_code_block(
    ui: &mut egui::Ui,
    lang: &str,
    code: &str,
    block_salt: usize,
    is_streaming: bool,
) -> Option<ChatRenderAction> {
    let avail_w = ui.available_width().max(220.0);
    let code_font_size = (chat_body_font_size(ui) - 1.2).max(12.5);
    let copy_id = ui.make_persistent_id(("code_copy_btn", block_salt));
    let copied = was_recently_copied(ui.ctx(), copy_id);
    let is_python = !is_streaming && is_python_code_block(lang, code);
    let mut action: Option<ChatRenderAction> = None;

    let outer = egui::Frame::none()
        .fill(Color32::from_rgb(18, 20, 26))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(52, 58, 72)))
        .rounding(egui::Rounding::same(6.0))
        .inner_margin(egui::Margin::same(0.0));

    outer.show(ui, |ui| {
        ui.set_min_width(avail_w);
        ui.set_max_width(avail_w);
        ui.spacing_mut().item_spacing.y = 0.0;

        // Topp-linje med språk-merkelapp, «Kopier kode» og «Kjør Python» (ved siden av Kopier!)
        let header_frame = egui::Frame::none()
            .fill(Color32::from_rgb(28, 32, 42))
            .rounding(egui::Rounding {
                nw: 6.0,
                ne: 6.0,
                sw: 0.0,
                se: 0.0,
            })
            .inner_margin(egui::Margin::symmetric(10.0, 5.0));

        header_frame.show(ui, |ui| {
            ui.set_min_width((avail_w - 20.0).max(120.0));
            ui.horizontal(|ui| {
                let badge = if lang.trim().is_empty() {
                    if is_python { "python3" } else { "kode" }
                } else {
                    lang.trim()
                };
                ui.label(
                    egui::RichText::new(badge)
                        .color(Color32::from_rgb(142, 184, 236))
                        .size(12.0)
                        .monospace(),
                );

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let btn_text = if copied {
                        egui::RichText::new("✓ Kopiert!")
                            .color(Color32::from_rgb(100, 235, 145))
                            .size(12.0)
                            .strong()
                    } else {
                        egui::RichText::new("📋 Kopier kode")
                            .color(Color32::from_rgb(218, 226, 238))
                            .size(12.0)
                    };
                    if ui
                        .add(
                            egui::Button::new(btn_text)
                                .fill(Color32::from_rgb(40, 46, 60))
                                .stroke(Stroke::new(0.8_f32, Color32::from_rgb(72, 82, 102)))
                                .rounding(egui::Rounding::same(4.0)),
                        )
                        .on_hover_text("Kopier ren kode uten markdown-merker")
                        .clicked()
                    {
                        copy_with_feedback(ui.ctx(), copy_id, code.to_string());
                    }

                    if is_python {
                        ui.add_space(4.0);
                        let run_text = egui::RichText::new("▶ Kjør Python")
                            .color(Color32::from_rgb(155, 250, 190))
                            .size(12.0)
                            .strong();
                        if ui
                            .add(
                                egui::Button::new(run_text)
                                    .fill(Color32::from_rgb(24, 64, 44))
                                    .stroke(Stroke::new(0.9_f32, Color32::from_rgb(66, 175, 115)))
                                    .rounding(egui::Rounding::same(4.0)),
                            )
                            .on_hover_text(
                                "Kjør denne Python 3-koden med cProfile i eget popup-vindu (kjører i egen tråd med valgfri input)",
                            )
                            .clicked()
                        {
                            action = Some(ChatRenderAction::RunPython {
                                code: code.to_string(),
                            });
                        }
                    }
                });
            });
        });

        // Tynn skillelinje mellom topp-linje og kode
        let sep_rect = ui.allocate_space(Vec2::new(avail_w, 1.0)).1;
        ui.painter().line_segment(
            [sep_rect.left_center(), sep_rect.right_center()],
            Stroke::new(1.0_f32, Color32::from_rgb(46, 52, 66)),
        );

        // Kodekropp med horisontal rulling + full drag-select / Ctrl+A / Ctrl+C
        let body_frame = egui::Frame::none().inner_margin(egui::Margin::symmetric(10.0, 8.0));
        body_frame.show(ui, |ui| {
            let inner_w = (avail_w - 20.0).max(120.0);
            egui::ScrollArea::horizontal()
                .id_source(("code_hscroll", block_salt))
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    let lang_owned = lang.to_string();
                    let mut layouter = |ui: &egui::Ui, s: &str, _wrap_w: f32| {
                        let job = highlight_code_layout_job(s, &lang_owned, code_font_size);
                        ui.fonts(|f| f.layout_job(job))
                    };
                    if is_streaming {
                        let job = highlight_code_layout_job(code, lang, code_font_size);
                        ui.add(egui::Label::new(job).extend().selectable(false));
                    } else {
                        // `&str` gir skrivebeskyttet TextEdit med ekte musemerking, Ctrl+A og Ctrl+C!
                        let mut read_only_slice: &str = code;
                        let rows = code.lines().count().max(1);
                        let resp = ui.add(
                            egui::TextEdit::multiline(&mut read_only_slice)
                                .id_source(("code_edit", block_salt))
                                .frame(false)
                                .desired_width(inner_w)
                                .desired_rows(rows)
                                .layouter(&mut layouter),
                        );
                        resp.context_menu(|ui| {
                            if is_python && ui.button("▶ Kjør Python (cProfile)").clicked() {
                                action = Some(ChatRenderAction::RunPython {
                                    code: code.to_string(),
                                });
                                ui.close_menu();
                            }
                            if ui.button("📋 Kopier all kode").clicked() {
                                copy_with_feedback(ui.ctx(), copy_id, code.to_string());
                                ui.close_menu();
                            }
                        });
                    }
                });
        });
    });

    action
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

fn render_ascii_block(
    ui: &mut egui::Ui,
    text: &str,
    block_salt: usize,
    is_streaming: bool,
) {
    let avail_w = ui.available_width().max(220.0);
    let mono_size = (chat_body_font_size(ui) - 1.2).max(12.5);
    let copy_id = ui.make_persistent_id(("ascii_copy_btn", block_salt));
    let copied = was_recently_copied(ui.ctx(), copy_id);

    let frame = egui::Frame::none()
        .fill(Color32::from_rgb(20, 23, 30))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 64, 80)))
        .rounding(egui::Rounding::same(6.0))
        .inner_margin(egui::Margin::symmetric(10.0, 8.0));

    frame.show(ui, |ui| {
        ui.set_max_width(avail_w);
        ui.horizontal(|ui| {
            let label = if text.contains("+===") || text.lines().any(|l| l.matches('|').count() >= 3) {
                "ASCII-tabell"
            } else {
                "ASCII-rute"
            };
            ui.label(
                egui::RichText::new(label)
                    .size(11.0)
                    .color(Color32::from_rgb(156, 170, 194)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let btn_txt = if copied { "✓ Kopiert" } else { "Kopier" };
                if ui
                    .add(
                        egui::Button::new(egui::RichText::new(btn_txt).size(11.0))
                            .frame(true),
                    )
                    .clicked()
                {
                    copy_with_feedback(ui.ctx(), copy_id, text.to_string());
                }
            });
        });
        ui.add_space(4.0);
        egui::ScrollArea::horizontal()
            .id_source(("ascii_scroll", block_salt))
            .show(ui, |ui| {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(text)
                            .family(FontFamily::Monospace)
                            .size(mono_size)
                            .color(Color32::from_rgb(232, 238, 248)),
                    )
                    .extend()
                    .selectable(!is_streaming),
                );
            });
    });
}

fn has_rich_math_or_code_markup(s: &str) -> bool {
    s.contains('$')
        || s.contains(r"\(")
        || s.contains(r"\[")
        || s.contains(r"\begin{")
        || s.contains("```")
        || s.contains("**")
        || s.contains('*')
        || s.contains('`')
        || s.contains("# ")
        || s.contains("\n- ")
        || s.starts_with("- ")
        || s.contains("\n---")
        || s.contains("+--")
        || s.contains("+==")
        || contains_bare_latex_math_cmd(s)
}

/// Rendrer en hel chat-melding i egui:
/// - Når `render_math == true`: viser LaTeX-formler som rammeløse, grunnlinje-justerte
///   2D matematiske symboler, brøker, integraler, summer, røtter og matriser, samt
///   overskrifter, lister og fullbredde kodeblokker med «Kopier kode»-knapp.
/// - Når `render_math == false`: viser rå LaTeX-tekst uendret, men bevarer ryddige
///   kodeblokker med «Kopier kode»-knapp og merkbar tekst.
pub fn render_chat_message(
    ui: &mut egui::Ui,
    msg: &str,
    render_math: bool,
    streaming_suffix: Option<&str>,
    msg_id: usize,
) -> Option<ChatRenderAction> {
    // Håndter Gemma 4 / resonneringsblokker (`💭 Tenker:\n...\n---\n...`) ryddig og krasjsikkert:
    // - Ferdig resonnering legges i en sammenleggbar seksjon så lange tankerekker ikke gjør UI tregt.
    // - Pågående strømming av veldig lang resonnering viser et kompakt vindu av slutten (60 FPS).
    if let Some(after_hdr) = msg.strip_prefix("💭 Tenker:\n") {
        if let Some(sep_idx) = after_hdr.find("\n---\n") {
            let thought_body = after_hdr[..sep_idx].trim();
            let answer_body = after_hdr[sep_idx + "\n---\n".len()..].trim_start_matches('\n');
            let thought_words = thought_body.split_whitespace().count();
            let default_open = thought_body.len() <= 380;
            let header_lbl = format!("💭 Resonnering ({} ord)", thought_words);

            egui::Frame::none()
                .fill(Color32::from_rgb(20, 23, 30))
                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(46, 54, 70)))
                .rounding(egui::Rounding::same(5.0))
                .inner_margin(egui::Margin::symmetric(8.0, 5.0))
                .show(ui, |ui| {
                    egui::CollapsingHeader::new(
                        egui::RichText::new(header_lbl)
                            .color(Color32::from_rgb(155, 185, 225))
                            .size(13.0)
                            .strong(),
                    )
                    .id_source(("thought_collapse", msg_id))
                    .default_open(default_open)
                    .show(ui, |ui| {
                        let body_size = (chat_body_font_size(ui) - 1.2).max(12.5);
                        if thought_body.len() > 1400 {
                            egui::ScrollArea::vertical()
                                .id_source(("thought_scroll", msg_id))
                                .max_height(240.0)
                                .show(ui, |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(thought_body)
                                                .size(body_size)
                                                .color(Color32::from_rgb(176, 188, 206)),
                                        )
                                        .wrap()
                                        .selectable(true),
                                    );
                                });
                        } else {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(thought_body)
                                        .size(body_size)
                                        .color(Color32::from_rgb(176, 188, 206)),
                                )
                                .wrap()
                                .selectable(true),
                            );
                        }
                    });
                });

            if !answer_body.is_empty() || streaming_suffix.is_some() {
                ui.add_space(6.0);
                return render_chat_message_inner(
                    ui,
                    answer_body,
                    render_math,
                    streaming_suffix,
                    msg_id.wrapping_mul(17).wrapping_add(3),
                );
            }
            return None;
        } else if streaming_suffix.is_some() {
            // Aktivt resonnerende: vis kompakt strømmevisning uten tung 2D-matte på rå tenking
            let body_size = (chat_body_font_size(ui) - 1.0).max(12.5);
            let words = after_hdr.split_whitespace().count();
            let suf = streaming_suffix.unwrap_or("");
            egui::Frame::none()
                .fill(Color32::from_rgb(20, 23, 30))
                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 68, 92)))
                .rounding(egui::Rounding::same(5.0))
                .inner_margin(egui::Margin::symmetric(8.0, 6.0))
                .show(ui, |ui| {
                    ui.colored_label(
                        Color32::from_rgb(145, 195, 245),
                        format!("💭 Resonnerer... ({} ord) {}", words, suf),
                    );
                    let display_slice = if after_hdr.len() > 2600 {
                        let mut start = after_hdr.len() - 2400;
                        while start < after_hdr.len() && !after_hdr.is_char_boundary(start) {
                            start += 1;
                        }
                        format!("…\n{}", &after_hdr[start..])
                    } else {
                        after_hdr.to_string()
                    };
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(display_slice)
                                .size(body_size)
                                .color(Color32::from_rgb(180, 192, 210)),
                        )
                        .wrap()
                        .selectable(false),
                    );
                });
            return None;
        }
    }

    render_chat_message_inner(ui, msg, render_math, streaming_suffix, msg_id)
}

fn render_chat_message_inner(
    ui: &mut egui::Ui,
    msg: &str,
    render_math: bool,
    streaming_suffix: Option<&str>,
    msg_id: usize,
) -> Option<ChatRenderAction> {
    let body_size = chat_body_font_size(ui);
    let is_streaming = streaming_suffix.is_some();
    let mut action: Option<ChatRenderAction> = None;

    if !render_math {
        // Vis rå LaTeX, men gi likevel fullbredde kodeblokker og justerte ASCII-tabeller/-ruter!
        if msg.contains("```") || msg.contains("+--") || msg.contains("+==") {
            let blocks = parse_code_blocks_only(msg);
            let last_idx = blocks.len().saturating_sub(1);
            for (b_idx, block) in blocks.into_iter().enumerate() {
                let is_last = b_idx == last_idx;
                match block {
                    MessageBlock::CodeBlock { lang, code } => {
                        ui.add_space(4.0);
                        if let Some(a) = render_code_block(
                            ui,
                            &lang,
                            &code,
                            msg_id.wrapping_mul(1009) ^ b_idx,
                            is_streaming,
                        ) {
                            action = Some(a);
                        }
                        ui.add_space(5.0);
                    }
                    MessageBlock::AsciiBlock(ascii_txt) => {
                        ui.add_space(4.0);
                        render_ascii_block(
                            ui,
                            &ascii_txt,
                            msg_id.wrapping_mul(1009) ^ b_idx,
                            is_streaming,
                        );
                        ui.add_space(5.0);
                    }
                    MessageBlock::Paragraph(spans) => {
                        let raw_txt = spans_to_markdown_text(&spans);
                        let display = if is_last {
                            if let Some(suf) = streaming_suffix {
                                format!("{} {}", raw_txt, suf)
                            } else {
                                raw_txt
                            }
                        } else {
                            raw_txt
                        };
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(display)
                                    .size(body_size)
                                    .color(Color32::from_rgb(236, 240, 246)),
                            )
                            .wrap()
                            .selectable(!is_streaming),
                        );
                        if !is_last {
                            ui.add_space(4.0);
                        }
                    }
                    _ => {}
                }
            }
            return action;
        }

        let display = if let Some(suf) = streaming_suffix {
            format!("{} {}", msg, suf)
        } else {
            msg.to_string()
        };
        ui.add(
            egui::Label::new(
                egui::RichText::new(display)
                    .size(body_size)
                    .color(Color32::from_rgb(236, 240, 246)),
            )
            .wrap()
            .selectable(!is_streaming),
        );
        return None;
    }

    if !has_rich_math_or_code_markup(msg) {
        let display = if let Some(suf) = streaming_suffix {
            format!("{} {}", msg, suf)
        } else {
            msg.to_string()
        };
        ui.add(
            egui::Label::new(
                egui::RichText::new(display)
                    .size(body_size)
                    .color(Color32::from_rgb(236, 240, 246)),
            )
            .wrap()
            .selectable(!is_streaming),
        );
        return None;
    }

    let blocks = parse_message_blocks(msg);
    if blocks.is_empty() {
        if let Some(suf) = streaming_suffix {
            ui.label(egui::RichText::new(suf).size(body_size).color(Color32::WHITE));
        }
        return None;
    }

    let last_idx = blocks.len().saturating_sub(1);
    for (b_idx, block) in blocks.into_iter().enumerate() {
        let is_last_block = b_idx == last_idx;
        let block_salt = msg_id.wrapping_mul(997) ^ b_idx.wrapping_mul(31);
        match block {
            MessageBlock::CodeBlock { lang, code } => {
                ui.add_space(4.0);
                if let Some(a) = render_code_block(ui, &lang, &code, block_salt, is_streaming) {
                    action = Some(a);
                }
                ui.add_space(6.0);
                if is_last_block {
                    if let Some(suf) = streaming_suffix {
                        ui.label(egui::RichText::new(suf).color(Color32::from_rgb(255, 215, 0)));
                    }
                }
            }

            MessageBlock::AsciiBlock(ascii_txt) => {
                ui.add_space(4.0);
                render_ascii_block(ui, &ascii_txt, block_salt, is_streaming);
                ui.add_space(6.0);
                if is_last_block {
                    if let Some(suf) = streaming_suffix {
                        ui.label(egui::RichText::new(suf).color(Color32::from_rgb(255, 215, 0)));
                    }
                }
            }

            MessageBlock::DisplayMath { raw_latex } => {
                ui.add_space(6.0);
                render_display_math_block(ui, &raw_latex, block_salt);
                ui.add_space(6.0);
                if is_last_block {
                    if let Some(suf) = streaming_suffix {
                        ui.label(egui::RichText::new(suf).color(Color32::from_rgb(255, 215, 0)));
                    }
                }
            }

            MessageBlock::Rule => {
                ui.add_space(4.0);
                ui.separator();
                ui.add_space(4.0);
            }

            MessageBlock::Heading { level, spans } => {
                if b_idx > 0 {
                    ui.add_space(6.0);
                }
                let scale = match level {
                    1 => 1.30,
                    2 => 1.18,
                    3 => 1.09,
                    _ => 1.03,
                };
                let heading_size = body_size * scale;
                render_inline_spans_block(
                    ui,
                    &spans,
                    heading_size,
                    true,
                    if is_last_block { streaming_suffix } else { None },
                    block_salt,
                );
                ui.add_space(3.0);
            }

            MessageBlock::Paragraph(spans) => {
                render_inline_spans_block(
                    ui,
                    &spans,
                    body_size,
                    false,
                    if is_last_block { streaming_suffix } else { None },
                    block_salt,
                );
                if !is_last_block {
                    ui.add_space(6.0);
                }
            }
        }
    }

    action
}

fn render_inline_spans_block(
    ui: &mut egui::Ui,
    spans: &[InlineSpan],
    base_size: f32,
    is_heading: bool,
    streaming_suffix: Option<&str>,
    block_salt: usize,
) {
    let parsed_inline: Vec<(InlineSpan, Option<MathNode>)> = spans
        .iter()
        .cloned()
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

    let is_streaming = streaming_suffix.is_some();

    if !has_2d_inline {
        let mut job = egui::text::LayoutJob::default();
        let text_color = if is_heading {
            Color32::WHITE
        } else {
            Color32::from_rgb(232, 237, 244)
        };
        let normal_fmt = egui::TextFormat {
            font_id: FontId::proportional(base_size),
            color: text_color,
            ..Default::default()
        };
        let bold_fmt = egui::TextFormat {
            font_id: FontId::proportional(base_size),
            color: Color32::WHITE,
            extra_letter_spacing: 0.25,
            ..Default::default()
        };
        let italic_fmt = egui::TextFormat {
            font_id: FontId::proportional(base_size),
            color: Color32::from_rgb(225, 234, 246),
            italics: true,
            ..Default::default()
        };
        let code_fmt = egui::TextFormat {
            font_id: FontId::monospace((base_size - 1.0).max(12.0)),
            color: Color32::from_rgb(178, 224, 255),
            background: Color32::from_rgb(36, 42, 54),
            ..Default::default()
        };
        let math_fmt = egui::TextFormat {
            font_id: FontId::new(base_size * 1.03, math_font_family()),
            color: Color32::from_rgb(238, 245, 255),
            ..Default::default()
        };

        for (idx, (sp, ast_opt)) in parsed_inline.iter().enumerate() {
            match sp {
                InlineSpan::Text(t) => {
                    // Fjern tilfeldig løst mellomrom rett etter matte før punktum/komma (f.eks. "$x$ .")
                    let cleaned = if idx > 0
                        && matches!(parsed_inline[idx - 1].0, InlineSpan::InlineMath { .. })
                    {
                        trim_stray_space_before_punct(t)
                    } else {
                        t.as_str()
                    };
                    let fmt = if is_heading {
                        bold_fmt.clone()
                    } else {
                        normal_fmt.clone()
                    };
                    job.append(cleaned, 0.0, fmt);
                }
                InlineSpan::Bold(t) => job.append(t, 0.0, bold_fmt.clone()),
                InlineSpan::Italic(t) => job.append(t, 0.0, italic_fmt.clone()),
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

        if let Some(suf) = streaming_suffix {
            job.append(&format!(" {}", suf), 0.0, normal_fmt);
        }

        let resp = ui.add(
            egui::Label::new(job)
                .wrap()
                .selectable(!is_streaming),
        );
        if !is_streaming {
            let para_id = ui.make_persistent_id(("para_ctx", block_salt));
            resp.context_menu(|ui| {
                if ui.button("📋 Kopier avsnitt").clicked() {
                    copy_with_feedback(ui.ctx(), para_id, spans_to_markdown_text(spans));
                    ui.close_menu();
                }
                if ui.button("📝 Kopier som ren tekst").clicked() {
                    copy_with_feedback(ui.ctx(), para_id, spans_to_plain_text(spans));
                    ui.close_menu();
                }
            });
        }
    } else {
        render_paragraph_with_2d_inline(
            ui,
            spans,
            &parsed_inline,
            base_size,
            is_heading,
            streaming_suffix,
            block_salt,
        );
    }
}

fn is_closing_punct_char(c: char) -> bool {
    matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '»' | '”')
}

fn is_opening_punct_char(c: char) -> bool {
    matches!(c, '(' | '[' | '«' | '“')
}

/// Fjerner et enkelt feilplassert mellomrom mellom inline-matte og tegnsetting (f.eks. `$x$ .` -> `$x$.`),
/// men bevarer ellipse (`...`) og vanlig tekst.
fn trim_stray_space_before_punct(s: &str) -> &str {
    if let Some(after_sp) = s.strip_prefix(' ') {
        if let Some(first) = after_sp.chars().next() {
            if is_closing_punct_char(first) && !after_sp.starts_with("...") {
                return after_sp;
            }
        }
    }
    s
}

#[derive(Clone, Copy)]
enum InlineRunStyle {
    Normal,
    Bold,
    Italic,
    InlineCode,
    SimpleMath,
}

enum InlineAtom {
    Text {
        text: String,
        style: InlineRunStyle,
        width: f32,
        is_space: bool,
    },
    Math2D {
        raw_latex: String,
        measured: Measured,
        pad_l: f32,
        pad_r: f32,
    },
}

impl InlineAtom {
    fn total_width(&self) -> f32 {
        match self {
            InlineAtom::Text { width, .. } => *width,
            InlineAtom::Math2D {
                measured,
                pad_l,
                pad_r,
                ..
            } => measured.width + *pad_l + *pad_r,
        }
    }

    fn is_space(&self) -> bool {
        matches!(self, InlineAtom::Text { is_space: true, .. })
    }
}

enum LineSegment {
    TextRun {
        job: egui::text::LayoutJob,
        galley: Arc<egui::Galley>,
        ascent: f32,
        descent: f32,
        width: f32,
    },
    Math2D {
        raw_latex: String,
        measured: Measured,
        pad_l: f32,
        pad_r: f32,
    },
}

fn make_inline_text_format(
    style: InlineRunStyle,
    base_size: f32,
    is_heading: bool,
) -> egui::TextFormat {
    match style {
        InlineRunStyle::Normal => egui::TextFormat {
            font_id: FontId::proportional(base_size),
            color: if is_heading {
                Color32::WHITE
            } else {
                Color32::from_rgb(232, 237, 244)
            },
            extra_letter_spacing: if is_heading { 0.25 } else { 0.0 },
            ..Default::default()
        },
        InlineRunStyle::Bold => egui::TextFormat {
            font_id: FontId::proportional(base_size),
            color: Color32::WHITE,
            extra_letter_spacing: 0.25,
            ..Default::default()
        },
        InlineRunStyle::Italic => egui::TextFormat {
            font_id: FontId::proportional(base_size),
            color: Color32::from_rgb(225, 234, 246),
            italics: true,
            ..Default::default()
        },
        InlineRunStyle::InlineCode => egui::TextFormat {
            font_id: FontId::monospace((base_size - 1.0).max(12.0)),
            color: Color32::from_rgb(178, 224, 255),
            background: Color32::from_rgb(36, 42, 54),
            ..Default::default()
        },
        InlineRunStyle::SimpleMath => egui::TextFormat {
            font_id: FontId::new(base_size * 1.03, math_font_family()),
            color: Color32::from_rgb(238, 245, 255),
            ..Default::default()
        },
    }
}

/// Deler tekst i alternerende (ikke-mellomrom, mellomrom) deler, slik at tegnsetting
/// rett etter inline-matte forblir uløselig festet til matten uten linjebrudd eller glippe.
fn split_words_and_spaces(s: &str) -> Vec<(&str, bool)> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        let is_sp = bytes[i] == b' ' || bytes[i] == b'\t';
        let start = i;
        if is_sp {
            while i < n && (bytes[i] == b' ' || bytes[i] == b'\t') {
                i += 1;
            }
        } else {
            while i < n && bytes[i] != b' ' && bytes[i] != b'\t' {
                let ch = s[i..].chars().next().unwrap();
                i += ch.len_utf8();
            }
        }
        out.push((&s[start..i], is_sp));
    }
    out
}

/// Tegner et avsnitt med 2D inline-matte (f.eks. `$\frac{s\sqrt{2}}{2}$`, `$2R > s\sqrt{2}$`)
/// med eksakt sub-piksel grunnlinje-justering mellom brødtekst, tegnsetting og 2D-matte,
/// stram tegnsetting uten flytende punktum, og sammenhengende merkbar tekst mellom formlene!
fn render_paragraph_with_2d_inline(
    ui: &mut egui::Ui,
    original_spans: &[InlineSpan],
    parsed_inline: &[(InlineSpan, Option<MathNode>)],
    base_size: f32,
    is_heading: bool,
    streaming_suffix: Option<&str>,
    block_salt: usize,
) {
    let avail_w = ui.available_width().max(120.0);
    let is_streaming = streaming_suffix.is_some();
    let inline_math_size = base_size * 1.03;
    let math_color = Color32::from_rgb(238, 245, 255);

    // Mål eksakte brødtekst-metrikker for minimum linjehøyde og grunnlinje
    let body_probe = ui.painter().layout_no_wrap(
        "Hg".to_string(),
        FontId::proportional(base_size),
        Color32::WHITE,
    );
    let body_h = body_probe.size().y;
    let body_ascent = galley_baseline_y(&body_probe, 0.78);
    let body_descent = (body_h - body_ascent).max(2.0);

    // 1. Del opp på eksplisitte `\n` i tekst-spans
    let mut hard_lines: Vec<Vec<(InlineSpan, Option<MathNode>)>> = vec![Vec::new()];
    for (sp, ast) in parsed_inline {
        if let InlineSpan::Text(t) = sp {
            let mut parts = t.split('\n').peekable();
            while let Some(part) = parts.next() {
                if !part.is_empty() {
                    hard_lines
                        .last_mut()
                        .unwrap()
                        .push((InlineSpan::Text(part.to_string()), None));
                }
                if parts.peek().is_some() {
                    hard_lines.push(Vec::new());
                }
            }
        } else {
            hard_lines.last_mut().unwrap().push((sp.clone(), ast.clone()));
        }
    }

    let last_hard_idx = hard_lines.len().saturating_sub(1);
    let mut visual_line_counter = 0usize;

    for (h_idx, line_spans) in hard_lines.into_iter().enumerate() {
        // 2. Konverter til målte InlineAtom-elementer
        let mut atoms: Vec<InlineAtom> = Vec::new();
        for (s_idx, (sp, ast_opt)) in line_spans.iter().enumerate() {
            match sp {
                InlineSpan::Text(t) => {
                    let cleaned = if s_idx > 0
                        && matches!(line_spans[s_idx - 1].0, InlineSpan::InlineMath { .. })
                    {
                        trim_stray_space_before_punct(t)
                    } else {
                        t.as_str()
                    };
                    let fmt = make_inline_text_format(InlineRunStyle::Normal, base_size, is_heading);
                    for (tok, is_sp) in split_words_and_spaces(cleaned) {
                        let w = measure_text_width(ui, tok, &fmt);
                        atoms.push(InlineAtom::Text {
                            text: tok.to_string(),
                            style: InlineRunStyle::Normal,
                            width: w,
                            is_space: is_sp,
                        });
                    }
                }
                InlineSpan::Bold(t) => {
                    let fmt = make_inline_text_format(InlineRunStyle::Bold, base_size, is_heading);
                    for (tok, is_sp) in split_words_and_spaces(t) {
                        let w = measure_text_width(ui, tok, &fmt);
                        atoms.push(InlineAtom::Text {
                            text: tok.to_string(),
                            style: InlineRunStyle::Bold,
                            width: w,
                            is_space: is_sp,
                        });
                    }
                }
                InlineSpan::Italic(t) => {
                    let fmt = make_inline_text_format(InlineRunStyle::Italic, base_size, is_heading);
                    for (tok, is_sp) in split_words_and_spaces(t) {
                        let w = measure_text_width(ui, tok, &fmt);
                        atoms.push(InlineAtom::Text {
                            text: tok.to_string(),
                            style: InlineRunStyle::Italic,
                            width: w,
                            is_space: is_sp,
                        });
                    }
                }
                InlineSpan::InlineCode(c) => {
                    let txt = format!(" {} ", c);
                    let fmt =
                        make_inline_text_format(InlineRunStyle::InlineCode, base_size, is_heading);
                    let w = measure_text_width(ui, &txt, &fmt);
                    atoms.push(InlineAtom::Text {
                        text: txt,
                        style: InlineRunStyle::InlineCode,
                        width: w,
                        is_space: false,
                    });
                }
                InlineSpan::InlineMath { raw_latex } => {
                    let ast = ast_opt
                        .clone()
                        .unwrap_or_else(|| parse_latex_math(raw_latex));
                    if needs_2d_rendering(&ast) {
                        let measured = measure_node(
                            ui.painter(),
                            &ast,
                            inline_math_size,
                            false,
                            MathStyle::Normal,
                            math_color,
                        );
                        atoms.push(InlineAtom::Math2D {
                            raw_latex: raw_latex.clone(),
                            measured,
                            pad_l: 1.5,
                            pad_r: 1.5,
                        });
                    } else {
                        let uni = collapse_spaces(&math_node_to_styled_unicode(
                            &ast,
                            MathStyle::Normal,
                        ));
                        let fmt = make_inline_text_format(
                            InlineRunStyle::SimpleMath,
                            base_size,
                            is_heading,
                        );
                        let w = measure_text_width(ui, &uni, &fmt);
                        atoms.push(InlineAtom::Text {
                            text: uni,
                            style: InlineRunStyle::SimpleMath,
                            width: w,
                            is_space: false,
                        });
                    }
                }
            }
        }

        if h_idx == last_hard_idx {
            if let Some(suf) = streaming_suffix {
                let txt = format!(" {}", suf);
                let fmt = make_inline_text_format(InlineRunStyle::Normal, base_size, is_heading);
                let w = measure_text_width(ui, &txt, &fmt);
                atoms.push(InlineAtom::Text {
                    text: txt,
                    style: InlineRunStyle::Normal,
                    width: w,
                    is_space: false,
                });
            }
        }

        // Juster tight padding rundt 2D-matte inntil tegnsetting (ingen glippe før `.`, `,`, `)`)
        for idx in 0..atoms.len() {
            let prev_is_open_punct = idx > 0
                && matches!(
                    &atoms[idx - 1],
                    InlineAtom::Text { text, .. }
                        if text.chars().last().map(is_opening_punct_char).unwrap_or(false)
                );
            let next_is_close_punct = idx + 1 < atoms.len()
                && matches!(
                    &atoms[idx + 1],
                    InlineAtom::Text { text, .. }
                        if text.chars().next().map(is_closing_punct_char).unwrap_or(false)
                );
            if let InlineAtom::Math2D { pad_l, pad_r, .. } = &mut atoms[idx] {
                if prev_is_open_punct {
                    *pad_l = 0.0;
                }
                if next_is_close_punct {
                    *pad_r = 0.0;
                }
            }
        }

        // 3. Grupper i udelelige ord/matte+tegnsetting-klynger for ren linjebryting
        let mut clusters: Vec<Vec<InlineAtom>> = Vec::new();
        for atom in atoms {
            if atom.is_space() {
                clusters.push(vec![atom]);
            } else {
                let attach_to_prev = clusters
                    .last()
                    .and_then(|c| c.last())
                    .map(|prev| !prev.is_space())
                    .unwrap_or(false);
                if attach_to_prev {
                    clusters.last_mut().unwrap().push(atom);
                } else {
                    clusters.push(vec![atom]);
                }
            }
        }

        // 4. Bryt klynger inn i visuelle linjer som passer innenfor `avail_w`
        let mut visual_lines: Vec<Vec<InlineAtom>> = vec![Vec::new()];
        let mut cur_w = 0.0f32;
        for cluster in clusters {
            let is_space_cluster = cluster.len() == 1 && cluster[0].is_space();
            let cw: f32 = cluster.iter().map(InlineAtom::total_width).sum();

            if visual_lines.last().unwrap().is_empty() {
                // Hopp over ledende mellomrom på en ombrutt fortsettelseslinje
                if is_space_cluster && visual_lines.len() > 1 {
                    continue;
                }
                cur_w = cw;
                visual_lines.last_mut().unwrap().extend(cluster);
            } else if is_space_cluster {
                cur_w += cw;
                visual_lines.last_mut().unwrap().extend(cluster);
            } else if cur_w + cw <= avail_w + 1.0 {
                cur_w += cw;
                visual_lines.last_mut().unwrap().extend(cluster);
            } else {
                // Fjern avsluttende mellomrom på forrige linje og start ny linje
                while visual_lines
                    .last()
                    .and_then(|l| l.last())
                    .map(InlineAtom::is_space)
                    .unwrap_or(false)
                {
                    visual_lines.last_mut().unwrap().pop();
                }
                cur_w = cw;
                visual_lines.push(cluster);
            }
        }

        // 5. Slå sammen tilstøtende tekst-atomer på hver visuell linje og tegn på eksakt grunnlinje!
        let n_vlines = visual_lines.len();
        for (vi, vline) in visual_lines.into_iter().enumerate() {
            let mut segments: Vec<LineSegment> = Vec::new();
            let mut pending_text: Vec<(String, InlineRunStyle)> = Vec::new();

            let flush_text_run = |ui: &egui::Ui,
                                  pending: &mut Vec<(String, InlineRunStyle)>,
                                  out: &mut Vec<LineSegment>| {
                if pending.is_empty() {
                    return;
                }
                let mut job = egui::text::LayoutJob::default();
                job.wrap.max_width = f32::INFINITY;
                job.break_on_newline = false;
                for (txt, st) in pending.drain(..) {
                    let fmt = make_inline_text_format(st, base_size, is_heading);
                    job.append(&txt, 0.0, fmt);
                }
                let galley = ui.fonts(|f| f.layout_job(job.clone()));
                let ascent = galley_baseline_y(&galley, 0.78);
                let descent = (galley.size().y - ascent).max(0.0);
                let width = galley.size().x;
                out.push(LineSegment::TextRun {
                    job,
                    galley,
                    ascent,
                    descent,
                    width,
                });
            };

            for atom in vline {
                match atom {
                    InlineAtom::Text { text, style, .. } => {
                        pending_text.push((text, style));
                    }
                    InlineAtom::Math2D {
                        raw_latex,
                        measured,
                        pad_l,
                        pad_r,
                    } => {
                        flush_text_run(ui, &mut pending_text, &mut segments);
                        segments.push(LineSegment::Math2D {
                            raw_latex,
                            measured,
                            pad_l,
                            pad_r,
                        });
                    }
                }
            }
            flush_text_run(ui, &mut pending_text, &mut segments);

            let mut line_ascent = body_ascent;
            let mut line_descent = body_descent;
            for seg in &segments {
                match seg {
                    LineSegment::TextRun {
                        ascent, descent, ..
                    } => {
                        line_ascent = line_ascent.max(*ascent);
                        line_descent = line_descent.max(*descent);
                    }
                    LineSegment::Math2D { measured, .. } => {
                        line_ascent = line_ascent.max(measured.ascent);
                        line_descent = line_descent.max(measured.descent);
                    }
                }
            }

            let line_h = (line_ascent + line_descent).max(body_h);
            let line_top_left = ui.cursor().min;
            let line_rect = egui::Rect::from_min_size(line_top_left, Vec2::new(avail_w, line_h));
            let vline_salt = block_salt
                .wrapping_mul(131)
                .wrapping_add(visual_line_counter);
            visual_line_counter += 1;

            ui.allocate_ui_at_rect(line_rect, |line_ui| {
                line_ui.set_min_size(Vec2::new(avail_w, line_h));
                let baseline_y = line_rect.top() + line_ascent;
                let mut cur_x = line_rect.left();

                for (seg_idx, seg) in segments.into_iter().enumerate() {
                    match seg {
                        LineSegment::TextRun {
                            job,
                            galley,
                            ascent,
                            width,
                            ..
                        } => {
                            let top_y = baseline_y - ascent;
                            if is_streaming {
                                line_ui
                                    .painter()
                                    .galley(Pos2::new(cur_x, top_y), galley, Color32::WHITE);
                            } else {
                                let seg_rect = egui::Rect::from_min_size(
                                    Pos2::new(cur_x, top_y),
                                    Vec2::new(width.max(1.0), galley.size().y.max(1.0)),
                                );
                                let lbl_resp = line_ui
                                    .allocate_ui_at_rect(seg_rect, |seg_ui| {
                                        seg_ui.spacing_mut().item_spacing = Vec2::ZERO;
                                        seg_ui.add(
                                            egui::Label::new(job).extend().selectable(true),
                                        )
                                    })
                                    .inner;
                                let para_id =
                                    line_ui.make_persistent_id(("para2d_ctx", block_salt));
                                lbl_resp.context_menu(|ui| {
                                    if ui.button("📋 Kopier avsnitt (LaTeX)").clicked() {
                                        copy_with_feedback(
                                            ui.ctx(),
                                            para_id,
                                            spans_to_markdown_text(original_spans),
                                        );
                                        ui.close_menu();
                                    }
                                    if ui.button("📝 Kopier avsnitt (ren tekst)").clicked() {
                                        copy_with_feedback(
                                            ui.ctx(),
                                            para_id,
                                            spans_to_plain_text(original_spans),
                                        );
                                        ui.close_menu();
                                    }
                                });
                            }
                            cur_x += width;
                        }
                        LineSegment::Math2D {
                            raw_latex,
                            measured,
                            pad_l,
                            pad_r,
                        } => {
                            let total_w = pad_l + measured.width + pad_r;
                            let math_rect = egui::Rect::from_min_size(
                                Pos2::new(cur_x, baseline_y - measured.ascent),
                                Vec2::new(total_w, measured.height()),
                            );
                            let math_id = line_ui.make_persistent_id((
                                "inline_math2d",
                                vline_salt,
                                seg_idx,
                            ));
                            let resp = line_ui.interact(math_rect, math_id, egui::Sense::click());
                            paint_measured(
                                line_ui.painter(),
                                &measured,
                                cur_x + pad_l,
                                baseline_y,
                                math_color,
                            );
                            if resp.hovered() {
                                line_ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                            }
                            if resp.clicked() {
                                copy_with_feedback(line_ui.ctx(), math_id, raw_latex.clone());
                            }
                            let copied = was_recently_copied(line_ui.ctx(), math_id);
                            let tip = if copied {
                                "✓ Kopiert LaTeX!".to_string()
                            } else {
                                format!(
                                    "Klikk for å kopiere LaTeX (høyreklikk for flere valg): {}",
                                    raw_latex
                                )
                            };
                            let resp = resp.on_hover_text(tip);
                            resp.context_menu(|ui| {
                                if ui.button("📋 Kopier LaTeX").clicked() {
                                    copy_with_feedback(ui.ctx(), math_id, raw_latex.clone());
                                    ui.close_menu();
                                }
                                if ui.button("📝 Kopier som tekst").clicked() {
                                    copy_with_feedback(
                                        ui.ctx(),
                                        math_id,
                                        latex_to_unicode(&raw_latex),
                                    );
                                    ui.close_menu();
                                }
                                ui.separator();
                                if ui.button("📋 Kopier hele avsnittet").clicked() {
                                    copy_with_feedback(
                                        ui.ctx(),
                                        math_id,
                                        spans_to_markdown_text(original_spans),
                                    );
                                    ui.close_menu();
                                }
                            });
                            cur_x += total_w;
                        }
                    }
                }
            });

            // Behagelig linjeavstand når linjen inneholder høye 2D-brøker/røtter
            if vi + 1 < n_vlines || h_idx < last_hard_idx {
                let extra = if line_h > body_h + 3.0 { 3.5 } else { 1.0 };
                ui.add_space(extra);
            }
        }
    }
}

fn measure_text_width(ui: &egui::Ui, text: &str, fmt: &egui::TextFormat) -> f32 {
    let mut job = egui::text::LayoutJob::default();
    job.wrap.max_width = f32::INFINITY;
    job.break_on_newline = false;
    job.append(text, 0.0, fmt.clone());
    ui.fonts(|f| f.layout_job(job)).size().x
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
