//! Lokal SQLite chat-logg database, trådadministrasjon, dynamisk oppsummeringsbudsjett-algoritme
//! og gjenopptakelse ved avbrudd / krasj.
//!
//! - Lagrer hver samtale i egne adskilte chattråder (`threads` + `messages`) lokalt i SQLite (WAL-modus).
//! - Kjører `compute_summary_budget` for HVER melding som skrives ut (bruker, strømmings-sjekkpunkt,
//!   ferdig svar, avbrudd) for å beregne nøyaktig hvor stor en oppsummering som siste melding må være
//!   for denne tråden og aktiv modell/kontekstgrense.
//! - Genererer oppsummering som siste melding KUN ved avbrudd (brukeravbrudd, feil, grense eller krasj),
//!   og ALDRI når svaret fullføres normalt.

use crate::chat_template::{strip_thinking_blocks, ChatMessage};
use anyhow::{anyhow, Result};
use rusqlite::{params, Connection, OptionalExtension};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

// ============================================================================
// 1. DATATYPER
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageStatus {
    Streaming,
    Completed,
    Interrupted,
    Error,
    Summary,
}

impl MessageStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Streaming => "streaming",
            Self::Completed => "completed",
            Self::Interrupted => "interrupted",
            Self::Error => "error",
            Self::Summary => "summary",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s {
            "streaming" => Self::Streaming,
            "interrupted" => Self::Interrupted,
            "error" => Self::Error,
            "summary" => Self::Summary,
            _ => Self::Completed,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StoredMessage {
    pub id: i64,
    #[allow(dead_code)]
    pub thread_id: i64,
    #[allow(dead_code)]
    pub seq: i64,
    pub sender: String,
    pub content: String,
    pub status: MessageStatus,
    pub estimated_tokens: usize,
    #[allow(dead_code)]
    pub created_at: i64,
    #[allow(dead_code)]
    pub updated_at: i64,
}

#[derive(Debug, Clone)]
pub struct ThreadSummaryRow {
    pub id: i64,
    pub title: String,
    #[allow(dead_code)]
    pub created_at: i64,
    pub updated_at: i64,
    pub system_prompt: String,
    pub model_name: String,
    pub interrupted: bool,
    pub summary_text: Option<String>,
    pub summary_budget_tokens: usize,
    pub summary_budget_reason: String,
    pub message_count: usize,
    pub last_preview: String,
}

#[derive(Debug, Clone)]
pub struct SummarySizingContext {
    pub effective_ctx_limit: usize,
    pub max_gen_tokens: usize,
    pub is_hybrid_cpu_heavy: bool,
    pub is_interrupted: bool,
    #[allow(dead_code)]
    pub active_model_name: String,
}

impl Default for SummarySizingContext {
    fn default() -> Self {
        Self {
            effective_ctx_limit: 8192,
            max_gen_tokens: 800,
            is_hybrid_cpu_heavy: false,
            is_interrupted: false,
            active_model_name: String::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SummaryBudget {
    pub target_tokens: usize,
    pub min_tokens: usize,
    pub max_tokens: usize,
    pub target_words: usize,
    pub total_thread_tokens: usize,
    pub code_tokens: usize,
    pub math_tokens: usize,
    pub thought_tokens: usize,
    pub unclosed_anchor_bonus: usize,
    pub effective_ctx_limit: usize,
    /// True KUN når siste svar er avbrutt/ufullstendig – på fullførte svar trengs ingen oppsummering.
    pub summary_needed_now: bool,
    pub reason: String,
}

impl SummaryBudget {
    pub fn compact_badge(&self) -> String {
        if self.summary_needed_now {
            format!(
                "Oppsummering kreves: ~{} tok (~{} ord)",
                self.target_tokens, self.target_words
            )
        } else {
            format!(
                "Oppsummeringsbudsjett: ~{} tok ({}–{} tok • tråd ~{} tok)",
                self.target_tokens, self.min_tokens, self.max_tokens, self.total_thread_tokens
            )
        }
    }

    pub fn detailed_tooltip(&self) -> String {
        format!(
            "Beregnet automatisk ved siste melding:\n{}\n\
             • Innhold: tråd ~{} tok (kode {}, matte {}, tanke {})\n\
             • Anker-bonus for uferdig blokk: +{} tok • Kontekstgrense: {} tok\n\
             (Oppsummering genereres KUN ved avbrudd – aldri ved fullført svar.)",
            self.reason,
            self.total_thread_tokens,
            self.code_tokens,
            self.math_tokens,
            self.thought_tokens,
            self.unclosed_anchor_bonus,
            self.effective_ctx_limit
        )
    }
}

// ============================================================================
// 2. TOKEN-ESTIMERING & DYNAMISK OPPSUMMERINGSBUDSJETT-ALGORITME
// ============================================================================

/// Kalibrert hurtig-estimator for tokens (tilpasset Gemma 4 262k SentencePiece + BPE for norsk,
/// kode og LaTeX-matematikk) uten å kreve låsing av tokenizeren.
pub fn estimate_tokens(text: &str) -> usize {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let mut char_count = 0usize;
    let mut symbol_count = 0usize;
    let mut whitespace_words = 0usize;
    let mut in_word = false;

    for c in trimmed.chars() {
        char_count += 1;
        if c.is_whitespace() {
            in_word = false;
        } else {
            if !in_word {
                whitespace_words += 1;
                in_word = true;
            }
            if matches!(
                c,
                '{' | '}' | '(' | ')' | '[' | ']' | ';' | '=' | '<' | '>' | '\\' | '$' | '_' | '^' | '/' | '*' | '+' | '-'
            ) {
                symbol_count += 1;
            }
        }
    }

    let sym_density = (symbol_count as f64) / (char_count.max(1) as f64);
    let chars_per_tok = if sym_density > 0.12 {
        2.85
    } else if sym_density > 0.05 {
        3.25
    } else {
        3.75
    };
    let by_chars = ((char_count as f64) / chars_per_tok).ceil() as usize;
    let by_words = ((whitespace_words as f64) * 1.28).ceil() as usize;
    by_chars.max(by_words).max(1)
}

#[derive(Default)]
struct ContentBreakdown {
    prose_tokens: usize,
    code_tokens: usize,
    math_tokens: usize,
    thought_tokens: usize,
    has_unclosed_code: bool,
    has_unclosed_math: bool,
    has_unclosed_thought: bool,
    has_cutoff_tail: bool,
}

fn analyze_message_content(text: &str, check_unclosed: bool) -> ContentBreakdown {
    let mut b = ContentBreakdown::default();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return b;
    }

    // 1. Skill ut eventuell Gemma 4 / Qwen tenkeblokk først
    let body_slice: &str = if let Some(after_hdr) = trimmed.strip_prefix("💭 Tenker:\n") {
        if let Some(sep_idx) = after_hdr.find("\n---\n") {
            let thought = &after_hdr[..sep_idx];
            b.thought_tokens += estimate_tokens(thought);
            &after_hdr[sep_idx + "\n---\n".len()..]
        } else {
            b.thought_tokens += estimate_tokens(after_hdr);
            if check_unclosed {
                b.has_unclosed_thought = true;
            }
            ""
        }
    } else if let Some(t_start) = trimmed.find("<think>") {
        if let Some(t_end) = trimmed[t_start..].find("</think>") {
            let inner = &trimmed[t_start + 7..t_start + t_end];
            b.thought_tokens += estimate_tokens(inner);
            &trimmed[t_start + t_end + 8..]
        } else {
            b.thought_tokens += estimate_tokens(&trimmed[t_start + 7..]);
            if check_unclosed {
                b.has_unclosed_thought = true;
            }
            &trimmed[..t_start]
        }
    } else {
        trimmed
    };

    // 2. Tell kodeblokker (```...```) og gjenværende prosa/matte
    let mut in_code = false;
    let mut code_buf = String::new();
    let mut rest_buf = String::new();

    for line in body_slice.lines() {
        let lt = line.trim_start();
        if lt.starts_with("```") {
            in_code = !in_code;
            continue;
        }
        if in_code {
            code_buf.push_str(line);
            code_buf.push('\n');
        } else {
            rest_buf.push_str(line);
            rest_buf.push('\n');
        }
    }

    if check_unclosed && in_code {
        b.has_unclosed_code = true;
    }
    b.code_tokens += estimate_tokens(&code_buf);

    // 3. Tell matte-uttrykk ($$...$$, \[...\], $...$, \(...\), ulikheter/formler) i ikke-kode-del
    let mut math_chars = 0usize;
    let bytes = rest_buf.as_bytes();
    let mut i = 0usize;
    let mut dd_count = 0usize;
    let mut open_disp_bracket = 0isize;

    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'$' && bytes[i + 1] == b'$' {
            dd_count += 1;
            if let Some(end_rel) = rest_buf[i + 2..].find("$$") {
                math_chars += end_rel;
                dd_count += 1;
                i += 2 + end_rel + 2;
                continue;
            } else {
                math_chars += rest_buf.len().saturating_sub(i + 2);
                break;
            }
        }
        if i + 1 < bytes.len() && bytes[i] == b'\\' && bytes[i + 1] == b'[' {
            open_disp_bracket += 1;
            if let Some(end_rel) = rest_buf[i + 2..].find(r"\]") {
                math_chars += end_rel;
                open_disp_bracket -= 1;
                i += 2 + end_rel + 2;
                continue;
            } else {
                math_chars += rest_buf.len().saturating_sub(i + 2);
                break;
            }
        }
        if bytes[i] == b'$' {
            if let Some(end_rel) = rest_buf[i + 1..].find('$') {
                if end_rel > 0 && end_rel < 240 && !rest_buf[i + 1..i + 1 + end_rel].contains('\n')
                {
                    math_chars += end_rel;
                    i += 1 + end_rel + 1;
                    continue;
                }
            }
        }
        let ch = rest_buf[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }

    if check_unclosed && (dd_count % 2 == 1 || open_disp_bracket > 0) {
        b.has_unclosed_math = true;
    }

    // Tell også inline kode (`...`)
    let mut inline_code_chars = 0usize;
    let mut in_bt = false;
    for ch in rest_buf.chars() {
        if ch == '`' {
            in_bt = !in_bt;
        } else if in_bt {
            inline_code_chars += 1;
        }
    }
    b.code_tokens += (inline_code_chars as f64 / 3.0).ceil() as usize;

    // Ekstra matte-linjer (f.eks. ulikheter som `0 <= N <= 10^6`, `≤`, `≥`, `∫`, `∑`, `\frac`)
    for line in rest_buf.lines() {
        if line.contains('≤')
            || line.contains('≥')
            || line.contains("<=")
            || line.contains(">=")
            || line.contains('∫')
            || line.contains('∑')
            || line.contains('√')
            || line.contains(r"\frac")
        {
            math_chars += (line.len() / 2).min(80);
        }
    }

    let math_tok = (math_chars as f64 / 3.0).ceil() as usize;
    let rest_total = estimate_tokens(&rest_buf);
    b.math_tokens += math_tok.min(rest_total);
    b.prose_tokens += rest_total.saturating_sub(b.math_tokens);

    if check_unclosed {
        let clean_tail = strip_interruption_markers(body_slice).trim_end();
        if !clean_tail.is_empty() {
            let last_ch = clean_tail.chars().last().unwrap_or('.');
            if !matches!(
                last_ch,
                '.' | '!' | '?' | ')' | ']' | '}' | '"' | '»' | '\'' | '`' | '…' | ':'
            ) {
                b.has_cutoff_tail = true;
            }
        }
    }

    b
}

/// Kjører budsjettalgoritmen for hele chattråden slik programmet står akkurat nå.
///
/// Algoritmen skalerer sublineært med prosa (informasjonsteoretisk kompresjon `ln(1 + N/120)`),
/// gir høyere bevaringsgrad for kode, mattekrav og resonneringskonklusjoner, legger til
/// anker-bonus dersom siste melding er avbrutt midt i kode/matte/tenking, og tilpasser seg
/// aktiv modells trygge kontekstvindu + hybrid GPU/CPU-hastighet.
pub fn compute_summary_budget(
    messages: &[StoredMessage],
    ctx: &SummarySizingContext,
) -> SummaryBudget {
    let mut prose_tokens = 0usize;
    let mut code_tokens = 0usize;
    let mut math_tokens = 0usize;
    let mut thought_tokens = 0usize;
    let mut n_turns = 0usize;
    let mut unclosed_reasons: Vec<&'static str> = Vec::new();

    // Finn siste ikke-system, ikke-oppsummering melding for anker-analyse
    let last_content_idx = messages
        .iter()
        .rposition(|m| m.sender != "System" && m.status != MessageStatus::Summary);

    for (idx, m) in messages.iter().enumerate() {
        if m.sender == "System" || m.status == MessageStatus::Summary {
            continue;
        }
        if m.sender == "Du" {
            n_turns += 1;
        }
        let is_latest = Some(idx) == last_content_idx;
        let check_unclosed = is_latest && m.sender == "Modell";
        let bd = analyze_message_content(&m.content, check_unclosed);
        prose_tokens += bd.prose_tokens;
        code_tokens += bd.code_tokens;
        math_tokens += bd.math_tokens;
        thought_tokens += bd.thought_tokens;

        if check_unclosed {
            if bd.has_unclosed_code {
                unclosed_reasons.push("uferdig kodeblokk");
            }
            if bd.has_unclosed_math {
                unclosed_reasons.push("uferdig matteformel");
            }
            if bd.has_unclosed_thought {
                unclosed_reasons.push("midt i resonnering");
            }
            if bd.has_cutoff_tail && unclosed_reasons.is_empty() {
                unclosed_reasons.push("avbrutt midt i setning");
            }
        }
    }

    let total_thread_tokens = prose_tokens + code_tokens + math_tokens + thought_tokens;
    let unclosed_anchor_bonus = if !unclosed_reasons.is_empty() {
        55
    } else if ctx.is_interrupted {
        30
    } else {
        0
    };

    let eff_ctx = ctx.effective_ctx_limit.max(1024);
    // Aldri bruk mer enn 24 % av modellens trygge kontekstvindu på oppsummeringen (min 140, maks 1200)
    let hard_cap = ((eff_ctx as f64) * 0.24).clamp(140.0, 1200.0);
    let hw_scale = if ctx.is_hybrid_cpu_heavy { 0.85 } else { 1.0 };

    let target_tokens = if total_thread_tokens == 0 {
        48usize
    } else {
        let prose_term = 44.0 + 26.0 * (1.0 + (prose_tokens as f64) / 120.0).ln();
        let code_term = ((code_tokens as f64) * 0.18).min(280.0);
        let math_term = ((math_tokens as f64) * 0.20).min(180.0);
        let thought_term = ((thought_tokens as f64) * 0.12).min(160.0);
        let turn_term = 12.0 * (1.0 + n_turns as f64).ln();

        let raw = (prose_term
            + code_term
            + math_term
            + thought_term
            + turn_term
            + unclosed_anchor_bonus as f64)
            * hw_scale;

        // For svært korte tråder: skaler proporsjonalt slik at en 50-tokens tråd ikke får 250-tokens oppsummering
        let content_cap = ((total_thread_tokens as f64) * 0.75 + 42.0).max(56.0);
        // Respekter også aktivt max_gen_tokens ved svært lavt svarbudsjett
        let gen_cap = (ctx.max_gen_tokens.max(128) as f64) * 0.75;

        raw.min(content_cap)
            .min(gen_cap.max(120.0))
            .clamp(48.0, hard_cap)
            .round() as usize
    };

    let min_tokens = ((target_tokens as f64) * 0.65).round().max(32.0) as usize;
    let max_tokens = ((target_tokens as f64) * 1.25)
        .round()
        .min(hard_cap)
        .max(target_tokens as f64) as usize;
    let target_words = ((target_tokens as f64) * 0.72).round().max(24.0) as usize;

    let mut breakdown_parts = Vec::new();
    if code_tokens > 0 {
        breakdown_parts.push(format!("kode {} tok", code_tokens));
    }
    if math_tokens > 0 {
        breakdown_parts.push(format!("matte {} tok", math_tokens));
    }
    if thought_tokens > 0 {
        breakdown_parts.push(format!("tanke {} tok", thought_tokens));
    }
    if !unclosed_reasons.is_empty() {
        breakdown_parts.push(format!("+{}", unclosed_reasons.join("/")));
    }
    if ctx.is_hybrid_cpu_heavy {
        breakdown_parts.push("hybrid-skalert ×0.85".to_string());
    }

    let detail_str = if breakdown_parts.is_empty() {
        format!("{} tur(er)", n_turns)
    } else {
        format!("{} tur(er), {}", n_turns, breakdown_parts.join(", "))
    };

    let reason = format!(
        "~{} tok (~{} ord) • tråd {} tok ({}) • ctx {}",
        target_tokens, target_words, total_thread_tokens, detail_str, eff_ctx
    );

    SummaryBudget {
        target_tokens,
        min_tokens,
        max_tokens,
        target_words,
        total_thread_tokens,
        code_tokens,
        math_tokens,
        thought_tokens,
        unclosed_anchor_bonus,
        effective_ctx_limit: eff_ctx,
        summary_needed_now: ctx.is_interrupted,
        reason,
    }
}

// ============================================================================
// 3. DETERMINISTISK + LLM-BASERT OPPSUMMERING VED AVBRUDD & FORTSETTELSE
// ============================================================================

pub fn strip_interruption_markers(text: &str) -> &str {
    let mut s = text.trim_end();
    for suffix in [
        "[Avbrutt av bruker]",
        "[Avbrutt]",
        "[Avbrutt – gjenopprettet etter omstart]",
    ] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.trim_end();
        }
    }
    s
}

fn truncate_words(s: &str, max_words: usize) -> String {
    if max_words == 0 {
        return String::new();
    }
    let words: Vec<&str> = s.split_whitespace().collect();
    if words.len() <= max_words {
        words.join(" ")
    } else {
        format!("{}…", words[..max_words].join(" "))
    }
}

fn tail_words(s: &str, max_words: usize) -> String {
    let words: Vec<&str> = s.split_whitespace().collect();
    if words.len() <= max_words {
        words.join(" ")
    } else {
        format!("…{}", words[words.len() - max_words..].join(" "))
    }
}

/// Lager en øyeblikkelig, krasjsikker ekstraktiv oppsummering (kjører på < 1 ms)
/// strengt tilpasset `budget.target_tokens` / `budget.max_tokens`.
/// Lagres som siste melding i tråden KUN når genereringen ble avbrutt!
pub fn build_extractive_interruption_summary(
    messages: &[StoredMessage],
    budget: &SummaryBudget,
    interruption_cause: &str,
) -> String {
    let total_word_budget = budget.target_words.max(36);
    let max_word_cap = ((budget.max_tokens as f64) * 0.78).round().max(48.0) as usize;

    // Finn første og siste bruker-melding, samt siste modell-melding
    let user_msgs: Vec<&StoredMessage> = messages
        .iter()
        .filter(|m| m.sender == "Du" && m.status != MessageStatus::Summary)
        .collect();
    let last_user = user_msgs.last().map(|m| m.content.trim()).unwrap_or("");
    let first_user = user_msgs.first().map(|m| m.content.trim()).unwrap_or("");
    let last_model = messages
        .iter()
        .rev()
        .find(|m| m.sender == "Modell" && m.status != MessageStatus::Summary)
        .map(|m| strip_interruption_markers(&m.content))
        .unwrap_or("");

    let mut sections: Vec<String> = Vec::new();
    sections.push(format!(
        "📋 **Oppsummering ved avbrudd** ({}) • Budsjett: ~{} tokens (~{} ord)",
        interruption_cause, budget.target_tokens, budget.target_words
    ));

    // 1. Mål / oppgave fra bruker
    let goal_words = (total_word_budget * 26 / 100).clamp(14, 95);
    if !last_user.is_empty() {
        let mut goal_text = truncate_words(last_user, goal_words);
        if user_msgs.len() > 1 && first_user != last_user {
            let ctx_hint = truncate_words(first_user, (goal_words / 2).clamp(8, 35));
            goal_text = format!("{} (Opprinnelig tema: {})", goal_text, ctx_hint);
        }
        sections.push(format!("• **Oppgave:** {}", goal_text));
    }

    // 2. Viktige matematiske uttrykk / tallgrenser fra bruker & modell
    let mut math_snippets: Vec<String> = Vec::new();
    for src in [last_user, last_model] {
        for line in src.lines() {
            let lt = line.trim();
            if lt.is_empty() || lt.len() > 160 {
                continue;
            }
            if lt.contains("$$")
                || lt.contains('≤')
                || lt.contains('≥')
                || lt.contains("<=")
                || lt.contains(">=")
                || lt.contains(r"\frac")
                || lt.contains(r"\int")
            {
                let clean = lt.trim_start_matches(['-', '*', '•', ' ']);
                if !clean.is_empty() && !math_snippets.iter().any(|x| x == clean) {
                    math_snippets.push(clean.to_string());
                    if math_snippets.len() >= 3 {
                        break;
                    }
                }
            }
        }
        if math_snippets.len() >= 3 {
            break;
        }
    }
    if !math_snippets.is_empty() {
        let math_budget = (total_word_budget * 18 / 100).clamp(10, 65);
        sections.push(format!(
            "• **Krav / Formler:** {}",
            truncate_words(&math_snippets.join(" | "), math_budget)
        ));
    }

    // 3. Analyser siste uferdige modellsvar (tenking, kode, synlig svar)
    if !last_model.is_empty() {
        let (thought_part, answer_part, still_thinking) =
            if let Some(after_hdr) = last_model.strip_prefix("💭 Tenker:\n") {
                if let Some(sep_idx) = after_hdr.find("\n---\n") {
                    (
                        after_hdr[..sep_idx].trim(),
                        after_hdr[sep_idx + "\n---\n".len()..].trim(),
                        false,
                    )
                } else {
                    (after_hdr.trim(), "", true)
                }
            } else {
                ("", last_model.trim(), false)
            };

        if !thought_part.is_empty() {
            let t_words = (total_word_budget * 22 / 100).clamp(12, 85);
            let t_tail = tail_words(thought_part, t_words);
            if still_thinking {
                sections.push(format!(
                    "• **Status:** Avbrutt under intern resonnering (før endelig svar ble skrevet). Siste tankespor: {}",
                    t_tail
                ));
            } else {
                sections.push(format!("• **Resonneringskonklusjon:** {}", t_tail));
            }
        }

        // Sjekk kodeblokker og kodesignaturer
        let mut in_code = false;
        let mut code_lang = String::new();
        let mut signatures: Vec<String> = Vec::new();
        let mut code_tail_lines: Vec<String> = Vec::new();

        for line in answer_part.lines() {
            let lt = line.trim();
            if let Some(rest) = lt.strip_prefix("```") {
                if !in_code {
                    in_code = true;
                    code_lang = rest.trim().to_string();
                    code_tail_lines.clear();
                } else {
                    in_code = false;
                }
                continue;
            }
            if in_code {
                if (lt.starts_with("def ")
                    || lt.starts_with("fn ")
                    || lt.starts_with("pub fn ")
                    || lt.starts_with("class ")
                    || lt.starts_with("struct ")
                    || lt.starts_with("function "))
                    && signatures.len() < 4
                {
                    signatures.push(lt.to_string());
                }
                if !lt.is_empty() {
                    code_tail_lines.push(line.to_string());
                    if code_tail_lines.len() > 4 {
                        code_tail_lines.remove(0);
                    }
                }
            }
        }

        if !signatures.is_empty() || in_code {
            let lang_lbl = if code_lang.is_empty() {
                "kode".to_string()
            } else {
                code_lang
            };
            let mut code_desc = Vec::new();
            if !signatures.is_empty() {
                code_desc.push(format!("definerte {}", signatures.join(", ")));
            }
            if in_code {
                code_desc.push(format!("avbrutt midt i {}-kodeblokk", lang_lbl));
                if !code_tail_lines.is_empty() {
                    code_desc.push(format!("siste linjer: `{}`", code_tail_lines.join(" ; ")));
                }
            }
            let code_budget = (total_word_budget * 24 / 100).clamp(14, 90);
            sections.push(format!(
                "• **Kode-tilstand:** {}",
                truncate_words(&code_desc.join(" — "), code_budget)
            ));
        }

        if !answer_part.is_empty() {
            let ans_words = (total_word_budget * 26 / 100).clamp(16, 100);
            let done_preview = truncate_words(answer_part, (ans_words / 2).clamp(10, 45));
            let stop_anchor = tail_words(answer_part, (ans_words / 2).clamp(12, 55));
            if answer_part.split_whitespace().count() > ans_words {
                sections.push(format!("• **Skrevet hittil:** {}", done_preview));
                sections.push(format!("• **Slapp ved:** {}", stop_anchor));
            } else {
                sections.push(format!("• **Skrevet før avbrudd:** {}", done_preview));
            }
        }
    } else {
        sections.push("• **Status:** Avbrutt før modellen rakk å skrive ut tekst.".to_string());
    }

    sections.push(
        "• **Neste steg:** Klikk «▶ Fortsett der du slapp» for å fullføre svaret sømløst."
            .to_string(),
    );

    // Håndhev streng maksgrense i forhold til SummaryBudget
    let mut joined = sections.join("\n");
    let current_words = joined.split_whitespace().count();
    if current_words > max_word_cap {
        let mut kept = String::new();
        let mut count = 0usize;
        for line in sections {
            let lw = line.split_whitespace().count();
            if count + lw <= max_word_cap {
                if !kept.is_empty() {
                    kept.push('\n');
                }
                kept.push_str(&line);
                count += lw;
            } else if max_word_cap > count + 6 {
                if !kept.is_empty() {
                    kept.push('\n');
                }
                kept.push_str(&truncate_words(&line, max_word_cap - count));
                break;
            } else {
                break;
            }
        }
        joined = kept;
    }

    joined
}

/// Bygger en rask, målrettet prompt for å la den lastede modellen raffinere avbrudds-oppsummeringen
/// innenfor nøyaktig det beregnede budsjettet (`budget.min_tokens..=budget.max_tokens`),
/// alltid med `disable_thinking = true`.
pub fn build_llm_summary_prompt(
    messages: &[StoredMessage],
    budget: &SummaryBudget,
) -> Vec<ChatMessage> {
    let mut transcript = String::new();
    let max_input_tokens = (budget.effective_ctx_limit / 2).clamp(1024, 4096);
    let mut used = 0usize;

    let relevant: Vec<&StoredMessage> = messages
        .iter()
        .filter(|m| m.sender != "System" && m.status != MessageStatus::Summary)
        .collect();

    // Ta med nyeste meldinger som får plass i summariseringsbudsjettet
    let mut chosen: Vec<&StoredMessage> = Vec::new();
    for m in relevant.iter().rev() {
        let tok = m.estimated_tokens.max(estimate_tokens(&m.content));
        if used + tok > max_input_tokens && !chosen.is_empty() {
            break;
        }
        chosen.push(m);
        used += tok;
    }
    chosen.reverse();

    for m in chosen {
        let role = if m.sender == "Du" { "Bruker" } else { "Assistent" };
        let clean = strip_interruption_markers(&m.content);
        let body = if clean.chars().count() > 6000 {
            let head: String = clean.chars().take(2400).collect();
            let tail: String = clean
                .chars()
                .rev()
                .take(2400)
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            format!("{}\n[...utdrag kuttet for oppsummering...]\n{}", head, tail)
        } else {
            clean.to_string()
        };
        transcript.push_str(&format!("[{}]:\n{}\n\n", role, body));
    }

    let prompt = format!(
        "Lag en presis, strukturert oppsummering på norsk av denne avbrutte samtalen slik at svaret kan fortsettes direkte der det stoppet.\n\
         Mållengde: ca. {} ord ({}–{} tokens). Ikke legg til småprat.\n\
         Inkluder kort:\n\
         1. Brukerens oppgave og eventuelle tall/mattekrav.\n\
         2. Hva som allerede er løst, utledet eller skrevet av kode/formler.\n\
         3. Nøyaktig hvor svaret ble avbrutt og hva som gjenstår.\n\n\
         --- AVBRUTT SAMTALE ---\n{}",
        budget.target_words, budget.min_tokens, budget.max_tokens, transcript
    );

    vec![ChatMessage {
        role: "user".to_string(),
        content: prompt,
    }]
}

/// Bygger en ren, kontekst-sikker meldingsliste for «▶ Fortsett der du slapp».
/// Bruker lagret oppsummering + siste del av avbrutt svar og sikrer at prompten ALDRI overskrider `effective_ctx_limit`.
pub fn build_resume_messages(
    messages: &[StoredMessage],
    thread_summary: Option<&str>,
    effective_ctx_limit: usize,
    max_gen_tokens: usize,
) -> Vec<ChatMessage> {
    let prompt_budget = effective_ctx_limit
        .saturating_sub(max_gen_tokens.min(effective_ctx_limit / 2))
        .saturating_sub(320)
        .max(512);

    let last_summary = messages
        .iter()
        .rev()
        .find(|m| m.status == MessageStatus::Summary)
        .map(|m| m.content.trim().to_string())
        .or_else(|| thread_summary.map(|s| s.trim().to_string()))
        .unwrap_or_default();

    // Finn siste bruker-melding og siste avbrutte modell-melding
    let mut history_msgs: Vec<ChatMessage> = Vec::new();
    for m in messages {
        if m.sender == "System" || m.status == MessageStatus::Summary {
            continue;
        }
        let cleaned = strip_interruption_markers(&m.content).trim();
        if cleaned.is_empty() {
            continue;
        }
        if m.sender == "Du" {
            history_msgs.push(ChatMessage {
                role: "user".to_string(),
                content: cleaned.to_string(),
            });
        } else if m.sender == "Modell" {
            let visible = strip_thinking_blocks(cleaned);
            let content_to_keep = if visible.is_empty() {
                // Ble avbrutt midt i tenking før synlig svar: ta kort utdrag av slutten av tenkingen
                format!("[Avbrutt under resonnering: {}]", tail_words(cleaned, 120))
            } else {
                visible
            };
            history_msgs.push(ChatMessage {
                role: "assistant".to_string(),
                content: content_to_keep,
            });
        }
    }

    let summary_block = if !last_summary.is_empty() {
        format!(
            "Her er oppsummeringen av det som ble gjort før avbruddet:\n{}\n\n\
             Fortsett svaret direkte der du slapp, uten å gjenta det som allerede er skrevet ferdig. Fullfør oppgaven ryddig.",
            last_summary
        )
    } else {
        "Svaret ditt ovenfor ble avbrutt før det var ferdig. Fortsett direkte der du slapp uten å gjenta det som allerede er skrevet.".to_string()
    };

    let continue_msg = ChatMessage {
        role: "user".to_string(),
        content: summary_block,
    };

    // Tilpass eldre meldinger til kontekstbudsjettet
    let mut out = fit_messages_to_context_budget(
        &history_msgs,
        "",
        prompt_budget,
        estimate_tokens(&continue_msg.content) + 64,
        if last_summary.is_empty() {
            None
        } else {
            Some(last_summary.as_str())
        },
    );
    out.push(continue_msg);
    out
}

/// Sikrer at en fler-turs meldingsliste ALLTID holder seg godt innenfor modellens trygge kontekstgrense.
/// Eldste meldinger trimmes automatisk (med eventuell oppsummering beholdt som kompakt kontekstanker).
pub fn fit_messages_to_context_budget(
    messages: &[ChatMessage],
    system_prompt: &str,
    effective_ctx_limit: usize,
    reserve_tokens: usize,
    optional_summary: Option<&str>,
) -> Vec<ChatMessage> {
    if messages.is_empty() {
        return Vec::new();
    }
    let sys_toks = estimate_tokens(system_prompt) + 48;
    let allowed = effective_ctx_limit
        .saturating_sub(reserve_tokens)
        .saturating_sub(sys_toks)
        .max(256);

    let total: usize = messages
        .iter()
        .map(|m| estimate_tokens(&m.content) + 12)
        .sum();
    if total <= allowed {
        return messages.to_vec();
    }

    // Behold alltid siste melding (evt. trimmet i midten hvis den alene er enorm) + så mange nylige som får plass
    let mut kept_rev: Vec<ChatMessage> = Vec::new();
    let mut used = 0usize;

    for (rev_idx, m) in messages.iter().rev().enumerate() {
        let tok = estimate_tokens(&m.content) + 12;
        if rev_idx == 0 {
            if tok <= allowed {
                kept_rev.push(m.clone());
                used += tok;
            } else {
                let max_chars = (allowed.saturating_sub(24) * 3).max(400);
                let trimmed_content: String = m.content.chars().take(max_chars).collect();
                kept_rev.push(ChatMessage {
                    role: m.role.clone(),
                    content: trimmed_content,
                });
                used = allowed;
                break;
            }
        } else if used + tok <= allowed {
            kept_rev.push(m.clone());
            used += tok;
        } else {
            break;
        }
    }

    kept_rev.reverse();

    // Hvis eldre turer ble kuttet og vi har en oppsummering, legg den inn som kompakt startkontekst
    if kept_rev.len() < messages.len() {
        if let Some(sum) = optional_summary {
            let st = sum.trim();
            if !st.is_empty() {
                let sum_tok = estimate_tokens(st) + 20;
                if used + sum_tok <= allowed {
                    let mut with_sum = Vec::with_capacity(kept_rev.len() + 1);
                    with_sum.push(ChatMessage {
                        role: "user".to_string(),
                        content: format!("[Tidligere kontekst-oppsummering]\n{}", st),
                    });
                    with_sum.extend(kept_rev);
                    return with_sum;
                }
            }
        }
    }

    kept_rev
}

pub fn auto_title_from_prompt(prompt: &str) -> String {
    let first_line = prompt
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with("[Bilde"))
        .unwrap_or("Ny samtale");
    let cleaned = first_line.replace('\t', " ");
    let chars: Vec<char> = cleaned.chars().collect();
    if chars.len() <= 46 {
        cleaned
    } else {
        let prefix: String = chars[..45].iter().collect();
        format!("{}…", prefix.trim_end())
    }
}

pub fn format_relative_time_no(unix_secs: i64) -> String {
    let now = now_unix_secs();
    let diff = (now - unix_secs).max(0);
    if diff < 60 {
        "nå nettopp".to_string()
    } else if diff < 3600 {
        format!("{} min siden", diff / 60)
    } else if diff < 86_400 {
        format!("{} t siden", diff / 3600)
    } else {
        format!("{} d siden", diff / 86_400)
    }
}

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

// ============================================================================
// 4. LOKAL SQLITE DATABASE (ChatDatabase)
// ============================================================================

pub struct ChatDatabase {
    conn: Connection,
    pub db_path: PathBuf,
}

impl ChatDatabase {
    pub fn default_db_path() -> PathBuf {
        #[cfg(windows)]
        {
            if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
                let dir = PathBuf::from(local_app).join("HuggingFaceLocalAssistant");
                if std::fs::create_dir_all(&dir).is_ok() {
                    return dir.join("chat_logs.db");
                }
            }
        }
        PathBuf::from("chat_logs.db")
    }

    pub fn open_default() -> Result<Self> {
        let path = Self::default_db_path();
        Self::open_at(&path)
    }

    pub fn open_at(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let conn = Connection::open(path)
            .map_err(|e| anyhow!("Kunne ikke åpne lokal chat-database {:?}: {}", path, e))?;
        let db = Self {
            conn,
            db_path: path.to_path_buf(),
        };
        db.init_schema()?;
        Ok(db)
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;

             CREATE TABLE IF NOT EXISTS threads (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 title TEXT NOT NULL,
                 created_at INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL,
                 system_prompt TEXT NOT NULL DEFAULT '',
                 model_name TEXT NOT NULL DEFAULT '',
                 interrupted INTEGER NOT NULL DEFAULT 0,
                 summary_text TEXT,
                 summary_budget_tokens INTEGER NOT NULL DEFAULT 0,
                 summary_budget_reason TEXT NOT NULL DEFAULT '',
                 last_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                 last_generated_tokens INTEGER NOT NULL DEFAULT 0
             );

             CREATE TABLE IF NOT EXISTS messages (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 thread_id INTEGER NOT NULL,
                 seq INTEGER NOT NULL,
                 sender TEXT NOT NULL,
                 content TEXT NOT NULL,
                 status TEXT NOT NULL DEFAULT 'completed',
                 estimated_tokens INTEGER NOT NULL DEFAULT 0,
                 created_at INTEGER NOT NULL,
                 updated_at INTEGER NOT NULL,
                 FOREIGN KEY (thread_id) REFERENCES threads(id) ON DELETE CASCADE
             );

             CREATE INDEX IF NOT EXISTS idx_messages_thread_seq
                 ON messages(thread_id, seq);
             CREATE INDEX IF NOT EXISTS idx_threads_updated
                 ON threads(updated_at DESC);",
        )?;
        Ok(())
    }

    pub fn create_thread(
        &self,
        title: &str,
        system_prompt: &str,
        model_name: &str,
    ) -> Result<i64> {
        let now = now_unix_secs();
        let clean_title = if title.trim().is_empty() {
            "Ny samtale"
        } else {
            title.trim()
        };
        self.conn.execute(
            "INSERT INTO threads (title, created_at, updated_at, system_prompt, model_name)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![clean_title, now, now, system_prompt, model_name],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn rename_thread(&self, thread_id: i64, new_title: &str) -> Result<()> {
        let t = new_title.trim();
        if t.is_empty() {
            return Ok(());
        }
        let now = now_unix_secs();
        self.conn.execute(
            "UPDATE threads SET title = ?1, updated_at = ?2 WHERE id = ?3",
            params![t, now, thread_id],
        )?;
        Ok(())
    }

    pub fn delete_thread(&self, thread_id: i64) -> Result<()> {
        self.conn
            .execute("DELETE FROM threads WHERE id = ?1", params![thread_id])?;
        Ok(())
    }

    pub fn clear_thread_messages(&self, thread_id: i64) -> Result<()> {
        let now = now_unix_secs();
        self.conn
            .execute("DELETE FROM messages WHERE thread_id = ?1", params![thread_id])?;
        self.conn.execute(
            "UPDATE threads
             SET interrupted = 0,
                 summary_text = NULL,
                 summary_budget_tokens = 0,
                 summary_budget_reason = '',
                 updated_at = ?1
             WHERE id = ?2",
            params![now, thread_id],
        )?;
        Ok(())
    }

    pub fn list_threads(&self, search_filter: Option<&str>) -> Result<Vec<ThreadSummaryRow>> {
        let filter_lower = search_filter
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty());

        let mut stmt = self.conn.prepare(
            "SELECT
                 t.id,
                 t.title,
                 t.created_at,
                 t.updated_at,
                 t.system_prompt,
                 t.model_name,
                 t.interrupted,
                 t.summary_text,
                 t.summary_budget_tokens,
                 t.summary_budget_reason,
                 (SELECT COUNT(*) FROM messages m WHERE m.thread_id = t.id AND m.sender != 'System') AS msg_cnt,
                 COALESCE(
                     (SELECT m.content FROM messages m
                      WHERE m.thread_id = t.id AND m.sender != 'System'
                      ORDER BY m.seq DESC, m.id DESC LIMIT 1),
                     ''
                 ) AS last_content
             FROM threads t
             ORDER BY t.updated_at DESC, t.id DESC",
        )?;

        let rows = stmt.query_map([], |row| {
            let last_raw: String = row.get(11)?;
            let last_preview = truncate_words(&last_raw.replace('\n', " "), 12);
            Ok(ThreadSummaryRow {
                id: row.get(0)?,
                title: row.get(1)?,
                created_at: row.get(2)?,
                updated_at: row.get(3)?,
                system_prompt: row.get(4)?,
                model_name: row.get(5)?,
                interrupted: row.get::<_, i64>(6)? != 0,
                summary_text: row.get(7)?,
                summary_budget_tokens: row.get::<_, i64>(8)?.max(0) as usize,
                summary_budget_reason: row.get(9)?,
                message_count: row.get::<_, i64>(10)?.max(0) as usize,
                last_preview,
            })
        })?;

        let mut out = Vec::new();
        for r in rows {
            let item = r?;
            if let Some(ref q) = filter_lower {
                if !item.title.to_lowercase().contains(q)
                    && !item.last_preview.to_lowercase().contains(q)
                    && !item
                        .summary_text
                        .as_deref()
                        .unwrap_or("")
                        .to_lowercase()
                        .contains(q)
                {
                    continue;
                }
            }
            out.push(item);
        }
        Ok(out)
    }

    pub fn load_messages(&self, thread_id: i64) -> Result<Vec<StoredMessage>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, thread_id, seq, sender, content, status, estimated_tokens, created_at, updated_at
             FROM messages
             WHERE thread_id = ?1
             ORDER BY seq ASC, id ASC",
        )?;
        let rows = stmt.query_map(params![thread_id], |row| {
            let status_s: String = row.get(5)?;
            Ok(StoredMessage {
                id: row.get(0)?,
                thread_id: row.get(1)?,
                seq: row.get(2)?,
                sender: row.get(3)?,
                content: row.get(4)?,
                status: MessageStatus::from_str(&status_s),
                estimated_tokens: row.get::<_, i64>(6)?.max(0) as usize,
                created_at: row.get(7)?,
                updated_at: row.get(8)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn append_message(
        &self,
        thread_id: i64,
        sender: &str,
        content: &str,
        status: MessageStatus,
    ) -> Result<StoredMessage> {
        let now = now_unix_secs();
        let next_seq: i64 = self.conn.query_row(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM messages WHERE thread_id = ?1",
            params![thread_id],
            |row| row.get(0),
        )?;
        let est = estimate_tokens(content);
        self.conn.execute(
            "INSERT INTO messages (thread_id, seq, sender, content, status, estimated_tokens, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                thread_id,
                next_seq,
                sender,
                content,
                status.as_str(),
                est as i64,
                now,
                now
            ],
        )?;
        let id = self.conn.last_insert_rowid();
        self.conn.execute(
            "UPDATE threads SET updated_at = ?1 WHERE id = ?2",
            params![now, thread_id],
        )?;
        Ok(StoredMessage {
            id,
            thread_id,
            seq: next_seq,
            sender: sender.to_string(),
            content: content.to_string(),
            status,
            estimated_tokens: est,
            created_at: now,
            updated_at: now,
        })
    }

    pub fn update_message(
        &self,
        message_id: i64,
        content: &str,
        status: MessageStatus,
    ) -> Result<()> {
        let now = now_unix_secs();
        let est = estimate_tokens(content);
        self.conn.execute(
            "UPDATE messages
             SET content = ?1, status = ?2, estimated_tokens = ?3, updated_at = ?4
             WHERE id = ?5",
            params![content, status.as_str(), est as i64, now, message_id],
        )?;
        self.conn.execute(
            "UPDATE threads SET updated_at = ?1
             WHERE id = (SELECT thread_id FROM messages WHERE id = ?2)",
            params![now, message_id],
        )?;
        Ok(())
    }

    /// Lagrer eller oppdaterer oppsummeringen som SISTE melding i tråden (kun ved avbrudd!).
    /// Hvis siste melding allerede er en `'summary'`-melding (f.eks. når LLM raffinerer
    /// den øyeblikkelige ekstraktive oppsummeringen), oppdateres den på plass.
    pub fn upsert_last_summary_message(
        &self,
        thread_id: i64,
        summary_text: &str,
        budget: &SummaryBudget,
    ) -> Result<StoredMessage> {
        let now = now_unix_secs();
        let existing_last: Option<(i64, String)> = self
            .conn
            .query_row(
                "SELECT id, status FROM messages WHERE thread_id = ?1 ORDER BY seq DESC, id DESC LIMIT 1",
                params![thread_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;

        let msg = if let Some((last_id, last_status)) = existing_last {
            if last_status == MessageStatus::Summary.as_str() {
                self.update_message(last_id, summary_text, MessageStatus::Summary)?;
                let seq: i64 = self.conn.query_row(
                    "SELECT seq FROM messages WHERE id = ?1",
                    params![last_id],
                    |r| r.get(0),
                )?;
                StoredMessage {
                    id: last_id,
                    thread_id,
                    seq,
                    sender: "Oppsummering".to_string(),
                    content: summary_text.to_string(),
                    status: MessageStatus::Summary,
                    estimated_tokens: estimate_tokens(summary_text),
                    created_at: now,
                    updated_at: now,
                }
            } else {
                self.append_message(thread_id, "Oppsummering", summary_text, MessageStatus::Summary)?
            }
        } else {
            self.append_message(thread_id, "Oppsummering", summary_text, MessageStatus::Summary)?
        };

        self.conn.execute(
            "UPDATE threads
             SET interrupted = 1,
                 summary_text = ?1,
                 summary_budget_tokens = ?2,
                 summary_budget_reason = ?3,
                 updated_at = ?4
             WHERE id = ?5",
            params![
                summary_text,
                budget.target_tokens as i64,
                budget.reason,
                now,
                thread_id
            ],
        )?;

        Ok(msg)
    }

    pub fn update_thread_budget(
        &self,
        thread_id: i64,
        budget: &SummaryBudget,
        interrupted: Option<bool>,
        model_name: Option<&str>,
        prompt_tokens: Option<usize>,
        generated_tokens: Option<usize>,
    ) -> Result<()> {
        let now = now_unix_secs();
        self.conn.execute(
            "UPDATE threads
             SET summary_budget_tokens = ?1,
                 summary_budget_reason = ?2,
                 interrupted = COALESCE(?3, interrupted),
                 model_name = COALESCE(?4, model_name),
                 last_prompt_tokens = COALESCE(?5, last_prompt_tokens),
                 last_generated_tokens = COALESCE(?6, last_generated_tokens),
                 updated_at = ?7
             WHERE id = ?8",
            params![
                budget.target_tokens as i64,
                budget.reason,
                interrupted.map(|b| if b { 1i64 } else { 0i64 }),
                model_name,
                prompt_tokens.map(|v| v as i64),
                generated_tokens.map(|v| v as i64),
                now,
                thread_id
            ],
        )?;
        Ok(())
    }

    pub fn update_thread_system_prompt(&self, thread_id: i64, system_prompt: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE threads SET system_prompt = ?1 WHERE id = ?2",
            params![system_prompt, thread_id],
        )?;
        Ok(())
    }

    /// Krasj-gjenoppretting ved oppstart:
    /// Finner eventuelle chattråder med meldinger som ble stående som `streaming` (f.eks. etter krasj/strømbrudd),
    /// merker dem som `interrupted`, beregner oppsummeringsbudsjett og lagrer oppsummering som siste melding!
    pub fn recover_interrupted_on_startup(&self, default_ctx_limit: usize) -> Result<Vec<(i64, String)>> {
        let mut stmt = self.conn.prepare(
            "SELECT DISTINCT m.thread_id, t.title
             FROM messages m
             JOIN threads t ON t.id = m.thread_id
             WHERE m.status = 'streaming'",
        )?;
        let rows = stmt.query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)))?;
        let mut affected = Vec::new();
        for r in rows {
            affected.push(r?);
        }

        for (tid, _) in &affected {
            self.conn.execute(
                "UPDATE messages SET status = 'interrupted' WHERE thread_id = ?1 AND status = 'streaming'",
                params![tid],
            )?;
            let msgs = self.load_messages(*tid)?;
            let ctx = SummarySizingContext {
                effective_ctx_limit: default_ctx_limit,
                max_gen_tokens: 800,
                is_hybrid_cpu_heavy: false,
                is_interrupted: true,
                active_model_name: String::new(),
            };
            let budget = compute_summary_budget(&msgs, &ctx);
            let summary = build_extractive_interruption_summary(
                &msgs,
                &budget,
                "gjenopprettet etter uventet avslutning",
            );
            let _ = self.upsert_last_summary_message(*tid, &summary, &budget);
        }

        Ok(affected)
    }
}
