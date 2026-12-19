use anyhow::{anyhow, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OcrMode {
    /// Smart Hybrid: kjører både forbedret Windows OCR (ekte norsk æ/ø/å) og RapidOCR+OpenCV
    /// parallelt, og fusjonerer/velger automatisk beste resultat!
    AutoHybrid,
    /// Kun native Windows OCR (lynrask ~300–600 ms, 0 Python-avhengighet, 100 % norsk)
    WinOcrOnly,
    /// Kun RapidOCR + OpenCV (spesialist på mørk-modus kode, matte-operatorer og tette utklipp)
    RapidOcrOnly,
}

impl OcrMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::AutoHybrid => "Auto (Hybrid)",
            Self::WinOcrOnly => "Windows OCR (Rask/Norsk)",
            Self::RapidOcrOnly => "RapidOCR (Kode/Matte)",
        }
    }
}

#[derive(Debug, Clone)]
pub struct OcrOutput {
    pub text: String,
    pub engine_used: String,
    pub elapsed_ms: u64,
}

/// Holder én varm `python tools/ocr_engine.py --serve`-prosess i live mellom bilder
/// slik at RapidOCR slipper 10–17 sekunders Python/ONNX kaldstart per bilde!
struct RapidOcrDaemon {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl RapidOcrDaemon {
    fn spawn(script: &Path) -> Result<Self> {
        for py_bin in ["python", "py"] {
            let mut cmd = Command::new(py_bin);
            cmd.arg(script)
                .arg("--serve")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            #[cfg(windows)]
            {
                cmd.creation_flags(CREATE_NO_WINDOW);
            }

            if let Ok(mut child) = cmd.spawn() {
                if let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) {
                    let mut reader = BufReader::new(stdout);
                    let mut ready_line = String::new();
                    if reader.read_line(&mut ready_line).is_ok() {
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&ready_line) {
                            if val.get("ready").and_then(|v| v.as_bool()) == Some(true) {
                                return Ok(Self {
                                    child,
                                    stdin,
                                    stdout: reader,
                                });
                            }
                        }
                    }
                    let _ = child.kill();
                } else {
                    let _ = child.kill();
                }
            }
        }
        Err(anyhow!("Kunne ikke starte RapidOCR bakgrunnstjeneste"))
    }

    fn recognize(&mut self, image_path: &Path) -> Result<String> {
        let req = serde_json::json!({ "path": image_path.to_string_lossy() });
        let mut payload = req.to_string();
        payload.push('\n');
        self.stdin.write_all(payload.as_bytes())?;
        self.stdin.flush()?;

        let mut resp_line = String::new();
        let n = self.stdout.read_line(&mut resp_line)?;
        if n == 0 {
            return Err(anyhow!("RapidOCR-tjenesten avsluttet uventet"));
        }
        let val: serde_json::Value = serde_json::from_str(&resp_line)?;
        if val.get("ok").and_then(|v| v.as_bool()) == Some(true) {
            Ok(val
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string())
        } else {
            let err = val
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("Ukjent RapidOCR-feil");
            Err(anyhow!("{}", err))
        }
    }
}

impl Drop for RapidOcrDaemon {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(b"__QUIT__\n");
        let _ = self.stdin.flush();
        let _ = self.child.kill();
    }
}

static RAPID_DAEMON: OnceLock<Mutex<Option<RapidOcrDaemon>>> = OnceLock::new();

fn daemon_slot() -> &'static Mutex<Option<RapidOcrDaemon>> {
    RAPID_DAEMON.get_or_init(|| Mutex::new(None))
}

pub struct OcrEngine;

impl OcrEngine {
    fn new_cmd(program: impl AsRef<std::ffi::OsStr>) -> Command {
        let mut cmd = Command::new(program);
        #[cfg(windows)]
        {
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        cmd
    }

    fn get_python_script_path() -> Option<PathBuf> {
        let mut candidates = vec![
            PathBuf::from("tools/ocr_engine.py"),
            PathBuf::from("tools\\ocr_engine.py"),
        ];
        if let Ok(exe) = std::env::current_exe() {
            if let Some(p1) = exe.parent() {
                candidates.push(p1.join("tools").join("ocr_engine.py"));
                if let Some(p2) = p1.parent() {
                    candidates.push(p2.join("tools").join("ocr_engine.py"));
                    if let Some(p3) = p2.parent() {
                        candidates.push(p3.join("tools").join("ocr_engine.py"));
                    }
                }
            }
        }
        candidates.into_iter().find(|c| c.exists())
    }

    fn get_native_tool_path() -> Option<PathBuf> {
        let mut candidates = vec![
            PathBuf::from("target/release/win_ocr.exe"),
            PathBuf::from("target\\release\\win_ocr.exe"),
            PathBuf::from("tools/win_ocr/bin/win_ocr.exe"),
            PathBuf::from("tools\\win_ocr\\bin\\win_ocr.exe"),
        ];
        if let Ok(exe) = std::env::current_exe() {
            if let Some(p1) = exe.parent() {
                candidates.insert(0, p1.join("win_ocr.exe"));
                if let Some(p2) = p1.parent() {
                    candidates.push(p2.join("win_ocr.exe"));
                    candidates.push(p2.join("release").join("win_ocr.exe"));
                }
            }
        }
        candidates.into_iter().find(|c| c.exists())
    }

    fn execute_python(args: &[&std::ffi::OsStr]) -> Result<std::process::Output> {
        for py_bin in ["python", "py"] {
            if let Ok(out) = Self::new_cmd(py_bin).args(args).output() {
                return Ok(out);
            }
        }
        Err(anyhow!("Kunne ikke starte hverken 'python' eller 'py'"))
    }

    /// Henter bilde fra utklippstavlen og lagrer fullversjon + thumbnail rådata.
    /// Bruker native `win_ocr.exe --grab-clipboard` først (~70 ms, 0 Python-avhengighet!)
    /// med fallback til `tools/ocr_engine.py`.
    pub fn grab_clipboard_image(dest_png: &Path, dest_thumb_raw: &Path) -> Result<(usize, usize)> {
        if let Some(tool) = Self::get_native_tool_path() {
            if let Ok(output) = Self::new_cmd(&tool)
                .arg("--grab-clipboard")
                .arg(dest_png)
                .arg(dest_thumb_raw)
                .output()
            {
                if output.status.success() {
                    return Ok(parse_ok_wh(&output.stdout));
                }
                let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
                if err.starts_with("NO_IMAGE") {
                    return Err(anyhow!(
                        "NO_IMAGE: Ingen bilde i utklippstavlen. Ta et skjermbilde (f.eks. med Win+Shift+S) først."
                    ));
                }
            }
        }

        let script = Self::get_python_script_path().ok_or_else(|| {
            anyhow!("Fant verken win_ocr.exe eller tools/ocr_engine.py for henting av utklippstavlebilde")
        })?;

        let output = Self::execute_python(&[
            script.as_os_str(),
            std::ffi::OsStr::new("--grab-clipboard"),
            dest_png.as_os_str(),
            dest_thumb_raw.as_os_str(),
        ])?;

        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
            if err.starts_with("NO_IMAGE") {
                return Err(anyhow!(
                    "NO_IMAGE: Ingen bilde i utklippstavlen. Ta et skjermbilde (f.eks. med Win+Shift+S) først."
                ));
            }
            return Err(anyhow!("Feil ved henting av bilde fra utklippstavlen: {}", err));
        }

        Ok(parse_ok_wh(&output.stdout))
    }

    /// Kopierer en vilkårlig bildefil (f.eks. dra-og-slipp) til cache og lager en 80×80 thumbnail.
    pub fn import_image_file(
        src_path: &Path,
        dest_png: &Path,
        dest_thumb_raw: &Path,
    ) -> Result<(usize, usize)> {
        if !src_path.exists() {
            return Err(anyhow!("Fant ikke bildefilen: {:?}", src_path));
        }
        std::fs::copy(src_path, dest_png)?;

        if let Some(tool) = Self::get_native_tool_path() {
            if let Ok(output) = Self::new_cmd(&tool)
                .arg("--make-thumb")
                .arg(dest_png)
                .arg(dest_thumb_raw)
                .output()
            {
                if output.status.success() {
                    return Ok(parse_ok_wh(&output.stdout));
                }
            }
        }
        Ok((80, 80))
    }

    /// Leser rå RGBA-pikseldata fra generert thumbnail.
    pub fn load_thumbnail_raw(thumb_raw: &Path) -> Result<(usize, usize, Vec<u8>)> {
        let file = File::open(thumb_raw)?;
        let mut reader = BufReader::new(file);

        let mut header = String::new();
        reader.read_line(&mut header)?;
        let parts: Vec<&str> = header.trim().split(',').collect();
        if parts.len() < 2 {
            return Err(anyhow!("Ugyldig rådata-header for thumbnail"));
        }
        let w: usize = parts[0].parse()?;
        let h: usize = parts[1].parse()?;

        let mut pixels = Vec::new();
        reader.read_to_end(&mut pixels)?;

        if pixels.len() < w * h * 4 {
            return Err(anyhow!(
                "Ufullstendig rådata: forventet {} bytes, fant {}",
                w * h * 4,
                pixels.len()
            ));
        }

        Ok((w, h, pixels))
    }

    fn run_win_ocr(path: &Path) -> Option<String> {
        let tool = Self::get_native_tool_path()?;
        let output = Self::new_cmd(&tool).arg("--ocr").arg(path).output().ok()?;
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !text.is_empty() {
                return Some(text);
            }
        }
        None
    }

    fn run_rapid_ocr(path: &Path) -> Option<String> {
        let script = Self::get_python_script_path()?;

        // 1. Prøv persistent varm bakgrunnsprosess (unngår 10–17s kaldstart på etterfølgende bilder!)
        {
            let mut guard = daemon_slot().lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                if let Ok(d) = RapidOcrDaemon::spawn(&script) {
                    *guard = Some(d);
                }
            }
            if let Some(ref mut daemon) = *guard {
                match daemon.recognize(path) {
                    Ok(txt) => {
                        if !txt.is_empty() {
                            return Some(txt);
                        }
                        return None;
                    }
                    Err(_) => {
                        // Start på nytt én gang dersom daemonen falt ut
                        *guard = None;
                        if let Ok(mut fresh) = RapidOcrDaemon::spawn(&script) {
                            if let Ok(txt) = fresh.recognize(path) {
                                *guard = Some(fresh);
                                if !txt.is_empty() {
                                    return Some(txt);
                                }
                                return None;
                            }
                        }
                    }
                }
            }
        }

        // 2. Fallback: én-gangs kjøring av ocr_engine.py
        let output = Self::execute_python(&[
            script.as_os_str(),
            std::ffi::OsStr::new("--ocr"),
            path.as_os_str(),
        ])
        .ok()?;
        if output.status.success() {
            let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !text.is_empty() {
                return Some(text);
            }
        }
        None
    }

    /// Kjører OCR i valgt modus (`AutoHybrid`, `WinOcrOnly`, `RapidOcrOnly`) og returnerer
    /// både renset tekst, valgt motor og tidsbruk i millisekunder.
    pub fn recognize_file_with_mode(path: &Path, mode: OcrMode) -> Result<OcrOutput> {
        let t0 = Instant::now();
        match mode {
            OcrMode::WinOcrOnly => {
                let text = Self::run_win_ocr(path).unwrap_or_default();
                Ok(OcrOutput {
                    text,
                    engine_used: "WinOCR (Norsk/Rask)".to_string(),
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                })
            }
            OcrMode::RapidOcrOnly => {
                let text = Self::run_rapid_ocr(path).unwrap_or_default();
                Ok(OcrOutput {
                    text,
                    engine_used: "RapidOCR (Kode/Matte)".to_string(),
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                })
            }
            OcrMode::AutoHybrid => {
                let has_win = Self::get_native_tool_path().is_some();
                let has_py = Self::get_python_script_path().is_some();

                let (text, engine_label) = if has_win {
                    // Steg 1: Kjør lynrask, forbehandlet native Windows OCR først (~350–600 ms!)
                    let win_res = Self::run_win_ocr(path);
                    let win_fast_ok = win_res
                        .as_deref()
                        .map(is_win_ocr_high_confidence_fastpath)
                        .unwrap_or(false);

                    if win_fast_ok {
                        (win_res.unwrap_or_default(), "Hybrid → WinOCR (Norsk/Rask)")
                    } else if has_py {
                        // Steg 2: Bildet er kode, matte, engelsk eller har hull/artefakter ->
                        // kjør RapidOCR+OpenCV (varm daemon) og fusjoner med WinOCR!
                        let rapid_res = Self::run_rapid_ocr(path);
                        match (win_res, rapid_res) {
                            (Some(w), Some(r)) => fuse_ocr_outputs(&w, &r),
                            (Some(w), None) => (w, "WinOCR"),
                            (None, Some(r)) => (r, "RapidOCR"),
                            (None, None) => (String::new(), "Ingen"),
                        }
                    } else {
                        match win_res {
                            Some(w) => (w, "WinOCR (Norsk)"),
                            None => (String::new(), "Ingen"),
                        }
                    }
                } else {
                    match Self::run_rapid_ocr(path) {
                        Some(r) => (r, "RapidOCR"),
                        None => (String::new(), "Ingen"),
                    }
                };

                Ok(OcrOutput {
                    text,
                    engine_used: engine_label.to_string(),
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                })
            }
        }
    }

    /// Bakoverkompatibel snarvei som bruker Smart Hybrid OCR.
    #[allow(dead_code)]
    pub fn recognize_file(path: &Path) -> Result<String> {
        Ok(Self::recognize_file_with_mode(path, OcrMode::AutoHybrid)?.text)
    }
}

fn parse_ok_wh(stdout: &[u8]) -> (usize, usize) {
    let out_str = String::from_utf8_lossy(stdout).trim().to_string();
    let parts: Vec<&str> = out_str.split_whitespace().collect();
    if parts.len() >= 3 && parts[0] == "OK" {
        let w: usize = parts[1].parse().unwrap_or(80);
        let h: usize = parts[2].parse().unwrap_or(80);
        return (w, h);
    }
    (80, 80)
}

// ============================================================================
// SMART HYBRID OCR-FUSJON (WinOCR Norsk æ/ø/å + RapidOCR Kode/Matte/Symboler)
// ============================================================================

fn is_norwegian_diacritic(c: char) -> bool {
    matches!(c, 'æ' | 'ø' | 'å' | 'Æ' | 'Ø' | 'Å')
}

fn is_cjk(c: char) -> bool {
    let o = c as u32;
    (0x4E00..=0x9FFF).contains(&o)
        || (0x3400..=0x4DBF).contains(&o)
        || (0x3000..=0x303F).contains(&o)
}

fn count_code_math_ops(s: &str) -> usize {
    const OPS: &[&str] = &[
        "<=", ">=", "!=", "==", "->", "=>", "&&", "||", "+=", "-=", "::", "..", "&[", "≤", "≥",
        "≠", "→",
    ];
    let mut total = 0usize;
    for op in OPS {
        total += s.matches(op).count();
    }
    total
}

fn looks_like_code(s: &str) -> bool {
    let code_tokens = [
        "fn ", "let ", "mut ", "return ", "usize", "i64", "i32", "def ", "class ", "import ",
        "public ", "static ", "const ", "struct ", "for ", "while ", "if ",
    ];
    let kw_hits = code_tokens.iter().filter(|k| s.contains(*k)).count();
    let sym_hits = s
        .chars()
        .filter(|&c| matches!(c, '{' | '}' | '[' | ']' | ';'))
        .count();
    kw_hits >= 2 || (kw_hits >= 1 && sym_hits >= 2) || sym_hits >= 5
}

/// Teller hvor mange "falske" ø/Ø-tegn som trolig stammer fra skråstreket kode-null `0`
/// (f.eks. `Ieø`, `Ieøø`, `= Ø;`, `in Ø.`).
fn count_slashed_zero_artifacts(s: &str) -> usize {
    let mut hits = 0usize;
    for tok in s.split_whitespace() {
        let trimmed = tok.trim_matches(|c: char| !c.is_alphanumeric());
        if trimmed == "Ø" || trimmed == "ø" {
            hits += 1;
        } else if (trimmed.contains('ø') || trimmed.contains('Ø'))
            && (trimmed.starts_with("Ie")
                || trimmed.starts_with("le")
                || trimmed.chars().any(|c| c.is_ascii_digit()))
        {
            hits += 1;
        }
    }
    hits
}

/// Teller mistenkelige "hull" der WinOCR har slukt en operator mellom to tall/variabler (f.eks. `1    A    1000`).
fn count_dropped_operator_gaps(s: &str) -> usize {
    let lines: Vec<&str> = s.lines().collect();
    let multi_col_lines = lines.iter().filter(|l| l.contains("    ")).count();
    // Hvis de fleste linjer har 4-mellomroms kolonner er det en ekte tabell, ikke tapte operatorer!
    if lines.len() >= 3 && multi_col_lines * 2 >= lines.len() {
        return 0;
    }
    let mut gaps = 0usize;
    for line in &lines {
        let mut idx = 0;
        while let Some(pos) = line[idx..].find("    ") {
            let abs = idx + pos;
            let left_ch = line[..abs].chars().rev().find(|c| !c.is_whitespace());
            let right_ch = line[abs + 4..].chars().find(|c| !c.is_whitespace());
            if let (Some(l), Some(r)) = (left_ch, right_ch) {
                if l.is_alphanumeric() && r.is_alphanumeric() {
                    gaps += 1;
                }
            }
            idx = abs + 4;
        }
    }
    gaps
}

fn count_genuine_norwegian_words(s: &str) -> usize {
    let mut cnt = 0usize;
    for tok in s.split_whitespace() {
        let clean = tok.trim_matches(|c: char| !c.is_alphabetic());
        if clean.chars().count() < 2 {
            continue;
        }
        if clean.chars().any(is_norwegian_diacritic) {
            // Utelukk opplagte slashed-zero-kodeartefakter som "Ieø", "Ieøø"
            if clean.starts_with("Ie") && !clean.chars().any(|c| matches!(c, 'æ' | 'å' | 'Æ' | 'Å'))
            {
                continue;
            }
            cnt += 1;
        }
    }
    cnt
}

fn fold_norwegian_to_ascii(word: &str) -> String {
    let mut out = String::with_capacity(word.len());
    for c in word.chars() {
        match c {
            'ø' => out.push('o'),
            'Ø' => out.push('O'),
            'å' => out.push('a'),
            'Å' => out.push('A'),
            'æ' => out.push_str("ae"),
            'Æ' => out.push_str("AE"),
            other => out.push(other),
        }
    }
    out
}

fn fold_norwegian_single_char(word: &str) -> String {
    let mut out = String::with_capacity(word.len());
    for c in word.chars() {
        match c {
            'ø' => out.push('e'),
            'Ø' => out.push('O'),
            'å' => out.push('a'),
            'Å' => out.push('A'),
            'æ' => out.push('a'),
            'Æ' => out.push('A'),
            other => out.push(other),
        }
    }
    out
}

/// Gjenoppretter ekte norske ord (`æ, ø, å, Æ, Ø, Å`) fra `win_text` inn i `base`
/// dersom RapidOCR ble valgt som hovedresultat (f.eks. på tabell/kode/blandet skjermbilde).
pub(crate) fn restore_norwegian_diacritics(base: &str, win_text: &str) -> String {
    let mut dict: HashMap<String, String> = HashMap::new();
    for raw in win_text.split_whitespace() {
        let clean = raw.trim_matches(|c: char| !c.is_alphabetic());
        if clean.chars().count() < 2 || !clean.chars().any(is_norwegian_diacritic) {
            continue;
        }
        if clean.starts_with("Ie") && !clean.chars().any(|c| matches!(c, 'æ' | 'å' | 'Æ' | 'Å')) {
            continue;
        }
        dict.insert(fold_norwegian_to_ascii(clean).to_lowercase(), clean.to_string());
        dict.insert(
            fold_norwegian_single_char(clean).to_lowercase(),
            clean.to_string(),
        );
    }
    if dict.is_empty() {
        return base.to_string();
    }

    let mut out = String::with_capacity(base.len() + 16);
    let mut chars = base.char_indices().peekable();
    while let Some((start, ch)) = chars.next() {
        if ch.is_alphabetic() {
            let mut end = start + ch.len_utf8();
            while let Some(&(next_i, next_c)) = chars.peek() {
                if next_c.is_alphabetic() {
                    end = next_i + next_c.len_utf8();
                    chars.next();
                } else {
                    break;
                }
            }
            let word = &base[start..end];
            if !word.chars().any(is_norwegian_diacritic) {
                if let Some(restored) = dict.get(&word.to_lowercase()) {
                    // Bevar stor forbokstav dersom ordet i `base` hadde stor forbokstav
                    let base_upper = word.chars().next().map(|c| c.is_uppercase()).unwrap_or(false);
                    let rest_upper = restored
                        .chars()
                        .next()
                        .map(|c| c.is_uppercase())
                        .unwrap_or(false);
                    if base_upper && !rest_upper {
                        let mut rc = restored.chars();
                        if let Some(first) = rc.next() {
                            for uc in first.to_uppercase() {
                                out.push(uc);
                            }
                            out.push_str(rc.as_str());
                        }
                    } else {
                        out.push_str(restored);
                    }
                    continue;
                }
            }
            out.push_str(word);
        } else {
            out.push(ch);
        }
    }
    out
}

/// Fikser typiske krøllparentes-forvekslinger i kode fra RapidOCR (`fn foo() (` -> `fn foo() {`)
/// ved å kryss-sjekke mot WinOCR som ofte ser `{` korrekt selv når den misser operatorer!
fn restore_code_braces(rapid: &str, win: &str) -> String {
    let win_open_braces = win.matches('{').count();
    let rapid_open_braces = rapid.matches('{').count();
    if win_open_braces <= rapid_open_braces {
        return rapid.to_string();
    }

    let win_lines: Vec<&str> = win.lines().filter(|l| !l.trim().is_empty()).collect();
    let rapid_lines: Vec<&str> = rapid.lines().collect();
    let mut fixed_lines: Vec<String> = Vec::with_capacity(rapid_lines.len());

    for (idx, &rl) in rapid_lines.iter().enumerate() {
        let mut line = rl.to_string();
        let trimmed = line.trim_end();

        // 1. Linje som slutter med ` (` der tilsvarende WinOCR-linje slutter med `{` (f.eks. `fn ... -> i64 (` / `if ... (`)
        if trimmed.ends_with(" (") {
            let win_has_brace = win_lines
                .get(idx)
                .map(|wl| wl.trim_end().ends_with('{'))
                .unwrap_or(false)
                || trimmed.starts_with("fn ")
                || trimmed.trim_start().starts_with("if ")
                || trimmed.trim_start().starts_with("for ")
                || trimmed.trim_start().starts_with("while ");
            if win_has_brace {
                if let Some(pos) = line.rfind('(') {
                    line.replace_range(pos..pos + 1, "{");
                }
            }
        }

        // 2. Inline blokk-åpning med matchende `}` senere på samme linje (f.eks. `for i in 0..n ( sum += ...; }`)
        if line.contains('}') && !line.contains('{') && line.contains(" ( ") {
            line = line.replacen(" ( ", " { ", 1);
        }

        fixed_lines.push(line);
    }

    fixed_lines.join("\n")
}

/// Returnerer `true` dersom forbedret Windows OCR allerede ga rent, komplett norsk resultat
/// (uten kode, uten skråstreket-null-feil og uten manglende operator-hull) -> sparer flere sekunder!
fn is_win_ocr_high_confidence_fastpath(win_text: &str) -> bool {
    let s = win_text.trim();
    if s.chars().filter(|c| c.is_alphanumeric()).count() < 12 {
        return false;
    }
    if looks_like_code(s) {
        return false;
    }
    if count_slashed_zero_artifacts(s) > 0 || count_dropped_operator_gaps(s) > 0 {
        return false;
    }
    count_genuine_norwegian_words(s) >= 1
}

/// Velger og fusjonerer beste tekst fra forbedret Windows OCR (`win`) og RapidOCR (`rapid`).
pub(crate) fn fuse_ocr_outputs(win: &str, rapid: &str) -> (String, &'static str) {
    let w_trim = win.trim();
    let r_trim = rapid.trim();
    if w_trim.is_empty() {
        return (r_trim.to_string(), "RapidOCR");
    }
    if r_trim.is_empty() {
        return (w_trim.to_string(), "WinOCR");
    }

    let is_code_doc = looks_like_code(r_trim) || looks_like_code(w_trim);
    let w_ops = count_code_math_ops(w_trim);
    let r_ops = count_code_math_ops(r_trim);
    let w_slashed = count_slashed_zero_artifacts(w_trim);
    let w_gaps = count_dropped_operator_gaps(w_trim);
    let r_gaps = count_dropped_operator_gaps(r_trim);
    let w_no = count_genuine_norwegian_words(w_trim);
    let r_cjk = r_trim.chars().filter(|&c| is_cjk(c)).count();
    let w_alnum = w_trim.chars().filter(|c| c.is_alphanumeric()).count();
    let r_alnum = r_trim.chars().filter(|c| c.is_alphanumeric()).count();

    // 1. Kode- og matte-dokumenter der RapidOCR bevarer operatorer (`<=`, `!=`, `->`, `&[`)
    //    eller WinOCR sliter med skråstreket null (`Ø`) / tapte operatorer:
    if (is_code_doc && (r_ops > w_ops || w_slashed > 0 || r_alnum > w_alnum + 12))
        || (r_ops > w_ops && w_gaps > r_gaps)
        || (w_slashed >= 2 && r_cjk == 0)
    {
        let mut merged = restore_code_braces(r_trim, w_trim);
        if w_no > 0 {
            merged = restore_norwegian_diacritics(&merged, w_trim);
            return (merged, "Hybrid (RapidOCR + Norsk/Kode)");
        }
        return (merged, "Hybrid (RapidOCR + WinOCR)");
    }

    // 2. Norsk prosa/tabeller/feilmeldinger der WinOCR har ekte æ/ø/å og ikke mangler vesentlig tekst:
    if w_no > 0 && w_gaps == 0 && (r_alnum <= w_alnum + (w_alnum / 5).max(12)) {
        return (w_trim.to_string(), "Hybrid (WinOCR Norsk)");
    }

    // 3. Generell poengsum for øvrige bilder (engelsk prosa, skannede dokumenter, kvitteringer)
    let score = |s: &str, ops: usize, no_w: usize, slashed: usize, gaps: usize, cjk: usize| -> i64 {
        let alnum = s.chars().filter(|c| c.is_alphanumeric()).count() as i64;
        alnum
            + (ops as i64) * 18
            + (no_w as i64) * 14
            - (slashed as i64) * 28
            - (gaps as i64) * 22
            - (cjk as i64) * 15
    };

    let w_score = score(w_trim, w_ops, w_no, w_slashed, w_gaps, 0);
    let r_score = score(r_trim, r_ops, 0, 0, r_gaps, r_cjk);

    if r_score > w_score {
        let mut merged = if is_code_doc {
            restore_code_braces(r_trim, w_trim)
        } else {
            r_trim.to_string()
        };
        if w_no > 0 {
            merged = restore_norwegian_diacritics(&merged, w_trim);
            return (merged, "Hybrid (RapidOCR + Norsk)");
        }
        (merged, "Hybrid (RapidOCR)")
    } else {
        (w_trim.to_string(), "Hybrid (WinOCR)")
    }
}
