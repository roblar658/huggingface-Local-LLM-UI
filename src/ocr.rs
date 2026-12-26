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
    /// Smart Hybrid: kjører både forbedret Windows OCR (ekte norsk æ/ø/å) og RapidOCR+OpenCV+Matte-OCR
    /// og fusjonerer/velger automatisk beste resultat!
    AutoHybrid,
    /// Kun native Windows OCR (lynrask ~300–600 ms, 0 Python-avhengighet, 100 % norsk)
    WinOcrOnly,
    /// Kun RapidOCR + OpenCV + Mattesymbol-OCR (spesialist på mørk-modus kode, matte-operatorer og tette utklipp)
    RapidOcrOnly,
    /// Dedikert Matte & Symboler-modus: aggressiv gjenkjenning av ∑, ∏, ∫, √, ∞, ∂, ∇, gresk, mengder, brøker og grenser!
    MathFormula,
}

impl OcrMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::AutoHybrid => "Auto (Hybrid)",
            Self::WinOcrOnly => "Windows OCR (Rask/Norsk)",
            Self::RapidOcrOnly => "RapidOCR (Kode/Matte)",
            Self::MathFormula => "Matte & Symboler (∑ ∫ √)",
        }
    }
}

#[derive(Debug, Clone)]
pub struct OcrOutput {
    pub text: String,
    pub engine_used: String,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct OcrBox {
    pub left: f64,
    pub top: f64,
    pub right: f64,
    pub bottom: f64,
    pub text: String,
    #[serde(default = "default_ocr_score")]
    pub score: f64,
}

fn default_ocr_score() -> f64 {
    0.9
}

impl OcrBox {
    pub fn width(&self) -> f64 {
        (self.right - self.left).max(1.0)
    }

    pub fn height(&self) -> f64 {
        (self.bottom - self.top).max(1.0)
    }

    pub fn center_y(&self) -> f64 {
        (self.top + self.bottom) * 0.5
    }
}

#[derive(Debug, Clone)]
struct RawOcrResult {
    text: String,
    boxes: Vec<OcrBox>,
}

/// Fjerner kun tomme linjer i topp/bunn og trailing whitespace per linje, men BEVARER
/// tilsiktet horisontalt innrykk på første linje (f.eks. når rad 1 i et 2D-rutenett starter til høyre).
pub(crate) fn trim_outer_newlines_preserving_indent(s: &str) -> String {
    let mut lines: Vec<&str> = s.lines().map(|l| l.trim_end()).collect();
    while lines.first().map(|l| l.is_empty()).unwrap_or(false) {
        lines.remove(0);
    }
    while lines.last().map(|l| l.is_empty()).unwrap_or(false) {
        lines.pop();
    }
    lines.join("\n")
}

fn parse_ocr_boxes_from_json(val: &serde_json::Value) -> Vec<OcrBox> {
    val.get("boxes")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|item| serde_json::from_value::<OcrBox>(item.clone()).ok())
                .filter(|b| !b.text.trim().is_empty())
                .collect()
        })
        .unwrap_or_default()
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

    fn recognize(&mut self, image_path: &Path, math_mode: bool) -> Result<RawOcrResult> {
        let req = serde_json::json!({
            "path": image_path.to_string_lossy(),
            "math_mode": math_mode
        });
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
            let text = trim_outer_newlines_preserving_indent(
                val.get("text").and_then(|v| v.as_str()).unwrap_or(""),
            );
            let boxes = parse_ocr_boxes_from_json(&val);
            Ok(RawOcrResult { text, boxes })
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

    fn run_win_ocr(path: &Path) -> Option<RawOcrResult> {
        let tool = Self::get_native_tool_path()?;
        let output = Self::new_cmd(&tool)
            .arg("--json")
            .arg("--ocr")
            .arg(path)
            .output()
            .ok()?;
        if output.status.success() {
            let raw = String::from_utf8_lossy(&output.stdout);
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw.trim()) {
                let text = trim_outer_newlines_preserving_indent(
                    val.get("text").and_then(|v| v.as_str()).unwrap_or(""),
                );
                let boxes = parse_ocr_boxes_from_json(&val);
                if !text.is_empty() || !boxes.is_empty() {
                    return Some(RawOcrResult { text, boxes });
                }
                return None;
            }
            let text = trim_outer_newlines_preserving_indent(&raw);
            if !text.is_empty() {
                return Some(RawOcrResult {
                    text,
                    boxes: Vec::new(),
                });
            }
        }
        None
    }

    fn run_rapid_ocr(path: &Path, math_mode: bool) -> Option<RawOcrResult> {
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
                match daemon.recognize(path, math_mode) {
                    Ok(res) => {
                        if !res.text.is_empty() || !res.boxes.is_empty() {
                            return Some(res);
                        }
                        return None;
                    }
                    Err(_) => {
                        // Start på nytt én gang dersom daemonen falt ut
                        *guard = None;
                        if let Ok(mut fresh) = RapidOcrDaemon::spawn(&script) {
                            if let Ok(res) = fresh.recognize(path, math_mode) {
                                *guard = Some(fresh);
                                if !res.text.is_empty() || !res.boxes.is_empty() {
                                    return Some(res);
                                }
                                return None;
                            }
                        }
                    }
                }
            }
        }

        // 2. Fallback: én-gangs kjøring av ocr_engine.py (--json [--math])
        let mut py_args: Vec<&std::ffi::OsStr> = vec![
            script.as_os_str(),
            std::ffi::OsStr::new("--json"),
            std::ffi::OsStr::new("--ocr"),
        ];
        if math_mode {
            py_args.push(std::ffi::OsStr::new("--math"));
        }
        py_args.push(path.as_os_str());
        let output = Self::execute_python(&py_args).ok()?;
        if output.status.success() {
            let raw = String::from_utf8_lossy(&output.stdout);
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw.trim()) {
                let text = trim_outer_newlines_preserving_indent(
                    val.get("text").and_then(|v| v.as_str()).unwrap_or(""),
                );
                let boxes = parse_ocr_boxes_from_json(&val);
                if !text.is_empty() || !boxes.is_empty() {
                    return Some(RawOcrResult { text, boxes });
                }
                return None;
            }
            let text = trim_outer_newlines_preserving_indent(&raw);
            if !text.is_empty() {
                return Some(RawOcrResult {
                    text,
                    boxes: Vec::new(),
                });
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
                let text = Self::run_win_ocr(path).map(|r| r.text).unwrap_or_default();
                Ok(OcrOutput {
                    text,
                    engine_used: "WinOCR (Norsk/Rask)".to_string(),
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                })
            }
            OcrMode::RapidOcrOnly => {
                let text = Self::run_rapid_ocr(path, false).map(|r| r.text).unwrap_or_default();
                Ok(OcrOutput {
                    text,
                    engine_used: "RapidOCR (Kode/Matte)".to_string(),
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                })
            }
            OcrMode::MathFormula => {
                let rapid_res = Self::run_rapid_ocr(path, true);
                let win_res = Self::run_win_ocr(path);
                let text = match (rapid_res, win_res) {
                    (Some(r), Some(w)) => {
                        // Bevar eventuelle ekte norske ord i oppgavetekst rundt formlene
                        if count_genuine_norwegian_words(&w.text) > 0 {
                            restore_norwegian_diacritics(&r.text, &w.text)
                        } else {
                            r.text
                        }
                    }
                    (Some(r), None) => r.text,
                    (None, Some(w)) => w.text,
                    (None, None) => String::new(),
                };
                Ok(OcrOutput {
                    text,
                    engine_used: "Matte-OCR (∑ ∫ √ + 2D)".to_string(),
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
                        .as_ref()
                        .map(is_win_ocr_high_confidence_fastpath)
                        .unwrap_or(false);

                    if win_fast_ok {
                        (
                            win_res.map(|r| r.text).unwrap_or_default(),
                            "Hybrid → WinOCR (Norsk/Rask)",
                        )
                    } else if has_py {
                        // Steg 2: Bildet er kode, matte, tall-rutenett, tabell eller engelsk ->
                        // kjør RapidOCR+OpenCV+Matte-OCR og fusjoner på 2D-boksnivå!
                        let rapid_res = Self::run_rapid_ocr(path, false);
                        match (win_res, rapid_res) {
                            (Some(w), Some(r)) => fuse_ocr_results_2d(&w, &r),
                            (Some(w), None) => (w.text, "WinOCR"),
                            (None, Some(r)) => (r.text, "RapidOCR"),
                            (None, None) => (String::new(), "Ingen"),
                        }
                    } else {
                        match win_res {
                            Some(w) => (w.text, "WinOCR (Norsk)"),
                            None => (String::new(), "Ingen"),
                        }
                    }
                } else {
                    match Self::run_rapid_ocr(path, false) {
                        Some(r) => (r.text, "RapidOCR"),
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
    // Greske symboler (komplett støtte for alle små/store greske symboler og varianter i matematikk)
    const OPS: &[&str] = &[
        "<=", ">=", "!=", "==", "->", "=>", "&&", "||", "+=", "-=", "::", "..", "&[",
        "≤", "≥", "≠", "≈", "≡", "±", "∓", "×", "÷", "→", "←", "↔", "⇒", "⇐", "⇔",
        "∑", "∏", "∫", "∬", "∭", "∮", "∯", "∰", "⋃", "⋂", "√", "∞", "∂", "∇", "∆",
        "∀", "∃", "¬", "∧", "∨", "∈", "∉", "⊂", "⊃", "⊆", "⊇", "∪", "∩", "∅",
        "ℝ", "ℤ", "ℕ", "ℚ", "ℂ", "⊥", "∥", "‖", "∠", "∝", "·", "⟨", "⟩",
        "α", "β", "γ", "δ", "ε", "ϵ", "ζ", "η", "θ", "ϑ", "ι", "κ", "ϰ", "λ",
        "μ", "ν", "ξ", "π", "ϖ", "ρ", "ϱ", "σ", "ς", "τ", "υ", "φ", "ϕ", "χ", "ψ", "ω",
        "Γ", "Δ", "Θ", "Λ", "Ξ", "Π", "Σ", "Υ", "Φ", "Ψ", "Ω",
        r"\frac", r"\sqrt", r"\begin{", r"\int", r"\iint", r"\iiint", r"\oint", r"\oiint", r"\oiiint",
        r"\sum", r"\prod", r"\nabla", r"\partial", r"\cdot", r"\times", r"\vec", r"\hat",
        r"\alpha", r"\beta", r"\gamma", r"\delta", r"\epsilon", r"\varepsilon", r"\zeta", r"\eta",
        r"\theta", r"\vartheta", r"\iota", r"\kappa", r"\varkappa", r"\lambda", r"\mu", r"\nu",
        r"\xi", r"\pi", r"\varpi", r"\rho", r"\varrho", r"\sigma", r"\varsigma", r"\tau",
        r"\upsilon", r"\phi", r"\varphi", r"\chi", r"\psi", r"\omega",
        r"\Gamma", r"\Delta", r"\Theta", r"\Lambda", r"\Xi", r"\Pi", r"\Sigma", r"\Upsilon",
        r"\Phi", r"\Psi", r"\Omega",
    ];
    let mut total = 0usize;
    for op in OPS {
        total += s.matches(op).count();
    }
    total
}

fn contains_rich_math_symbol(s: &str) -> bool {
    s.contains(r"\frac")
        || s.contains(r"\sqrt")
        || s.contains(r"\begin{")
        || s.contains(r"\int")
        || s.contains(r"\iint")
        || s.contains(r"\iiint")
        || s.contains(r"\oint")
        || s.contains(r"\oiint")
        || s.contains(r"\oiiint")
        || s.contains(r"\sum")
        || s.contains(r"\prod")
        || s.contains(r"\nabla")
        || s.contains(r"\partial")
        || s.contains(r"\vec")
        || s.contains(r"\hat")
        || s.contains(r"\Phi")
        || s.contains(r"\Psi")
        || s.contains(r"\Omega")
        || s.contains(r"\Delta")
        || s.contains(r"\Gamma")
        || s.contains(r"\Theta")
        || s.contains(r"\Lambda")
        || s.contains(r"\Sigma")
        || s.contains(r"\alpha")
        || s.contains(r"\beta")
        || s.contains(r"\gamma")
        || s.contains(r"\theta")
        || s.contains(r"\lambda")
        || s.contains(r"\varphi")
        || s.contains(r"\phi")
        || s.contains(r"\omega")
        || (s.contains('$') && (s.contains('^') || s.contains('_')))
        || s.chars().any(|c| {
            matches!(
                c,
                '∑' | '∏' | '∫' | '∬' | '∭' | '∮' | '∯' | '∰' | '⋃' | '⋂' | '√' | '∞' | '∂' | '∇' | '∆'
                    | '≤' | '≥' | '≠' | '≈' | '≡' | '±' | '∓' | '×' | '÷' | '∝'
                    | '∀' | '∃' | '∄' | '¬' | '∧' | '∨' | '⇒' | '⇐' | '⇔' | '→' | '←' | '↔' | '↦'
                    | '∈' | '∉' | '⊂' | '⊃' | '⊆' | '⊇' | '∪' | '∩' | '∅'
                    | 'ℝ' | 'ℤ' | 'ℕ' | 'ℚ' | 'ℂ' | '⊥' | '∥' | '‖' | '∠' | '⟨' | '⟩'
                    | 'α' | 'β' | 'γ' | 'δ' | 'ε' | 'ϵ' | 'ζ' | 'η' | 'θ' | 'ϑ' | 'ι' | 'κ' | 'ϰ' | 'λ'
                    | 'μ' | 'ν' | 'ξ' | 'π' | 'ϖ' | 'ρ' | 'ϱ' | 'σ' | 'ς' | 'τ' | 'υ' | 'φ' | 'ϕ' | 'χ' | 'ψ' | 'ω'
                    | 'Γ' | 'Δ' | 'Θ' | 'Λ' | 'Ξ' | 'Π' | 'Σ' | 'Υ' | 'Φ' | 'Ψ' | 'Ω'
            )
        })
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

/// Returnerer `true` dersom et token trolig er en skråstreket kode-null (`0` lest som `ø`/`Ø`),
/// f.eks. `ø`, `Ø`, `Iøøø`, `Ieø`, `Ieøø`, `leø`, `1ø0`, `5ø`.
fn is_slashed_zero_token(trimmed: &str) -> bool {
    if trimmed.is_empty() {
        return false;
    }
    if trimmed == "Ø" || trimmed == "ø" {
        return true;
    }
    if !(trimmed.contains('ø') || trimmed.contains('Ø')) {
        return false;
    }
    if trimmed
        .chars()
        .any(|c| matches!(c, 'æ' | 'å' | 'Æ' | 'Å'))
    {
        return false;
    }
    if trimmed.starts_with("Ie")
        || trimmed.starts_with("le")
        || trimmed.chars().any(|c| c.is_ascii_digit())
    {
        return true;
    }
    // Kun tegn som typisk blandes med '1' og '0' (f.eks. 'Iøøø', 'løø', 'Iøo')
    let all_homoglyph = trimmed.chars().all(|c| {
        c.is_ascii_digit()
            || matches!(c, 'i' | 'I' | 'l' | 'e' | 'o' | 'O' | 'ø' | 'Ø')
    });
    all_homoglyph
        && (trimmed.contains("øø")
            || trimmed.contains("ØØ")
            || trimmed.starts_with('I')
            || trimmed.starts_with('l'))
}

/// Teller hvor mange "falske" ø/Ø-tegn som trolig stammer fra skråstreket kode-null `0`
/// (f.eks. `Iøøø`, `Ieø`, `Ieøø`, `= Ø;`, `else ø.`).
fn count_slashed_zero_artifacts(s: &str) -> usize {
    let mut hits = 0usize;
    for tok in s.split_whitespace() {
        let trimmed = tok.trim_matches(|c: char| !c.is_alphanumeric());
        if is_slashed_zero_token(trimmed) {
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
            if is_slashed_zero_token(clean) {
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
/// Inkluderer også kontekstuell gjenoppretting av det 1-bokstavs norske ordet `å` (`til å`, `for å`, `å regne` ...)
/// basert på eksakte naboord i `win_text` (rører aldri engelsk `a` eller versal variabel `A`!).
pub(crate) fn restore_norwegian_diacritics(base: &str, win_text: &str) -> String {
    let mut dict: HashMap<String, String> = HashMap::new();
    let mut prev_before_aa: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut next_after_aa: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut next_after_aa_cap: std::collections::HashSet<String> = std::collections::HashSet::new();

    let win_words: Vec<String> = win_text
        .split_whitespace()
        .map(|raw| raw.trim_matches(|c: char| !c.is_alphabetic()).to_string())
        .filter(|w| !w.is_empty())
        .collect();

    for (wi, clean) in win_words.iter().enumerate() {
        // Gjenopprett sammenslåtte 2- og 3-ordssekvenser fra RapidOCR (f.eks. "Regnut" -> "Regn ut", "Eidet" -> "E i det",
        // "Cer" -> "C er", "npekende" -> "n pekende") når WinOCR har mellomrom mellom ordene!
        if wi + 1 < win_words.len()
            && clean.chars().all(|c| c.is_alphabetic())
            && win_words[wi + 1].chars().all(|c| c.is_alphabetic())
            && ((clean.chars().count() >= 2 && win_words[wi + 1].chars().count() >= 2)
                || (clean.chars().count() == 1
                    && ((clean.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                        && matches!(win_words[wi + 1].as_str(), "er" | "og" | "av" | "til"))
                        || win_words[wi + 1].chars().count() >= 4)))
        {
            let joined = format!(
                "{}{}",
                fold_norwegian_single_char(clean).to_lowercase(),
                fold_norwegian_single_char(&win_words[wi + 1]).to_lowercase()
            );
            let min_len = if clean.chars().count() == 1 { 3 } else { 5 };
            if joined.chars().count() >= min_len
                && !win_words
                    .iter()
                    .any(|w| fold_norwegian_single_char(w).to_lowercase() == joined)
                && !dict.contains_key(&joined)
            {
                dict.insert(joined, format!("{} {}", clean, win_words[wi + 1]));
            }
        }
        if wi + 2 < win_words.len()
            && clean.chars().count() >= 1
            && win_words[wi + 1].chars().count() >= 1
            && win_words[wi + 2].chars().count() >= 2
            && clean.chars().all(|c| c.is_alphabetic())
            && win_words[wi + 1].chars().all(|c| c.is_alphabetic())
            && win_words[wi + 2].chars().all(|c| c.is_alphabetic())
        {
            let joined3 = format!(
                "{}{}{}",
                fold_norwegian_single_char(clean).to_lowercase(),
                fold_norwegian_single_char(&win_words[wi + 1]).to_lowercase(),
                fold_norwegian_single_char(&win_words[wi + 2]).to_lowercase()
            );
            if joined3.chars().count() >= 5 && !dict.contains_key(&joined3) {
                dict.insert(
                    joined3,
                    format!("{} {} {}", clean, win_words[wi + 1], win_words[wi + 2]),
                );
            }
        }
        if clean == "å" {
            if wi > 0 {
                let p = fold_norwegian_single_char(&win_words[wi - 1]).to_lowercase();
                if p.chars().count() >= 2 {
                    prev_before_aa.insert(p.clone());
                    // Også gjenopprett hvis RapidOCR slo sammen f.eks. "til å" -> "tila" eller "for å" -> "fora"
                    if matches!(p.as_str(), "til" | "for" | "ved" | "med" | "uten") {
                        dict.insert(format!("{}a", p), format!("{} å", win_words[wi - 1]));
                    }
                }
            }
            if wi + 1 < win_words.len() {
                let n = fold_norwegian_single_char(&win_words[wi + 1]).to_lowercase();
                if n.chars().count() >= 2 {
                    next_after_aa.insert(n);
                }
            }
            continue;
        }
        if clean == "Å" {
            if wi + 1 < win_words.len() {
                let n = fold_norwegian_single_char(&win_words[wi + 1]).to_lowercase();
                if n.chars().count() >= 2 {
                    next_after_aa_cap.insert(n);
                }
            }
            continue;
        }
        if clean.chars().count() < 2 || !clean.chars().any(is_norwegian_diacritic) {
            continue;
        }
        if is_slashed_zero_token(clean) {
            continue;
        }
        dict.insert(fold_norwegian_to_ascii(clean).to_lowercase(), clean.to_string());
        dict.insert(
            fold_norwegian_single_char(clean).to_lowercase(),
            clean.to_string(),
        );
    }
    if dict.is_empty() && prev_before_aa.is_empty() && next_after_aa.is_empty() && next_after_aa_cap.is_empty() {
        return base.to_string();
    }

    // Splitt `base` i ord og skilletegn slik at vi kan sjekke forrige/neste ord for `a` -> `å`
    let mut tokens: Vec<(bool, &str)> = Vec::new();
    let mut chars = base.char_indices().peekable();
    while let Some((start, ch)) = chars.next() {
        let is_alpha = ch.is_alphabetic();
        let mut end = start + ch.len_utf8();
        while let Some(&(next_i, next_c)) = chars.peek() {
            if next_c.is_alphabetic() == is_alpha {
                end = next_i + next_c.len_utf8();
                chars.next();
            } else {
                break;
            }
        }
        tokens.push((is_alpha, &base[start..end]));
    }

    let mut out = String::with_capacity(base.len() + 16);
    for ti in 0..tokens.len() {
        let (is_alpha, tok) = tokens[ti];
        if !is_alpha {
            out.push_str(tok);
            continue;
        }
        // Hvis et siffer ble limt rett inn i et norsk småord uten mellomrom (f.eks. "0og planet:" -> "0 og planet:")
        if ti > 0
            && !tokens[ti - 1].0
            && tokens[ti - 1]
                .1
                .chars()
                .last()
                .map(|c| c.is_ascii_digit())
                .unwrap_or(false)
            && matches!(tok, "og" | "eller" | "til" | "er" | "av" | "på" | "pa")
        {
            out.push(' ');
        }
        // Hvis et genitiv-apostrof-ord mistet mellomrom etter `'` (f.eks. "Stokes'teorem" når WinOCR har "Stokes' teorem")
        if ti >= 2
            && !tokens[ti - 1].0
            && tokens[ti - 1].1 == "'"
            && tokens[ti - 2].0
            && tokens[ti - 2].1.ends_with('s')
            && tok.chars().count() >= 3
        {
            let prev_apos = format!("{}'", tokens[ti - 2].1);
            if win_text.contains(&format!("{} {}", prev_apos, tok)) {
                out.push(' ');
            }
        }
        if tok == "a" && (!prev_before_aa.is_empty() || !next_after_aa.is_empty()) {
            let prev_w = (0..ti)
                .rev()
                .find(|&k| tokens[k].0)
                .map(|k| fold_norwegian_single_char(tokens[k].1).to_lowercase());
            let next_w = ((ti + 1)..tokens.len())
                .find(|&k| tokens[k].0)
                .map(|k| fold_norwegian_single_char(tokens[k].1).to_lowercase());
            let prev_hit = prev_w.as_ref().map(|p| prev_before_aa.contains(p)).unwrap_or(false);
            let next_hit = next_w.as_ref().map(|n| next_after_aa.contains(n)).unwrap_or(false);
            if prev_hit || next_hit {
                out.push('å');
                continue;
            }
        } else if tok == "A" && !next_after_aa_cap.is_empty() {
            let next_w = ((ti + 1)..tokens.len())
                .find(|&k| tokens[k].0)
                .map(|k| fold_norwegian_single_char(tokens[k].1).to_lowercase());
            if next_w.as_ref().map(|n| next_after_aa_cap.contains(n)).unwrap_or(false) {
                out.push('Å');
                continue;
            }
        }

        if !tok.chars().any(is_norwegian_diacritic) {
            if let Some(restored) = dict.get(&tok.to_lowercase()) {
                // Bevar stor forbokstav dersom ordet i `base` hadde stor forbokstav
                let base_upper = tok.chars().next().map(|c| c.is_uppercase()).unwrap_or(false);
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
        out.push_str(tok);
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

/// Returnerer `true` hvis tegnet er et typisk Unicode-listepunkt (`•`, `●`, `▪`, `◦`, `·` m.fl.).
fn is_unicode_list_bullet(c: char) -> bool {
    matches!(
        c,
        '•' | '●' | '▪' | '■' | '◦' | '‣' | '⁃' | '∙' | '·' | '○' | '\u{f0b7}'
    )
}

/// Normaliserer innledende listepunkt-symboler på starten av en rad til `*` / `* `.
fn normalize_leading_bullet_text(s: &str) -> String {
    let trimmed = s.trim();
    let mut chars = trimmed.chars();
    if let Some(first) = chars.next() {
        if is_unicode_list_bullet(first) {
            let rest = chars.as_str().trim_start();
            if rest.is_empty() {
                return "*".to_string();
            }
            return format!("* {}", rest);
        }
    }
    trimmed.to_string()
}

/// Normaliserer tankestrek/minus-Unicode (`—`, `–`, `−`) foran sifre til vanlig ASCII `-`.
fn normalize_numeric_dashes(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for i in 0..chars.len() {
        let c = chars[i];
        let is_dash = matches!(c, '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2015}' | '\u{2212}');
        let prev_is_word = i > 0 && chars[i - 1].is_alphanumeric();
        let next_is_digit = i + 1 < chars.len() && chars[i + 1].is_ascii_digit();
        if is_dash && !prev_is_word && next_is_digit {
            out.push('-');
        } else {
            out.push(c);
        }
    }
    out
}

fn median_f64(vals: &mut [f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    }
}

/// 2D proporsjonal romlig layout-rekonstruksjon i Rust:
/// Bevarer avstander i BÅDE bredde (kolonner/mellomrom) og høyde (tomme rader)
/// basert på eksakte pikselkoordinater for hver tekstboks.
pub(crate) fn reconstruct_2d_spatial_layout(boxes: &[OcrBox]) -> String {
    if boxes.is_empty() {
        return String::new();
    }

    let mut sorted: Vec<OcrBox> = boxes
        .iter()
        .filter_map(|b| {
            let t = normalize_numeric_dashes(b.text.trim());
            if t.is_empty() {
                None
            } else {
                let mut nb = b.clone();
                nb.text = t;
                Some(nb)
            }
        })
        .collect();

    if sorted.is_empty() {
        return String::new();
    }

    sorted.sort_by(|a, b| {
        a.top
            .partial_cmp(&b.top)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                a.left
                    .partial_cmp(&b.left)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    // 1. Grupper bokser til visuelle rader
    let mut rows: Vec<Vec<OcrBox>> = Vec::new();
    for b in &sorted {
        let mut best_row: Option<usize> = None;
        let mut best_score = 0.0f64;

        for (ri, r) in rows.iter().enumerate() {
            let r_top = r.iter().map(|x| x.top).fold(f64::INFINITY, f64::min);
            let r_bot = r.iter().map(|x| x.bottom).fold(f64::NEG_INFINITY, f64::max);
            let r_h = (r_bot - r_top).max(1.0);
            let ov = (b.bottom.min(r_bot) - b.top.max(r_top)).max(0.0);
            let min_h = b.height().min(r_h);
            let ratio = if min_h > 0.0 { ov / min_h } else { 0.0 };
            let row_cy = r.iter().map(|x| x.center_y()).sum::<f64>() / r.len() as f64;
            let center_close = (b.center_y() - row_cy).abs() <= min_h * 0.65;

            if ratio > 0.32 || center_close {
                let sc = ratio + if center_close { 0.25 } else { 0.0 };
                if sc > best_score {
                    best_score = sc;
                    best_row = Some(ri);
                }
            }
        }

        if let Some(ri) = best_row {
            rows[ri].push(b.clone());
        } else {
            rows.push(vec![b.clone()]);
        }
    }

    struct RowStat {
        boxes: Vec<OcrBox>,
        cy: f64,
        h: f64,
        top: f64,
        bot: f64,
    }

    let mut row_stats: Vec<RowStat> = Vec::with_capacity(rows.len());
    for mut r in rows {
        r.sort_by(|a, b| {
            a.left
                .partial_cmp(&b.left)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut cys: Vec<f64> = r.iter().map(|b| b.center_y()).collect();
        let mut hs: Vec<f64> = r.iter().map(|b| b.height()).collect();
        let cy = median_f64(&mut cys);
        let h = median_f64(&mut hs).max(1.0);
        row_stats.push(RowStat {
            boxes: r,
            cy,
            h,
            top: cy - 0.5 * h,
            bot: cy + 0.5 * h,
        });
    }
    row_stats.sort_by(|a, b| {
        a.cy.partial_cmp(&b.cy)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // 2. Estimer median bokstavhøyde og tegnbredde (char_w) i originale piksler
    let mut med_h_vec: Vec<f64> = if row_stats.len() >= 3 {
        row_stats.iter().map(|r| r.h).collect()
    } else {
        sorted.iter().map(|b| b.height()).collect()
    };
    let med_h = median_f64(&mut med_h_vec).max(6.0);

    let mut per_char: Vec<f64> = sorted
        .iter()
        .filter_map(|b| {
            let n = b.text.chars().count();
            if n >= 3 {
                Some(b.width() / n as f64)
            } else {
                None
            }
        })
        .collect();
    if per_char.is_empty() {
        per_char = sorted
            .iter()
            .filter_map(|b| {
                let n = b.text.chars().count();
                if n >= 2 {
                    Some(b.width() / n as f64)
                } else {
                    None
                }
            })
            .collect();
    }

    let char_w = if !per_char.is_empty() {
        median_f64(&mut per_char).clamp((med_h * 0.42).max(4.5), med_h * 0.98)
    } else {
        let mut ws: Vec<f64> = sorted.iter().map(|b| b.width()).collect();
        (median_f64(&mut ws) * 1.25).clamp((med_h * 0.50).max(4.5), med_h * 0.95)
    };

    let global_min_x = sorted.iter().map(|b| b.left).fold(f64::INFINITY, f64::min);
    let global_max_x = sorted
        .iter()
        .map(|b| b.right)
        .fold(f64::NEG_INFINITY, f64::max);
    let raw_cols = (global_max_x - global_min_x) / char_w;
    const MAX_GRID_COLS: f64 = 110.0;
    let grid_char_w = if raw_cols <= MAX_GRID_COLS {
        char_w
    } else {
        (global_max_x - global_min_x) / MAX_GRID_COLS
    };

    // 3. Kolonne-snapping av venstreankere (eliminerer 1-3 px jitter på vertikalt justerte kolonner!)
    let mut anchor_xs: Vec<f64> = Vec::new();
    for r in &row_stats {
        if r.boxes.is_empty() {
            continue;
        }
        anchor_xs.push(r.boxes[0].left);
        for j in 1..r.boxes.len() {
            if (r.boxes[j].left - r.boxes[j - 1].right) > char_w * 1.75 {
                anchor_xs.push(r.boxes[j].left);
            }
        }
    }
    anchor_xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let mut clusters: Vec<(f64, f64, f64)> = Vec::new();
    let snap_tol = char_w * 0.45;
    let mut idx_a = 0usize;
    while idx_a < anchor_xs.len() {
        let start_x = anchor_xs[idx_a];
        let mut grp = vec![start_x];
        idx_a += 1;
        while idx_a < anchor_xs.len() && (anchor_xs[idx_a] - start_x) <= snap_tol {
            grp.push(anchor_xs[idx_a]);
            idx_a += 1;
        }
        let lo = grp[0];
        let hi = *grp.last().unwrap();
        let med = median_f64(&mut grp);
        clusters.push((lo, hi, med));
    }

    let snap_x = |x: f64| -> f64 {
        for &(lo, hi, med) in &clusters {
            if x >= lo - 0.5 && x <= hi + 0.5 {
                return med;
            }
        }
        x
    };
    let snapped_min_x = if let Some(first) = clusters.first() {
        global_min_x.min(first.2)
    } else {
        global_min_x
    };

    // 4. Estimer vertikal linjeavstand (line_pitch) via minimum-klynge for eksakt høydebevaring
    let mut normal_dys: Vec<f64> = Vec::new();
    for i in 1..row_stats.len() {
        let dy = row_stats[i].cy - row_stats[i - 1].cy;
        if dy >= med_h * 0.85 && dy <= med_h * 2.65 {
            normal_dys.push(dy);
        }
    }
    let line_pitch = if !normal_dys.is_empty() {
        let min_dy = normal_dys.iter().copied().fold(f64::INFINITY, f64::min);
        let mut unit_cluster: Vec<f64> = normal_dys
            .into_iter()
            .filter(|&d| d <= min_dy * 1.38)
            .collect();
        median_f64(&mut unit_cluster).max(1.0)
    } else {
        (med_h * 1.55).max(10.0)
    };

    let mut out_lines: Vec<String> = Vec::new();
    for i in 0..row_stats.len() {
        let cur = &row_stats[i];
        if i > 0 {
            let prev = &row_stats[i - 1];
            let effective_dy = if prev.h.max(cur.h) > 1.45 * prev.h.min(cur.h) {
                (cur.top - prev.bot).max(0.0) + prev.h.min(cur.h)
            } else {
                cur.cy - prev.cy
            };
            let ratio = effective_dy / line_pitch;
            if ratio >= 1.52 {
                let blanks = ((ratio.round() as isize) - 1).clamp(1, 12) as usize;
                for _ in 0..blanks {
                    out_lines.push(String::new());
                }
            }
        }

        let mut row_str = String::new();
        let mut cur_col = 0usize;
        let mut prev_box: Option<&OcrBox> = None;
        let mut prev_was_leading_bullet = false;

        for b in &cur.boxes {
            let box_text = if prev_box.is_none() {
                normalize_leading_bullet_text(&b.text)
            } else {
                b.text.clone()
            };

            if prev_box.is_none() {
                let x_snap = snap_x(b.left);
                let indent_px = (x_snap - snapped_min_x).max(0.0);
                if indent_px > char_w * 0.75 && row_stats.len() >= 2 {
                    let target_col = ((indent_px / grid_char_w).round() as usize).clamp(1, 110);
                    for _ in 0..target_col {
                        row_str.push(' ');
                    }
                    cur_col = target_col;
                }
            } else if let Some(pb) = prev_box {
                let h_gap = b.left - pb.right;
                if prev_was_leading_bullet && h_gap <= char_w * 4.0 {
                    row_str.push(' ');
                    cur_col += 1;
                } else if h_gap > char_w * 1.75 {
                    let x_snap = snap_x(b.left);
                    let target_col =
                        (((x_snap - snapped_min_x).max(0.0)) / grid_char_w).round() as usize;
                    let spaces = if target_col > cur_col + 1 {
                        (target_col - cur_col).min(80)
                    } else {
                        ((h_gap / grid_char_w).round() as usize).clamp(2, 80)
                    };
                    for _ in 0..spaces {
                        row_str.push(' ');
                    }
                    cur_col += spaces;
                } else if h_gap > char_w * 0.18 {
                    let prev_end = pb.text.chars().last().unwrap_or(' ');
                    let cur_start = box_text.chars().next().unwrap_or(' ');
                    if !(prev_end == '-' && cur_start.is_ascii_digit() && h_gap <= char_w * 0.45) {
                        row_str.push(' ');
                        cur_col += 1;
                    }
                } else {
                    let prev_end = pb.text.chars().last().unwrap_or(' ');
                    let cur_start = box_text.chars().next().unwrap_or(' ');
                    let glue = matches!(
                        cur_start,
                        '.' | ',' | ';' | ':' | ')' | ']' | '}' | '?' | '!'
                    ) || matches!(prev_end, '(' | '[' | '{' | '\\' | '/')
                        || (prev_end == '-' && cur_start.is_ascii_digit());
                    if !glue {
                        row_str.push(' ');
                        cur_col += 1;
                    }
                }
            }

            prev_was_leading_bullet = prev_box.is_none() && box_text == "*";
            row_str.push_str(&box_text);
            cur_col += box_text.chars().count();
            prev_box = Some(b);
        }

        let trimmed = row_str.trim_end().to_string();
        if !trimmed.is_empty() {
            out_lines.push(trimmed);
        }
    }

    while out_lines.first().map(|l| l.is_empty()).unwrap_or(false) {
        out_lines.remove(0);
    }
    while out_lines.last().map(|l| l.is_empty()).unwrap_or(false) {
        out_lines.pop();
    }
    out_lines.join("\n")
}

/// Beregner overlappsgrad relativt til den minste boksen (`inter / min(area_a, area_b)`).
fn box_containment_overlap(a: &OcrBox, b: &OcrBox) -> f64 {
    let ix1 = a.left.max(b.left);
    let iy1 = a.top.max(b.top);
    let ix2 = a.right.min(b.right);
    let iy2 = a.bottom.min(b.bottom);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let min_area = (a.width() * a.height())
        .min(b.width() * b.height())
        .max(1.0);
    inter / min_area
}

/// Beregner hvor stor andel av `cand` sin horisontale bredde som allerede dekkes av
/// `existing`-bokser på samme visuelle rad (hindre duplikat når WinOCR deler en frase i flere ord).
fn horizontal_row_coverage(cand: &OcrBox, existing: &[OcrBox]) -> f64 {
    let mut intervals: Vec<(f64, f64)> = Vec::new();
    for ex in existing {
        let ov_y = (cand.bottom.min(ex.bottom) - cand.top.max(ex.top)).max(0.0);
        let min_h = cand.height().min(ex.height()).max(1.0);
        if ov_y / min_h < 0.30 {
            continue;
        }
        let x0 = cand.left.max(ex.left);
        let x1 = cand.right.min(ex.right);
        if x1 > x0 {
            intervals.push((x0, x1));
        }
    }
    if intervals.is_empty() {
        return 0.0;
    }
    intervals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut covered = 0.0;
    let mut cur_l = intervals[0].0;
    let mut cur_r = intervals[0].1;
    for (l, r) in intervals.into_iter().skip(1) {
        if l <= cur_r {
            cur_r = cur_r.max(r);
        } else {
            covered += cur_r - cur_l;
            cur_l = l;
            cur_r = r;
        }
    }
    covered += cur_r - cur_l;
    (covered / cand.width()).clamp(0.0, 1.0)
}

/// Sjekker om WinOCR-resultatet inneholder tall-rutenett, negative tall, Kattis-bokser
/// eller flere brede kolonner — der 2D-fusjon med RapidOCR+CC-redning bør kjøres!
fn has_numeric_grid_or_multicolumn_layout(win: &RawOcrResult) -> bool {
    let mut numeric_lines = 0usize;
    let mut wide_col_lines = 0usize;
    for line in win.text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.contains("    ") {
            wide_col_lines += 1;
        }
        let non_ws: usize = trimmed.chars().filter(|c| !c.is_whitespace()).count();
        let num_chars: usize = trimmed
            .chars()
            .filter(|c| c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | ',' | '—' | '–' | '−'))
            .count();
        if non_ws >= 1 && num_chars * 10 >= non_ws * 7 {
            numeric_lines += 1;
        }
    }
    if numeric_lines >= 1 || wide_col_lines >= 1 {
        return true;
    }
    // Også hvis WinOCR har en isolert 1-2 tegns tallboks (f.eks. '1' i en boks til høyre)
    win.boxes.iter().any(|b| {
        let t = b.text.trim();
        !t.is_empty() && t.len() <= 2 && t.chars().all(|c| c.is_ascii_digit() || c == '-')
    })
}

/// Returnerer `true` dersom forbedret Windows OCR allerede ga rent, komplett norsk prosaresultat
/// (uten kode, tall-rutenett, tabellkolonner, skråstreket-null eller tapte operatorer).
fn is_win_ocr_high_confidence_fastpath(win: &RawOcrResult) -> bool {
    let s = win.text.trim();
    if s.chars().filter(|c| c.is_alphanumeric()).count() < 12 {
        return false;
    }
    if looks_like_code(s) {
        return false;
    }
    if count_slashed_zero_artifacts(s) > 0 || count_dropped_operator_gaps(s) > 0 {
        return false;
    }
    if has_numeric_grid_or_multicolumn_layout(win) {
        return false;
    }
    if s.contains('<')
        || s.contains('>')
        || s.contains('=')
        || s.contains('^')
        || contains_rich_math_symbol(s)
        || s.contains("dx")
        || s.contains("dt")
        || s.contains("lim")
    {
        return false;
    }
    count_genuine_norwegian_words(s) >= 1
}

/// 2D koordinat-fusjon mellom WinOCR-bokser og RapidOCR-bokser (inkl. OpenCV CC-sifferredning):
/// - Beholder ALLE unike tall/ord fra BEGGE motorer på sine eksakte `(x, y)`-koordinater
///   (f.eks. `-4 4` og `-4 -4` fra RapidOCR + isolerte tall/norske ord fra WinOCR)!
/// - Rekonstruerer endelig 2D-avstand i BÅDE bredde og høyde på det sammenslåtte boks-settet!
pub(crate) fn fuse_ocr_boxes_2d(
    win_boxes: &[OcrBox],
    win_text: &str,
    rapid_boxes: &[OcrBox],
    rapid_text: &str,
) -> (String, &'static str) {
    if win_boxes.is_empty() || rapid_boxes.is_empty() {
        return fuse_ocr_outputs(win_text, rapid_text);
    }

    let w_trim = win_text.trim();
    let r_trim = rapid_text.trim();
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

    let r_has_rich_math = contains_rich_math_symbol(r_trim);
    let w_has_rich_math = contains_rich_math_symbol(w_trim);

    let choose_rapid_primary = if (is_code_doc
        && (r_ops > w_ops || w_slashed > 0 || r_alnum > w_alnum + 12))
        || (r_has_rich_math && r_ops > w_ops && !w_has_rich_math)
        || (r_ops > w_ops && w_gaps > r_gaps)
        || (w_slashed >= 2 && r_cjk == 0)
    {
        true
    } else if w_no > 0 && w_gaps == 0 && (r_alnum <= w_alnum + (w_alnum / 5).max(12)) {
        false
    } else {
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
        r_score >= w_score
    };

    if choose_rapid_primary {
        let mut fused: Vec<OcrBox> = rapid_boxes
            .iter()
            .map(|b| {
                let mut nb = b.clone();
                nb.text = normalize_numeric_dashes(&nb.text);
                nb
            })
            .collect();

        // Redde eventuelle udekkede bokser fra WinOCR (f.eks. et enkelt tall eller ord RapidOCR overså)
        // og oppgrader evt. `<`/`>` -> `≤`/`≥` dersom WinOCR verifiserte understrek på samme sted!
        for wb in win_boxes {
            let w_clean = normalize_numeric_dashes(wb.text.trim());
            if w_clean.is_empty() {
                continue;
            }
            if w_clean == "≤" || w_clean == "≥" {
                let target_ascii = if w_clean == "≤" { '<' } else { '>' };
                for fb in &mut fused {
                    if fb.text.contains(target_ascii) && box_containment_overlap(wb, fb) > 0.35 {
                        if fb.text == "<" || fb.text == ">" {
                            fb.text = w_clean.clone();
                        }
                    }
                }
            }
            // Hvis WinOCR gjenkjente et kulepunkt (`•`, `●`, `▪` ...) der RapidOCR feilleste `.` / `:` -> oppgrader til `* `!
            if w_clean
                .chars()
                .next()
                .map(is_unicode_list_bullet)
                .unwrap_or(false)
            {
                let mut upgraded = false;
                for fb in &mut fused {
                    if box_containment_overlap(wb, fb) > 0.30 {
                        let ft = fb.text.trim();
                        if ft.starts_with('.')
                            || ft.starts_with(':')
                            || ft.starts_with('·')
                            || ft.starts_with('-')
                        {
                            let rest = ft[1..].trim_start();
                            fb.text = if rest.is_empty() {
                                "*".to_string()
                            } else {
                                format!("* {}", rest)
                            };
                            upgraded = true;
                        }
                    }
                }
                if upgraded {
                    continue;
                }
            }
            if (is_code_doc || w_slashed > 0) && count_slashed_zero_artifacts(&w_clean) > 0 {
                continue;
            }
            let covered_single = fused
                .iter()
                .any(|fb| box_containment_overlap(wb, fb) > 0.28);
            if covered_single || horizontal_row_coverage(wb, &fused) > 0.50 {
                continue;
            }
            let mut add = wb.clone();
            add.text = w_clean;
            fused.push(add);
        }

        let mut merged = reconstruct_2d_spatial_layout(&fused);
        if is_code_doc {
            merged = restore_code_braces(&merged, w_trim);
        }
        if w_no > 0 || w_trim.chars().any(is_norwegian_diacritic) {
            merged = restore_norwegian_diacritics(&merged, w_trim);
            return (merged, "Hybrid 2D (RapidOCR + Norsk)");
        }
        (merged, "Hybrid 2D (RapidOCR + WinOCR)")
    } else {
        let mut fused: Vec<OcrBox> = win_boxes
            .iter()
            .map(|b| {
                let mut nb = b.clone();
                nb.text = normalize_numeric_dashes(&nb.text);
                nb
            })
            .collect();

        // Redde udekkede bokser fra RapidOCR+CC (f.eks. `-4 4` og `-4 -4` som WinOCR droppet!),
        // OG korriger skråstreket-null (`2øø` -> `200`), `O`/`l` -> `0`/`1`, og `<`/`>` -> `≤`/`≥`!
        for rb in rapid_boxes {
            if rb.score < 0.20 {
                continue;
            }
            let r_clean = normalize_numeric_dashes(rb.text.trim());
            if r_clean.is_empty() {
                continue;
            }
            if r_clean.chars().any(is_cjk) {
                continue;
            }

            // Oppgrader overlappende WinOCR-bokser med rike mattesymboler (∑, ∏, ∫, √, ∞, ∂, ∇, π, α..ω, \frac, ≤, ≥, ≠, ≈, ±, ∈, ∀, ∃, ⇒, ℝ...)
            if contains_rich_math_symbol(&r_clean) {
                let mut replaced_any = false;
                for fb in &mut fused {
                    if !contains_rich_math_symbol(&fb.text)
                        && !fb.text.chars().any(is_norwegian_diacritic)
                        && box_containment_overlap(fb, rb) > 0.35
                    {
                        fb.text = r_clean.clone();
                        replaced_any = true;
                    }
                }
                if replaced_any {
                    continue;
                }
            }

            // Oppgrader overlappende WinOCR `<` / `>` til `≤` / `≥` når RapidOCR piksel-verifiserte understrek
            if r_clean == "≤" || r_clean == "≥" {
                let target_ascii = if r_clean == "≤" { "<" } else { ">" };
                for fb in &mut fused {
                    if fb.text == target_ascii && box_containment_overlap(fb, rb) > 0.35 {
                        fb.text = r_clean.clone();
                    }
                }
            }

            // Sjekk om en eksisterende WinOCR-boks under `rb` har skråstreket kode-null (`2øø` -> `200`)
            // eller feillest `O`/`l` der RapidOCR ser siffer (`0`/`1`)
            if r_clean.chars().any(|c| c.is_ascii_digit()) {
                for fb in &mut fused {
                    let fb_trim = fb.text.trim_matches(|c: char| !c.is_alphanumeric());
                    let is_digit_homoglyph = matches!(fb_trim, "O" | "o" | "l" | "I")
                        && matches!(r_clean.as_str(), "0" | "1");
                    if (is_slashed_zero_token(fb_trim) || is_digit_homoglyph)
                        && box_containment_overlap(fb, rb) > 0.45
                    {
                        fb.text = r_clean.clone();
                    }
                }
            }

            let cov_single = fused
                .iter()
                .any(|fb| box_containment_overlap(rb, fb) > 0.28);
            let cov_row = horizontal_row_coverage(rb, &fused);
            if cov_single || cov_row > 0.50 {
                continue;
            }
            // Hvis en ny RapidOCR-boks delvis overlapper en enslig liten ikke-norsk WinOCR-boks (f.eks. bare '4' av '-4 4'),
            // fjern den ufullstendige delboksen så vi aldri får duplikater.
            fused.retain(|fb| {
                let ov = box_containment_overlap(fb, rb);
                if ov > 0.65 && !fb.text.chars().any(is_norwegian_diacritic) {
                    false
                } else {
                    true
                }
            });
            let mut add = rb.clone();
            add.text = r_clean;
            fused.push(add);
        }

        let merged = reconstruct_2d_spatial_layout(&fused);
        if w_no > 0 {
            (merged, "Hybrid 2D (WinOCR Norsk + RapidOCR)")
        } else {
            (merged, "Hybrid 2D (WinOCR + RapidOCR)")
        }
    }
}

fn fuse_ocr_results_2d(win: &RawOcrResult, rapid: &RawOcrResult) -> (String, &'static str) {
    fuse_ocr_boxes_2d(&win.boxes, &win.text, &rapid.boxes, &rapid.text)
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
