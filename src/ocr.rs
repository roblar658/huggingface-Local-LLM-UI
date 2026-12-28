use anyhow::{anyhow, Result};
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

/// OCR-modus for den integrerte `ocr_strata_trainer`-modellen (2D ResNet-CNN + Transformer, Iterasjon 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OcrMode {
    /// Flerlinje dokument-OCR (linjer, 2D-matematikk, ASCII-tabeller, ASCII-ruter og beam search, beam=4) — høyest kvalitet.
    DocumentBeam,
    /// Rask flerlinje dokument-OCR (linjer, ASCII-tabeller/-ruter og batched greedy dekoding, beam=1).
    DocumentFast,
    /// Enkeltlinje / enkeltformel direkte til 384×96-modellen uten linjesplitting (beam=4).
    SingleLine,
}

impl OcrMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::DocumentBeam => "OCR Strata (Dokument)",
            Self::DocumentFast => "OCR Strata (Hurtig)",
            Self::SingleLine => "OCR Strata (Enkeltlinje)",
        }
    }

    pub fn document_mode(self) -> bool {
        !matches!(self, Self::SingleLine)
    }

    pub fn beam_size(self) -> usize {
        match self {
            Self::DocumentBeam | Self::SingleLine => 4,
            Self::DocumentFast => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OcrOutput {
    pub text: String,
    pub engine_used: String,
    pub elapsed_ms: u64,
}

/// Fjerner kun tomme linjer i topp/bunn og trailing whitespace per linje, men bevarer
/// eventuelt horisontalt innrykk på linjene.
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

/// Holder én varm `python tools/ocr_strata_server.py --serve`-prosess i live mellom bilder
/// slik at PyTorch-modellen (`best_model.pt`) kun lastes én gang per økt!
struct OcrStrataDaemon {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl OcrStrataDaemon {
    fn spawn(script: &Path) -> Result<Self> {
        let mut last_err = String::new();
        for py_bin in OcrEngine::python_candidates() {
            let mut cmd = OcrEngine::new_cmd(&py_bin);
            cmd.arg(script)
                .arg("--serve")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());

            match cmd.spawn() {
                Ok(mut child) => {
                    if let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) {
                        let mut reader = BufReader::new(stdout);
                        let mut ready_line = String::new();
                        if reader.read_line(&mut ready_line).is_ok() {
                            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&ready_line)
                            {
                                if val.get("ready").and_then(|v| v.as_bool()) == Some(true) {
                                    return Ok(Self {
                                        child,
                                        stdin,
                                        stdout: reader,
                                    });
                                }
                                if let Some(err) = val.get("error").and_then(|v| v.as_str()) {
                                    last_err = format!("{}: {}", py_bin.display(), err);
                                }
                            } else if !ready_line.trim().is_empty() {
                                last_err = format!(
                                    "{}: uventet svar: {}",
                                    py_bin.display(),
                                    ready_line.trim()
                                );
                            }
                        }
                        if let Some(mut stderr) = child.stderr.take() {
                            let mut err_buf = String::new();
                            let _ = stderr.read_to_string(&mut err_buf);
                            if !err_buf.trim().is_empty() && last_err.is_empty() {
                                last_err =
                                    format!("{}: {}", py_bin.display(), err_buf.trim());
                            }
                        }
                        let _ = child.kill();
                        let _ = child.wait();
                    } else {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                }
                Err(e) => {
                    if last_err.is_empty() {
                        last_err = format!("{}: {}", py_bin.display(), e);
                    }
                }
            }
        }
        Err(anyhow!(
            "Kunne ikke starte OCR Strata-tjenesten (krever Python med torch, numpy og Pillow). Detaljer: {}",
            if last_err.is_empty() {
                "ingen fungerende Python-tolk funnet"
            } else {
                &last_err
            }
        ))
    }

    fn send_request(&mut self, req: &serde_json::Value) -> Result<serde_json::Value> {
        let mut payload = req.to_string();
        payload.push('\n');
        self.stdin.write_all(payload.as_bytes())?;
        self.stdin.flush()?;

        let mut resp_line = String::new();
        let n = self.stdout.read_line(&mut resp_line)?;
        if n == 0 {
            return Err(anyhow!("OCR Strata-tjenesten avsluttet uventet"));
        }
        let val: serde_json::Value = serde_json::from_str(&resp_line)?;
        Ok(val)
    }

    fn recognize(&mut self, image_path: &Path, mode: OcrMode) -> Result<(String, String)> {
        let req = serde_json::json!({
            "cmd": "ocr",
            "path": image_path.to_string_lossy(),
            "document_mode": mode.document_mode(),
            "beam_size": mode.beam_size(),
        });
        let val = self.send_request(&req)?;
        if val.get("ok").and_then(|v| v.as_bool()) == Some(true) {
            let text = trim_outer_newlines_preserving_indent(
                val.get("text").and_then(|v| v.as_str()).unwrap_or(""),
            );
            let engine = val
                .get("engine")
                .and_then(|v| v.as_str())
                .unwrap_or("OCR Strata")
                .to_string();
            Ok((text, engine))
        } else {
            let err = val
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("Ukjent OCR Strata-feil");
            Err(anyhow!("{}", err))
        }
    }

    fn grab_clipboard(&mut self, dest_png: &Path, dest_thumb: &Path) -> Result<(usize, usize)> {
        let req = serde_json::json!({
            "cmd": "grab_clipboard",
            "dest_png": dest_png.to_string_lossy(),
            "dest_thumb": dest_thumb.to_string_lossy(),
        });
        let val = self.send_request(&req)?;
        if val.get("ok").and_then(|v| v.as_bool()) == Some(true) {
            let w = val.get("width").and_then(|v| v.as_u64()).unwrap_or(80) as usize;
            let h = val.get("height").and_then(|v| v.as_u64()).unwrap_or(80) as usize;
            Ok((w, h))
        } else {
            let err = val
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("Kunne ikke hente bilde fra utklippstavlen");
            Err(anyhow!("{}", err))
        }
    }

    fn import_image(
        &mut self,
        src_path: &Path,
        dest_png: &Path,
        dest_thumb: &Path,
    ) -> Result<(usize, usize)> {
        let req = serde_json::json!({
            "cmd": "make_thumb",
            "src_path": src_path.to_string_lossy(),
            "dest_png": dest_png.to_string_lossy(),
            "dest_thumb": dest_thumb.to_string_lossy(),
        });
        let val = self.send_request(&req)?;
        if val.get("ok").and_then(|v| v.as_bool()) == Some(true) {
            let w = val.get("width").and_then(|v| v.as_u64()).unwrap_or(80) as usize;
            let h = val.get("height").and_then(|v| v.as_u64()).unwrap_or(80) as usize;
            Ok((w, h))
        } else {
            let err = val
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("Kunne ikke importere bilde");
            Err(anyhow!("{}", err))
        }
    }
}

impl Drop for OcrStrataDaemon {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(b"__QUIT__\n");
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

static STRATA_DAEMON: OnceLock<Mutex<Option<OcrStrataDaemon>>> = OnceLock::new();

fn daemon_slot() -> &'static Mutex<Option<OcrStrataDaemon>> {
    STRATA_DAEMON.get_or_init(|| Mutex::new(None))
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

    /// Prioritert liste av Python-tolker: foretrekker `ocr_strata_trainer\.venv` (CUDA-akselerert PyTorch),
    /// deretter eventuell lokal `.venv`, og til slutt systemets `python`/`py`.
    fn python_candidates() -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = Vec::new();
        if let Ok(custom) = std::env::var("OCR_STRATA_PYTHON") {
            let p = PathBuf::from(custom.trim());
            if p.is_file() {
                out.push(p);
            }
        }
        if let Ok(root) = std::env::var("OCR_STRATA_ROOT") {
            let p = PathBuf::from(root.trim())
                .join(".venv")
                .join("Scripts")
                .join("python.exe");
            if p.is_file() && !out.contains(&p) {
                out.push(p);
            }
        }
        let default_trainer_venv =
            PathBuf::from(r"C:\dev\ocr_strata_trainer\.venv\Scripts\python.exe");
        if default_trainer_venv.is_file() && !out.contains(&default_trainer_venv) {
            out.push(default_trainer_venv);
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let local_venv = dir
                    .join("tools")
                    .join("ocr_strata")
                    .join(".venv")
                    .join("Scripts")
                    .join("python.exe");
                if local_venv.is_file() && !out.contains(&local_venv) {
                    out.push(local_venv);
                }
            }
        }
        out.push(PathBuf::from("python"));
        out.push(PathBuf::from("py"));
        out
    }

    fn get_server_script_path() -> Option<PathBuf> {
        let mut candidates = vec![
            PathBuf::from("tools/ocr_strata_server.py"),
            PathBuf::from(r"tools\ocr_strata_server.py"),
        ];
        if let Ok(exe) = std::env::current_exe() {
            if let Some(p1) = exe.parent() {
                candidates.push(p1.join("tools").join("ocr_strata_server.py"));
                if let Some(p2) = p1.parent() {
                    candidates.push(p2.join("tools").join("ocr_strata_server.py"));
                    if let Some(p3) = p2.parent() {
                        candidates.push(p3.join("tools").join("ocr_strata_server.py"));
                    }
                }
            }
        }
        candidates.into_iter().find(|c| c.is_file())
    }

    fn execute_python(args: &[&std::ffi::OsStr]) -> Result<std::process::Output> {
        let mut last_out: Option<std::process::Output> = None;
        for py_bin in Self::python_candidates() {
            if let Ok(out) = Self::new_cmd(&py_bin).args(args).output() {
                if out.status.success() {
                    return Ok(out);
                }
                if last_out.is_none() || !out.stderr.is_empty() {
                    last_out = Some(out);
                }
            }
        }
        if let Some(out) = last_out {
            return Ok(out);
        }
        Err(anyhow!("Kunne ikke starte Python for OCR Strata"))
    }

    /// Henter bilde fra Windows-utklippstavlen og lagrer fullversjon PNG + 80×80 RGBA-thumbnail.
    /// Hvis OCR Strata-daemonen allerede er varm brukes den direkte (< 20 ms); ellers kjøres
    /// lettvekts CLI-hjelperen uten å importere PyTorch (< 150 ms).
    pub fn grab_clipboard_image(dest_png: &Path, dest_thumb_raw: &Path) -> Result<(usize, usize)> {
        {
            let mut guard = daemon_slot().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref mut daemon) = *guard {
                match daemon.grab_clipboard(dest_png, dest_thumb_raw) {
                    Ok(wh) => return Ok(wh),
                    Err(e) if e.to_string().contains("NO_IMAGE") => return Err(e),
                    Err(_) => {
                        *guard = None;
                    }
                }
            }
        }

        let script = Self::get_server_script_path()
            .ok_or_else(|| anyhow!("Fant ikke tools/ocr_strata_server.py"))?;
        let output = Self::execute_python(&[
            script.as_os_str(),
            std::ffi::OsStr::new("--grab-clipboard"),
            dest_png.as_os_str(),
            dest_thumb_raw.as_os_str(),
        ])?;

        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
            if err.contains("NO_IMAGE") {
                return Err(anyhow!(
                    "NO_IMAGE: Ingen bilde i utklippstavlen. Ta et skjermbilde (f.eks. med Win+Shift+S) først."
                ));
            }
            return Err(anyhow!(
                "Feil ved henting av bilde fra utklippstavlen: {}",
                err
            ));
        }

        Ok(parse_ok_wh(&output.stdout))
    }

    /// Kopierer en vilkårlig bildefil (f.eks. dra-og-slipp) til cache og lager en 80×80 RGBA-thumbnail.
    pub fn import_image_file(
        src_path: &Path,
        dest_png: &Path,
        dest_thumb_raw: &Path,
    ) -> Result<(usize, usize)> {
        if !src_path.exists() {
            return Err(anyhow!("Fant ikke bildefilen: {:?}", src_path));
        }

        {
            let mut guard = daemon_slot().lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref mut daemon) = *guard {
                if let Ok(wh) = daemon.import_image(src_path, dest_png, dest_thumb_raw) {
                    return Ok(wh);
                }
                *guard = None;
            }
        }

        if let Some(script) = Self::get_server_script_path() {
            if let Ok(output) = Self::execute_python(&[
                script.as_os_str(),
                std::ffi::OsStr::new("--import-image"),
                src_path.as_os_str(),
                dest_png.as_os_str(),
                dest_thumb_raw.as_os_str(),
            ]) {
                if output.status.success() {
                    return Ok(parse_ok_wh(&output.stdout));
                }
            }
        }

        std::fs::copy(src_path, dest_png)?;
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

    /// Kjører OCR utelukkende med `ocr_strata_trainer` (2D ResNet-CNN + Transformer)
    /// via varm persistent bakgrunnsprosess med én-gangs CLI-fallback.
    pub fn recognize_file_with_mode(path: &Path, mode: OcrMode) -> Result<OcrOutput> {
        if !path.is_file() {
            return Err(anyhow!("Fant ikke bildefilen: {:?}", path));
        }
        let t0 = Instant::now();
        let script = Self::get_server_script_path()
            .ok_or_else(|| anyhow!("Fant ikke tools/ocr_strata_server.py"))?;

        // 1. Bruk varm persistent daemon slik at modellen kun lastes én gang
        {
            let mut guard = daemon_slot().lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                if let Ok(d) = OcrStrataDaemon::spawn(&script) {
                    *guard = Some(d);
                }
            }
            if let Some(ref mut daemon) = *guard {
                match daemon.recognize(path, mode) {
                    Ok((text, engine_used)) => {
                        return Ok(OcrOutput {
                            text,
                            engine_used,
                            elapsed_ms: t0.elapsed().as_millis() as u64,
                        });
                    }
                    Err(_) => {
                        // Start på nytt én gang dersom daemonen falt ut
                        *guard = None;
                        if let Ok(mut fresh) = OcrStrataDaemon::spawn(&script) {
                            if let Ok((text, engine_used)) = fresh.recognize(path, mode) {
                                *guard = Some(fresh);
                                return Ok(OcrOutput {
                                    text,
                                    engine_used,
                                    elapsed_ms: t0.elapsed().as_millis() as u64,
                                });
                            }
                        }
                    }
                }
            }
        }

        // 2. Fallback: én-gangs CLI-kjøring av tools/ocr_strata_server.py
        let beam_str = mode.beam_size().to_string();
        let mode_flag = if mode.document_mode() {
            "--document"
        } else {
            "--single"
        };
        let output = Self::execute_python(&[
            script.as_os_str(),
            std::ffi::OsStr::new("--ocr"),
            std::ffi::OsStr::new("--json"),
            std::ffi::OsStr::new(mode_flag),
            std::ffi::OsStr::new("--beam"),
            std::ffi::OsStr::new(&beam_str),
            path.as_os_str(),
        ])?;

        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(anyhow!("OCR Strata feilet: {}", err));
        }

        let raw = String::from_utf8_lossy(&output.stdout);
        let val: serde_json::Value = serde_json::from_str(raw.trim())
            .map_err(|e| anyhow!("Ugyldig JSON fra OCR Strata: {}", e))?;
        let text = trim_outer_newlines_preserving_indent(
            val.get("text").and_then(|v| v.as_str()).unwrap_or(""),
        );
        let engine_used = val
            .get("engine")
            .and_then(|v| v.as_str())
            .unwrap_or("OCR Strata")
            .to_string();

        Ok(OcrOutput {
            text,
            engine_used,
            elapsed_ms: t0.elapsed().as_millis() as u64,
        })
    }

    /// Snarvei med standard `DocumentBeam`-modus.
    #[allow(dead_code)]
    pub fn recognize_file(path: &Path) -> Result<String> {
        Ok(Self::recognize_file_with_mode(path, OcrMode::DocumentBeam)?.text)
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
