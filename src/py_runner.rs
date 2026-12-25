//! Trådbasert Python 3-kjører med integrert `cProfile`-profilering, manuelt `stdin`-input
//! (både batch/sample-input og valgfri interaktiv linje-for-linje input), sanntids strømming av
//! stdout/stderr, tidsavbrudd og formatering av resultat tilbake til aktiv chattråd.

use crate::chat_db::StoredMessage;
use eframe::egui;
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

static NEXT_RUN_SEQ: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// 1. KONFIGURASJON & DATATYPER
// ============================================================================

#[derive(Debug, Clone)]
pub struct PythonRuntimeInfo {
    pub program: String,
    pub prefix_args: Vec<String>,
    pub version: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileSortKey {
    CumTime,
    TotTime,
    Calls,
    Name,
}

impl ProfileSortKey {
    pub fn as_pstats_key(self) -> &'static str {
        match self {
            Self::CumTime => "cumtime",
            Self::TotTime => "tottime",
            Self::Calls => "calls",
            Self::Name => "name",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::CumTime => "Kumulativ tid (cumtime)",
            Self::TotTime => "Egen tid (tottime)",
            Self::Calls => "Antall kall (calls)",
            Self::Name => "Funksjonsnavn (name)",
        }
    }
}

#[derive(Debug, Clone)]
pub struct PythonRunRequest {
    pub code: String,
    pub stdin_input: String,
    pub interactive_stdin: bool,
    pub enable_cprofile: bool,
    pub sort_key: ProfileSortKey,
    pub top_rows: usize,
    pub timeout_secs: u64,
}

#[derive(Debug, Clone, Default)]
pub struct PythonRunResult {
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub cancelled: bool,
    pub wall_ms: f64,
    pub stdout: String,
    pub stderr: String,
    pub profile_table: String,
    pub profile_total_calls: u64,
    pub profile_prim_calls: u64,
    pub top_user_hotspot: Option<String>,
    pub error_msg: Option<String>,
}

pub enum StdinCommand {
    SendLine(String),
    CloseEof,
}

pub enum PythonRunEvent {
    StdoutChunk(String),
    StderrChunk(String),
    Finished(PythonRunResult),
}

pub struct RunningPythonJob {
    pub cancel_flag: Arc<AtomicBool>,
    pub stdin_tx: Option<Sender<StdinCommand>>,
    pub event_rx: Receiver<PythonRunEvent>,
    pub started_at: Instant,
}

impl RunningPythonJob {
    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
    }

    pub fn send_stdin_line(&self, line: String) -> bool {
        if let Some(ref tx) = self.stdin_tx {
            tx.send(StdinCommand::SendLine(line)).is_ok()
        } else {
            false
        }
    }

    pub fn send_eof(&mut self) {
        if let Some(tx) = self.stdin_tx.take() {
            let _ = tx.send(StdinCommand::CloseEof);
        }
    }
}

// ============================================================================
// 2. DETEKSJON AV PYTHON 3 & CPROFILE-HARNESS
// ============================================================================

fn new_hidden_cmd(program: &str) -> Command {
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

/// Finner en fungerende Python 3-installasjon i PATH (`python`, `python3` eller `py -3`).
pub fn detect_python3() -> Option<PythonRuntimeInfo> {
    let candidates: &[(&str, &[&str])] = &[
        ("python", &[]),
        ("python3", &[]),
        ("py", &["-3"]),
    ];
    for &(prog, prefix) in candidates {
        let mut cmd = new_hidden_cmd(prog);
        for a in prefix {
            cmd.arg(a);
        }
        cmd.arg("--version");
        if let Ok(out) = cmd.output() {
            if out.status.success() {
                let s = format!(
                    "{} {}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                )
                .trim()
                .to_string();
                if s.contains("Python 3.") {
                    let clean_ver = s
                        .split_whitespace()
                        .take(2)
                        .collect::<Vec<_>>()
                        .join(" ");
                    return Some(PythonRuntimeInfo {
                        program: prog.to_string(),
                        prefix_args: prefix.iter().map(|x| x.to_string()).collect(),
                        version: clean_ver,
                    });
                }
            }
        }
    }
    None
}

const CPROFILE_HARNESS_PY: &str = r#"import cProfile
import io
import json
import os
import pstats
import sys
import time
import traceback

def _main():
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:
            pass
    if hasattr(sys.stdin, "reconfigure"):
        try:
            sys.stdin.reconfigure(encoding="utf-8")
        except Exception:
            pass

    script_path = sys.argv[1]
    report_path = sys.argv[2]
    enable_prof = sys.argv[3] == "1"
    sort_key = sys.argv[4]
    top_rows = int(sys.argv[5])

    with open(script_path, "r", encoding="utf-8") as f:
        source = f.read()

    # Juster sys.argv slik at brukerens skript ser seg selv som argv[0]
    sys.argv = [script_path]
    run_dir = os.path.dirname(os.path.abspath(script_path))
    if run_dir not in sys.path:
        sys.path.insert(0, run_dir)

    run_globals = {
        "__name__": "__main__",
        "__file__": script_path,
        "__package__": None,
        "__builtins__": __builtins__,
    }

    exit_code = 0
    prof = cProfile.Profile() if enable_prof else None
    t0 = time.perf_counter()

    try:
        compiled = compile(source, "script.py", "exec")
        if prof is not None:
            prof.enable()
        try:
            exec(compiled, run_globals)
        finally:
            if prof is not None:
                try:
                    prof.disable()
                except Exception:
                    pass
    except SystemExit as se:
        if se.code is None:
            exit_code = 0
        elif isinstance(se.code, int):
            exit_code = se.code
        else:
            sys.stderr.write(f"{se.code}\n")
            exit_code = 1
    except BaseException:
        exc_type, exc_val, exc_tb = sys.exc_info()
        # Hopp over harness-rammen så brukeren får ren traceback med eksakte linjenumre i script.py
        if exc_tb is not None and exc_tb.tb_next is not None:
            exc_tb = exc_tb.tb_next
        traceback.print_exception(exc_type, exc_val, exc_tb, file=sys.stderr)
        exit_code = 1
    finally:
        wall_ms = (time.perf_counter() - t0) * 1000.0
        sys.stdout.flush()
        sys.stderr.flush()

        payload = {
            "wall_ms": round(wall_ms, 3),
            "exit_code": exit_code,
            "total_calls": 0,
            "prim_calls": 0,
            "profile_table": "",
            "top_user_hotspot": None,
        }
        if prof is not None:
            try:
                buf = io.StringIO()
                stats = pstats.Stats(prof, stream=buf)
                stats.strip_dirs()
                stats.sort_stats(sort_key)
                stats.print_stats(top_rows)

                payload["total_calls"] = int(getattr(stats, "total_calls", 0))
                payload["prim_calls"] = int(getattr(stats, "prim_calls", 0))
                payload["profile_table"] = buf.getvalue().strip()

                # Finn største brukerfunksjon i script.py (utenom toppnivå <module> hvis navngitte finnes)
                best_named = None
                best_any = None
                total_tt = max(1e-9, float(getattr(stats, "total_tt", 0.0)))
                for (fname, lineno, func_name), (cc, nc, tt, ct, _) in stats.stats.items():
                    base = os.path.basename(fname)
                    if base == "script.py":
                        pct = min(100.0, (ct / total_tt) * 100.0)
                        entry = (ct, f"{func_name} (script.py:{lineno}) – {ct*1000.0:.2f} ms cumtime ({pct:.1f}%, {nc} kall)")
                        if best_any is None or entry[0] > best_any[0]:
                            best_any = entry
                        if func_name != "<module>":
                            if best_named is None or entry[0] > best_named[0]:
                                best_named = entry
                chosen = best_named or best_any
                if chosen is not None:
                    payload["top_user_hotspot"] = chosen[1]
            except Exception as pe:
                payload["profile_table"] = f"[Kunne ikke generere cProfile-tabell: {pe}]"

        try:
            with open(report_path, "w", encoding="utf-8") as rf:
                json.dump(payload, rf, ensure_ascii=False)
        except Exception:
            pass

    sys.exit(exit_code)

if __name__ == "__main__":
    _main()
"#;

// ============================================================================
// 3. TRÅDBASERT KJØRING (EGEN OS-TRÅD + LIVE STDOUT/STDERR + INTERAKTIV STDIN)
// ============================================================================

/// Starter Python 3-koden med valgfri `cProfile` i en egen bakgrunnstråd og strømmer
/// output tilbake via `RunningPythonJob::event_rx` uten å blokkere GUI-tråden.
pub fn spawn_python_run(
    req: PythonRunRequest,
    runtime: Option<PythonRuntimeInfo>,
    ui_ctx: Option<egui::Context>,
) -> RunningPythonJob {
    let (event_tx, event_rx) = channel();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_worker = cancel_flag.clone();

    let (stdin_tx_opt, stdin_rx_opt) = if req.interactive_stdin {
        let (tx, rx) = channel::<StdinCommand>();
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };

    thread::spawn(move || {
        let notify = |ctx: &Option<egui::Context>| {
            if let Some(ref c) = ctx {
                c.request_repaint();
            }
        };

        let rt = match runtime.or_else(detect_python3) {
            Some(r) => r,
            None => {
                let _ = event_tx.send(PythonRunEvent::Finished(PythonRunResult {
                    error_msg: Some(
                        "Fant ikke Python 3 (`python`, `python3` eller `py -3`) i systemets PATH."
                            .to_string(),
                    ),
                    ..Default::default()
                }));
                notify(&ui_ctx);
                return;
            }
        };

        let seq = NEXT_RUN_SEQ.fetch_add(1, Ordering::Relaxed);
        let run_dir = std::env::temp_dir().join(format!(
            "hf_assistant_pyrun_{}_{}",
            std::process::id(),
            seq
        ));
        if let Err(e) = std::fs::create_dir_all(&run_dir) {
            let _ = event_tx.send(PythonRunEvent::Finished(PythonRunResult {
                error_msg: Some(format!("Kunne ikke opprette midlertidig kjøremappe: {}", e)),
                ..Default::default()
            }));
            notify(&ui_ctx);
            return;
        }

        let script_path = run_dir.join("script.py");
        let harness_path = run_dir.join("_cprofile_harness.py");
        let report_path = run_dir.join("profile_report.json");

        if let Err(e) = std::fs::write(&script_path, req.code.as_bytes())
            .and_then(|_| std::fs::write(&harness_path, CPROFILE_HARNESS_PY.as_bytes()))
        {
            let _ = std::fs::remove_dir_all(&run_dir);
            let _ = event_tx.send(PythonRunEvent::Finished(PythonRunResult {
                error_msg: Some(format!("Kunne ikke skrive midlertidig Python-skript: {}", e)),
                ..Default::default()
            }));
            notify(&ui_ctx);
            return;
        }

        let mut cmd = new_hidden_cmd(&rt.program);
        for a in &rt.prefix_args {
            cmd.arg(a);
        }
        cmd.arg("-u")
            .arg(&harness_path)
            .arg(&script_path)
            .arg(&report_path)
            .arg(if req.enable_cprofile { "1" } else { "0" })
            .arg(req.sort_key.as_pstats_key())
            .arg(req.top_rows.clamp(5, 100).to_string())
            .env("PYTHONUTF8", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONUNBUFFERED", "1")
            .current_dir(&run_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let _ = std::fs::remove_dir_all(&run_dir);
                let _ = event_tx.send(PythonRunEvent::Finished(PythonRunResult {
                    error_msg: Some(format!("Kunne ikke starte Python 3: {}", e)),
                    ..Default::default()
                }));
                notify(&ui_ctx);
                return;
            }
        };

        let t_start = Instant::now();

        // 1. Stdin-tråd (batch-modus sender input + EOF umiddelbart; interaktiv holder røret åpent!)
        let initial_stdin = req.stdin_input.clone();
        if let Some(mut child_stdin) = child.stdin.take() {
            if let Some(rx) = stdin_rx_opt {
                thread::spawn(move || {
                    if !initial_stdin.is_empty() {
                        let mut data = initial_stdin;
                        if !data.ends_with('\n') {
                            data.push('\n');
                        }
                        let _ = child_stdin.write_all(data.as_bytes());
                        let _ = child_stdin.flush();
                    }
                    while let Ok(cmd) = rx.recv() {
                        match cmd {
                            StdinCommand::SendLine(mut line) => {
                                if !line.ends_with('\n') {
                                    line.push('\n');
                                }
                                if child_stdin.write_all(line.as_bytes()).is_err()
                                    || child_stdin.flush().is_err()
                                {
                                    break;
                                }
                            }
                            StdinCommand::CloseEof => break,
                        }
                    }
                    drop(child_stdin);
                });
            } else {
                thread::spawn(move || {
                    if !initial_stdin.is_empty() {
                        let _ = child_stdin.write_all(initial_stdin.as_bytes());
                        let _ = child_stdin.flush();
                    }
                    drop(child_stdin);
                });
            }
        }

        // 2. Dedikerte lesetråder for sanntids strømming av stdout og stderr
        let stdout_handle = child.stdout.take().map(|mut pipe| {
            let tx = event_tx.clone();
            let ctx = ui_ctx.clone();
            thread::spawn(move || {
                let mut acc = String::new();
                let mut buf = [0u8; 4096];
                while let Ok(n) = pipe.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let chunk = String::from_utf8_lossy(&buf[..n]).to_string();
                    acc.push_str(&chunk);
                    let _ = tx.send(PythonRunEvent::StdoutChunk(chunk));
                    if let Some(ref c) = ctx {
                        c.request_repaint();
                    }
                }
                acc
            })
        });

        let stderr_handle = child.stderr.take().map(|mut pipe| {
            let tx = event_tx.clone();
            let ctx = ui_ctx.clone();
            thread::spawn(move || {
                let mut acc = String::new();
                let mut buf = [0u8; 4096];
                while let Ok(n) = pipe.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let chunk = String::from_utf8_lossy(&buf[..n]).to_string();
                    acc.push_str(&chunk);
                    let _ = tx.send(PythonRunEvent::StderrChunk(chunk));
                    if let Some(ref c) = ctx {
                        c.request_repaint();
                    }
                }
                acc
            })
        });

        // 3. Overvåk prosess for fullføring, brukeravbrudd eller timeout
        let timeout = Duration::from_secs(req.timeout_secs.clamp(2, 600));
        let mut timed_out = false;
        let mut cancelled = false;
        let mut exit_code: Option<i32> = None;

        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    exit_code = status.code();
                    break;
                }
                Ok(None) => {
                    if cancel_worker.load(Ordering::Relaxed) {
                        cancelled = true;
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                    if t_start.elapsed() >= timeout {
                        timed_out = true;
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                    thread::sleep(Duration::from_millis(25));
                }
                Err(_) => break,
            }
        }

        let fallback_wall_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let stdout_full = stdout_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        let stderr_full = stderr_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();

        // 4. Les cProfile-rapport fra JSON-fil (skrives alltid i finally-blokken)
        let mut wall_ms = fallback_wall_ms;
        let mut profile_table = String::new();
        let mut profile_total_calls = 0u64;
        let mut profile_prim_calls = 0u64;
        let mut top_user_hotspot: Option<String> = None;

        if let Ok(raw_json) = std::fs::read_to_string(&report_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw_json) {
                if let Some(w) = val.get("wall_ms").and_then(|v| v.as_f64()) {
                    wall_ms = w;
                }
                profile_total_calls = val
                    .get("total_calls")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                profile_prim_calls = val
                    .get("prim_calls")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                profile_table = val
                    .get("profile_table")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                top_user_hotspot = val
                    .get("top_user_hotspot")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
            }
        }

        let _ = std::fs::remove_dir_all(&run_dir);

        let result = PythonRunResult {
            exit_code,
            timed_out,
            cancelled,
            wall_ms,
            stdout: stdout_full,
            stderr: stderr_full,
            profile_table,
            profile_total_calls,
            profile_prim_calls,
            top_user_hotspot,
            error_msg: None,
        };

        let _ = event_tx.send(PythonRunEvent::Finished(result));
        notify(&ui_ctx);
    });

    RunningPythonJob {
        cancel_flag,
        stdin_tx: stdin_tx_opt,
        event_rx,
        started_at: Instant::now(),
    }
}

/// Synkron hjelpefunksjon (nyttig for enhetstester og headless verifisering).
#[cfg(test)]
pub fn run_python_blocking(req: PythonRunRequest) -> PythonRunResult {
    let job = spawn_python_run(req, None, None);
    while let Ok(ev) = job.event_rx.recv() {
        if let PythonRunEvent::Finished(res) = ev {
            return res;
        }
    }
    PythonRunResult {
        error_msg: Some("Kjøretråden avsluttet uten resultat.".to_string()),
        ..Default::default()
    }
}

// ============================================================================
// 4. SAMPLE INPUT-UTTREKK & FORMATERING TIL CHATTRÅD
// ============================================================================

/// Prøver å trekke ut `Sample Input` (f.eks. fra innlimt Kattis-oppgave) fra nyeste brukermeldinger i tråden.
pub fn extract_sample_input_from_messages(messages: &[StoredMessage]) -> Option<String> {
    for msg in messages.iter().rev() {
        if msg.sender != "Du" {
            continue;
        }
        let lines: Vec<&str> = msg.content.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let lower = line.to_lowercase();
            let is_sample_hdr = lower.contains("sample input")
                || lower.contains("eksempel-input")
                || lower.trim() == "input:";
            if !is_sample_hdr {
                continue;
            }
            // Sjekk om det finnes en side-ved-side `Sample Output`-kolonne på samme linje
            let output_col = lower.find("sample output");
            let mut extracted = Vec::new();
            let mut started = false;
            for &next_l in lines.iter().skip(i + 1) {
                let nl_lower = next_l.to_lowercase();
                if nl_lower.contains("sample output") && !nl_lower.contains("sample input") {
                    break;
                }
                if nl_lower.contains("sample input") && started {
                    break;
                }
                let sliced = if let Some(col) = output_col {
                    if next_l.len() > col {
                        // Finn char-grense trygt og kutt bort høyre Sample Output-kolonne
                        let cut_at = next_l
                            .char_indices()
                            .take_while(|&(idx, _)| idx < col.saturating_sub(2))
                            .last()
                            .map(|(idx, ch)| idx + ch.len_utf8())
                            .unwrap_or(next_l.len());
                        next_l[..cut_at].trim()
                    } else {
                        next_l.trim()
                    }
                } else {
                    next_l.trim()
                };
                if sliced.is_empty() {
                    if started {
                        break;
                    }
                    continue;
                }
                if sliced.starts_with("```") {
                    if started {
                        break;
                    }
                    continue;
                }
                started = true;
                extracted.push(sliced);
                if extracted.len() >= 40 {
                    break;
                }
            }
            if !extracted.is_empty() {
                return Some(extracted.join("\n"));
            }
        }
    }
    None
}

/// Formaterer kjøreresultat + cProfile-rapport som en ren, lesbar melding klar til å sendes
/// direkte inn i aktiv chattråd (og eventuelt analyseres av modellen).
pub fn format_run_result_for_chat(
    result: &PythonRunResult,
    stdin_used: &str,
    include_output: bool,
    include_profile: bool,
    include_input: bool,
    user_comment: &str,
) -> String {
    let mut parts: Vec<String> = Vec::new();

    if !user_comment.trim().is_empty() {
        parts.push(user_comment.trim().to_string());
    }

    let status_str = if let Some(ref err) = result.error_msg {
        format!("❌ Feil: {}", err)
    } else if result.timed_out {
        format!("⏱ Tidsavbrudd etter {:.1} ms", result.wall_ms)
    } else if result.cancelled {
        format!("⏹ Avbrutt av bruker etter {:.1} ms", result.wall_ms)
    } else {
        match result.exit_code {
            Some(0) => format!("✅ Exit 0 • {:.2} ms", result.wall_ms),
            Some(c) => format!("❌ Exit {} • {:.2} ms", c, result.wall_ms),
            None => format!("ℹ️ Avsluttet • {:.2} ms", result.wall_ms),
        }
    };

    let mut header = format!("🐍 **Python 3 kjøring & cProfile** ({})", status_str);
    if result.profile_total_calls > 0 {
        header.push_str(&format!(
            " • {} funksjonskall ({} primitive)",
            result.profile_total_calls, result.profile_prim_calls
        ));
    }
    parts.push(header);

    if let Some(ref hot) = result.top_user_hotspot {
        parts.push(format!("🔥 **Største brukerfunksjon:** `{}`", hot));
    }

    if include_input && !stdin_used.trim().is_empty() {
        let trimmed_in = truncate_block(stdin_used.trim_end(), 1800);
        parts.push(format!("**Input (stdin):**\n```text\n{}\n```", trimmed_in));
    }

    if include_output {
        if !result.stdout.trim().is_empty() {
            let trimmed_out = truncate_block(result.stdout.trim_end(), 3200);
            parts.push(format!("**Output (stdout):**\n```text\n{}\n```", trimmed_out));
        } else if result.stderr.trim().is_empty() && result.error_msg.is_none() {
            parts.push("**Output (stdout):** _(ingen utskrift)_".to_string());
        }

        if !result.stderr.trim().is_empty() {
            let trimmed_err = truncate_block(result.stderr.trim_end(), 2800);
            parts.push(format!("**Feilmelding (stderr):**\n```text\n{}\n```", trimmed_err));
        }
    }

    if include_profile && !result.profile_table.trim().is_empty() {
        let trimmed_prof = truncate_block(result.profile_table.trim_end(), 3600);
        parts.push(format!("**cProfile-profilering:**\n```text\n{}\n```", trimmed_prof));
    }

    parts.join("\n\n")
}

fn truncate_block(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let prefix: String = s.chars().take(max_chars).collect();
        format!("{}\n... [avkortet for lesbarhet]", prefix)
    }
}
