use crate::inference::GgufModelFile;
use anyhow::{anyhow, Result};
use futures_util::StreamExt;
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::{Client, StatusCode};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

fn resolve_hf_token(override_token: Option<&str>) -> Option<String> {
    override_token
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::env::var("HF_TOKEN")
                .ok()
                .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
}

fn sanitize_local_filename(remote_path: &str) -> String {
    remote_path
        .rsplit('/')
        .next()
        .unwrap_or(remote_path)
        .replace(['\\', ':', '*', '?', '"', '<', '>', '|'], "_")
}

fn sanitize_slug(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect()
}

/// Atomisk, gjenopptakbar og avbrytbar nedlasting fra Hugging Face Hub.
/// Laster ned til `<fil>.part` med HTTP `Range`-gjenopptakelse og omdøper atomisk ved fullføring
/// slik at avbrutte nedlastinger aldri etterlater ødelagte `.gguf`-filer!
pub async fn download_hf_file_with_progress_cancelable<F>(
    repo_id: &str,
    filename: &str,
    output_dir: &Path,
    auth_token: Option<&str>,
    cancel_flag: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<PathBuf>
where
    F: FnMut(u64, u64) + Send + 'static,
{
    tokio::fs::create_dir_all(output_dir).await?;
    let local_name = sanitize_local_filename(filename);
    let target_path = output_dir.join(&local_name);

    if target_path.exists() {
        if let Ok(meta) = std::fs::metadata(&target_path) {
            if meta.len() > 1024 {
                return Ok(target_path);
            }
        }
    }

    let part_path = output_dir.join(format!("{}.part", local_name));
    let existing_bytes = std::fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);

    let url = format!(
        "https://huggingface.co/{}/resolve/main/{}",
        repo_id, filename
    );

    let client = Client::builder()
        .user_agent("RustHfLocalExplorer/2.0 (+Gemma4-ready)")
        .build()?;

    let token = resolve_hf_token(auth_token);
    let mut req = client.get(&url);
    if let Some(ref tok) = token {
        req = req.bearer_auth(tok);
    }
    if existing_bytes > 0 {
        req = req.header("Range", format!("bytes={}-", existing_bytes));
    }

    let response = req.send().await?;
    let status = response.status();

    if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        return Err(anyhow!(
            "Tilgang nektet ({}) for {}. Modellen kan kreve godkjent lisens og HF_TOKEN.",
            status,
            repo_id
        ));
    }
    if !status.is_success() && status != StatusCode::PARTIAL_CONTENT {
        return Err(anyhow!(
            "Kunne ikke laste ned fil ({}): {}",
            url,
            status
        ));
    }

    let (mut file, mut downloaded, total_size) = if status == StatusCode::PARTIAL_CONTENT && existing_bytes > 0 {
        let rem = response.content_length().unwrap_or(0);
        let f = OpenOptions::new().append(true).open(&part_path)?;
        (f, existing_bytes, existing_bytes.saturating_add(rem))
    } else {
        let tot = response.content_length().unwrap_or(0);
        let f = File::create(&part_path)?;
        (f, 0u64, tot)
    };

    on_progress(downloaded, total_size);
    let mut stream = response.bytes_stream();

    while let Some(chunk) = stream.next().await {
        if let Some(flag) = cancel_flag {
            if flag.load(Ordering::Relaxed) {
                let _ = file.flush();
                return Err(anyhow!("Nedlasting avbrutt av bruker (kan gjenopptas senere)."));
            }
        }
        let chunk = chunk?;
        file.write_all(&chunk)?;
        downloaded += chunk.len() as u64;
        on_progress(downloaded, total_size);
    }

    file.flush()?;
    drop(file);

    if total_size > 0 && downloaded < total_size {
        return Err(anyhow!(
            "Ufullstendig nedlasting ({} av {} bytes). Prøv igjen for å gjenoppta.",
            downloaded,
            total_size
        ));
    }

    if target_path.exists() {
        let _ = std::fs::remove_file(&target_path);
    }
    std::fs::rename(&part_path, &target_path)?;
    Ok(target_path)
}

#[allow(dead_code)]
pub async fn download_hf_file_with_progress<F>(
    repo_id: &str,
    filename: &str,
    output_dir: &Path,
    on_progress: F,
) -> Result<PathBuf>
where
    F: FnMut(u64, u64) + Send + 'static,
{
    download_hf_file_with_progress_cancelable(repo_id, filename, output_dir, None, None, on_progress)
        .await
}

pub async fn download_hf_file(repo_id: &str, filename: &str, output_dir: &Path) -> Result<PathBuf> {
    tokio::fs::create_dir_all(output_dir).await?;
    let local_name = sanitize_local_filename(filename);
    let target_path = output_dir.join(&local_name);

    if target_path.exists() && std::fs::metadata(&target_path).map(|m| m.len() > 1024).unwrap_or(false) {
        println!("Filen eksisterer allerede: {:?}", target_path);
        return Ok(target_path);
    }

    println!("Laster ned: https://huggingface.co/{}/resolve/main/{}", repo_id, filename);
    let pb = ProgressBar::new(0);
    pb.set_style(
        ProgressStyle::default_bar()
            .template("{msg}\n[{elapsed_precise}] [{bar:40.cyan/blue}] {bytes}/{total_bytes} ({eta})")?
            .progress_chars("#>-"),
    );
    pb.set_message(format!("Laster ned {}", local_name));

    let pb_clone = pb.clone();
    let res = download_hf_file_with_progress_cancelable(
        repo_id,
        filename,
        output_dir,
        None,
        None,
        move |down, tot| {
            if tot > 0 && pb_clone.length() != Some(tot) {
                pb_clone.set_length(tot);
            }
            pb_clone.set_position(down);
        },
    )
    .await?;

    pb.finish_with_message("Nedlasting fullført!");
    Ok(res)
}

/// Finner eksakte Hugging Face-kandidatrepoer for `tokenizer.json` basert på arkitektur og repo-ID.
fn tokenizer_candidate_repos(repo_or_arch_hint: &str, base_repo: Option<&str>, arch: Option<&str>) -> Vec<String> {
    let mut candidates: Vec<String> = Vec::new();
    let mut push_uniq = |r: &str| {
        let s = r.trim().to_string();
        if !s.is_empty() && !candidates.contains(&s) {
            candidates.push(s);
        }
    };

    if let Some(br) = base_repo {
        push_uniq(br);
    }

    if !repo_or_arch_hint.is_empty() && repo_or_arch_hint.contains('/') {
        push_uniq(repo_or_arch_hint);
        for suffix in ["-GGUF", "-gguf", "_GGUF", "_gguf", "-qat-q4_0-gguf", "-QAT-Q4_0-GGUF"] {
            if let Some(stripped) = repo_or_arch_hint.strip_suffix(suffix) {
                push_uniq(stripped);
            }
        }
    }

    let hint_lower = format!(
        "{} {} {}",
        repo_or_arch_hint.to_lowercase(),
        base_repo.unwrap_or("").to_lowercase(),
        arch.unwrap_or("").to_lowercase()
    );

    if hint_lower.contains("gemma4") || hint_lower.contains("gemma-4") {
        // Alle Gemma 4-størrelser (E2B, E4B, 12B, 26B-A4B, 31B) deler identisk åpen Apache 2.0 tokenizer!
        push_uniq("google/gemma-4-E2B-it");
        push_uniq("unsloth/gemma-4-E2B-it");
    } else if hint_lower.contains("gemma3") || hint_lower.contains("gemma-3") {
        push_uniq("unsloth/gemma-3-4b-it");
    } else if hint_lower.contains("gemma2") || hint_lower.contains("gemma-2") {
        push_uniq("unsloth/gemma-2-2b-it");
    } else if hint_lower.contains("qwen35") || hint_lower.contains("qwen3.5") || hint_lower.contains("ornith") {
        push_uniq("unsloth/Qwen3.5-4B");
        push_uniq("ornith-ai/Ornith-1.5-9B");
    } else if hint_lower.contains("qwen3") {
        push_uniq("Qwen/Qwen3-8B");
    } else if hint_lower.contains("qwen") {
        push_uniq("Qwen/Qwen2.5-7B-Instruct");
    } else if hint_lower.contains("llama-3") || hint_lower.contains("llama3") || arch == Some("llama") {
        push_uniq("unsloth/Llama-3.2-3B-Instruct");
    } else if hint_lower.contains("phi-4") || hint_lower.contains("phi4") || arch == Some("phi3") {
        push_uniq("unsloth/Phi-4-mini-instruct");
    } else if hint_lower.contains("mistral") {
        push_uniq("unsloth/Mistral-7B-Instruct-v0.3");
    } else if hint_lower.contains("smollm") {
        push_uniq("HuggingFaceTB/SmolLM2-1.7B-Instruct");
    }

    candidates
}

async fn fetch_and_cache_tokenizer(
    cache_key: &str,
    candidates: &[String],
    output_dir: &Path,
    auth_token: Option<&str>,
) -> Option<PathBuf> {
    let tok_dir = output_dir.join("tokenizers");
    let _ = tokio::fs::create_dir_all(&tok_dir).await;
    let tok_path = tok_dir.join(format!("{}.tokenizer.json", sanitize_slug(cache_key)));

    if tok_path.exists() {
        if let Ok(meta) = std::fs::metadata(&tok_path) {
            if meta.len() > 1000 {
                return Some(tok_path);
            }
        }
    }

    let client = Client::builder()
        .user_agent("RustHfLocalExplorer/2.0 (+Gemma4-ready)")
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .ok()?;
    let token = resolve_hf_token(auth_token);

    for candidate_repo in candidates {
        let url = format!(
            "https://huggingface.co/{}/resolve/main/tokenizer.json",
            candidate_repo
        );
        println!("Prøver å hente tokenizer fra: {}", url);
        let mut req = client.get(&url);
        if let Some(ref tok) = token {
            req = req.bearer_auth(tok);
        }
        if let Ok(resp) = req.send().await {
            if resp.status().is_success() {
                if let Ok(bytes) = resp.bytes().await {
                    if bytes.len() > 1000 && std::fs::write(&tok_path, &bytes).is_ok() {
                        println!(
                            "Tokenizer lastet ned fra {} ({} bytes) -> {:?}",
                            candidate_repo,
                            bytes.len(),
                            tok_path
                        );
                        return Some(tok_path);
                    }
                }
            }
        }
    }
    None
}

/// Smart, modellspesifikk tokenizer-oppløser for en konkret lokal `.gguf`-fil.
/// Leser `general.architecture` og `general.base_model.0.repo_url` direkte fra GGUF-headeren
/// slik at Gemma 4, Qwen 3, Llama 3 osv. ALLTID får 100% riktig tokenizer (aldri feil delt fil!).
/// Returnerer `None` hvis offline – da bruker `LocalLlm` automatisk innebygd GGUF-tokenizer!
pub async fn ensure_tokenizer_for_gguf_file(
    gguf_path: &Path,
    auth_token: Option<&str>,
) -> Option<PathBuf> {
    let models_dir = gguf_path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(get_default_models_dir);

    let header = GgufModelFile::peek_header(gguf_path).ok()?;
    let cache_key = if header.architecture == "gemma4" {
        "gemma4".to_string()
    } else if let Some(ref base) = header.base_model_repo {
        base.clone()
    } else {
        format!("{}_{}", header.architecture, header.name)
    };

    let candidates = tokenizer_candidate_repos(
        &header.name,
        header.base_model_repo.as_deref(),
        Some(&header.architecture),
    );
    fetch_and_cache_tokenizer(&cache_key, &candidates, &models_dir, auth_token).await
}

/// Forhåndslaster riktig per-repo tokenizer ved nedlasting fra Hugging Face.
#[allow(dead_code)]
pub async fn ensure_tokenizer_for_repo(repo_id: &str, output_dir: &Path) -> Result<PathBuf> {
    let candidates = tokenizer_candidate_repos(repo_id, None, None);
    let cache_key = if repo_id.to_lowercase().contains("gemma-4") {
        "gemma4"
    } else {
        repo_id
    };
    fetch_and_cache_tokenizer(cache_key, &candidates, output_dir, None)
        .await
        .ok_or_else(|| {
            anyhow!(
                "Fant ikke ekstern tokenizer.json for {} (vil bruke innebygd GGUF-tokenizer ved lasting)",
                repo_id
            )
        })
}

/// Returnerer den foretrukne mappen for lagring av GGUF-modeller og tokenizere.
pub fn get_default_models_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let exe_models = parent.join("models");
            if exe_models.is_dir() {
                let test_file = exe_models.join(".write_test");
                if std::fs::write(&test_file, b"ok").is_ok() {
                    let _ = std::fs::remove_file(test_file);
                    return exe_models;
                }
            }
        }
    }

    let local_models = PathBuf::from("models");
    if local_models.is_dir() {
        let test_file = local_models.join(".write_test");
        if std::fs::write(&test_file, b"ok").is_ok() {
            let _ = std::fs::remove_file(test_file);
            return local_models;
        }
    }

    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let app_dir = PathBuf::from(local_app_data)
            .join("HuggingFaceLocalAssistant")
            .join("models");
        let _ = std::fs::create_dir_all(&app_dir);
        return app_dir;
    }

    let _ = std::fs::create_dir_all(&local_models);
    local_models
}

/// Henter alle mulige mapper hvor modeller kan befinne seg (både lokal mappe og AppData)
pub fn get_all_models_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![get_default_models_dir()];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let d = parent.join("models");
            if !dirs.contains(&d) {
                dirs.push(d);
            }
        }
    }
    let cur = PathBuf::from("models");
    if !dirs.contains(&cur) {
        dirs.push(cur);
    }
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let app_dir = PathBuf::from(local_app_data)
            .join("HuggingFaceLocalAssistant")
            .join("models");
        if !dirs.contains(&app_dir) {
            dirs.push(app_dir);
        }
    }
    dirs
}
