use crate::chat_template::ChatMessage;
use crate::hardware::{HardwareSpec, ResourceGovernor, ResourceLevel, ResourceSnapshot};
use crate::hf_client::{GgufFileEntry, HfModel, HfPoliteClient};
use crate::inference::{GenerationStats, HybridStatus, LocalLlm};
use crate::recommender::{assess_model, FitLevel};
use eframe::egui;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;

#[derive(PartialEq)]
enum ActiveTab {
    Explore,
    Downloads,
    SystemPrompt,
    Chat,
}

#[allow(dead_code)]
pub struct LoadedModelInfo {
    pub model_name: String,
    pub architecture: String,
    pub variant_info: String,
    pub chat_template_name: String,
    pub default_temp: Option<f32>,
    pub default_top_p: Option<f32>,
    pub default_top_k: Option<usize>,
}

pub enum AppEvent {
    HardwareDetected(HardwareSpec),
    ModelsLoaded(Result<Vec<HfModel>, String>),
    FilesLoaded(Result<Vec<GgufFileEntry>, String>),
    DownloadProgress {
        #[allow(dead_code)]
        filename: String,
        downloaded: u64,
        total: u64,
    },
    DownloadFinished(Result<PathBuf, String>),
    ModelLoadResult(Result<(String, LoadedModelInfo), String>),
    InferenceToken(String),
    InferenceStats(GenerationStats),
    InferenceFinished(GenerationStats),
    InferenceCancelled,
    InferenceError(String),
    CompositePromptReady(String),
    InferenceStatus(String),
    ImagePasted(Result<(usize, PathBuf, PathBuf, usize, usize), String>),
    ImageOcrFinished(usize, Result<crate::ocr::OcrOutput, String>),
}

pub struct AttachedImage {
    pub id: usize,
    pub path: PathBuf,
    pub texture: Option<egui::TextureHandle>,
    #[allow(dead_code)]
    pub width: usize,
    #[allow(dead_code)]
    pub height: usize,
    pub ocr_text: Option<String>,
    pub ocr_engine: Option<String>,
    pub ocr_ms: Option<u64>,
    pub ocr_running: bool,
    pub show_ocr_editor: bool,
}

pub struct HfAssistantApp {
    tokio_handle: tokio::runtime::Handle,
    event_tx: Sender<AppEvent>,
    event_rx: Receiver<AppEvent>,

    active_tab: ActiveTab,
    hardware: Option<HardwareSpec>,
    status_msg: String,

    // Utforsk Hugging Face
    models: Vec<HfModel>,
    is_loading_models: bool,
    filter_search: String,
    filter_only_fitting: bool,
    hf_token: String,
    show_token_box: bool,
    selected_model: Option<HfModel>,
    model_files: Vec<GgufFileEntry>,
    is_loading_files: bool,
    selected_file: Option<String>,

    // Nedlastinger
    downloading_filename: Option<String>,
    download_fraction: f32,
    download_bytes_str: String,
    download_cancel_flag: Arc<AtomicBool>,
    downloaded_models: Vec<PathBuf>,

    // System Prompt
    system_prompt: String,
    disable_thinking_tags: bool,
    system_prompt_approved: bool,

    // Chat / Prompting
    loaded_llm: Arc<Mutex<Option<LocalLlm>>>,
    cached_hybrid_status: Option<HybridStatus>,
    loaded_model_info: Option<LoadedModelInfo>,
    last_gen_stats: Option<GenerationStats>,
    selected_llm_path: Option<PathBuf>,
    is_loading_llm: bool,
    chat_history: Vec<(String, String)>, // (sender, text)
    current_prompt: String,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    repeat_penalty: f32,
    max_tokens: usize,
    use_context: bool,
    enable_ocr_paste: bool,
    ocr_mode: crate::ocr::OcrMode,
    render_math: bool,
    auto_evaluate_and_continue: bool,
    attached_images: Vec<AttachedImage>,
    next_image_id: usize,
    is_pasting_image: bool,
    is_generating: bool,
    cancel_flag: Arc<AtomicBool>,
    egui_ctx: egui::Context,
    resource_governor: Arc<ResourceGovernor>,
    resource_snapshot: ResourceSnapshot,
    last_resource_refresh: std::time::Instant,
}

impl HfAssistantApp {
    pub fn new(cc: &eframe::CreationContext<'_>, tokio_handle: tokio::runtime::Handle) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        cc.egui_ctx.style_mut(|style| {
            style.interaction.selectable_labels = true;
        });
        crate::math_render::install_math_fonts(&cc.egui_ctx);

        let (event_tx, event_rx) = channel();
        let resource_governor = Arc::new(ResourceGovernor::new());
        let initial_snapshot = resource_governor.sample();
        let env_token = std::env::var("HF_TOKEN")
            .ok()
            .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
            .unwrap_or_default();

        let mut app = Self {
            tokio_handle: tokio_handle.clone(),
            event_tx: event_tx.clone(),
            event_rx,

            active_tab: ActiveTab::Explore,
            hardware: None,
            status_msg: "Starter Hugging Face Assistant v2 (Gemma 4 klar)...".to_string(),

            models: Vec::new(),
            is_loading_models: true,
            filter_search: String::new(),
            filter_only_fitting: false,
            hf_token: env_token,
            show_token_box: false,
            selected_model: None,
            model_files: Vec::new(),
            is_loading_files: false,
            selected_file: None,

            downloading_filename: None,
            download_fraction: 0.0,
            download_bytes_str: String::new(),
            download_cancel_flag: Arc::new(AtomicBool::new(false)),
            downloaded_models: Vec::new(),

            system_prompt: "Du er en hjelpsom, presis og kortfattet assistent. Svar direkte på norsk med mindre brukeren ber om et annet språk.".to_string(),
            disable_thinking_tags: true,
            system_prompt_approved: true,

            loaded_llm: Arc::new(Mutex::new(None)),
            cached_hybrid_status: None,
            loaded_model_info: None,
            last_gen_stats: None,
            selected_llm_path: None,
            is_loading_llm: false,
            chat_history: Vec::new(),
            current_prompt: String::new(),
            temperature: 0.7,
            top_p: 0.92,
            top_k: 64,
            repeat_penalty: 1.06,
            max_tokens: 800,
            use_context: true,
            enable_ocr_paste: true,
            ocr_mode: crate::ocr::OcrMode::AutoHybrid,
            render_math: true,
            auto_evaluate_and_continue: true,
            attached_images: Vec::new(),
            next_image_id: 1,
            is_pasting_image: false,
            is_generating: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            egui_ctx: cc.egui_ctx.clone(),
            resource_governor,
            resource_snapshot: initial_snapshot,
            last_resource_refresh: std::time::Instant::now(),
        };

        // 1. Detekter maskinvare asynkront
        let tx = event_tx.clone();
        thread::spawn(move || {
            if let Ok(hw) = HardwareSpec::detect() {
                let _ = tx.send(AppEvent::HardwareDetected(hw));
            }
        });

        // 2. Scan eksisterende nedlastinger i models/ og last automatisk inn første modell
        app.refresh_local_models();
        if let Some(first_model) = app.downloaded_models.first().cloned() {
            app.selected_llm_path = Some(first_model);
            app.load_selected_model();
        }

        // 3. Hent modeller fra HF (inkl. kuraterte Google Gemma 4 modeller)
        app.fetch_hf_models();

        app
    }

    fn current_auth_token(&self) -> Option<String> {
        let t = self.hf_token.trim();
        if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        }
    }

    fn refresh_local_models(&mut self) {
        let mut list = Vec::new();
        for dir in crate::downloader::get_all_models_dirs() {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|e| e.to_str()) == Some("gguf") {
                        let fname = path
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_lowercase();
                        if fname.starts_with("mmproj") || fname.starts_with("mtp-") {
                            continue;
                        }
                        if !list.contains(&path) {
                            list.push(path);
                        }
                    }
                }
            }
        }
        list.sort();
        self.downloaded_models = list;
    }

    fn fetch_hf_models(&self) {
        let tx = self.event_tx.clone();
        let tok = self.current_auth_token();
        self.tokio_handle.spawn(async move {
            let client = HfPoliteClient::with_token(tok);
            match client.list_open_gguf_models(120).await {
                Ok(models) => {
                    let _ = tx.send(AppEvent::ModelsLoaded(Ok(models)));
                }
                Err(e) => {
                    let _ = tx.send(AppEvent::ModelsLoaded(Err(e.to_string())));
                }
            }
        });
    }

    fn search_hf_hub(&self, query: String) {
        let tx = self.event_tx.clone();
        let tok = self.current_auth_token();
        self.tokio_handle.spawn(async move {
            let client = HfPoliteClient::with_token(tok);
            match client.search_open_gguf_models(&query, 60).await {
                Ok(models) => {
                    let _ = tx.send(AppEvent::ModelsLoaded(Ok(models)));
                }
                Err(e) => {
                    let _ = tx.send(AppEvent::ModelsLoaded(Err(e.to_string())));
                }
            }
        });
    }

    fn fetch_model_files(&self, model_id: String) {
        let tx = self.event_tx.clone();
        let tok = self.current_auth_token();
        self.tokio_handle.spawn(async move {
            let client = HfPoliteClient::with_token(tok);
            match client.get_model_files_detailed(&model_id).await {
                Ok(files) => {
                    let _ = tx.send(AppEvent::FilesLoaded(Ok(files)));
                }
                Err(e) => {
                    let _ = tx.send(AppEvent::FilesLoaded(Err(e.to_string())));
                }
            }
        });
    }

    fn start_download(&mut self, repo_id: String, filename: String) {
        self.downloading_filename = Some(filename.clone());
        self.download_fraction = 0.0;
        self.download_bytes_str = "Klargjør gjenopptakbar nedlasting...".to_string();
        self.status_msg = format!("Laster ned {}...", filename);
        self.download_cancel_flag.store(false, Ordering::SeqCst);

        let tx = self.event_tx.clone();
        let fname_clone = filename.clone();
        let repo_clone = repo_id.clone();
        let auth_tok = self.current_auth_token();
        let cancel_arc = self.download_cancel_flag.clone();

        self.tokio_handle.spawn(async move {
            let models_dir = crate::downloader::get_default_models_dir();
            let tx_prog = tx.clone();
            let fname_for_prog = fname_clone.clone();

            let res = crate::downloader::download_hf_file_with_progress_cancelable(
                &repo_clone,
                &fname_clone,
                &models_dir,
                auth_tok.as_deref(),
                Some(cancel_arc.as_ref()),
                move |downloaded, total| {
                    let _ = tx_prog.send(AppEvent::DownloadProgress {
                        filename: fname_for_prog.clone(),
                        downloaded,
                        total,
                    });
                },
            )
            .await;

            match res {
                Ok(path) => {
                    // Forhåndslast modellspesifikk tokenizer i egen tokenizers/-undermappe
                    let _ = crate::downloader::ensure_tokenizer_for_gguf_file(
                        &path,
                        auth_tok.as_deref(),
                    )
                    .await;
                    let _ = tx.send(AppEvent::DownloadFinished(Ok(path)));
                }
                Err(e) => {
                    let _ = tx.send(AppEvent::DownloadFinished(Err(e.to_string())));
                }
            }
        });
    }

    fn cancel_generation(&mut self) {
        if self.is_generating {
            self.cancel_flag.store(true, Ordering::SeqCst);
            self.status_msg = "Avbryter generering...".to_string();
        }
    }

    fn start_background_ocr_for_image(&self, id: usize, path: PathBuf, mode: crate::ocr::OcrMode) {
        let tx = self.event_tx.clone();
        let ui_ctx = self.egui_ctx.clone();
        thread::spawn(move || {
            let res = crate::ocr::OcrEngine::recognize_file_with_mode(&path, mode)
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::ImageOcrFinished(id, res));
            ui_ctx.request_repaint();
        });
    }

    fn import_dropped_image_file(&mut self, src_path: PathBuf) {
        let id = self.next_image_id;
        self.next_image_id += 1;
        let tx = self.event_tx.clone();
        let ui_ctx = self.egui_ctx.clone();

        let cache_dir = std::env::temp_dir().join("hf_assistant_cache");
        let _ = std::fs::create_dir_all(&cache_dir);
        let ext = src_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("png")
            .to_lowercase();
        let dest_img = cache_dir.join(format!("img_{}.{}", id, ext));
        let dest_thumb_raw = cache_dir.join(format!("img_{}_thumb.raw", id));

        self.status_msg = format!("Importerer bilde #{}...", id);
        thread::spawn(move || {
            let res = crate::ocr::OcrEngine::import_image_file(
                &src_path,
                &dest_img,
                &dest_thumb_raw,
            );
            match res {
                Ok((w, h)) => {
                    let _ = tx.send(AppEvent::ImagePasted(Ok((
                        id,
                        dest_img,
                        dest_thumb_raw,
                        w,
                        h,
                    ))));
                }
                Err(e) => {
                    let _ = tx.send(AppEvent::ImagePasted(Err(e.to_string())));
                }
            }
            ui_ctx.request_repaint();
        });
    }

    fn paste_clipboard_image(&mut self, is_explicit: bool) {
        if self.is_pasting_image {
            return;
        }
        self.is_pasting_image = true;
        let id = self.next_image_id;
        self.next_image_id += 1;
        let tx = self.event_tx.clone();
        let ui_ctx = self.egui_ctx.clone();

        let cache_dir = std::env::temp_dir().join("hf_assistant_cache");
        let _ = std::fs::create_dir_all(&cache_dir);
        let dest_png = cache_dir.join(format!("img_{}.png", id));
        let dest_thumb_raw = cache_dir.join(format!("img_{}_thumb.raw", id));

        self.status_msg = format!("Henter bilde #{} fra utklippstavlen...", id);

        thread::spawn(move || {
            let res = crate::ocr::OcrEngine::grab_clipboard_image(&dest_png, &dest_thumb_raw);
            match res {
                Ok((w, h)) => {
                    let _ = tx.send(AppEvent::ImagePasted(Ok((
                        id,
                        dest_png,
                        dest_thumb_raw,
                        w,
                        h,
                    ))));
                }
                Err(e) => {
                    let err_str = e.to_string();
                    if !is_explicit && err_str.contains("NO_IMAGE") {
                        let _ = tx.send(AppEvent::ImagePasted(Err(String::new())));
                    } else {
                        let _ = tx.send(AppEvent::ImagePasted(Err(err_str)));
                    }
                }
            }
            ui_ctx.request_repaint();
        });
    }

    fn send_prompt(&mut self) {
        if !self.system_prompt_approved {
            self.status_msg =
                "Vurder og godkjenn System Prompt i fanen 'System Prompt' før du sender melding."
                    .to_string();
            return;
        }

        let prompt = self.current_prompt.trim().to_string();
        if prompt.is_empty() && self.attached_images.is_empty() {
            return;
        }
        if self.is_generating {
            return;
        }

        self.cancel_flag.store(false, Ordering::SeqCst);

        let images_to_process = std::mem::take(&mut self.attached_images);
        let num_images = images_to_process.len();

        let user_display_text = if num_images > 0 {
            if prompt.is_empty() {
                format!("[Kjører OCR på {} vedlagt(e) bilde(r)...]", num_images)
            } else {
                format!(
                    "{}\n\n[Kjører OCR på {} vedlagt(e) bilde(r)...]",
                    prompt, num_images
                )
            }
        } else {
            prompt.clone()
        };

        self.chat_history.push(("Du".to_string(), user_display_text));
        self.chat_history.push(("Modell".to_string(), String::new()));
        self.current_prompt.clear();
        self.is_generating = true;
        self.status_msg = if num_images > 0 {
            format!("Gjenkjenner tekst fra {} bilde(r) med OCR...", num_images)
        } else {
            "Kjører prefill og genererer svar...".to_string()
        };

        let llm_arc = self.loaded_llm.clone();
        let tx = self.event_tx.clone();
        let max_toks = self.max_tokens;
        let temp = self.temperature as f64;
        let p = self.top_p as f64;
        let top_k = self.top_k;
        let rep_pen = self.repeat_penalty;
        let base_system_prompt = self.system_prompt.trim().to_string();
        let disable_think = self.disable_thinking_tags;
        let cancel_arc = self.cancel_flag.clone();
        let use_context = self.use_context;
        let auto_eval = self.auto_evaluate_and_continue;
        let ocr_mode = self.ocr_mode;
        let history_snapshot = self.chat_history.clone();
        let ui_ctx = self.egui_ctx.clone();

        thread::spawn(move || {
            let run_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // 1. Bruk forhåndsutlest (eller brukerredigert) OCR-tekst hvis den allerede er klar,
                //    ellers kjør OCR nå med valgt modus!
                let mut composite_parts = Vec::new();
                for (i, img) in images_to_process.iter().enumerate() {
                    if cancel_arc.load(Ordering::Relaxed) {
                        let _ = tx.send(AppEvent::InferenceCancelled);
                        ui_ctx.request_repaint();
                        return;
                    }
                    let text = if let Some(ref pre_text) = img.ocr_text {
                        crate::ocr::trim_outer_newlines_preserving_indent(pre_text)
                    } else {
                        let raw = crate::ocr::OcrEngine::recognize_file_with_mode(&img.path, ocr_mode)
                            .map(|o| o.text)
                            .unwrap_or_default();
                        crate::ocr::trim_outer_newlines_preserving_indent(&raw)
                    };
                    if num_images > 1 {
                        if text.is_empty() {
                            composite_parts
                                .push(format!("[Bilde {}]:\n(Ingen tekst gjenkjent)", i + 1));
                        } else {
                            composite_parts.push(format!("[Bilde {}]:\n{}", i + 1, text));
                        }
                    } else if text.is_empty() {
                        composite_parts.push("[Bilde]:\n(Ingen tekst gjenkjent)".to_string());
                    } else if prompt.is_empty() {
                        composite_parts.push(text);
                    } else {
                        composite_parts.push(format!("[Bilde]:\n{}", text));
                    }
                }

                if !prompt.is_empty() {
                    composite_parts.push(prompt.clone());
                }

                let final_prompt = composite_parts.join("\n\n");
                let _ = tx.send(AppEvent::CompositePromptReady(final_prompt.clone()));
                ui_ctx.request_repaint();

                // 2. Bygg ekte multi-turn meldingsliste (for native Gemma 4 / Llama 3 / ChatML / Phi-4 + Prefix KV-Cache Reuse!)
                let mut messages: Vec<ChatMessage> = Vec::new();
                if use_context {
                    let history_len = history_snapshot.len();
                    let prior = if history_len >= 2 {
                        &history_snapshot[..history_len - 2]
                    } else {
                        &[]
                    };
                    for (sender, text) in prior {
                        let t = text.trim();
                        if t.is_empty() || t == "[Avbrutt av bruker]" || sender == "System" {
                            continue;
                        }
                        if sender == "Du" {
                            messages.push(ChatMessage {
                                role: "user".to_string(),
                                content: t.to_string(),
                            });
                        } else if sender == "Modell" {
                            messages.push(ChatMessage {
                                role: "assistant".to_string(),
                                content: t.to_string(),
                            });
                        }
                    }
                }
                messages.push(ChatMessage {
                    role: "user".to_string(),
                    content: final_prompt,
                });

                // 3. Utfør inferens med safe mutex recovery og 60 Hz UI-repaint throttling (maks utskriftshastighet!)
                let mut guard = llm_arc.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(ref mut llm) = *guard {
                    llm.set_sampling_extras(top_k, rep_pen);

                    let tx_token = tx.clone();
                    let tx_status = tx.clone();
                    let ctx_tok = ui_ctx.clone();
                    let ctx_stat = ui_ctx.clone();
                    let cancel_for_cb = cancel_arc.clone();
                    let first_answer_ref = Arc::new(Mutex::new(String::new()));
                    let first_ans_cb = first_answer_ref.clone();
                    let mut last_repaint =
                        std::time::Instant::now() - std::time::Duration::from_secs(1);

                    let res = llm.generate_messages_with_callback_and_status(
                        &base_system_prompt,
                        disable_think,
                        &messages,
                        max_toks,
                        temp,
                        p,
                        Some(cancel_arc.as_ref()),
                        move |status_str| {
                            let _ =
                                tx_status.send(AppEvent::InferenceStatus(status_str.to_string()));
                            ctx_stat.request_repaint();
                        },
                        move |token| {
                            if cancel_for_cb.load(Ordering::Relaxed) {
                                return false;
                            }
                            if let Ok(mut g) = first_ans_cb.lock() {
                                g.push_str(token);
                            }
                            let _ = tx_token.send(AppEvent::InferenceToken(token.to_string()));
                            // Throttle repaint til maks ~60 Hz så høy tok/s aldri bremser GUI-tråden!
                            if last_repaint.elapsed() >= std::time::Duration::from_millis(16) {
                                ctx_tok.request_repaint();
                                last_repaint = std::time::Instant::now();
                            }
                            true
                        },
                    );

                    let _ = tx.send(AppEvent::InferenceStats(llm.last_stats));

                    if cancel_arc.load(Ordering::Relaxed) {
                        let _ = tx.send(AppEvent::InferenceCancelled);
                        ui_ctx.request_repaint();
                        return;
                    } else if let Err(e) = res {
                        let msg = e.to_string();
                        if msg.contains("Avbrutt av bruker") {
                            let _ = tx.send(AppEvent::InferenceCancelled);
                        } else {
                            let _ = tx.send(AppEvent::InferenceError(msg));
                        }
                        ui_ctx.request_repaint();
                        return;
                    }

                    // 4. Smart tilstandsbasert fullføring KUN hvis svaret faktisk ble avkuttet!
                    let first_ans = first_answer_ref
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone();
                    if auto_eval && !first_ans.trim().is_empty() {
                        let tx_eval_token = tx.clone();
                        let tx_eval_status = tx.clone();
                        let ctx_eval_tok = ui_ctx.clone();
                        let ctx_eval_stat = ui_ctx.clone();
                        let cancel_eval = cancel_arc.clone();
                        let mut last_eval_repaint =
                            std::time::Instant::now() - std::time::Duration::from_secs(1);

                        let eval_res = llm.evaluate_and_continue_with_callback(
                            &first_ans,
                            max_toks,
                            temp,
                            p,
                            Some(cancel_arc.as_ref()),
                            move |status_str| {
                                let _ = tx_eval_status
                                    .send(AppEvent::InferenceStatus(status_str.to_string()));
                                ctx_eval_stat.request_repaint();
                            },
                            move |token| {
                                if cancel_eval.load(Ordering::Relaxed) {
                                    return false;
                                }
                                let _ = tx_eval_token
                                    .send(AppEvent::InferenceToken(token.to_string()));
                                if last_eval_repaint.elapsed()
                                    >= std::time::Duration::from_millis(16)
                                {
                                    ctx_eval_tok.request_repaint();
                                    last_eval_repaint = std::time::Instant::now();
                                }
                                true
                            },
                        );

                        if cancel_arc.load(Ordering::Relaxed) {
                            let _ = tx.send(AppEvent::InferenceCancelled);
                            ui_ctx.request_repaint();
                            return;
                        } else if let Err(e) = eval_res {
                            let msg = e.to_string();
                            if msg.contains("Avbrutt av bruker") {
                                let _ = tx.send(AppEvent::InferenceCancelled);
                                ui_ctx.request_repaint();
                                return;
                            }
                        }
                    }

                    let _ = tx.send(AppEvent::InferenceFinished(llm.last_stats));
                    ui_ctx.request_repaint();
                } else {
                    let _ = tx.send(AppEvent::InferenceError(
                        "Ingen modell er lastet inn i minnet enda. Gå til 'Nedlastinger & Lokale Modeller' og klikk 'Last inn & Åpne i Chat'.".to_string(),
                    ));
                    ui_ctx.request_repaint();
                }
            }));

            if run_result.is_err() {
                let _ = tx.send(AppEvent::InferenceError(
                    "Uventet intern feil (fanget trygt for å hindre krasj). Prøv å nullstille chatten eller laste modellen på nytt.".to_string(),
                ));
                ui_ctx.request_repaint();
            }
        });
    }

    fn load_selected_model(&mut self) {
        if self.is_loading_llm {
            return;
        }
        if let Some(ref path) = self.selected_llm_path {
            let p_clone = path.clone();
            let arc_llm = self.loaded_llm.clone();
            let tx = self.event_tx.clone();
            let handle = self.tokio_handle.clone();
            let gov = self.resource_governor.clone();
            let ui_ctx = self.egui_ctx.clone();
            let auth_tok = self.current_auth_token();

            self.is_loading_llm = true;
            self.status_msg = format!(
                "Laster inn {:?} og identifiserer arkitektur/tokenizer...",
                path.file_name().unwrap_or_default()
            );

            thread::spawn(move || {
                let load_attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    // 1. Slipp gammel modell først slik at all GPU VRAM frigjøres før ny modell allokeres!
                    {
                        let mut guard = arc_llm.lock().unwrap_or_else(|e| e.into_inner());
                        *guard = None;
                    }

                    // 2. Finn eksakt riktig modellspesifikk tokenizer fra GGUF-header (eller None -> innebygd GGUF-tokenizer!)
                    let tok_path = handle.block_on(async {
                        crate::downloader::ensure_tokenizer_for_gguf_file(
                            &p_clone,
                            auth_tok.as_deref(),
                        )
                        .await
                    });

                    match LocalLlm::load_optional_tokenizer(&p_clone, tok_path.as_deref()) {
                        Ok(mut model) => {
                            model.set_resource_governor(gov);
                            let info = LoadedModelInfo {
                                model_name: model.model_name.clone(),
                                architecture: model.architecture.clone(),
                                variant_info: model.variant_info.clone(),
                                chat_template_name: model.chat_style.display_name().to_string(),
                                default_temp: model.default_temp,
                                default_top_p: model.default_top_p,
                                default_top_k: model.default_top_k,
                            };
                            let hybrid = model.get_hybrid_status();
                            let msg = format!(
                                "Modell {:?} ({} | Chat-mal: {} | {}) er lastet inn og klar!",
                                p_clone.file_name().unwrap_or_default(),
                                info.variant_info,
                                info.chat_template_name,
                                hybrid.summary()
                            );
                            let mut guard = arc_llm.lock().unwrap_or_else(|e| e.into_inner());
                            *guard = Some(model);
                            ui_ctx.request_repaint();
                            let _ = tx.send(AppEvent::ModelLoadResult(Ok((msg, info))));
                        }
                        Err(e) => {
                            let _ = tx.send(AppEvent::ModelLoadResult(Err(e.to_string())));
                            ui_ctx.request_repaint();
                        }
                    }
                }));

                if load_attempt.is_err() {
                    let _ = tx.send(AppEvent::ModelLoadResult(Err(
                        "Uventet feil under modelllasting (filen kan være ufullstendig eller korrupt).".to_string(),
                    )));
                    ui_ctx.request_repaint();
                }
            });
        }
    }
}

fn get_animated_hourglass(ctx: &egui::Context) -> &'static str {
    let time = ctx.input(|i| i.time);
    let step = ((time * 2.8) as usize) % 4;
    match step {
        0 | 2 => "⏳",
        _ => "⌛",
    }
}

impl eframe::App for HfAssistantApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let is_focused = ctx.input(|i| i.focused);
        self.resource_governor.set_app_focused(is_focused);

        // Hent modellstatus ikke-blokkerende så UI-tråden aldri låser seg under inferens
        if let Ok(guard) = self.loaded_llm.try_lock() {
            if let Some(ref model) = *guard {
                self.cached_hybrid_status = Some(model.get_hybrid_status());
            } else {
                self.cached_hybrid_status = None;
            }
        }

        if self.last_resource_refresh.elapsed() >= std::time::Duration::from_millis(600) {
            self.resource_snapshot = self.resource_governor.sample();
            self.last_resource_refresh = std::time::Instant::now();
        }
        if self.enable_ocr_paste && self.active_tab == ActiveTab::Chat {
            if !self.is_pasting_image {
                let wants_paste = ctx.input(|i| {
                    (i.modifiers.ctrl && i.key_pressed(egui::Key::V))
                        || (i.modifiers.ctrl && i.modifiers.shift && i.key_pressed(egui::Key::V))
                });
                if wants_paste {
                    self.paste_clipboard_image(false);
                }
            }
            // Støtte for dra-og-slipp av bildefiler (.png, .jpg, .webp, .bmp, .tiff) rett inn i chatten!
            let dropped: Vec<PathBuf> = ctx.input(|i| {
                i.raw
                    .dropped_files
                    .iter()
                    .filter_map(|f| f.path.clone())
                    .filter(|p| {
                        p.extension()
                            .and_then(|e| e.to_str())
                            .map(|e| {
                                matches!(
                                    e.to_lowercase().as_str(),
                                    "png" | "jpg" | "jpeg" | "bmp" | "webp" | "tiff" | "gif"
                                )
                            })
                            .unwrap_or(false)
                    })
                    .collect()
            });
            for path in dropped {
                self.import_dropped_image_file(path);
            }
        }
        if self.is_generating && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.cancel_generation();
        }

        // Tøm hele meldingskøen på én frame for maksimal utprintingshastighet!
        while let Ok(event) = self.event_rx.try_recv() {
            match event {
                AppEvent::HardwareDetected(hw) => {
                    self.status_msg = format!(
                        "Maskinvare klar: {} ({:.2} GB VRAM)",
                        hw.gpu_name, hw.dedicated_vram_gb
                    );
                    self.hardware = Some(hw);
                }
                AppEvent::ModelsLoaded(res) => {
                    self.is_loading_models = false;
                    match res {
                        Ok(list) => {
                            let mut added = 0;
                            for m in list {
                                if !self.models.iter().any(|existing| existing.id == m.id) {
                                    self.models.push(m);
                                    added += 1;
                                }
                            }
                            self.status_msg = format!(
                                "Modelliste oppdatert: {} modeller tilgjengelig ({} nye lagt til).",
                                self.models.len(),
                                added
                            );
                        }
                        Err(err) => {
                            self.status_msg = format!("Feil ved henting av modeller: {}", err);
                        }
                    }
                }
                AppEvent::FilesLoaded(res) => {
                    self.is_loading_files = false;
                    match res {
                        Ok(files) => {
                            self.model_files = files;
                            // Listen er allerede sortert etter anbefalt kvantisering (UD-Q4_K_M / Q4_K_M / Q4_0 først)
                            self.selected_file =
                                self.model_files.first().map(|f| f.rfilename.clone());
                        }
                        Err(err) => {
                            self.status_msg = format!("Feil ved henting av filer: {}", err);
                        }
                    }
                }
                AppEvent::DownloadProgress {
                    filename: _,
                    downloaded,
                    total,
                } => {
                    if total > 0 {
                        self.download_fraction = (downloaded as f32 / total as f32).clamp(0.0, 1.0);
                        let gb_down = downloaded as f64 / (1024.0 * 1024.0 * 1024.0);
                        let gb_tot = total as f64 / (1024.0 * 1024.0 * 1024.0);
                        if gb_tot >= 1.0 {
                            self.download_bytes_str = format!(
                                "{:.2} GB / {:.2} GB ({:.1}%)",
                                gb_down,
                                gb_tot,
                                self.download_fraction * 100.0
                            );
                        } else {
                            let mb_down = downloaded as f64 / (1024.0 * 1024.0);
                            let mb_tot = total as f64 / (1024.0 * 1024.0);
                            self.download_bytes_str = format!(
                                "{:.1} MB / {:.1} MB ({:.1}%)",
                                mb_down,
                                mb_tot,
                                self.download_fraction * 100.0
                            );
                        }
                    }
                }
                AppEvent::DownloadFinished(res) => {
                    self.downloading_filename = None;
                    match res {
                        Ok(path) => {
                            self.status_msg = format!(
                                "Nedlasting fullført: {:?}",
                                path.file_name().unwrap_or_default()
                            );
                            self.refresh_local_models();
                            self.selected_llm_path = Some(path);
                        }
                        Err(e) => {
                            self.status_msg = format!("Nedlasting: {}", e);
                        }
                    }
                }
                AppEvent::ModelLoadResult(res) => {
                    self.is_loading_llm = false;
                    match res {
                        Ok((msg, info)) => {
                            // Bruk modellens anbefalte sampling-verdier (f.eks. Gemma 4: temp=1.0, top_p=0.95, top_k=64)
                            if let Some(t) = info.default_temp {
                                self.temperature = t.clamp(0.1, 1.5);
                            }
                            if let Some(p) = info.default_top_p {
                                self.top_p = p.clamp(0.5, 1.0);
                            }
                            if let Some(k) = info.default_top_k {
                                self.top_k = k.clamp(1, 200);
                            }
                            self.loaded_model_info = Some(info);
                            self.status_msg = msg.clone();
                            self.chat_history.push(("System".to_string(), msg));
                        }
                        Err(err) => {
                            self.status_msg = format!("Kunne ikke laste modell: {}", err);
                            self.chat_history
                                .push(("System".to_string(), format!("⚠️ {}", err)));
                        }
                    }
                }
                AppEvent::InferenceStatus(status) => {
                    self.status_msg = status;
                }
                AppEvent::InferenceStats(stats) => {
                    self.last_gen_stats = Some(stats);
                }
                AppEvent::InferenceToken(token) => {
                    if let Some((_, text)) = self.chat_history.last_mut() {
                        text.push_str(&token);
                    }
                }
                AppEvent::InferenceFinished(stats) => {
                    self.is_generating = false;
                    self.last_gen_stats = Some(stats);
                    let badge = stats.format_badge();
                    self.status_msg = if badge.is_empty() {
                        "Generering fullført.".to_string()
                    } else {
                        format!("Ferdig • {}", badge)
                    };
                }
                AppEvent::InferenceCancelled => {
                    self.is_generating = false;
                    self.status_msg = "Generering avbrutt.".to_string();
                    if let Some((_, text)) = self.chat_history.last_mut() {
                        if text.is_empty() {
                            text.push_str("[Avbrutt av bruker]");
                        } else {
                            text.push_str(" [Avbrutt av bruker]");
                        }
                    }
                }
                AppEvent::InferenceError(err) => {
                    self.is_generating = false;
                    self.status_msg = format!("Inferens-feil: {}", err);
                    if let Some((_, text)) = self.chat_history.last_mut() {
                        text.push_str(&format!("\n[Feil: {}]", err));
                    }
                }
                AppEvent::CompositePromptReady(composite) => {
                    let len = self.chat_history.len();
                    if len >= 2 {
                        self.chat_history[len - 2].1 = composite;
                    }
                    self.status_msg = "Kjører prefill og genererer svar...".to_string();
                }
                AppEvent::ImagePasted(res) => {
                    self.is_pasting_image = false;
                    match res {
                        Ok((id, png_path, thumb_path, w, h)) => {
                            let texture = if let Ok((tw, th, pixels)) =
                                crate::ocr::OcrEngine::load_thumbnail_raw(&thumb_path)
                            {
                                let color_img =
                                    egui::ColorImage::from_rgba_unmultiplied([tw, th], &pixels);
                                Some(ctx.load_texture(
                                    format!("thumb_{}", id),
                                    color_img,
                                    Default::default(),
                                ))
                            } else {
                                None
                            };
                            self.attached_images.push(AttachedImage {
                                id,
                                path: png_path.clone(),
                                texture,
                                width: w,
                                height: h,
                                ocr_text: None,
                                ocr_engine: None,
                                ocr_ms: None,
                                ocr_running: true,
                                show_ocr_editor: false,
                            });
                            self.status_msg = format!(
                                "Bilde #{} lagt til – kjører OCR ({}) i bakgrunnen...",
                                id,
                                self.ocr_mode.label()
                            );
                            // Start bakgrunns-OCR med én gang slik at teksten er klar før du trykker Send!
                            self.start_background_ocr_for_image(id, png_path, self.ocr_mode);
                        }
                        Err(err) => {
                            if !err.is_empty() {
                                self.status_msg = format!("Kunne ikke lime inn bilde: {}", err);
                            }
                        }
                    }
                }
                AppEvent::ImageOcrFinished(id, res) => {
                    if let Some(img) = self.attached_images.iter_mut().find(|a| a.id == id) {
                        img.ocr_running = false;
                        match res {
                            Ok(out) => {
                                let lines = out.text.lines().count();
                                let chars = out.text.chars().count();
                                img.ocr_text = Some(out.text);
                                img.ocr_engine = Some(out.engine_used.clone());
                                img.ocr_ms = Some(out.elapsed_ms);
                                self.status_msg = if chars > 0 {
                                    format!(
                                        "OCR klar for bilde #{}: {} linjer ({} tegn) via {} på {} ms",
                                        id, lines, chars, out.engine_used, out.elapsed_ms
                                    )
                                } else {
                                    format!(
                                        "OCR fullført for bilde #{}: fant ingen tekst ({} ms)",
                                        id, out.elapsed_ms
                                    )
                                };
                            }
                            Err(err) => {
                                img.ocr_text = Some(String::new());
                                self.status_msg = format!("OCR-feil på bilde #{}: {}", id, err);
                            }
                        }
                    }
                }
            }
        }

        // Topp-panel med maskinvareoversikt og faner
        egui::TopBottomPanel::top("top_panel").show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.heading(
                    egui::RichText::new("🤖 Hugging Face Local Assistant")
                        .color(egui::Color32::WHITE)
                        .strong(),
                );
                ui.label(
                    egui::RichText::new("v2 • Google Gemma 4 & Hybrid CUDA/AVX2")
                        .color(egui::Color32::from_rgb(0, 195, 255))
                        .strong(),
                );

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("🔄 Oppdater HF-liste").clicked() {
                        self.is_loading_models = true;
                        self.fetch_hf_models();
                    }
                    if ui
                        .button(if self.hf_token.trim().is_empty() {
                            "🔑 HF Token"
                        } else {
                            "🔑 HF Token (✓)"
                        })
                        .on_hover_text("Valgfritt Hugging Face-token for modeller med lisenskrav")
                        .clicked()
                    {
                        self.show_token_box = !self.show_token_box;
                    }
                });
            });

            if self.show_token_box {
                ui.horizontal(|ui| {
                    ui.label("HF Token (valgfritt, ikke nødvendig for åpne Gemma 4-modeller):");
                    ui.add(
                        egui::TextEdit::singleline(&mut self.hf_token)
                            .password(true)
                            .desired_width(280.0)
                            .hint_text("hf_..."),
                    );
                });
            }

            ui.add_space(4.0);

            ui.group(|ui| {
                ui.horizontal_wrapped(|ui| {
                    if let Some(ref hw) = self.hardware {
                        ui.label(format!("🖥️ CPU: {} ({} tråder)", hw.cpu_brand, hw.cpu_cores));
                        ui.separator();
                        ui.label(format!(
                            "💾 RAM: {:.1} GB (ledig {:.1} GB)",
                            hw.total_ram_gb, hw.available_ram_gb
                        ));
                        ui.separator();
                        ui.label(
                            egui::RichText::new(format!(
                                "🎮 GPU: {} | {:.2} GB VRAM",
                                hw.gpu_name, hw.dedicated_vram_gb
                            ))
                            .strong()
                            .color(egui::Color32::from_rgb(50, 220, 100)),
                        );
                        ui.separator();
                        if let Some(ref st) = self.cached_hybrid_status {
                            ui.label(
                                egui::RichText::new(format!("⚡ {}", st.summary()))
                                    .color(
                                        if st.gpu_layers == st.total_layers && st.total_layers > 0 {
                                            egui::Color32::from_rgb(50, 220, 100)
                                        } else {
                                            egui::Color32::from_rgb(240, 200, 50)
                                        },
                                    )
                                    .strong(),
                            );
                            ui.separator();
                        }
                        let badge_color = match self.resource_snapshot.level {
                            ResourceLevel::OptimalSubMax => egui::Color32::from_rgb(80, 210, 255),
                            ResourceLevel::Balanced => egui::Color32::from_rgb(180, 200, 255),
                            ResourceLevel::LowResources => egui::Color32::from_rgb(245, 190, 60),
                            ResourceLevel::CriticalPause => egui::Color32::from_rgb(255, 110, 90),
                        };
                        ui.label(
                            egui::RichText::new(format!(
                                "⚡ {}",
                                self.resource_snapshot.status_badge()
                            ))
                            .color(badge_color)
                            .strong(),
                        );
                    } else {
                        ui.spinner();
                        ui.label("Analyserer lokal maskinvare...");
                    }
                });
            });

            ui.add_space(4.0);

            ui.horizontal(|ui| {
                ui.selectable_value(
                    &mut self.active_tab,
                    ActiveTab::Explore,
                    "🔍 Utforsk HF Modeller",
                );
                ui.selectable_value(
                    &mut self.active_tab,
                    ActiveTab::Downloads,
                    format!("📥 Lokale Modeller ({})", self.downloaded_models.len()),
                );
                let sys_label = if self.system_prompt_approved {
                    "⚙️ System Prompt (✓)"
                } else {
                    "⚙️ System Prompt"
                };
                ui.selectable_value(&mut self.active_tab, ActiveTab::SystemPrompt, sys_label);
                ui.selectable_value(&mut self.active_tab, ActiveTab::Chat, "💬 Chat & Prompting");
            });
            ui.add_space(4.0);
        });

        // Bunn-panel med status, nedlasting og hastighetsmåler
        egui::TopBottomPanel::bottom("status_panel").show(ctx, |ui| {
            ui.add_space(4.0);
            if let Some(ref fname) = self.downloading_filename.clone() {
                ui.horizontal(|ui| {
                    ui.label(format!("⏳ Laster ned {}:", fname));
                    ui.add(egui::ProgressBar::new(self.download_fraction).show_percentage());
                    ui.label(&self.download_bytes_str);
                    if ui.button("⏹ Avbryt").clicked() {
                        self.download_cancel_flag.store(true, Ordering::SeqCst);
                        self.status_msg = "Avbryter nedlasting (fremdrift lagres i .part)...".to_string();
                    }
                });
            }
            if self.is_loading_llm {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Minnekartlegger GGUF-modell, verifiserer tokenizer og laster lag til GPU...");
                });
            }
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Status:").strong());
                if self.is_generating {
                    let hourglass = get_animated_hourglass(ui.ctx());
                    ui.colored_label(
                        egui::Color32::from_rgb(255, 215, 0),
                        format!("{} {}", hourglass, self.status_msg),
                    );
                } else {
                    ui.label(&self.status_msg);
                }
            });
            ui.add_space(4.0);
        });

        // Hovedpanel
        egui::CentralPanel::default().show(ctx, |ui| match self.active_tab {
            ActiveTab::Explore => self.render_explore_tab(ui),
            ActiveTab::Downloads => self.render_downloads_tab(ui),
            ActiveTab::SystemPrompt => self.render_system_prompt_tab(ui),
            ActiveTab::Chat => self.render_chat_tab(ui),
        });

        if self.downloading_filename.is_some() || self.is_generating || self.is_loading_llm {
            let repaint_ms = if is_focused { 50 } else { 200 };
            ctx.request_repaint_after(std::time::Duration::from_millis(repaint_ms));
        }
    }
}

impl HfAssistantApp {
    fn render_explore_tab(&mut self, ui: &mut egui::Ui) {
        let mut do_hub_search = false;

        ui.horizontal(|ui| {
            ui.label("🔎 Søk:");
            let resp = ui.text_edit_singleline(&mut self.filter_search);
            if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                do_hub_search = true;
            }

            if ui.button("🌐 Søk på HF Hub").clicked() {
                do_hub_search = true;
            }

            if ui.button("🔄 Topp 120").clicked() {
                self.is_loading_models = true;
                self.fetch_hf_models();
            }

            ui.checkbox(
                &mut self.filter_only_fitting,
                "Vis kun modeller som passer min PC",
            );
        });

        if do_hub_search && !self.filter_search.trim().is_empty() {
            self.is_loading_models = true;
            self.search_hf_hub(self.filter_search.clone());
        }

        ui.add_space(4.0);

        // Moderne kategori-knapper / Hurtigfiltre med Google Gemma 4 i front!
        ui.horizontal_wrapped(|ui| {
            ui.label("Hurtigvalg:");
            if ui.small_button("Alle").clicked() {
                self.filter_search.clear();
            }
            if ui
                .small_button(
                    egui::RichText::new("💎 Gemma 4 (NY!)")
                        .color(egui::Color32::from_rgb(100, 230, 255))
                        .strong(),
                )
                .clicked()
            {
                self.filter_search = "gemma-4".to_string();
            }
            if ui.small_button("⚡ Gemma 4 Edge (E2B/E4B)").clicked() {
                self.filter_search = "gemma-4-E".to_string();
            }
            if ui.small_button("💎 Gemma 3").clicked() {
                self.filter_search = "gemma-3".to_string();
            }
            if ui.small_button("✨ Qwen 3 / 3.5").clicked() {
                self.filter_search = "Qwen3".to_string();
            }
            if ui.small_button("🧠 DeepSeek / R1").clicked() {
                self.filter_search = "DeepSeek".to_string();
            }
            if ui.small_button("💻 Coder").clicked() {
                self.filter_search = "Coder".to_string();
            }
            if ui.small_button("🦙 Llama 3").clicked() {
                self.filter_search = "Llama-3".to_string();
            }
            if ui.small_button("📐 Phi-4").clicked() {
                self.filter_search = "phi-4".to_string();
            }
            if ui.small_button("🌪️ Mistral").clicked() {
                self.filter_search = "Mistral".to_string();
            }

            if self.is_loading_models {
                ui.separator();
                ui.spinner();
                ui.colored_label(
                    egui::Color32::from_rgb(0, 180, 255),
                    "Henter modeller fra Hugging Face...",
                );
            }
        });

        let hw_opt = self.hardware.clone();
        let q_lower = self.filter_search.to_lowercase();
        let visible_count = self
            .models
            .iter()
            .filter(|m| {
                if !q_lower.is_empty() && !m.id.to_lowercase().contains(&q_lower) {
                    return false;
                }
                if self.filter_only_fitting {
                    if let Some(ref hw) = hw_opt {
                        let a = assess_model(m, hw);
                        if matches!(a.fit_level, FitLevel::TooLarge) {
                            return false;
                        }
                    }
                }
                true
            })
            .count();

        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(format!(
                    "Viser {} av {} tilgjengelige modeller",
                    visible_count,
                    self.models.len()
                ))
                .weak(),
            );
        });

        ui.separator();

        egui::ScrollArea::vertical().show(ui, |ui| {
            let hw_opt = self.hardware.clone();
            let selected_model_clone = self.selected_model.clone();

            for m in self.models.clone() {
                if !q_lower.is_empty() && !m.id.to_lowercase().contains(&q_lower) {
                    continue;
                }

                let assessment = hw_opt.as_ref().map(|hw| assess_model(&m, hw));

                if self.filter_only_fitting {
                    if let Some(ref a) = assessment {
                        if matches!(a.fit_level, FitLevel::TooLarge) {
                            continue;
                        }
                    }
                }

                let is_gemma4 = m.id.to_lowercase().contains("gemma-4")
                    || m.gguf
                        .as_ref()
                        .and_then(|g| g.architecture.as_deref())
                        == Some("gemma4");

                ui.group(|ui| {
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(&m.id)
                                        .color(egui::Color32::WHITE)
                                        .strong()
                                        .size(15.0),
                                );
                                if is_gemma4 {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(90, 225, 255),
                                        "💎 Gemma 4",
                                    );
                                }
                                if let Some(ctx_len) =
                                    m.gguf.as_ref().and_then(|g| g.context_length)
                                {
                                    let k = ctx_len / 1024;
                                    ui.label(
                                        egui::RichText::new(format!("({}K ctx)", k))
                                            .weak()
                                            .small(),
                                    );
                                }
                            });

                            ui.horizontal(|ui| {
                                if let Some(ref a) = assessment {
                                    let (text, color) = match a.fit_level {
                                        FitLevel::FullGpuOffload => (
                                            "🟢 Rask (Full GPU VRAM)",
                                            egui::Color32::from_rgb(50, 220, 100),
                                        ),
                                        FitLevel::PartialGpuRam => (
                                            "🟡 Partiell (Delvis GPU + RAM)",
                                            egui::Color32::from_rgb(240, 200, 50),
                                        ),
                                        FitLevel::TooLarge => (
                                            "🔴 For stor for maskinvaren",
                                            egui::Color32::from_rgb(240, 80, 80),
                                        ),
                                    };
                                    ui.colored_label(color, text);
                                    ui.label(format!(
                                        "(Est. {}, ~{:.1} GB)",
                                        a.est_param_size, a.req_memory_gb
                                    ));
                                }
                                if let Some(dl) = m.downloads {
                                    let dl_str = if dl >= 1_000_000 {
                                        format!("{:.1}M", dl as f64 / 1_000_000.0)
                                    } else if dl >= 1_000 {
                                        format!("{:.0}k", dl as f64 / 1_000.0)
                                    } else {
                                        format!("{}", dl)
                                    };
                                    ui.label(format!("• ⬇ {}", dl_str));
                                }
                            });
                        });

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("Velg & Se GGUF-filer").clicked() {
                                self.selected_model = Some(m.clone());
                                self.is_loading_files = true;
                                self.fetch_model_files(m.id.clone());
                            }
                        });
                    });

                    if let Some(ref sel) = selected_model_clone {
                        if sel.id == m.id {
                            ui.separator();
                            ui.label("Tilgjengelige GGUF-filer (sortert etter anbefalt kvantisering):");

                            if self.is_loading_files {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.label("Henter filoversikt og filstørrelser fra Hugging Face...");
                                });
                            } else if self.model_files.is_empty() {
                                ui.label("Ingen enkeltstående GGUF-modellfiler funnet i dette depotet.");
                            } else {
                                let mut trigger_download: Option<(String, String)> = None;
                                let selected_label = self
                                    .selected_file
                                    .as_deref()
                                    .and_then(|sf| {
                                        self.model_files
                                            .iter()
                                            .find(|e| e.rfilename == sf)
                                            .map(|e| e.display_label())
                                    })
                                    .unwrap_or_else(|| "Velg fil".to_string());

                                ui.horizontal(|ui| {
                                    egui::ComboBox::from_id_source("quant_combo")
                                        .width(420.0)
                                        .selected_text(selected_label)
                                        .show_ui(ui, |ui| {
                                            for f in &self.model_files {
                                                ui.selectable_value(
                                                    &mut self.selected_file,
                                                    Some(f.rfilename.clone()),
                                                    f.display_label(),
                                                );
                                            }
                                        });

                                    if let Some(ref target_file) = self.selected_file {
                                        let busy = self.downloading_filename.is_some();
                                        if ui
                                            .add_enabled(!busy, egui::Button::new("📥 Start nedlasting"))
                                            .clicked()
                                        {
                                            trigger_download =
                                                Some((sel.id.clone(), target_file.clone()));
                                        }
                                    }
                                });

                                if let Some((repo, file)) = trigger_download {
                                    self.start_download(repo, file);
                                }
                            }
                        }
                    }
                });
                ui.add_space(4.0);
            }
        });
    }

    fn render_downloads_tab(&mut self, ui: &mut egui::Ui) {
        let default_dir = crate::downloader::get_default_models_dir();
        ui.horizontal(|ui| {
            ui.heading(
                egui::RichText::new("Lokale nedlastede GGUF-modeller")
                    .color(egui::Color32::WHITE)
                    .strong(),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("🔄 Oppdater").clicked() {
                    self.refresh_local_models();
                }
                if ui.button("📂 Åpne modellmappe").clicked() {
                    let _ = std::process::Command::new("explorer")
                        .arg(&default_dir)
                        .spawn();
                }
            });
        });
        ui.colored_label(
            egui::Color32::from_gray(200),
            format!("Aktiv modellmappe: {}", default_dir.display()),
        );
        ui.separator();

        let local_files = self.downloaded_models.clone();

        if local_files.is_empty() {
            ui.colored_label(
                egui::Color32::WHITE,
                "Ingen modeller er lastet ned enda. Gå til 'Utforsk HF Modeller' og klikk '💎 Gemma 4 (NY!)' for å laste ned en modell.",
            );
        } else {
            egui::ScrollArea::vertical().show(ui, |ui| {
                for path in local_files {
                    let fname = path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_string();
                    let meta = std::fs::metadata(&path).ok();
                    let size_gb = meta
                        .map(|m| m.len() as f64 / (1024.0 * 1024.0 * 1024.0))
                        .unwrap_or(0.0);
                    let is_active = self.selected_llm_path.as_ref() == Some(&path);

                    ui.group(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} {} ({:.2} GB)",
                                    if is_active { "✅" } else { "📦" },
                                    fname,
                                    size_gb
                                ))
                                .color(if is_active {
                                    egui::Color32::from_rgb(90, 240, 140)
                                } else {
                                    egui::Color32::WHITE
                                })
                                .strong(),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if ui.button("💬 Last inn & Åpne i Chat").clicked() {
                                        self.selected_llm_path = Some(path.clone());
                                        self.load_selected_model();
                                        self.active_tab = ActiveTab::Chat;
                                    }
                                },
                            );
                        });
                    });
                    ui.add_space(4.0);
                }
            });
        }
    }

    fn render_system_prompt_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading(
            egui::RichText::new("System Prompt & Tenkemodus")
                .color(egui::Color32::WHITE)
                .strong(),
        );
        ui.colored_label(
            egui::Color32::from_gray(225),
            "Tilpass systeminstruksjoner og velg om moderne modeller (Gemma 4 / Qwen 3 / DeepSeek-R1) skal tenke høyt før svaret.",
        );
        ui.separator();

        ui.group(|ui| {
            ui.label(
                egui::RichText::new("Hurtigmaler:")
                    .color(egui::Color32::WHITE)
                    .strong(),
            );
            ui.horizontal_wrapped(|ui| {
                if ui.button("Konsis Norsk Assistent (Standard)").clicked() {
                    self.system_prompt = "Du er en hjelpsom, presis og kortfattet assistent. Svar direkte på norsk med mindre brukeren ber om et annet språk.".to_string();
                }
                if ui.button("Ekstremt kortfattet (1–2 setninger)").clicked() {
                    self.system_prompt = "Du er en ekstremt kortfattet assistent. Svar kun med selve svaret på norsk i maksimalt 1–2 korte setninger uten innledning.".to_string();
                }
                if ui.button("Rust- & Kodeekspert").clicked() {
                    self.system_prompt = "Du er en erfaren systemutvikler og kodeekspert. Gi presise tekniske svar og ren, veldokumentert kode på norsk.".to_string();
                }
                if ui.button("Grundig & Forklarende").clicked() {
                    self.system_prompt = "Du er en grundig fagperson. Forklar ting steg for steg på en oversiktlig måte på norsk.".to_string();
                }
            });

            ui.separator();
            ui.label(
                egui::RichText::new("System Prompt-tekst:")
                    .color(egui::Color32::WHITE)
                    .strong(),
            );
            ui.add_sized(
                [ui.available_width(), 110.0],
                egui::TextEdit::multiline(&mut self.system_prompt)
                    .text_color(egui::Color32::WHITE)
                    .hint_text("Skriv inn System Prompt her..."),
            );

            ui.add_space(4.0);
            ui.checkbox(
                &mut self.disable_thinking_tags,
                egui::RichText::new(
                    "Rask modus: Hopp over intern tenkeblokk (Gemma 4 <|channel>thought / <think>) for raskest mulig svar",
                )
                .color(egui::Color32::from_gray(230)),
            );
            ui.checkbox(
                &mut self.use_context,
                egui::RichText::new(
                    "Bruk ekte fler-turs samtalekontekst med automatisk Prefix KV-Cache gjenbruk",
                )
                .color(egui::Color32::from_gray(230)),
            );
            ui.checkbox(
                &mut self.render_math,
                egui::RichText::new(
                    "Mattevisning (∑): Vis LaTeX-formler ($$...$$, $...$, \\[...\\], \\(...\\)) som ekte matematiske symboler, brøker, integraler og røtter",
                )
                .color(egui::Color32::from_gray(230)),
            );
        });

        ui.add_space(6.0);

        let words = self.system_prompt.split_whitespace().count();
        let chars = self.system_prompt.chars().count();
        let est_tokens = ((chars as f32 / 3.8).ceil() as usize).max(1) + 10;

        ui.group(|ui| {
            ui.colored_label(
                egui::Color32::from_gray(230),
                format!(
                    "• Størrelse: {} ord ({} tegn, ca. {} prefill-tokens) • Tenkemodus: {} • Kontekst: {}",
                    words,
                    chars,
                    est_tokens,
                    if self.disable_thinking_tags {
                        "Rask (direkte svar)"
                    } else {
                        "Aktiv (viser resonnering)"
                    },
                    if self.use_context {
                        "På (Prefix KV-Cache)"
                    } else {
                        "Av"
                    }
                ),
            );
        });

        ui.add_space(8.0);
        if ui.button("✅ Bruk innstillinger & Åpne Chat").clicked() {
            self.system_prompt_approved = true;
            self.status_msg = "System Prompt oppdatert.".to_string();
            self.active_tab = ActiveTab::Chat;
        }
    }

    fn render_chat_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.heading(
                egui::RichText::new("Lokal Chat")
                    .color(egui::Color32::WHITE)
                    .strong(),
            );
            if let Some(ref info) = self.loaded_model_info {
                ui.colored_label(
                    egui::Color32::from_rgb(80, 230, 140),
                    format!("• {} ({})", info.model_name, info.variant_info),
                );
                ui.label(
                    egui::RichText::new(format!("[Mal: {}]", info.chat_template_name))
                        .color(egui::Color32::from_rgb(130, 200, 255))
                        .small(),
                );
            } else if let Some(ref p) = self.selected_llm_path {
                ui.colored_label(
                    egui::Color32::from_rgb(240, 200, 50),
                    format!(
                        "(Laster: {})",
                        p.file_name().unwrap_or_default().to_string_lossy()
                    ),
                );
            } else {
                ui.colored_label(
                    egui::Color32::YELLOW,
                    "(Ingen modell lastet inn – velg fra 'Lokale Modeller' eller last ned Gemma 4)",
                );
            }

            if let Some(ref stats) = self.last_gen_stats {
                let badge = stats.format_badge();
                if !badge.is_empty() {
                    ui.separator();
                    ui.colored_label(egui::Color32::from_rgb(100, 225, 255), badge);
                }
            }
        });

        ui.separator();

        // Kontrollinje for sampling, tenkemodus og verktøy
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(egui::Color32::WHITE, "Temp:");
            ui.add(egui::Slider::new(&mut self.temperature, 0.0..=1.5).fixed_decimals(2));
            ui.colored_label(egui::Color32::WHITE, "Top-K:");
            ui.add(egui::DragValue::new(&mut self.top_k).range(0..=200));
            ui.colored_label(egui::Color32::WHITE, "Max:");
            ui.add(egui::Slider::new(&mut self.max_tokens, 64..=4096));

            let mut thinking_enabled = !self.disable_thinking_tags;
            if ui
                .checkbox(
                    &mut thinking_enabled,
                    egui::RichText::new("🧠 Tenkemodus").color(egui::Color32::WHITE),
                )
                .on_hover_text(
                    "Aktiverer Gemma 4 / Qwen 3 / DeepSeek intern resonnering før svaret. Skru av for maksimal hastighet.",
                )
                .changed()
            {
                self.disable_thinking_tags = !thinking_enabled;
            }

            ui.checkbox(
                &mut self.use_context,
                egui::RichText::new("Kontekst").color(egui::Color32::WHITE),
            )
            .on_hover_text("Bruker ekte fler-turs samtalehistorikk med Prefix KV-Cache gjenbruk.");

            ui.checkbox(
                &mut self.enable_ocr_paste,
                egui::RichText::new("Bilde-OCR").color(egui::Color32::WHITE),
            );
            if self.enable_ocr_paste {
                egui::ComboBox::from_id_source("ocr_mode_combo")
                    .selected_text(self.ocr_mode.label())
                    .width(155.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.ocr_mode,
                            crate::ocr::OcrMode::AutoHybrid,
                            "Auto (Hybrid)",
                        );
                        ui.selectable_value(
                            &mut self.ocr_mode,
                            crate::ocr::OcrMode::WinOcrOnly,
                            "Windows OCR (Rask/Norsk)",
                        );
                        ui.selectable_value(
                            &mut self.ocr_mode,
                            crate::ocr::OcrMode::RapidOcrOnly,
                            "RapidOCR (Kode/Matte)",
                        );
                    });
            }

            ui.checkbox(
                &mut self.render_math,
                egui::RichText::new("∑ Mattevisning").color(egui::Color32::WHITE),
            )
            .on_hover_text(
                "Viser LaTeX-formler ($$...$$, $...$, \\[...\\], \\(...\\)) som ekte matematiske symboler, brøker, integraler og røtter.\nSkru av for å se rå LaTeX-utskrift.",
            );

            ui.checkbox(
                &mut self.auto_evaluate_and_continue,
                egui::RichText::new("Fullfør avkutt").color(egui::Color32::WHITE),
            )
            .on_hover_text(
                "Fullfører kun dersom svaret faktisk ble kuttet av maks-tokens midt i en setning (0 ms overhead på ferdige svar).",
            );

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .button(egui::RichText::new("🗑️ Nullstill").color(egui::Color32::WHITE))
                    .on_hover_text("Tømmer samtalehistorikk og KV-cache.")
                    .clicked()
                {
                    if self.is_generating {
                        self.cancel_generation();
                    }
                    self.chat_history.clear();
                    self.last_gen_stats = None;
                    if let Ok(mut guard) = self.loaded_llm.try_lock() {
                        if let Some(ref mut llm) = *guard {
                            llm.reset_conversation_cache();
                        }
                    }
                    self.status_msg = "Samtalehistorikk og KV-cache er nullstilt.".to_string();
                }
                if ui.button("⚙️ System").clicked() {
                    self.active_tab = ActiveTab::SystemPrompt;
                }
            });
        });

        ui.separator();

        let hourglass = get_animated_hourglass(ui.ctx());
        let any_editor_open = self.attached_images.iter().any(|a| a.show_ocr_editor);
        let attached_extra = if self.attached_images.is_empty() {
            0.0
        } else if any_editor_open {
            195.0
        } else {
            88.0
        };
        let input_height = if self.current_prompt.contains('\n') {
            74.0
        } else {
            42.0
        };
        let chat_height = (ui.available_height() - input_height - attached_extra - 24.0).max(180.0);

        egui::ScrollArea::vertical()
            .id_source("chat_scroll")
            .max_height(chat_height)
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                let total = self.chat_history.len();
                let chat_outer_w = ui.available_width().max(260.0);
                for (idx, (sender, msg)) in self.chat_history.iter().enumerate() {
                    let is_last = idx == total.saturating_sub(1);
                    let finished_non_empty = !msg.is_empty() && !(is_last && self.is_generating);
                    let card_fill = if sender == "Du" {
                        egui::Color32::from_rgb(28, 33, 42)
                    } else if sender == "System" {
                        egui::Color32::from_rgb(33, 31, 26)
                    } else {
                        egui::Color32::from_rgb(24, 26, 31)
                    };
                    let card_stroke = if sender == "Du" {
                        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(52, 64, 84))
                    } else if sender == "System" {
                        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(76, 66, 44))
                    } else {
                        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(46, 50, 60))
                    };

                    let copy_raw_id = ui.make_persistent_id(("msg_copy_raw", idx));
                    let copy_plain_id = ui.make_persistent_id(("msg_copy_plain", idx));
                    let copied_raw =
                        crate::math_render::was_recently_copied(ui.ctx(), copy_raw_id);
                    let copied_plain =
                        crate::math_render::was_recently_copied(ui.ctx(), copy_plain_id);
                    let msg_has_math =
                        finished_non_empty && sender != "System" && crate::math_render::has_latex_math(msg);

                    egui::Frame::none()
                        .fill(card_fill)
                        .stroke(card_stroke)
                        .rounding(egui::Rounding::same(7.0))
                        .inner_margin(egui::Margin::symmetric(12.0, 9.0))
                        .show(ui, |ui| {
                            let inner_w = (chat_outer_w - 28.0).max(220.0);
                            ui.set_min_width(inner_w);
                            ui.set_max_width(inner_w);

                            ui.horizontal(|ui| {
                                if sender == "Du" {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(100, 185, 255),
                                        format!("👤 {}", sender),
                                    );
                                } else if sender == "System" {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(255, 200, 80),
                                        format!("ℹ️ {}", sender),
                                    );
                                } else {
                                    let label_header = if is_last && self.is_generating {
                                        format!("🤖 {} {} (Genererer...)", sender, hourglass)
                                    } else {
                                        format!("🤖 {}", sender)
                                    };
                                    ui.colored_label(
                                        egui::Color32::from_rgb(100, 245, 155),
                                        label_header,
                                    );
                                }

                                if finished_non_empty {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let copy_lbl = if copied_raw {
                                                egui::RichText::new("✓ Kopiert!")
                                                    .color(egui::Color32::from_rgb(100, 235, 145))
                                                    .small()
                                                    .strong()
                                            } else {
                                                egui::RichText::new("📋 Kopier")
                                                    .color(egui::Color32::from_rgb(212, 220, 232))
                                                    .small()
                                            };
                                            if ui
                                                .small_button(copy_lbl)
                                                .on_hover_text("Kopier hele meldingen (original tekst/Markdown)")
                                                .clicked()
                                            {
                                                crate::math_render::copy_with_feedback(
                                                    ui.ctx(),
                                                    copy_raw_id,
                                                    msg.clone(),
                                                );
                                            }

                                            if msg_has_math {
                                                let plain_lbl = if copied_plain {
                                                    egui::RichText::new("✓ Kopiert tekst!")
                                                        .color(egui::Color32::from_rgb(100, 235, 145))
                                                        .small()
                                                        .strong()
                                                } else {
                                                    egui::RichText::new("📝 Ren tekst")
                                                        .color(egui::Color32::from_rgb(185, 204, 226))
                                                        .small()
                                                };
                                                if ui
                                                    .small_button(plain_lbl)
                                                    .on_hover_text("Kopier med vanlige mattesymboler uten LaTeX-koder")
                                                    .clicked()
                                                {
                                                    crate::math_render::copy_with_feedback(
                                                        ui.ctx(),
                                                        copy_plain_id,
                                                        crate::math_render::message_to_plain_text(msg),
                                                    );
                                                }
                                            }
                                        },
                                    );
                                }
                            });

                            ui.add_space(4.0);

                            if is_last && self.is_generating && msg.is_empty() {
                                ui.colored_label(
                                    egui::Color32::from_rgb(255, 215, 0),
                                    format!("{} Prosesserer kontekst og klargjør svar...", hourglass),
                                );
                            } else {
                                let use_math = self.render_math && sender != "System";
                                let stream_suf = if is_last && self.is_generating {
                                    Some(hourglass)
                                } else {
                                    None
                                };
                                crate::math_render::render_chat_message(
                                    ui,
                                    msg,
                                    use_math,
                                    stream_suf,
                                    idx,
                                );
                            }

                            // Bunn-handlingslinje for lange svar slik at du slipper å scrolle opp for å kopiere
                            let is_long_msg =
                                finished_non_empty && (msg.len() > 260 || msg.lines().count() > 5);
                            if is_long_msg {
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let copy_lbl = if copied_raw {
                                                egui::RichText::new("✓ Kopiert!")
                                                    .color(egui::Color32::from_rgb(100, 235, 145))
                                                    .small()
                                                    .strong()
                                            } else {
                                                egui::RichText::new("📋 Kopier hele svaret")
                                                    .color(egui::Color32::from_rgb(205, 214, 228))
                                                    .small()
                                            };
                                            if ui
                                                .small_button(copy_lbl)
                                                .on_hover_text("Kopier hele svaret")
                                                .clicked()
                                            {
                                                crate::math_render::copy_with_feedback(
                                                    ui.ctx(),
                                                    copy_raw_id,
                                                    msg.clone(),
                                                );
                                            }

                                            if msg_has_math {
                                                let plain_lbl = if copied_plain {
                                                    egui::RichText::new("✓ Kopiert tekst!")
                                                        .color(egui::Color32::from_rgb(100, 235, 145))
                                                        .small()
                                                        .strong()
                                                } else {
                                                    egui::RichText::new("📝 Kopier som ren tekst")
                                                        .color(egui::Color32::from_rgb(180, 200, 224))
                                                        .small()
                                                };
                                                if ui
                                                    .small_button(plain_lbl)
                                                    .on_hover_text("Kopier med vanlige mattesymboler uten LaTeX-koder")
                                                    .clicked()
                                                {
                                                    crate::math_render::copy_with_feedback(
                                                        ui.ctx(),
                                                        copy_plain_id,
                                                        crate::math_render::message_to_plain_text(msg),
                                                    );
                                                }
                                            }
                                        },
                                    );
                                });
                            }
                        });
                    ui.add_space(6.0);
                }
            });

        ui.separator();

        if !self.attached_images.is_empty() {
            let mut to_remove = None;
            let mut to_rerun: Option<(usize, PathBuf)> = None;

            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new("📷 Vedlagte bilder:")
                        .color(egui::Color32::from_rgb(120, 200, 255))
                        .strong(),
                );

                for (idx, img) in self.attached_images.iter_mut().enumerate() {
                    ui.group(|ui| {
                        ui.horizontal(|ui| {
                            if let Some(ref tex) = img.texture {
                                ui.add(egui::Image::new(tex).max_size(egui::vec2(52.0, 52.0)));
                            } else {
                                ui.label("🖼️ Bilde");
                            }

                            ui.vertical(|ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new(format!("#{}", img.id))
                                            .color(egui::Color32::WHITE)
                                            .strong()
                                            .small(),
                                    );
                                    if img.ocr_running {
                                        ui.spinner();
                                        ui.label(
                                            egui::RichText::new("Leser...")
                                                .color(egui::Color32::from_rgb(255, 210, 90))
                                                .small(),
                                        );
                                    } else if let Some(ref txt) = img.ocr_text {
                                        let n_lines = txt.lines().count();
                                        let badge = if txt.trim().is_empty() {
                                            "Ingen tekst".to_string()
                                        } else {
                                            format!(
                                                "✓ {} linjer ({} ms)",
                                                n_lines,
                                                img.ocr_ms.unwrap_or(0)
                                            )
                                        };
                                        let color = if txt.trim().is_empty() {
                                            egui::Color32::from_rgb(255, 160, 90)
                                        } else {
                                            egui::Color32::from_rgb(120, 255, 160)
                                        };
                                        ui.label(egui::RichText::new(badge).color(color).small())
                                            .on_hover_text(
                                                img.ocr_engine
                                                    .as_deref()
                                                    .unwrap_or("Hybrid OCR"),
                                            );
                                    }
                                });

                                ui.horizontal(|ui| {
                                    let eye_label = if img.show_ocr_editor {
                                        "👁 Skjul"
                                    } else {
                                        "👁 Rediger OCR"
                                    };
                                    if ui
                                        .small_button(eye_label)
                                        .on_hover_text("Vis eller rediger utlest OCR-tekst før du sender")
                                        .clicked()
                                    {
                                        img.show_ocr_editor = !img.show_ocr_editor;
                                    }
                                    if !img.ocr_running
                                        && ui
                                            .small_button("🔄")
                                            .on_hover_text("Kjør OCR på nytt med valgt motor")
                                            .clicked()
                                    {
                                        img.ocr_running = true;
                                        img.ocr_text = None;
                                        to_rerun = Some((img.id, img.path.clone()));
                                    }
                                    if ui
                                        .small_button(
                                            egui::RichText::new("✕")
                                                .color(egui::Color32::from_rgb(255, 100, 100))
                                                .strong(),
                                        )
                                        .on_hover_text("Fjern dette bildet")
                                        .clicked()
                                    {
                                        to_remove = Some(idx);
                                    }
                                });
                            });
                        });
                    });
                    ui.add_space(4.0);
                }
            });

            // Kompakt redigerbar forhåndsvisning av utlest OCR-tekst (når bruker klikker "👁 Rediger OCR")
            for img in &mut self.attached_images {
                if img.show_ocr_editor {
                    ui.group(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "OCR-tekst for bilde #{} ({}):",
                                    img.id,
                                    img.ocr_engine.as_deref().unwrap_or("pågår")
                                ))
                                .color(egui::Color32::from_rgb(160, 220, 255))
                                .small()
                                .strong(),
                            );
                        });
                        let buf = img.ocr_text.get_or_insert_with(String::new);
                        egui::ScrollArea::vertical()
                            .id_source(format!("ocr_edit_{}", img.id))
                            .max_height(85.0)
                            .show(ui, |ui| {
                                ui.add(
                                    egui::TextEdit::multiline(buf)
                                        .desired_width(f32::INFINITY)
                                        .desired_rows(3)
                                        .font(egui::TextStyle::Monospace),
                                );
                            });
                    });
                }
            }

            if let Some((rid, rpath)) = to_rerun {
                self.status_msg = format!(
                    "Kjører OCR på nytt for bilde #{} ({})...",
                    rid,
                    self.ocr_mode.label()
                );
                self.start_background_ocr_for_image(rid, rpath, self.ocr_mode);
            }

            if let Some(idx) = to_remove {
                let removed = self.attached_images.remove(idx);
                let _ = std::fs::remove_file(&removed.path);
                let cache_dir = std::env::temp_dir().join("hf_assistant_cache");
                let thumb_raw = cache_dir.join(format!("img_{}_thumb.raw", removed.id));
                let _ = std::fs::remove_file(thumb_raw);
                self.status_msg = format!("Fjernet bilde #{}.", removed.id);
            }
            ui.add_space(4.0);
        }

        ui.horizontal(|ui| {
            let mut right_reserve = if self.is_generating { 150.0 } else { 85.0 };
            if self.enable_ocr_paste {
                right_reserve += 165.0;
            }

            let prompt_hint = if self.is_generating {
                format!("{} Genererer... Vent litt eller trykk [⏹ Avbryt] / Esc", hourglass)
            } else {
                "Skriv melding... (Enter sender, Shift+Enter for ny linje, Ctrl+V eller dra bilde hit)".to_string()
            };

            let response = ui.add_sized(
                [
                    (ui.available_width() - right_reserve).max(160.0),
                    if self.current_prompt.contains('\n') {
                        70.0
                    } else {
                        34.0
                    },
                ],
                egui::TextEdit::multiline(&mut self.current_prompt)
                    .text_color(egui::Color32::WHITE)
                    .hint_text(prompt_hint),
            );

            if response.lost_focus()
                && ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift)
                && !self.is_generating
            {
                self.send_prompt();
            }

            if self.enable_ocr_paste {
                if self.is_pasting_image {
                    ui.spinner();
                    ui.colored_label(egui::Color32::from_rgb(255, 200, 80), "Limer inn...");
                } else if ui
                    .button(egui::RichText::new("📷 Lim inn bilde").color(egui::Color32::WHITE))
                    .on_hover_text("Lim inn bilde fra utklippstavlen (Win+Shift+S eller kopi).")
                    .clicked()
                {
                    self.paste_clipboard_image(true);
                }
            }

            if self.is_generating {
                ui.colored_label(
                    egui::Color32::from_rgb(255, 215, 0),
                    egui::RichText::new(format!("{} Jobber", hourglass)).strong(),
                );
                if ui.button("⏹ Avbryt").clicked() {
                    self.cancel_generation();
                }
            } else if ui.button("Send ➔").clicked() {
                self.send_prompt();
            }
        });
    }
}
