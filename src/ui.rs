use crate::chat_db::{
    auto_title_from_prompt, build_extractive_interruption_summary, build_llm_summary_prompt,
    build_resume_messages, compute_summary_budget, estimate_tokens, fit_messages_to_context_budget,
    format_relative_time_no, strip_interruption_markers, ChatDatabase, MessageStatus,
    StoredMessage, SummaryBudget, SummarySizingContext, ThreadSummaryRow,
};
use crate::chat_template::ChatMessage;
use crate::hardware::{HardwareSpec, ResourceGovernor, ResourceLevel, ResourceSnapshot};
use crate::hf_client::{GgufFileEntry, HfModel, HfPoliteClient};
use crate::inference::{GenerationStats, HybridStatus, LocalLlm};
use crate::math_render::ChatRenderAction;
use crate::py_runner::{
    detect_python3, extract_sample_input_from_messages, format_run_result_for_chat,
    spawn_python_run, ProfileSortKey, PythonRunEvent, PythonRunRequest, PythonRunResult,
    PythonRuntimeInfo, RunningPythonJob,
};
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
    pub effective_context_limit: usize,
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
    InferenceFinished {
        stats: GenerationStats,
        stopped_at_limit: bool,
        hit_context_limit: bool,
    },
    InferenceCancelled,
    InferenceError(String),
    CompositePromptReady(String),
    InferenceStatus(String),
    SummaryRefined {
        thread_id: i64,
        text: String,
        budget: SummaryBudget,
    },
    SummaryRefineDone,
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

#[derive(PartialEq, Clone, Copy)]
enum PyResultView {
    Split,
    OutputOnly,
    ProfileOnly,
}

struct PythonPopupState {
    open: bool,
    code: String,
    show_code_editor: bool,
    stdin_input: String,
    interactive_stdin: bool,
    interactive_line_buf: String,
    enable_cprofile: bool,
    sort_key: ProfileSortKey,
    top_rows: usize,
    timeout_secs: u64,
    runtime_checked: bool,
    runtime_info: Option<PythonRuntimeInfo>,
    running_job: Option<RunningPythonJob>,
    live_stdout: String,
    live_stderr: String,
    last_result: Option<PythonRunResult>,
    last_stdin_used: String,
    view_tab: PyResultView,
    send_include_output: bool,
    send_include_profile: bool,
    send_include_input: bool,
    send_comment: String,
    sent_notice: Option<String>,
}

impl Default for PythonPopupState {
    fn default() -> Self {
        Self {
            open: false,
            code: String::new(),
            show_code_editor: false,
            stdin_input: String::new(),
            interactive_stdin: false,
            interactive_line_buf: String::new(),
            enable_cprofile: true,
            sort_key: ProfileSortKey::CumTime,
            top_rows: 20,
            timeout_secs: 30,
            runtime_checked: false,
            runtime_info: None,
            running_job: None,
            live_stdout: String::new(),
            live_stderr: String::new(),
            last_result: None,
            last_stdin_used: String::new(),
            view_tab: PyResultView::Split,
            send_include_output: true,
            send_include_profile: true,
            send_include_input: true,
            send_comment: String::new(),
            sent_notice: None,
        }
    }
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

    // Chat / Prompting + Lokal SQLite Chat-Logg
    loaded_llm: Arc<Mutex<Option<LocalLlm>>>,
    cached_hybrid_status: Option<HybridStatus>,
    loaded_model_info: Option<LoadedModelInfo>,
    active_model_ctx_limit: usize,
    last_gen_stats: Option<GenerationStats>,
    selected_llm_path: Option<PathBuf>,
    is_loading_llm: bool,
    chat_db: Option<ChatDatabase>,
    threads: Vec<ThreadSummaryRow>,
    active_thread_id: Option<i64>,
    active_thread_interrupted: bool,
    active_thread_summary: Option<String>,
    current_summary_budget: Option<SummaryBudget>,
    show_threads_sidebar: bool,
    thread_search: String,
    renaming_thread_id: Option<i64>,
    rename_buffer: String,
    chat_messages: Vec<StoredMessage>,
    streaming_msg_id: Option<i64>,
    streaming_user_msg_id: Option<i64>,
    active_generation_thread_id: Option<i64>,
    streaming_tokens_since_flush: usize,
    last_db_flush: std::time::Instant,
    is_refining_summary: bool,
    summary_cancel_flag: Arc<AtomicBool>,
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
    py_popup: PythonPopupState,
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
            active_model_ctx_limit: 8192,
            last_gen_stats: None,
            selected_llm_path: None,
            is_loading_llm: false,
            chat_db: None,
            threads: Vec::new(),
            active_thread_id: None,
            active_thread_interrupted: false,
            active_thread_summary: None,
            current_summary_budget: None,
            show_threads_sidebar: true,
            thread_search: String::new(),
            renaming_thread_id: None,
            rename_buffer: String::new(),
            chat_messages: Vec::new(),
            streaming_msg_id: None,
            streaming_user_msg_id: None,
            active_generation_thread_id: None,
            streaming_tokens_since_flush: 0,
            last_db_flush: std::time::Instant::now(),
            is_refining_summary: false,
            summary_cancel_flag: Arc::new(AtomicBool::new(false)),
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
            py_popup: PythonPopupState::default(),
            egui_ctx: cc.egui_ctx.clone(),
            resource_governor,
            resource_snapshot: initial_snapshot,
            last_resource_refresh: std::time::Instant::now(),
        };

        // 0. Åpne lokal SQLite chat-database og gjenopprett eventuelle avbrutte tråder fra forrige økt
        app.init_chat_database();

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

    fn init_chat_database(&mut self) {
        match ChatDatabase::open_default() {
            Ok(db) => {
                let recovered = db
                    .recover_interrupted_on_startup(self.active_model_ctx_limit)
                    .unwrap_or_default();
                let threads = db.list_threads(None).unwrap_or_default();
                self.chat_db = Some(db);
                self.threads = threads;

                if let Some((rec_id, rec_title)) = recovered.first() {
                    let rid = *rec_id;
                    let rtitle = rec_title.clone();
                    self.select_thread(rid);
                    self.status_msg = format!(
                        "🔄 Gjenopprettet avbrutt chattråd «{}» fra lokal database – klar til å fortsette!",
                        rtitle
                    );
                } else if let Some(first) = self.threads.first().cloned() {
                    self.select_thread(first.id);
                } else {
                    self.create_new_thread();
                }
            }
            Err(e) => {
                self.status_msg = format!("⚠️ Kunne ikke åpne lokal chat-database: {}", e);
            }
        }
    }

    fn refresh_threads_list(&mut self) {
        if let Some(ref db) = self.chat_db {
            let filter = if self.thread_search.trim().is_empty() {
                None
            } else {
                Some(self.thread_search.as_str())
            };
            if let Ok(list) = db.list_threads(filter) {
                self.threads = list;
            }
        }
    }

    fn current_sizing_context(&self, is_interrupted: bool) -> SummarySizingContext {
        let is_hybrid_cpu_heavy = self
            .cached_hybrid_status
            .as_ref()
            .map(|st| st.total_layers > 0 && st.cpu_layers > st.gpu_layers)
            .unwrap_or(false);
        let active_model_name = self
            .loaded_model_info
            .as_ref()
            .map(|i| i.model_name.clone())
            .unwrap_or_default();
        SummarySizingContext {
            effective_ctx_limit: self.active_model_ctx_limit.max(1024),
            max_gen_tokens: self.max_tokens,
            is_hybrid_cpu_heavy,
            is_interrupted,
            active_model_name,
        }
    }

    /// Kjører budsjettalgoritmen for programmet nå og lagrer resultatet lokalt i SQLite.
    /// Kalles ved HVER melding som skrives ut (bruker, strømmings-sjekkpunkt, ferdig svar, avbrudd).
    fn recalculate_and_save_summary_budget(
        &mut self,
        is_interrupted: bool,
        prompt_tokens: Option<usize>,
        gen_tokens: Option<usize>,
    ) -> SummaryBudget {
        let ctx = self.current_sizing_context(is_interrupted);
        let budget = compute_summary_budget(&self.chat_messages, &ctx);
        if let (Some(ref db), Some(tid)) = (&self.chat_db, self.active_thread_id) {
            let model_name = self
                .loaded_model_info
                .as_ref()
                .map(|i| i.model_name.as_str());
            let _ = db.update_thread_budget(
                tid,
                &budget,
                Some(is_interrupted),
                model_name,
                prompt_tokens,
                gen_tokens,
            );
        }
        self.current_summary_budget = Some(budget.clone());
        budget
    }

    fn ensure_active_thread(&mut self) -> Option<i64> {
        if self.active_thread_id.is_some() {
            return self.active_thread_id;
        }
        self.create_new_thread();
        self.active_thread_id
    }

    fn create_new_thread(&mut self) {
        if self.is_generating {
            self.cancel_generation();
        }
        self.summary_cancel_flag.store(true, Ordering::SeqCst);
        self.is_refining_summary = false;

        let model_name = self
            .loaded_model_info
            .as_ref()
            .map(|i| i.model_name.clone())
            .unwrap_or_default();

        if let Some(ref db) = self.chat_db {
            if let Ok(tid) = db.create_thread("Ny samtale", &self.system_prompt, &model_name) {
                self.active_thread_id = Some(tid);
                self.chat_messages.clear();
                self.active_thread_interrupted = false;
                self.active_thread_summary = None;
                self.streaming_msg_id = None;
                self.streaming_user_msg_id = None;
                self.last_gen_stats = None;
                self.recalculate_and_save_summary_budget(false, None, None);
                self.refresh_threads_list();
                if let Ok(mut guard) = self.loaded_llm.try_lock() {
                    if let Some(ref mut llm) = *guard {
                        llm.reset_conversation_cache();
                    }
                }
                self.status_msg = "Opprettet ny chattråd (lagret lokalt i database).".to_string();
            }
        }
    }

    fn select_thread(&mut self, thread_id: i64) {
        if self.active_thread_id == Some(thread_id) && !self.chat_messages.is_empty() {
            return;
        }
        if self.is_generating {
            self.cancel_generation();
        }
        self.summary_cancel_flag.store(true, Ordering::SeqCst);
        self.is_refining_summary = false;

        if let Some(ref db) = self.chat_db {
            let msgs = db.load_messages(thread_id).unwrap_or_default();
            self.active_thread_id = Some(thread_id);
            self.chat_messages = msgs;
            self.streaming_msg_id = None;
            self.streaming_user_msg_id = None;
            self.last_gen_stats = None;

            self.refresh_threads_list();
            if let Some(row) = self.threads.iter().find(|t| t.id == thread_id).cloned() {
                self.active_thread_interrupted = row.interrupted;
                self.active_thread_summary = row.summary_text.clone();
                if !row.system_prompt.trim().is_empty() {
                    self.system_prompt = row.system_prompt;
                }
            } else {
                self.active_thread_interrupted = false;
                self.active_thread_summary = None;
            }
            let inter = self.active_thread_interrupted;
            self.recalculate_and_save_summary_budget(inter, None, None);

            if let Ok(mut guard) = self.loaded_llm.try_lock() {
                if let Some(ref mut llm) = *guard {
                    llm.reset_conversation_cache();
                }
            }
        }
    }

    fn delete_thread(&mut self, thread_id: i64) {
        let was_active = self.active_thread_id == Some(thread_id);
        if was_active && self.is_generating {
            self.cancel_generation();
        }
        if let Some(ref db) = self.chat_db {
            let _ = db.delete_thread(thread_id);
        }
        self.refresh_threads_list();
        if was_active {
            self.active_thread_id = None;
            self.chat_messages.clear();
            if let Some(next_id) = self.threads.first().map(|t| t.id) {
                self.select_thread(next_id);
            } else {
                self.create_new_thread();
            }
        }
        self.status_msg = "Chattråd slettet fra lokal database.".to_string();
    }

    fn push_local_system_notice(&mut self, text: String) {
        self.chat_messages.push(StoredMessage {
            id: -1,
            thread_id: self.active_thread_id.unwrap_or(-1),
            seq: self.chat_messages.len() as i64 + 1,
            sender: "System".to_string(),
            content: text,
            status: MessageStatus::Completed,
            estimated_tokens: 0,
            created_at: 0,
            updated_at: 0,
        });
    }

    fn flush_streaming_checkpoint(&mut self) {
        let content_opt = self
            .chat_messages
            .last()
            .filter(|m| m.sender == "Modell")
            .map(|m| m.content.clone());
        if let (Some(ref db), Some(msg_id), Some(content)) =
            (&self.chat_db, self.streaming_msg_id, content_opt)
        {
            let _ = db.update_message(msg_id, &content, MessageStatus::Streaming);
            if let Some(last) = self.chat_messages.last_mut() {
                last.estimated_tokens = estimate_tokens(&content);
            }
        }
        self.streaming_tokens_since_flush = 0;
        self.last_db_flush = std::time::Instant::now();
        // Kjør oppsummeringsbudsjett-algoritmen fortløpende mens meldingen skrives ut!
        let _ = self.recalculate_and_save_summary_budget(false, None, None);
    }

    /// Kjøres KUN når en generering ble avbrutt (brukeravbrudd, kontekstgrense eller feil).
    /// Lager og lagrer oppsummering som SISTE melding i tråden dimensjonert etter `SummaryBudget`.
    fn finalize_interrupted_generation(
        &mut self,
        status: MessageStatus,
        interruption_cause: &str,
        allow_llm_refinement: bool,
    ) {
        self.is_generating = false;
        let gen_tid = self.active_generation_thread_id.or(self.active_thread_id);
        self.active_generation_thread_id = None;

        // Oppdater siste modell-melding i minnet og i SQLite
        let mut updated_content = String::new();
        if let Some(last) = self.chat_messages.last_mut() {
            if last.sender == "Modell" {
                last.status = status;
                last.estimated_tokens = estimate_tokens(&last.content);
                updated_content = last.content.clone();
            }
        }
        if let (Some(ref db), Some(msg_id)) = (&self.chat_db, self.streaming_msg_id.take()) {
            let _ = db.update_message(msg_id, &updated_content, status);
        }
        self.streaming_user_msg_id = None;

        // 1. Kjør oppsummeringsbudsjett-algoritmen med is_interrupted = true
        let budget = self.recalculate_and_save_summary_budget(
            true,
            self.last_gen_stats.map(|s| s.prompt_tokens),
            self.last_gen_stats.map(|s| s.generated_tokens),
        );

        // 2. Lag øyeblikkelig, krasjsikker ekstraktiv oppsummering dimensjonert til budsjettet
        let extractive =
            build_extractive_interruption_summary(&self.chat_messages, &budget, interruption_cause);

        self.active_thread_interrupted = true;
        self.active_thread_summary = Some(extractive.clone());

        // 3. Lagre oppsummeringen som SISTE melding i lokal SQLite-database
        if let (Some(ref db), Some(tid)) = (&self.chat_db, gen_tid) {
            if let Ok(sum_msg) = db.upsert_last_summary_message(tid, &extractive, &budget) {
                if self.active_thread_id == Some(tid) {
                    if self
                        .chat_messages
                        .last()
                        .map(|m| m.status == MessageStatus::Summary)
                        .unwrap_or(false)
                    {
                        *self.chat_messages.last_mut().unwrap() = sum_msg;
                    } else {
                        self.chat_messages.push(sum_msg);
                    }
                }
            }
            self.refresh_threads_list();
        } else {
            self.chat_messages.push(StoredMessage {
                id: -2,
                thread_id: gen_tid.unwrap_or(-1),
                seq: self.chat_messages.len() as i64 + 1,
                sender: "Oppsummering".to_string(),
                content: extractive,
                status: MessageStatus::Summary,
                estimated_tokens: budget.target_tokens,
                created_at: 0,
                updated_at: 0,
            });
        }

        // 4. Hvis modell er lastet og avbruddet ikke var en intern feil/krasj:
        //    raffiner avbrudds-oppsummeringen i bakgrunnen med `disable_thinking = true` og `max_tokens = budget.max_tokens`!
        if allow_llm_refinement && self.loaded_model_info.is_some() {
            if let Some(tid) = gen_tid {
                self.spawn_background_summary_refinement(tid, budget);
            }
        }
    }

    fn spawn_background_summary_refinement(&mut self, thread_id: i64, budget: SummaryBudget) {
        self.summary_cancel_flag.store(false, Ordering::SeqCst);
        self.is_refining_summary = true;

        let llm_arc = self.loaded_llm.clone();
        let tx = self.event_tx.clone();
        let ui_ctx = self.egui_ctx.clone();
        let cancel_arc = self.summary_cancel_flag.clone();
        let snapshot_msgs = self.chat_messages.clone();
        let budget_clone = budget.clone();

        thread::spawn(move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if cancel_arc.load(Ordering::Relaxed) {
                    let _ = tx.send(AppEvent::SummaryRefineDone);
                    ui_ctx.request_repaint();
                    return;
                }
                let prompt_msgs = build_llm_summary_prompt(&snapshot_msgs, &budget_clone);
                let mut guard = llm_arc.lock().unwrap_or_else(|e| e.into_inner());
                if cancel_arc.load(Ordering::Relaxed) {
                    let _ = tx.send(AppEvent::SummaryRefineDone);
                    ui_ctx.request_repaint();
                    return;
                }
                if let Some(ref mut llm) = *guard {
                    let sys = "Du lager ekstremt presise, korte og nyttige oppsummeringer på norsk av avbrutte samtaler slik at svaret kan fortsettes sømløst.";
                    let res = llm.generate_messages_with_callback_and_status(
                        sys,
                        true, // Alltid uten intern tenking for lynrask bakgrunns-oppsummering
                        &prompt_msgs,
                        budget_clone.max_tokens.clamp(64, 900),
                        0.25,
                        0.90,
                        Some(cancel_arc.as_ref()),
                        |_| {},
                        |_| !cancel_arc.load(Ordering::Relaxed),
                    );
                    // Nullstill KV-cache etter oppsummeringskallet så ikke oppsummeringsprompten henger igjen
                    llm.reset_conversation_cache();

                    if !cancel_arc.load(Ordering::Relaxed) {
                        if let Ok(raw) = res {
                            let clean = raw.trim();
                            if clean.chars().count() >= 24 {
                                let formatted = format!(
                                    "📋 **Oppsummering ved avbrudd** (AI-raffinert • Budsjett: ~{} tokens / ~{} ord)\n\n{}",
                                    budget_clone.target_tokens, budget_clone.target_words, clean
                                );
                                let _ = tx.send(AppEvent::SummaryRefined {
                                    thread_id,
                                    text: formatted,
                                    budget: budget_clone,
                                });
                            }
                        }
                    }
                }
                let _ = tx.send(AppEvent::SummaryRefineDone);
                ui_ctx.request_repaint();
            }));
        });
    }

    fn cancel_generation(&mut self) {
        if self.is_generating {
            self.cancel_flag.store(true, Ordering::SeqCst);
            self.status_msg = "Avbryter generering og lager oppsummering...".to_string();
        }
    }

    fn open_python_runner_popup(&mut self, code: String) {
        if !self.py_popup.runtime_checked {
            self.py_popup.runtime_info = detect_python3();
            self.py_popup.runtime_checked = true;
        }
        // Hvis ny kode åpnes mens ingenting kjører, nullstill forrige kjøreresultat
        if self.py_popup.running_job.is_none() && self.py_popup.code != code {
            self.py_popup.last_result = None;
            self.py_popup.live_stdout.clear();
            self.py_popup.live_stderr.clear();
            self.py_popup.sent_notice = None;
        }
        self.py_popup.code = code;
        if self.py_popup.stdin_input.trim().is_empty() {
            if let Some(sample) = extract_sample_input_from_messages(&self.chat_messages) {
                self.py_popup.stdin_input = sample;
            }
        }
        self.py_popup.open = true;
    }

    fn start_python_popup_run(&mut self) {
        if let Some(ref job) = self.py_popup.running_job {
            job.cancel();
        }
        if !self.py_popup.runtime_checked {
            self.py_popup.runtime_info = detect_python3();
            self.py_popup.runtime_checked = true;
        }
        self.py_popup.live_stdout.clear();
        self.py_popup.live_stderr.clear();
        self.py_popup.last_result = None;
        self.py_popup.sent_notice = None;
        self.py_popup.last_stdin_used = self.py_popup.stdin_input.clone();

        let req = PythonRunRequest {
            code: self.py_popup.code.clone(),
            stdin_input: self.py_popup.stdin_input.clone(),
            interactive_stdin: self.py_popup.interactive_stdin,
            enable_cprofile: self.py_popup.enable_cprofile,
            sort_key: self.py_popup.sort_key,
            top_rows: self.py_popup.top_rows,
            timeout_secs: self.py_popup.timeout_secs,
        };
        let job = spawn_python_run(
            req,
            self.py_popup.runtime_info.clone(),
            Some(self.egui_ctx.clone()),
        );
        self.py_popup.running_job = Some(job);
    }

    fn poll_python_runner_events(&mut self) {
        let mut finished_res: Option<PythonRunResult> = None;
        if let Some(ref job) = self.py_popup.running_job {
            while let Ok(ev) = job.event_rx.try_recv() {
                match ev {
                    PythonRunEvent::StdoutChunk(chunk) => {
                        self.py_popup.live_stdout.push_str(&chunk);
                    }
                    PythonRunEvent::StderrChunk(chunk) => {
                        self.py_popup.live_stderr.push_str(&chunk);
                    }
                    PythonRunEvent::Finished(res) => {
                        finished_res = Some(res);
                    }
                }
            }
        }
        if let Some(res) = finished_res {
            self.py_popup.running_job = None;
            self.py_popup.live_stdout = res.stdout.clone();
            self.py_popup.live_stderr = res.stderr.clone();
            self.py_popup.last_result = Some(res);
        }
    }

    fn send_python_result_to_active_thread(&mut self, ask_model: bool) {
        let Some(ref res) = self.py_popup.last_result else {
            return;
        };
        let formatted = format_run_result_for_chat(
            res,
            &self.py_popup.last_stdin_used,
            self.py_popup.send_include_output,
            self.py_popup.send_include_profile,
            self.py_popup.send_include_input,
            &self.py_popup.send_comment,
        );
        if formatted.trim().is_empty() {
            return;
        }

        if ask_model && !self.is_generating {
            self.current_prompt = formatted;
            self.py_popup.send_comment.clear();
            self.py_popup.sent_notice =
                Some("✓ Sendt til chattråden og startet svar fra modellen!".to_string());
            self.send_prompt();
            return;
        }

        // Legg direkte inn som en lagret melding i nåværende chattråd (uten å vente på modell)
        let tid = self.ensure_active_thread();
        let stored = if let (Some(ref db), Some(thread_id)) = (&self.chat_db, tid) {
            db.append_message(thread_id, "Du", &formatted, MessageStatus::Completed)
                .unwrap_or_else(|_| StoredMessage {
                    id: -1,
                    thread_id,
                    seq: self.chat_messages.len() as i64 + 1,
                    sender: "Du".to_string(),
                    content: formatted.clone(),
                    status: MessageStatus::Completed,
                    estimated_tokens: estimate_tokens(&formatted),
                    created_at: 0,
                    updated_at: 0,
                })
        } else {
            StoredMessage {
                id: -1,
                thread_id: tid.unwrap_or(-1),
                seq: self.chat_messages.len() as i64 + 1,
                sender: "Du".to_string(),
                content: formatted.clone(),
                status: MessageStatus::Completed,
                estimated_tokens: estimate_tokens(&formatted),
                created_at: 0,
                updated_at: 0,
            }
        };
        self.chat_messages.push(stored);
        let inter = self.active_thread_interrupted;
        let _ = self.recalculate_and_save_summary_budget(inter, None, None);
        self.refresh_threads_list();
        self.py_popup.send_comment.clear();
        self.py_popup.sent_notice =
            Some("✓ Resultat og cProfile-rapport lagt til i nåværende chattråd!".to_string());
        self.status_msg = "Python-kjøreresultat og cProfile ble sendt til aktiv chattråd.".to_string();
    }

    fn render_python_runner_popup(&mut self, ctx: &egui::Context) {
        if !self.py_popup.open {
            return;
        }

        let mut is_open = self.py_popup.open;
        let mut trigger_run = false;
        let mut trigger_stop = false;
        let mut trigger_fetch_sample = false;
        let mut trigger_send_only = false;
        let mut trigger_send_and_ask = false;

        egui::Window::new("🐍 Python 3 Runner & cProfile")
            .open(&mut is_open)
            .resizable(true)
            .collapsible(true)
            .default_size([780.0, 640.0])
            .min_size([520.0, 420.0])
            .show(ctx, |ui| {
                let is_running = self.py_popup.running_job.is_some();

                // 1. Topp-verktøylinje: Python-versjon, cProfile-innstillinger, Kjør/Stopp
                ui.horizontal_wrapped(|ui| {
                    if let Some(ref rt) = self.py_popup.runtime_info {
                        ui.colored_label(
                            egui::Color32::from_rgb(100, 235, 145),
                            egui::RichText::new(format!("🐍 {}", rt.version)).strong(),
                        );
                    } else {
                        ui.colored_label(
                            egui::Color32::from_rgb(255, 115, 100),
                            "⚠️ Python 3 ikke funnet i PATH",
                        );
                    }

                    ui.separator();
                    ui.checkbox(&mut self.py_popup.enable_cprofile, "cProfile");

                    if self.py_popup.enable_cprofile {
                        egui::ComboBox::from_id_source("py_cprofile_sort")
                            .selected_text(self.py_popup.sort_key.as_pstats_key())
                            .width(92.0)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut self.py_popup.sort_key,
                                    ProfileSortKey::CumTime,
                                    ProfileSortKey::CumTime.label(),
                                );
                                ui.selectable_value(
                                    &mut self.py_popup.sort_key,
                                    ProfileSortKey::TotTime,
                                    ProfileSortKey::TotTime.label(),
                                );
                                ui.selectable_value(
                                    &mut self.py_popup.sort_key,
                                    ProfileSortKey::Calls,
                                    ProfileSortKey::Calls.label(),
                                );
                                ui.selectable_value(
                                    &mut self.py_popup.sort_key,
                                    ProfileSortKey::Name,
                                    ProfileSortKey::Name.label(),
                                );
                            });
                        ui.label("Topp:");
                        ui.add(
                            egui::DragValue::new(&mut self.py_popup.top_rows)
                                .range(5..=60)
                                .speed(1),
                        );
                    }

                    ui.label("Timeout (s):");
                    ui.add(
                        egui::DragValue::new(&mut self.py_popup.timeout_secs)
                            .range(2..=300)
                            .speed(1),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if is_running {
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new("⏹ Stopp prosess")
                                            .color(egui::Color32::WHITE)
                                            .strong(),
                                    )
                                    .fill(egui::Color32::from_rgb(175, 48, 48))
                                    .rounding(egui::Rounding::same(4.0)),
                                )
                                .clicked()
                            {
                                trigger_stop = true;
                            }
                            if let Some(ref job) = self.py_popup.running_job {
                                ui.spinner();
                                ui.colored_label(
                                    egui::Color32::from_rgb(255, 215, 85),
                                    format!("Kjører i egen tråd ({:.1}s)...", job.started_at.elapsed().as_secs_f32()),
                                );
                            }
                        } else {
                            let run_lbl = if self.py_popup.enable_cprofile {
                                "▶ Kjør med cProfile"
                            } else {
                                "▶ Kjør Python 3"
                            };
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new(run_lbl)
                                            .color(egui::Color32::from_rgb(18, 28, 22))
                                            .strong(),
                                    )
                                    .fill(egui::Color32::from_rgb(95, 228, 145))
                                    .rounding(egui::Rounding::same(4.0)),
                                )
                                .clicked()
                            {
                                trigger_run = true;
                            }
                        }
                    });
                });

                ui.separator();

                // 2. Sammenleggbar redigerbar Python-kode (slik at du kan justere kode før ny kjøring)
                let code_lines = self.py_popup.code.lines().count().max(1);
                ui.horizontal(|ui| {
                    let toggle_lbl = if self.py_popup.show_code_editor {
                        format!("▼ Python 3-kode ({} linjer – redigerbar)", code_lines)
                    } else {
                        format!("▶ Vis / rediger Python 3-kode ({} linjer)", code_lines)
                    };
                    if ui.small_button(toggle_lbl).clicked() {
                        self.py_popup.show_code_editor = !self.py_popup.show_code_editor;
                    }
                });
                if self.py_popup.show_code_editor {
                    egui::ScrollArea::vertical()
                        .id_source("py_popup_code_scroll")
                        .max_height(145.0)
                        .show(ui, |ui| {
                            ui.add(
                                egui::TextEdit::multiline(&mut self.py_popup.code)
                                    .desired_width(f32::INFINITY)
                                    .desired_rows(7)
                                    .font(egui::TextStyle::Monospace)
                                    .code_editor(),
                            );
                        });
                }

                ui.add_space(4.0);

                // 3. Manuelt input (stdin) gjennom prompt
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        egui::RichText::new("⌨ Manuelt input (stdin):")
                            .color(egui::Color32::from_rgb(155, 210, 255))
                            .strong(),
                    );
                    if ui
                        .small_button("📥 Hent Sample Input")
                        .on_hover_text("Hent eventuelt Sample Input automatisk fra aktiv chattråd")
                        .clicked()
                    {
                        trigger_fetch_sample = true;
                    }
                    if ui.small_button("Tøm").clicked() {
                        self.py_popup.stdin_input.clear();
                    }
                    ui.checkbox(
                        &mut self.py_popup.interactive_stdin,
                        "Interaktiv stdin (send linjer mens programmet kjører)",
                    )
                    .on_hover_text(
                        "La av for standard stdin-fil/Kattis-input (sender EOF med én gang). Slå på for interaktive input()-spørsmål.",
                    );
                });

                egui::ScrollArea::vertical()
                    .id_source("py_popup_stdin_scroll")
                    .max_height(88.0)
                    .show(ui, |ui| {
                        ui.add(
                            egui::TextEdit::multiline(&mut self.py_popup.stdin_input)
                                .desired_width(f32::INFINITY)
                                .desired_rows(3)
                                .font(egui::TextStyle::Monospace)
                                .hint_text(
                                    "Skriv eller lim inn input som mates til programmet via stdin (f.eks. Sample Input)...",
                                ),
                        );
                    });

                // Interaktiv linje-sending mens prosessen kjører
                if is_running && self.py_popup.interactive_stdin {
                    ui.add_space(3.0);
                    ui.horizontal(|ui| {
                        ui.label("Live stdin:");
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut self.py_popup.interactive_line_buf)
                                .desired_width((ui.available_width() - 155.0).max(120.0))
                                .font(egui::TextStyle::Monospace)
                                .hint_text("Skriv én linje og trykk Enter..."),
                        );
                        let send_clicked = ui.small_button("Send linje ↵").clicked()
                            || (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)));
                        if send_clicked {
                            let line = std::mem::take(&mut self.py_popup.interactive_line_buf);
                            if let Some(ref job) = self.py_popup.running_job {
                                let _ = job.send_stdin_line(line);
                            }
                        }
                        if ui
                            .small_button("Send EOF")
                            .on_hover_text("Lukk stdin (Ctrl+D/Ctrl+Z) så programmet vet at input er ferdig")
                            .clicked()
                        {
                            if let Some(ref mut job) = self.py_popup.running_job {
                                job.send_eof();
                            }
                        }
                    });
                }

                ui.separator();

                // 4. Statuslinje & visningsvalg for Output + cProfile
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut self.py_popup.view_tab, PyResultView::Split, "📊 Delt visning");
                    ui.selectable_value(&mut self.py_popup.view_tab, PyResultView::OutputOnly, "📤 Output");
                    ui.selectable_value(&mut self.py_popup.view_tab, PyResultView::ProfileOnly, "⏱ cProfile");

                    if let Some(ref res) = self.py_popup.last_result {
                        ui.separator();
                        if let Some(ref err) = res.error_msg {
                            ui.colored_label(egui::Color32::from_rgb(255, 110, 100), format!("❌ {}", err));
                        } else if res.timed_out {
                            ui.colored_label(
                                egui::Color32::from_rgb(255, 185, 75),
                                format!("⏱ Tidsavbrudd ({:.0} ms)", res.wall_ms),
                            );
                        } else if res.cancelled {
                            ui.colored_label(
                                egui::Color32::from_rgb(255, 185, 75),
                                format!("⏹ Avbrutt ({:.0} ms)", res.wall_ms),
                            );
                        } else {
                            let (col, icon) = if res.exit_code == Some(0) {
                                (egui::Color32::from_rgb(95, 235, 145), "✅")
                            } else {
                                (egui::Color32::from_rgb(255, 115, 100), "❌")
                            };
                            ui.colored_label(
                                col,
                                format!(
                                    "{} Exit {} • {:.2} ms • {} kall",
                                    icon,
                                    res.exit_code.unwrap_or(-1),
                                    res.wall_ms,
                                    res.profile_total_calls
                                ),
                            );
                        }
                    }
                });

                if let Some(ref res) = self.py_popup.last_result {
                    if let Some(ref hot) = res.top_user_hotspot {
                        ui.colored_label(
                            egui::Color32::from_rgb(255, 200, 105),
                            egui::RichText::new(format!("🔥 Flaskehals: {}", hot)).small().strong(),
                        );
                    }
                }

                ui.add_space(3.0);

                // 5. Resultatområde (Output + cProfile)
                let footer_reserve = if self.py_popup.last_result.is_some() { 94.0 } else { 12.0 };
                let results_h = (ui.available_height() - footer_reserve).max(150.0);

                let render_output_pane = |ui: &mut egui::Ui, max_h: f32, stdout: &str, stderr: &str| {
                    egui::Frame::none()
                        .fill(egui::Color32::from_rgb(18, 20, 26))
                        .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(48, 54, 68)))
                        .rounding(egui::Rounding::same(5.0))
                        .inner_margin(egui::Margin::same(7.0))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("📤 Output (stdout / stderr)")
                                        .color(egui::Color32::from_rgb(175, 225, 195))
                                        .small()
                                        .strong(),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if !stdout.is_empty() && ui.small_button("📋 Kopier output").clicked() {
                                        ui.ctx().copy_text(stdout.to_string());
                                    }
                                });
                            });
                            egui::ScrollArea::both()
                                .id_source("py_popup_out_scroll")
                                .max_height((max_h - 32.0).max(60.0))
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    if stdout.is_empty() && stderr.is_empty() {
                                        ui.colored_label(
                                            egui::Color32::from_gray(145),
                                            "(Trykk «▶ Kjør med cProfile» for å se utskrift her)",
                                        );
                                    } else {
                                        if !stdout.is_empty() {
                                            let mut s_ref: &str = stdout;
                                            ui.add(
                                                egui::TextEdit::multiline(&mut s_ref)
                                                    .frame(false)
                                                    .desired_width(f32::INFINITY)
                                                    .font(egui::TextStyle::Monospace)
                                                    .text_color(egui::Color32::from_rgb(232, 240, 248)),
                                            );
                                        }
                                        if !stderr.is_empty() {
                                            ui.add_space(4.0);
                                            ui.colored_label(
                                                egui::Color32::from_rgb(255, 125, 110),
                                                egui::RichText::new("stderr:").small().strong(),
                                            );
                                            let mut e_ref: &str = stderr;
                                            ui.add(
                                                egui::TextEdit::multiline(&mut e_ref)
                                                    .frame(false)
                                                    .desired_width(f32::INFINITY)
                                                    .font(egui::TextStyle::Monospace)
                                                    .text_color(egui::Color32::from_rgb(255, 145, 130)),
                                            );
                                        }
                                    }
                                });
                        });
                };

                let prof_text = self
                    .py_popup
                    .last_result
                    .as_ref()
                    .map(|r| r.profile_table.as_str())
                    .unwrap_or("");

                let render_profile_pane = |ui: &mut egui::Ui, max_h: f32, prof: &str, running: bool| {
                    egui::Frame::none()
                        .fill(egui::Color32::from_rgb(17, 21, 28))
                        .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(52, 68, 92)))
                        .rounding(egui::Rounding::same(5.0))
                        .inner_margin(egui::Margin::same(7.0))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new("⏱ cProfile-profilering (pstats)")
                                        .color(egui::Color32::from_rgb(135, 205, 255))
                                        .small()
                                        .strong(),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if !prof.is_empty() && ui.small_button("📋 Kopier cProfile").clicked() {
                                        ui.ctx().copy_text(prof.to_string());
                                    }
                                });
                            });
                            egui::ScrollArea::both()
                                .id_source("py_popup_prof_scroll")
                                .max_height((max_h - 32.0).max(60.0))
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    if running {
                                        ui.colored_label(
                                            egui::Color32::from_rgb(255, 215, 95),
                                            "Samler inn cProfile-målinger...",
                                        );
                                    } else if prof.is_empty() {
                                        ui.colored_label(
                                            egui::Color32::from_gray(145),
                                            "(cProfile-tabell vises her etter kjøring)",
                                        );
                                    } else {
                                        let mut p_ref: &str = prof;
                                        ui.add(
                                            egui::TextEdit::multiline(&mut p_ref)
                                                .frame(false)
                                                .desired_width(f32::INFINITY)
                                                .font(egui::TextStyle::Monospace)
                                                .text_color(egui::Color32::from_rgb(205, 226, 248)),
                                        );
                                    }
                                });
                        });
                };

                match self.py_popup.view_tab {
                    PyResultView::Split => {
                        let half_h = (results_h * 0.48).max(85.0);
                        render_output_pane(
                            ui,
                            half_h,
                            &self.py_popup.live_stdout,
                            &self.py_popup.live_stderr,
                        );
                        ui.add_space(4.0);
                        render_profile_pane(ui, half_h, prof_text, is_running);
                    }
                    PyResultView::OutputOnly => {
                        render_output_pane(
                            ui,
                            results_h,
                            &self.py_popup.live_stdout,
                            &self.py_popup.live_stderr,
                        );
                    }
                    PyResultView::ProfileOnly => {
                        render_profile_pane(ui, results_h, prof_text, is_running);
                    }
                }

                // 6. Send resultat + cProfile tilbake til nåværende chattråd
                if let Some(ref res) = self.py_popup.last_result {
                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            egui::RichText::new("Send til aktiv tråd:")
                                .color(egui::Color32::WHITE)
                                .strong(),
                        );
                        ui.checkbox(&mut self.py_popup.send_include_output, "Output");
                        ui.checkbox(&mut self.py_popup.send_include_profile, "cProfile");
                        ui.checkbox(&mut self.py_popup.send_include_input, "Input");
                        if ui.small_button("📋 Kopier rapport").clicked() {
                            let rep = format_run_result_for_chat(
                                res,
                                &self.py_popup.last_stdin_used,
                                self.py_popup.send_include_output,
                                self.py_popup.send_include_profile,
                                self.py_popup.send_include_input,
                                &self.py_popup.send_comment,
                            );
                            ui.ctx().copy_text(rep);
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut self.py_popup.send_comment)
                                .desired_width((ui.available_width() - 335.0).max(120.0))
                                .hint_text("Valgfri kommentar / spørsmål (f.eks. «Optimaliser flaskehalsen»)..."),
                        );
                        if ui
                            .add(
                                egui::Button::new(
                                    egui::RichText::new("💬 Send til chattråd")
                                        .color(egui::Color32::WHITE)
                                        .strong(),
                                )
                                .fill(egui::Color32::from_rgb(44, 78, 122))
                                .rounding(egui::Rounding::same(4.0)),
                            )
                            .on_hover_text("Lagre output og cProfile-profilering som melding i nåværende chattråd")
                            .clicked()
                        {
                            trigger_send_only = true;
                        }
                        if ui
                            .add_enabled(
                                !self.is_generating,
                                egui::Button::new(
                                    egui::RichText::new("🤖 Send & spør modellen")
                                        .color(egui::Color32::from_rgb(20, 30, 24))
                                        .strong(),
                                )
                                .fill(egui::Color32::from_rgb(95, 225, 155))
                                .rounding(egui::Rounding::same(4.0)),
                            )
                            .on_hover_text("Send output + cProfile til nåværende chattråd og be modellen svare/optimalisere")
                            .clicked()
                        {
                            trigger_send_and_ask = true;
                        }
                    });
                    if let Some(ref note) = self.py_popup.sent_notice {
                        ui.colored_label(
                            egui::Color32::from_rgb(100, 235, 145),
                            egui::RichText::new(note).small(),
                        );
                    }
                }
            });

        self.py_popup.open = is_open;
        if !self.py_popup.open {
            if let Some(ref job) = self.py_popup.running_job {
                job.cancel();
            }
        }
        if trigger_stop {
            if let Some(ref job) = self.py_popup.running_job {
                job.cancel();
            }
        }
        if trigger_fetch_sample {
            if let Some(sample) = extract_sample_input_from_messages(&self.chat_messages) {
                self.py_popup.stdin_input = sample;
            }
        }
        if trigger_run {
            self.start_python_popup_run();
        }
        if trigger_send_only {
            self.send_python_result_to_active_thread(false);
        } else if trigger_send_and_ask {
            self.send_python_result_to_active_thread(true);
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

        // Avbryt eventuell bakgrunns-oppsummering før vi starter ny generering
        self.summary_cancel_flag.store(true, Ordering::SeqCst);
        self.is_refining_summary = false;

        let thread_id = self.ensure_active_thread();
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

        // Automatisk tittel fra første melding i ny tråd
        let is_first_user_msg = !self.chat_messages.iter().any(|m| m.sender == "Du");
        if is_first_user_msg {
            if let (Some(ref db), Some(tid)) = (&self.chat_db, thread_id) {
                let auto_title = auto_title_from_prompt(&user_display_text);
                let _ = db.rename_thread(tid, &auto_title);
            }
        }

        // Lagre bruker-melding + tom strømmende modell-melding direkte i SQLite
        let (user_stored, model_stored) = if let (Some(ref db), Some(tid)) = (&self.chat_db, thread_id)
        {
            let _ = db.update_thread_system_prompt(tid, &self.system_prompt);
            let u = db
                .append_message(tid, "Du", &user_display_text, MessageStatus::Completed)
                .unwrap_or_else(|_| StoredMessage {
                    id: -1,
                    thread_id: tid,
                    seq: self.chat_messages.len() as i64 + 1,
                    sender: "Du".to_string(),
                    content: user_display_text.clone(),
                    status: MessageStatus::Completed,
                    estimated_tokens: estimate_tokens(&user_display_text),
                    created_at: 0,
                    updated_at: 0,
                });
            let m = db
                .append_message(tid, "Modell", "", MessageStatus::Streaming)
                .unwrap_or_else(|_| StoredMessage {
                    id: -1,
                    thread_id: tid,
                    seq: self.chat_messages.len() as i64 + 2,
                    sender: "Modell".to_string(),
                    content: String::new(),
                    status: MessageStatus::Streaming,
                    estimated_tokens: 0,
                    created_at: 0,
                    updated_at: 0,
                });
            (u, m)
        } else {
            let tid = thread_id.unwrap_or(-1);
            (
                StoredMessage {
                    id: -1,
                    thread_id: tid,
                    seq: self.chat_messages.len() as i64 + 1,
                    sender: "Du".to_string(),
                    content: user_display_text.clone(),
                    status: MessageStatus::Completed,
                    estimated_tokens: estimate_tokens(&user_display_text),
                    created_at: 0,
                    updated_at: 0,
                },
                StoredMessage {
                    id: -1,
                    thread_id: tid,
                    seq: self.chat_messages.len() as i64 + 2,
                    sender: "Modell".to_string(),
                    content: String::new(),
                    status: MessageStatus::Streaming,
                    estimated_tokens: 0,
                    created_at: 0,
                    updated_at: 0,
                },
            )
        };

        self.streaming_user_msg_id = if user_stored.id >= 0 {
            Some(user_stored.id)
        } else {
            None
        };
        self.streaming_msg_id = if model_stored.id >= 0 {
            Some(model_stored.id)
        } else {
            None
        };
        self.active_generation_thread_id = thread_id;
        self.streaming_tokens_since_flush = 0;
        self.last_db_flush = std::time::Instant::now();

        self.chat_messages.push(user_stored);
        self.chat_messages.push(model_stored);
        self.active_thread_interrupted = false;

        // Kjør oppsummeringsbudsjett-algoritmen med én gang bruker sender ny melding!
        let _ = self.recalculate_and_save_summary_budget(false, None, None);
        self.refresh_threads_list();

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
        let history_snapshot = self.chat_messages.clone();
        let thread_summary_opt = self.active_thread_summary.clone();
        let ctx_limit = self.active_model_ctx_limit;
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

                // 2. Bygg ekte multi-turn meldingsliste (trimmet trygt innenfor effektiv kontekstgrense!)
                let mut raw_messages: Vec<ChatMessage> = Vec::new();
                if use_context {
                    let history_len = history_snapshot.len();
                    let prior = if history_len >= 2 {
                        &history_snapshot[..history_len - 2]
                    } else {
                        &[]
                    };
                    for msg in prior {
                        if msg.sender == "System" || msg.status == MessageStatus::Summary {
                            continue;
                        }
                        let t = strip_interruption_markers(&msg.content).trim();
                        if t.is_empty() {
                            continue;
                        }
                        if msg.sender == "Du" {
                            raw_messages.push(ChatMessage {
                                role: "user".to_string(),
                                content: t.to_string(),
                            });
                        } else if msg.sender == "Modell" {
                            raw_messages.push(ChatMessage {
                                role: "assistant".to_string(),
                                content: t.to_string(),
                            });
                        }
                    }
                }
                raw_messages.push(ChatMessage {
                    role: "user".to_string(),
                    content: final_prompt,
                });

                let messages = fit_messages_to_context_budget(
                    &raw_messages,
                    &base_system_prompt,
                    ctx_limit,
                    max_toks.min(ctx_limit / 2) + 128,
                    thread_summary_opt.as_deref(),
                );

                // 3. Utfør inferens med safe mutex recovery og 60 Hz UI-repaint throttling
                Self::run_inference_worker(
                    llm_arc,
                    tx.clone(),
                    ui_ctx.clone(),
                    cancel_arc,
                    base_system_prompt,
                    disable_think,
                    messages,
                    max_toks,
                    temp,
                    p,
                    top_k,
                    rep_pen,
                    auto_eval,
                );
            }));

            if run_result.is_err() {
                let _ = tx.send(AppEvent::InferenceError(
                    "Uventet intern feil (fanget trygt for å hindre krasj). Oppsummering er lagret slik at du kan fortsette."
                        .to_string(),
                ));
                ui_ctx.request_repaint();
            }
        });
    }

    /// Fortsetter en avbrutt chattråd sømløst der den slapp ved å mate inn lagret oppsummering
    /// og siste del av det avbrutte svaret innenfor trygg kontekstgrense.
    fn resume_interrupted_thread(&mut self) {
        if self.is_generating {
            return;
        }
        if self.loaded_model_info.is_none() {
            self.status_msg =
                "Last inn en lokal modell i fanen 'Lokale Modeller' først for å fortsette tråden."
                    .to_string();
            return;
        }

        // Avbryt eventuell bakgrunns-oppsummering
        self.summary_cancel_flag.store(true, Ordering::SeqCst);
        self.is_refining_summary = false;

        let thread_id = self.ensure_active_thread();
        self.cancel_flag.store(false, Ordering::SeqCst);

        let messages = build_resume_messages(
            &self.chat_messages,
            self.active_thread_summary.as_deref(),
            self.active_model_ctx_limit,
            self.max_tokens,
        );

        let model_stored = if let (Some(ref db), Some(tid)) = (&self.chat_db, thread_id) {
            db.append_message(tid, "Modell", "", MessageStatus::Streaming)
                .unwrap_or_else(|_| StoredMessage {
                    id: -1,
                    thread_id: tid,
                    seq: self.chat_messages.len() as i64 + 1,
                    sender: "Modell".to_string(),
                    content: String::new(),
                    status: MessageStatus::Streaming,
                    estimated_tokens: 0,
                    created_at: 0,
                    updated_at: 0,
                })
        } else {
            StoredMessage {
                id: -1,
                thread_id: thread_id.unwrap_or(-1),
                seq: self.chat_messages.len() as i64 + 1,
                sender: "Modell".to_string(),
                content: String::new(),
                status: MessageStatus::Streaming,
                estimated_tokens: 0,
                created_at: 0,
                updated_at: 0,
            }
        };

        self.streaming_user_msg_id = None;
        self.streaming_msg_id = if model_stored.id >= 0 {
            Some(model_stored.id)
        } else {
            None
        };
        self.active_generation_thread_id = thread_id;
        self.streaming_tokens_since_flush = 0;
        self.last_db_flush = std::time::Instant::now();

        self.chat_messages.push(model_stored);
        self.active_thread_interrupted = false;
        let _ = self.recalculate_and_save_summary_budget(false, None, None);
        self.refresh_threads_list();

        self.is_generating = true;
        self.status_msg = "Fortsetter avbrutt samtale fra lagret oppsummering...".to_string();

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
        let auto_eval = self.auto_evaluate_and_continue;
        let ui_ctx = self.egui_ctx.clone();

        thread::spawn(move || {
            let run_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                Self::run_inference_worker(
                    llm_arc,
                    tx.clone(),
                    ui_ctx.clone(),
                    cancel_arc,
                    base_system_prompt,
                    disable_think,
                    messages,
                    max_toks,
                    temp,
                    p,
                    top_k,
                    rep_pen,
                    auto_eval,
                );
            }));

            if run_result.is_err() {
                let _ = tx.send(AppEvent::InferenceError(
                    "Uventet intern feil ved fortsettelse (fanget trygt).".to_string(),
                ));
                ui_ctx.request_repaint();
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn run_inference_worker(
        llm_arc: Arc<Mutex<Option<LocalLlm>>>,
        tx: Sender<AppEvent>,
        ui_ctx: egui::Context,
        cancel_arc: Arc<AtomicBool>,
        base_system_prompt: String,
        disable_think: bool,
        messages: Vec<ChatMessage>,
        max_toks: usize,
        temp: f64,
        p: f64,
        top_k: usize,
        rep_pen: f32,
        auto_eval: bool,
    ) {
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
            let mut last_repaint = std::time::Instant::now() - std::time::Duration::from_secs(1);

            let res = llm.generate_messages_with_callback_and_status(
                &base_system_prompt,
                disable_think,
                &messages,
                max_toks,
                temp,
                p,
                Some(cancel_arc.as_ref()),
                move |status_str| {
                    let _ = tx_status.send(AppEvent::InferenceStatus(status_str.to_string()));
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

            let first_ans = first_answer_ref
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if auto_eval && !first_ans.trim().is_empty() && !llm.last_hit_context_limit() {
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
                        let _ = tx_eval_token.send(AppEvent::InferenceToken(token.to_string()));
                        if last_eval_repaint.elapsed() >= std::time::Duration::from_millis(16) {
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

            let _ = tx.send(AppEvent::InferenceFinished {
                stats: llm.last_stats,
                stopped_at_limit: llm.last_stopped_at_limit(),
                hit_context_limit: llm.last_hit_context_limit(),
            });
            ui_ctx.request_repaint();
        } else {
            let _ = tx.send(AppEvent::InferenceError(
                "Ingen modell er lastet inn i minnet enda. Gå til 'Lokale Modeller' og klikk 'Last inn & Åpne i Chat'."
                    .to_string(),
            ));
            ui_ctx.request_repaint();
        }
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
                                effective_context_limit: model.effective_context_limit(),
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
        self.poll_python_runner_events();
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
                            self.active_model_ctx_limit = info.effective_context_limit.max(1024);
                            self.loaded_model_info = Some(info);
                            self.status_msg = msg;
                            let inter = self.active_thread_interrupted;
                            let _ = self.recalculate_and_save_summary_budget(inter, None, None);
                            self.refresh_threads_list();
                        }
                        Err(err) => {
                            self.status_msg = format!("Kunne ikke laste modell: {}", err);
                            self.push_local_system_notice(format!("⚠️ {}", err));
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
                    if let Some(last) = self.chat_messages.last_mut() {
                        if last.sender == "Modell" {
                            last.content.push_str(&token);
                            self.streaming_tokens_since_flush += 1;
                        }
                    }
                    // Lagre sjekkpunkt i SQLite + kjør budsjettalgoritmen løpende under utskrift
                    if self.streaming_tokens_since_flush >= 32
                        || self.last_db_flush.elapsed() >= std::time::Duration::from_millis(1200)
                    {
                        self.flush_streaming_checkpoint();
                    }
                }
                AppEvent::InferenceFinished {
                    stats,
                    stopped_at_limit,
                    hit_context_limit,
                } => {
                    self.last_gen_stats = Some(stats);

                    // Sjekk om svaret faktisk ble avbrutt av hard kontekstgrense eller avkuttet før ferdig
                    let last_content = self
                        .chat_messages
                        .last()
                        .filter(|m| m.sender == "Modell")
                        .map(|m| m.content.clone())
                        .unwrap_or_default();
                    let still_in_unclosed_block = {
                        let fenced = last_content
                            .lines()
                            .filter(|l| l.trim_start().starts_with("```"))
                            .count();
                        let unclosed_thought = last_content.starts_with("💭 Tenker:\n")
                            && !last_content.contains("\n---\n");
                        fenced % 2 == 1 || unclosed_thought
                    };
                    let treated_as_interrupted =
                        hit_context_limit || (stopped_at_limit && still_in_unclosed_block);

                    if treated_as_interrupted {
                        let cause = if hit_context_limit {
                            "nådde trygg kontekstgrense"
                        } else {
                            "stoppet ved maks-tokens før blokk ble lukket"
                        };
                        self.finalize_interrupted_generation(
                            MessageStatus::Interrupted,
                            cause,
                            !hit_context_limit,
                        );
                        self.status_msg = format!(
                            "⏸ Avbrutt ({}) – oppsummering lagret. Klikk «Fortsett der du slapp».",
                            cause
                        );
                    } else {
                        // FULLFØRT NORMALT: Lagre melding som 'completed' og kjør budsjettalgoritmen,
                        // men IKKE generer oppsummering (unødvendig når svaret fullføres)!
                        self.is_generating = false;
                        self.active_generation_thread_id = None;
                        self.active_thread_interrupted = false;
                        if let Some(last) = self.chat_messages.last_mut() {
                            if last.sender == "Modell" {
                                last.status = MessageStatus::Completed;
                                last.estimated_tokens = estimate_tokens(&last.content);
                            }
                        }
                        if let (Some(ref db), Some(msg_id)) =
                            (&self.chat_db, self.streaming_msg_id.take())
                        {
                            let _ =
                                db.update_message(msg_id, &last_content, MessageStatus::Completed);
                        }
                        self.streaming_user_msg_id = None;
                        let _ = self.recalculate_and_save_summary_budget(
                            false,
                            Some(stats.prompt_tokens),
                            Some(stats.generated_tokens),
                        );
                        self.refresh_threads_list();

                        let badge = stats.format_badge();
                        self.status_msg = if badge.is_empty() {
                            "Generering fullført (lagret i lokal database).".to_string()
                        } else {
                            format!("Ferdig • {}", badge)
                        };
                    }
                }
                AppEvent::InferenceCancelled => {
                    if let Some(last) = self.chat_messages.last_mut() {
                        if last.sender == "Modell" {
                            if last.content.is_empty() {
                                last.content.push_str("[Avbrutt av bruker]");
                            } else if !last.content.ends_with("[Avbrutt av bruker]") {
                                last.content.push_str("\n[Avbrutt av bruker]");
                            }
                        }
                    }
                    self.finalize_interrupted_generation(
                        MessageStatus::Interrupted,
                        "avbrutt av bruker",
                        true,
                    );
                    self.status_msg =
                        "⏸ Generering avbrutt – oppsummering lagret i lokal database. Klikk «Fortsett der du slapp»."
                            .to_string();
                }
                AppEvent::InferenceError(err) => {
                    if let Some(last) = self.chat_messages.last_mut() {
                        if last.sender == "Modell" {
                            if !last.content.is_empty() {
                                last.content.push('\n');
                            }
                            last.content.push_str(&format!("[Feil: {}]", err));
                        }
                    }
                    self.finalize_interrupted_generation(
                        MessageStatus::Error,
                        "stoppet av feil",
                        false,
                    );
                    self.status_msg = format!(
                        "Inferens-feil: {} (oppsummering lagret slik at du kan fortsette)",
                        err
                    );
                }
                AppEvent::CompositePromptReady(composite) => {
                    let len = self.chat_messages.len();
                    if len >= 2 {
                        self.chat_messages[len - 2].content = composite.clone();
                        self.chat_messages[len - 2].estimated_tokens = estimate_tokens(&composite);
                    }
                    if let (Some(ref db), Some(uid)) = (&self.chat_db, self.streaming_user_msg_id) {
                        let _ = db.update_message(uid, &composite, MessageStatus::Completed);
                        if let Some(tid) = self.active_thread_id {
                            let user_count = self
                                .chat_messages
                                .iter()
                                .filter(|m| m.sender == "Du")
                                .count();
                            if user_count == 1 {
                                let _ = db.rename_thread(tid, &auto_title_from_prompt(&composite));
                            }
                        }
                    }
                    let _ = self.recalculate_and_save_summary_budget(false, None, None);
                    self.refresh_threads_list();
                    self.status_msg = "Kjører prefill og genererer svar...".to_string();
                }
                AppEvent::SummaryRefined {
                    thread_id,
                    text,
                    budget,
                } => {
                    if let Some(ref db) = self.chat_db {
                        if let Ok(sum_msg) = db.upsert_last_summary_message(thread_id, &text, &budget)
                        {
                            if self.active_thread_id == Some(thread_id) {
                                self.active_thread_summary = Some(text);
                                if self
                                    .chat_messages
                                    .last()
                                    .map(|m| m.status == MessageStatus::Summary)
                                    .unwrap_or(false)
                                {
                                    *self.chat_messages.last_mut().unwrap() = sum_msg;
                                } else {
                                    self.chat_messages.push(sum_msg);
                                }
                            }
                        }
                        self.refresh_threads_list();
                    }
                    self.status_msg =
                        "✓ Avbrudds-oppsummering raffinert og lagret i lokal database.".to_string();
                }
                AppEvent::SummaryRefineDone => {
                    self.is_refining_summary = false;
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

        // Flytende Python 3 + cProfile popup-vindu (kjører skript i egen OS-tråd)
        self.render_python_runner_popup(ctx);

        if self.downloading_filename.is_some()
            || self.is_generating
            || self.is_loading_llm
            || self.is_refining_summary
            || self.py_popup.running_job.is_some()
        {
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
            let sys_w = ui.available_width().max(180.0);
            render_scrollable_multiline_prompt(
                ui,
                &mut self.system_prompt,
                sys_w,
                130.0,
                "system_prompt_scroll",
                "system_prompt_input",
                "Skriv inn System Prompt her...",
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

    fn render_threads_sidebar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("💬 Chattråder")
                    .color(egui::Color32::WHITE)
                    .strong(),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(
                        !self.is_generating,
                        egui::Button::new(
                            egui::RichText::new("➕ Ny")
                                .color(egui::Color32::from_rgb(100, 240, 155))
                                .strong(),
                        ),
                    )
                    .on_hover_text("Start en ny, adskilt chattråd i lokal database")
                    .on_disabled_hover_text("Avbryt eller vent til pågående svar er ferdig først")
                    .clicked()
                {
                    self.create_new_thread();
                }
            });
        });

        ui.add_space(3.0);
        let search_resp = ui.add(
            egui::TextEdit::singleline(&mut self.thread_search)
                .desired_width(f32::INFINITY)
                .hint_text("🔎 Søk i tråder..."),
        );
        if search_resp.changed() {
            self.refresh_threads_list();
        }
        ui.separator();

        let mut action_select: Option<i64> = None;
        let mut action_delete: Option<i64> = None;
        let mut action_commit_rename: Option<(i64, String)> = None;

        let list_h = (ui.available_height() - 28.0).max(120.0);
        egui::ScrollArea::vertical()
            .id_source("threads_list_scroll")
            .max_height(list_h)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let rows = self.threads.clone();
                if rows.is_empty() {
                    ui.colored_label(
                        egui::Color32::from_gray(165),
                        "Ingen chattråder matcher søket.",
                    );
                }
                for row in rows {
                    let is_active = self.active_thread_id == Some(row.id);
                    let fill = if is_active {
                        egui::Color32::from_rgb(36, 48, 66)
                    } else {
                        egui::Color32::from_rgb(24, 27, 34)
                    };
                    let stroke = if is_active {
                        egui::Stroke::new(1.2_f32, egui::Color32::from_rgb(80, 150, 225))
                    } else if row.interrupted {
                        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(155, 115, 48))
                    } else {
                        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(42, 47, 58))
                    };

                    egui::Frame::none()
                        .fill(fill)
                        .stroke(stroke)
                        .rounding(egui::Rounding::same(5.0))
                        .inner_margin(egui::Margin::symmetric(8.0, 6.0))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());

                            if self.renaming_thread_id == Some(row.id) {
                                ui.horizontal(|ui| {
                                    let r = ui.add(
                                        egui::TextEdit::singleline(&mut self.rename_buffer)
                                            .desired_width((ui.available_width() - 52.0).max(80.0)),
                                    );
                                    if (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                                        || ui.small_button("✓").clicked()
                                    {
                                        action_commit_rename =
                                            Some((row.id, self.rename_buffer.clone()));
                                    }
                                    if ui.small_button("✕").clicked() {
                                        self.renaming_thread_id = None;
                                    }
                                });
                            } else {
                                ui.horizontal(|ui| {
                                    let title_btn = ui
                                        .add_enabled(
                                            !self.is_generating || is_active,
                                            egui::Button::new(
                                                egui::RichText::new(&row.title)
                                                    .color(if is_active {
                                                        egui::Color32::WHITE
                                                    } else {
                                                        egui::Color32::from_rgb(218, 224, 236)
                                                    })
                                                    .strong(),
                                            )
                                            .frame(false)
                                            .wrap(),
                                        )
                                        .on_disabled_hover_text(
                                            "Avbryt eller vent til pågående svar er ferdig før du bytter tråd",
                                        );
                                    if title_btn.clicked() && !is_active {
                                        action_select = Some(row.id);
                                    }
                                });

                                ui.horizontal_wrapped(|ui| {
                                    if row.interrupted {
                                        ui.colored_label(
                                            egui::Color32::from_rgb(255, 195, 75),
                                            egui::RichText::new("⏸ Avbrutt").small().strong(),
                                        );
                                    }
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{} mld • {}",
                                            row.message_count,
                                            format_relative_time_no(row.updated_at)
                                        ))
                                        .color(egui::Color32::from_gray(155))
                                        .small(),
                                    );
                                    if row.summary_budget_tokens > 0 {
                                        let hover_info = if row.model_name.is_empty() {
                                            row.summary_budget_reason.clone()
                                        } else {
                                            format!(
                                                "Modell: {}\n{}",
                                                row.model_name, row.summary_budget_reason
                                            )
                                        };
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "• ∑~{}",
                                                row.summary_budget_tokens
                                            ))
                                            .color(egui::Color32::from_rgb(125, 190, 230))
                                            .small(),
                                        )
                                        .on_hover_text(hover_info);
                                    }
                                });

                                if !row.last_preview.is_empty() {
                                    ui.label(
                                        egui::RichText::new(&row.last_preview)
                                            .color(egui::Color32::from_gray(165))
                                            .small(),
                                    );
                                }

                                ui.horizontal(|ui| {
                                    if !is_active
                                        && ui
                                            .add_enabled(
                                                !self.is_generating,
                                                egui::Button::new(egui::RichText::new("Åpne").small()),
                                            )
                                            .clicked()
                                    {
                                        action_select = Some(row.id);
                                    }
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .add_enabled(
                                                    !self.is_generating,
                                                    egui::Button::new(
                                                        egui::RichText::new("🗑")
                                                            .color(egui::Color32::from_rgb(
                                                                235, 120, 120,
                                                            ))
                                                            .small(),
                                                    ),
                                                )
                                                .on_hover_text("Slett chattråd permanent")
                                                .clicked()
                                            {
                                                action_delete = Some(row.id);
                                            }
                                            if ui
                                                .small_button(egui::RichText::new("✏").small())
                                                .on_hover_text("Gi nytt navn til tråden")
                                                .clicked()
                                            {
                                                self.renaming_thread_id = Some(row.id);
                                                self.rename_buffer = row.title.clone();
                                            }
                                        },
                                    );
                                });
                            }
                        });
                    ui.add_space(4.0);
                }
            });

        if let Some((tid, new_title)) = action_commit_rename {
            if let Some(ref db) = self.chat_db {
                let _ = db.rename_thread(tid, &new_title);
            }
            self.renaming_thread_id = None;
            self.refresh_threads_list();
        }
        if let Some(tid) = action_select {
            self.select_thread(tid);
        }
        if let Some(tid) = action_delete {
            self.delete_thread(tid);
        }

        ui.separator();
        let db_tip = self
            .chat_db
            .as_ref()
            .map(|d| format!("Lokal SQLite-database:\n{}", d.db_path.display()))
            .unwrap_or_else(|| "Database ikke initialisert".to_string());
        ui.label(
            egui::RichText::new(format!("💾 {} tråd(er) lagret lokalt", self.threads.len()))
                .color(egui::Color32::from_gray(150))
                .small(),
        )
        .on_hover_text(db_tip);
    }

    fn render_chat_tab(&mut self, ui: &mut egui::Ui) {
        if self.show_threads_sidebar {
            egui::SidePanel::left("chat_threads_sidebar")
                .resizable(true)
                .default_width(245.0)
                .min_width(195.0)
                .max_width(360.0)
                .show_inside(ui, |ui| {
                    self.render_threads_sidebar(ui);
                });
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::none())
            .show_inside(ui, |ui| {
                self.render_chat_main_pane(ui);
            });
    }

    fn render_chat_main_pane(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            let sb_lbl = if self.show_threads_sidebar {
                format!("☰ Tråder ({})", self.threads.len())
            } else {
                format!("☰ Vis tråder ({})", self.threads.len())
            };
            if ui
                .button(egui::RichText::new(sb_lbl).color(egui::Color32::WHITE))
                .on_hover_text("Vis eller skjul oversikten over lagrede chattråder")
                .clicked()
            {
                self.show_threads_sidebar = !self.show_threads_sidebar;
            }
            if ui
                .add_enabled(
                    !self.is_generating,
                    egui::Button::new(
                        egui::RichText::new("➕ Ny chat")
                            .color(egui::Color32::from_rgb(100, 240, 155))
                            .strong(),
                    ),
                )
                .on_hover_text("Opprett en ny, adskilt chattråd")
                .on_disabled_hover_text("Avbryt eller vent til pågående svar er ferdig først")
                .clicked()
            {
                self.create_new_thread();
            }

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
                    egui::RichText::new(format!(
                        "[Mal: {} | Trygg ctx: {}]",
                        info.chat_template_name, info.effective_context_limit
                    ))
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

            if let Some(ref budget) = self.current_summary_budget {
                ui.separator();
                let b_color = if budget.summary_needed_now {
                    egui::Color32::from_rgb(255, 195, 75)
                } else {
                    egui::Color32::from_rgb(145, 205, 240)
                };
                ui.label(
                    egui::RichText::new(format!("📊 {}", budget.compact_badge()))
                        .color(b_color)
                        .small()
                        .strong(),
                )
                .on_hover_text(budget.detailed_tooltip());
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
                    "Aktiverer Gemma 4 / Qwen 3 / DeepSeek intern resonnering (med innebygd krasjsikker resonneringsgrense). Skru av for maksimal hastighet.",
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
                    .width(175.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.ocr_mode,
                            crate::ocr::OcrMode::AutoHybrid,
                            "Auto (Hybrid)",
                        );
                        ui.selectable_value(
                            &mut self.ocr_mode,
                            crate::ocr::OcrMode::MathFormula,
                            "Matte & Symboler (∑ ∫ √)",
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
                    .button(egui::RichText::new("🗑️ Tøm tråd").color(egui::Color32::WHITE))
                    .on_hover_text("Tømmer meldingene i aktiv chattråd og nullstiller KV-cache (andre lagrede tråder beholdes).")
                    .clicked()
                {
                    if self.is_generating {
                        self.cancel_generation();
                    }
                    self.summary_cancel_flag.store(true, Ordering::SeqCst);
                    self.is_refining_summary = false;
                    self.chat_messages.clear();
                    self.active_thread_interrupted = false;
                    self.active_thread_summary = None;
                    self.last_gen_stats = None;
                    if let (Some(ref db), Some(tid)) = (&self.chat_db, self.active_thread_id) {
                        let _ = db.clear_thread_messages(tid);
                    }
                    let _ = self.recalculate_and_save_summary_budget(false, None, None);
                    self.refresh_threads_list();
                    if let Ok(mut guard) = self.loaded_llm.try_lock() {
                        if let Some(ref mut llm) = *guard {
                            llm.reset_conversation_cache();
                        }
                    }
                    self.status_msg = "Aktiv chattråd og KV-cache er tømt.".to_string();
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
        let resume_banner_extra = if self.active_thread_interrupted && !self.is_generating {
            46.0
        } else {
            0.0
        };
        let mut right_reserve = if self.is_generating { 155.0 } else { 90.0 };
        if self.enable_ocr_paste {
            right_reserve += 165.0;
        }
        let prompt_est_w = (ui.available_width() - right_reserve).max(160.0);
        let max_prompt_h = (ui.available_height() * 0.28).clamp(96.0, 168.0);
        let prompt_box_height =
            compute_prompt_box_height(&self.current_prompt, prompt_est_w, max_prompt_h);
        let chat_height = (ui.available_height()
            - prompt_box_height
            - attached_extra
            - resume_banner_extra
            - 28.0)
            .max(140.0);

        let mut pending_render_action: Option<ChatRenderAction> = None;

        egui::ScrollArea::vertical()
            .id_source(("chat_scroll", self.active_thread_id.unwrap_or(0)))
            .max_height(chat_height)
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                let total = self.chat_messages.len();
                let chat_outer_w = ui.available_width().max(260.0);
                if total == 0 {
                    ui.add_space(18.0);
                    ui.colored_label(
                        egui::Color32::from_gray(165),
                        "Start samtalen nedenfor. Alle meldinger lagres automatisk i denne chattråden i lokal database.",
                    );
                }
                for (idx, stored) in self.chat_messages.iter().enumerate() {
                    let sender = stored.sender.as_str();
                    let msg = stored.content.as_str();
                    let is_summary = stored.status == MessageStatus::Summary;
                    let is_interrupted_msg = stored.status == MessageStatus::Interrupted;
                    let is_last = idx == total.saturating_sub(1);
                    let finished_non_empty = !msg.is_empty() && !(is_last && self.is_generating);
                    let card_fill = if is_summary {
                        egui::Color32::from_rgb(24, 34, 44)
                    } else if sender == "Du" {
                        egui::Color32::from_rgb(28, 33, 42)
                    } else if sender == "System" {
                        egui::Color32::from_rgb(33, 31, 26)
                    } else {
                        egui::Color32::from_rgb(24, 26, 31)
                    };
                    let card_stroke = if is_summary {
                        egui::Stroke::new(1.2_f32, egui::Color32::from_rgb(76, 138, 178))
                    } else if is_interrupted_msg {
                        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(168, 124, 52))
                    } else if sender == "Du" {
                        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(52, 64, 84))
                    } else if sender == "System" {
                        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(76, 66, 44))
                    } else {
                        egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(46, 50, 60))
                    };

                    let msg_salt = if stored.id > 0 {
                        stored.id as usize
                    } else {
                        idx.wrapping_add(1_000_000)
                    };
                    let copy_raw_id = ui.make_persistent_id(("msg_copy_raw", msg_salt));
                    let copy_plain_id = ui.make_persistent_id(("msg_copy_plain", msg_salt));
                    let copied_raw =
                        crate::math_render::was_recently_copied(ui.ctx(), copy_raw_id);
                    let copied_plain =
                        crate::math_render::was_recently_copied(ui.ctx(), copy_plain_id);
                    let msg_has_math = finished_non_empty
                        && sender != "System"
                        && crate::math_render::has_latex_math(msg);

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
                                if is_summary {
                                    ui.colored_label(
                                        egui::Color32::from_rgb(110, 215, 255),
                                        "📋 Oppsummering (ved avbrudd)",
                                    );
                                    if is_last && self.is_refining_summary {
                                        ui.spinner();
                                        ui.colored_label(
                                            egui::Color32::from_rgb(170, 210, 240),
                                            egui::RichText::new("Raffinerer med modell...").small(),
                                        );
                                    }
                                } else if sender == "Du" {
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
                                    } else if is_interrupted_msg {
                                        format!("🤖 {} (⏸ Avbrutt)", sender)
                                    } else {
                                        format!("🤖 {}", sender)
                                    };
                                    ui.colored_label(
                                        if is_interrupted_msg {
                                            egui::Color32::from_rgb(255, 195, 85)
                                        } else {
                                            egui::Color32::from_rgb(100, 245, 155)
                                        },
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
                                                    msg.to_string(),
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
                                if let Some(act) = crate::math_render::render_chat_message(
                                    ui,
                                    msg,
                                    use_math,
                                    stream_suf,
                                    msg_salt,
                                ) {
                                    pending_render_action = Some(act);
                                }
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
                                                    msg.to_string(),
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

        if let Some(ChatRenderAction::RunPython { code }) = pending_render_action {
            self.open_python_runner_popup(code);
        }

        // Tydelig gjenopptakelseslinje når denne tråden ble avbrutt (fungerer også etter omstart!)
        if self.active_thread_interrupted && !self.is_generating {
            let mut trigger_resume = false;
            let mut dismiss_banner = false;
            egui::Frame::none()
                .fill(egui::Color32::from_rgb(38, 33, 22))
                .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(175, 130, 52)))
                .rounding(egui::Rounding::same(6.0))
                .inner_margin(egui::Margin::symmetric(10.0, 6.0))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.colored_label(
                            egui::Color32::from_rgb(255, 205, 95),
                            "⏸ Svaret ble avbrutt – oppsummering er lagret i lokal database.",
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .small_button("✕ Skjul")
                                .on_hover_text("Skjul avbruddsvarsel for denne tråden")
                                .clicked()
                            {
                                dismiss_banner = true;
                            }
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new("▶ Fortsett der du slapp")
                                            .color(egui::Color32::from_rgb(20, 28, 22))
                                            .strong(),
                                    )
                                    .fill(egui::Color32::from_rgb(95, 225, 145))
                                    .rounding(egui::Rounding::same(5.0)),
                                )
                                .on_hover_text("Fortsett svaret direkte der det ble avbrutt ved hjelp av lagret oppsummering")
                                .clicked()
                            {
                                trigger_resume = true;
                            }
                        });
                    });
                });
            ui.add_space(4.0);
            if trigger_resume {
                self.resume_interrupted_thread();
            } else if dismiss_banner {
                self.active_thread_interrupted = false;
                let _ = self.recalculate_and_save_summary_budget(false, None, None);
                self.refresh_threads_list();
            }
        }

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
            let prompt_w = (ui.available_width() - right_reserve).max(160.0);

            let prompt_hint = if self.is_generating {
                format!("{} Genererer... Vent litt eller trykk [⏹ Avbryt] / Esc", hourglass)
            } else {
                "Skriv melding... (Enter sender, Shift+Enter for ny linje, Ctrl+V eller dra bilde hit)".to_string()
            };

            let response = render_scrollable_multiline_prompt(
                ui,
                &mut self.current_prompt,
                prompt_w,
                prompt_box_height,
                "chat_prompt_scroll",
                "chat_prompt_input",
                prompt_hint,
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

/// Beregner dynamisk høyde for prompt-feltet basert på både eksplisitte linjeskift og linjebryting,
/// begrenset til `max_height` slik at vertikal scroll overtar ved lange tekster.
pub(crate) fn compute_prompt_box_height(text: &str, box_width: f32, max_height: f32) -> f32 {
    const MIN_HEIGHT: f32 = 38.0;
    const LINE_HEIGHT: f32 = 18.0;
    const VERTICAL_PAD: f32 = 14.0;

    let clamped_max = max_height.max(MIN_HEIGHT);
    if text.is_empty() {
        return MIN_HEIGHT;
    }

    let chars_per_line = ((box_width - 28.0) / 7.2).max(16.0);
    let mut visual_lines: usize = 0;
    for line in text.split('\n') {
        let len = line.chars().count();
        if len == 0 {
            visual_lines += 1;
        } else {
            visual_lines += ((len as f32) / chars_per_line).ceil().max(1.0) as usize;
        }
    }

    let desired = VERTICAL_PAD + (visual_lines.max(1) as f32) * LINE_HEIGHT;
    desired.clamp(MIN_HEIGHT, clamped_max)
}

/// Rendrer et flerlinjes tekstfelt med fast ramme og vertikal scrollbar når innholdet
/// overstiger bokshøyden (uten at scrollbaren dekker teksten).
fn render_scrollable_multiline_prompt(
    ui: &mut egui::Ui,
    text: &mut String,
    width: f32,
    height: f32,
    scroll_id: &str,
    edit_id: &str,
    hint_text: impl Into<egui::WidgetText>,
) -> egui::Response {
    let prompt_edit_id = ui.make_persistent_id(edit_id);
    let is_focused = ui.memory(|m| m.has_focus(prompt_edit_id));
    let frame_stroke = if is_focused {
        ui.visuals().selection.stroke
    } else {
        ui.visuals().widgets.inactive.bg_stroke
    };

    ui.allocate_ui_with_layout(
        egui::vec2(width, height),
        egui::Layout::top_down(egui::Align::Min),
        |ui| {
            let inner_margin = egui::Margin::symmetric(6.0, 4.0);
            let inner_w = (width - inner_margin.left - inner_margin.right).max(120.0);
            let inner_h = (height - inner_margin.top - inner_margin.bottom).max(24.0);

            egui::Frame::none()
                .fill(ui.visuals().extreme_bg_color)
                .stroke(frame_stroke)
                .rounding(ui.visuals().widgets.inactive.rounding)
                .inner_margin(inner_margin)
                .show(ui, |ui| {
                    let mut scroll_style = egui::style::ScrollStyle::solid();
                    scroll_style.bar_width = 7.0;
                    scroll_style.handle_min_length = 18.0;
                    scroll_style.dormant_background_opacity = 0.25;
                    scroll_style.dormant_handle_opacity = 0.55;
                    scroll_style.active_handle_opacity = 0.85;
                    scroll_style.interact_handle_opacity = 1.0;
                    ui.spacing_mut().scroll = scroll_style;

                    ui.set_width(inner_w);
                    ui.set_height(inner_h);

                    egui::ScrollArea::vertical()
                        .id_source(scroll_id)
                        .max_width(inner_w)
                        .max_height(inner_h)
                        .min_scrolled_height(inner_h)
                        .auto_shrink([false, false])
                        .scroll_bar_visibility(
                            egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded,
                        )
                        .show(ui, |ui| {
                            ui.add(
                                egui::TextEdit::multiline(text)
                                    .id(prompt_edit_id)
                                    .frame(false)
                                    .desired_width(f32::INFINITY)
                                    .desired_rows(1)
                                    .min_size(egui::vec2(0.0, inner_h))
                                    .text_color(egui::Color32::WHITE)
                                    .hint_text(hint_text),
                            )
                        })
                        .inner
                })
                .inner
        },
    )
    .inner
}
