mod chat_db;
mod chat_template;
mod downloader;
mod gemma4;
mod gpu;
mod hardware;
mod hf_client;
mod inference;
mod math_render;
mod ocr;
mod py_runner;
mod recommender;
mod ui;
#[cfg(test)]
mod tests;

use anyhow::Result;
use chat_template::ChatMessage;
use hardware::HardwareSpec;
use hf_client::HfPoliteClient;
use recommender::{assess_model, FitLevel};
use std::io::{self, Write};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("Hugging Face Local Assistant v{}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "Hugging Face Local Assistant v{} (Google Gemma 4 & Hybrid CUDA/AVX2)\n\
             Bruk:\n\
               hf_local_assistant.exe          Start grafisk brukergrensesnitt (GUI)\n\
               hf_local_assistant.exe --cli    Start interaktiv kommandolinje (CLI)\n\
               hf_local_assistant.exe --version Vis versjonsnummer\n\
               hf_local_assistant.exe --help    Vis denne hjelpeteksten",
            env!("CARGO_PKG_VERSION")
        );
        return Ok(());
    }
    if args.iter().any(|a| a == "--cli") {
        run_cli()
    } else {
        run_gui()
    }
}

fn run_gui() -> Result<()> {
    let rt = tokio::runtime::Runtime::new()?;
    let handle = rt.handle().clone();

    let native_options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1160.0, 800.0])
            .with_min_inner_size([860.0, 620.0])
            .with_title("Hugging Face Local Assistant v2 – Gemma 4 & Hybrid CUDA/AVX2"),
        ..Default::default()
    };

    eframe::run_native(
        "Hugging Face Local Assistant",
        native_options,
        Box::new(move |cc| Ok(Box::new(ui::HfAssistantApp::new(cc, handle)))),
    )
    .map_err(|e| anyhow::anyhow!("Feil ved oppstart av GUI: {}", e))
}

fn run_cli() -> Result<()> {
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async {
        println!("=================================================================");
        println!("  Hugging Face Local Assistant v2 (Windows / Rust CLI – Gemma 4) ");
        println!("=================================================================\n");

        println!("Analyserer lokal PC...");
        let hw = HardwareSpec::detect()?;
        println!("  CPU:           {} ({} kjerner)", hw.cpu_brand, hw.cpu_cores);
        println!(
            "  RAM:           Total: {:.1} GB (Tilgjengelig: {:.1} GB)",
            hw.total_ram_gb, hw.available_ram_gb
        );
        println!("  GPU:           {}", hw.gpu_name);
        println!("  Dedikert VRAM: {:.2} GB\n", hw.dedicated_vram_gb);

        println!("Henter åpne GGUF-modeller fra Hugging Face (inkl. Google Gemma 4)...");
        let client = HfPoliteClient::new();
        let models = client.list_open_gguf_models(50).await?;

        println!("\nAnbefalte modeller for din maskinvare:");
        println!(
            "{:<4} {:<42} {:<22} {:<24}",
            "Nr", "Modell ID", "Størrelse", "Kjøringsmodus"
        );
        println!("{}", "-".repeat(94));

        let mut assessments = Vec::new();
        for (i, m) in models.iter().enumerate() {
            let assessment = assess_model(m, &hw);
            let fit_desc = match assessment.fit_level {
                FitLevel::FullGpuOffload => "Rask (Full GPU VRAM)",
                FitLevel::PartialGpuRam => "Partiell (Delvis GPU + RAM)",
                FitLevel::TooLarge => "For stor for PC-en",
            };
            println!(
                "{:<4} {:<42} {:<22} {:<24}",
                i + 1,
                m.id,
                assessment.est_param_size,
                fit_desc
            );
            assessments.push((m, assessment));
        }

        print!("\nVelg modellnummer for å se filer og laste ned (eller 'q' for å avslutte): ");
        io::stdout().flush()?;
        let mut choice = String::new();
        io::stdin().read_line(&mut choice)?;
        let choice = choice.trim();

        if choice == "q" || choice.is_empty() {
            println!("Avslutter.");
            return Ok(());
        }

        let idx: usize = choice.parse::<usize>()?.saturating_sub(1);
        if idx >= assessments.len() {
            println!("Ugyldig modellnummer.");
            return Ok(());
        }
        let (selected_model, _) = &assessments[idx];

        println!("\nHenter filer for {}...", selected_model.id);
        let files = client.get_model_files(&selected_model.id).await?;

        let target_file = files
            .iter()
            .find(|f| f.to_lowercase().contains("q4_k_m"))
            .or_else(|| files.iter().find(|f| f.to_lowercase().contains("q4_0")))
            .or_else(|| files.first())
            .ok_or_else(|| anyhow::anyhow!("Ingen GGUF-filer funnet i dette depotet"))?;

        println!("Valgt GGUF-kvantiseringsfil: {}", target_file);

        let models_dir = downloader::get_default_models_dir();
        let downloaded_path =
            downloader::download_hf_file(&selected_model.id, target_file, &models_dir).await?;

        println!("Sikrer riktig modellspesifikk tokenizer (eller innebygd GGUF-tokenizer)...");
        let tokenizer_path =
            downloader::ensure_tokenizer_for_gguf_file(&downloaded_path, None).await;

        println!("\nKlargjør inferensmotor...");
        let mut llm = inference::LocalLlm::load_optional_tokenizer(
            &downloaded_path,
            tokenizer_path.as_deref(),
        )?;
        println!(
            "Klar! Modell: {} | Variant: {} | Chat-mal: {}",
            llm.model_name,
            llm.variant_info,
            llm.chat_style.display_name()
        );

        let mut history: Vec<ChatMessage> = Vec::new();
        loop {
            print!("\nSkriv inn prompt (eller 'exit' for å avslutte, 'reset' for å nullstille chat): ");
            io::stdout().flush()?;
            let mut prompt = String::new();
            io::stdin().read_line(&mut prompt)?;
            let prompt = prompt.trim();

            if prompt == "exit" {
                break;
            }
            if prompt == "reset" {
                history.clear();
                llm.reset_conversation_cache();
                println!("Samtalehistorikk og KV-cache er nullstilt.");
                continue;
            }
            if prompt.is_empty() {
                continue;
            }

            history.push(ChatMessage {
                role: "user".to_string(),
                content: prompt.to_string(),
            });

            let sys_prompt = "Du er en hjelpsom og konsis assistent. Svar direkte og presist på norsk.";

            println!("\nGenererer svar...");
            let ans = llm.generate_messages_with_callback_and_status(
                sys_prompt,
                true,
                &history,
                750,
                llm.default_temp.unwrap_or(0.7) as f64,
                llm.default_top_p.unwrap_or(0.92) as f64,
                None,
                |_| {},
                |tok| {
                    print!("{}", tok);
                    let _ = io::stdout().flush();
                    true
                },
            )?;
            println!("\n[{}]", llm.last_stats.format_badge());
            history.push(ChatMessage {
                role: "assistant".to_string(),
                content: ans,
            });
        }

        Ok(())
    })
}
