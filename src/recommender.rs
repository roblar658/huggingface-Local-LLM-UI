use crate::hardware::HardwareSpec;
use crate::hf_client::HfModel;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FitLevel {
    FullGpuOffload,
    PartialGpuRam,
    TooLarge,
}

#[derive(Debug, Clone)]
pub struct ModelAssessment {
    #[allow(dead_code)]
    pub model_id: String,
    pub est_param_size: String,
    pub req_memory_gb: f64,
    pub fit_level: FitLevel,
}

/// Finner parameter-størrelse inkludert moderne Gemma 4 Edge (`E2B`, `E4B`),
/// MoE (`26B-A4B`), dense (`12B`, `31B`, `14B`, `70B`, osv.) og faktiske HF GGUF-metadata!
pub fn assess_model(model: &HfModel, hardware: &HardwareSpec) -> ModelAssessment {
    let id_lower = model.id.to_lowercase();
    let tokens: Vec<&str> = id_lower
        .split(|c: char| !c.is_alphanumeric() && c != '.')
        .filter(|s| !s.is_empty())
        .collect();

    let mut found: Option<(String, f64)> = None;

    // 1. Spesialgjenkjenning for Google Gemma 4 Edge & MoE-modeller
    if id_lower.contains("e2b") {
        // Gemma 4 E2B: ~2.3B aktive transformer-vekter + ~2.3B PLE (PLE ligger i host-mmap!)
        // Q4_K_M total fil ~3.1 GB, aktivt VRAM-behov ~2.4 GB
        found = Some(("E2B (PLE, ~3.1 GB)".to_string(), 2.8));
    } else if id_lower.contains("e4b") {
        // Gemma 4 E4B: ~4.5B aktive transformer-vekter + ~3.0B PLE (PLE ligger i host-mmap!)
        // Q4_K_M total fil ~5.0 GB, aktivt VRAM-behov ~4.2 GB -> passer 100% på 8 GB GPU!
        found = Some(("E4B (PLE, ~5.0 GB)".to_string(), 4.5));
    } else if id_lower.contains("26b") && id_lower.contains("a4b") {
        // Gemma 4 26B-A4B MoE: ~16.5 GB Q4_K_M (4B aktive per token, smart hybrid GPU+CPU!)
        found = Some(("26B-A4B MoE (4B aktiv)".to_string(), 16.5));
    } else if let Some(ref meta) = model.gguf {
        if let Some(total_params) = meta.total {
            if total_params > 100_000_000 {
                let b = (total_params as f64) / 1_000_000_000.0;
                let req_gb = (b * 0.64).max(0.8);
                let label = if b >= 10.0 {
                    format!("{:.0}B", b)
                } else {
                    format!("{:.1}B", b)
                };
                found = Some((label, req_gb));
            }
        }
    }

    if found.is_none() {
        for t in &tokens {
            // Hopp over aktiv-parameter-suffikser som "a4b", "a3b"
            if t.starts_with('a') && t.ends_with('b') {
                continue;
            }
            if let Some(num_str) = t.strip_suffix('b') {
                if let Ok(params) = num_str.parse::<f64>() {
                    let req_gb = (params * 0.68).max(1.0);
                    let label = if params >= 100.0 {
                        "100B+".to_string()
                    } else if params >= 65.0 {
                        "70B".to_string()
                    } else if params >= 30.0 {
                        format!("{:.0}B", params)
                    } else if params >= 20.0 {
                        format!("{:.0}B", params)
                    } else if params >= 11.5 {
                        format!("{:.0}B", params)
                    } else if params >= 8.5 {
                        "9B".to_string()
                    } else if params >= 6.5 {
                        "7B/8B".to_string()
                    } else if params >= 3.5 {
                        "4B".to_string()
                    } else if params >= 2.5 {
                        "3B".to_string()
                    } else if params >= 1.8 {
                        "2B".to_string()
                    } else if params >= 0.8 {
                        "1B/1.5B".to_string()
                    } else {
                        "<1B".to_string()
                    };
                    found = Some((label, req_gb));
                    break;
                }
            } else if let Some(num_str) = t.strip_suffix('m') {
                if let Ok(params_m) = num_str.parse::<f64>() {
                    let req_gb: f64 = (params_m * 0.001 * 0.72).max(0.45);
                    found = Some(("<1B".to_string(), req_gb));
                    break;
                }
            }
        }
    }

    let (param_str, req_gb) = found.unwrap_or_else(|| ("7B (antatt)".to_string(), 5.0));

    // Matcher gpu.rs trygg VRAM-margin (~1.15 GB reservert for Windows DWM og skjerm)
    let safe_vram = (hardware.dedicated_vram_gb - 1.15).max(0.0);
    let effective_ram = hardware.available_ram_gb.max(hardware.total_ram_gb * 0.72);
    let safe_ram = (effective_ram - 2.0).max(0.0);
    let combined_safe = safe_vram + safe_ram;

    let fit_level = if safe_vram >= req_gb + 0.25 {
        FitLevel::FullGpuOffload
    } else if combined_safe >= req_gb + 0.5 {
        FitLevel::PartialGpuRam
    } else {
        FitLevel::TooLarge
    };

    ModelAssessment {
        model_id: model.id.clone(),
        est_param_size: param_str,
        req_memory_gb: req_gb,
        fit_level,
    }
}
