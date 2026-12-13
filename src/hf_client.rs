use anyhow::{anyhow, Result};
use reqwest::{Client, StatusCode};
use serde::Deserialize;
use std::time::Duration;
use tokio::time::sleep;

#[derive(Debug, Clone, Deserialize, Default)]
pub struct HfGgufMeta {
    pub total: Option<u64>,
    pub architecture: Option<String>,
    pub context_length: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct HfModel {
    pub id: String,
    pub downloads: Option<u64>,
    pub likes: Option<u64>,
    pub tags: Option<Vec<String>>,
    pub pipeline_tag: Option<String>,
    #[serde(default)]
    pub gguf: Option<HfGgufMeta>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelSibling {
    pub rfilename: String,
    #[serde(default)]
    pub size: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct GgufFileEntry {
    pub rfilename: String,
    pub size_bytes: Option<u64>,
}

impl GgufFileEntry {
    pub fn display_label(&self) -> String {
        if let Some(sz) = self.size_bytes {
            let gb = sz as f64 / (1024.0 * 1024.0 * 1024.0);
            if gb >= 1.0 {
                format!("{} ({:.2} GB)", self.rfilename, gb)
            } else {
                format!("{} ({:.0} MB)", self.rfilename, sz as f64 / (1024.0 * 1024.0))
            }
        } else {
            self.rfilename.clone()
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ModelDetail {
    #[allow(dead_code)]
    pub id: String,
    pub siblings: Option<Vec<ModelSibling>>,
}

pub struct HfPoliteClient {
    client: Client,
    base_url: String,
    delay_between_requests: Duration,
    auth_token: Option<String>,
}

fn gguf_quant_priority(fname: &str) -> u32 {
    let u = fname.to_uppercase();
    if u.contains("UD-Q4_K_M") {
        0
    } else if u.contains("Q4_K_M") {
        1
    } else if u.contains("Q4_0") {
        2
    } else if u.contains("UD-Q4_K_XL") || u.contains("Q4_K_S") {
        3
    } else if u.contains("IQ4_XS") || u.contains("IQ4_NL") {
        4
    } else if u.contains("Q5_K_M") || u.contains("UD-Q5_K_M") {
        5
    } else if u.contains("Q6_K") {
        6
    } else if u.contains("MXFP4") {
        7
    } else if u.contains("Q8_0") {
        8
    } else if u.contains("Q3_K_M") {
        9
    } else if u.contains("BF16") || u.contains("F16") {
        20
    } else {
        12
    }
}

fn is_standalone_model_gguf(rfilename: &str) -> bool {
    let lower = rfilename.to_lowercase();
    if !lower.ends_with(".gguf") {
        return false;
    }
    let fname = lower.rsplit('/').next().unwrap_or(&lower);
    // Ekskluder vision/audio-projektorer, MTP-utkastmodeller, imatrix og ufullstendige splittfiler (> del 1)
    if fname.starts_with("mmproj")
        || fname.contains("mmproj")
        || fname.starts_with("mtp-")
        || lower.starts_with("mtp/")
        || lower.contains("/mtp/")
        || fname.contains("imatrix")
    {
        return false;
    }
    // Filtrer bort delte fler-fils GGUF-er (`-00001-of-00002`) ettersom enkeltfils-GGUF foretrekkes
    if fname.contains("-0000") && fname.contains("-of-000") {
        return false;
    }
    true
}

impl HfPoliteClient {
    pub fn new() -> Self {
        let env_token = std::env::var("HF_TOKEN")
            .ok()
            .or_else(|| std::env::var("HUGGING_FACE_HUB_TOKEN").ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self::with_token(env_token)
    }

    pub fn with_token(auth_token: Option<String>) -> Self {
        let client = Client::builder()
            .user_agent("RustHfLocalExplorer/2.0 (+Gemma4-ready; polite-bot)")
            .timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_else(|_| Client::new());

        Self {
            client,
            base_url: "https://huggingface.co/api".to_string(),
            delay_between_requests: Duration::from_millis(350),
            auth_token: auth_token.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
        }
    }

    async fn fetch_query_with_backoff(&self, url: &str, params: &[(&str, &str)]) -> Result<String> {
        let mut retries = 3;
        let mut backoff = Duration::from_secs(2);

        loop {
            sleep(self.delay_between_requests).await;

            let mut req = self.client.get(url).query(params);
            if let Some(ref tok) = self.auth_token {
                req = req.bearer_auth(tok);
            }
            let response = req.send().await?;
            let status = response.status();

            if status == StatusCode::TOO_MANY_REQUESTS {
                if retries == 0 {
                    return Err(anyhow!(
                        "Rate limit overskredet (HTTP 429) etter gjentatte forsøk"
                    ));
                }
                eprintln!(
                    "[Rate Limit] Hugging Face ba oss vente. Venter i {:?}...",
                    backoff
                );
                sleep(backoff).await;
                backoff *= 2;
                retries -= 1;
                continue;
            }

            if !status.is_success() {
                return Err(anyhow!("Feil fra Hugging Face API: {}", status));
            }

            return Ok(response.text().await?);
        }
    }

    /// Returnerer et oppdatert utvalg av nyeste verifiserte åpne GGUF-modeller,
    /// med full **Google Gemma 4**-familie (E2B, E4B, 12B, 26B-A4B MoE, 31B),
    /// Gemma 3, Qwen 3 / 3.5, DeepSeek-R1, Llama 3.2/3.1, Phi-4, Mistral og SmolLM2.
    pub fn curated_models() -> Vec<HfModel> {
        vec![
            // === NYESTE GOOGLE GEMMA 4 (Apache 2.0, 128K-256K kontekst, native thinking) ===
            HfModel {
                id: "unsloth/gemma-4-E2B-it-GGUF".to_string(),
                downloads: Some(1_120_000),
                likes: Some(384),
                tags: Some(vec![
                    "gguf".to_string(),
                    "gemma4".to_string(),
                    "edge".to_string(),
                    "thinking".to_string(),
                ]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: Some(HfGgufMeta {
                    total: Some(4_647_450_147),
                    architecture: Some("gemma4".to_string()),
                    context_length: Some(131_072),
                }),
            },
            HfModel {
                id: "unsloth/gemma-4-E4B-it-GGUF".to_string(),
                downloads: Some(932_000),
                likes: Some(719),
                tags: Some(vec![
                    "gguf".to_string(),
                    "gemma4".to_string(),
                    "edge".to_string(),
                    "thinking".to_string(),
                ]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: Some(HfGgufMeta {
                    total: Some(7_518_069_290),
                    architecture: Some("gemma4".to_string()),
                    context_length: Some(131_072),
                }),
            },
            HfModel {
                id: "google/gemma-4-E4B-it-qat-q4_0-gguf".to_string(),
                downloads: Some(873_000),
                likes: Some(205),
                tags: Some(vec![
                    "gguf".to_string(),
                    "gemma4".to_string(),
                    "official-google".to_string(),
                    "qat".to_string(),
                ]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: Some(HfGgufMeta {
                    total: Some(7_463_013_674),
                    architecture: Some("gemma4".to_string()),
                    context_length: Some(131_072),
                }),
            },
            HfModel {
                id: "unsloth/gemma-4-12b-it-GGUF".to_string(),
                downloads: Some(2_187_000),
                likes: Some(1_008),
                tags: Some(vec![
                    "gguf".to_string(),
                    "gemma4".to_string(),
                    "thinking".to_string(),
                ]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: Some(HfGgufMeta {
                    total: Some(11_907_350_576),
                    architecture: Some("gemma4".to_string()),
                    context_length: Some(262_144),
                }),
            },
            HfModel {
                id: "google/gemma-4-12B-it-qat-q4_0-gguf".to_string(),
                downloads: Some(1_236_000),
                likes: Some(461),
                tags: Some(vec![
                    "gguf".to_string(),
                    "gemma4".to_string(),
                    "official-google".to_string(),
                    "qat".to_string(),
                ]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: Some(HfGgufMeta {
                    total: Some(11_907_350_576),
                    architecture: Some("gemma4".to_string()),
                    context_length: Some(262_144),
                }),
            },
            HfModel {
                id: "unsloth/gemma-4-26B-A4B-it-GGUF".to_string(),
                downloads: Some(5_944_000),
                likes: Some(1_402),
                tags: Some(vec![
                    "gguf".to_string(),
                    "gemma4".to_string(),
                    "moe".to_string(),
                    "thinking".to_string(),
                ]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: Some(HfGgufMeta {
                    total: Some(25_233_142_046),
                    architecture: Some("gemma4".to_string()),
                    context_length: Some(262_144),
                }),
            },
            HfModel {
                id: "unsloth/gemma-4-31B-it-GGUF".to_string(),
                downloads: Some(758_000),
                likes: Some(704),
                tags: Some(vec![
                    "gguf".to_string(),
                    "gemma4".to_string(),
                    "frontier".to_string(),
                    "thinking".to_string(),
                ]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: Some(HfGgufMeta {
                    total: Some(30_697_345_596),
                    architecture: Some("gemma4".to_string()),
                    context_length: Some(262_144),
                }),
            },
            HfModel {
                id: "ggml-org/gemma-4-E2B-it-GGUF".to_string(),
                downloads: Some(436_000),
                likes: Some(102),
                tags: Some(vec![
                    "gguf".to_string(),
                    "gemma4".to_string(),
                    "ggml-org".to_string(),
                ]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: Some(HfGgufMeta {
                    total: Some(4_647_450_147),
                    architecture: Some("gemma4".to_string()),
                    context_length: Some(131_072),
                }),
            },
            HfModel {
                id: "ggml-org/gemma-4-E4B-it-GGUF".to_string(),
                downloads: Some(416_000),
                likes: Some(98),
                tags: Some(vec![
                    "gguf".to_string(),
                    "gemma4".to_string(),
                    "ggml-org".to_string(),
                ]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: Some(HfGgufMeta {
                    total: Some(7_518_069_290),
                    architecture: Some("gemma4".to_string()),
                    context_length: Some(131_072),
                }),
            },

            // === MODERNE GEMMA 3 & QWEN 3 / 3.5 ===
            HfModel {
                id: "ggml-org/gemma-3-4b-it-GGUF".to_string(),
                downloads: Some(185_000),
                likes: Some(160),
                tags: Some(vec!["gguf".to_string(), "gemma3".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "unsloth/gemma-3-12b-it-GGUF".to_string(),
                downloads: Some(130_000),
                likes: Some(140),
                tags: Some(vec!["gguf".to_string(), "gemma3".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "unsloth/Qwen3.5-4B-GGUF".to_string(),
                downloads: Some(1_725_000),
                likes: Some(690),
                tags: Some(vec!["gguf".to_string(), "qwen35".to_string(), "thinking".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "Qwen/Qwen3-8B-GGUF".to_string(),
                downloads: Some(946_000),
                likes: Some(580),
                tags: Some(vec!["gguf".to_string(), "qwen3".to_string(), "thinking".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "Qwen/Qwen3-14B-GGUF".to_string(),
                downloads: Some(426_000),
                likes: Some(410),
                tags: Some(vec!["gguf".to_string(), "qwen3".to_string(), "thinking".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },

            // === KOMPAKTE / RASKE (0.1B - 4B) ===
            HfModel {
                id: "unsloth/Phi-4-mini-instruct-GGUF".to_string(),
                downloads: Some(296_000),
                likes: Some(240),
                tags: Some(vec!["gguf".to_string(), "phi3".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "Qwen/Qwen2.5-1.5B-Instruct-GGUF".to_string(),
                downloads: Some(890_000),
                likes: Some(460),
                tags: Some(vec!["gguf".to_string(), "qwen2".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF".to_string(),
                downloads: Some(520_000),
                likes: Some(380),
                tags: Some(vec!["gguf".to_string(), "qwen2".to_string(), "coder".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF".to_string(),
                downloads: Some(1_250_000),
                likes: Some(890),
                tags: Some(vec!["gguf".to_string(), "deepseek".to_string(), "reasoning".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "bartowski/Llama-3.2-1B-Instruct-GGUF".to_string(),
                downloads: Some(680_000),
                likes: Some(340),
                tags: Some(vec!["gguf".to_string(), "llama".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "bartowski/Llama-3.2-3B-Instruct-GGUF".to_string(),
                downloads: Some(990_000),
                likes: Some(620),
                tags: Some(vec!["gguf".to_string(), "llama".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "Qwen/Qwen2.5-3B-Instruct-GGUF".to_string(),
                downloads: Some(580_000),
                likes: Some(330),
                tags: Some(vec!["gguf".to_string(), "qwen2".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF".to_string(),
                downloads: Some(290_000),
                likes: Some(180),
                tags: Some(vec!["gguf".to_string(), "smollm".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF".to_string(),
                downloads: Some(490_000),
                likes: Some(260),
                tags: Some(vec!["gguf".to_string(), "smollm".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },

            // === MIDDELS / STANDARD (7B - 9B) ===
            HfModel {
                id: "Qwen/Qwen2.5-7B-Instruct-GGUF".to_string(),
                downloads: Some(1_450_000),
                likes: Some(920),
                tags: Some(vec!["gguf".to_string(), "qwen2".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF".to_string(),
                downloads: Some(1_120_000),
                likes: Some(840),
                tags: Some(vec!["gguf".to_string(), "qwen2".to_string(), "coder".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF".to_string(),
                downloads: Some(2_100_000),
                likes: Some(1_450),
                tags: Some(vec!["gguf".to_string(), "deepseek".to_string(), "reasoning".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF".to_string(),
                downloads: Some(1_870_000),
                likes: Some(1_210),
                tags: Some(vec!["gguf".to_string(), "deepseek".to_string(), "reasoning".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF".to_string(),
                downloads: Some(2_650_000),
                likes: Some(1_820),
                tags: Some(vec!["gguf".to_string(), "llama".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "bartowski/Mistral-7B-Instruct-v0.3-GGUF".to_string(),
                downloads: Some(890_000),
                likes: Some(510),
                tags: Some(vec!["gguf".to_string(), "mistral".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "bartowski/gemma-2-9b-it-GGUF".to_string(),
                downloads: Some(960_000),
                likes: Some(680),
                tags: Some(vec!["gguf".to_string(), "gemma2".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "bartowski/phi-4-GGUF".to_string(),
                downloads: Some(780_000),
                likes: Some(530),
                tags: Some(vec!["gguf".to_string(), "phi4".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },

            // === STORE & KAPASITETSRIKE (14B - 70B) ===
            HfModel {
                id: "Qwen/Qwen2.5-14B-Instruct-GGUF".to_string(),
                downloads: Some(890_000),
                likes: Some(720),
                tags: Some(vec!["gguf".to_string(), "qwen2".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF".to_string(),
                downloads: Some(760_000),
                likes: Some(640),
                tags: Some(vec!["gguf".to_string(), "qwen2".to_string(), "coder".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF".to_string(),
                downloads: Some(1_420_000),
                likes: Some(1_050),
                tags: Some(vec!["gguf".to_string(), "deepseek".to_string(), "reasoning".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "Qwen/Qwen2.5-32B-Instruct-GGUF".to_string(),
                downloads: Some(1_150_000),
                likes: Some(980),
                tags: Some(vec!["gguf".to_string(), "qwen2".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF".to_string(),
                downloads: Some(1_750_000),
                likes: Some(1_320),
                tags: Some(vec!["gguf".to_string(), "deepseek".to_string(), "reasoning".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
            HfModel {
                id: "bartowski/Meta-Llama-3.1-70B-Instruct-GGUF".to_string(),
                downloads: Some(840_000),
                likes: Some(760),
                tags: Some(vec!["gguf".to_string(), "llama".to_string()]),
                pipeline_tag: Some("text-generation".to_string()),
                gguf: None,
            },
        ]
    }

    pub async fn list_open_gguf_models(&self, limit: usize) -> Result<Vec<HfModel>> {
        let mut curated = Self::curated_models();

        // Hent både topp GGUF-modeller generelt (inkl. any-to-any/image-text-to-text som Gemma 4!)
        let url = format!("{}/models", self.base_url);
        let limit_str = limit.max(100).to_string();
        let params = [
            ("filter", "gguf"),
            ("sort", "downloads"),
            ("direction", "-1"),
            ("limit", &limit_str),
        ];

        if let Ok(body) = self.fetch_query_with_backoff(&url, &params).await {
            if let Ok(api_models) = serde_json::from_str::<Vec<HfModel>>(&body) {
                for m in api_models {
                    if !curated.iter().any(|c| c.id == m.id) {
                        curated.push(m);
                    }
                }
            }
        }

        Ok(curated)
    }

    pub async fn search_open_gguf_models(&self, query: &str, limit: usize) -> Result<Vec<HfModel>> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return self.list_open_gguf_models(limit).await;
        }

        let q_lower = trimmed.to_lowercase();
        let mut results: Vec<HfModel> = Self::curated_models()
            .into_iter()
            .filter(|m| {
                m.id.to_lowercase().contains(&q_lower)
                    || m.tags
                        .as_ref()
                        .map(|ts| ts.iter().any(|t| t.to_lowercase().contains(&q_lower)))
                        .unwrap_or(false)
            })
            .collect();

        // Merk: Utelater pipeline_tag=text-generation slik at multimodal Gemma 4 (any-to-any / image-text-to-text)
        // alltid dukker opp i live Hugging Face Hub-søk!
        let url = format!("{}/models", self.base_url);
        let limit_str = limit.to_string();
        let params = [
            ("filter", "gguf"),
            ("search", trimmed),
            ("sort", "downloads"),
            ("direction", "-1"),
            ("limit", &limit_str),
        ];

        if let Ok(body) = self.fetch_query_with_backoff(&url, &params).await {
            if let Ok(api_models) = serde_json::from_str::<Vec<HfModel>>(&body) {
                for m in api_models {
                    if !results.iter().any(|r| r.id == m.id) {
                        results.push(m);
                    }
                }
            }
        }

        Ok(results)
    }

    /// Henter filtrert og prioritert liste over nedlastbare GGUF-filer med eksakt filstørrelse i bytes.
    pub async fn get_model_files_detailed(&self, model_id: &str) -> Result<Vec<GgufFileEntry>> {
        let url = format!("{}/models/{}", self.base_url, model_id);
        let body = self
            .fetch_query_with_backoff(&url, &[("blobs", "true")])
            .await?;
        let detail: ModelDetail = serde_json::from_str(&body)?;

        let mut entries: Vec<GgufFileEntry> = detail
            .siblings
            .unwrap_or_default()
            .into_iter()
            .filter(|s| is_standalone_model_gguf(&s.rfilename))
            .map(|s| GgufFileEntry {
                rfilename: s.rfilename,
                size_bytes: s.size,
            })
            .collect();

        entries.sort_by(|a, b| {
            gguf_quant_priority(&a.rfilename)
                .cmp(&gguf_quant_priority(&b.rfilename))
                .then_with(|| a.rfilename.cmp(&b.rfilename))
        });

        Ok(entries)
    }

    pub async fn get_model_files(&self, model_id: &str) -> Result<Vec<String>> {
        let detailed = self.get_model_files_detailed(model_id).await?;
        Ok(detailed.into_iter().map(|e| e.rfilename).collect())
    }
}
