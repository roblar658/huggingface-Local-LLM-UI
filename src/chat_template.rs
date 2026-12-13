use crate::inference::{GgufModelFile, GgufValue};
use anyhow::{anyhow, Result};
use tokenizers::models::bpe::{Vocab, BPE};
use tokenizers::{AddedToken, Tokenizer};

/// Støttede chat-maler for moderne modeller (detekteres automatisk fra GGUF-metadata og tokenizer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateStyle {
    /// Google Gemma 4 (`<bos><|turn>system\n...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n` + `<|think|>` / `<|channel>thought`)
    Gemma4,
    /// Google Gemma 2 / Gemma 3 (`<bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n`)
    Gemma23,
    /// Meta Llama 3 / 3.1 / 3.2 / 3.3 (`<|begin_of_text|><|start_header_id|>...<|end_header_id|>\n\n...<|eot_id|>`)
    Llama3,
    /// Qwen 2.5 / Qwen 3 / Qwen 3.5 / SmolLM / Hermes (`<|im_start|>...<|im_end|>`)
    ChatML,
    /// Microsoft Phi-3 / Phi-4 (`<|system|>\n...<|end|>\n<|user|>\n...<|end|>\n<|assistant|>\n`)
    Phi3,
    /// Mistral Instruct (`<s>[INST] ... [/INST]`)
    Mistral,
    /// DeepSeek R1 native (`<｜begin▁of▁sentence｜>...<｜User｜>...<｜Assistant｜>`)
    DeepSeek,
}

impl ChatTemplateStyle {
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Gemma4 => "Gemma 4 (<|turn>)",
            Self::Gemma23 => "Gemma 2/3 (<start_of_turn>)",
            Self::Llama3 => "Llama 3 (<|start_header_id|>)",
            Self::ChatML => "ChatML (<|im_start|>)",
            Self::Phi3 => "Phi-3/4 (<|user|>)",
            Self::Mistral => "Mistral ([INST])",
            Self::DeepSeek => "DeepSeek (<｜User｜>)",
        }
    }

    #[allow(dead_code)]
    pub fn supports_native_thinking(self) -> bool {
        matches!(self, Self::Gemma4 | Self::ChatML | Self::DeepSeek)
    }

    /// Detekterer riktig chat-mal fra GGUF `general.architecture`, `tokenizer.chat_template`, `general.name` og tokenizer-tokens.
    pub fn detect(gguf: &GgufModelFile, tokenizer: &Tokenizer) -> Self {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_lowercase();
        let template = gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let name = gguf
            .metadata
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_lowercase();

        if arch == "gemma4" || template.contains("<|turn>") || tokenizer.token_to_id("<|turn>").is_some() {
            return Self::Gemma4;
        }
        if arch.starts_with("gemma") || template.contains("<start_of_turn>") {
            return Self::Gemma23;
        }
        if template.contains("<|start_header_id|>") || tokenizer.token_to_id("<|start_header_id|>").is_some() {
            return Self::Llama3;
        }
        if template.contains("<|im_start|>") || arch.starts_with("qwen") || tokenizer.token_to_id("<|im_start|>").is_some() {
            return Self::ChatML;
        }
        if template.contains("<|user|>") && template.contains("<|end|>") {
            return Self::Phi3;
        }
        if template.contains("<｜User｜>") || name.contains("deepseek-r1") && tokenizer.token_to_id("<｜User｜>").is_some() {
            return Self::DeepSeek;
        }
        if template.contains("[INST]") || name.contains("mistral") {
            return Self::Mistral;
        }
        if arch.starts_with("phi") {
            return Self::Phi3;
        }
        Self::ChatML
    }
}

/// Én melding i en samtale (brukes for ekte multi-turn formatering i chat-maler).
#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String, // "user" eller "assistant"
    pub content: String,
}

/// Formaterer system-prompt + meldingshistorikk i henhold til modellens ekte chat-mal.
pub fn format_conversation(
    style: ChatTemplateStyle,
    arch: &str,
    model_name: &str,
    system_prompt: &str,
    messages: &[ChatMessage],
    disable_thinking: bool,
) -> String {
    let sys = system_prompt.trim();
    let has_think_model = {
        let lower_name = model_name.to_lowercase();
        let lower_arch = arch.to_lowercase();
        lower_arch == "gemma4"
            || lower_arch == "qwen35"
            || lower_arch == "qwen3"
            || lower_name.contains("qwen3")
            || lower_name.contains("deepseek-r1")
            || lower_name.contains("thinking")
            || lower_name.contains("qwq")
            || lower_name.contains("ornith")
    };

    match style {
        ChatTemplateStyle::Gemma4 => {
            let mut s = String::with_capacity(512);
            s.push_str("<bos>");
            let enable_thinking = !disable_thinking;
            if enable_thinking || !sys.is_empty() {
                s.push_str("<|turn>system\n");
                if enable_thinking {
                    s.push_str("<|think|>\n");
                }
                if !sys.is_empty() {
                    s.push_str(sys);
                }
                s.push_str("<turn|>\n");
            }
            for msg in messages {
                let role = if msg.role == "assistant" || msg.role == "model" {
                    "model"
                } else {
                    "user"
                };
                s.push_str("<|turn>");
                s.push_str(role);
                s.push('\n');
                // Stripp eventuelle tidligere tenkeblokker fra historikk slik Google-malen krever
                let clean = if role == "model" {
                    strip_thinking_blocks(&msg.content)
                } else {
                    msg.content.trim().to_string()
                };
                s.push_str(&clean);
                s.push_str("<turn|>\n");
            }
            s.push_str("<|turn>model\n");
            if disable_thinking {
                // Forhåndsutfyll tom tenkekanal slik at Gemma 4 går direkte til svaret (0 bortkastede tokens)
                s.push_str("<|channel>thought\n<channel|>");
            } else {
                s.push_str("<|channel>thought\n");
            }
            s
        }
        ChatTemplateStyle::Gemma23 => {
            let mut s = String::with_capacity(512);
            s.push_str("<bos>");
            let mut sys_injected = false;
            for msg in messages {
                let role = if msg.role == "assistant" || msg.role == "model" {
                    "model"
                } else {
                    "user"
                };
                s.push_str("<start_of_turn>");
                s.push_str(role);
                s.push('\n');
                if role == "user" && !sys_injected && !sys.is_empty() {
                    s.push_str(sys);
                    s.push_str("\n\n");
                    sys_injected = true;
                }
                s.push_str(msg.content.trim());
                s.push_str("<end_of_turn>\n");
            }
            s.push_str("<start_of_turn>model\n");
            s
        }
        ChatTemplateStyle::Llama3 => {
            let mut s = String::with_capacity(512);
            s.push_str("<|begin_of_text|>");
            if !sys.is_empty() {
                s.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
                s.push_str(sys);
                s.push_str("<|eot_id|>");
            }
            for msg in messages {
                let role = if msg.role == "assistant" || msg.role == "model" {
                    "assistant"
                } else {
                    "user"
                };
                s.push_str("<|start_header_id|>");
                s.push_str(role);
                s.push_str("<|end_header_id|>\n\n");
                s.push_str(msg.content.trim());
                s.push_str("<|eot_id|>");
            }
            s.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            s
        }
        ChatTemplateStyle::ChatML => {
            let mut s = String::with_capacity(512);
            if !sys.is_empty() {
                s.push_str("<|im_start|>system\n");
                s.push_str(sys);
                s.push_str("<|im_end|>\n");
            }
            for msg in messages {
                let role = if msg.role == "assistant" || msg.role == "model" {
                    "assistant"
                } else {
                    "user"
                };
                s.push_str("<|im_start|>");
                s.push_str(role);
                s.push('\n');
                let clean = if role == "assistant" {
                    strip_thinking_blocks(&msg.content)
                } else {
                    msg.content.trim().to_string()
                };
                s.push_str(&clean);
                s.push_str("<|im_end|>\n");
            }
            s.push_str("<|im_start|>assistant\n");
            if disable_thinking && has_think_model {
                s.push_str("<think>\n\n</think>\n\n");
            }
            s
        }
        ChatTemplateStyle::Phi3 => {
            let mut s = String::with_capacity(512);
            if !sys.is_empty() {
                s.push_str("<|system|>\n");
                s.push_str(sys);
                s.push_str("<|end|>\n");
            }
            for msg in messages {
                let role = if msg.role == "assistant" || msg.role == "model" {
                    "assistant"
                } else {
                    "user"
                };
                s.push_str("<|");
                s.push_str(role);
                s.push_str("|>\n");
                s.push_str(msg.content.trim());
                s.push_str("<|end|>\n");
            }
            s.push_str("<|assistant|>\n");
            s
        }
        ChatTemplateStyle::Mistral => {
            let mut s = String::with_capacity(512);
            s.push_str("<s>");
            let mut sys_injected = false;
            for msg in messages {
                if msg.role == "assistant" || msg.role == "model" {
                    s.push_str(msg.content.trim());
                    s.push_str("</s>");
                } else {
                    s.push_str("[INST] ");
                    if !sys_injected && !sys.is_empty() {
                        s.push_str(sys);
                        s.push_str("\n\n");
                        sys_injected = true;
                    }
                    s.push_str(msg.content.trim());
                    s.push_str(" [/INST]");
                }
            }
            s
        }
        ChatTemplateStyle::DeepSeek => {
            let mut s = String::with_capacity(512);
            s.push_str("<｜begin▁of▁sentence｜>");
            if !sys.is_empty() {
                s.push_str(sys);
            }
            for msg in messages {
                if msg.role == "assistant" || msg.role == "model" {
                    s.push_str("<｜Assistant｜>");
                    s.push_str(&strip_thinking_blocks(&msg.content));
                    s.push_str("<｜end▁of▁sentence｜>");
                } else {
                    s.push_str("<｜User｜>");
                    s.push_str(msg.content.trim());
                }
            }
            s.push_str("<｜Assistant｜>");
            if disable_thinking {
                s.push_str("<think>\n\n</think>\n\n");
            }
            s
        }
    }
}

/// Formaterer et oppfølgingsspørsmål for auto-vurdering direkte i modellens egen chat-mal.
pub fn format_followup_turn(
    style: ChatTemplateStyle,
    arch: &str,
    model_name: &str,
    user_instruction: &str,
    disable_thinking: bool,
) -> String {
    let has_think_model = {
        let lower_name = model_name.to_lowercase();
        let lower_arch = arch.to_lowercase();
        lower_arch == "gemma4"
            || lower_arch == "qwen35"
            || lower_arch == "qwen3"
            || lower_name.contains("qwen3")
            || lower_name.contains("deepseek-r1")
            || lower_name.contains("ornith")
    };

    match style {
        ChatTemplateStyle::Gemma4 => {
            if disable_thinking {
                format!(
                    "<turn|>\n<|turn>user\n{}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
                    user_instruction
                )
            } else {
                format!(
                    "<turn|>\n<|turn>user\n{}<turn|>\n<|turn>model\n<|channel>thought\n",
                    user_instruction
                )
            }
        }
        ChatTemplateStyle::Gemma23 => {
            format!(
                "<end_of_turn>\n<start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n",
                user_instruction
            )
        }
        ChatTemplateStyle::Llama3 => {
            format!(
                "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                user_instruction
            )
        }
        ChatTemplateStyle::ChatML => {
            if disable_thinking && has_think_model {
                format!(
                    "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                    user_instruction
                )
            } else {
                format!(
                    "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                    user_instruction
                )
            }
        }
        ChatTemplateStyle::Phi3 => {
            format!("<|end|>\n<|user|>\n{}<|end|>\n<|assistant|>\n", user_instruction)
        }
        ChatTemplateStyle::Mistral => {
            format!("</s>[INST] {} [/INST]", user_instruction)
        }
        ChatTemplateStyle::DeepSeek => {
            if disable_thinking {
                format!(
                    "<｜end▁of▁sentence｜><｜User｜>{}<｜Assistant｜><think>\n\n</think>\n\n",
                    user_instruction
                )
            } else {
                format!(
                    "<｜end▁of▁sentence｜><｜User｜>{}<｜Assistant｜>",
                    user_instruction
                )
            }
        }
    }
}

/// Fjerner interne tenkeblokker (`<|channel>thought...<channel|>`, `<think>...</think>`, `💭 ... ---`)
/// slik at samtalehistorikk forblir ren og kompakt i neste tur.
pub fn strip_thinking_blocks(text: &str) -> String {
    let mut s = text.to_string();
    // Gemma 4 kanal-format
    while let Some(start) = s.find("<|channel>thought") {
        if let Some(end_rel) = s[start..].find("<channel|>") {
            let end = start + end_rel + "<channel|>".len();
            s.replace_range(start..end, "");
        } else {
            break;
        }
    }
    // Qwen / DeepSeek <think>...</think>
    while let Some(start) = s.find("<think>") {
        if let Some(end_rel) = s[start..].find("</think>") {
            let end = start + end_rel + "</think>".len();
            s.replace_range(start..end, "");
        } else {
            break;
        }
    }
    // UI-formatert tenkeblokk (💭 Tenker...\n...\n\n)
    if let Some(idx) = s.find("\n---\n") {
        if s.trim_start().starts_with("💭") {
            s = s[idx + "\n---\n".len()..].to_string();
        }
    }
    s.trim().to_string()
}

/// Samler eksakte EOS / EOT-stopp-token-IDer fra GGUF-metadata og tokenizer uten å kollidere med BOS!
/// (Viktig: I Google Gemma 2/3/4 er token ID 2 `<bos>`, IKKE `<eos>`!)
pub fn resolve_eos_token_ids(gguf: &GgufModelFile, tokenizer: &Tokenizer, style: ChatTemplateStyle) -> Vec<u32> {
    let mut eos_ids: Vec<u32> = Vec::new();
    let bos_id = gguf
        .metadata
        .get("tokenizer.ggml.bos_token_id")
        .and_then(|v| v.as_usize())
        .map(|v| v as u32);

    let mut push_safe = |id: u32| {
        if Some(id) != bos_id && !eos_ids.contains(&id) {
            eos_ids.push(id);
        }
    };

    for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
        if let Some(id) = gguf.metadata.get(key).and_then(|v| v.as_usize()) {
            push_safe(id as u32);
        }
    }

    let candidate_strs: &[&str] = match style {
        ChatTemplateStyle::Gemma4 => &["<turn|>", "<eos>"],
        ChatTemplateStyle::Gemma23 => &["<end_of_turn>", "<eos>"],
        ChatTemplateStyle::Llama3 => &["<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"],
        ChatTemplateStyle::ChatML => &["<|im_end|>", "<|endoftext|>"],
        ChatTemplateStyle::Phi3 => &["<|end|>", "<|endoftext|>", "</s>"],
        ChatTemplateStyle::Mistral => &["</s>"],
        ChatTemplateStyle::DeepSeek => &["<｜end▁of▁sentence｜>", "</s>"],
    };

    for tok_str in candidate_strs {
        if let Some(id) = tokenizer.token_to_id(tok_str) {
            push_safe(id);
        }
    }

    // Generell sikkerhetsventil hvis GGUF manglet nøkler
    for tok_str in [
        "<turn|>",
        "<end_of_turn>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|eot_id|>",
        "<|end_of_text|>",
        "<|end|>",
        "<eos>",
        "</s>",
    ] {
        if let Some(id) = tokenizer.token_to_id(tok_str) {
            push_safe(id);
        }
    }

    if eos_ids.is_empty() {
        eos_ids.push(1);
    }
    eos_ids
}

/// Bygger en komplett in-memory `tokenizers::Tokenizer` direkte fra GGUF-filens innebygde
/// `tokenizer.ggml.tokens` + `tokenizer.ggml.merges` dersom ingen ekstern `tokenizer.json` er tilgjengelig.
/// Gjør at applikasjonen fungerer 100% offline og med hvilken som helst ny modell (inkl. Gemma 4)!
pub fn build_tokenizer_from_gguf(gguf: &GgufModelFile) -> Result<Tokenizer> {
    let tokens_arr = match gguf.metadata.get("tokenizer.ggml.tokens") {
        Some(GgufValue::Array(arr)) => arr,
        _ => return Err(anyhow!("GGUF mangler tokenizer.ggml.tokens")),
    };

    let mut vocab: Vocab = Vocab::with_capacity(tokens_arr.len());
    let mut special_tokens: Vec<AddedToken> = Vec::new();

    let token_types = match gguf.metadata.get("tokenizer.ggml.token_type") {
        Some(GgufValue::Array(arr)) => Some(arr),
        _ => None,
    };

    for (idx, val) in tokens_arr.iter().enumerate() {
        if let Some(s) = val.as_str() {
            vocab.insert(s.to_string(), idx as u32);
            let ttype = token_types
                .and_then(|arr| arr.get(idx))
                .and_then(|v| v.as_usize())
                .unwrap_or(1);
            // GGML token_type: 3 = CONTROL, 4 = USER_DEFINED
            if ttype == 3 || ttype == 4 {
                special_tokens.push(AddedToken::from(s.to_string(), ttype == 3));
            }
        }
    }

    let mut merges: Vec<(String, String)> = Vec::new();
    if let Some(GgufValue::Array(merges_arr)) = gguf.metadata.get("tokenizer.ggml.merges") {
        merges.reserve(merges_arr.len());
        for m in merges_arr {
            if let Some(s) = m.as_str() {
                if let Some((a, b)) = s.split_once(' ') {
                    merges.push((a.to_string(), b.to_string()));
                }
            }
        }
    }

    let ggml_model = gguf
        .metadata
        .get("tokenizer.ggml.model")
        .and_then(|v| v.as_str())
        .unwrap_or("gpt2")
        .to_lowercase();

    let is_spm_style = ggml_model == "gemma4"
        || ggml_model == "llama"
        || vocab.contains_key("▁the")
        || vocab.contains_key("▁");

    let unk_tok = gguf
        .metadata
        .get("tokenizer.ggml.unknown_token_id")
        .and_then(|v| v.as_usize())
        .and_then(|id| tokens_arr.get(id))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let mut bpe_builder = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .byte_fallback(true);
    if let Some(u) = unk_tok {
        bpe_builder = bpe_builder.unk_token(u);
    }

    let bpe = bpe_builder
        .build()
        .map_err(|e| anyhow!("Kunne ikke bygge innebygd BPE-tokenizer fra GGUF: {}", e))?;

    let mut tokenizer = Tokenizer::new(bpe);

    if is_spm_style {
        use tokenizers::decoders::byte_fallback::ByteFallback;
        use tokenizers::decoders::fuse::Fuse;
        use tokenizers::decoders::sequence::Sequence as DecSeq;
        use tokenizers::normalizers::replace::Replace as NormReplace;
        use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};

        let add_space_prefix = gguf
            .metadata
            .get("tokenizer.ggml.add_space_prefix")
            .and_then(|v| match v {
                GgufValue::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(ggml_model != "gemma4");

        if add_space_prefix {
            tokenizer.with_pre_tokenizer(Some(Metaspace::new('▁', PrependScheme::First, true)));
        } else {
            let _ = tokenizer.with_normalizer(Some(
                NormReplace::new(" ", "▁").map_err(|e| anyhow!("{e}"))?,
            ));
        }

        let dec = DecSeq::new(vec![
            NormReplace::new("▁", " ").map_err(|e| anyhow!("{e}"))?.into(),
            ByteFallback::default().into(),
            Fuse::default().into(),
        ]);
        tokenizer.with_decoder(Some(dec));
    } else {
        use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDec;
        use tokenizers::pre_tokenizers::byte_level::ByteLevel as ByteLevelPre;
        tokenizer.with_pre_tokenizer(Some(ByteLevelPre::new(false, true, false)));
        tokenizer.with_decoder(Some(ByteLevelDec::new(false, true, false)));
    }

    if !special_tokens.is_empty() {
        tokenizer.add_special_tokens(&special_tokens);
    }

    Ok(tokenizer)
}
