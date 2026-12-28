use crate::chat_template::{
    format_conversation, resolve_eos_token_ids, strip_thinking_blocks, ChatMessage,
    ChatTemplateStyle,
};
use crate::gemma4::Gemma4NativeEngine;
use crate::gpu::CudaEngine;
use crate::hardware::HardwareSpec;
use crate::hf_client::HfPoliteClient;
use crate::inference::{
    dequantize_slice, gelu_tanh, matmul_cpu_raw, GgmlDType, GgufModelFile, LocalLlm,
};
use crate::recommender::{assess_model, FitLevel};
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits & 0x007fffff) >> 13;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

fn make_deterministic_quant_matrix(dtype: GgmlDType, n: usize, k: usize) -> Vec<u8> {
    let bs = dtype.block_size();
    let ts = dtype.type_size();
    let nb_per_row = k / bs;
    let mut bytes = vec![0u8; n * nb_per_row * ts];
    let mut seed = 0x1234_5678_9abc_def0u64 ^ (ts as u64);
    let mut next_u8 = || -> u8 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 24) as u8
    };

    let d_h = f32_to_f16_bits(0.05).to_le_bytes();
    let dmin_h = f32_to_f16_bits(0.02).to_le_bytes();

    for row in 0..n {
        for blk in 0..nb_per_row {
            let off = (row * nb_per_row + blk) * ts;
            let b = &mut bytes[off..off + ts];
            match dtype {
                GgmlDType::F32 => {
                    let v = (((next_u8() as i32) - 128) as f32) * 0.01;
                    b.copy_from_slice(&v.to_le_bytes());
                }
                GgmlDType::F16 => {
                    let v = (((next_u8() as i32) - 128) as f32) * 0.01;
                    b.copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
                }
                GgmlDType::BF16 => {
                    let v = (((next_u8() as i32) - 128) as f32) * 0.01;
                    let bf = (v.to_bits() >> 16) as u16;
                    b.copy_from_slice(&bf.to_le_bytes());
                }
                GgmlDType::Q4K | GgmlDType::Q5K => {
                    b[0..2].copy_from_slice(&d_h);
                    b[2..4].copy_from_slice(&dmin_h);
                    for x in &mut b[4..] {
                        *x = next_u8();
                    }
                }
                GgmlDType::Q6K => {
                    for x in &mut b[0..208] {
                        *x = next_u8();
                    }
                    b[208..210].copy_from_slice(&d_h);
                }
                GgmlDType::Q3K => {
                    for x in &mut b[0..108] {
                        *x = next_u8();
                    }
                    b[108..110].copy_from_slice(&d_h);
                }
                GgmlDType::Q2K => {
                    for x in &mut b[0..80] {
                        *x = next_u8();
                    }
                    b[80..82].copy_from_slice(&d_h);
                    b[82..84].copy_from_slice(&dmin_h);
                }
                GgmlDType::IQ4XS => {
                    b[0..2].copy_from_slice(&d_h);
                    for x in &mut b[2..] {
                        *x = next_u8();
                    }
                }
                GgmlDType::Q8_0 | GgmlDType::Q4_0 | GgmlDType::Q5_0 | GgmlDType::IQ4NL => {
                    b[0..2].copy_from_slice(&d_h);
                    for x in &mut b[2..] {
                        *x = next_u8();
                    }
                }
                GgmlDType::Q4_1 | GgmlDType::Q5_1 => {
                    b[0..2].copy_from_slice(&d_h);
                    b[2..4].copy_from_slice(&dmin_h);
                    for x in &mut b[4..] {
                        *x = next_u8();
                    }
                }
                GgmlDType::MXFP4 => {
                    b[0] = 124; // exponent ~ 0.0625
                    for x in &mut b[1..] {
                        *x = next_u8();
                    }
                }
                GgmlDType::Q8_1 | GgmlDType::Q8K => {}
            }
        }
    }
    bytes
}

fn reference_matmul_f64(w_bytes: &[u8], dtype: GgmlDType, x: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut w_f32 = vec![0.0f32; n * k];
    dequantize_slice(w_bytes, dtype, &mut w_f32).expect("dequantize");
    let mut out = vec![0.0f32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = 0.0f64;
            for ki in 0..k {
                acc += (w_f32[ni * k + ki] as f64) * (x[mi * k + ki] as f64);
            }
            out[mi * n + ni] = acc as f32;
        }
    }
    out
}

#[test]
fn test_all_quant_formats_cpu_and_cuda_ptx() {
    let all_dtypes = [
        GgmlDType::F32,
        GgmlDType::F16,
        GgmlDType::BF16,
        GgmlDType::Q4_0,
        GgmlDType::Q4_1,
        GgmlDType::Q5_0,
        GgmlDType::Q5_1,
        GgmlDType::Q8_0,
        GgmlDType::Q2K,
        GgmlDType::Q3K,
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
        GgmlDType::IQ4NL,
        GgmlDType::IQ4XS,
        GgmlDType::MXFP4,
    ];

    let n = 16usize;
    let k = 512usize; // multiplum av 256 og 32
    let x_m6: Vec<f32> = (0..6 * k)
        .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02)
        .collect();

    let cuda = CudaEngine::global();
    println!(
        "CUDA GPU for test: {:?}",
        cuda.as_ref().map(|c| c.device_name.as_str())
    );

    for dtype in all_dtypes {
        let w_bytes = make_deterministic_quant_matrix(dtype, n, k);
        for m in [1usize, 3usize, 6usize] {
            let x = &x_m6[..m * k];
            let ref_out = reference_matmul_f64(&w_bytes, dtype, x, m, n, k);
            let cpu_out = matmul_cpu_raw(&w_bytes, dtype, x, m, n, k).expect("cpu matmul");

            // Q8-aktiveringskvantisering på CPU har typisk liten feil (~1-2% av norm)
            let max_ref = ref_out.iter().map(|v| v.abs()).fold(1e-3f32, f32::max);
            let max_cpu_err = ref_out
                .iter()
                .zip(cpu_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_cpu_err / max_ref < 0.05,
                "CPU AVX2 avvik for {:?} (m={}): max_err={} max_ref={}",
                dtype,
                m,
                max_cpu_err,
                max_ref
            );

            // Verifiser eksakt CUDA PTX-kjerne på ekte RTX 4060 GPU!
            if let Some(ref c) = cuda {
                let buf = c
                    .try_upload_weight(&w_bytes, dtype)
                    .unwrap_or_else(|| panic!("CUDA opplasting feilet for {:?}", dtype));
                let gpu_out = c
                    .matmul_batched(&buf, x, m, n, k)
                    .unwrap_or_else(|| panic!("CUDA matmul feilet for {:?}", dtype));
                let max_gpu_err = ref_out
                    .iter()
                    .zip(gpu_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                // M=1 og M>=4 (batched DP4A prefill) bruker maskinvare __dp4a på Q8_1 (~0.5% kvantiseringsfeil, 4-15x raskere!)
                let gpu_tol = if m == 1 || m >= 4 { 0.025 } else { 1e-3 };
                assert!(
                    max_gpu_err / max_ref < gpu_tol,
                    "CUDA PTX avvik for {:?} (m={}): max_err={} max_ref={}",
                    dtype,
                    m,
                    max_gpu_err,
                    max_ref
                );
            }
        }
    }

    // Verifiser fusjonerte CUDA GeGLU og GeGLU-split kjerner på live GPU!
    if let Some(ref c) = cuda {
        let n_embd = 256usize;
        let n_ff = 256usize;
        let x: Vec<f32> = (0..n_embd).map(|i| ((i as f32) - 128.0) * 0.01).collect();
        let wg = make_deterministic_quant_matrix(GgmlDType::F32, n_ff, n_embd);
        let wu = make_deterministic_quant_matrix(GgmlDType::F32, n_ff, n_embd);
        let wd = make_deterministic_quant_matrix(GgmlDType::F32, n_embd, n_ff);

        let bg = c.try_upload_weight(&wg, GgmlDType::F32).unwrap();
        let bu = c.try_upload_weight(&wu, GgmlDType::F32).unwrap();
        let bd = c.try_upload_weight(&wd, GgmlDType::F32).unwrap();

        let gpu_geglu = c
            .ffn_geglu_fused(&bg, &bu, &bd, &x, 1, n_embd, n_ff)
            .expect("GPU geglu fused");

        let g_ref = reference_matmul_f64(&wg, GgmlDType::F32, &x, 1, n_ff, n_embd);
        let u_ref = reference_matmul_f64(&wu, GgmlDType::F32, &x, 1, n_ff, n_embd);
        let h_ref: Vec<f32> = g_ref
            .iter()
            .zip(u_ref.iter())
            .map(|(&g, &u)| gelu_tanh(g) * u)
            .collect();
        let cpu_ref = reference_matmul_f64(&wd, GgmlDType::F32, &h_ref, 1, n_embd, n_ff);

        let err = gpu_geglu
            .iter()
            .zip(cpu_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 1e-3, "CUDA geglu_f32 avvik: {}", err);

        // Test også sammenslått `ffn_gate_up_exps` (`geglu_split_f32`)
        let mut w_gu = Vec::with_capacity(wg.len() + wu.len());
        w_gu.extend_from_slice(&wg);
        w_gu.extend_from_slice(&wu);
        let b_gu = c.try_upload_weight(&w_gu, GgmlDType::F32).unwrap();
        let gpu_split = c
            .ffn_geglu_merged_fused_offset(&b_gu, 0, &bd, 0, &x, 1, n_embd, n_ff)
            .expect("GPU geglu_split");
        let err_split = gpu_split
            .iter()
            .zip(cpu_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(err_split < 1e-3, "CUDA geglu_split_f32 avvik: {}", err_split);
    }
}

// ============================================================================
// MINIMAL GGUF v3 BYGGER FOR ENDE-TIL-ENDE GEMMA 4 PLE/SWA/KV-DELING & MoE TEST
// ============================================================================

enum KvOut {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    U32Arr(Vec<u32>),
    BoolArr(Vec<bool>),
    StrArr(Vec<String>),
}

struct MiniGgufBuilder {
    kvs: Vec<(String, KvOut)>,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>, // dims i GGML-rekkefølge [inner, outer..], ggml_type_id, raw bytes
}

impl MiniGgufBuilder {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }
    fn kv(&mut self, k: &str, v: KvOut) {
        self.kvs.push((k.to_string(), v));
    }
    fn tensor_f32(&mut self, name: &str, ggml_dims: Vec<u64>, vals: Vec<f32>) {
        let count: u64 = ggml_dims.iter().product();
        assert_eq!(count as usize, vals.len(), "Tensor {} lengdefeil", name);
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in &vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.tensors.push((name.to_string(), ggml_dims, 0, raw));
    }
    fn tensor_quant(&mut self, name: &str, ggml_dims: Vec<u64>, dtype: GgmlDType, raw: Vec<u8>) {
        let type_id = match dtype {
            GgmlDType::F32 => 0,
            GgmlDType::F16 => 1,
            GgmlDType::Q4_0 => 2,
            GgmlDType::Q4_1 => 3,
            GgmlDType::Q5_0 => 6,
            GgmlDType::Q5_1 => 7,
            GgmlDType::Q8_0 => 8,
            GgmlDType::Q8_1 => 9,
            GgmlDType::Q2K => 10,
            GgmlDType::Q3K => 11,
            GgmlDType::Q4K => 12,
            GgmlDType::Q5K => 13,
            GgmlDType::Q6K => 14,
            GgmlDType::Q8K => 15,
            GgmlDType::IQ4NL => 20,
            GgmlDType::IQ4XS => 23,
            GgmlDType::BF16 => 30,
            GgmlDType::MXFP4 => 39,
        };
        self.tensors.push((name.to_string(), ggml_dims, type_id, raw));
    }
    fn write_to(&self, path: &PathBuf) {
        let mut buf: Vec<u8> = Vec::new();
        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        for (k, v) in &self.kvs {
            write_str(&mut buf, k);
            match v {
                KvOut::U32(x) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                KvOut::F32(x) => {
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                KvOut::Bool(x) => {
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.push(if *x { 1 } else { 0 });
                }
                KvOut::Str(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    write_str(&mut buf, s);
                }
                KvOut::U32Arr(arr) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for x in arr {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                KvOut::BoolArr(arr) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for x in arr {
                        buf.push(if *x { 1 } else { 0 });
                    }
                }
                KvOut::StrArr(arr) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                    for s in arr {
                        write_str(&mut buf, s);
                    }
                }
            }
        }

        let mut rel_offset = 0u64;
        for (name, dims, type_id, raw) in &self.tensors {
            write_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&type_id.to_le_bytes());
            buf.extend_from_slice(&rel_offset.to_le_bytes());
            let sz = raw.len() as u64;
            let padded = (sz + 31) & !31;
            rel_offset += padded;
        }

        // Align data section to 32 bytes
        let pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + pad, 0);

        let mut f = File::create(path).expect("create temp gguf");
        f.write_all(&buf).expect("write temp gguf header");
        let zero_pad = [0u8; 32];
        for (_, _, _, raw) in &self.tensors {
            f.write_all(raw).expect("write temp gguf tensor");
            let pad_t = (32 - (raw.len() % 32)) % 32;
            if pad_t > 0 {
                f.write_all(&zero_pad[..pad_t]).expect("write temp gguf pad");
            }
        }
    }
}

fn pseudo_weights(n: usize, seed_init: u64, scale: f32) -> Vec<f32> {
    let mut s = seed_init | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (((s >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.0 * scale
        })
        .collect()
}

#[test]
fn test_gemma4_ple_swa_kv_shared_pruning_and_prefix_cache() {
    let path = std::env::temp_dir().join("test_gemma4_ple_mini.gguf");
    let mut b = MiniGgufBuilder::new();
    let n_vocab = 16usize;
    let n_embd = 32usize;
    let n_ple = 16usize;
    let n_layers = 4usize;

    b.kv("general.architecture", KvOut::Str("gemma4".into()));
    b.kv("general.name", KvOut::Str("Gemma-4-Mini-Test".into()));
    b.kv("gemma4.block_count", KvOut::U32(n_layers as u32));
    b.kv("gemma4.context_length", KvOut::U32(131072));
    b.kv("gemma4.embedding_length", KvOut::U32(n_embd as u32));
    // Double-wide MLP på delte lag!
    b.kv("gemma4.feed_forward_length", KvOut::U32Arr(vec![32, 32, 64, 64]));
    b.kv("gemma4.attention.head_count", KvOut::U32(2));
    b.kv("gemma4.attention.head_count_kv", KvOut::U32(1));
    b.kv("gemma4.attention.key_length", KvOut::U32(32));
    b.kv("gemma4.attention.value_length", KvOut::U32(32));
    b.kv("gemma4.attention.key_length_swa", KvOut::U32(16));
    b.kv("gemma4.attention.value_length_swa", KvOut::U32(16));
    b.kv("gemma4.rope.dimension_count", KvOut::U32(32));
    b.kv("gemma4.rope.dimension_count_swa", KvOut::U32(16));
    b.kv("gemma4.rope.freq_base", KvOut::F32(1_000_000.0));
    b.kv("gemma4.rope.freq_base_swa", KvOut::F32(10_000.0));
    b.kv("gemma4.attention.layer_norm_rms_epsilon", KvOut::F32(1e-6));
    b.kv("gemma4.attention.sliding_window", KvOut::U32(3));
    b.kv(
        "gemma4.attention.sliding_window_pattern",
        KvOut::BoolArr(vec![true, false, true, false]),
    );
    b.kv("gemma4.attention.shared_kv_layers", KvOut::U32(2));
    b.kv("gemma4.embedding_length_per_layer_input", KvOut::U32(n_ple as u32));
    b.kv("gemma4.final_logit_softcapping", KvOut::F32(30.0));

    // Innebygd Gemma 4-tokenizer-metadata
    let vocab_strs: Vec<String> = vec![
        "<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|turn>", "<turn|>", "<|think|>",
        "<|channel>", "<channel|>", "Hei", "▁verden", "▁Gemma", "▁4", "!", "\n",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    b.kv("tokenizer.ggml.model", KvOut::Str("gemma4".into()));
    b.kv("tokenizer.ggml.tokens", KvOut::StrArr(vocab_strs));
    b.kv("tokenizer.ggml.token_type", KvOut::U32Arr(vec![3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1]));
    b.kv("tokenizer.ggml.merges", KvOut::StrArr(vec![]));
    b.kv("tokenizer.ggml.bos_token_id", KvOut::U32(2));
    b.kv("tokenizer.ggml.eos_token_id", KvOut::U32(6));
    b.kv("tokenizer.ggml.add_space_prefix", KvOut::Bool(false));

    // Globale tensorer
    b.tensor_f32("token_embd.weight", vec![n_embd as u64, n_vocab as u64], pseudo_weights(n_embd * n_vocab, 11, 0.2));
    b.tensor_f32("output_norm.weight", vec![n_embd as u64], vec![1.0; n_embd]);
    b.tensor_f32("per_layer_token_embd.weight", vec![(n_ple * n_layers) as u64, n_vocab as u64], pseudo_weights(n_ple * n_layers * n_vocab, 22, 0.15));
    b.tensor_f32("per_layer_model_proj.weight", vec![n_embd as u64, (n_ple * n_layers) as u64], pseudo_weights(n_embd * n_ple * n_layers, 33, 0.1));
    b.tensor_f32("per_layer_proj_norm.weight", vec![n_ple as u64], vec![1.0; n_ple]);
    // Proportional RoPE: halvparten 1.0, halvparten 1e30
    let mut rope_f = vec![1.0f32; 16];
    for v in &mut rope_f[8..] {
        *v = 1e30;
    }
    b.tensor_f32("rope_freqs.weight", vec![16], rope_f);

    for il in 0..n_layers {
        let p = format!("blk.{}", il);
        let is_swa = il % 2 == 0;
        let hd = if is_swa { 16 } else { 32 };
        let n_ff = if il < 2 { 32 } else { 64 };
        let s = (il as u64 + 1) * 100;

        b.tensor_f32(&format!("{}.attn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32(&format!("{}.attn_q.weight", p), vec![n_embd as u64, (2 * hd) as u64], pseudo_weights(n_embd * 2 * hd, s + 1, 0.15));
        if il < 2 {
            b.tensor_f32(&format!("{}.attn_k.weight", p), vec![n_embd as u64, hd as u64], pseudo_weights(n_embd * hd, s + 2, 0.15));
            b.tensor_f32(&format!("{}.attn_v.weight", p), vec![n_embd as u64, hd as u64], pseudo_weights(n_embd * hd, s + 3, 0.15));
            b.tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![hd as u64], vec![1.0; hd]);
        }
        b.tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![hd as u64], vec![1.0; hd]);
        b.tensor_f32(&format!("{}.attn_output.weight", p), vec![(2 * hd) as u64, n_embd as u64], pseudo_weights(2 * hd * n_embd, s + 4, 0.15));
        b.tensor_f32(&format!("{}.post_attention_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32(&format!("{}.ffn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32(&format!("{}.ffn_gate.weight", p), vec![n_embd as u64, n_ff as u64], pseudo_weights(n_embd * n_ff, s + 5, 0.15));
        b.tensor_f32(&format!("{}.ffn_up.weight", p), vec![n_embd as u64, n_ff as u64], pseudo_weights(n_embd * n_ff, s + 6, 0.15));
        b.tensor_f32(&format!("{}.ffn_down.weight", p), vec![n_ff as u64, n_embd as u64], pseudo_weights(n_ff * n_embd, s + 7, 0.15));
        b.tensor_f32(&format!("{}.post_ffw_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32(&format!("{}.inp_gate.weight", p), vec![n_embd as u64, n_ple as u64], pseudo_weights(n_embd * n_ple, s + 8, 0.15));
        b.tensor_f32(&format!("{}.proj.weight", p), vec![n_ple as u64, n_embd as u64], pseudo_weights(n_ple * n_embd, s + 9, 0.15));
        b.tensor_f32(&format!("{}.post_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32(&format!("{}.layer_output_scale.weight", p), vec![1], vec![0.85]);
    }

    b.write_to(&path);

    let gguf = GgufModelFile::open(&path).expect("open mini gemma4 gguf");
    let mut engine = Gemma4NativeEngine::from_gguf(&gguf).expect("load Gemma4NativeEngine");

    let seq = [2u32, 10, 11, 12, 13];
    // 1. Sekvensiell 1-og-1 token (referanse uten pruning)
    let mut seq_logits = Vec::new();
    for (pos, &tok) in seq.iter().enumerate() {
        seq_logits = engine.forward(&[tok], pos, true, None).expect("seq forward");
    }
    assert_eq!(seq_logits.len(), n_vocab);
    for &v in &seq_logits {
        assert!(v.is_finite() && v.abs() < 30.0, "Logit softcap feilet: {}", v);
    }

    // 2. Batchet prefill med KV-shared pruning (chunk 0 compute_logits=false + chunk 1 compute_logits=true)
    engine.clear_state();
    let empty = engine.forward(&seq[0..2], 0, false, None).expect("chunk 0");
    assert!(empty.is_empty());
    let batch_logits = engine.forward(&seq[2..], 2, true, None).expect("chunk 1");

    let max_diff = seq_logits
        .iter()
        .zip(batch_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 2e-3,
        "Gemma 4 KV-shared prefill pruning avvek fra sekvensiell referanse (FP16 GPU KV-cache): {}",
        max_diff
    );

    // 3. Verifiser Prefix KV-Cache truncate + fortsettelse!
    engine.truncate_kv_cache(3);
    let reused_logits = engine.forward(&seq[3..], 3, true, None).expect("prefix reuse");
    let reuse_diff = seq_logits
        .iter()
        .zip(reused_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        reuse_diff < 2e-3,
        "Gemma 4 Prefix KV-cache gjenbruk avvek: {}",
        reuse_diff
    );

    // 3b. KRITISK REGRESJONSTEST: Krysser GPU FP16 KV-cache doblingsgrensen (pos = 255 -> 256 -> 280)!
    // Verifiserer at GPU KV-cache-vekst (cuMemcpyDtoDAsync + strømsynk) IKKE korrumperer eksisterende KV-tokens!
    {
        let mut eng_gpu = Gemma4NativeEngine::from_gguf(&gguf).expect("load gpu kv growth");
        let mut eng_cpu = Gemma4NativeEngine::from_gguf(&gguf).expect("load cpu kv growth");
        eng_cpu.force_split_for_test(0, false, None, false);

        // Prefill 250 tokens -> deretter dekod 20 tokens (krysser pos 255 -> 256 -> 257 -> 269!)
        let prefill_toks: Vec<u32> = (0..250).map(|i| ((i * 7) % 15) as u32 + 1).collect();
        let _ = eng_gpu.forward(&prefill_toks, 0, false, None).unwrap();
        let _ = eng_cpu.forward(&prefill_toks, 0, false, None).unwrap();

        for step in 0..20usize {
            let pos = 250 + step;
            let tok = ((pos * 11) % 15) as u32 + 1;
            let lg = eng_gpu.forward(&[tok], pos, true, None).unwrap();
            let lc = eng_cpu.forward(&[tok], pos, true, None).unwrap();
            let d = lg
                .iter()
                .zip(lc.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                d < 5e-3,
                "GPU FP16 KV-cache korrupsjon ved pos={} (step={}): max_diff={}",
                pos,
                step,
                d
            );
        }
    }

    // 4. Verifiser LocalLlm med innebygd GGUF-tokenizer (offline!) + EOS-sikkerhet (<bos>=2 er IKKE EOS!)
    let llm = LocalLlm::load_optional_tokenizer(&path, None).expect("load LocalLlm offline");
    assert_eq!(llm.architecture, "gemma4");
    assert_eq!(llm.chat_style, ChatTemplateStyle::Gemma4);

    let gguf_tok = GgufModelFile::open_with_tokenizer_meta(&path).unwrap();
    let tok = crate::chat_template::build_tokenizer_from_gguf(&gguf_tok).unwrap();
    let eos_ids = resolve_eos_token_ids(&gguf_tok, &tok, ChatTemplateStyle::Gemma4);
    assert!(!eos_ids.contains(&2), "<bos> (token 2) må ALDRI være i EOS-listen!");
    assert!(eos_ids.contains(&6), "<turn|> (token 6) må være i EOS-listen!");

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_gemma4_moe_and_alternative_attention_v_equals_k() {
    let path = std::env::temp_dir().join("test_gemma4_moe_mini.gguf");
    let mut b = MiniGgufBuilder::new();
    let n_vocab = 16usize;
    let n_embd = 32usize;
    let n_ff = 32usize;
    let n_ff_exp = 16usize;
    let n_expert = 4usize;
    let n_layers = 2usize;

    b.kv("general.architecture", KvOut::Str("gemma4".into()));
    b.kv("general.name", KvOut::Str("Gemma-4-26B-A4B-Mini".into()));
    b.kv("gemma4.block_count", KvOut::U32(n_layers as u32));
    b.kv("gemma4.context_length", KvOut::U32(262144));
    b.kv("gemma4.embedding_length", KvOut::U32(n_embd as u32));
    b.kv("gemma4.feed_forward_length", KvOut::U32(n_ff as u32));
    b.kv("gemma4.attention.head_count", KvOut::U32(2));
    b.kv("gemma4.attention.head_count_kv", KvOut::U32Arr(vec![2, 1]));
    b.kv("gemma4.attention.key_length", KvOut::U32(32));
    b.kv("gemma4.attention.value_length", KvOut::U32(32));
    b.kv("gemma4.attention.key_length_swa", KvOut::U32(16));
    b.kv("gemma4.attention.value_length_swa", KvOut::U32(16));
    b.kv("gemma4.rope.dimension_count", KvOut::U32(32));
    b.kv("gemma4.rope.dimension_count_swa", KvOut::U32(16));
    b.kv("gemma4.rope.freq_base", KvOut::F32(1_000_000.0));
    b.kv("gemma4.rope.freq_base_swa", KvOut::F32(10_000.0));
    b.kv("gemma4.attention.layer_norm_rms_epsilon", KvOut::F32(1e-6));
    b.kv("gemma4.attention.sliding_window", KvOut::U32(4));
    b.kv("gemma4.attention.sliding_window_pattern", KvOut::BoolArr(vec![true, false]));
    b.kv("gemma4.attention.shared_kv_layers", KvOut::U32(0));
    b.kv("gemma4.embedding_length_per_layer_input", KvOut::U32(0));
    b.kv("gemma4.expert_count", KvOut::U32(n_expert as u32));
    b.kv("gemma4.expert_used_count", KvOut::U32(2));
    b.kv("gemma4.expert_feed_forward_length", KvOut::U32(n_ff_exp as u32));
    b.kv("gemma4.final_logit_softcapping", KvOut::F32(30.0));

    b.tensor_f32("token_embd.weight", vec![n_embd as u64, n_vocab as u64], pseudo_weights(n_embd * n_vocab, 44, 0.2));
    b.tensor_f32("output_norm.weight", vec![n_embd as u64], vec![1.0; n_embd]);
    b.tensor_f32("rope_freqs.weight", vec![16], vec![1.0; 16]);

    for il in 0..n_layers {
        let p = format!("blk.{}", il);
        let is_swa = il == 0;
        let hd = if is_swa { 16 } else { 32 };
        let n_kv = if is_swa { 2 } else { 1 };
        let s = (il as u64 + 10) * 100;

        b.tensor_f32(&format!("{}.attn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32(&format!("{}.attn_q.weight", p), vec![n_embd as u64, (2 * hd) as u64], pseudo_weights(n_embd * 2 * hd, s + 1, 0.15));
        b.tensor_f32(&format!("{}.attn_k.weight", p), vec![n_embd as u64, (n_kv * hd) as u64], pseudo_weights(n_embd * n_kv * hd, s + 2, 0.15));
        if is_swa {
            b.tensor_f32(&format!("{}.attn_v.weight", p), vec![n_embd as u64, (n_kv * hd) as u64], pseudo_weights(n_embd * n_kv * hd, s + 3, 0.15));
        }
        // Lag 1 har BEVISST ingen attn_v.weight -> tester Gemma 4 alternative attention (V = K)!
        b.tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![hd as u64], vec![1.0; hd]);
        b.tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![hd as u64], vec![1.0; hd]);
        b.tensor_f32(&format!("{}.attn_output.weight", p), vec![(2 * hd) as u64, n_embd as u64], pseudo_weights(2 * hd * n_embd, s + 4, 0.15));
        b.tensor_f32(&format!("{}.post_attention_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);

        b.tensor_f32(&format!("{}.ffn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32(&format!("{}.ffn_gate.weight", p), vec![n_embd as u64, n_ff as u64], pseudo_weights(n_embd * n_ff, s + 5, 0.15));
        b.tensor_f32(&format!("{}.ffn_up.weight", p), vec![n_embd as u64, n_ff as u64], pseudo_weights(n_embd * n_ff, s + 6, 0.15));
        b.tensor_f32(&format!("{}.ffn_down.weight", p), vec![n_ff as u64, n_embd as u64], pseudo_weights(n_ff * n_embd, s + 7, 0.15));
        b.tensor_f32(&format!("{}.post_ffw_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);

        // MoE-tensorer (matcher 26B-A4B exact layout!)
        b.tensor_f32(&format!("{}.ffn_gate_inp.weight", p), vec![n_embd as u64, n_expert as u64], pseudo_weights(n_embd * n_expert, s + 8, 0.2));
        b.tensor_f32(&format!("{}.ffn_gate_inp.scale", p), vec![n_embd as u64], vec![1.1; n_embd]);
        b.tensor_f32(&format!("{}.pre_ffw_norm_2.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32(&format!("{}.post_ffw_norm_1.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32(&format!("{}.post_ffw_norm_2.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32(
            &format!("{}.ffn_gate_up_exps.weight", p),
            vec![n_embd as u64, (2 * n_ff_exp) as u64, n_expert as u64],
            pseudo_weights(n_embd * 2 * n_ff_exp * n_expert, s + 9, 0.15),
        );
        b.tensor_f32(
            &format!("{}.ffn_down_exps.weight", p),
            vec![n_ff_exp as u64, n_embd as u64, n_expert as u64],
            pseudo_weights(n_ff_exp * n_embd * n_expert, s + 10, 0.15),
        );
        b.tensor_f32(&format!("{}.ffn_down_exps.scale", p), vec![n_expert as u64], vec![0.9, 1.0, 1.1, 0.95]);
        b.tensor_f32(&format!("{}.layer_output_scale.weight", p), vec![1], vec![0.9]);
    }

    b.write_to(&path);

    let gguf = GgufModelFile::open(&path).expect("open mini gemma4 moe");
    let mut engine = Gemma4NativeEngine::from_gguf(&gguf).expect("load Gemma4 MoE");

    let seq = [2u32, 4, 7];
    let mut seq_logits = Vec::new();
    for (pos, &tok) in seq.iter().enumerate() {
        seq_logits = engine.forward(&[tok], pos, true, None).expect("seq moe");
    }
    engine.clear_state();
    let batch_logits = engine.forward(&seq, 0, true, None).expect("batch moe");

    let diff = seq_logits
        .iter()
        .zip(batch_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff < 1e-4, "Gemma 4 MoE batch vs seq avvik: {}", diff);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_gemma4_chat_template_and_recommender() {
    let msgs = vec![ChatMessage {
        role: "user".into(),
        content: "Hva er 2+2?".into(),
    }];
    let fast = format_conversation(
        ChatTemplateStyle::Gemma4,
        "gemma4",
        "Gemma-4-E4B-It",
        "Svar kort.",
        &msgs,
        true,
    );
    assert!(fast.starts_with("<bos><|turn>system\nSvar kort.<turn|>\n"));
    assert!(fast.ends_with("<|turn>model\n<|channel>thought\n<channel|>"));

    let thinking = format_conversation(
        ChatTemplateStyle::Gemma4,
        "gemma4",
        "Gemma-4-E4B-It",
        "Svar kort.",
        &msgs,
        false,
    );
    assert!(thinking.starts_with("<bos><|turn>system\n<|think|>\nSvar kort.<turn|>\n"));
    assert!(thinking.ends_with("<|turn>model\n<|channel>thought\n"));
    assert_eq!(
        strip_thinking_blocks("<|channel>thought\nTenker...<channel|>4"),
        "4"
    );

    // Test recommender for 8 GB RTX 4060 + 32 GB RAM
    let hw = HardwareSpec {
        cpu_brand: "Test CPU".into(),
        cpu_cores: 16,
        total_ram_gb: 32.0,
        available_ram_gb: 22.0,
        gpu_name: "RTX 4060".into(),
        dedicated_vram_gb: 8.0,
    };
    let curated = HfPoliteClient::curated_models();
    let e2b = curated.iter().find(|m| m.id == "unsloth/gemma-4-E2B-it-GGUF").unwrap();
    let e4b = curated.iter().find(|m| m.id == "unsloth/gemma-4-E4B-it-GGUF").unwrap();
    let moe = curated.iter().find(|m| m.id == "unsloth/gemma-4-26B-A4B-it-GGUF").unwrap();

    assert_eq!(assess_model(e2b, &hw).fit_level, FitLevel::FullGpuOffload);
    assert_eq!(assess_model(e4b, &hw).fit_level, FitLevel::FullGpuOffload);
    assert_eq!(assess_model(moe, &hw).fit_level, FitLevel::PartialGpuRam);
}

#[test]
fn test_gemma4_hybrid_gpu_cpu_split_accuracy_dense_and_moe() {
    // 1. Test Gemma 4 Dense + PLE + SWA + KV-deling i tre moduser: Full GPU, Full CPU og Delvis Grenselag-Splitt!
    let path_dense = std::env::temp_dir().join("test_gemma4_hybrid_dense.gguf");
    {
        let mut b = MiniGgufBuilder::new();
        let n_vocab = 16usize;
        let n_embd = 64usize;
        let n_ple = 32usize;
        let n_layers = 4usize;

        b.kv("general.architecture", KvOut::Str("gemma4".into()));
        b.kv("general.name", KvOut::Str("Gemma-4-Hybrid-Dense".into()));
        b.kv("gemma4.block_count", KvOut::U32(n_layers as u32));
        b.kv("gemma4.context_length", KvOut::U32(8192));
        b.kv("gemma4.embedding_length", KvOut::U32(n_embd as u32));
        b.kv("gemma4.feed_forward_length", KvOut::U32Arr(vec![128, 128, 256, 256]));
        b.kv("gemma4.attention.head_count", KvOut::U32(2));
        b.kv("gemma4.attention.head_count_kv", KvOut::U32(1));
        b.kv("gemma4.attention.key_length", KvOut::U32(32));
        b.kv("gemma4.attention.value_length", KvOut::U32(32));
        b.kv("gemma4.attention.key_length_swa", KvOut::U32(16));
        b.kv("gemma4.attention.value_length_swa", KvOut::U32(16));
        b.kv("gemma4.rope.dimension_count", KvOut::U32(32));
        b.kv("gemma4.rope.dimension_count_swa", KvOut::U32(16));
        b.kv("gemma4.rope.freq_base", KvOut::F32(1_000_000.0));
        b.kv("gemma4.rope.freq_base_swa", KvOut::F32(10_000.0));
        b.kv("gemma4.attention.layer_norm_rms_epsilon", KvOut::F32(1e-6));
        b.kv("gemma4.attention.sliding_window", KvOut::U32(8));
        b.kv("gemma4.attention.sliding_window_pattern", KvOut::BoolArr(vec![true, false, true, false]));
        b.kv("gemma4.attention.shared_kv_layers", KvOut::U32(2));
        b.kv("gemma4.embedding_length_per_layer_input", KvOut::U32(n_ple as u32));
        b.kv("gemma4.final_logit_softcapping", KvOut::F32(30.0));

        b.tensor_f32("token_embd.weight", vec![n_embd as u64, n_vocab as u64], pseudo_weights(n_embd * n_vocab, 101, 0.2));
        b.tensor_f32("output_norm.weight", vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32("per_layer_token_embd.weight", vec![(n_layers * n_ple) as u64, n_vocab as u64], pseudo_weights(n_layers * n_ple * n_vocab, 102, 0.15));
        b.tensor_f32("per_layer_model_proj.weight", vec![n_embd as u64, (n_layers * n_ple) as u64], pseudo_weights(n_embd * n_layers * n_ple, 103, 0.12));
        b.tensor_f32("per_layer_proj_norm.weight", vec![n_ple as u64], vec![1.0; n_ple]);
        b.tensor_f32("rope_freqs.weight", vec![16], vec![1.0; 16]);

        for il in 0..n_layers {
            let p = format!("blk.{}", il);
            let is_swa = il % 2 == 0;
            let has_kv = il < 2;
            let hd = if is_swa { 16 } else { 32 };
            let n_ff = if il < 2 { 128 } else { 256 };
            let s = (il as u64 + 3) * 100;

            b.tensor_f32(&format!("{}.attn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.attn_q.weight", p), vec![n_embd as u64, (2 * hd) as u64], pseudo_weights(n_embd * 2 * hd, s + 1, 0.15));
            if has_kv {
                b.tensor_f32(&format!("{}.attn_k.weight", p), vec![n_embd as u64, hd as u64], pseudo_weights(n_embd * hd, s + 2, 0.15));
                b.tensor_f32(&format!("{}.attn_v.weight", p), vec![n_embd as u64, hd as u64], pseudo_weights(n_embd * hd, s + 3, 0.15));
                b.tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![hd as u64], vec![1.0; hd]);
            }
            b.tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![hd as u64], vec![1.0; hd]);
            b.tensor_f32(&format!("{}.attn_output.weight", p), vec![(2 * hd) as u64, n_embd as u64], pseudo_weights(2 * hd * n_embd, s + 4, 0.15));
            b.tensor_f32(&format!("{}.post_attention_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);

            b.tensor_f32(&format!("{}.ffn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.ffn_gate.weight", p), vec![n_embd as u64, n_ff as u64], pseudo_weights(n_embd * n_ff, s + 5, 0.12));
            b.tensor_f32(&format!("{}.ffn_up.weight", p), vec![n_embd as u64, n_ff as u64], pseudo_weights(n_embd * n_ff, s + 6, 0.12));
            b.tensor_f32(&format!("{}.ffn_down.weight", p), vec![n_ff as u64, n_embd as u64], pseudo_weights(n_ff * n_embd, s + 7, 0.12));
            b.tensor_f32(&format!("{}.post_ffw_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);

            b.tensor_f32(&format!("{}.inp_gate.weight", p), vec![n_embd as u64, n_ple as u64], pseudo_weights(n_embd * n_ple, s + 8, 0.15));
            b.tensor_f32(&format!("{}.proj.weight", p), vec![n_ple as u64, n_embd as u64], pseudo_weights(n_ple * n_embd, s + 9, 0.15));
            b.tensor_f32(&format!("{}.post_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.layer_output_scale.weight", p), vec![1], vec![0.95]);
        }
        b.write_to(&path_dense);
    }

    let gguf = GgufModelFile::open(&path_dense).expect("open hybrid dense");
    let mut engine = Gemma4NativeEngine::from_gguf(&gguf).expect("load hybrid dense");
    let run_seq = |eng: &mut Gemma4NativeEngine| -> Vec<f32> {
        eng.clear_state();
        let _ = eng.forward(&[2, 5, 8], 0, false, None).unwrap();
        let _ = eng.forward(&[3], 3, true, None).unwrap();
        eng.forward(&[11], 4, true, None).unwrap()
    };

    // Full GPU (inkl. fusjonert GPU PLE)
    let logits_full_gpu = run_seq(&mut engine);

    // Full CPU (inkl. L1-fusjonert CPU GeGLU + 1-barriere CPU QKV)
    engine.force_split_for_test(0, false, None, false);
    let logits_full_cpu = run_seq(&mut engine);

    // Hybrid splitt: lag 0 på GPU, lag 1 DELVIS på GPU (FFN+Q på GPU, K/V+out på CPU -> asynkron GPU+CPU overlapp!),
    // lag 2-3 på CPU, output på GPU!
    engine.force_split_for_test(1, true, None, true);
    let logits_hybrid = run_seq(&mut engine);

    let diff_cpu = logits_full_gpu
        .iter()
        .zip(logits_full_cpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let diff_hyb = logits_full_gpu
        .iter()
        .zip(logits_hybrid.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "Gemma 4 Dense+PLE split-verifisering: full_gpu vs full_cpu={:.6}, full_gpu vs hybrid_boundary={:.6}",
        diff_cpu, diff_hyb
    );
    assert!(diff_cpu < 5e-3, "Dense full_gpu vs full_cpu avvik (FP16 GPU KV-cache): {}", diff_cpu);
    assert!(diff_hyb < 5e-3, "Dense full_gpu vs hybrid_split avvik: {}", diff_hyb);
    let _ = std::fs::remove_file(&path_dense);

    // 2. Test Gemma 4 MoE (8 eksperter, top-4) med:
    //    - Full GPU (batched Shared MLP + 4 eksperter i 1 CUDA-kall)
    //    - Full CPU (2-barriere fusjonert multi-ekspert CPU-motor)
    //    - Hybrid MoE-splitt: lag 0 Full GPU, lag 1 Shared MLP + 4/8 eksperter på GPU + 4/8 eksperter på CPU
    //      (tester ekte asynkron GPU+CPU overlapp i samme lag!)
    let path_moe = std::env::temp_dir().join("test_gemma4_hybrid_moe.gguf");
    {
        let mut b = MiniGgufBuilder::new();
        let n_vocab = 16usize;
        let n_embd = 64usize;
        let n_ff = 64usize;
        let n_ff_exp = 32usize;
        let n_expert = 8usize;
        let n_layers = 2usize;

        b.kv("general.architecture", KvOut::Str("gemma4".into()));
        b.kv("general.name", KvOut::Str("Gemma-4-26B-A4B-Hybrid".into()));
        b.kv("gemma4.block_count", KvOut::U32(n_layers as u32));
        b.kv("gemma4.context_length", KvOut::U32(8192));
        b.kv("gemma4.embedding_length", KvOut::U32(n_embd as u32));
        b.kv("gemma4.feed_forward_length", KvOut::U32(n_ff as u32));
        b.kv("gemma4.attention.head_count", KvOut::U32(2));
        b.kv("gemma4.attention.head_count_kv", KvOut::U32Arr(vec![2, 1]));
        b.kv("gemma4.attention.key_length", KvOut::U32(32));
        b.kv("gemma4.attention.value_length", KvOut::U32(32));
        b.kv("gemma4.attention.key_length_swa", KvOut::U32(16));
        b.kv("gemma4.attention.value_length_swa", KvOut::U32(16));
        b.kv("gemma4.rope.dimension_count", KvOut::U32(32));
        b.kv("gemma4.rope.dimension_count_swa", KvOut::U32(16));
        b.kv("gemma4.rope.freq_base", KvOut::F32(1_000_000.0));
        b.kv("gemma4.rope.freq_base_swa", KvOut::F32(10_000.0));
        b.kv("gemma4.attention.layer_norm_rms_epsilon", KvOut::F32(1e-6));
        b.kv("gemma4.attention.sliding_window", KvOut::U32(8));
        b.kv("gemma4.attention.sliding_window_pattern", KvOut::BoolArr(vec![true, false]));
        b.kv("gemma4.attention.shared_kv_layers", KvOut::U32(0));
        b.kv("gemma4.embedding_length_per_layer_input", KvOut::U32(0));
        b.kv("gemma4.expert_count", KvOut::U32(n_expert as u32));
        b.kv("gemma4.expert_used_count", KvOut::U32(4));
        b.kv("gemma4.expert_feed_forward_length", KvOut::U32(n_ff_exp as u32));
        b.kv("gemma4.final_logit_softcapping", KvOut::F32(30.0));

        b.tensor_f32("token_embd.weight", vec![n_embd as u64, n_vocab as u64], pseudo_weights(n_embd * n_vocab, 201, 0.2));
        b.tensor_f32("output_norm.weight", vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32("rope_freqs.weight", vec![16], vec![1.0; 16]);

        for il in 0..n_layers {
            let p = format!("blk.{}", il);
            let is_swa = il == 0;
            let hd = if is_swa { 16 } else { 32 };
            let n_kv = if is_swa { 2 } else { 1 };
            let s = (il as u64 + 20) * 100;

            b.tensor_f32(&format!("{}.attn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.attn_q.weight", p), vec![n_embd as u64, (2 * hd) as u64], pseudo_weights(n_embd * 2 * hd, s + 1, 0.15));
            b.tensor_f32(&format!("{}.attn_k.weight", p), vec![n_embd as u64, (n_kv * hd) as u64], pseudo_weights(n_embd * n_kv * hd, s + 2, 0.15));
            if is_swa {
                b.tensor_f32(&format!("{}.attn_v.weight", p), vec![n_embd as u64, (n_kv * hd) as u64], pseudo_weights(n_embd * n_kv * hd, s + 3, 0.15));
            }
            b.tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![hd as u64], vec![1.0; hd]);
            b.tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![hd as u64], vec![1.0; hd]);
            b.tensor_f32(&format!("{}.attn_output.weight", p), vec![(2 * hd) as u64, n_embd as u64], pseudo_weights(2 * hd * n_embd, s + 4, 0.15));
            b.tensor_f32(&format!("{}.post_attention_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);

            b.tensor_f32(&format!("{}.ffn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.ffn_gate.weight", p), vec![n_embd as u64, n_ff as u64], pseudo_weights(n_embd * n_ff, s + 5, 0.15));
            b.tensor_f32(&format!("{}.ffn_up.weight", p), vec![n_embd as u64, n_ff as u64], pseudo_weights(n_embd * n_ff, s + 6, 0.15));
            b.tensor_f32(&format!("{}.ffn_down.weight", p), vec![n_ff as u64, n_embd as u64], pseudo_weights(n_ff * n_embd, s + 7, 0.15));
            b.tensor_f32(&format!("{}.post_ffw_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);

            b.tensor_f32(&format!("{}.ffn_gate_inp.weight", p), vec![n_embd as u64, n_expert as u64], pseudo_weights(n_embd * n_expert, s + 8, 0.2));
            b.tensor_f32(&format!("{}.ffn_gate_inp.scale", p), vec![n_embd as u64], vec![1.1; n_embd]);
            b.tensor_f32(&format!("{}.pre_ffw_norm_2.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.post_ffw_norm_1.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.post_ffw_norm_2.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(
                &format!("{}.ffn_gate_up_exps.weight", p),
                vec![n_embd as u64, (2 * n_ff_exp) as u64, n_expert as u64],
                pseudo_weights(n_embd * 2 * n_ff_exp * n_expert, s + 9, 0.15),
            );
            b.tensor_f32(
                &format!("{}.ffn_down_exps.weight", p),
                vec![n_ff_exp as u64, n_embd as u64, n_expert as u64],
                pseudo_weights(n_ff_exp * n_embd * n_expert, s + 10, 0.15),
            );
            b.tensor_f32(&format!("{}.ffn_down_exps.scale", p), vec![n_expert as u64], vec![0.9, 1.0, 1.1, 0.95, 1.05, 0.85, 1.0, 0.98]);
            b.tensor_f32(&format!("{}.layer_output_scale.weight", p), vec![1], vec![0.92]);
        }
        b.write_to(&path_moe);
    }

    let gguf_moe = GgufModelFile::open(&path_moe).expect("open hybrid moe");
    let mut eng_moe = Gemma4NativeEngine::from_gguf(&gguf_moe).expect("load hybrid moe");

    let moe_gpu = run_seq(&mut eng_moe);

    eng_moe.force_split_for_test(0, false, None, false);
    let moe_cpu = run_seq(&mut eng_moe);

    // Lag 0 full GPU, Lag 1 Shared MLP på GPU + 4/8 eksperter på GPU + 4/8 eksperter på CPU (asynkron overlapp!)
    eng_moe.force_split_for_test(1, false, Some((1, 4)), true);
    let moe_hybrid = run_seq(&mut eng_moe);

    // Lag 0+1 Shared MLP på GPU, 0 eksperter i Lag 1 på GPU (all 4 active experts CPU overlappet med GPU Shared MLP!)
    eng_moe.force_split_for_test(1, false, Some((1, 0)), true);
    let moe_shared_gpu_exps_cpu = run_seq(&mut eng_moe);

    for (label, cand) in [
        ("full_cpu", &moe_cpu),
        ("partial_4of8_gpu_exps", &moe_hybrid),
        ("shared_gpu_exps_cpu", &moe_shared_gpu_exps_cpu),
    ] {
        let diff = moe_gpu
            .iter()
            .zip(cand.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("Gemma 4 MoE split-verifisering (full_gpu vs {}): max_diff={:.6}", label, diff);
        assert!(diff < 1e-3, "Gemma 4 MoE avvik for {}: {}", label, diff);
    }
    let _ = std::fs::remove_file(&path_moe);
}

#[test]
fn test_gemma4_cpu_quant_throughput_benchmark() {
    // Reell Gemma 4 12B / 26B-A4B dimensjons-benchmark på lokal CPU (AVX2+FMA+F16C 2-row kjerner)
    let n_embd = 3840usize;
    let ffn_inter = 15360usize;
    let x: Vec<f32> = (0..n_embd).map(|i| (((i * 19) % 97) as f32 - 48.0) * 0.01).collect();
    let gov = crate::hardware::ResourceGovernor::new();

    for (name, dtype) in [
        ("Q4_K (Gemma 4 12B Q4_K_M)", GgmlDType::Q4K),
        ("Q4_0 (Gemma 4 QAT q4_0)", GgmlDType::Q4_0),
        ("Q5_1 (Gemma 4 26B UD-Q4_K_M)", GgmlDType::Q5_1),
        ("Q6_K (Gemma 4 output/down)", GgmlDType::Q6K),
    ] {
        let w = make_deterministic_quant_matrix(dtype, ffn_inter, n_embd);
        let bytes_mb = w.len() as f64 / (1024.0 * 1024.0);
        // Warmup
        let _ = gov.run_in_optimal_pool(crate::hardware::ResourceLevel::OptimalSubMax, || {
            matmul_cpu_raw(&w, dtype, &x, 1, ffn_inter, n_embd).unwrap()
        });
        let iters = 8usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = gov.run_in_optimal_pool(crate::hardware::ResourceLevel::OptimalSubMax, || {
                matmul_cpu_raw(&w, dtype, &x, 1, ffn_inter, n_embd).unwrap()
            });
        }
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let gbps = (w.len() as f64 / 1e9) / (dt_ms / 1000.0);
        println!(
            "BENCH CPU 1-tok [{}x{}] {}: {:.2} ms ({:.1} MB, effektiv båndbredde {:.1} GB/s)",
            ffn_inter, n_embd, name, dt_ms, bytes_mb, gbps
        );
    }
}

#[test]
fn test_latex_math_parser_blocks_and_2d_rendering() {
    use crate::math_render::{
        install_math_fonts, latex_to_unicode, needs_2d_rendering, parse_latex_math,
        parse_message_blocks, render_chat_message, InlineSpan, MathNode, MessageBlock,
    };

    // 1. Brukerens nøyaktige eksempel: $$\int \frac{1}{x} \, dx = \ln|x| + C$$
    let sample = "Den ubestemte integralen er:\n\n$$\\int \\frac{1}{x} \\, dx = \\ln|x| + C$$\n\nder $C \\in \\mathbb{R}$ er en konstant.";
    let blocks = parse_message_blocks(sample);
    assert_eq!(blocks.len(), 3, "Forventet 3 blokker (tekst, display-matte, tekst), fikk {:?}", blocks);
    match &blocks[1] {
        MessageBlock::DisplayMath { raw_latex } => {
            assert_eq!(raw_latex, r"\int \frac{1}{x} \, dx = \ln|x| + C");
            let ast = parse_latex_math(raw_latex);
            assert!(needs_2d_rendering(&ast), "Integral + brøk skal tegnes i ekte 2D!");
            if let MathNode::Row(ref items) = ast {
                assert!(matches!(&items[0], MathNode::BigOp { symbol, .. } if symbol == "∫"));
                assert!(matches!(&items[1], MathNode::Frac { draw_bar: true, .. }));
            } else {
                panic!("Forventet MathNode::Row, fikk {:?}", ast);
            }
            let uni = latex_to_unicode(raw_latex);
            assert!(uni.contains('∫') && uni.contains("ln") && uni.contains("|x|") && uni.contains('C'));
        }
        other => panic!("Forventet DisplayMath, fikk {:?}", other),
    }

    // Inline matte i avsnitt 3
    if let MessageBlock::Paragraph(ref spans) = blocks[2] {
        assert!(spans.iter().any(|s| matches!(s, InlineSpan::InlineMath { raw_latex } if raw_latex == r"C \in \mathbb{R}")));
    } else {
        panic!("Forventet Paragraph i blokk 2");
    }

    // 2. Valuta ($50 og $100), kodeblokker (```) og uferdig strømming må IKKE ødelegges!
    let currency = "Prisen er $50 eller $100, eller $5–$10 i rabatt.";
    let c_blocks = parse_message_blocks(currency);
    assert_eq!(c_blocks.len(), 1);
    if let MessageBlock::Paragraph(ref spans) = c_blocks[0] {
        assert!(!spans.iter().any(|s| matches!(s, InlineSpan::InlineMath { .. })), "Valuta ble feiltolket som matte: {:?}", spans);
    }

    let code_msg = "Her er bash:\n```bash\necho $$ $HOME\n```\nOg formelen \\[\\sum_{i=1}^{n} i = \\frac{n(n+1)}{2}\\]";
    let cb = parse_message_blocks(code_msg);
    assert!(cb.iter().any(|b| matches!(b, MessageBlock::CodeBlock { lang, code } if lang == "bash" && code.contains("$HOME"))));
    assert!(cb.iter().any(|b| matches!(b, MessageBlock::DisplayMath { raw_latex } if raw_latex.contains(r"\sum_{i=1}^{n}"))));

    let streaming_unclosed = "Utregning: $$\\int \\frac{1}{";
    let st_blocks = parse_message_blocks(streaming_unclosed);
    assert_eq!(st_blocks.len(), 1);
    assert!(matches!(st_blocks[0], MessageBlock::Paragraph(_)));

    // 3. Avanserte matteuttrykk (andregradsformel, sum, grenseverdi, matrise, cases, greske symboler)
    let quad = parse_latex_math(r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}");
    assert!(needs_2d_rendering(&quad));
    let quad_u = latex_to_unicode(r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}");
    assert!(quad_u.contains('±') && quad_u.contains('√') && quad_u.contains('²'));

    let sum_ast = parse_latex_math(r"\sum_{i=1}^{n} i^2");
    assert!(matches!(
        sum_ast,
        MathNode::Row(ref v) if matches!(v[0], MathNode::Scripts { limits_above_below: true, .. })
    ));

    let lim_ast = parse_latex_math(r"\lim_{x \to 0} \frac{\sin x}{x} = 1");
    assert!(needs_2d_rendering(&lim_ast));
    assert!(latex_to_unicode(r"\forall x \in \mathbb{R}, \alpha \le \beta \implies x^2 \ge 0")
        .contains("∀"));
    let mat_ast = parse_latex_math(r"f(x) = \begin{cases} x^2 & x \ge 0 \\ -x & x < 0 \end{cases}");
    assert!(needs_2d_rendering(&mat_ast));

    // 4. Headless egui 2D-paint røyktest (både render_math=true OG render_math=false!)
    let ctx = eframe::egui::Context::default();
    install_math_fonts(&ctx);
    let rich_msg = "### Forklaring\n\nHer er en test:\n\n$$\\int \\frac{1}{x} \\, dx = \\ln|x| + C$$\n\nRadien er $\\frac{s\\sqrt{2}}{2}$ . Det betyr at $R > \\frac{s\\sqrt{2}}{2}$ eller $2R > s\\sqrt{2}$ .\n\n```python\ndef solve():\n    # En kommentar\n    return 42\n```\n\n\\[\\sum_{k=1}^{n} \\frac{1}{k^2} = \\frac{\\pi^2}{6}\\]\n\n$$f(x) = \\begin{cases} x^2 & x \\ge 0 \\\\ -x & x < 0 \\end{cases}$$";

    let out_math = ctx.run(eframe::egui::RawInput::default(), |ctx| {
        eframe::egui::CentralPanel::default().show(ctx, |ui| {
            render_chat_message(ui, rich_msg, true, None, 1);
        });
    });
    assert!(
        !out_math.shapes.is_empty(),
        "Forventet tegnede 2D matte-former når render_math=true"
    );

    let out_raw = ctx.run(eframe::egui::RawInput::default(), |ctx| {
        eframe::egui::CentralPanel::default().show(ctx, |ui| {
            render_chat_message(ui, rich_msg, false, None, 2);
        });
    });
    assert!(
        !out_raw.shapes.is_empty(),
        "Forventet rå tekst-rendering når render_math=false"
    );

    // Hjelper som traverserer nøstede Shape::Vec rekursivt slik at vi inspiserer alle tegnede former
    fn flatten_shapes<'a>(
        shape: &'a eframe::egui::epaint::Shape,
        out: &mut Vec<&'a eframe::egui::epaint::Shape>,
    ) {
        match shape {
            eframe::egui::epaint::Shape::Vec(v) => {
                for s in v {
                    flatten_shapes(s, out);
                }
            }
            other => out.push(other),
        }
    }

    // 5. Verifiser at display-matte er 100 % RAMMELØS (ingen firkant/ramme rundt!)
    let mut disp_input = eframe::egui::RawInput::default();
    disp_input.screen_rect = Some(eframe::egui::Rect::from_min_size(
        eframe::egui::Pos2::ZERO,
        eframe::egui::Vec2::new(900.0, 300.0),
    ));
    let out_disp = ctx.run(disp_input, |ctx| {
        eframe::egui::CentralPanel::default()
            .frame(eframe::egui::Frame::none())
            .show(ctx, |ui| {
                crate::math_render::render_display_math_block(
                    ui,
                    r"\int \frac{1}{x} \, dx = \ln|x| + C",
                    77,
                );
            });
    });
    let mut disp_shapes = Vec::new();
    for clipped in &out_disp.shapes {
        flatten_shapes(&clipped.shape, &mut disp_shapes);
    }
    let disp_visible_rects: Vec<_> = disp_shapes
        .iter()
        .filter_map(|s| match s {
            eframe::egui::epaint::Shape::Rect(r)
                if r.fill != eframe::egui::Color32::TRANSPARENT
                    || (r.stroke.width > 0.0
                        && r.stroke.color != eframe::egui::Color32::TRANSPARENT) =>
            {
                Some(r)
            }
            _ => None,
        })
        .collect();
    let disp_has_text = disp_shapes
        .iter()
        .any(|s| matches!(s, eframe::egui::epaint::Shape::Text(_)));
    assert!(disp_has_text, "Display-matte må tegne tekst-glypher");
    assert!(
        disp_visible_rects.is_empty(),
        "Display-matte skal IKKE tegne noen synlig firkant/ramme rundt formelen! Fant: {:?}",
        disp_visible_rects
    );

    // 6. Verifiser eksakt grunnlinje-justering mellom brødtekst, punktum og inline 2D-matte!
    let inline_line = "Det betyr at $R > \\frac{s\\sqrt{2}}{2}$ eller $2R > s\\sqrt{2}$ .";
    let mut raw_input = eframe::egui::RawInput::default();
    raw_input.screen_rect = Some(eframe::egui::Rect::from_min_size(
        eframe::egui::Pos2::ZERO,
        eframe::egui::Vec2::new(900.0, 300.0),
    ));
    let out_align = ctx.run(raw_input, |ctx| {
        eframe::egui::CentralPanel::default()
            .frame(eframe::egui::Frame::none())
            .show(ctx, |ui| {
                ui.set_min_width(820.0);
                ui.set_max_width(820.0);
                render_chat_message(ui, inline_line, true, None, 99);
            });
    });

    let mut align_shapes = Vec::new();
    for clipped in &out_align.shapes {
        flatten_shapes(&clipped.shape, &mut align_shapes);
    }
    let mut prose_baseline: Option<f32> = None;
    let mut eller_baseline: Option<f32> = None;
    let mut dot_baseline: Option<f32> = None;
    let mut math_r_baseline: Option<f32> = None;
    let mut all_text_debug = Vec::new();
    for shape in &align_shapes {
        if let eframe::egui::epaint::Shape::Text(ts) = shape {
            let txt = ts.galley.text();
            let base_y = ts.pos.y
                + ts.galley
                    .rows
                    .first()
                    .and_then(|r| r.glyphs.first())
                    .map(|g| g.pos.y)
                    .unwrap_or(0.0);
            all_text_debug.push(format!("({:?}, y={:.2})", txt, base_y));
            if txt.contains("Det betyr at") {
                prose_baseline = Some(base_y);
            } else if txt.contains("eller") {
                eller_baseline = Some(base_y);
            } else if txt.trim() == "." {
                dot_baseline = Some(base_y);
            } else if txt == "𝑅" || txt == "R" {
                math_r_baseline = Some(base_y);
            }
        }
    }
    let pb = prose_baseline.unwrap_or_else(|| panic!("Fant ikke 'Det betyr at' i {:?}", all_text_debug));
    let eb = eller_baseline.unwrap_or_else(|| panic!("Fant ikke 'eller' i {:?}", all_text_debug));
    let db = dot_baseline.unwrap_or_else(|| panic!("Fant ikke avsluttende punktum '.' i {:?}", all_text_debug));
    let rb = math_r_baseline.unwrap_or_else(|| panic!("Fant ikke matte-variabel 'R' i {:?}", all_text_debug));
    println!(
        "BASELINE VERIFISERT: prose={:.2}, eller={:.2}, dot={:.2}, math_R={:.2} (max avvik={:.2}px)",
        pb,
        eb,
        db,
        rb,
        (pb - eb).abs().max((pb - db).abs()).max((pb - rb).abs())
    );
    assert!(
        (pb - eb).abs() < 0.6 && (pb - db).abs() < 0.6 && (pb - rb).abs() < 0.6,
        "Grunnlinje-avvik mellom tekst og inline 2D-matte! prose={:.2}, eller={:.2}, dot={:.2}, R={:.2}",
        pb,
        eb,
        db,
        rb
    );

    // 7. Verifiser uferdig strømmende kodeblokk, has_latex_math og message_to_plain_text
    let streaming_code = "Løsning:\n```python\nimport sys\nprint(1)";
    let sc_blocks = parse_message_blocks(streaming_code);
    assert!(
        sc_blocks
            .iter()
            .any(|b| matches!(b, MessageBlock::CodeBlock { lang, code } if lang == "python" && code.contains("print(1)"))),
        "Uferdig strømmende kodeblokk skal rendres som CodeBlock: {:?}",
        sc_blocks
    );
    assert!(crate::math_render::has_latex_math(inline_line));
    assert!(!crate::math_render::has_latex_math("Vanlig tekst med $50 pris."));
    let plain = crate::math_render::message_to_plain_text("Svar: $2R > s\\sqrt{2}$");
    assert!(plain.contains("√") && !plain.contains("\\sqrt") && !plain.contains('$'));
}

#[test]
#[ignore]
fn bench_gpu_kernels_and_real_gguf_profile() {
    use crate::gpu::CudaEngine;
    use crate::inference::{GgmlDType, LocalLlm};
    use std::time::Instant;

    // 1. Mål faktisk GPU CUDA-båndbredde på RTX-kortet for nøkkel-kvantiseringer (1-token GEMV)
    if let Some(cuda) = CudaEngine::global() {
        let n = 15360usize;
        let k = 3840usize;
        let x: Vec<f32> = (0..k).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
        for &(dtype, name) in &[
            (GgmlDType::Q4_0, "Q4_0 (Gemma 4 QAT)"),
            (GgmlDType::Q4K, "Q4_K (Gemma 4 Q4_K_M)"),
            (GgmlDType::Q5_1, "Q5_1 (Gemma 4 26B)"),
            (GgmlDType::Q6K, "Q6_K (output/down)"),
            (GgmlDType::Q8_0, "Q8_0"),
        ] {
            let row_bytes = (k / dtype.block_size()) * dtype.type_size();
            let w: Vec<u8> = (0..n * row_bytes).map(|i| (i.wrapping_mul(37) & 0xFF) as u8).collect();
            if let Some(buf) = cuda.try_upload_weight(&w, dtype) {
                let mut out = vec![0.0f32; n];
                // Warmup
                for _ in 0..3 {
                    let _ = cuda.matmul_batched_offset_into(&buf, 0, &x, &mut out, 1, n, k);
                }
                let iters = 25;
                let t0 = Instant::now();
                for _ in 0..iters {
                    let ok = cuda.matmul_batched_offset_into(&buf, 0, &x, &mut out, 1, n, k);
                    assert!(ok);
                }
                let dt_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
                let gbps = (w.len() as f64 / 1e9) / (dt_ms / 1000.0);
                println!(
                    "BENCH GPU 1-tok [{}x{}] {:22}: {:.3} ms ({:.1} MB, effektiv {:.1} GB/s)",
                    n, k, name, dt_ms, w.len() as f64 / 1e6, gbps
                );
            }
        }
        // Sjekk også ffn_down-formen [3840 x 15360] Q4_0!
        {
            let (dn, dk) = (3840usize, 15360usize);
            let xd: Vec<f32> = (0..dk).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
            let rb = (dk / 32) * 18;
            let wd: Vec<u8> = (0..dn * rb).map(|i| (i.wrapping_mul(37) & 0xFF) as u8).collect();
            if let Some(buf) = cuda.try_upload_weight(&wd, GgmlDType::Q4_0) {
                let mut out = vec![0.0f32; dn];
                for _ in 0..3 { let _ = cuda.matmul_batched_offset_into(&buf, 0, &xd, &mut out, 1, dn, dk); }
                let t0 = Instant::now();
                for _ in 0..25 { let _ = cuda.matmul_batched_offset_into(&buf, 0, &xd, &mut out, 1, dn, dk); }
                let dt_ms = t0.elapsed().as_secs_f64() * 1000.0 / 25.0;
                println!(
                    "BENCH GPU 1-tok [{}x{}] Q4_0 (ffn_down)       : {:.3} ms ({:.1} MB, effektiv {:.1} GB/s)",
                    dn, dk, dt_ms, wd.len() as f64 / 1e6, (wd.len() as f64 / 1e9) / (dt_ms / 1000.0)
                );
            }
        }
    }

    // 2. Hvis BENCH_GGUF er satt, kjør ekte ende-til-ende dekodings-benchmark på modellen!
    if let Ok(path_str) = std::env::var("BENCH_GGUF") {
        let p = std::path::Path::new(&path_str);
        if p.exists() {
            let t_load = Instant::now();
            let mut llm = LocalLlm::load_optional_tokenizer(p, None).expect("load bench gguf");
            println!(
                "Lastet {} på {:.2}s | hybrid: {:?} | VRAM tel: {:?} | safe_extra_mb: {:.0}",
                llm.model_name,
                t_load.elapsed().as_secs_f64(),
                llm.get_hybrid_status(),
                crate::gpu::query_gpu_telemetry(),
                CudaEngine::global().map(|c| c.safe_allocatable_bytes() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0)
            );
            let hist = vec![crate::chat_template::ChatMessage {
                role: "user".to_string(),
                content: "Forklar kort hva integrasjon er i matematikk.".to_string(),
            }];
            let ans = llm
                .generate_messages_with_callback_and_status(
                    "Svar kort på norsk.",
                    true,
                    &hist,
                    64,
                    0.0,
                    0.95,
                    None,
                    |_| {},
                    |_| true,
                )
                .expect("bench generate");
            println!(
                "REAL MODEL BENCH (turn 1): {} | sample output: {:?}",
                llm.last_stats.format_badge(),
                &ans[..ans.len().min(120)]
            );
            let hist2 = vec![
                hist[0].clone(),
                crate::chat_template::ChatMessage {
                    role: "assistant".to_string(),
                    content: ans.clone(),
                },
                crate::chat_template::ChatMessage {
                    role: "user".to_string(),
                    content: "Gi et veldig kort eksempel.".to_string(),
                },
            ];
            let ans2 = llm
                .generate_messages_with_callback_and_status(
                    "Svar kort på norsk.",
                    true,
                    &hist2,
                    64,
                    0.0,
                    0.95,
                    None,
                    |_| {},
                    |_| true,
                )
                .expect("bench generate turn 2");
            println!(
                "REAL MODEL BENCH (turn 2, KV reuse): {} | sample output: {:?}",
                llm.last_stats.format_badge(),
                &ans2[..ans2.len().min(120)]
            );
        }
    }
}

#[test]
#[ignore]
fn repro_gemma4_long_generation_past_256() {
    use crate::inference::LocalLlm;
    let path_str = std::env::var("BENCH_GGUF").expect("BENCH_GGUF må settes");
    let mut llm = LocalLlm::load_optional_tokenizer(std::path::Path::new(&path_str), None)
        .expect("load gguf");
    let kattis_prompt = "Løs denne Kattis-oppgaven (Boat Parts) i Python på norsk med forklaring:\n\
        Boating season is over for this year, and Paradox has been replacing parts on his boat.\n\
        He has P parts on his boat. The boating season lasted N days. On each day i, Paradox bought\n\
        a single part w_i to replace that part on his boat. He wants to know on which day he had\n\
        replaced all the parts from the previous season, or print 'paradox avoided' if he never\n\
        replaced all P parts. Input: first line contains P and N (1 <= P <= N <= 1000). Next N\n\
        lines contain one word each, the part replaced on day i. Output: the first day on which all\n\
        P distinct parts have been replaced, or 'paradox avoided'.\n\
        Sample Input 1:\n3 5\noar\nkeel\noar\nmast\nkeel\nSample Output 1:\n4\n\
        Forklar tankegangen nøye først og skriv deretter komplett Python-kode med kommentarer.";
    let hist = vec![crate::chat_template::ChatMessage {
        role: "user".to_string(),
        content: kattis_prompt.to_string(),
    }];
    let ans = llm
        .generate_messages_with_callback_and_status(
            "Du er en hjelpsom programmeringsassistent som svarer på norsk.",
            false,
            &hist,
            400,
            0.2,
            0.95,
            None,
            |_| {},
            |_| true,
        )
        .expect("long generate");
    println!("LONG GEN STATS: {}", llm.last_stats.format_badge());
    println!("LONG GEN OUTPUT:\n{}", ans);
    assert!(
        !ans.contains("våpen våpen") && !ans.contains("skal vil bør kan"),
        "Genereringen degenererte!"
    );
}

#[test]
fn test_chat_db_multi_thread_and_crash_recovery() {
    use crate::chat_db::{ChatDatabase, MessageStatus};

    let tmp_path = std::env::temp_dir().join(format!(
        "hf_assistant_test_db_{}.sqlite",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tmp_path);

    let db = ChatDatabase::open_at(&tmp_path).expect("open temp sqlite db");

    // Tråd 1: fullført samtale (skal IKKE få oppsummering ved oppstart!)
    let t1 = db
        .create_thread("Matteoppgave", "Svar kort.", "Gemma 4 E4B")
        .expect("create t1");
    db.append_message(t1, "Du", "Hva er integralet av 1/x?", MessageStatus::Completed)
        .unwrap();
    db.append_message(
        t1,
        "Modell",
        "$$\\int \\frac{1}{x} \\, dx = \\ln|x| + C$$",
        MessageStatus::Completed,
    )
    .unwrap();

    // Tråd 2: simulert krasj midt i generering (status = 'streaming')
    let t2 = db
        .create_thread("Python-algoritme", "Svar presist.", "Gemma 4 12B")
        .expect("create t2");
    db.append_message(
        t2,
        "Du",
        "Skriv Python-kode for 0 <= N <= 1000000.",
        MessageStatus::Completed,
    )
    .unwrap();
    db.append_message(
        t2,
        "Modell",
        "💭 Tenker:\nVi må bruke O(N log N) sortering.\n---\n```python\ndef solve():\n    n = int(input())",
        MessageStatus::Streaming,
    )
    .unwrap();

    // Verifiser at tråder holdes helt adskilt + søk fungerer
    assert_eq!(db.load_messages(t1).unwrap().len(), 2);
    assert_eq!(db.load_messages(t2).unwrap().len(), 2);
    let filtered = db.list_threads(Some("Python")).unwrap();
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].id, t2);

    // Simuler omstart og krasj-gjenoppretting
    let recovered = db.recover_interrupted_on_startup(8192).unwrap();
    assert_eq!(recovered.len(), 1);
    assert_eq!(recovered[0].0, t2);

    // Tråd 1 er urørt og fullført (ingen oppsummering!)
    let t1_msgs = db.load_messages(t1).unwrap();
    assert_eq!(t1_msgs.len(), 2);
    assert!(!t1_msgs.iter().any(|m| m.status == MessageStatus::Summary));

    // Tråd 2 er merket avbrutt og har nå oppsummering som SISTE melding
    let t2_msgs = db.load_messages(t2).unwrap();
    assert_eq!(t2_msgs.len(), 3);
    assert_eq!(t2_msgs[1].status, MessageStatus::Interrupted);
    assert_eq!(t2_msgs[2].status, MessageStatus::Summary);
    assert_eq!(t2_msgs[2].sender, "Oppsummering");
    assert!(
        t2_msgs[2].content.contains("def solve()"),
        "Oppsummeringen bør bevare kodesignatur: {}",
        t2_msgs[2].content
    );

    let threads_after = db.list_threads(None).unwrap();
    let row_t1 = threads_after.iter().find(|r| r.id == t1).unwrap();
    let row_t2 = threads_after.iter().find(|r| r.id == t2).unwrap();
    assert!(!row_t1.interrupted);
    assert!(row_t2.interrupted);
    assert!(row_t2.summary_budget_tokens >= 48);

    // Test omdøping og sletting
    db.rename_thread(t1, "Integrasjon av 1/x").unwrap();
    assert_eq!(
        db.list_threads(Some("Integrasjon")).unwrap()[0].title,
        "Integrasjon av 1/x"
    );
    db.delete_thread(t1).unwrap();
    assert_eq!(db.list_threads(None).unwrap().len(), 1);

    drop(db);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn test_summary_budget_algorithm_scaling_and_conditional_need() {
    use crate::chat_db::{compute_summary_budget, MessageStatus, StoredMessage, SummarySizingContext};

    let mk = |sender: &str, content: &str| StoredMessage {
        id: 1,
        thread_id: 1,
        seq: 1,
        sender: sender.to_string(),
        content: content.to_string(),
        status: MessageStatus::Completed,
        estimated_tokens: 0,
        created_at: 0,
        updated_at: 0,
    };

    let ctx_done = SummarySizingContext {
        effective_ctx_limit: 8192,
        max_gen_tokens: 1024,
        is_hybrid_cpu_heavy: false,
        is_interrupted: false,
        active_model_name: "Gemma 4".to_string(),
    };

    // Tom tråd -> baseline 48 tokens, ingen oppsummering nødvendig
    let b_empty = compute_summary_budget(&[], &ctx_done);
    assert_eq!(b_empty.target_tokens, 48);
    assert!(!b_empty.summary_needed_now);

    // Kort vs lang tråd -> monoton sublineær vekst
    let short_msgs = vec![
        mk("Du", "Hva er hovedstaden i Norge?"),
        mk("Modell", "Hovedstaden i Norge er Oslo."),
    ];
    let long_prose = "Dette er en lengre forklaring om algoritmer, datastrukturer og dynamisk programmering. ".repeat(40);
    let long_msgs = vec![
        mk("Du", "Forklar dynamisk programmering grundig."),
        mk("Modell", &long_prose),
    ];
    let b_short = compute_summary_budget(&short_msgs, &ctx_done);
    let b_long = compute_summary_budget(&long_msgs, &ctx_done);
    assert!(b_long.target_tokens > b_short.target_tokens);
    assert!(!b_long.summary_needed_now);

    // Avbrutt midt i kodeblokk + matte + resonnering -> anker-bonus + summary_needed_now = true
    let interrupted_msgs = vec![
        mk("Du", "Løs oppgaven der $0 \\le N \\le 10^6$ og $\\int_0^1 x^2 dx$."),
        mk(
            "Modell",
            "💭 Tenker:\nVi sorterer først og bruker to pekere.\n---\n```python\ndef solve(n):\n    ans = 0\n    for i in range(n):\n        ans += i",
        ),
    ];
    let mut ctx_interrupted = ctx_done.clone();
    ctx_interrupted.is_interrupted = true;
    let b_inter = compute_summary_budget(&interrupted_msgs, &ctx_interrupted);
    assert!(b_inter.summary_needed_now);
    assert_eq!(b_inter.unclosed_anchor_bonus, 55);
    assert!(b_inter.code_tokens > 0);
    assert!(b_inter.math_tokens > 0);
    assert!(b_inter.thought_tokens > 0);
    assert!(b_inter.target_tokens <= (8192 * 24) / 100);

    // Hybrid CPU-tung skalering reduserer målbudsjettet for raskere prefill ved gjenopptakelse
    let mut ctx_hybrid = ctx_interrupted.clone();
    ctx_hybrid.is_hybrid_cpu_heavy = true;
    let b_hybrid = compute_summary_budget(&interrupted_msgs, &ctx_hybrid);
    assert!(b_hybrid.target_tokens <= b_inter.target_tokens);
}

#[test]
fn test_extractive_summary_and_resume_context_safety() {
    use crate::chat_db::{
        build_extractive_interruption_summary, build_resume_messages, compute_summary_budget,
        estimate_tokens, fit_messages_to_context_budget, MessageStatus, StoredMessage,
        SummarySizingContext,
    };
    use crate::chat_template::ChatMessage;

    let mk = |id: i64, sender: &str, content: &str, status: MessageStatus| StoredMessage {
        id,
        thread_id: 7,
        seq: id,
        sender: sender.to_string(),
        content: content.to_string(),
        status,
        estimated_tokens: estimate_tokens(content),
        created_at: 0,
        updated_at: 0,
    };

    let msgs = vec![
        mk(
            1,
            "Du",
            "Lag Python-løsning for grensene 0 <= N <= 1000000 og 1 <= K <= 1000000.",
            MessageStatus::Completed,
        ),
        mk(
            2,
            "Modell",
            "💭 Tenker:\nSjekk kompleksitet O(N log N).\n---\n```python\ndef solve(n, k):\n    arr = sorted(range(n))\n    return arr",
            MessageStatus::Interrupted,
        ),
    ];

    let ctx = SummarySizingContext {
        effective_ctx_limit: 4096,
        max_gen_tokens: 512,
        is_hybrid_cpu_heavy: false,
        is_interrupted: true,
        active_model_name: "Gemma 4".to_string(),
    };
    let budget = compute_summary_budget(&msgs, &ctx);
    let summary = build_extractive_interruption_summary(&msgs, &budget, "avbrutt av bruker");
    assert!(summary.contains("Oppsummering ved avbrudd"));
    assert!(summary.contains("def solve(n, k)"));
    let summary_words = summary.split_whitespace().count();
    let max_words = ((budget.max_tokens as f64) * 0.85).ceil() as usize + 12;
    assert!(
        summary_words <= max_words,
        "Oppsummering oversteg budsjett: {} ord > maks {}",
        summary_words,
        max_words
    );

    let resume_msgs = build_resume_messages(&msgs, Some(&summary), 2048, 512);
    assert!(!resume_msgs.is_empty());
    assert_eq!(resume_msgs.last().unwrap().role, "user");
    assert!(resume_msgs.last().unwrap().content.contains("Fortsett"));

    // Verifiser at 40 lange turer alltid trimmes trygt under stram kontekstgrense (1024 tokens)
    let mut huge_history = Vec::new();
    for i in 0..40 {
        huge_history.push(ChatMessage {
            role: "user".to_string(),
            content: format!("Spørsmål {} med mye bakgrunnstekst: {}", i, "ord ".repeat(60)),
        });
        huge_history.push(ChatMessage {
            role: "assistant".to_string(),
            content: format!("Svar {} med detaljert analyse: {}", i, "tekst ".repeat(60)),
        });
    }
    let fitted = fit_messages_to_context_budget(
        &huge_history,
        "System prompt.",
        1024,
        256,
        Some("Kort oppsummering av tidligere turer."),
    );
    let total_est: usize = fitted.iter().map(|m| estimate_tokens(&m.content)).sum();
    assert!(
        total_est < 820,
        "Trimmet historikk overskred kontekstbudsjett: {} tokens",
        total_est
    );
}

#[test]
fn test_gemma4_thought_budget_guard_bounds() {
    use crate::inference::LocalLlm;

    // Liten max_tokens (128) -> må alltid sette av minst halvparten til synlig svar
    let b_small = LocalLlm::compute_gemma4_thought_budget(128, 100, 8192);
    assert!(b_small >= 64 && b_small < 128);

    // Normal max_tokens (800) -> ~65 % til tenking, >= 35 % reservert til slutt-svar
    let b_mid = LocalLlm::compute_gemma4_thought_budget(800, 200, 8192);
    assert!(b_mid <= 520 && b_mid >= 200);

    // Stor max_tokens (4096) -> hardt tak <= 2048 så Gemma 4 aldri spinner evig i tenkekanalen
    let b_big = LocalLlm::compute_gemma4_thought_budget(4096, 300, 8192);
    assert!(b_big <= 2048);

    // Nær kontekstgrensen -> krymper automatisk så det aldri krasjer/overskrider KV
    let b_near = LocalLlm::compute_gemma4_thought_budget(2048, 7800, 8192);
    assert!(b_near <= 200);
}

#[test]
fn test_deeply_nested_malformed_latex_no_stack_overflow() {
    use crate::math_render::{latex_to_unicode, needs_2d_rendering, parse_latex_math};

    // 200 nivåer dypt nøstet uferdig LaTeX (kan oppstå under kuttet/lang matte-resonnering)
    let mut pathological = String::new();
    for _ in 0..200 {
        pathological.push_str(r"\frac{1}{");
    }
    pathological.push('x');
    // Intensjonelt ubalanserte krøllparenteser + 200 \left(
    for _ in 0..200 {
        pathological.push_str(r"\left(");
    }
    let ast = parse_latex_math(&pathological);
    let _ = needs_2d_rendering(&ast);
    let uni = latex_to_unicode(&pathological);
    assert!(!uni.is_empty());
}

#[test]
fn test_python_code_detection_and_sample_input_extractor() {
    use crate::chat_db::{MessageStatus, StoredMessage};
    use crate::math_render::is_python_code_block;
    use crate::py_runner::extract_sample_input_from_messages;

    assert!(is_python_code_block("python", "print(1)"));
    assert!(is_python_code_block("python3", "x = 42"));
    assert!(is_python_code_block("py", "import sys"));
    assert!(is_python_code_block("", "def solve():\n    print(42)"));
    assert!(!is_python_code_block("rust", "fn main() {}"));
    assert!(!is_python_code_block("", "fn main() { println!(\"hi\"); }"));
    assert!(!is_python_code_block("", "#include <iostream>\nint main() {}"));

    let msgs = vec![StoredMessage {
        id: 1,
        thread_id: 1,
        seq: 1,
        sender: "Du".to_string(),
        content: "Sample Input 1          Sample Output 1\n5 200                   1\n4 4\n4 -4\n".to_string(),
        status: MessageStatus::Completed,
        estimated_tokens: 20,
        created_at: 0,
        updated_at: 0,
    }];
    let sample = extract_sample_input_from_messages(&msgs).expect("extract sample input");
    assert_eq!(sample, "5 200\n4 4\n4 -4");
}

#[test]
fn test_python_runner_with_stdin_and_cprofile_e2e() {
    use crate::py_runner::{
        detect_python3, format_run_result_for_chat, run_python_blocking, ProfileSortKey,
        PythonRunRequest,
    };

    if detect_python3().is_none() {
        return;
    }

    let code = r#"import sys

def compute_squares(n):
    return sum(i * i for i in range(1, n + 1))

def main():
    line = sys.stdin.readline().strip()
    n = int(line)
    print(f"RESULT={compute_squares(n)}")

if __name__ == "__main__":
    main()
"#;

    let res = run_python_blocking(PythonRunRequest {
        code: code.to_string(),
        stdin_input: "2500\n".to_string(),
        interactive_stdin: false,
        enable_cprofile: true,
        sort_key: ProfileSortKey::CumTime,
        top_rows: 15,
        timeout_secs: 15,
    });

    assert!(res.error_msg.is_none(), "error_msg: {:?}", res.error_msg);
    assert!(!res.timed_out && !res.cancelled);
    assert_eq!(res.exit_code, Some(0), "stderr: {}", res.stderr);
    // sum(1..=2500 of i^2) = 2500 * 2501 * 5001 / 6 = 5211458750
    assert!(
        res.stdout.contains("RESULT=5211458750"),
        "Uventet stdout: {:?}",
        res.stdout
    );
    assert!(res.profile_total_calls > 0, "cProfile skal rapportere kall");
    assert!(
        res.profile_table.contains("script.py") && res.profile_table.contains("compute_squares"),
        "cProfile-tabell mangler script.py/compute_squares:\n{}",
        res.profile_table
    );
    assert!(
        res.top_user_hotspot.is_some(),
        "Skal identifisere største brukerfunksjon"
    );

    let msg = format_run_result_for_chat(
        &res,
        "2500\n",
        true,
        true,
        true,
        "Optimaliser gjerne koden.",
    );
    assert!(msg.contains("Optimaliser gjerne koden."));
    assert!(msg.contains("RESULT=5211458750"));
    assert!(msg.contains("cProfile-profilering"));
}

#[test]
fn test_python_runner_exception_still_profiles_and_timeout_kills() {
    use crate::py_runner::{detect_python3, run_python_blocking, ProfileSortKey, PythonRunRequest};

    if detect_python3().is_none() {
        return;
    }

    // 1. Unntak skal gi ren script.py-traceback OG fortsatt produsere cProfile-tabell!
    let err_res = run_python_blocking(PythonRunRequest {
        code: "def boom():\n    raise ValueError('testfeil_123')\nboom()\n".to_string(),
        stdin_input: String::new(),
        interactive_stdin: false,
        enable_cprofile: true,
        sort_key: ProfileSortKey::CumTime,
        top_rows: 10,
        timeout_secs: 10,
    });
    assert_eq!(err_res.exit_code, Some(1));
    assert!(err_res.stderr.contains("ValueError: testfeil_123"));
    assert!(err_res.stderr.contains("script.py"));
    assert!(
        err_res.profile_total_calls > 0 && err_res.profile_table.contains("boom"),
        "cProfile skal lagres selv når skriptet kaster unntak!"
    );

    // 2. Timeout skal terminere prosessen kontrollert uten å henge
    let t0 = std::time::Instant::now();
    let to_res = run_python_blocking(PythonRunRequest {
        code: "import time\ntime.sleep(10)\n".to_string(),
        stdin_input: String::new(),
        interactive_stdin: false,
        enable_cprofile: false,
        sort_key: ProfileSortKey::CumTime,
        top_rows: 10,
        timeout_secs: 2,
    });
    assert!(to_res.timed_out);
    assert!(t0.elapsed().as_secs() < 6);
}

#[test]
fn test_prompt_box_height_growth_and_scroll_cap() {
    use crate::ui::compute_prompt_box_height;

    let max_h = 168.0;
    let h_empty = compute_prompt_box_height("", 700.0, max_h);
    let h_one = compute_prompt_box_height("Hei, løs oppgaven", 700.0, max_h);
    let h_three = compute_prompt_box_height("Linje 1\nLinje 2\nLinje 3", 700.0, max_h);
    let h_wrapped = compute_prompt_box_height(&"a".repeat(350), 700.0, max_h);
    let h_huge = compute_prompt_box_height(&"Linje\n".repeat(40), 700.0, max_h);

    assert_eq!(h_empty, 38.0);
    assert_eq!(h_one, 38.0);
    assert!(
        h_three > h_one && h_three < max_h,
        "3 linjer skal vokse mellom min og maks, fikk {}",
        h_three
    );
    assert!(
        h_wrapped > h_one && h_wrapped < max_h,
        "Lang innpakket linje uten \\n skal også vokse automatisk, fikk {}",
        h_wrapped
    );
    assert_eq!(
        h_huge, max_h,
        "Svært lang prompt skal låses til max_h slik at vertikal scroll overtar"
    );
}


#[test]
fn test_math_render_all_greek_and_multivariable_symbols() {
    use crate::math_render::{lookup_latex_symbol, parse_latex_math};

    let all_greek_cmds = [
        ("alpha", "α"), ("beta", "β"), ("gamma", "γ"), ("delta", "δ"), ("epsilon", "ϵ"),
        ("varepsilon", "ε"), ("zeta", "ζ"), ("eta", "η"), ("theta", "θ"), ("vartheta", "ϑ"),
        ("iota", "ι"), ("kappa", "κ"), ("varkappa", "ϰ"), ("lambda", "λ"), ("mu", "μ"),
        ("nu", "ν"), ("xi", "ξ"), ("omicron", "ο"), ("pi", "π"), ("varpi", "ϖ"),
        ("rho", "ρ"), ("varrho", "ϱ"), ("sigma", "σ"), ("varsigma", "ς"), ("tau", "τ"),
        ("upsilon", "υ"), ("phi", "ϕ"), ("varphi", "φ"), ("chi", "χ"), ("psi", "ψ"),
        ("omega", "ω"), ("digamma", "ϝ"),
        ("Alpha", "Α"), ("Beta", "Β"), ("Gamma", "Γ"), ("Delta", "Δ"), ("Epsilon", "Ε"),
        ("Zeta", "Ζ"), ("Eta", "Η"), ("Theta", "Θ"), ("Iota", "Ι"), ("Kappa", "Κ"),
        ("Lambda", "Λ"), ("Mu", "Μ"), ("Nu", "Ν"), ("Xi", "Ξ"), ("Omicron", "Ο"),
        ("Pi", "Π"), ("Rho", "Ρ"), ("Sigma", "Σ"), ("Tau", "Τ"), ("Upsilon", "Υ"),
        ("Phi", "Φ"), ("Chi", "Χ"), ("Psi", "Ψ"), ("Omega", "Ω"),
        ("varGamma", "Γ"), ("varDelta", "Δ"), ("varTheta", "Θ"), ("varLambda", "Λ"),
        ("varXi", "Ξ"), ("varPi", "Π"), ("varSigma", "Σ"), ("varUpsilon", "Υ"),
        ("varPhi", "Φ"), ("varPsi", "Ψ"), ("varOmega", "Ω"),
    ];
    for (cmd, expected) in all_greek_cmds {
        assert_eq!(
            lookup_latex_symbol(cmd),
            Some(expected),
            "Mangler gresk LaTeX-symbol \\{}",
            cmd
        );
    }

    let ast_gauss =
        parse_latex_math(r"\iiint_{E} (\nabla \cdot \vec{F}) \, dV = \oiint_{\partial E} \vec{F} \cdot d\vec{S}");
    let dbg_gauss = format!("{:?}", ast_gauss);
    assert!(
        dbg_gauss.contains("∭") && dbg_gauss.contains("∯") && dbg_gauss.contains("∇") && dbg_gauss.contains("∂"),
        "Matte-parser skal støtte \\iiint, \\oiint, \\nabla og \\partial, fikk: {}",
        dbg_gauss
    );

    let ast_flux = parse_latex_math(r"\Phi = \oiint_{S} \vec{F} \cdot d\vec{S}");
    let dbg_flux = format!("{:?}", ast_flux);
    assert!(
        dbg_flux.contains("Φ") && dbg_flux.contains("∯"),
        "Fluks-ligning skal parse Φ og ∯, fikk: {}",
        dbg_flux
    );

    let ast_quad = parse_latex_math(r"\iiiint_{V} f \, dV + \oiiint_{\Omega} g \, dV");
    let dbg_quad = format!("{:?}", ast_quad);
    assert!(
        dbg_quad.contains("⨌") && dbg_quad.contains("∰"),
        "Firedobbel- og lukket volumintegral skal parse ⨌ og ∰, fikk: {}",
        dbg_quad
    );
}

#[test]
fn test_math_render_unwrapped_matrices_stray_ends_and_bare_integrals() {
    use crate::math_render::{
        has_latex_math, parse_latex_math, parse_message_blocks, strip_stray_end_envs, InlineSpan,
        MathNode, MessageBlock,
    };

    // 1. Repeterte løse \end{pmatrix}-tagger skal strippes rent
    let dirty = r"T = \begin{pmatrix} 7 & 4 \\ 0 & d \end{pmatrix} \end{pmatrix} \end{pmatrix} \end{pmatrix} dt";
    let cleaned = strip_stray_end_envs(dirty);
    assert_eq!(cleaned, r"T = \begin{pmatrix} 7 & 4 \\ 0 & d \end{pmatrix} dt");

    // 2. Uinnpakket matriselinje med prefiks, suffiks og løse \end{pmatrix} skal bli DisplayMath (ikke rå tekst!)
    let msg = format!(
        "[Bilde]:\nGitt matrisefunksjonen:\n\nA(t) = \\begin{{pmatrix}} 2t & e^{{3t}} \\\\ \\cos(t) & \\frac{{1}}{{t+1}} \\end{{pmatrix}}\n\nBeregn det bestemte matriseintegralet fra $t = 0$ til $t = \\pi$:\n\n{}\n\nI = \\int_{{0}}^{{\\pi}} A(t) dt\n\nløs",
        dirty
    );
    assert!(has_latex_math(&msg));
    let blocks = parse_message_blocks(&msg);
    let display_blocks: Vec<&str> = blocks
        .iter()
        .filter_map(|b| match b {
            MessageBlock::DisplayMath { raw_latex } => Some(raw_latex.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        display_blocks.len(),
        3,
        "Forventet 3 DisplayMath-blokker (matrisefunksjon, uinnpakket T-matrise, og uinnpakket integral), fikk: {:?}",
        blocks
    );
    assert_eq!(
        display_blocks[0],
        r"A(t) = \begin{pmatrix} 2t & e^{3t} \\ \cos(t) & \frac{1}{t+1} \end{pmatrix}"
    );
    assert_eq!(
        display_blocks[1],
        r"T = \begin{pmatrix} 7 & 4 \\ 0 & d \end{pmatrix} dt"
    );
    assert_eq!(display_blocks[2], r"I = \int_{0}^{\pi} A(t) dt");

    // 3. Verifiser AST for matrisefunksjonen med brøk, eksponent og trig-funksjon
    let ast_mat = parse_latex_math(display_blocks[0]);
    let dbg_mat = format!("{:?}", ast_mat);
    assert!(
        dbg_mat.contains("Matrix") && dbg_mat.contains("Frac") && dbg_mat.contains("cos"),
        "AST for matrisefunksjon skal inneholde Matrix, Frac og cos, fikk: {}",
        dbg_mat
    );
    if let MathNode::Row(items) = &ast_mat {
        assert!(items.iter().any(|n| matches!(n, MathNode::Matrix { .. })));
    } else {
        panic!("Forventet Row med A(t) = Matrix, fikk: {:?}", ast_mat);
    }

    // 4. Uinnpakket matrise inne i en vanlig norsk prosasetning skal bli InlineMath (ikke hele linjen DisplayMath)
    let inline_msg =
        r"Gitt matrisen \begin{pmatrix} 4 & 1 \\ 2 & 3 \end{pmatrix} \end{pmatrix} skal vi finne determinanten.";
    let inline_blocks = parse_message_blocks(inline_msg);
    assert_eq!(inline_blocks.len(), 1);
    match &inline_blocks[0] {
        MessageBlock::Paragraph(spans) => {
            assert!(
                spans.iter().any(|sp| matches!(
                    sp,
                    InlineSpan::InlineMath { raw_latex } if raw_latex == r"\begin{pmatrix} 4 & 1 \\ 2 & 3 \end{pmatrix}"
                )),
                "Forventet ren InlineMath-matrise i prosasetning, fikk: {:?}",
                spans
            );
        }
        other => panic!("Forventet Paragraph med InlineMath, fikk: {:?}", other),
    }

    // 5. Negativ-tester: Windows-stier, kodeblokker og vanlig prosa skal IKKE bli DisplayMath
    let safe_msg = "Se filen C:\\dev\\int_test\\frac_demo.rs\n\n```latex\nT = \\begin{pmatrix} 1 & 2 \\\\ 3 & 4 \\end{pmatrix}\n```\n\nBruk \\frac{1}{2} liter melk i oppskriften.";
    let safe_blocks = parse_message_blocks(safe_msg);
    assert!(
        !safe_blocks
            .iter()
            .any(|b| matches!(b, MessageBlock::DisplayMath { .. })),
        "Stier, kodeblokker og prosasetninger må ikke feiltolkes som DisplayMath: {:?}",
        safe_blocks
    );
}

#[test]
fn test_ocr_strata_modes_thumbnail_and_live_e2e() {
    use crate::ocr::{trim_outer_newlines_preserving_indent, OcrEngine, OcrMode};

    // 1. Verifiser modus-metadata og innrykk-bevaring
    assert_eq!(OcrMode::DocumentBeam.beam_size(), 4);
    assert!(OcrMode::DocumentBeam.document_mode());
    assert_eq!(OcrMode::DocumentFast.beam_size(), 1);
    assert!(OcrMode::DocumentFast.document_mode());
    assert_eq!(OcrMode::SingleLine.beam_size(), 4);
    assert!(!OcrMode::SingleLine.document_mode());
    assert_eq!(
        trim_outer_newlines_preserving_indent("\n\n  Linje 1  \nLinje 2\n\n"),
        "  Linje 1\nLinje 2"
    );

    // 2. Lag testbilder (norsk flerlinje-tekst + enkeltlinje gresk) via Python/PIL
    let tmp = std::env::temp_dir();
    let p_doc = tmp.join(format!("test_ocr_strata_doc_{}.png", std::process::id()));
    let p_line = tmp.join(format!("test_ocr_strata_line_{}.png", std::process::id()));
    let p_imp = tmp.join(format!("test_ocr_strata_imp_{}.png", std::process::id()));
    let p_thumb = tmp.join(format!("test_ocr_strata_thumb_{}.raw", std::process::id()));

    let py_gen = format!(
        r#"
from PIL import Image, ImageDraw, ImageFont

f_txt = ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf', 28)
im1 = Image.new('RGB', (720, 160), 'white')
d1 = ImageDraw.Draw(im1)
d1.text((28, 22), 'Finn løsningen på oppgaven:', fill=15, font=f_txt)
d1.text((28, 86), '1. Regn ut arealet av sirkelen.', fill=15, font=f_txt)
im1.save(r'{}')

f_math = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 32, index=1)
im2 = Image.new('RGB', (384, 96), 'white')
d2 = ImageDraw.Draw(im2)
d2.text((70, 28), 'α + β = π', fill=15, font=f_math)
im2.save(r'{}')
"#,
        p_doc.display(),
        p_line.display()
    );

    let ok = std::process::Command::new("python")
        .arg("-c")
        .arg(&py_gen)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(ok, "Kunne ikke generere testbilder med Python/PIL");

    // 3. Test import_image_file + load_thumbnail_raw (uten win_ocr.exe!)
    let (ow, oh) = OcrEngine::import_image_file(&p_doc, &p_imp, &p_thumb)
        .expect("import_image_file skal fungere via ocr_strata_server.py");
    assert_eq!((ow, oh), (720, 160));
    let (tw, th, rgba) =
        OcrEngine::load_thumbnail_raw(&p_thumb).expect("load_thumbnail_raw skal lese 80px thumbnail");
    assert!(tw > 0 && tw <= 80 && th > 0 && th <= 80);
    assert_eq!(rgba.len(), tw * th * 4);

    // 4. Test varm OCR Strata daemon på alle 3 moduser (DocumentBeam, DocumentFast, SingleLine)
    let out_beam = OcrEngine::recognize_file_with_mode(&p_doc, OcrMode::DocumentBeam)
        .expect("OCR Strata DocumentBeam feilet");
    println!(
        "OCR Strata DocumentBeam ({}, {} ms):\n{}",
        out_beam.engine_used, out_beam.elapsed_ms, out_beam.text
    );
    assert!(
        out_beam.engine_used.starts_with("OCR Strata"),
        "Forventet OCR Strata-motor, fikk: {}",
        out_beam.engine_used
    );
    assert!(
        out_beam.text.contains("Finn") && out_beam.text.contains("Regn ut"),
        "Norsk flerlinje-OCR med OCR Strata ga uventet tekst:\n{}",
        out_beam.text
    );

    let out_fast = OcrEngine::recognize_file_with_mode(&p_doc, OcrMode::DocumentFast)
        .expect("OCR Strata DocumentFast feilet");
    println!(
        "OCR Strata DocumentFast ({}, {} ms):\n{}",
        out_fast.engine_used, out_fast.elapsed_ms, out_fast.text
    );
    assert!(out_fast.engine_used.contains("greedy"));
    assert!(!out_fast.text.trim().is_empty());

    let out_single = OcrEngine::recognize_file_with_mode(&p_line, OcrMode::SingleLine)
        .expect("OCR Strata SingleLine feilet");
    println!(
        "OCR Strata SingleLine ({}, {} ms):\n{}",
        out_single.engine_used, out_single.elapsed_ms, out_single.text
    );
    assert!(
        out_single.text.contains('α') || out_single.text.contains('β') || out_single.text.contains('π'),
        "Forventet greske symboler fra OCR Strata SingleLine, fikk:\n{}",
        out_single.text
    );

    for f in [&p_doc, &p_line, &p_imp, &p_thumb] {
        let _ = std::fs::remove_file(f);
    }
}

#[test]
fn test_ocr_strata_iter7_ascii_table_and_renderer() {
    use crate::math_render::{parse_message_blocks, MessageBlock};
    use crate::ocr::{OcrEngine, OcrMode};

    // 1. Verifiser at math_render gjenkjenner ASCII-tabeller og ASCII-ruter som egne AsciiBlock-er
    let sample_msg = "Oversikt:\n\n+-----------+-------+-------+\n| Parameter | Verdi | Enhet |\n+===========+=======+=======+\n| λ         | 532   | nm    |\n+-----------+-------+-------+\n\n+--------------------+\n| Formel: \\frac{1}{2} |\n+--------------------+\n\n$$E = mc^{2}$$";
    let blocks = parse_message_blocks(sample_msg);
    let ascii_blocks: Vec<&str> = blocks
        .iter()
        .filter_map(|b| match b {
            MessageBlock::AsciiBlock(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        ascii_blocks.len(),
        2,
        "Forventet 2 AsciiBlock-er (1 tabell + 1 rute), fikk: {:?}",
        blocks
    );
    assert!(ascii_blocks[0].contains("+===========+"));
    assert!(ascii_blocks[0].contains("| λ"));
    assert!(ascii_blocks[1].contains(r"\frac{1}{2}"));
    assert!(
        blocks.iter().any(|b| matches!(b, MessageBlock::DisplayMath { raw_latex } if raw_latex == "E = mc^{2}")),
        "DisplayMath etter ASCII-blokker må fremdeles parses riktig: {:?}",
        blocks
    );

    // 2. Generer en ekte 3x3 tabell med greske symboler og overskrift, kjør live OCR Strata Iterasjon 7!
    let p_tbl = std::env::temp_dir().join(format!(
        "test_ocr_strata_iter7_tbl_{}.png",
        std::process::id()
    ));
    let py_gen = format!(
        r#"
from PIL import Image, ImageDraw, ImageFont

im = Image.new('RGB', (660, 270), (252, 252, 252))
draw = ImageDraw.Draw(im)
f_hdr = ImageFont.truetype(r'C:\Windows\Fonts\segoeuib.ttf', 22)
f_cell = ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf', 20)
f_sym = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 22, index=1)

draw.text((30, 14), 'Oversikt over målinger:', fill=(18, 18, 18), font=f_hdr)

xs = [30, 230, 420, 620]
ys = [62, 114, 168, 222]
for y in ys:
    draw.line([(xs[0], y), (xs[-1], y)], fill=(150, 150, 150), width=2)
for x in xs:
    draw.line([(x, ys[0]), (x, ys[-1])], fill=(150, 150, 150), width=2)

rows = [
    ['Parameter', 'Verdi', 'Enhet'],
    ['λ', '532', 'nm'],
    ['θ', '45', 'deg'],
]
for r, row in enumerate(rows):
    for c, txt in enumerate(row):
        font = f_hdr if r == 0 else (f_sym if txt in ('λ', 'θ') else f_cell)
        draw.text((xs[c] + 16, ys[r] + 14), txt, fill=(18, 18, 18), font=font)

im.save(r'{}')
"#,
        p_tbl.display()
    );

    let ok = std::process::Command::new("python")
        .arg("-c")
        .arg(&py_gen)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    assert!(ok, "Kunne ikke generere tabell-testbilde med Python/PIL");

    let out = OcrEngine::recognize_file_with_mode(&p_tbl, OcrMode::DocumentBeam)
        .expect("OCR Strata Iterasjon 7 tabell-OCR feilet");
    println!(
        "OCR Strata Iterasjon 7 Tabell ({}, {} ms):\n{}",
        out.engine_used, out.elapsed_ms, out.text
    );
    assert!(
        out.engine_used.contains("tabell"),
        "Forventet tabell-deteksjon i engine_used, fikk: {}",
        out.engine_used
    );
    assert!(
        out.text.contains("+---") && out.text.contains("+===") && out.text.contains('|'),
        "Forventet ren ASCII-tabell med +---, +=== og |, fikk:\n{}",
        out.text
    );
    assert!(
        out.text.contains("532") && out.text.contains("nm"),
        "Forventet celleinnhold '532' og 'nm' i ASCII-tabellen, fikk:\n{}",
        out.text
    );

    let _ = std::fs::remove_file(&p_tbl);
}

#[test]
#[ignore]
fn bench_gemma4_all_regimes() {
    use std::time::Instant;

    let gov = crate::hardware::ResourceGovernor::new();

    // 1. CPU thread count sweep on Q4_0 + Q4_K + Q5_1 + Q6_K + MXFP4
    println!("=== 1. CPU 1-TOK QUANT BENCHMARK (Gemma 4 12B/26B dims) ===");
    let n_embd_b = 3840usize;
    let ffn_inter_b = 15360usize;
    let x_b: Vec<f32> = (0..n_embd_b).map(|i| (((i * 19) % 97) as f32 - 48.0) * 0.01).collect();
    for &(name, dtype) in &[
        ("Q4_0 [15360x3840]", GgmlDType::Q4_0),
        ("Q4_K [15360x3840]", GgmlDType::Q4K),
        ("Q5_1 [15360x3840]", GgmlDType::Q5_1),
        ("Q6_K [15360x3840]", GgmlDType::Q6K),
        ("Q8_0 [15360x3840]", GgmlDType::Q8_0),
        ("MXFP4[15360x3840]", GgmlDType::MXFP4),
    ] {
        let w = make_deterministic_quant_matrix(dtype, ffn_inter_b, n_embd_b);
        let _ = gov.run_in_optimal_pool(crate::hardware::ResourceLevel::OptimalSubMax, || {
            matmul_cpu_raw(&w, dtype, &x_b, 1, ffn_inter_b, n_embd_b).unwrap()
        });
        let iters = 10usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = gov.run_in_optimal_pool(crate::hardware::ResourceLevel::OptimalSubMax, || {
                matmul_cpu_raw(&w, dtype, &x_b, 1, ffn_inter_b, n_embd_b).unwrap()
            });
        }
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let gbps = (w.len() as f64 / 1e9) / (dt_ms / 1000.0);
        println!("CPU {:18}: {:6.3} ms ({:5.1} GB/s)", name, dt_ms, gbps);
    }

    // Thread count sweep on Q4_0 to find optimal thread count on i7-13620H
    {
        let w = make_deterministic_quant_matrix(GgmlDType::Q4_0, ffn_inter_b, n_embd_b);
        for nt in [6usize, 8, 10, 12, 14, 16] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(nt).build().unwrap();
            let _ = pool.install(|| matmul_cpu_raw(&w, GgmlDType::Q4_0, &x_b, 1, ffn_inter_b, n_embd_b).unwrap());
            let iters = 10usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = pool.install(|| matmul_cpu_raw(&w, GgmlDType::Q4_0, &x_b, 1, ffn_inter_b, n_embd_b).unwrap());
            }
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let gbps = (w.len() as f64 / 1e9) / (dt_ms / 1000.0);
            println!("CPU Q4_0 threads={:2}: {:6.3} ms ({:5.1} GB/s)", nt, dt_ms, gbps);
        }
    }

    // 2. GPU 1-tok quant microbenchmarks (including MXFP4, IQ4_XS, ffn_down)
    println!("\n=== 2. GPU 1-TOK QUANT BENCHMARK ===");
    if let Some(cuda) = CudaEngine::global() {
        for &(name, dtype, n, k) in &[
            ("Q4_0  [15360x3840]", GgmlDType::Q4_0, 15360usize, 3840usize),
            ("Q4_0  [3840x15360]", GgmlDType::Q4_0, 3840, 15360),
            ("Q4_K  [15360x3840]", GgmlDType::Q4K, 15360, 3840),
            ("Q5_1  [15360x3840]", GgmlDType::Q5_1, 15360, 3840),
            ("Q6_K  [15360x3840]", GgmlDType::Q6K, 15360, 3840),
            ("Q8_0  [15360x3840]", GgmlDType::Q8_0, 15360, 3840),
            ("MXFP4 [15360x3840]", GgmlDType::MXFP4, 15360, 3840),
            ("IQ4XS [15360x3840]", GgmlDType::IQ4XS, 15360, 3840),
        ] {
            let x: Vec<f32> = (0..k).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
            let w = make_deterministic_quant_matrix(dtype, n, k);
            if let Some(buf) = cuda.try_upload_weight(&w, dtype) {
                let mut out = vec![0.0f32; n];
                for _ in 0..3 { let _ = cuda.matmul_batched_offset_into(&buf, 0, &x, &mut out, 1, n, k); }
                let iters = 25usize;
                let t0 = Instant::now();
                for _ in 0..iters {
                    assert!(cuda.matmul_batched_offset_into(&buf, 0, &x, &mut out, 1, n, k));
                }
                let dt_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
                let gbps = (w.len() as f64 / 1e9) / (dt_ms / 1000.0);
                println!("GPU {:19}: {:6.3} ms ({:5.1} GB/s)", name, dt_ms, gbps);
            }
        }
    }

    // 3. End-to-end Gemma 4 Dense (12B layer width: n_embd=3840, ffn_inter=15360, 8 layers, Q4_0, ~1.05 GB)
    println!("\n=== 3. GEMMA 4 DENSE E2E (8 layers x 12B width, Q4_0, ~1.05 GB) ===");
    let path_dense = std::env::temp_dir().join("bench_gemma4_dense_12b_8l.gguf");
    {
        let mut b = MiniGgufBuilder::new();
        let n_layers = 8usize;
        let n_embd = 3840usize;
        let n_ff = 15360usize;
        let n_vocab = 32768usize;
        let n_heads = 16usize;
        let dt = GgmlDType::Q4_0;

        b.kv("general.architecture", KvOut::Str("gemma4".into()));
        b.kv("general.name", KvOut::Str("Gemma-4-12B-Bench8L".into()));
        b.kv("gemma4.block_count", KvOut::U32(n_layers as u32));
        b.kv("gemma4.context_length", KvOut::U32(8192));
        b.kv("gemma4.embedding_length", KvOut::U32(n_embd as u32));
        b.kv("gemma4.feed_forward_length", KvOut::U32(n_ff as u32));
        b.kv("gemma4.attention.head_count", KvOut::U32(n_heads as u32));
        b.kv("gemma4.attention.head_count_kv", KvOut::U32Arr(vec![8, 8, 8, 8, 2, 8, 8, 2]));
        b.kv("gemma4.attention.key_length", KvOut::U32(512));
        b.kv("gemma4.attention.value_length", KvOut::U32(512));
        b.kv("gemma4.attention.key_length_swa", KvOut::U32(256));
        b.kv("gemma4.attention.value_length_swa", KvOut::U32(256));
        b.kv("gemma4.rope.dimension_count", KvOut::U32(512));
        b.kv("gemma4.rope.dimension_count_swa", KvOut::U32(256));
        b.kv("gemma4.rope.freq_base", KvOut::F32(1_000_000.0));
        b.kv("gemma4.rope.freq_base_swa", KvOut::F32(10_000.0));
        b.kv("gemma4.attention.layer_norm_rms_epsilon", KvOut::F32(1e-6));
        b.kv("gemma4.attention.sliding_window", KvOut::U32(512));
        b.kv("gemma4.attention.sliding_window_pattern", KvOut::BoolArr(vec![true, true, true, true, false, true, true, false]));
        b.kv("gemma4.attention.shared_kv_layers", KvOut::U32(0));
        b.kv("gemma4.embedding_length_per_layer_input", KvOut::U32(0));
        b.kv("gemma4.final_logit_softcapping", KvOut::F32(30.0));

        b.tensor_quant("token_embd.weight", vec![n_embd as u64, n_vocab as u64], dt, make_deterministic_quant_matrix(dt, n_vocab, n_embd));
        b.tensor_f32("output_norm.weight", vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32("rope_freqs.weight", vec![256], vec![1.0; 256]);

        let w_ffn_up = make_deterministic_quant_matrix(dt, n_ff, n_embd);
        let w_ffn_dn = make_deterministic_quant_matrix(dt, n_embd, n_ff);
        let w_q_swa = make_deterministic_quant_matrix(dt, n_heads * 256, n_embd);
        let w_k_swa = make_deterministic_quant_matrix(dt, 8 * 256, n_embd);
        let w_o_swa = make_deterministic_quant_matrix(dt, n_embd, n_heads * 256);
        let w_q_full = make_deterministic_quant_matrix(dt, n_heads * 512, n_embd);
        let w_k_full = make_deterministic_quant_matrix(dt, 2 * 512, n_embd);
        let w_o_full = make_deterministic_quant_matrix(dt, n_embd, n_heads * 512);

        for il in 0..n_layers {
            let p = format!("blk.{}", il);
            let is_swa = il != 4 && il != 7;
            let hd = if is_swa { 256 } else { 512 };
            let n_kv = if is_swa { 8 } else { 2 };
            b.tensor_f32(&format!("{}.attn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_quant(&format!("{}.attn_q.weight", p), vec![n_embd as u64, (n_heads * hd) as u64], dt, if is_swa { w_q_swa.clone() } else { w_q_full.clone() });
            b.tensor_quant(&format!("{}.attn_k.weight", p), vec![n_embd as u64, (n_kv * hd) as u64], dt, if is_swa { w_k_swa.clone() } else { w_k_full.clone() });
            if is_swa {
                b.tensor_quant(&format!("{}.attn_v.weight", p), vec![n_embd as u64, (n_kv * hd) as u64], dt, w_k_swa.clone());
            }
            b.tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![hd as u64], vec![1.0; hd]);
            b.tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![hd as u64], vec![1.0; hd]);
            b.tensor_quant(&format!("{}.attn_output.weight", p), vec![(n_heads * hd) as u64, n_embd as u64], dt, if is_swa { w_o_swa.clone() } else { w_o_full.clone() });
            b.tensor_f32(&format!("{}.post_attention_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.ffn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_quant(&format!("{}.ffn_gate.weight", p), vec![n_embd as u64, n_ff as u64], dt, w_ffn_up.clone());
            b.tensor_quant(&format!("{}.ffn_up.weight", p), vec![n_embd as u64, n_ff as u64], dt, w_ffn_up.clone());
            b.tensor_quant(&format!("{}.ffn_down.weight", p), vec![n_ff as u64, n_embd as u64], dt, w_ffn_dn.clone());
            b.tensor_f32(&format!("{}.post_ffw_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        }
        b.write_to(&path_dense);
    }

    {
        let gguf = GgufModelFile::open(&path_dense).expect("open bench dense");
        let mut eng = Gemma4NativeEngine::from_gguf(&gguf).expect("load bench dense");

        let measure_mode = |label: &str, eng: &mut Gemma4NativeEngine| {
            eng.clear_state();
            // Seed 32 tokens of KV context
            let seed_toks: Vec<u32> = (0..32).map(|i| (i * 7 + 3) as u32).collect();
            let _ = gov.run_in_optimal_pool(crate::hardware::ResourceLevel::OptimalSubMax, || {
                eng.forward(&seed_toks, 0, true, None).unwrap()
            });
            // Warmup 3 decode tokens
            for t in 0..3 {
                let _ = gov.run_in_optimal_pool(crate::hardware::ResourceLevel::OptimalSubMax, || {
                    eng.forward(&[(t + 10) as u32], 32 + t, true, None).unwrap()
                });
            }
            let n_toks = 16usize;
            let t0 = Instant::now();
            for t in 0..n_toks {
                let _ = gov.run_in_optimal_pool(crate::hardware::ResourceLevel::OptimalSubMax, || {
                    eng.forward(&[(t + 20) as u32], 35 + t, true, None).unwrap()
                });
            }
            let dt = t0.elapsed().as_secs_f64();
            let tok_s = n_toks as f64 / dt;
            let ms_tok = dt * 1000.0 / n_toks as f64;
            println!("DENSE {:30}: {:6.2} tok/s ({:6.2} ms/tok)", label, tok_s, ms_tok);
        };

        eng.force_split_for_test(0, false, None, false);
        measure_mode("Pure RAM (0/8 GPU, out CPU)", &mut eng);

        eng.force_split_for_test(2, false, None, true);
        measure_mode("Hybrid 25% Prefix (2/8 GPU)", &mut eng);

        eng.force_split_ffn_for_test(0.25, true);
        measure_mode("Hybrid 25% Split-FFN (all GPU Attn)", &mut eng);

        eng.force_split_for_test(4, false, None, true);
        measure_mode("Hybrid 50% Prefix (4/8 GPU)", &mut eng);

        eng.force_split_ffn_for_test(0.50, true);
        measure_mode("Hybrid 50% Split-FFN (all GPU Attn)", &mut eng);

        eng.force_split_for_test(6, false, None, true);
        measure_mode("Hybrid 75% Prefix (6/8 GPU)", &mut eng);

        eng.force_split_ffn_for_test(0.75, true);
        measure_mode("Hybrid 75% Split-FFN (all GPU Attn)", &mut eng);

        eng.force_split_for_test(8, false, None, true);
        measure_mode("Pure GPU (8/8 GPU, CUDA Graph)", &mut eng);

        // Mål også Pure GPU med forward_and_sample_1tok (CUDA Graph + 8B Greedy / <1KB Top-K!)
        {
            eng.clear_state();
            let seed_toks: Vec<u32> = (0..32).map(|i| (i * 7 + 3) as u32).collect();
            let _ = gov.run_in_optimal_pool(crate::hardware::ResourceLevel::OptimalSubMax, || {
                eng.forward(&seed_toks, 0, true, None).unwrap()
            });
            let mut sampler = crate::inference::SelfMadeSampler::new(42, 0.7, 0.92);
            let mut hist: Vec<u32> = vec![10, 11, 12];
            for t in 0..3 {
                let tok = eng.forward_and_sample_1tok((t + 10) as u32, 32 + t, &mut sampler, &hist, None).unwrap();
                hist.push(tok);
            }
            assert!(eng.has_cached_graph(), "Forventet aktiv CUDA Graph for Pure GPU Dense!");
            let n_toks = 24usize;
            let t0 = Instant::now();
            for t in 0..n_toks {
                let tok = eng.forward_and_sample_1tok((t + 20) as u32, 35 + t, &mut sampler, &hist, None).unwrap();
                hist.push(tok);
            }
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "DENSE {:35}: {:6.2} tok/s ({:6.2} ms/tok) [Graph+FastSample]",
                "Pure GPU + FastSample",
                n_toks as f64 / dt,
                dt * 1000.0 / n_toks as f64
            );
        }
    }
    let _ = std::fs::remove_file(&path_dense);

    // 4. End-to-end Gemma 4 MoE (26B-A4B widths: n_embd=2816, ffn_inter=2048, n_ff_exp=704, 64E top-8, 4 layers, Q5_1)
    println!("\n=== 4. GEMMA 4 MoE E2E (4 layers x 26B-A4B width, 64E/top-8, Q5_1) ===");
    let path_moe = std::env::temp_dir().join("bench_gemma4_moe_26b_4l.gguf");
    {
        let mut b = MiniGgufBuilder::new();
        let n_layers = 4usize;
        let n_embd = 2816usize;
        let n_ff = 2048usize;
        let n_ff_exp = 704usize;
        let n_expert = 64usize;
        let n_vocab = 16384usize;
        let n_heads = 16usize;
        let dt = GgmlDType::Q5_1;

        b.kv("general.architecture", KvOut::Str("gemma4".into()));
        b.kv("general.name", KvOut::Str("Gemma-4-26B-Bench4L".into()));
        b.kv("gemma4.block_count", KvOut::U32(n_layers as u32));
        b.kv("gemma4.context_length", KvOut::U32(8192));
        b.kv("gemma4.embedding_length", KvOut::U32(n_embd as u32));
        b.kv("gemma4.feed_forward_length", KvOut::U32(n_ff as u32));
        b.kv("gemma4.attention.head_count", KvOut::U32(n_heads as u32));
        b.kv("gemma4.attention.head_count_kv", KvOut::U32Arr(vec![8, 8, 8, 2]));
        b.kv("gemma4.attention.key_length", KvOut::U32(512));
        b.kv("gemma4.attention.value_length", KvOut::U32(512));
        b.kv("gemma4.attention.key_length_swa", KvOut::U32(256));
        b.kv("gemma4.attention.value_length_swa", KvOut::U32(256));
        b.kv("gemma4.rope.dimension_count", KvOut::U32(512));
        b.kv("gemma4.rope.dimension_count_swa", KvOut::U32(256));
        b.kv("gemma4.rope.freq_base", KvOut::F32(1_000_000.0));
        b.kv("gemma4.rope.freq_base_swa", KvOut::F32(10_000.0));
        b.kv("gemma4.attention.layer_norm_rms_epsilon", KvOut::F32(1e-6));
        b.kv("gemma4.attention.sliding_window", KvOut::U32(512));
        b.kv("gemma4.attention.sliding_window_pattern", KvOut::BoolArr(vec![true, true, true, false]));
        b.kv("gemma4.attention.shared_kv_layers", KvOut::U32(0));
        b.kv("gemma4.embedding_length_per_layer_input", KvOut::U32(0));
        b.kv("gemma4.expert_count", KvOut::U32(n_expert as u32));
        b.kv("gemma4.expert_used_count", KvOut::U32(8));
        b.kv("gemma4.expert_feed_forward_length", KvOut::U32(n_ff_exp as u32));
        b.kv("gemma4.final_logit_softcapping", KvOut::F32(30.0));

        b.tensor_quant("token_embd.weight", vec![n_embd as u64, n_vocab as u64], dt, make_deterministic_quant_matrix(dt, n_vocab, n_embd));
        b.tensor_f32("output_norm.weight", vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32("rope_freqs.weight", vec![256], vec![1.0; 256]);

        let w_ffn_up = make_deterministic_quant_matrix(dt, n_ff, n_embd);
        let w_ffn_dn = make_deterministic_quant_matrix(dt, n_embd, n_ff);
        let w_q_swa = make_deterministic_quant_matrix(dt, n_heads * 256, n_embd);
        let w_k_swa = make_deterministic_quant_matrix(dt, 8 * 256, n_embd);
        let w_o_swa = make_deterministic_quant_matrix(dt, n_embd, n_heads * 256);
        let w_q_full = make_deterministic_quant_matrix(dt, n_heads * 512, n_embd);
        let w_k_full = make_deterministic_quant_matrix(dt, 2 * 512, n_embd);
        let w_o_full = make_deterministic_quant_matrix(dt, n_embd, n_heads * 512);
        let w_router = make_deterministic_quant_matrix(GgmlDType::F32, n_expert, n_embd);
        let w_gu_exps = make_deterministic_quant_matrix(dt, n_expert * 2 * n_ff_exp, n_embd);
        let w_dn_exps = make_deterministic_quant_matrix(dt, n_expert * n_embd, n_ff_exp);

        for il in 0..n_layers {
            let p = format!("blk.{}", il);
            let is_swa = il < 3;
            let hd = if is_swa { 256 } else { 512 };
            let n_kv = if is_swa { 8 } else { 2 };
            b.tensor_f32(&format!("{}.attn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_quant(&format!("{}.attn_q.weight", p), vec![n_embd as u64, (n_heads * hd) as u64], dt, if is_swa { w_q_swa.clone() } else { w_q_full.clone() });
            b.tensor_quant(&format!("{}.attn_k.weight", p), vec![n_embd as u64, (n_kv * hd) as u64], dt, if is_swa { w_k_swa.clone() } else { w_k_full.clone() });
            if is_swa {
                b.tensor_quant(&format!("{}.attn_v.weight", p), vec![n_embd as u64, (n_kv * hd) as u64], dt, w_k_swa.clone());
            }
            b.tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![hd as u64], vec![1.0; hd]);
            b.tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![hd as u64], vec![1.0; hd]);
            b.tensor_quant(&format!("{}.attn_output.weight", p), vec![(n_heads * hd) as u64, n_embd as u64], dt, if is_swa { w_o_swa.clone() } else { w_o_full.clone() });
            b.tensor_f32(&format!("{}.post_attention_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.ffn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_quant(&format!("{}.ffn_gate.weight", p), vec![n_embd as u64, n_ff as u64], dt, w_ffn_up.clone());
            b.tensor_quant(&format!("{}.ffn_up.weight", p), vec![n_embd as u64, n_ff as u64], dt, w_ffn_up.clone());
            b.tensor_quant(&format!("{}.ffn_down.weight", p), vec![n_ff as u64, n_embd as u64], dt, w_ffn_dn.clone());
            b.tensor_f32(&format!("{}.post_ffw_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_quant(&format!("{}.ffn_gate_inp.weight", p), vec![n_embd as u64, n_expert as u64], GgmlDType::F32, w_router.clone());
            b.tensor_f32(&format!("{}.ffn_gate_inp.scale", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.pre_ffw_norm_2.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.post_ffw_norm_1.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.post_ffw_norm_2.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_quant(&format!("{}.ffn_gate_up_exps.weight", p), vec![n_embd as u64, (2 * n_ff_exp) as u64, n_expert as u64], dt, w_gu_exps.clone());
            b.tensor_quant(&format!("{}.ffn_down_exps.weight", p), vec![n_ff_exp as u64, n_embd as u64, n_expert as u64], dt, w_dn_exps.clone());
            b.tensor_f32(&format!("{}.ffn_down_exps.scale", p), vec![n_expert as u64], vec![1.0; n_expert]);
        }
        b.write_to(&path_moe);
    }

    {
        let gguf = GgufModelFile::open(&path_moe).expect("open bench moe");
        let mut eng = Gemma4NativeEngine::from_gguf(&gguf).expect("load bench moe");

        let measure_moe = |label: &str, eng: &mut Gemma4NativeEngine| {
            eng.clear_state();
            let seed_toks: Vec<u32> = (0..32).map(|i| (i * 7 + 3) as u32).collect();
            let _ = gov.run_in_optimal_pool(crate::hardware::ResourceLevel::OptimalSubMax, || {
                eng.forward(&seed_toks, 0, true, None).unwrap()
            });
            for t in 0..3 {
                let _ = gov.run_in_optimal_pool(crate::hardware::ResourceLevel::OptimalSubMax, || {
                    eng.forward(&[(t + 10) as u32], 32 + t, true, None).unwrap()
                });
            }
            let n_toks = 16usize;
            let t0 = Instant::now();
            for t in 0..n_toks {
                let _ = gov.run_in_optimal_pool(crate::hardware::ResourceLevel::OptimalSubMax, || {
                    eng.forward(&[(t + 20) as u32], 35 + t, true, None).unwrap()
                });
            }
            let dt = t0.elapsed().as_secs_f64();
            let tok_s = n_toks as f64 / dt;
            let ms_tok = dt * 1000.0 / n_toks as f64;
            println!("MOE   {:30}: {:6.2} tok/s ({:6.2} ms/tok)", label, tok_s, ms_tok);
        };

        eng.force_split_for_test(0, false, None, false);
        measure_moe("Pure RAM (0 GPU)", &mut eng);

        // Attn+Shared on GPU, 0 experts on GPU (classic 8GB VRAM + 26B-A4B)
        eng.force_uniform_moe_for_test(0, true);
        measure_moe("Hybrid (Attn+Sh GPU, 0% Exp)", &mut eng);

        // Attn+Shared on GPU, 50% experts on GPU uniformly across all layers (32/64)
        eng.force_uniform_moe_for_test(32, true);
        measure_moe("Hybrid (Attn+Sh GPU, 50% Exp)", &mut eng);

        eng.force_uniform_moe_for_test(64, true);
        measure_moe("Pure GPU (100% GPU, Graph)", &mut eng);
        assert!(eng.has_cached_graph(), "Forventet aktiv CUDA Graph for Pure GPU MoE!");
    }
    let _ = std::fs::remove_file(&path_moe);
}

#[test]
fn test_gemma4_parallel_split_ffn_and_gpu_ple_accuracy() {
    use crate::gemma4::Gemma4NativeEngine;
    use crate::gpu::CudaEngine;
    use crate::inference::{GgmlDType, GgufModelFile};

    if CudaEngine::global().is_none() {
        return;
    }

    let path = std::env::temp_dir().join(format!(
        "test_gemma4_split_ffn_ple_{}.gguf",
        std::process::id()
    ));
    let n_layers = 4usize; // 2 own-KV (SWA + Full) + 2 shared-KV (SWA + Full) + PLE!
    let n_embd = 256usize;
    let n_ff = 512usize;
    let n_ple = 64usize;
    let n_vocab = 128usize;
    let n_heads = 4usize;
    let dt = GgmlDType::Q4_0;

    let mut b = MiniGgufBuilder::new();
    b.kv("general.architecture", KvOut::Str("gemma4".into()));
    b.kv("general.name", KvOut::Str("Gemma-4-SplitFFN-PLE-Test".into()));
    b.kv("gemma4.block_count", KvOut::U32(n_layers as u32));
    b.kv("gemma4.context_length", KvOut::U32(1024));
    b.kv("gemma4.embedding_length", KvOut::U32(n_embd as u32));
    b.kv("gemma4.feed_forward_length", KvOut::U32(n_ff as u32));
    b.kv("gemma4.attention.head_count", KvOut::U32(n_heads as u32));
    b.kv("gemma4.attention.head_count_kv", KvOut::U32(2));
    b.kv("gemma4.attention.key_length", KvOut::U32(64));
    b.kv("gemma4.attention.value_length", KvOut::U32(64));
    b.kv("gemma4.attention.key_length_swa", KvOut::U32(64));
    b.kv("gemma4.attention.value_length_swa", KvOut::U32(64));
    b.kv("gemma4.rope.dimension_count", KvOut::U32(64));
    b.kv("gemma4.rope.dimension_count_swa", KvOut::U32(64));
    b.kv("gemma4.rope.freq_base", KvOut::F32(1_000_000.0));
    b.kv("gemma4.rope.freq_base_swa", KvOut::F32(10_000.0));
    b.kv("gemma4.attention.layer_norm_rms_epsilon", KvOut::F32(1e-6));
    b.kv("gemma4.attention.sliding_window", KvOut::U32(16));
    b.kv(
        "gemma4.attention.sliding_window_pattern",
        KvOut::BoolArr(vec![true, false, true, false]),
    );
    b.kv("gemma4.attention.shared_kv_layers", KvOut::U32(2));
    b.kv("gemma4.embedding_length_per_layer_input", KvOut::U32(n_ple as u32));
    b.kv("gemma4.final_logit_softcapping", KvOut::F32(30.0));

    b.tensor_quant(
        "token_embd.weight",
        vec![n_embd as u64, n_vocab as u64],
        dt,
        make_deterministic_quant_matrix(dt, n_vocab, n_embd),
    );
    b.tensor_f32("output_norm.weight", vec![n_embd as u64], vec![1.0; n_embd]);
    b.tensor_f32("rope_freqs.weight", vec![32], vec![1.0; 32]);
    b.tensor_quant(
        "per_layer_token_embd.weight",
        vec![(n_layers * n_ple) as u64, n_vocab as u64],
        dt,
        make_deterministic_quant_matrix(dt, n_vocab, n_layers * n_ple),
    );
    b.tensor_quant(
        "per_layer_model_proj.weight",
        vec![n_embd as u64, (n_layers * n_ple) as u64],
        dt,
        make_deterministic_quant_matrix(dt, n_layers * n_ple, n_embd),
    );
    b.tensor_f32("per_layer_proj_norm.weight", vec![n_ple as u64], vec![1.0; n_ple]);

    for il in 0..n_layers {
        let p = format!("blk.{}", il);
        let has_kv = il < 2;
        b.tensor_f32(&format!("{}.attn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_quant(
            &format!("{}.attn_q.weight", p),
            vec![n_embd as u64, (n_heads * 64) as u64],
            dt,
            make_deterministic_quant_matrix(dt, n_heads * 64, n_embd),
        );
        if has_kv {
            b.tensor_quant(
                &format!("{}.attn_k.weight", p),
                vec![n_embd as u64, (2 * 64) as u64],
                dt,
                make_deterministic_quant_matrix(dt, 2 * 64, n_embd),
            );
            b.tensor_quant(
                &format!("{}.attn_v.weight", p),
                vec![n_embd as u64, (2 * 64) as u64],
                dt,
                make_deterministic_quant_matrix(dt, 2 * 64, n_embd),
            );
            b.tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![64], vec![1.0; 64]);
        }
        b.tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![64], vec![1.0; 64]);
        b.tensor_quant(
            &format!("{}.attn_output.weight", p),
            vec![(n_heads * 64) as u64, n_embd as u64],
            dt,
            make_deterministic_quant_matrix(dt, n_embd, n_heads * 64),
        );
        b.tensor_f32(&format!("{}.post_attention_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32(&format!("{}.ffn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_quant(
            &format!("{}.ffn_gate.weight", p),
            vec![n_embd as u64, n_ff as u64],
            dt,
            make_deterministic_quant_matrix(dt, n_ff, n_embd),
        );
        b.tensor_quant(
            &format!("{}.ffn_up.weight", p),
            vec![n_embd as u64, n_ff as u64],
            dt,
            make_deterministic_quant_matrix(dt, n_ff, n_embd),
        );
        b.tensor_quant(
            &format!("{}.ffn_down.weight", p),
            vec![n_ff as u64, n_embd as u64],
            dt,
            make_deterministic_quant_matrix(dt, n_embd, n_ff),
        );
        b.tensor_f32(&format!("{}.post_ffw_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_quant(
            &format!("{}.inp_gate.weight", p),
            vec![n_embd as u64, n_ple as u64],
            dt,
            make_deterministic_quant_matrix(dt, n_ple, n_embd),
        );
        b.tensor_quant(
            &format!("{}.proj.weight", p),
            vec![n_ple as u64, n_embd as u64],
            dt,
            make_deterministic_quant_matrix(dt, n_embd, n_ple),
        );
        b.tensor_f32(&format!("{}.post_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32(&format!("{}.layer_output_scale.weight", p), vec![1], vec![0.92]);
    }
    b.write_to(&path);

    let gguf = GgufModelFile::open(&path).expect("open split ffn test gguf");
    let mut eng = Gemma4NativeEngine::from_gguf(&gguf).expect("load split ffn test engine");

    let run_seq = |eng: &mut Gemma4NativeEngine| -> Vec<f32> {
        eng.clear_state();
        let _ = eng.forward(&[1, 5, 9, 13], 0, true, None).unwrap();
        let _ = eng.forward(&[17], 4, true, None).unwrap();
        eng.forward(&[23], 5, true, None).unwrap()
    };

    eng.force_split_for_test(0, false, None, false);
    let ref_cpu = run_seq(&mut eng);

    eng.force_split_for_test(n_layers, false, None, true);
    let full_gpu = run_seq(&mut eng);
    assert!(eng.has_cached_graph(), "CUDA Graph skal være aktiv for Full-GPU PLE+SharedKV!");

    eng.force_split_ffn_for_test(0.50, true);
    let split_50 = run_seq(&mut eng);

    eng.force_split_ffn_for_test(0.25, true);
    let split_25 = run_seq(&mut eng);

    eng.force_split_ffn_for_test(0.0, true);
    let split_0 = run_seq(&mut eng);

    // Hybrid prefix 2/4 med shared-KV på CPU (lag 2 og 3 leser KV fra GPU-lag 0 og 1!)
    eng.force_split_for_test(2, false, None, true);
    let prefix_2 = run_seq(&mut eng);

    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
    let d_gpu = max_diff(&ref_cpu, &full_gpu);
    let d_50 = max_diff(&ref_cpu, &split_50);
    let d_25 = max_diff(&ref_cpu, &split_25);
    let d_0 = max_diff(&ref_cpu, &split_0);
    let d_pref = max_diff(&ref_cpu, &prefix_2);
    let d_gpu_50 = max_diff(&full_gpu, &split_50);
    let d_gpu_25 = max_diff(&full_gpu, &split_25);
    let d_gpu_0 = max_diff(&full_gpu, &split_0);
    let d_gpu_pref = max_diff(&full_gpu, &prefix_2);
    let max_abs_ref = ref_cpu.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    println!(
        "Split-FFN + PLE + SharedKV (max_abs={:.2}): vs CPU=[Full={:.6}, S50={:.6}, S25={:.6}, S0={:.6}, Pref2={:.6}] | vs FullGPU=[S50={:.6}, S25={:.6}, S0={:.6}, Pref2={:.6}]",
        max_abs_ref, d_gpu, d_50, d_25, d_0, d_pref, d_gpu_50, d_gpu_25, d_gpu_0, d_gpu_pref
    );
    // Stram kryss-modus ekvivalens (< 1e-3 mellom FullGPU CUDA Graph, Parallell Split-FFN 50/25/0% og Prefix2 Shared-KV!)
    assert!(d_gpu_50 < 1e-3, "FullGPU vs Split50 avvik: {}", d_gpu_50);
    assert!(d_gpu_25 < 1e-3, "FullGPU vs Split25 avvik: {}", d_gpu_25);
    assert!(d_gpu_0 < 1e-3, "FullGPU vs Split0 avvik: {}", d_gpu_0);
    assert!(d_gpu_pref < 1e-3, "FullGPU vs Prefix2 SharedKV avvik: {}", d_gpu_pref);
    // Relativ CPU vs GPU presisjon (< 1% på Q4_0/Q8_1 kvantiserte aktiveringer)
    assert!(d_gpu / max_abs_ref < 0.01, "FullGPU rel avvik: {}/{}", d_gpu, max_abs_ref);
    assert!(d_50 / max_abs_ref < 0.01, "Split50 rel avvik: {}/{}", d_50, max_abs_ref);
    assert!(d_25 / max_abs_ref < 0.01, "Split25 rel avvik: {}/{}", d_25, max_abs_ref);
    assert!(d_0 / max_abs_ref < 0.01, "Split0 rel avvik: {}/{}", d_0, max_abs_ref);
    assert!(d_pref / max_abs_ref < 0.01, "Prefix2 rel avvik: {}/{}", d_pref, max_abs_ref);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn test_gemma4_gpu_moe_zero_sync_and_uniform_hybrid_accuracy() {
    use crate::gemma4::Gemma4NativeEngine;
    use crate::gpu::CudaEngine;
    use crate::inference::{GgmlDType, GgufModelFile};

    if CudaEngine::global().is_none() {
        return;
    }

    for &(dt, label) in &[(GgmlDType::Q5_1, "Q5_1"), (GgmlDType::MXFP4, "MXFP4")] {
        let path = std::env::temp_dir().join(format!(
            "test_gemma4_moe_gpu_{}_{}.gguf",
            label,
            std::process::id()
        ));
        let n_layers = 2usize;
        let n_embd = 256usize;
        let n_ff = 256usize;
        let n_ff_exp = 64usize;
        let n_expert = 16usize;
        let n_vocab = 128usize;
        let n_heads = 4usize;

        let mut b = MiniGgufBuilder::new();
        b.kv("general.architecture", KvOut::Str("gemma4".into()));
        b.kv("general.name", KvOut::Str(format!("Gemma-4-MoE-{}-Test", label)));
        b.kv("gemma4.block_count", KvOut::U32(n_layers as u32));
        b.kv("gemma4.context_length", KvOut::U32(512));
        b.kv("gemma4.embedding_length", KvOut::U32(n_embd as u32));
        b.kv("gemma4.feed_forward_length", KvOut::U32(n_ff as u32));
        b.kv("gemma4.attention.head_count", KvOut::U32(n_heads as u32));
        b.kv("gemma4.attention.head_count_kv", KvOut::U32(2));
        b.kv("gemma4.attention.key_length", KvOut::U32(64));
        b.kv("gemma4.attention.value_length", KvOut::U32(64));
        b.kv("gemma4.attention.key_length_swa", KvOut::U32(64));
        b.kv("gemma4.attention.value_length_swa", KvOut::U32(64));
        b.kv("gemma4.rope.dimension_count", KvOut::U32(64));
        b.kv("gemma4.rope.dimension_count_swa", KvOut::U32(64));
        b.kv("gemma4.rope.freq_base", KvOut::F32(1_000_000.0));
        b.kv("gemma4.rope.freq_base_swa", KvOut::F32(10_000.0));
        b.kv("gemma4.attention.layer_norm_rms_epsilon", KvOut::F32(1e-6));
        b.kv("gemma4.attention.sliding_window", KvOut::U32(32));
        b.kv("gemma4.attention.sliding_window_pattern", KvOut::BoolArr(vec![true, false]));
        b.kv("gemma4.attention.shared_kv_layers", KvOut::U32(0));
        b.kv("gemma4.embedding_length_per_layer_input", KvOut::U32(0));
        b.kv("gemma4.expert_count", KvOut::U32(n_expert as u32));
        b.kv("gemma4.expert_used_count", KvOut::U32(4));
        b.kv("gemma4.expert_feed_forward_length", KvOut::U32(n_ff_exp as u32));
        b.kv("gemma4.final_logit_softcapping", KvOut::F32(30.0));

        b.tensor_quant(
            "token_embd.weight",
            vec![n_embd as u64, n_vocab as u64],
            dt,
            make_deterministic_quant_matrix(dt, n_vocab, n_embd),
        );
        b.tensor_f32("output_norm.weight", vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32("rope_freqs.weight", vec![32], vec![1.0; 32]);

        for il in 0..n_layers {
            let p = format!("blk.{}", il);
            b.tensor_f32(&format!("{}.attn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_quant(
                &format!("{}.attn_q.weight", p),
                vec![n_embd as u64, (n_heads * 64) as u64],
                dt,
                make_deterministic_quant_matrix(dt, n_heads * 64, n_embd),
            );
            b.tensor_quant(
                &format!("{}.attn_k.weight", p),
                vec![n_embd as u64, (2 * 64) as u64],
                dt,
                make_deterministic_quant_matrix(dt, 2 * 64, n_embd),
            );
            if il == 0 {
                b.tensor_quant(
                    &format!("{}.attn_v.weight", p),
                    vec![n_embd as u64, (2 * 64) as u64],
                    dt,
                    make_deterministic_quant_matrix(dt, 2 * 64, n_embd),
                );
            }
            b.tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![64], vec![1.0; 64]);
            b.tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![64], vec![1.0; 64]);
            b.tensor_quant(
                &format!("{}.attn_output.weight", p),
                vec![(n_heads * 64) as u64, n_embd as u64],
                dt,
                make_deterministic_quant_matrix(dt, n_embd, n_heads * 64),
            );
            b.tensor_f32(&format!("{}.post_attention_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.ffn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_quant(
                &format!("{}.ffn_gate.weight", p),
                vec![n_embd as u64, n_ff as u64],
                dt,
                make_deterministic_quant_matrix(dt, n_ff, n_embd),
            );
            b.tensor_quant(
                &format!("{}.ffn_up.weight", p),
                vec![n_embd as u64, n_ff as u64],
                dt,
                make_deterministic_quant_matrix(dt, n_ff, n_embd),
            );
            b.tensor_quant(
                &format!("{}.ffn_down.weight", p),
                vec![n_ff as u64, n_embd as u64],
                dt,
                make_deterministic_quant_matrix(dt, n_embd, n_ff),
            );
            b.tensor_f32(&format!("{}.post_ffw_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_quant(
                &format!("{}.ffn_gate_inp.weight", p),
                vec![n_embd as u64, n_expert as u64],
                GgmlDType::F32,
                make_deterministic_quant_matrix(GgmlDType::F32, n_expert, n_embd),
            );
            b.tensor_f32(&format!("{}.ffn_gate_inp.scale", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.pre_ffw_norm_2.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.post_ffw_norm_1.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_f32(&format!("{}.post_ffw_norm_2.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
            b.tensor_quant(
                &format!("{}.ffn_gate_up_exps.weight", p),
                vec![n_embd as u64, (2 * n_ff_exp) as u64, n_expert as u64],
                dt,
                make_deterministic_quant_matrix(dt, n_expert * 2 * n_ff_exp, n_embd),
            );
            b.tensor_quant(
                &format!("{}.ffn_down_exps.weight", p),
                vec![n_ff_exp as u64, n_embd as u64, n_expert as u64],
                dt,
                make_deterministic_quant_matrix(dt, n_expert * n_embd, n_ff_exp),
            );
            b.tensor_f32(
                &format!("{}.ffn_down_exps.scale", p),
                vec![n_expert as u64],
                (0..n_expert).map(|e| 0.8 + 0.03 * e as f32).collect(),
            );
        }
        b.write_to(&path);

        let gguf = GgufModelFile::open(&path).expect("open moe test gguf");
        let mut eng = Gemma4NativeEngine::from_gguf(&gguf).expect("load moe test engine");

        let run_seq = |eng: &mut Gemma4NativeEngine| -> Vec<f32> {
            eng.clear_state();
            let _ = eng.forward(&[3, 7, 11], 0, true, None).unwrap();
            let _ = eng.forward(&[15], 3, true, None).unwrap();
            eng.forward(&[19], 4, true, None).unwrap()
        };

        eng.force_split_for_test(0, false, None, false);
        let ref_cpu = run_seq(&mut eng);

        eng.force_uniform_moe_for_test(n_expert, true);
        let full_gpu = run_seq(&mut eng);
        assert!(eng.has_cached_graph(), "CUDA Graph skal være aktiv for Full-GPU MoE ({})!", label);

        eng.force_uniform_moe_for_test(n_expert / 2, true);
        let half_gpu = run_seq(&mut eng);

        eng.force_uniform_moe_for_test(0, true);
        let zero_exp_gpu = run_seq(&mut eng);

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let d_full = max_diff(&ref_cpu, &full_gpu);
        let d_half = max_diff(&ref_cpu, &half_gpu);
        let d_zero = max_diff(&ref_cpu, &zero_exp_gpu);
        let d_fh = max_diff(&full_gpu, &half_gpu);
        let d_fz = max_diff(&full_gpu, &zero_exp_gpu);
        let max_abs_ref = ref_cpu.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
        println!(
            "GPU MoE ({}, max_abs={:.2}): vs CPU=[Full={:.6}, U50%={:.6}, U0%={:.6}] | vs FullGPU=[U50%={:.6}, U0%={:.6}]",
            label, max_abs_ref, d_full, d_half, d_zero, d_fh, d_fz
        );
        // Stram kryss-modus ekvivalens (< 1e-3 mellom FullGPU Graph MoE, Uniform 50% og Uniform 0% Hybrid!)
        assert!(d_fh < 1e-3, "MoE {} FullGPU vs Uniform50% avvik: {}", label, d_fh);
        assert!(d_fz < 1e-3, "MoE {} FullGPU vs Uniform0% avvik: {}", label, d_fz);
        // Relativ CPU vs GPU presisjon (< 1% på kvantiserte aktiveringer)
        assert!(d_full / max_abs_ref < 0.01, "MoE {} FullGPU rel avvik: {}/{}", label, d_full, max_abs_ref);
        assert!(d_half / max_abs_ref < 0.01, "MoE {} Uniform50% rel avvik: {}/{}", label, d_half, max_abs_ref);
        assert!(d_zero / max_abs_ref < 0.01, "MoE {} Uniform0% rel avvik: {}/{}", label, d_zero, max_abs_ref);

        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn test_gemma4_cuda_graph_kv_growth_and_fast_sampling() {
    use crate::gemma4::Gemma4NativeEngine;
    use crate::gpu::CudaEngine;
    use crate::inference::{GgmlDType, GgufModelFile, SelfMadeSampler};

    if CudaEngine::global().is_none() {
        return;
    }

    let path = std::env::temp_dir().join(format!(
        "test_gemma4_graph_kv256_{}.gguf",
        std::process::id()
    ));
    let n_layers = 2usize;
    let n_embd = 128usize;
    let n_ff = 256usize;
    let n_vocab = 256usize;
    let n_heads = 2usize;
    let dt = GgmlDType::Q4_0;

    let mut b = MiniGgufBuilder::new();
    b.kv("general.architecture", KvOut::Str("gemma4".into()));
    b.kv("general.name", KvOut::Str("Gemma-4-Graph-KV256-Test".into()));
    b.kv("gemma4.block_count", KvOut::U32(n_layers as u32));
    b.kv("gemma4.context_length", KvOut::U32(1024));
    b.kv("gemma4.embedding_length", KvOut::U32(n_embd as u32));
    b.kv("gemma4.feed_forward_length", KvOut::U32(n_ff as u32));
    b.kv("gemma4.attention.head_count", KvOut::U32(n_heads as u32));
    b.kv("gemma4.attention.head_count_kv", KvOut::U32(1));
    b.kv("gemma4.attention.key_length", KvOut::U32(64));
    b.kv("gemma4.attention.value_length", KvOut::U32(64));
    b.kv("gemma4.attention.key_length_swa", KvOut::U32(64));
    b.kv("gemma4.attention.value_length_swa", KvOut::U32(64));
    b.kv("gemma4.rope.dimension_count", KvOut::U32(64));
    b.kv("gemma4.rope.dimension_count_swa", KvOut::U32(64));
    b.kv("gemma4.rope.freq_base", KvOut::F32(1_000_000.0));
    b.kv("gemma4.rope.freq_base_swa", KvOut::F32(10_000.0));
    b.kv("gemma4.attention.layer_norm_rms_epsilon", KvOut::F32(1e-6));
    b.kv("gemma4.attention.sliding_window", KvOut::U32(64));
    b.kv("gemma4.attention.sliding_window_pattern", KvOut::BoolArr(vec![true, false]));
    b.kv("gemma4.attention.shared_kv_layers", KvOut::U32(0));
    b.kv("gemma4.embedding_length_per_layer_input", KvOut::U32(0));
    b.kv("gemma4.final_logit_softcapping", KvOut::F32(30.0));

    b.tensor_quant(
        "token_embd.weight",
        vec![n_embd as u64, n_vocab as u64],
        dt,
        make_deterministic_quant_matrix(dt, n_vocab, n_embd),
    );
    b.tensor_f32("output_norm.weight", vec![n_embd as u64], vec![1.0; n_embd]);
    b.tensor_f32("rope_freqs.weight", vec![32], vec![1.0; 32]);
    for il in 0..n_layers {
        let p = format!("blk.{}", il);
        b.tensor_f32(&format!("{}.attn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_quant(&format!("{}.attn_q.weight", p), vec![n_embd as u64, 128], dt, make_deterministic_quant_matrix(dt, 128, n_embd));
        b.tensor_quant(&format!("{}.attn_k.weight", p), vec![n_embd as u64, 64], dt, make_deterministic_quant_matrix(dt, 64, n_embd));
        b.tensor_quant(&format!("{}.attn_v.weight", p), vec![n_embd as u64, 64], dt, make_deterministic_quant_matrix(dt, 64, n_embd));
        b.tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![64], vec![1.0; 64]);
        b.tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![64], vec![1.0; 64]);
        b.tensor_quant(&format!("{}.attn_output.weight", p), vec![128, n_embd as u64], dt, make_deterministic_quant_matrix(dt, n_embd, 128));
        b.tensor_f32(&format!("{}.post_attention_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_f32(&format!("{}.ffn_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
        b.tensor_quant(&format!("{}.ffn_gate.weight", p), vec![n_embd as u64, n_ff as u64], dt, make_deterministic_quant_matrix(dt, n_ff, n_embd));
        b.tensor_quant(&format!("{}.ffn_up.weight", p), vec![n_embd as u64, n_ff as u64], dt, make_deterministic_quant_matrix(dt, n_ff, n_embd));
        b.tensor_quant(&format!("{}.ffn_down.weight", p), vec![n_ff as u64, n_embd as u64], dt, make_deterministic_quant_matrix(dt, n_embd, n_ff));
        b.tensor_f32(&format!("{}.post_ffw_norm.weight", p), vec![n_embd as u64], vec![1.0; n_embd]);
    }
    b.write_to(&path);

    let gguf = GgufModelFile::open(&path).expect("open kv256 gguf");
    let mut eng = Gemma4NativeEngine::from_gguf(&gguf).expect("load kv256 engine");
    let prefill_toks: Vec<u32> = (0..250).map(|i| ((i * 13 + 5) % n_vocab) as u32).collect();

    // 1. Kjør Pure CPU forbi 256-grensen (pos 250..264)
    eng.force_split_for_test(0, false, None, false);
    eng.clear_state();
    let _ = eng.forward(&prefill_toks, 0, true, None).unwrap();
    let mut cpu_logits_after_growth = Vec::new();
    for step in 0..14 {
        cpu_logits_after_growth = eng.forward(&[(step * 7 + 1) as u32], 250 + step, true, None).unwrap();
    }

    // 2. Kjør Full GPU med CUDA Graph forbi 256-grensen (trigger KV-reallokering 256 -> 512 + Graph re-capture!)
    eng.force_split_for_test(n_layers, false, None, true);
    eng.clear_state();
    let _ = eng.forward(&prefill_toks, 0, true, None).unwrap();
    let mut gpu_logits_after_growth = Vec::new();
    for step in 0..14 {
        gpu_logits_after_growth = eng.forward(&[(step * 7 + 1) as u32], 250 + step, true, None).unwrap();
        assert!(
            eng.has_cached_graph(),
            "CUDA Graph skal være innfanget ved pos {}!",
            250 + step
        );
    }

    let max_diff = cpu_logits_after_growth
        .iter()
        .zip(gpu_logits_after_growth.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_abs_cpu = cpu_logits_after_growth
        .iter()
        .map(|v| v.abs())
        .fold(1.0f32, f32::max);
    println!(
        "CUDA Graph KV-growth (250->264) max diff vs CPU: {:.6} (rel={:.4}%, max_abs={:.2})",
        max_diff,
        100.0 * max_diff / max_abs_cpu,
        max_abs_cpu
    );
    assert!(
        max_diff / max_abs_cpu < 0.01,
        "CUDA Graph KV-vekst rel avvik for stort: {}/{}",
        max_diff,
        max_abs_cpu
    );

    // 3. Verifiser at GPU Fast-Sampling (8B Greedy + <1KB Candidates med repeat_penalty) gir EKSAKT samme token!
    let recent: Vec<u32> = vec![0, 1, 2, 5, 10, 42, 42, 99];
    // Greedy
    let mut s_ref_g = SelfMadeSampler::new(12345, 0.0, 0.9);
    s_ref_g.repeat_penalty = 1.18;
    let mut s_gpu_g = SelfMadeSampler::new(12345, 0.0, 0.9);
    s_gpu_g.repeat_penalty = 1.18;
    eng.clear_state();
    let mut l_ref = eng.forward(&[33], 0, true, None).unwrap();
    let tok_ref_g = s_ref_g.sample_with_history_mut(&mut l_ref, &recent);
    eng.clear_state();
    let tok_gpu_g = eng.forward_and_sample_1tok(33, 0, &mut s_gpu_g, &recent, None).unwrap();
    assert_eq!(tok_ref_g, tok_gpu_g, "GPU Greedy fast-sample må matche CPU eksakt!");

    // Stokastisk sampling (samme RNG-frø, temp=0.8, repeat_penalty=1.18)
    let mut s_ref_s = SelfMadeSampler::new(987654321, 0.8, 0.92);
    s_ref_s.repeat_penalty = 1.18;
    let mut s_gpu_s = SelfMadeSampler::new(987654321, 0.8, 0.92);
    s_gpu_s.repeat_penalty = 1.18;
    eng.clear_state();
    let mut l_ref2 = eng.forward(&[77], 0, true, None).unwrap();
    let tok_ref_s = s_ref_s.sample_with_history_mut(&mut l_ref2, &recent);
    eng.clear_state();
    let tok_gpu_s = eng.forward_and_sample_1tok(77, 0, &mut s_gpu_s, &recent, None).unwrap();
    assert_eq!(tok_ref_s, tok_gpu_s, "GPU Candidate fast-sample må matche CPU eksakt!");

    let _ = std::fs::remove_file(&path);
}

#[test]
#[ignore]
fn bench_real_gemma4_12b_all_regimes() {
    use crate::gemma4::Gemma4NativeEngine;
    use crate::hardware::{ResourceGovernor, ResourceLevel};
    use crate::inference::{GgufModelFile, SelfMadeSampler};
    use std::time::Instant;

    let path_str = std::env::var("BENCH_GGUF").unwrap_or_else(|_| {
        r"C:\Users\rober\AppData\Local\HuggingFaceLocalAssistant\models\gemma-4-12b-it-qat-q4_0.gguf"
            .to_string()
    });
    let p = std::path::Path::new(&path_str);
    assert!(p.exists(), "Fant ikke ekte modellfil: {:?}", p);

    let gov = ResourceGovernor::new();
    let t_load = Instant::now();
    let gguf = GgufModelFile::open(p).expect("open real gemma 4 12b");
    let mut eng = Gemma4NativeEngine::from_gguf(&gguf).expect("load real gemma 4 12b");
    println!(
        "\n=== EKTE GEMMA 4 12B QAT Q4_0 BENCHMARK (lastet på {:.2}s, auto status: {}) ===",
        t_load.elapsed().as_secs_f64(),
        eng.get_hybrid_status().summary()
    );

    let run_bench = |label: &str, eng: &mut Gemma4NativeEngine, n_toks: usize| {
        eng.clear_state();
        let seed_toks: Vec<u32> = vec![2, 105, 2364, 107, 1599, 603, 573, 4748, 529, 9876, 106, 107];
        let _ = gov.run_in_optimal_pool(ResourceLevel::OptimalSubMax, || {
            eng.forward(&seed_toks, 0, true, None).unwrap()
        });
        let mut sampler = SelfMadeSampler::new(42, 0.7, 0.92);
        let mut hist: Vec<u32> = vec![100, 200, 300];
        // Warmup 3 tokens (inkl. CUDA Graph capture)
        for t in 0..3 {
            let tok = gov.run_in_optimal_pool(ResourceLevel::OptimalSubMax, || {
                eng.forward_and_sample_1tok((1000 + t) as u32, seed_toks.len() + t, &mut sampler, &hist, None).unwrap()
            });
            hist.push(tok);
        }
        let t0 = Instant::now();
        for t in 0..n_toks {
            let tok = gov.run_in_optimal_pool(ResourceLevel::OptimalSubMax, || {
                eng.forward_and_sample_1tok((1100 + t) as u32, seed_toks.len() + 3 + t, &mut sampler, &hist, None).unwrap()
            });
            hist.push(tok);
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "REAL 12B {:38}: {:6.2} tok/s ({:6.2} ms/tok) [graph={}]",
            label,
            n_toks as f64 / dt,
            dt * 1000.0 / n_toks as f64,
            eng.has_cached_graph()
        );
    };

    // 1. Auto-plassering (slik appen velger selv på 8 GB RTX 4060!)
    run_bench("Auto placement (default)", &mut eng, 24);

    // 2. Parallell Split-FFN ved 75%, 50%, 25% FFN på GPU (alle 48 lag GPU Attention!)
    eng.force_split_ffn_for_test(0.75, true);
    run_bench("Hybrid Split-FFN 75% GPU / 25% CPU", &mut eng, 16);

    eng.force_split_ffn_for_test(0.50, true);
    run_bench("Hybrid Split-FFN 50% GPU / 50% CPU", &mut eng, 12);

    eng.force_split_ffn_for_test(0.25, true);
    run_bench("Hybrid Split-FFN 25% GPU / 75% CPU", &mut eng, 8);

    // 3. Tradisjonell Prefix-splitt 50% (24/48 lag på GPU) til direkte sammenligning!
    eng.force_split_for_test(24, false, None, true);
    run_bench("Hybrid Prefix 50% (24/48 lag GPU)", &mut eng, 10);

    // 4. Pure RAM (0/48 lag GPU, output på CPU!)
    eng.force_split_for_test(0, false, None, false);
    run_bench("Pure RAM (0/48 GPU, CPU AVX2)", &mut eng, 6);
}
