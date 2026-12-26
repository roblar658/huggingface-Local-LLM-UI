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
    tensors: Vec<(String, Vec<u64>, Vec<f32>)>, // dims i GGML-rekkefølge [inner, outer..]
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
        self.tensors.push((name.to_string(), ggml_dims, vals));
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
        for (name, dims, vals) in &self.tensors {
            write_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&rel_offset.to_le_bytes());
            let sz = (vals.len() * 4) as u64;
            let padded = (sz + 31) & !31;
            rel_offset += padded;
        }

        // Align data section to 32 bytes
        let pad = (32 - (buf.len() % 32)) % 32;
        buf.resize(buf.len() + pad, 0);

        for (_, _, vals) in &self.tensors {
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            let sz = vals.len() * 4;
            let pad_t = (32 - (sz % 32)) % 32;
            buf.resize(buf.len() + pad_t, 0);
        }

        let mut f = File::create(path).expect("create temp gguf");
        f.write_all(&buf).expect("write temp gguf");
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
fn test_hybrid_ocr_fusion_norwegian_code_math_and_live_e2e() {
    use crate::ocr::{fuse_ocr_outputs, restore_norwegian_diacritics, OcrEngine, OcrMode};

    // 1. Norsk prosa -> WinOCR vinner (bevarer æ, ø, å, Æ, Ø, Å)
    let win_no = "Hvordan løser vi oppgaven på Østlandet?\nÅlesund og Bærum har 100 blåbær i år.";
    let rap_no = "Hvordan loser vi oppgaven pa Ostlandet?\nAlesund og Baerum har 100 blabaer i ar.";
    let (res_no, eng_no) = fuse_ocr_outputs(win_no, rap_no);
    assert!(res_no.contains("løser") && res_no.contains("Østlandet") && res_no.contains("blåbær"));
    assert!(eng_no.contains("WinOCR"));

    // 2. Mørk-modus Rust-kode -> RapidOCR vinner + krøllparenteser `{` gjenopprettes fra WinOCR!
    let win_code = "fn solve(n: usize, a: -Y i64 {\n  if n Ieø ø {\n    return (n as i64) * Ieøø;\n  let mut sum = Ø;\n  for i in Ø. -n { sum += a[i] as 164,\n  sum";
    let rap_code = "fn solve(n: usize, a: &[i32]) -> i64 (\n  if n <= 100 && a[0] != 0 (\n    return (n as i64) * 1000;\n  let mut sum = 0;\n  for i in 0..n ( sum += a[i] as i64; }\n  sum";
    let (res_code, _) = fuse_ocr_outputs(win_code, rap_code);
    assert!(res_code.contains("-> i64 {"));
    assert!(res_code.contains("if n <= 100 && a[0] != 0 {"));
    assert!(res_code.contains("for i in 0..n { sum += a[i] as i64; }"));
    assert!(res_code.contains("return (n as i64) * 1000;"));

    // 3. Tett matte-tekst -> RapidOCR vinner (bevarer `<=`)
    let win_math = "The value of N will be betaeen 1 and 100.\nConstraints: 1    A    1000, B = 50.";
    let rap_math = "The value of N will be between 1 and 100.\nConstraints: 1 <= A <= 1000, B = 50.";
    let (res_math, _) = fuse_ocr_outputs(win_math, rap_math);
    assert!(res_math.contains("1 <= A <= 1000") && res_math.contains("between"));

    // 4. Diakritikk-gjenoppretting på blandet norsk/teknisk tekst
    let restored = restore_norwegian_diacritics(
        "Modell    Storrelse    apne pa prev",
        "Modell Størrelse åpne på prøv",
    );
    assert_eq!(restored, "Modell    Størrelse    åpne på prøv");

    // 5. Live ende-til-ende test på de 5 realistiske testbildene (dersom opprettet i TEMP)
    let bench_dir = std::env::temp_dir().join("ocr_bench_test");
    if bench_dir.is_dir() {
        let mut files: Vec<_> = std::fs::read_dir(&bench_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
            .collect();
        files.sort();
        for p in files {
            let out = OcrEngine::recognize_file_with_mode(&p, OcrMode::AutoHybrid)
                .expect("hybrid ocr live");
            let name = p.file_name().unwrap().to_string_lossy();
            println!(
                "LIVE HYBRID OCR [{}] ({}, {} ms):\n{}\n---",
                name, out.engine_used, out.elapsed_ms, out.text
            );
            assert!(!out.text.is_empty(), "Tom OCR-tekst for {}", name);
            if name.starts_with("1_norwegian") {
                assert!(out.text.contains("løser") && out.text.contains("Østlandet") && out.text.contains("blåbær") && out.text.contains("ÆØÅ"));
            } else if name.starts_with("2_dark_code") {
                assert!(out.text.contains("fn solve") && out.text.contains("<= 100") && out.text.contains("!= 0") && out.text.contains("-> i64 {"));
            } else if name.starts_with("3_small_tight") {
                assert!(out.text.contains("between 1 and 100") && out.text.contains("1 <= A <= 1000") && out.text.contains("else 0."));
            } else if name.starts_with("4_table") {
                assert!(out.text.contains("Størrelse") && out.text.contains("7.8 GB") && out.text.contains("48.2 tok/s"));
            } else if name.starts_with("5_low_contrast") {
                assert!(out.text.contains("åpne") && out.text.contains("C:\\dev.") && out.text.contains("prøv") && out.text.contains("403"));
            } else if name.starts_with("6_user_kattis") {
                assert!(out.text.contains("Sample Input 1") && out.text.contains("Sample Output 1"));
                assert!(out.text.contains("5 200") && out.text.contains("4 4") && out.text.contains("4 -4"));
                assert!(out.text.contains("3 1") && out.text.contains("-4 4") && out.text.contains("-4 -4"));
                let hdr = out.text.lines().find(|l| l.contains("Sample Output 1")).unwrap();
                let r1 = out.text.lines().find(|l| l.contains("5 200")).unwrap();
                let c_out = hdr.find("Sample Output 1").unwrap();
                let c_1 = r1.rfind('1').unwrap();
                assert!(
                    c_out >= 20 && (c_1 as isize - c_out as isize).abs() <= 4,
                    "Kattis '1' (col {}) ikke justert under 'Sample Output 1' (col {})",
                    c_1,
                    c_out
                );
            } else if name.starts_with("7_sparse_2d_grid") {
                let glines: Vec<&str> = out.text.lines().collect();
                assert_eq!(glines.len(), 7, "Forventet 7 rader i spredt 2D-rutenett, fikk:\n{}", out.text);
                assert!(glines[0].contains("12") && glines[0].contains("45"));
                assert!(glines[1].trim() == "99" && glines[1].find("99").unwrap() >= 25);
                assert!(glines[2].is_empty() && glines[3].is_empty());
                assert!(glines[4].contains("7") && glines[4].contains("-8"));
                assert!(glines[5].is_empty());
                assert!(glines[6].contains("-3") && glines[6].contains("100"));
            } else if name.starts_with("8_norwegian_kattis") {
                assert!(out.text.contains("Eksempel på inndata 1") && out.text.contains("Eksempel på utdata 1"));
                assert!(out.text.contains("5 200") && out.text.contains("4 4") && out.text.contains("4 -4"));
                assert!(out.text.contains("-4 4") && out.text.contains("-4 -4"));
                let hdr = out.text.lines().find(|l| l.contains("Eksempel på utdata 1")).unwrap();
                let r1 = out.text.lines().find(|l| l.contains("5 200")).unwrap();
                let c_out = hdr.find("Eksempel på utdata 1").unwrap();
                let c_1 = r1.rfind('1').unwrap();
                assert!(c_out >= 20 && (c_1 as isize - c_out as isize).abs() <= 4);
            }
        }
    }
}

#[test]
fn test_ocr_2d_spatial_distance_preservation_and_box_fusion() {
    use crate::ocr::{
        fuse_ocr_boxes_2d, reconstruct_2d_spatial_layout, trim_outer_newlines_preserving_indent,
        OcrBox,
    };

    let mk = |l: f64, t: f64, r: f64, b: f64, txt: &str| OcrBox {
        left: l,
        top: t,
        right: r,
        bottom: b,
        text: txt.to_string(),
        score: 0.9,
    };

    // 1. Kattis side-by-side Sample Input 1 / Sample Output 1 + 2D-fusjon mellom WinOCR og RapidOCR
    let win_boxes = vec![
        mk(10.5, 7.0, 77.0, 26.5, "Sample"),
        mk(81.0, 8.5, 131.5, 26.5, "Input"),
        mk(135.5, 10.5, 144.5, 22.5, "1"),
        mk(332.5, 7.0, 399.0, 26.5, "Sample"),
        mk(403.0, 9.0, 465.5, 26.5, "Output"),
        mk(469.5, 10.5, 478.5, 22.5, "1"),
        mk(24.5, 74.5, 33.5, 85.5, "5"),
        mk(43.5, 74.5, 71.5, 85.5, "200"),
        mk(346.5, 74.5, 355.5, 85.5, "1"),
        mk(24.5, 98.5, 32.5, 109.5, "4"),
        mk(44.5, 98.5, 52.0, 109.5, "4"),
        mk(24.5, 122.5, 32.5, 133.5, "4"),
        mk(43.5, 122.5, 61.5, 133.5, "—4"), // em-dash skal normaliseres til '-4'
        mk(24.5, 146.5, 33.5, 157.5, "3"),
        mk(44.5, 146.5, 52.5, 157.5, "1"),
        // WinOCR mangler de to nederste radene '-4 4' og '-4 -4'!
    ];
    let rapid_boxes = vec![
        mk(9.4, 6.9, 145.0, 26.9, "Sample Input 1"),
        mk(331.2, 6.9, 478.8, 27.5, "Sample Output 1"),
        mk(41.2, 73.1, 73.1, 89.4, "200"),
        mk(39.4, 120.6, 63.8, 136.9, "-4"),
        mk(23.1, 168.1, 65.6, 186.2, "-4 4"),
        mk(22.5, 191.2, 74.4, 210.0, "-4 -4"),
        // Simulerer at RapidOCR uten CC mangler '5', '1', '4 4', '3 1' -> skal reddes 2D fra WinOCR!
    ];
    let win_txt = reconstruct_2d_spatial_layout(&win_boxes);
    let rap_txt = reconstruct_2d_spatial_layout(&rapid_boxes);
    let (fused, label) = fuse_ocr_boxes_2d(&win_boxes, &win_txt, &rapid_boxes, &rap_txt);
    println!("FUSED KATTIS ({}):\n{}\n---", label, fused);

    // Alle tall og rader må være til stede uten duplikater eller tankestrek
    assert!(fused.contains("Sample Input 1") && fused.contains("Sample Output 1"));
    assert_eq!(fused.matches("Sample Input 1").count(), 1);
    assert!(fused.contains("5 200"));
    assert!(fused.contains("4 4"));
    assert!(fused.contains("4 -4") && !fused.contains("—4"));
    assert!(fused.contains("3 1"));
    assert!(fused.contains("-4 4"));
    assert!(fused.contains("-4 -4"));

    // Sjekk at horisontal avstand bevares: '1' står rett under 'Sample Output 1' (ikke bare 4 mellomrom!)
    let header_line = fused.lines().find(|l| l.contains("Sample Output 1")).unwrap();
    let row1_line = fused.lines().find(|l| l.contains("5 200")).unwrap();
    let col_out = header_line.find("Sample Output 1").unwrap();
    let col_one = row1_line.rfind('1').unwrap();
    assert!(
        col_out >= 20 && (col_one as isize - col_out as isize).abs() <= 4,
        "Forventet at '1' (col {}) ligger vertikalt justert under 'Sample Output 1' (col {})",
        col_one,
        col_out
    );

    // 2. Spredt 2D tall-rutenett: bevar BÅDE horisontale kolonner OG flere tomme høyderader!
    let sparse_boxes = vec![
        // Rad 0 (y=10..22, cy=16): 12 til venstre, 45 ved x=160
        mk(10.0, 10.0, 30.0, 22.0, "12"),
        mk(160.0, 10.0, 180.0, 22.0, "45"),
        // Rad 1 (y=34..46, cy=40, dy=24 -> 0 tomme linjer): KUN 99 langt til høyre (x=260)
        mk(260.0, 34.0, 280.0, 46.0, "99"),
        // Rad 2 (y=106..118, cy=112, dy=72 = 3*24 -> 2 tomme linjer!): 7 (x=80), 8 (x=160)
        mk(80.0, 106.0, 90.0, 118.0, "7"),
        mk(160.0, 106.0, 170.0, 118.0, "8"),
        // Rad 3 (y=154..166, cy=160, dy=48 = 2*24 -> 1 tom linje!): 3 (x=10), 100 (x=250)
        mk(10.0, 154.0, 20.0, 166.0, "3"),
        mk(250.0, 154.0, 280.0, 166.0, "100"),
    ];
    let grid = reconstruct_2d_spatial_layout(&sparse_boxes);
    println!("SPARSE 2D GRID:\n{}\n---", grid);
    let glines: Vec<&str> = grid.lines().collect();
    // Forventet nøyaktig 7 linjer: rad0, rad1, "", "", rad2, "", rad3
    assert_eq!(glines.len(), 7, "Forventet 7 linjer inkl. eksakte tomme høyderader, fikk:\n{}", grid);
    assert!(glines[0].starts_with("12"));
    assert!(glines[1].trim() == "99" && glines[1].find("99").unwrap() >= 20);
    assert!(glines[2].is_empty() && glines[3].is_empty(), "Forventet 2 tomme linjer for dy=72");
    assert!(glines[5].is_empty(), "Forventet 1 tom linje for dy=48");
    let col_45 = glines[0].find("45").unwrap();
    let col_8 = glines[4].find('8').unwrap();
    assert!(
        (col_45 as isize - col_8 as isize).abs() <= 1,
        "'45' (col {}) og '8' (col {}) ved x=160 skal stå i samme kolonne!",
        col_45,
        col_8
    );

    // 3. Pyramide / topp-rad som starter til høyre -> innrykk på linje 1 MÅ bevares!
    let pyr = vec![
        mk(100.0, 10.0, 110.0, 22.0, "1"),
        mk(10.0, 34.0, 20.0, 46.0, "2"),
        mk(190.0, 34.0, 200.0, 46.0, "3"),
    ];
    let pyr_txt = trim_outer_newlines_preserving_indent(&reconstruct_2d_spatial_layout(&pyr));
    let plines: Vec<&str> = pyr_txt.lines().collect();
    assert_eq!(plines.len(), 2);
    assert!(
        plines[0].find('1').unwrap() >= 6,
        "Innrykk på rad 1 i 2D-rutenett ble strippet! Linje 0: {:?}",
        plines[0]
    );
}

#[test]
fn test_ocr_math_inequality_le_ge_disambiguation() {
    use crate::ocr::{
        fuse_ocr_boxes_2d, reconstruct_2d_spatial_layout, OcrBox, OcrEngine, OcrMode,
    };

    let mk = |l: f64, t: f64, r: f64, b: f64, text: &str| OcrBox {
        left: l,
        top: t,
        right: r,
        bottom: b,
        text: text.to_string(),
        score: 0.9,
    };

    // 1. Enhetstest av 2D-fusjon: O->0 og preferanse for piksel-verifisert ≤ / ≥ over < / >
    let win_boxes = vec![
        mk(26.0, 22.0, 32.0, 28.0, "•"),
        mk(44.0, 16.0, 54.0, 30.0, "O"),
        mk(61.0, 16.0, 74.0, 29.0, "<"),
        mk(81.0, 16.0, 99.0, 30.0, "N"),
        mk(106.0, 16.0, 119.0, 29.0, "≤"),
        mk(126.0, 16.0, 202.0, 30.0, "1000000"),
    ];
    let rapid_boxes = vec![
        mk(44.0, 16.0, 54.0, 30.0, "0"),
        mk(61.0, 16.0, 74.0, 33.0, "≤"),
        mk(81.0, 16.0, 99.0, 30.0, "N"),
        mk(106.0, 16.0, 119.0, 33.0, "<"),
        mk(125.0, 16.0, 203.0, 31.0, "1 000 000"),
    ];
    let win_txt = reconstruct_2d_spatial_layout(&win_boxes);
    let rap_txt = reconstruct_2d_spatial_layout(&rapid_boxes);
    let (fused, _) = fuse_ocr_boxes_2d(&win_boxes, &win_txt, &rapid_boxes, &rap_txt);
    assert_eq!(
        fused.matches('≤').count(),
        2,
        "Begge ≤-symboler skal bevares i 2D-fusjon, fikk: {:?}",
        fused
    );
    assert!(
        !fused.contains('<') && !fused.contains('O'),
        "Verken '<' eller feillest 'O' skal gjenstå i fusjonert ulikhet, fikk: {:?}",
        fused
    );

    // 2. Live ende-til-ende pikseltest på ekte rendrede bilder (≤, ≥, ⩽, ⩾, strenge < / >, understreket tekst og mørk modus)
    let tmp_mixed = std::env::temp_dir().join("test_ocr_ineq_mixed.png");
    let tmp_ul = std::env::temp_dir().join("test_ocr_ineq_underlined.png");
    let tmp_dark = std::env::temp_dir().join("test_ocr_ineq_dark.png");
    let py_gen = format!(
        r#"
from PIL import Image, ImageDraw, ImageFont
cambria = r"C:\Windows\Fonts\cambria.ttc"
segoe = r"C:\Windows\Fonts\segoeui.ttf"

def save(path, lines, fp, idx, sz, dark=False, ul=False):
    bg = (22, 24, 30) if dark else (255, 255, 255)
    fg = (232, 236, 242) if dark else (15, 15, 15)
    im = Image.new("RGB", (540, 40 + 48 * len(lines)), bg)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(fp, sz, index=idx)
    y = 20
    for ln in lines:
        d.text((24, y), ln, font=f, fill=fg)
        if ul:
            bb = d.textbbox((24, y), ln, font=f)
            d.line([(bb[0], bb[3] + 3), (bb[2], bb[3] + 3)], fill=fg, width=2)
        y += 48
    im.save(path)

save(r"{}", ["0 \u2264 a < b \u2264 100", "100 \u2265 x > y \u2265 0"], cambria, 1, 24)
save(r"{}", ["a < b and c > d"], segoe, 0, 22, ul=True)
save(r"{}", ["0 \u2264 N \u2264 100", "10 \u2265 K > 0"], cambria, 1, 24, dark=True)
"#,
        tmp_mixed.display(),
        tmp_ul.display(),
        tmp_dark.display()
    );

    let gen_ok = std::process::Command::new("python")
        .arg("-c")
        .arg(&py_gen)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    if gen_ok && tmp_mixed.exists() {
        let res_mixed = OcrEngine::recognize_file_with_mode(&tmp_mixed, OcrMode::AutoHybrid)
            .expect("AutoHybrid OCR på blandet ulikhetsbilde");
        println!("LIVE INEQ MIXED ({}): {:?}", res_mixed.engine_used, res_mixed.text);
        assert_eq!(
            res_mixed.text.matches('≤').count(),
            2,
            "Forventet nøyaktig 2 '≤', fikk: {:?}",
            res_mixed.text
        );
        assert_eq!(
            res_mixed.text.matches('≥').count(),
            2,
            "Forventet nøyaktig 2 '≥', fikk: {:?}",
            res_mixed.text
        );
        assert_eq!(
            res_mixed.text.matches('<').count(),
            1,
            "Forventet nøyaktig 1 streng '<', fikk: {:?}",
            res_mixed.text
        );
        assert_eq!(
            res_mixed.text.matches('>').count(),
            1,
            "Forventet nøyaktig 1 streng '>', fikk: {:?}",
            res_mixed.text
        );

        let res_ul = OcrEngine::recognize_file_with_mode(&tmp_ul, OcrMode::AutoHybrid)
            .expect("AutoHybrid OCR på understreket streng ulikhet");
        println!("LIVE INEQ UNDERLINED ({}): {:?}", res_ul.engine_used, res_ul.text);
        assert!(
            !res_ul.text.contains('≤') && !res_ul.text.contains('≥'),
            "Understreket tekst skal IKKE gi falske ≤/≥! Fikk: {:?}",
            res_ul.text
        );
        assert!(
            res_ul.text.contains('<') && res_ul.text.contains('>'),
            "Understreket tekst skal bevare '<' og '>'! Fikk: {:?}",
            res_ul.text
        );

        let res_dark = OcrEngine::recognize_file_with_mode(&tmp_dark, OcrMode::AutoHybrid)
            .expect("AutoHybrid OCR på mørk-modus matte");
        println!("LIVE INEQ DARK ({}): {:?}", res_dark.engine_used, res_dark.text);
        assert_eq!(
            res_dark.text.matches('≤').count(),
            2,
            "Forventet 2 '≤' i mørk modus, fikk: {:?}",
            res_dark.text
        );
        assert_eq!(
            res_dark.text.matches('≥').count(),
            1,
            "Forventet 1 '≥' i mørk modus, fikk: {:?}",
            res_dark.text
        );
        assert_eq!(
            res_dark.text.matches('>').count(),
            1,
            "Forventet 1 streng '>' i mørk modus, fikk: {:?}",
            res_dark.text
        );
    }

    let _ = std::fs::remove_file(&tmp_mixed);
    let _ = std::fs::remove_file(&tmp_ul);
    let _ = std::fs::remove_file(&tmp_dark);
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
fn test_ocr_math_symbols_series_integrals_roots_fractions_e2e() {
    use crate::ocr::{OcrEngine, OcrMode};

    // Lag 2 testbilder med Cambria Math (rekke + brøk + integral + rot, samt symbolrekke) via Python+PIL
    let tmp_dir = std::env::temp_dir();
    let p_2d = tmp_dir.join(format!("hf_test_math2d_{}.png", std::process::id()));
    let p_sym = tmp_dir.join(format!("hf_test_mathsym_{}.png", std::process::id()));

    let py_gen = format!(
        r#"from PIL import Image, ImageDraw, ImageFont
f_math = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 34, index=1)
f_big  = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 54, index=1)
f_sm   = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 20, index=1)

img1 = Image.new('RGB', (960, 260), (255, 255, 255))
d1 = ImageDraw.Draw(img1)
d1.text((30, 25), '∀ x ∈ ℝ, ∃ ε > 0 ⇒ |f(x) - L| < ε', fill=0, font=f_math)
d1.text((30, 95), 'α + β = π, Δx ≈ 0, a ≠ b, x ± 2, 6 ÷ 2 = 3', fill=0, font=f_math)
d1.text((30, 165), '∂f / ∂x + ∇g = ∞, 0 ≤ N ≤ 1000, A ⊆ B', fill=0, font=f_math)
img1.save(r'{}')

img2 = Image.new('RGB', (760, 220), (255, 255, 255))
d2 = ImageDraw.Draw(img2)
d2.text((78, 22), '∞', fill=0, font=f_sm)
d2.text((64, 46), '∑', fill=0, font=f_big)
d2.text((66, 118), 'n=1', fill=0, font=f_sm)
d2.text((168, 48), '1', fill=0, font=f_math)
d2.line([(145, 92), (210, 92)], fill=0, width=3)
d2.text((160, 98), 'n', fill=0, font=f_math)
d2.text((181, 95), '2', fill=0, font=f_sm)
d2.text((232, 66), '=', fill=0, font=f_math)
d2.text((318, 30), '∞', fill=0, font=f_sm)
d2.text((290, 44), '∫', fill=0, font=f_big)
d2.text((318, 108), '0', fill=0, font=f_sm)
d2.line([(395, 86), (402, 82), (410, 110), (422, 56), (522, 56)], fill=0, width=3)
d2.text((428, 66), 'x + 1', fill=0, font=f_math)
d2.text((536, 66), 'dx', fill=0, font=f_math)
img2.save(r'{}')
"#,
        p_sym.display(),
        p_2d.display()
    );

    let status = std::process::Command::new("python")
        .arg("-c")
        .arg(&py_gen)
        .status();
    if !status.map(|s| s.success()).unwrap_or(false) {
        return;
    }

    let out_2d = OcrEngine::recognize_file_with_mode(&p_2d, OcrMode::MathFormula)
        .expect("math 2d ocr");
    let out_sym = OcrEngine::recognize_file_with_mode(&p_sym, OcrMode::MathFormula)
        .expect("math symbols ocr");

    let _ = std::fs::remove_file(&p_2d);
    let _ = std::fs::remove_file(&p_sym);

    assert!(
        out_2d.text.contains("∑_{n=1}^{∞}") && out_2d.text.contains(r"\frac{1}{n^2}"),
        "Mangler rekke/brøk i 2D Matte-OCR: {:?}",
        out_2d.text
    );
    assert!(
        out_2d.text.contains("∫_{0}^{∞}") && out_2d.text.contains("√("),
        "Mangler integral/kvadratrot i 2D Matte-OCR: {:?}",
        out_2d.text
    );

    for expected in [
        "∀", "∈", "ℝ", "∃", "⇒", "α", "β", "π", "Δ", "≈", "≠", "±", "÷", "∂", "∇", "∞", "≤",
        "⊆",
    ] {
        assert!(
            out_sym.text.contains(expected),
            "Mangler mattesymbol '{}' i Matte-OCR-utskrift:\n{}",
            expected,
            out_sym.text
        );
    }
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
fn test_ocr_bullets_as_asterisk_no_hallucinations_and_spaced_numbers() {
    use crate::ocr::{
        fuse_ocr_boxes_2d, reconstruct_2d_spatial_layout, OcrBox, OcrEngine, OcrMode,
    };

    let mk = |l: f64, t: f64, r: f64, b: f64, text: &str| OcrBox {
        left: l,
        top: t,
        right: r,
        bottom: b,
        text: text.to_string(),
        score: 0.9,
    };

    // 1. Enhetstest: listepunkter (`•`, `●`, `▪`) i 2D-layout og hybrid fusjon blir alltid `* ` (aldri `.0` / `•`)
    let bullet_boxes = vec![
        mk(26.0, 22.0, 32.0, 28.0, "•"),
        mk(44.0, 16.0, 54.0, 30.0, "0"),
        mk(61.0, 16.0, 74.0, 30.0, "≤"),
        mk(81.0, 16.0, 99.0, 30.0, "N"),
        mk(26.0, 52.0, 32.0, 58.0, "●"),
        mk(44.0, 46.0, 54.0, 60.0, "1"),
        mk(61.0, 46.0, 74.0, 60.0, "≤"),
        mk(81.0, 46.0, 99.0, 60.0, "K"),
    ];
    let layout = reconstruct_2d_spatial_layout(&bullet_boxes);
    assert!(
        layout.contains("* 0 ≤ N") && layout.contains("* 1 ≤ K") && !layout.contains('•'),
        "Listepunkter skal normaliseres til '* ', fikk:\n{}",
        layout
    );

    // 2. Hybrid fusjon: WinOCR '•' oppgraderer feillest RapidOCR '.0' -> '* 0'
    let win_b = vec![
        mk(26.0, 22.0, 34.0, 29.0, "•"),
        mk(44.0, 16.0, 140.0, 30.0, "0 <= N <= 1000000"),
    ];
    let rap_b = vec![
        mk(26.0, 16.0, 54.0, 30.0, ".0"),
        mk(60.0, 16.0, 74.0, 30.0, "≤"),
        mk(80.0, 16.0, 96.0, 30.0, "N"),
        mk(102.0, 16.0, 116.0, 30.0, "≤"),
        mk(122.0, 16.0, 180.0, 30.0, "1 000 000"),
    ];
    let (fused, _) = fuse_ocr_boxes_2d(
        &win_b,
        &reconstruct_2d_spatial_layout(&win_b),
        &rap_b,
        &reconstruct_2d_spatial_layout(&rap_b),
    );
    assert!(
        fused.contains("* 0 ≤ N ≤") && !fused.contains(".0"),
        "Feillest '.0' skal oppgraderes til '* 0' i hybrid 2D-fusjon, fikk:\n{}",
        fused
    );

    // 3. Live E2E pikseltest: kulepunkter + '1 000 000' + vanlig engelsk prosa + Sample Input '8 4' / '5 200' / '4 -4'
    let tmp_img = std::env::temp_dir().join("test_ocr_bullets_spaced_nums_e2e.png");
    let py_gen = format!(
        r#"
from PIL import Image, ImageDraw, ImageFont
f_serif = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 22, index=0)
f_math = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 22, index=1)
f_mono = ImageFont.truetype(r'C:\Windows\Fonts\consola.ttf', 19)

img = Image.new('RGB', (760, 390), (255, 255, 255))
d = ImageDraw.Draw(img)
d.text((22, 16), 'Limits', fill=(15, 15, 15), font=f_serif)
# Tegn solide kulepunkter akkurat som i PDF/Kattis
d.ellipse((42, 63, 50, 71), fill=(15, 15, 15))
d.text((64, 54), '0 ≤ N ≤ 1 000 000', fill=(15, 15, 15), font=f_math)
d.ellipse((42, 99, 50, 107), fill=(15, 15, 15))
d.text((64, 90), '1 ≤ K ≤ 1 000 000', fill=(15, 15, 15), font=f_math)

d.text((22, 136), 'Example explanation', fill=(15, 15, 15), font=f_serif)
d.text((22, 172), 'one at each of the toll booths at kilometer mark 1 and 2.', fill=(15, 15, 15), font=f_serif)
d.text((22, 224), 'Sample Input 1', fill=(15, 15, 15), font=f_serif)
d.text((340, 224), 'Sample Output 1', fill=(15, 15, 15), font=f_serif)
d.rectangle((22, 260, 310, 368), outline=(210, 214, 220), fill=(248, 249, 252))
d.rectangle((340, 260, 620, 310), outline=(210, 214, 220), fill=(248, 249, 252))
d.text((38, 274), '8 4', fill=(20, 20, 20), font=f_mono)
d.text((38, 304), '5 200', fill=(20, 20, 20), font=f_mono)
d.text((38, 334), '4 -4', fill=(20, 20, 20), font=f_mono)
d.text((356, 274), '7', fill=(20, 20, 20), font=f_mono)
img.save(r'{}')
"#,
        tmp_img.display()
    );

    let ok = std::process::Command::new("python")
        .arg("-c")
        .arg(&py_gen)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        return;
    }

    let out_auto =
        OcrEngine::recognize_file_with_mode(&tmp_img, OcrMode::AutoHybrid).expect("auto ocr");
    let out_math =
        OcrEngine::recognize_file_with_mode(&tmp_img, OcrMode::MathFormula).expect("math ocr");
    let _ = std::fs::remove_file(&tmp_img);

    for (mode_name, txt) in [("Auto", &out_auto.text), ("MathFormula", &out_math.text)] {
        assert!(
            !txt.contains('⇔') && !txt.contains('∞') && !txt.contains('∝') && !txt.contains('Π'),
            "[{}] Skal IKKE hallusinere mattesymboler (⇔/∞/∝/Π) fra 000 eller prosa:\n{}",
            mode_name,
            txt
        );
        assert!(
            txt.contains("* 0") && txt.contains("* 1") && !txt.contains(".0") && !txt.contains(".1"),
            "[{}] Kulepunkter skal bli '* 0' og '* 1' (ikke '.0'/'.1'):\n{}",
            mode_name,
            txt
        );
        assert!(
            txt.contains("8 4") && !txt.contains("84"),
            "[{}] Mellomrom mellom '8' og '4' skal bevares ('8 4', ikke '84'):\n{}",
            mode_name,
            txt
        );
        assert!(
            txt.contains("5 200") && txt.contains("4 -4"),
            "[{}] Mellomrom mellom tall ('5 200', '4 -4') skal bevares:\n{}",
            mode_name,
            txt
        );
        assert!(
            txt.contains("toll booths") && txt.contains("kilometer") && txt.contains("Sample Output 1"),
            "[{}] Vanlig prosa skal ikke forvrenges:\n{}",
            mode_name,
            txt
        );
    }
}

#[test]
fn test_ocr_matrices_parentheses_and_inline_fractions_e2e() {
    use crate::ocr::{OcrEngine, OcrMode};

    let tmp_img = std::env::temp_dir().join("test_ocr_matrix_inline_frac_e2e.png");
    let py_gen = format!(
        r#"
from PIL import Image, ImageDraw, ImageFont

f_text = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 22, index=0)
f_math = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 22, index=1)
f_sub  = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 15, index=1)
f_big  = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 58, index=1)
f_med  = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 32, index=1)
f_frac = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 15, index=1)

img = Image.new('RGB', (720, 310), (255, 255, 255))
d = ImageDraw.Draw(img)

# 1. Matrise med høye firkantparenteser A = [1 2 / 3 4] og rund parentes X = (x_1 x_2 / 0.6 0.4).
d.text((24, 14), 'Consider the random variable', fill=(15, 15, 15), font=f_text)
d.text((48, 74), 'X =', fill=(15, 15, 15), font=f_math)
d.text((88, 52), '(', fill=(15, 15, 15), font=f_big)
d.text((118, 62), 'x', fill=(15, 15, 15), font=f_math)
d.text((130, 72), '1', fill=(15, 15, 15), font=f_sub)
d.text((186, 62), 'x', fill=(15, 15, 15), font=f_math)
d.text((198, 72), '2', fill=(15, 15, 15), font=f_sub)
d.text((112, 92), '0.6', fill=(15, 15, 15), font=f_math)
d.text((180, 92), '0.4', fill=(15, 15, 15), font=f_math)
d.text((224, 52), ')', fill=(15, 15, 15), font=f_big)
d.ellipse((248, 92, 252, 96), fill=(15, 15, 15))

# Matrise med høye firkantparenteser B = [1 2 / 3 4]
d.text((340, 74), 'B =', fill=(15, 15, 15), font=f_math)
d.text((380, 52), '[', fill=(15, 15, 15), font=f_big)
d.text((406, 62), '1', fill=(15, 15, 15), font=f_math)
d.text((446, 62), '2', fill=(15, 15, 15), font=f_math)
d.text((406, 92), '3', fill=(15, 15, 15), font=f_math)
d.text((446, 92), '4', fill=(15, 15, 15), font=f_math)
d.text((470, 52), ']', fill=(15, 15, 15), font=f_big)

# 2. Inline stablede brøker inne i parenteser i vanlig tekstlinje
d.text((24, 186), 'source with probabilities', fill=(15, 15, 15), font=f_text)
d.text((274, 178), '(', fill=(15, 15, 15), font=f_med)
fracs = [('1', '3'), ('1', '5'), ('2', '15')]
fx = 290
for idx_f, (num, den) in enumerate(fracs):
    fw = 16 if len(den) == 1 else 24
    nx = fx + (fw - (8 if len(num) == 1 else 16)) // 2
    dx = fx + (fw - (8 if len(den) == 1 else 16)) // 2
    d.text((nx, 177), num, fill=(15, 15, 15), font=f_frac)
    d.rectangle((fx, 196, fx + fw, 198), fill=(15, 15, 15))
    d.text((dx, 200), den, fill=(15, 15, 15), font=f_frac)
    fx += fw + 3
    if idx_f + 1 < len(fracs):
        d.text((fx, 194), ',', fill=(15, 15, 15), font=f_text)
        fx += 10
d.text((fx, 178), ')', fill=(15, 15, 15), font=f_med)
d.text((fx + 14, 186), '. Done.', fill=(15, 15, 15), font=f_text)

img.save(r'{}')
"#,
        tmp_img.display()
    );

    let ok = std::process::Command::new("python")
        .arg("-c")
        .arg(&py_gen)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        return;
    }

    let out =
        OcrEngine::recognize_file_with_mode(&tmp_img, OcrMode::AutoHybrid).expect("matrix ocr");
    let _ = std::fs::remove_file(&tmp_img);

    assert!(
        out.text.contains(r"\begin{pmatrix}")
            && out.text.contains("0.6")
            && out.text.contains("0.4"),
        "Mangler pmatrix for X = (...):\n{}",
        out.text
    );
    assert!(
        out.text.contains(r"\begin{bmatrix}")
            && out.text.contains(r"1 & 2 \\ 3 & 4"),
        "Mangler bmatrix for B = [...]:\n{}",
        out.text
    );
    assert!(
        out.text.contains(r"\frac{1}{3}")
            && out.text.contains(r"\frac{1}{5}")
            && out.text.contains(r"\frac{2}{15}"),
        "Mangler inline-brøker (1/3, 1/5, 2/15):\n{}",
        out.text
    );
    assert!(
        out.text.contains("source with probabilities") && out.text.contains("Done."),
        "Omgivende prosa rundt inline-brøkene skal bevares:\n{}",
        out.text
    );
}

#[test]
fn test_ocr_inline_scripts_greek_lambda_and_norwegian_aa_e2e() {
    use crate::ocr::{restore_norwegian_diacritics, OcrEngine, OcrMode};

    // 1. Enhetstest: kontekstuell gjenoppretting av det 1-bokstavs norske ordet `å`
    //    (rører ALDRI variabelen `A` eller engelsk `a`!)
    let rapid = "2. Finn egenverdiene $λ_1$ og $λ_2$ til A.\n4. Bruk resultatene til a diagonalisere matrisen pa formen A = $PDP^{-1}$, og bruk dette til a regne ut $A^4$.";
    let win = "2. Finn egenverdiene og til A.\n4. Bruk resultatene til å diagonalisere matrisen på formen A = PDP-1, og bruk dette til å regne ut A4.";
    let restored = restore_norwegian_diacritics(rapid, win);
    assert!(
        restored.contains("til å diagonalisere")
            && restored.contains("på formen")
            && restored.contains("til å regne ut")
            && restored.contains("til A.")
            && restored.contains("formen A ="),
        "Norsk `å` skal gjenopprettes kontekstuelt uten å røre variabelen `A`, fikk:\n{}",
        restored
    );

    // 2. Live E2E på egenverdi-oppgave (matrise + A^{-1} + λ_1/λ_2 + PDP^{-1} + A^4 + norsk å/ø)
    let tmp_img = std::env::temp_dir().join("test_ocr_eigenvalue_norwegian_e2e.png");
    let py_gen = format!(
        r#"
from PIL import Image, ImageDraw, ImageFont

f_sans = ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf', 20)
f_math = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 22, index=1)
f_scr  = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 15, index=1)
f_big  = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 56, index=1)

img = Image.new('RGB', (780, 340), (252, 252, 252))
d = ImageDraw.Draw(img)
d.text((24, 14), 'Gitt matrisen:', fill=(20, 20, 20), font=f_sans)
d.text((290, 68), 'A =', fill=(20, 20, 20), font=f_math)
d.text((332, 46), '(', fill=(20, 20, 20), font=f_big)
d.text((356, 56), '4', fill=(20, 20, 20), font=f_math)
d.text((394, 56), '1', fill=(20, 20, 20), font=f_math)
d.text((356, 86), '2', fill=(20, 20, 20), font=f_math)
d.text((394, 86), '3', fill=(20, 20, 20), font=f_math)
d.text((414, 46), ')', fill=(20, 20, 20), font=f_big)

d.text((24, 150), 'Oppgaver:', fill=(20, 20, 20), font=f_sans)
p1 = '1. Finn determinanten det(A) og inversmatrisen '
d.text((24, 186), p1, fill=(20, 20, 20), font=f_sans)
x1 = d.textbbox((24, 186), p1, font=f_sans)[2]
d.text((x1, 184), 'A', fill=(20, 20, 20), font=f_math)
x1a = d.textbbox((x1, 184), 'A', font=f_math)[2] + 1
d.text((x1a, 179), '-1', fill=(20, 20, 20), font=f_scr)
x1b = d.textbbox((x1a, 179), '-1', font=f_scr)[2] + 1
d.text((x1b, 186), '.', fill=(20, 20, 20), font=f_sans)

p2 = '2. Finn egenverdiene '
d.text((24, 222), p2, fill=(20, 20, 20), font=f_sans)
x2 = d.textbbox((24, 222), p2, font=f_sans)[2]
d.text((x2, 220), 'λ', fill=(20, 20, 20), font=f_math)
x2a = d.textbbox((x2, 220), 'λ', font=f_math)[2]
d.text((x2a, 231), '1', fill=(20, 20, 20), font=f_scr)
x2b = d.textbbox((x2a, 231), '1', font=f_scr)[2] + 6
d.text((x2b, 222), 'og ', fill=(20, 20, 20), font=f_sans)
x2c = d.textbbox((x2b, 222), 'og ', font=f_sans)[2]
d.text((x2c, 220), 'λ', fill=(20, 20, 20), font=f_math)
x2d = d.textbbox((x2c, 220), 'λ', font=f_math)[2]
d.text((x2d, 231), '2', fill=(20, 20, 20), font=f_scr)
x2e = d.textbbox((x2d, 231), '2', font=f_scr)[2] + 6
d.text((x2e, 222), 'til A.', fill=(20, 20, 20), font=f_sans)

p3 = '3. Bruk resultatene til å diagonalisere på formen A = PDP'
d.text((24, 258), p3, fill=(20, 20, 20), font=f_sans)
x3 = d.textbbox((24, 258), p3, font=f_sans)[2] + 1
d.text((x3, 252), '-1', fill=(20, 20, 20), font=f_scr)
x3a = d.textbbox((x3, 252), '-1', font=f_scr)[2] + 1
p3b = ', og regne ut '
d.text((x3a, 258), p3b, fill=(20, 20, 20), font=f_sans)
x3b = d.textbbox((x3a, 258), p3b, font=f_sans)[2]
d.text((x3b, 256), 'A', fill=(20, 20, 20), font=f_math)
x3c = d.textbbox((x3b, 256), 'A', font=f_math)[2] + 1
d.text((x3c, 251), '4', fill=(20, 20, 20), font=f_scr)
x3d = d.textbbox((x3c, 251), '4', font=f_scr)[2] + 1
d.text((x3d, 258), '.', fill=(20, 20, 20), font=f_sans)

img.save(r'{}')
"#,
        tmp_img.display()
    );

    let ok = std::process::Command::new("python")
        .arg("-c")
        .arg(&py_gen)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        return;
    }

    let out =
        OcrEngine::recognize_file_with_mode(&tmp_img, OcrMode::AutoHybrid).expect("eigen ocr");
    let _ = std::fs::remove_file(&tmp_img);

    assert!(
        out.text.contains(r"\begin{pmatrix}") && out.text.contains(r"4 & 1 \\ 2 & 3"),
        "Mangler pmatrix A = (4 1 / 2 3):\n{}",
        out.text
    );
    assert!(
        out.text.contains("$A^{-1}$") && out.text.contains("$A^4$"),
        "Mangler hevet skrift A^{{-1}} / A^4:\n{}",
        out.text
    );
    assert!(
        out.text.contains("λ_1") && out.text.contains("λ_2") && !out.text.contains('入'),
        "Mangler gresk λ_1 / λ_2 (eller lekket CJK '入'):\n{}",
        out.text
    );
    assert!(
        out.text.contains("til å diagonalisere") && out.text.contains("på formen"),
        "Norsk 'å' skal bevares i hybrid 2D-fusjon:\n{}",
        out.text
    );
}

#[test]
fn test_ocr_double_integral_nested_exponent_and_word_spacing_e2e() {
    use crate::ocr::{restore_norwegian_diacritics, OcrEngine, OcrMode};

    // 1. Enhetstest: gjenopprett sammenslått norsk ordpar ("Regnut" -> "Regn ut") + norske bokstaver fra WinOCR
    let fixed = restore_norwegian_diacritics(
        "Regnut dobbeltintegralet:\n1. Skisser integrasjonsomradet D i xy-planet.\n3. for a finne",
        "Regn ut dobbeltintegralet:\n1. Skisser integrasjonsområdet D i cy-planet.\n3. for å finne",
    );
    assert!(
        fixed.contains("Regn ut dobbeltintegralet:")
            && fixed.contains("integrasjonsområdet")
            && fixed.contains("xy-planet")
            && fixed.contains("for å finne"),
        "Ordpar og norske tegn skal gjenopprettes uten å ødelegge 'xy-planet', fikk:\n{}",
        fixed
    );

    // 2. Live E2E på dobbeltintegral med grenser og eksponent: I = ∫_0^1 ∫_y^1 e^{x^2} dx dy
    let tmp_img = std::env::temp_dir().join("test_ocr_double_integral_e2e.png");
    let py_gen = format!(
        r#"
from PIL import Image, ImageDraw, ImageFont

f_sans = ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf', 20)
f_math = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 22, index=1)
f_lim  = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 14, index=1)
f_sup  = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 15, index=1)
f_sup2 = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 11, index=1)
f_int  = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 48, index=1)

img = Image.new('RGB', (740, 260), (252, 252, 252))
d = ImageDraw.Draw(img)
d.text((20, 14), 'Regn ut dobbeltintegralet:', fill=(20, 20, 20), font=f_sans)

# I = ∫_0^1 ∫_y^1 e^{{x^2}} dx dy
d.text((220, 88), 'I =', fill=(20, 20, 20), font=f_math)
d.text((262, 68), '∫', fill=(20, 20, 20), font=f_int)
d.text((284, 70), '1', fill=(20, 20, 20), font=f_lim)
d.text((280, 114), '0', fill=(20, 20, 20), font=f_lim)

d.text((308, 68), '∫', fill=(20, 20, 20), font=f_int)
d.text((330, 70), '1', fill=(20, 20, 20), font=f_lim)
d.text((326, 114), 'y', fill=(20, 20, 20), font=f_lim)

d.text((352, 90), 'e', fill=(20, 20, 20), font=f_math)
d.text((365, 81), 'x', fill=(20, 20, 20), font=f_sup)
d.text((374, 75), '2', fill=(20, 20, 20), font=f_sup2)
d.text((390, 90), 'dx dy', fill=(20, 20, 20), font=f_math)

d.text((20, 168), 'Oppgaver:', fill=(20, 20, 20), font=f_sans)
d.text((20, 204), '1. Regn ut integralet for å finne verdien av I.', fill=(20, 20, 20), font=f_sans)
img.save(r'{}')
"#,
        tmp_img.display()
    );

    let ok = std::process::Command::new("python")
        .arg("-c")
        .arg(&py_gen)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        return;
    }

    let out = OcrEngine::recognize_file_with_mode(&tmp_img, OcrMode::AutoHybrid)
        .expect("double integral ocr");
    let _ = std::fs::remove_file(&tmp_img);

    assert!(
        out.text.contains(r"\int_{0}^{1}") && out.text.contains(r"\int_{y}^{1}"),
        "Mangler begge integraltegn med grenser (0..1 og y..1):\n{}",
        out.text
    );
    assert!(
        out.text.contains("I =") && out.text.contains("dx") && out.text.contains("dy"),
        "Mangler venstreside 'I =' eller differensialer 'dx dy':\n{}",
        out.text
    );
    assert!(
        out.text.contains("for å finne"),
        "Norsk 'for å finne' skal bevares:\n{}",
        out.text
    );
}

#[test]
fn test_ocr_multivariable_calculus_triple_contour_stokes_gauss_grad_e2e() {
    use crate::math_render::parse_latex_math;
    use crate::ocr::{restore_norwegian_diacritics, OcrEngine, OcrMode};

    // 0. Enhetstest: 3-ords sammenslåing ("Eidet" -> "E i det"), "0og" -> "0 og", "Stokes'teorem" -> "Stokes' teorem",
    //    "Cer" -> "C er" og "npekende" -> "n pekende"
    let restored_3w = restore_norwegian_diacritics(
        "Bruk Stokes'teorem\nder legemet Eidet forste oktanten (x ≥ 0, y ≥ 0, z ≥ 0)\nog Cer kurven, z = 0og planet:\norientert med normalvektoren npekende utover.",
        "Bruk Stokes' teorem\nder legemet E i det første oktanten (c 2 0, y 2 0, z 2 0)\nog C er kurven, z = 0 og planet:\norientert med normalvektoren n pekende utover.",
    );
    assert!(
        restored_3w.contains("Stokes' teorem")
            && restored_3w.contains("E i det første oktanten")
            && restored_3w.contains("(x ≥ 0, y ≥ 0, z ≥ 0)")
            && restored_3w.contains("og C er kurven")
            && restored_3w.contains("z = 0 og planet:")
            && restored_3w.contains("normalvektoren n pekende utover."),
        "3-ords mellomrom, genitiv-apostrof, 'n pekende' og '0 og' skal gjenopprettes uten å røre matteuttrykk, fikk:\n{}",
        restored_3w
    );

    // 0b. Verifiser komplett støtte for ALLE matematiske greske symboler i LaTeX-parser og symboltabell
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
            crate::math_render::lookup_latex_symbol(cmd),
            Some(expected),
            "Mangler gresk LaTeX-symbol \\{}",
            cmd
        );
    }
    let ast_flux = parse_latex_math(r"\Phi = \oiint_{S} \vec{F} \cdot d\vec{S}");
    let dbg_flux = format!("{:?}", ast_flux);
    assert!(
        dbg_flux.contains("Φ") && dbg_flux.contains("∯"),
        "Fluks-ligning skal parse Φ og ∯, fikk: {}",
        dbg_flux
    );

    // 1. Verifiser at 2D-matteparseren støtter alle flerdimensjonale operatorer inkl. \iiint, \oint, \oiint, \oiiint
    let ast_gauss =
        parse_latex_math(r"\iiint_{E} (\nabla \cdot \vec{F}) \, dV = \oiint_{\partial E} \vec{F} \cdot d\vec{S}");
    let dbg_gauss = format!("{:?}", ast_gauss);
    assert!(
        dbg_gauss.contains("∭") && dbg_gauss.contains("∯") && dbg_gauss.contains("∇") && dbg_gauss.contains("∂"),
        "Matte-parser skal støtte \\iiint, \\oiint, \\nabla og \\partial, fikk: {}",
        dbg_gauss
    );
    let ast_vol = parse_latex_math(r"\oiiint_{\Omega} \curl \vec{F} \, dV");
    let dbg_vol = format!("{:?}", ast_vol);
    assert!(
        dbg_vol.contains("∰") && dbg_vol.contains("curl"),
        "Matte-parser skal støtte \\oiiint og \\curl, fikk: {}",
        dbg_vol
    );

    // 2. Live E2E OCR-tester for alle hovedformer i flerdimensjonal kalkulus
    let tmp = std::env::temp_dir();
    let p_triple = tmp.join("test_mv_triple_e2e.png");
    let p_gauss = tmp.join("test_mv_gauss_e2e.png");
    let p_stokes = tmp.join("test_mv_stokes_e2e.png");
    let p_green = tmp.join("test_mv_green_e2e.png");
    let p_grad = tmp.join("test_mv_grad_e2e.png");
    let p_greek = tmp.join("test_mv_greek_e2e.png");

    let py_gen = format!(
        r#"
from PIL import Image, ImageDraw, ImageFont

f_big = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 60, index=1)
f_txt = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 30, index=1)
f_it  = ImageFont.truetype(r'C:\Windows\Fonts\cambriai.ttf', 30)
f_lim = ImageFont.truetype(r'C:\Windows\Fonts\cambria.ttc', 20, index=1)
f_lim_it = ImageFont.truetype(r'C:\Windows\Fonts\cambriai.ttf', 20)
f_hd  = ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf', 24)

def draw_vec_arrow(draw, x0, x1, y):
    draw.line([(x0, y), (x1, y)], fill=0, width=2)
    draw.line([(x1 - 5, y - 3), (x1, y)], fill=0, width=2)
    draw.line([(x1 - 5, y + 3), (x1, y)], fill=0, width=2)

def draw_frac(draw, cx, mid_y, num_str, den_str, fnt=f_lim):
    nb = draw.textbbox((0, 0), num_str, font=fnt)
    db = draw.textbbox((0, 0), den_str, font=fnt)
    nw, nh = nb[2] - nb[0], nb[3] - nb[1]
    dw, dh = db[2] - db[0], db[3] - db[1]
    bw = max(nw, dw) + 10
    draw.line([(cx - bw // 2, mid_y), (cx + bw // 2, mid_y)], fill=0, width=2)
    draw.text((cx - nw // 2 - nb[0], mid_y - nh - 5 - nb[1]), num_str, fill=0, font=fnt)
    draw.text((cx - dw // 2 - db[0], mid_y + 5 - db[1]), den_str, fill=0, font=fnt)

y_op, y_tx = 86, 108

# 1. Iterert trippelintegral
im1 = Image.new('RGB', (980, 230), 'white')
d = ImageDraw.Draw(im1)
d.text((30, 18), 'Regn ut trippelintegralet:', fill=0, font=f_hd)
d.text((55, y_tx), 'I', fill=0, font=f_it)
d.text((78, y_tx), '=', fill=0, font=f_txt)
d.text((112, y_op), '∫', fill=0, font=f_big)
d.text((146, y_op - 10), '1', fill=0, font=f_lim)
d.text((140, y_op + 58), '0', fill=0, font=f_lim)
d.text((178, y_op), '∫', fill=0, font=f_big)
d.text((212, y_op - 10), '1-x', fill=0, font=f_lim)
d.text((206, y_op + 58), '0', fill=0, font=f_lim)
d.text((264, y_op), '∫', fill=0, font=f_big)
d.text((298, y_op - 10), '1-x-y', fill=0, font=f_lim)
d.text((292, y_op + 58), '0', fill=0, font=f_lim)
d.text((375, y_tx), 'f(x, y, z) dz dy dx', fill=0, font=f_it)
im1.save(r'{}')

# 2. Gauss' divergensteorem (trippelintegral + lukket flateintegral med ring)
im2 = Image.new('RGB', (980, 230), 'white')
d = ImageDraw.Draw(im2)
d.text((30, 18), 'Gauss divergensteorem:', fill=0, font=f_hd)
d.text((60, y_op), '∭', fill=0, font=f_big)
d.text((88, y_op + 66), 'E', fill=0, font=f_lim_it)
d.text((138, y_tx), '(∇ · F) dV  =', fill=0, font=f_txt)
d.text((342, y_op), '∯', fill=0, font=f_big)
d.text((356, y_op + 66), '∂E', fill=0, font=f_lim)
d.text((406, y_tx), 'F · dS', fill=0, font=f_txt)
im2.save(r'{}')

# 3. Stokes' teorem (dobbeltintegral + ringet linjeintegral + vektorpiler)
im3 = Image.new('RGB', (980, 230), 'white')
d = ImageDraw.Draw(im3)
d.text((30, 18), 'Stokes teorem:', fill=0, font=f_hd)
d.text((60, y_op), '∬', fill=0, font=f_big)
d.text((78, y_op + 66), 'S', fill=0, font=f_lim_it)
d.text((120, y_tx), '(∇ × F) · dS  =', fill=0, font=f_txt)
draw_vec_arrow(d, 184, 200, y_tx - 3)
draw_vec_arrow(d, 253, 270, y_tx - 3)
d.text((352, y_op), '∮', fill=0, font=f_big)
d.text((360, y_op + 66), '∂S', fill=0, font=f_lim)
d.text((402, y_tx), 'F · dr', fill=0, font=f_txt)
draw_vec_arrow(d, 401, 418, y_tx - 3)
draw_vec_arrow(d, 456, 470, y_tx + 3)
im3.save(r'{}')

# 4. Greens teorem (ringet linjeintegral + partielle brøker inni dobbeltintegral)
im4 = Image.new('RGB', (980, 230), 'white')
d = ImageDraw.Draw(im4)
d.text((30, 18), 'Greens teorem:', fill=0, font=f_hd)
d.text((60, y_op), '∮', fill=0, font=f_big)
d.text((70, y_op + 66), 'C', fill=0, font=f_lim_it)
d.text((104, y_tx), '(P dx + Q dy)  =', fill=0, font=f_txt)
d.text((344, y_op), '∬', fill=0, font=f_big)
d.text((362, y_op + 66), 'D', fill=0, font=f_lim_it)
d.text((404, y_op + 4), '(', fill=0, font=f_big)
draw_frac(d, 446, y_tx + 17, '∂Q', '∂x')
d.text((476, y_tx), '-', fill=0, font=f_txt)
draw_frac(d, 514, y_tx + 17, '∂P', '∂y')
d.text((536, y_op + 4), ')', fill=0, font=f_big)
d.text((564, y_tx), 'dA', fill=0, font=f_txt)
im4.save(r'{}')

# 5. Gradient, divergens, curl og Laplace-operator
im5 = Image.new('RGB', (980, 340), 'white')
d = ImageDraw.Draw(im5)
d.text((40, 42), '∇f =', fill=0, font=f_txt)
d.text((116, 20), '(', fill=0, font=f_big)
draw_frac(d, 156, 58, '∂f', '∂x')
d.text((178, 45), ',', fill=0, font=f_txt)
draw_frac(d, 210, 58, '∂f', '∂y')
d.text((232, 45), ',', fill=0, font=f_txt)
draw_frac(d, 264, 58, '∂f', '∂z')
d.text((284, 20), ')', fill=0, font=f_big)
d.text((40, 128), 'div F = ∇ · F', fill=0, font=f_txt)
d.text((40, 194), 'curl F = ∇ × F', fill=0, font=f_txt)
d.text((40, 260), '∇', fill=0, font=f_txt)
d.text((62, 250), '2', fill=0, font=f_lim)
d.text((76, 260), 'f = Δf', fill=0, font=f_txt)
im5.save(r'{}')

# 6. Alle vanlige greske mattesymboler (små + store) samt Φ = ∯_S F · dS
im6 = Image.new('RGB', (1080, 260), 'white')
d = ImageDraw.Draw(im6)
d.text((30, 24), 'α + β + γ + δ + ε + ζ + η + θ + λ + μ = π', fill=0, font=f_txt)
d.text((30, 96), 'Γ + Δ + Θ + Λ + Ξ + Π + Σ + Φ + Ψ = Ω', fill=0, font=f_txt)
d.text((30, 168), 'Φ =', fill=0, font=f_txt)
d.text((92, 148), '∯', fill=0, font=f_big)
d.text((112, 212), 'S', fill=0, font=f_lim_it)
d.text((156, 168), 'F · dS', fill=0, font=f_txt)
im6.save(r'{}')
"#,
        p_triple.display(),
        p_gauss.display(),
        p_stokes.display(),
        p_green.display(),
        p_grad.display(),
        p_greek.display()
    );

    let ok = std::process::Command::new("python")
        .arg("-c")
        .arg(&py_gen)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        return;
    }

    let o_triple = OcrEngine::recognize_file_with_mode(&p_triple, OcrMode::AutoHybrid)
        .expect("triple integral ocr");
    let o_gauss = OcrEngine::recognize_file_with_mode(&p_gauss, OcrMode::AutoHybrid)
        .expect("gauss divergence ocr");
    let o_stokes = OcrEngine::recognize_file_with_mode(&p_stokes, OcrMode::AutoHybrid)
        .expect("stokes theorem ocr");
    let o_green = OcrEngine::recognize_file_with_mode(&p_green, OcrMode::AutoHybrid)
        .expect("greens theorem ocr");
    let o_grad = OcrEngine::recognize_file_with_mode(&p_grad, OcrMode::AutoHybrid)
        .expect("gradient/div/curl/laplacian ocr");
    let o_greek = OcrEngine::recognize_file_with_mode(&p_greek, OcrMode::AutoHybrid)
        .expect("greek symbols ocr");

    for p in [&p_triple, &p_gauss, &p_stokes, &p_green, &p_grad, &p_greek] {
        let _ = std::fs::remove_file(p);
    }

    assert!(
        o_triple.text.contains(r"\int_{0}^{1}")
            && o_triple.text.contains(r"\int_{0}^{1-x}")
            && o_triple.text.contains(r"\int_{0}^{1-x-y}")
            && o_triple.text.contains("f(x, y, z)")
            && o_triple.text.contains("dz")
            && o_triple.text.contains("dy")
            && o_triple.text.contains("dx"),
        "Iterert trippelintegral feilet:\n{}",
        o_triple.text
    );

    assert!(
        o_gauss.text.contains(r"\iiint_{E}")
            && o_gauss.text.contains(r"\nabla \cdot F")
            && o_gauss.text.contains("dV")
            && o_gauss.text.contains(r"\oiint_{\partial E}")
            && o_gauss.text.contains(r"F \cdot dS"),
        "Gauss' divergensteorem (trippelintegral + lukket flateintegral) feilet:\n{}",
        o_gauss.text
    );

    assert!(
        o_stokes.text.contains(r"\iint_{S}")
            && o_stokes.text.contains(r"\nabla \times \vec{F}")
            && o_stokes.text.contains(r"d\vec{S}")
            && o_stokes.text.contains(r"\oint_{\partial S}")
            && o_stokes.text.contains(r"\vec{F} \cdot d\vec{r}"),
        "Stokes' teorem (flateintegral + ringet linjeintegral + vektorpiler) feilet:\n{}",
        o_stokes.text
    );

    assert!(
        o_green.text.contains(r"\oint_{C}")
            && o_green.text.contains(r"\iint_{D}")
            && o_green.text.contains(r"\frac{\partial Q}{\partial x}")
            && o_green.text.contains(r"\frac{\partial P}{\partial y}")
            && o_green.text.contains("dA"),
        "Greens teorem (ringet linjeintegral + partielle brøker) feilet:\n{}",
        o_green.text
    );

    assert!(
        o_grad.text.contains(r"\nabla f")
            && o_grad.text.contains(r"\frac{\partial f}{\partial x}")
            && o_grad.text.contains(r"\frac{\partial f}{\partial y}")
            && o_grad.text.contains(r"\frac{\partial f}{\partial z}")
            && o_grad.text.contains("∇ · F")
            && o_grad.text.contains("∇ × F")
            && o_grad.text.contains("Δ"),
        "Gradient / divergens / curl / Laplace feilet:\n{}",
        o_grad.text
    );

    assert!(
        o_greek.text.contains("α")
            && o_greek.text.contains("β")
            && o_greek.text.contains("γ")
            && o_greek.text.contains("δ")
            && o_greek.text.contains("θ")
            && o_greek.text.contains("λ")
            && o_greek.text.contains("μ")
            && o_greek.text.contains("π")
            && o_greek.text.contains("Γ")
            && o_greek.text.contains("Δ")
            && o_greek.text.contains("Θ")
            && o_greek.text.contains("Λ")
            && o_greek.text.contains("Ξ")
            && o_greek.text.contains("Φ")
            && o_greek.text.contains("Ψ")
            && o_greek.text.contains("Ω")
            && o_greek.text.contains(r"\Phi")
            && o_greek.text.contains(r"\oiint_{S}"),
        "Greske mattesymboler + Φ = ∯_S F · dS feilet:\n{}",
        o_greek.text
    );
}
