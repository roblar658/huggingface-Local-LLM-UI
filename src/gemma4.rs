use crate::inference::{
    apply_rope_neox_single_row, gelu_tanh, rms_norm_inplace, rms_norm_rows,
    rms_norm_unweighted_inplace, rms_norm_unweighted_rows, vec_add_f32_avx2, vec_axpy_f32_avx2,
    vec_dot_f32_avx2, GgufModelFile, HybridStatus, MmapWeight,
};
use anyhow::{anyhow, bail, Result};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

// ============================================================================
// GOOGLE GEMMA 4 NATIVE INFERENCE ENGINE (E2B, E4B, 12B, 26B-A4B MoE, 31B Dense)
// Verifisert mot ggml-org/llama.cpp src/models/gemma4.cpp
//
// Støttede Gemma 4-arkitekturegenskaper:
//  - Dual Head Dim & Dual RoPE (SWA head_dim=256 / base=10k, Full head_dim=512 / base=1M)
//  - Proportional RoPE (`rope_freqs.weight` på full-attention-lag)
//  - Unweighted V-RMSNorm + `attention_scale = 1.0` + Q/K RMSNorm
//  - Alternative Attention (`V = K` når `attn_v.weight` ikke finnes, f.eks. 26B-A4B / 31B)
//  - Shared KV Layers (`n_layer_kv_from_start`) + 2.3x raskere prefill via KV-shared pruning!
//  - Per-Layer Embeddings (PLE: E2B / E4B) med zero-copy mmap `per_layer_token_embd`
//  - Double-wide MLP (`feed_forward_length` array per lag) + GeGLU (`gelu_pytorch_tanh`)
//  - Mixture-of-Experts (26B-A4B: 128 eksperter, top-8, parallell shared dense FFN,
//    `ffn_gate_inp.scale`, `ffn_gate_up_exps` / separate exps, `ffn_down_exps.scale`)
//  - `post_attention_norm`, `post_ffw_norm`, `layer_output_scale`, `final_logit_softcapping`
// ============================================================================

struct Gemma4MoeWeights {
    gate_inp: MmapWeight,         // [n_expert, n_embd]
    gate_inp_scale: Vec<f32>,     // [n_embd]
    pre_ffw_norm_2: Vec<f32>,     // [n_embd]
    post_ffw_norm_1: Vec<f32>,    // [n_embd]
    post_ffw_norm_2: Vec<f32>,    // [n_embd]
    /// Enten sammenslått `[n_expert, 2 * n_ff_exp, n_embd]` eller separate `gate_exps` + `up_exps`
    gate_up_exps: Option<MmapWeight>,
    gate_exps: Option<MmapWeight>,
    up_exps: Option<MmapWeight>,
    down_exps: MmapWeight,        // [n_expert, n_embd, n_ff_exp]
    down_exps_scale: Option<Vec<f32>>, // [n_expert]
    n_expert: usize,
    n_expert_used: usize,
    n_ff_exp: usize,
}

struct Gemma4PleBlockWeights {
    inp_gate: MmapWeight, // [n_embd_per_layer, n_embd]
    proj: MmapWeight,     // [n_embd, n_embd_per_layer]
    post_norm: Vec<f32>,  // [n_embd]
}

struct Gemma4Block {
    is_swa: bool,
    has_kv: bool,
    kv_source: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,

    attn_norm: Vec<f32>,
    attn_qkv: Option<MmapWeight>,
    attn_q: Option<MmapWeight>,
    attn_k: Option<MmapWeight>,
    attn_v: Option<MmapWeight>,
    attn_output: MmapWeight,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Option<Vec<f32>>,
    attn_post_norm: Vec<f32>,

    ffn_norm: Vec<f32>,
    ffn_gate: MmapWeight,
    ffn_up: MmapWeight,
    ffn_down: MmapWeight,
    ffn_post_norm: Vec<f32>,

    moe: Option<Gemma4MoeWeights>,
    ple: Option<Gemma4PleBlockWeights>,
    layer_output_scale: Option<f32>,

    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
}

impl Gemma4Block {
    fn non_expert_weights_mut(&mut self) -> Vec<&mut MmapWeight> {
        let mut ws: Vec<&mut MmapWeight> = Vec::with_capacity(10);
        if let Some(ref mut w) = self.attn_qkv {
            ws.push(w);
        }
        if let Some(ref mut w) = self.attn_q {
            ws.push(w);
        }
        if self.has_kv {
            if let Some(ref mut w) = self.attn_k {
                ws.push(w);
            }
            if let Some(ref mut w) = self.attn_v {
                ws.push(w);
            }
        }
        ws.push(&mut self.attn_output);
        ws.push(&mut self.ffn_gate);
        ws.push(&mut self.ffn_up);
        ws.push(&mut self.ffn_down);
        if let Some(ref mut ple) = self.ple {
            ws.push(&mut ple.inp_gate);
            ws.push(&mut ple.proj);
        }
        if let Some(ref mut moe) = self.moe {
            ws.push(&mut moe.gate_inp);
        }
        ws
    }

    fn expert_weights_mut(&mut self) -> Vec<&mut MmapWeight> {
        let mut ws = Vec::new();
        if let Some(ref mut moe) = self.moe {
            if let Some(ref mut w) = moe.gate_up_exps {
                ws.push(w);
            }
            if let Some(ref mut w) = moe.gate_exps {
                ws.push(w);
            }
            if let Some(ref mut w) = moe.up_exps {
                ws.push(w);
            }
            ws.push(&mut moe.down_exps);
        }
        ws
    }

    pub fn is_on_gpu(&self) -> bool {
        let attn_ok = self
            .attn_q
            .as_ref()
            .map(|w| w.gpu_buf.is_some())
            .or_else(|| self.attn_qkv.as_ref().map(|w| w.gpu_buf.is_some()))
            .unwrap_or(false);
        attn_ok && self.ffn_gate.gpu_buf.is_some()
    }

    pub fn experts_on_gpu(&self) -> bool {
        match &self.moe {
            None => true,
            Some(moe) => moe.down_exps.gpu_buf.is_some(),
        }
    }

    pub fn non_expert_weight_bytes(&self) -> usize {
        let mut sum = self.attn_output.byte_len
            + self.ffn_gate.byte_len
            + self.ffn_up.byte_len
            + self.ffn_down.byte_len;
        if let Some(ref w) = self.attn_qkv {
            sum += w.byte_len;
        }
        if let Some(ref w) = self.attn_q {
            sum += w.byte_len;
        }
        if self.has_kv {
            if let Some(ref w) = self.attn_k {
                sum += w.byte_len;
            }
            if let Some(ref w) = self.attn_v {
                sum += w.byte_len;
            }
        }
        if let Some(ref ple) = self.ple {
            sum += ple.inp_gate.byte_len + ple.proj.byte_len;
        }
        if let Some(ref moe) = self.moe {
            sum += moe.gate_inp.byte_len;
        }
        sum
    }

    pub fn expert_weight_bytes(&self) -> usize {
        if let Some(ref moe) = self.moe {
            let mut sum = moe.down_exps.byte_len;
            if let Some(ref w) = moe.gate_up_exps {
                sum += w.byte_len;
            }
            if let Some(ref w) = moe.gate_exps {
                sum += w.byte_len;
            }
            if let Some(ref w) = moe.up_exps {
                sum += w.byte_len;
            }
            sum
        } else {
            0
        }
    }

    pub fn gpu_bytes(&self) -> usize {
        let mut sum = 0usize;
        let add_opt = |w: &Option<MmapWeight>, s: &mut usize| {
            if let Some(ref mw) = w {
                if let Some(ref b) = mw.gpu_buf {
                    *s += b.byte_len;
                }
            }
        };
        add_opt(&self.attn_qkv, &mut sum);
        add_opt(&self.attn_q, &mut sum);
        add_opt(&self.attn_k, &mut sum);
        add_opt(&self.attn_v, &mut sum);
        for w in [&self.attn_output, &self.ffn_gate, &self.ffn_up, &self.ffn_down] {
            if let Some(ref b) = w.gpu_buf {
                sum += b.byte_len;
            }
        }
        if let Some(ref ple) = self.ple {
            for w in [&ple.inp_gate, &ple.proj] {
                if let Some(ref b) = w.gpu_buf {
                    sum += b.byte_len;
                }
            }
        }
        if let Some(ref moe) = self.moe {
            if let Some(ref b) = moe.gate_inp.gpu_buf {
                sum += b.byte_len;
            }
            add_opt(&moe.gate_up_exps, &mut sum);
            add_opt(&moe.gate_exps, &mut sum);
            add_opt(&moe.up_exps, &mut sum);
            if let Some(ref b) = moe.down_exps.gpu_buf {
                sum += b.byte_len;
            }
        }
        sum
    }

    pub fn try_promote_non_experts_to_gpu(&mut self) -> bool {
        if self.is_on_gpu() {
            return true;
        }
        let Some(cuda) = crate::gpu::CudaEngine::global() else {
            return false;
        };
        let needed = self.non_expert_weight_bytes();
        if !cuda.can_safely_alloc(needed) {
            return false;
        }
        let mut all_ok = true;
        for w in self.non_expert_weights_mut() {
            if !w.try_promote_to_gpu() {
                all_ok = false;
                break;
            }
        }
        if !all_ok {
            self.evict_non_experts_from_gpu();
            return false;
        }
        true
    }

    pub fn try_promote_experts_to_gpu(&mut self) -> bool {
        if self.experts_on_gpu() {
            return true;
        }
        let Some(cuda) = crate::gpu::CudaEngine::global() else {
            return false;
        };
        let needed = self.expert_weight_bytes();
        if needed == 0 || !cuda.can_safely_alloc(needed) {
            return false;
        }
        let mut all_ok = true;
        for w in self.expert_weights_mut() {
            if !w.try_promote_to_gpu() {
                all_ok = false;
                break;
            }
        }
        if !all_ok {
            self.evict_experts_from_gpu();
            return false;
        }
        true
    }

    pub fn evict_experts_from_gpu(&mut self) {
        for w in self.expert_weights_mut() {
            w.evict_from_gpu();
        }
    }

    pub fn evict_non_experts_from_gpu(&mut self) {
        for w in self.non_expert_weights_mut() {
            w.evict_from_gpu();
        }
    }

    pub fn evict_from_gpu(&mut self) {
        self.evict_experts_from_gpu();
        self.evict_non_experts_from_gpu();
    }
}

pub struct Gemma4NativeEngine {
    tok_embeddings: MmapWeight,
    output_norm: Vec<f32>,
    output: MmapWeight,
    /// Per-Layer Embeddings (PLE) for E2B / E4B
    per_layer_tok_embd: Option<MmapWeight>,
    per_layer_model_proj: Option<MmapWeight>,
    per_layer_proj_norm: Option<Vec<f32>>,
    n_embd_per_layer: usize,
    /// Proportional RoPE frequency divisors (`rope_freqs.weight`) for full-attention layers
    rope_freqs_full: Option<Vec<f32>>,
    blocks: Vec<Gemma4Block>,
    n_embd: usize,
    rms_eps: f32,
    sliding_window: usize,
    n_layer_kv_from_start: usize,
    rope_freq_base_full: f32,
    rope_freq_base_swa: f32,
    final_logit_softcapping: f32,
    is_moe: bool,
    pub variant_label: String,
}

impl Gemma4NativeEngine {
    pub fn from_gguf(gguf: &GgufModelFile) -> Result<Self> {
        let n_layers = gguf.get_usize("gemma4.block_count")?;
        let n_embd = gguf.get_usize("gemma4.embedding_length")?;
        let rms_eps = gguf
            .get_f32("gemma4.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6);

        let n_heads_arr = gguf.get_usize_or_arr("gemma4.attention.head_count", n_layers)?;
        let n_kv_heads_arr = gguf
            .get_usize_or_arr("gemma4.attention.head_count_kv", n_layers)
            .unwrap_or_else(|_| n_heads_arr.clone());

        let head_dim_full = gguf
            .get_usize("gemma4.attention.key_length")
            .unwrap_or(512);
        let head_dim_swa = gguf
            .get_usize("gemma4.attention.key_length_swa")
            .unwrap_or(256);

        let rope_dim_full = gguf
            .get_usize("gemma4.rope.dimension_count")
            .unwrap_or(head_dim_full);
        let rope_dim_swa = gguf
            .get_usize("gemma4.rope.dimension_count_swa")
            .unwrap_or(head_dim_swa);

        let rope_freq_base_full = gguf
            .get_f32("gemma4.rope.freq_base")
            .unwrap_or(1_000_000.0);
        let rope_freq_base_swa = gguf
            .get_f32("gemma4.rope.freq_base_swa")
            .unwrap_or(10_000.0);

        let sliding_window = gguf
            .get_usize("gemma4.attention.sliding_window")
            .unwrap_or(512);
        let is_swa_pattern = gguf
            .get_bool_arr("gemma4.attention.sliding_window_pattern")
            .unwrap_or_else(|| {
                // Standard 5:1 eller 4:1 fallback
                (0..n_layers).map(|i| (i + 1) % 5 != 0).collect()
            });

        let n_kv_shared_layers = gguf
            .get_usize("gemma4.attention.shared_kv_layers")
            .unwrap_or(0);
        let n_layer_kv_from_start = n_layers.saturating_sub(n_kv_shared_layers);
        if n_kv_shared_layers > 0 && n_layer_kv_from_start < 2 {
            bail!(
                "Ugyldig Gemma 4 shared_kv_layers={} for n_layers={}",
                n_kv_shared_layers,
                n_layers
            );
        }

        let n_embd_per_layer = gguf
            .get_usize("gemma4.embedding_length_per_layer_input")
            .unwrap_or(0);
        let final_logit_softcapping = gguf
            .get_f32("gemma4.final_logit_softcapping")
            .unwrap_or(30.0);

        let n_expert = gguf.get_usize("gemma4.expert_count").unwrap_or(0);
        let n_expert_used = gguf.get_usize("gemma4.expert_used_count").unwrap_or(0);
        let n_ff_exp_arr = gguf
            .get_usize_or_arr("gemma4.expert_feed_forward_length", n_layers)
            .unwrap_or_else(|_| vec![0; n_layers]);

        let variant_label = match n_layers {
            30 if n_expert > 0 => format!("Gemma 4 26B-A4B MoE ({}E/top-{})", n_expert, n_expert_used),
            35 => "Gemma 4 E2B (PLE + SWA)".to_string(),
            42 => "Gemma 4 E4B (PLE + SWA)".to_string(),
            48 => "Gemma 4 12B Dense".to_string(),
            60 => "Gemma 4 31B Dense".to_string(),
            _ => format!("Gemma 4 ({} lag)", n_layers),
        };

        let tok_embeddings = gguf.tensor_no_gpu("token_embd.weight")?;
        let output_norm = gguf.tensor_f32_1d("output_norm.weight")?;
        let output = gguf
            .tensor_no_gpu("output.weight")
            .or_else(|_| gguf.tensor_no_gpu("token_embd.weight"))?;

        let (per_layer_tok_embd, per_layer_model_proj, per_layer_proj_norm) =
            if n_embd_per_layer > 0 {
                let ple_tok = gguf.tensor_no_gpu("per_layer_token_embd.weight")?;
                let ple_proj = gguf.tensor_no_gpu("per_layer_model_proj.weight")?;
                let ple_norm = gguf.tensor_f32_1d("per_layer_proj_norm.weight")?;
                (Some(ple_tok), Some(ple_proj), Some(ple_norm))
            } else {
                (None, None, None)
            };

        let rope_freqs_full = gguf.tensor_f32_1d("rope_freqs.weight").ok();

        let mut is_moe = false;
        let mut blocks = Vec::with_capacity(n_layers);

        for il in 0..n_layers {
            let p = format!("blk.{}", il);
            let is_swa = is_swa_pattern.get(il).copied().unwrap_or(true);
            let has_kv = il < n_layer_kv_from_start;
            let kv_source = if has_kv {
                il
            } else {
                // Matcher gemma4.cpp linje 17:
                // kv_source[il] = n_layer_kv_from_start - (is_swa(il) ? 2 : 1)
                n_layer_kv_from_start.saturating_sub(if is_swa { 2 } else { 1 })
            };
            let n_heads = n_heads_arr[il];
            let n_kv_heads = n_kv_heads_arr[il];
            let head_dim = if is_swa { head_dim_swa } else { head_dim_full };
            let rope_dim = if is_swa { rope_dim_swa } else { rope_dim_full };

            let attn_norm = gguf.tensor_f32_1d(&format!("{}.attn_norm.weight", p))?;
            let attn_qkv = gguf.tensor_no_gpu(&format!("{}.attn_qkv.weight", p)).ok();
            let (attn_q, attn_k, attn_v) = if attn_qkv.is_some() {
                (None, None, None)
            } else {
                let wq = gguf.tensor_no_gpu(&format!("{}.attn_q.weight", p))?;
                let wk = if has_kv {
                    Some(gguf.tensor_no_gpu(&format!("{}.attn_k.weight", p))?)
                } else {
                    None
                };
                // Merk: wv er valgfri (på full-attention lag i 26B/31B brukes V = K!)
                let wv = if has_kv {
                    gguf.tensor_no_gpu(&format!("{}.attn_v.weight", p)).ok()
                } else {
                    None
                };
                (Some(wq), wk, wv)
            };
            let attn_output = gguf.tensor_no_gpu(&format!("{}.attn_output.weight", p))?;
            let attn_q_norm = gguf.tensor_f32_1d(&format!("{}.attn_q_norm.weight", p))?;
            let attn_k_norm = if has_kv {
                Some(gguf.tensor_f32_1d(&format!("{}.attn_k_norm.weight", p))?)
            } else {
                None
            };
            let attn_post_norm = gguf.tensor_f32_1d(&format!("{}.post_attention_norm.weight", p))?;

            let ffn_norm = gguf.tensor_f32_1d(&format!("{}.ffn_norm.weight", p))?;
            let ffn_gate = gguf.tensor_no_gpu(&format!("{}.ffn_gate.weight", p))?;
            let ffn_up = gguf.tensor_no_gpu(&format!("{}.ffn_up.weight", p))?;
            let ffn_down = gguf.tensor_no_gpu(&format!("{}.ffn_down.weight", p))?;
            let ffn_post_norm = gguf.tensor_f32_1d(&format!("{}.post_ffw_norm.weight", p))?;

            let moe = if let Ok(gate_inp) = gguf.tensor_no_gpu(&format!("{}.ffn_gate_inp.weight", p)) {
                is_moe = true;
                let gate_inp_scale = gguf
                    .tensor_f32_1d(&format!("{}.ffn_gate_inp.scale", p))
                    .unwrap_or_else(|_| vec![1.0f32; n_embd]);
                let pre_ffw_norm_2 = gguf.tensor_f32_1d(&format!("{}.pre_ffw_norm_2.weight", p))?;
                let post_ffw_norm_1 = gguf.tensor_f32_1d(&format!("{}.post_ffw_norm_1.weight", p))?;
                let post_ffw_norm_2 = gguf.tensor_f32_1d(&format!("{}.post_ffw_norm_2.weight", p))?;

                let gate_up_exps = gguf
                    .tensor_no_gpu(&format!("{}.ffn_gate_up_exps.weight", p))
                    .ok();
                let (gate_exps, up_exps) = if gate_up_exps.is_none() {
                    (
                        Some(gguf.tensor_no_gpu(&format!("{}.ffn_gate_exps.weight", p))?),
                        Some(gguf.tensor_no_gpu(&format!("{}.ffn_up_exps.weight", p))?),
                    )
                } else {
                    (None, None)
                };
                let down_exps = gguf.tensor_no_gpu(&format!("{}.ffn_down_exps.weight", p))?;
                let down_exps_scale = gguf.tensor_f32_1d(&format!("{}.ffn_down_exps.scale", p)).ok();

                let n_ff_exp = if n_ff_exp_arr[il] > 0 {
                    n_ff_exp_arr[il]
                } else {
                    *down_exps.dims.last().unwrap_or(&704)
                };
                let eff_experts = if n_expert > 0 {
                    n_expert
                } else {
                    down_exps.dims[0]
                };
                let eff_used = if n_expert_used > 0 { n_expert_used } else { 8 };

                Some(Gemma4MoeWeights {
                    gate_inp,
                    gate_inp_scale,
                    pre_ffw_norm_2,
                    post_ffw_norm_1,
                    post_ffw_norm_2,
                    gate_up_exps,
                    gate_exps,
                    up_exps,
                    down_exps,
                    down_exps_scale,
                    n_expert: eff_experts,
                    n_expert_used: eff_used,
                    n_ff_exp,
                })
            } else {
                None
            };

            let ple = if n_embd_per_layer > 0 {
                let inp_gate = gguf.tensor_no_gpu(&format!("{}.inp_gate.weight", p))?;
                let proj = gguf.tensor_no_gpu(&format!("{}.proj.weight", p))?;
                let post_norm = gguf.tensor_f32_1d(&format!("{}.post_norm.weight", p))?;
                Some(Gemma4PleBlockWeights {
                    inp_gate,
                    proj,
                    post_norm,
                })
            } else {
                None
            };

            let layer_output_scale = gguf
                .tensor_f32_1d(&format!("{}.layer_output_scale.weight", p))
                .ok()
                .and_then(|v| v.first().copied());

            blocks.push(Gemma4Block {
                is_swa,
                has_kv,
                kv_source,
                n_heads,
                n_kv_heads,
                head_dim,
                rope_dim,
                attn_norm,
                attn_qkv,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_q_norm,
                attn_k_norm,
                attn_post_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                ffn_post_norm,
                moe,
                ple,
                layer_output_scale,
                k_cache: Vec::new(),
                v_cache: Vec::new(),
            });
        }

        let mut engine = Self {
            tok_embeddings,
            output_norm,
            output,
            per_layer_tok_embd,
            per_layer_model_proj,
            per_layer_proj_norm,
            n_embd_per_layer,
            rope_freqs_full,
            blocks,
            n_embd,
            rms_eps,
            sliding_window,
            n_layer_kv_from_start,
            rope_freq_base_full,
            rope_freq_base_swa,
            final_logit_softcapping,
            is_moe,
            variant_label,
        };

        // Smart GPU-offload:
        // 1. Last opp alle ikke-ekspert-vekter (attention + shared FFN + PLE-proj) først — på 26B-A4B gir det
        //    100% GPU-akselerasjon på alle 30 oppmerksomhetslag og delte MLP-er selv på 8 GB VRAM!
        // 2. Last opp `per_layer_model_proj` og `output.weight` (stor 262k vocab lm_head!) hvis plass.
        // 3. Fyll resterende trygg VRAM med MoE-ekspert-tensorer lag for lag!
        if let Some(cuda) = crate::gpu::CudaEngine::global() {
            println!(
                "Starter dynamisk Gemma 4 GPU-allokering ({}) på {} ...",
                engine.variant_label, cuda.device_name
            );
            if let Some(ref mut ple_proj) = engine.per_layer_model_proj {
                let _ = ple_proj.try_promote_to_gpu();
            }
            for (i, blk) in engine.blocks.iter_mut().enumerate() {
                if !blk.try_promote_non_experts_to_gpu() {
                    println!(
                        "GPU VRAM nådde trygg grense ved Gemma 4 lag {}. Resterende lag kjøres på CPU AVX2.",
                        i
                    );
                    break;
                }
            }
            // Prioriter output-hodet (262k vocab) på GPU hvis det får plass
            let _ = engine.output.try_promote_to_gpu();

            if engine.is_moe {
                let mut moe_gpu = 0usize;
                for blk in engine.blocks.iter_mut() {
                    if blk.try_promote_experts_to_gpu() {
                        moe_gpu += 1;
                    } else {
                        break;
                    }
                }
                println!(
                    "Gemma 4 MoE ekspert-plassering: {}/{} lag med eksperter i GPU VRAM (resten zero-copy CPU AVX2)",
                    moe_gpu,
                    engine.blocks.len()
                );
            }
        }
        let status = engine.get_hybrid_status();
        println!("Allokeringsstatus ({}): {}", engine.variant_label, status.summary());
        Ok(engine)
    }

    pub fn get_hybrid_status(&self) -> HybridStatus {
        let total_layers = self.blocks.len();
        let gpu_layers = self.blocks.iter().filter(|b| b.is_on_gpu()).count();
        let cpu_layers = total_layers.saturating_sub(gpu_layers);
        let mut gpu_vram_bytes: usize = self.blocks.iter().map(|b| b.gpu_bytes()).sum();
        let output_on_gpu = self.output.gpu_buf.is_some();
        if let Some(ref buf) = self.output.gpu_buf {
            gpu_vram_bytes += buf.byte_len;
        }
        if let Some(ref ple_proj) = self.per_layer_model_proj {
            if let Some(ref buf) = ple_proj.gpu_buf {
                gpu_vram_bytes += buf.byte_len;
            }
        }
        HybridStatus {
            total_layers,
            gpu_layers,
            cpu_layers,
            gpu_vram_bytes,
            output_on_gpu,
        }
    }

    pub fn dynamically_adjust_placement(
        &mut self,
        snap: &crate::hardware::ResourceSnapshot,
    ) -> Option<String> {
        let cuda = crate::gpu::CudaEngine::global()?;
        if snap.level == crate::hardware::ResourceLevel::CriticalPause
            || snap.level == crate::hardware::ResourceLevel::LowResources
            || cuda.is_vram_under_pressure()
        {
            // Kast ut MoE-eksperter først (frigjør mest VRAM per lag uten å bremse attention)
            if self.is_moe {
                for i in (0..self.blocks.len()).rev() {
                    if self.blocks[i].moe.is_some() && self.blocks[i].experts_on_gpu() {
                        self.blocks[i].evict_experts_from_gpu();
                        return Some(format!(
                            "⚡ Dynamisk avlasting: flyttet MoE-eksperter i lag {} til CPU",
                            i
                        ));
                    }
                }
            }
            for i in (0..self.blocks.len()).rev() {
                if self.blocks[i].is_on_gpu() {
                    self.blocks[i].evict_from_gpu();
                    let st = self.get_hybrid_status();
                    return Some(format!(
                        "⚡ Dynamisk avlasting: flyttet Gemma 4 lag {} til CPU ({}/{} på GPU)",
                        i, st.gpu_layers, st.total_layers
                    ));
                }
            }
            if self.output.gpu_buf.is_some() {
                self.output.evict_from_gpu();
                return Some("⚡ Dynamisk avlasting: flyttet output-lag til CPU".to_string());
            }
        } else if snap.level == crate::hardware::ResourceLevel::OptimalSubMax
            && !cuda.is_vram_under_pressure()
        {
            for i in 0..self.blocks.len() {
                if !self.blocks[i].is_on_gpu() {
                    if self.blocks[i].try_promote_non_experts_to_gpu() {
                        let st = self.get_hybrid_status();
                        return Some(format!(
                            "⚡ Dynamisk akselerasjon: forfremmet Gemma 4 lag {} til GPU ({}/{} på GPU)",
                            i, st.gpu_layers, st.total_layers
                        ));
                    }
                    break;
                }
            }
            if self.output.gpu_buf.is_none() && self.output.try_promote_to_gpu() {
                return Some("⚡ Dynamisk akselerasjon: forfremmet output-lag til GPU VRAM".to_string());
            }
            if self.is_moe {
                for i in 0..self.blocks.len() {
                    if self.blocks[i].moe.is_some() && !self.blocks[i].experts_on_gpu() {
                        if self.blocks[i].try_promote_experts_to_gpu() {
                            return Some(format!(
                                "⚡ Dynamisk akselerasjon: forfremmet MoE-eksperter i lag {} til GPU",
                                i
                            ));
                        }
                        break;
                    }
                }
            }
        }
        None
    }

    pub fn clear_state(&mut self) {
        for blk in &mut self.blocks {
            blk.k_cache.clear();
            blk.v_cache.clear();
        }
    }

    /// Kutter KV-cache tilbake til `keep_tokens` (brukes for lynrask Prefix KV-Cache Reuse mellom turer!).
    pub fn truncate_kv_cache(&mut self, keep_tokens: usize) {
        for blk in &mut self.blocks {
            if blk.has_kv {
                let stride = blk.n_kv_heads * blk.head_dim;
                let target_len = keep_tokens.saturating_mul(stride);
                if blk.k_cache.len() > target_len {
                    blk.k_cache.truncate(target_len);
                    blk.v_cache.truncate(target_len);
                }
            }
        }
    }

    pub fn forward(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_logits: bool,
        cancel_flag: Option<&AtomicBool>,
    ) -> Result<Vec<f32>> {
        let seq_len = tokens.len();
        if seq_len == 0 {
            bail!("Tom token-liste til Gemma4NativeEngine::forward");
        }

        let n_embd = self.n_embd;
        let n_layers = self.blocks.len();
        let rms_eps = self.rms_eps;
        let embd_scale = (n_embd as f32).sqrt();

        // 1. Token embeddings skalert med sqrt(n_embd)
        let mut x = vec![0.0f32; seq_len * n_embd];
        for (t_idx, &tok) in tokens.iter().enumerate() {
            let row = &mut x[t_idx * n_embd..(t_idx + 1) * n_embd];
            self.tok_embeddings.get_row_f32(tok as usize, row)?;
            for v in row.iter_mut() {
                *v *= embd_scale;
            }
        }

        // 2. Per-Layer Embeddings (PLE) for E2B / E4B (exact match til gemma4.cpp linje 210-219 & 583-606)
        let inp_per_layer: Option<Vec<Vec<f32>>> = if self.n_embd_per_layer > 0 {
            let n_ple = self.n_embd_per_layer;
            let ple_tok = self
                .per_layer_tok_embd
                .as_ref()
                .ok_or_else(|| anyhow!("Mangler per_layer_token_embd"))?;
            let ple_proj = self
                .per_layer_model_proj
                .as_ref()
                .ok_or_else(|| anyhow!("Mangler per_layer_model_proj"))?;
            let ple_norm = self
                .per_layer_proj_norm
                .as_ref()
                .ok_or_else(|| anyhow!("Mangler per_layer_proj_norm"))?;

            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            let tok_ple_scale = (n_ple as f32).sqrt() * inv_sqrt2;
            // Folds 1/sqrt(n_embd) into RMSNorm eps: eps / (1/n_embd) = eps * n_embd
            let proj_eps = rms_eps * (n_embd as f32);

            let proj_raw = ple_proj.matmul_batched(&x, seq_len, n_embd)?; // [seq_len, n_layers * n_ple]
            let mut tok_ple_row = vec![0.0f32; n_layers * n_ple];
            let mut per_layer: Vec<Vec<f32>> = (0..n_layers)
                .map(|_| vec![0.0f32; seq_len * n_ple])
                .collect();

            for (s, &tok) in tokens.iter().enumerate() {
                ple_tok.get_row_f32(tok as usize, &mut tok_ple_row)?;
                let proj_s = &proj_raw[s * n_layers * n_ple..(s + 1) * n_layers * n_ple];
                for il in 0..n_layers {
                    let p_slice = &proj_s[il * n_ple..(il + 1) * n_ple];
                    let t_slice = &tok_ple_row[il * n_ple..(il + 1) * n_ple];
                    let ss = unsafe { vec_dot_f32_avx2(p_slice, p_slice) };
                    let inv_rms = 1.0f32 / ((ss / (n_ple as f32)) + proj_eps).sqrt();
                    let dst = &mut per_layer[il][s * n_ple..(s + 1) * n_ple];
                    for d in 0..n_ple {
                        dst[d] =
                            p_slice[d] * inv_rms * ple_norm[d] * inv_sqrt2 + t_slice[d] * tok_ple_scale;
                    }
                }
            }
            Some(per_layer)
        } else {
            None
        };

        let mut cur_seq_len = seq_len;
        let mut cur_start_pos = start_pos;
        let mut pruned_to_last = false;

        // 3. Transformator-lag 0..n_layers
        for il in 0..n_layers {
            if let Some(flag) = cancel_flag {
                if flag.load(Ordering::Relaxed) {
                    bail!("Avbrutt av bruker");
                }
            }

            // KV-shared layer prefill pruning (identisk med gemma4.cpp linje 224-272):
            // Lag >= n_layer_kv_from_start skriver ALDRI til KV-cache!
            // - For mellomliggende prefill-chunks (compute_logits=false): hopp over alle delte lag helt!
            // - For siste prefill-chunk (seq_len > 1): kjør kun siste token gjennom delte lag -> 2.3x raskere TTFT!
            if il == self.n_layer_kv_from_start && self.n_layer_kv_from_start < n_layers {
                if !compute_logits {
                    return Ok(Vec::new());
                }
                if cur_seq_len > 1 {
                    let last_off = (cur_seq_len - 1) * n_embd;
                    x = x[last_off..last_off + n_embd].to_vec();
                    cur_start_pos = start_pos + cur_seq_len - 1;
                    cur_seq_len = 1;
                    pruned_to_last = true;
                }
            }

            let is_swa = self.blocks[il].is_swa;
            let has_kv = self.blocks[il].has_kv;
            let kv_source = self.blocks[il].kv_source;
            let n_heads = self.blocks[il].n_heads;
            let n_kv_heads = self.blocks[il].n_kv_heads;
            let head_dim = self.blocks[il].head_dim;
            let rope_dim = self.blocks[il].rope_dim;
            let rope_base = if is_swa {
                self.rope_freq_base_swa
            } else {
                self.rope_freq_base_full
            };
            let freq_factors = if is_swa {
                None
            } else {
                self.rope_freqs_full.as_deref()
            };

            let normed = rms_norm_rows(&x, &self.blocks[il].attn_norm, rms_eps);

            // Q, K, V projeksjoner
            let (mut q, k_opt, v_opt) = if let Some(ref wqkv) = self.blocks[il].attn_qkv {
                let qkv = wqkv.matmul_batched(&normed, cur_seq_len, n_embd)?;
                let q_dim = n_heads * head_dim;
                let kv_dim = n_kv_heads * head_dim;
                let stride = q_dim + 2 * kv_dim;
                let mut q_buf = vec![0.0f32; cur_seq_len * q_dim];
                let mut k_buf = vec![0.0f32; cur_seq_len * kv_dim];
                let mut v_buf = vec![0.0f32; cur_seq_len * kv_dim];
                for s in 0..cur_seq_len {
                    let src = &qkv[s * stride..(s + 1) * stride];
                    q_buf[s * q_dim..(s + 1) * q_dim].copy_from_slice(&src[..q_dim]);
                    if has_kv {
                        k_buf[s * kv_dim..(s + 1) * kv_dim]
                            .copy_from_slice(&src[q_dim..q_dim + kv_dim]);
                        v_buf[s * kv_dim..(s + 1) * kv_dim]
                            .copy_from_slice(&src[q_dim + kv_dim..q_dim + 2 * kv_dim]);
                    }
                }
                if has_kv {
                    (q_buf, Some(k_buf), Some(v_buf))
                } else {
                    (q_buf, None, None)
                }
            } else {
                let wq = self.blocks[il]
                    .attn_q
                    .as_ref()
                    .ok_or_else(|| anyhow!("Mangler attn_q i lag {}", il))?;
                if has_kv {
                    let wk = self.blocks[il]
                        .attn_k
                        .as_ref()
                        .ok_or_else(|| anyhow!("Mangler attn_k i lag {}", il))?;
                    if let Some(ref wv) = self.blocks[il].attn_v {
                        let (q_b, k_b, v_b) = MmapWeight::matmul_triple_same_input(
                            wq,
                            wk,
                            wv,
                            &normed,
                            cur_seq_len,
                            n_embd,
                        )?;
                        (q_b, Some(k_b), Some(v_b))
                    } else {
                        // Alternative attention (V = K på full-attention lag i Gemma 4 26B/31B)
                        let (q_b, k_b) = MmapWeight::matmul_pair_same_input(
                            wq,
                            wk,
                            &normed,
                            cur_seq_len,
                            n_embd,
                        )?;
                        let v_b = k_b.clone();
                        (q_b, Some(k_b), Some(v_b))
                    }
                } else {
                    let q_b = wq.matmul_batched(&normed, cur_seq_len, n_embd)?;
                    (q_b, None, None)
                }
            };

            // Q RMSNorm + Proportional/SWA NEOX RoPE
            rms_norm_inplace(&mut q, &self.blocks[il].attn_q_norm, rms_eps);
            for s in 0..cur_seq_len {
                let pos = cur_start_pos + s;
                for h in 0..n_heads {
                    let base = (s * n_heads + h) * head_dim;
                    apply_rope_neox_single_row(
                        &mut q[base..base + head_dim],
                        pos,
                        rope_dim,
                        rope_base,
                        freq_factors,
                    );
                }
            }

            // K RMSNorm + Unweighted V RMSNorm + K RoPE + KV-cache oppdatering
            if has_kv {
                let mut k = k_opt.unwrap();
                let mut v = v_opt.unwrap();
                if let Some(ref kn) = self.blocks[il].attn_k_norm {
                    rms_norm_inplace(&mut k, kn, rms_eps);
                }
                // KRITISK GEMMA 4-OPERASJON: Uvektet RMSNorm på V!
                rms_norm_unweighted_inplace(&mut v, head_dim, rms_eps);

                for s in 0..cur_seq_len {
                    let pos = cur_start_pos + s;
                    for kh in 0..n_kv_heads {
                        let base = (s * n_kv_heads + kh) * head_dim;
                        apply_rope_neox_single_row(
                            &mut k[base..base + head_dim],
                            pos,
                            rope_dim,
                            rope_base,
                            freq_factors,
                        );
                    }
                }

                // Forhåndsreserver KV-cache ved første bruk for å unngå gjentatte reallokeringer
                let blk = &mut self.blocks[il];
                if blk.k_cache.capacity() == 0 {
                    let reserve_tokens = if is_swa { 2048 } else { 4096 };
                    let cap = reserve_tokens * n_kv_heads * head_dim;
                    blk.k_cache.reserve(cap);
                    blk.v_cache.reserve(cap);
                }
                blk.k_cache.extend_from_slice(&k);
                blk.v_cache.extend_from_slice(&v);
            }

            // Self-Attention (leser enten egen KV-cache eller delt kv_source KV-cache)
            // Merk: Gemma 4 bruker f_attention_scale = 1.0 (ingen 1/sqrt(head_dim)!)
            let src_blk = &self.blocks[kv_source];
            let k_cache_ref = &src_blk.k_cache;
            let v_cache_ref = &src_blk.v_cache;
            let kv_stride = n_kv_heads * head_dim;
            let total_seq = k_cache_ref.len() / kv_stride;
            let gqa_ratio = (n_heads / n_kv_heads).max(1);
            let sliding_win = self.sliding_window;

            let mut attn_out = vec![0.0f32; cur_seq_len * n_heads * head_dim];
            for s in 0..cur_seq_len {
                let q_pos = cur_start_pos + s;
                let end_t = (q_pos + 1).min(total_seq);
                let start_t = if is_swa && sliding_win > 0 {
                    end_t.saturating_sub(sliding_win)
                } else {
                    0
                };
                let win_len = end_t.saturating_sub(start_t);
                let q_s = &q[s * n_heads * head_dim..(s + 1) * n_heads * head_dim];
                let out_s = &mut attn_out[s * n_heads * head_dim..(s + 1) * n_heads * head_dim];

                out_s
                    .par_chunks_mut(head_dim)
                    .enumerate()
                    .for_each(|(h, out_h)| {
                        let kh = h / gqa_ratio;
                        let q_h = &q_s[h * head_dim..(h + 1) * head_dim];
                        let mut stack_scores = [0.0f32; 2048];
                        let mut heap_scores;
                        let scores: &mut [f32] = if win_len <= 2048 {
                            &mut stack_scores[..win_len]
                        } else {
                            heap_scores = vec![0.0f32; win_len];
                            &mut heap_scores[..]
                        };
                        let mut max_score = f32::NEG_INFINITY;
                        for (idx, t) in (start_t..end_t).enumerate() {
                            let k_off = (t * n_kv_heads + kh) * head_dim;
                            let k_t = &k_cache_ref[k_off..k_off + head_dim];
                            // Attention scale = 1.0 i Gemma 4!
                            let sc = unsafe { vec_dot_f32_avx2(q_h, k_t) };
                            scores[idx] = sc;
                            if sc > max_score {
                                max_score = sc;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for sc in scores.iter_mut() {
                            *sc = (*sc - max_score).exp();
                            sum_exp += *sc;
                        }
                        let inv_sum = 1.0f32 / sum_exp.max(1e-12);
                        for (idx, t) in (start_t..end_t).enumerate() {
                            let att = scores[idx] * inv_sum;
                            let v_off = (t * n_kv_heads + kh) * head_dim;
                            let v_t = &v_cache_ref[v_off..v_off + head_dim];
                            unsafe {
                                vec_axpy_f32_avx2(out_h, att, v_t);
                            }
                        }
                    });
            }

            let mut proj = self.blocks[il]
                .attn_output
                .matmul_batched(&attn_out, cur_seq_len, n_heads * head_dim)?;
            rms_norm_inplace(&mut proj, &self.blocks[il].attn_post_norm, rms_eps);
            // attn_res = x + proj
            unsafe {
                vec_add_f32_avx2(&mut x, &proj);
            }

            // Feed-Forward Network (Dense GeGLU eller Parallell Shared GeGLU + MoE GeGLU)
            let mut ffn_out = if let Some(ref moe) = self.blocks[il].moe {
                // 1) Shared dense MLP gren
                let mlp_in = rms_norm_rows(&x, &self.blocks[il].ffn_norm, rms_eps);
                let mut cur_mlp = MmapWeight::ffn_geglu_batched(
                    &self.blocks[il].ffn_gate,
                    &self.blocks[il].ffn_up,
                    &self.blocks[il].ffn_down,
                    &mlp_in,
                    cur_seq_len,
                    n_embd,
                )?;
                rms_norm_inplace(&mut cur_mlp, &moe.post_ffw_norm_1, rms_eps);

                // 2) MoE router + routed experts gren
                let moe_in = rms_norm_rows(&x, &moe.pre_ffw_norm_2, rms_eps);

                // Router opererer på attn_out (= x), med uvektet RMSNorm * (1/sqrt(n_embd)) * gate_inp_scale
                let mut router_in = rms_norm_unweighted_rows(&x, n_embd, rms_eps);
                let inv_sqrt_embd = 1.0f32 / (n_embd as f32).sqrt();
                for s in 0..cur_seq_len {
                    let row = &mut router_in[s * n_embd..(s + 1) * n_embd];
                    for d in 0..n_embd {
                        row[d] *= inv_sqrt_embd * moe.gate_inp_scale[d];
                    }
                }
                let router_logits = moe.gate_inp.matmul_batched(&router_in, cur_seq_len, n_embd)?;
                let mut cur_moe = vec![0.0f32; cur_seq_len * n_embd];

                let n_exp = moe.n_expert;
                let top_k = moe.n_expert_used.min(n_exp);
                let n_ff_exp = moe.n_ff_exp;

                for s in 0..cur_seq_len {
                    let r_logits = &router_logits[s * n_exp..(s + 1) * n_exp];
                    let max_l = r_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut probs: Vec<(usize, f32)> = r_logits
                        .iter()
                        .enumerate()
                        .map(|(e, &v)| (e, (v - max_l).exp()))
                        .collect();
                    let sum_p: f32 = probs.iter().map(|&(_, p)| p).sum::<f32>().max(1e-12);
                    for p in &mut probs {
                        p.1 /= sum_p;
                    }
                    probs.sort_unstable_by(|a, b| {
                        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    probs.truncate(top_k);
                    let w_sum: f32 = probs.iter().map(|&(_, p)| p).sum::<f32>().max(6.103515625e-5);
                    for p in &mut probs {
                        p.1 /= w_sum;
                    }

                    let token_in = &moe_in[s * n_embd..(s + 1) * n_embd];
                    let dst_tok = &mut cur_moe[s * n_embd..(s + 1) * n_embd];

                    for &(exp_id, exp_w) in &probs {
                        let exp_out = if let Some(ref gate_up_exps) = moe.gate_up_exps {
                            MmapWeight::ffn_geglu_merged_expert_1tok(
                                gate_up_exps,
                                &moe.down_exps,
                                exp_id,
                                n_ff_exp,
                                n_embd,
                                token_in,
                            )?
                        } else {
                            let ge = moe.gate_exps.as_ref().unwrap();
                            let ue = moe.up_exps.as_ref().unwrap();
                            MmapWeight::ffn_geglu_separate_expert_1tok(
                                ge,
                                ue,
                                &moe.down_exps,
                                exp_id,
                                n_ff_exp,
                                n_embd,
                                token_in,
                            )?
                        };
                        let down_scale = moe
                            .down_exps_scale
                            .as_ref()
                            .and_then(|sc| sc.get(exp_id).copied())
                            .unwrap_or(1.0f32);
                        let combined_w = exp_w * down_scale;
                        unsafe {
                            vec_axpy_f32_avx2(dst_tok, combined_w, &exp_out);
                        }
                    }
                }

                rms_norm_inplace(&mut cur_moe, &moe.post_ffw_norm_2, rms_eps);
                unsafe {
                    vec_add_f32_avx2(&mut cur_mlp, &cur_moe);
                }
                cur_mlp
            } else {
                let ffn_in = rms_norm_rows(&x, &self.blocks[il].ffn_norm, rms_eps);
                MmapWeight::ffn_geglu_batched(
                    &self.blocks[il].ffn_gate,
                    &self.blocks[il].ffn_up,
                    &self.blocks[il].ffn_down,
                    &ffn_in,
                    cur_seq_len,
                    n_embd,
                )?
            };

            rms_norm_inplace(&mut ffn_out, &self.blocks[il].ffn_post_norm, rms_eps);
            unsafe {
                vec_add_f32_avx2(&mut x, &ffn_out);
            }

            // 4. Per-Layer Embedding (PLE) residual (E2B / E4B)
            if let (Some(ref ple_w), Some(ref ple_all)) = (&self.blocks[il].ple, &inp_per_layer) {
                let n_ple = self.n_embd_per_layer;
                let mut pe_gate = ple_w.inp_gate.matmul_batched(&x, cur_seq_len, n_embd)?;
                let ple_layer_slice = if pruned_to_last {
                    let off = (seq_len - 1) * n_ple;
                    &ple_all[il][off..off + n_ple]
                } else {
                    &ple_all[il][..]
                };
                for i in 0..pe_gate.len() {
                    pe_gate[i] = gelu_tanh(pe_gate[i]) * ple_layer_slice[i];
                }
                let mut pe_out = ple_w.proj.matmul_batched(&pe_gate, cur_seq_len, n_ple)?;
                rms_norm_inplace(&mut pe_out, &ple_w.post_norm, rms_eps);
                unsafe {
                    vec_add_f32_avx2(&mut x, &pe_out);
                }
            }

            // 5. Layer output scalar
            if let Some(scale) = self.blocks[il].layer_output_scale {
                for v in x.iter_mut() {
                    *v *= scale;
                }
            }
        }

        // Dropp PLE-buffere tidlig
        drop(inp_per_layer);

        if !compute_logits {
            return Ok(Vec::new());
        }

        let last_hidden = &x[(cur_seq_len - 1) * n_embd..cur_seq_len * n_embd];
        let normed_last = rms_norm_rows(last_hidden, &self.output_norm, rms_eps);
        let mut logits = self.output.matmul_batched(&normed_last, 1, n_embd)?;

        if self.final_logit_softcapping > 0.0 {
            let cap = self.final_logit_softcapping;
            let inv_cap = 1.0f32 / cap;
            for v in logits.iter_mut() {
                *v = cap * (*v * inv_cap).tanh();
            }
        }

        Ok(logits)
    }
}
