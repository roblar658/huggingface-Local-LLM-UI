use crate::gpu::{
    CudaF32Buffer, CudaGraphExecHandle, CudaKvCacheF16, CudaWeightBuffer, Gemma4GpuLayerArgs,
    Gemma4GpuMoeExps, Gemma4GpuMoeLayerArgs, Gemma4GpuPleArg, Gemma4GpuPleSetupArgs,
    Gemma4GpuSplitFfnArgs,
};
use crate::inference::{
    apply_rope_neox_cached_avx2, f32_to_f16_slice_avx2, ffn_geglu_cpu_1tok_slice_into, gelu_tanh,
    gqa_axpy_f32_f16_x2_avx2, gqa_axpy_f32_f16_x4_avx2, gqa_dot_f32_f16_x2_avx2,
    gqa_dot_f32_f16_x4_avx2, rms_norm_inplace, rms_norm_rows, rms_norm_rows_into,
    rms_norm_unweighted_inplace, rms_norm_unweighted_rows, softcap_parallel_inplace,
    vec_add_f32_avx2, vec_axpy_f32_avx2, vec_axpy_f32_f16_avx2, vec_dot_f32_avx2,
    vec_dot_f32_f16_avx2, GgufModelFile, HybridStatus, MmapWeight, SelfMadeSampler,
};
use anyhow::{anyhow, bail, Result};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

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
    /// Antall eksperter `0..gpu_expert_count` som ligger i GPU VRAM for dette laget (0, delvis eller alle `n_expert`).
    gpu_expert_count: usize,
}

struct Gemma4PleBlockWeights {
    inp_gate: MmapWeight, // [n_embd_per_layer, n_embd]
    proj: MmapWeight,     // [n_embd, n_embd_per_layer]
    post_norm: Vec<f32>,  // [n_embd]
}

struct Gemma4GpuNorms {
    attn_norm: Arc<CudaF32Buffer>,
    attn_q_norm: Arc<CudaF32Buffer>,
    attn_k_norm: Option<Arc<CudaF32Buffer>>,
    attn_post_norm: Arc<CudaF32Buffer>,
    ffn_norm: Arc<CudaF32Buffer>,
    ffn_post_norm: Arc<CudaF32Buffer>,
    ple_post_norm: Option<Arc<CudaF32Buffer>>,
    // MoE 1D normer/skalaer for null-sync GPU/Hybrid MoE-økt!
    moe_gate_inp_scale: Option<Arc<CudaF32Buffer>>,
    moe_pre_ffw_norm_2: Option<Arc<CudaF32Buffer>>,
    moe_post_ffw_norm_1: Option<Arc<CudaF32Buffer>>,
    moe_post_ffw_norm_2: Option<Arc<CudaF32Buffer>>,
    moe_down_exps_scale: Option<Arc<CudaF32Buffer>>,
}

/// Kanal-delt GPU-del av Dense GeGLU FFN (`0..gpu_inter` i VRAM, `gpu_inter..ffn_inter` kjører 100 % parallelt på CPU!).
struct Gemma4SplitFfnGpu {
    gpu_inter: usize,
    gate_buf: Arc<CudaWeightBuffer>,
    up_buf: Arc<CudaWeightBuffer>,
    down_buf: Arc<CudaWeightBuffer>,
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
    /// Når satt kjøres `0..gpu_inter` på GPU samtidig som `gpu_inter..ffn_inter` kjøres på CPU!
    split_ffn_gpu: Option<Gemma4SplitFfnGpu>,

    moe: Option<Gemma4MoeWeights>,
    ple: Option<Gemma4PleBlockWeights>,
    layer_output_scale: Option<f32>,

    /// FP16 CPU KV-cache (halvert RAM-bruk og 2x høyere båndbredde med F16C + null-konvertering mot GPU!)
    k_cache: Vec<u16>,
    v_cache: Vec<u16>,
    /// GPU-resident 1D norm-vekter og FP16 KV-cache for null-sync GPU-dekoding!
    gpu_norms: Option<Gemma4GpuNorms>,
    gpu_kv: Option<CudaKvCacheF16>,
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

    pub fn is_attn_on_gpu(&self) -> bool {
        let q_ok = self
            .attn_qkv
            .as_ref()
            .map(|w| w.gpu_buf.is_some())
            .or_else(|| self.attn_q.as_ref().map(|w| w.gpu_buf.is_some()))
            .unwrap_or(false);
        let kv_ok = if self.has_kv {
            self.attn_qkv.as_ref().map(|w| w.gpu_buf.is_some()).unwrap_or(false)
                || (self.attn_k.as_ref().map(|w| w.gpu_buf.is_some()).unwrap_or(false)
                    && self.attn_v.as_ref().map(|w| w.gpu_buf.is_some()).unwrap_or(true))
        } else {
            true
        };
        let ple_ok = match &self.ple {
            None => true,
            Some(p) => p.inp_gate.gpu_buf.is_some() && p.proj.gpu_buf.is_some(),
        };
        q_ok && kv_ok && self.attn_output.gpu_buf.is_some() && ple_ok
    }

    pub fn is_fully_non_expert_on_gpu(&self) -> bool {
        self.is_attn_on_gpu()
            && self.ffn_gate.gpu_buf.is_some()
            && self.ffn_up.gpu_buf.is_some()
            && self.ffn_down.gpu_buf.is_some()
            && self
                .moe
                .as_ref()
                .map(|m| m.gate_inp.gpu_buf.is_some())
                .unwrap_or(true)
    }

    pub fn is_on_gpu(&self) -> bool {
        self.is_attn_on_gpu()
            && (self.ffn_gate.gpu_buf.is_some() || self.split_ffn_gpu.is_some())
    }

    pub fn attn_plus_ple_weight_bytes(&self) -> usize {
        let mut sum = self.attn_output.byte_len;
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
        sum
    }

    pub fn ffn_weight_bytes(&self) -> usize {
        self.ffn_gate.byte_len + self.ffn_up.byte_len + self.ffn_down.byte_len
    }

    pub fn experts_on_gpu(&self) -> bool {
        match &self.moe {
            None => true,
            Some(moe) => moe.gpu_expert_count >= moe.n_expert && moe.down_exps.gpu_buf.is_some(),
        }
    }

    pub fn has_any_experts_on_gpu(&self) -> bool {
        match &self.moe {
            None => false,
            Some(moe) => moe.gpu_expert_count > 0 && moe.down_exps.gpu_buf.is_some(),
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
        if let Some(ref sf) = self.split_ffn_gpu {
            sum += sf.gate_buf.byte_len + sf.up_buf.byte_len + sf.down_buf.byte_len;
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
        if self.is_fully_non_expert_on_gpu() {
            if let Some(cuda) = crate::gpu::CudaEngine::global() {
                self.try_upload_gpu_norms(&cuda);
                self.try_init_gpu_kv(&cuda);
            }
            return true;
        }
        let Some(cuda) = crate::gpu::CudaEngine::global() else {
            return false;
        };
        // Rydd evt. split-FFN før full opplasting så vi ikke dobbelt-teller VRAM
        self.split_ffn_gpu = None;
        let remaining = self
            .non_expert_weight_bytes()
            .saturating_sub(self.non_expert_gpu_bytes());
        if !cuda.can_safely_alloc(remaining) {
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
        self.try_upload_gpu_norms(&cuda);
        // Aktiver GPU FP16 KV-cache for BÅDE Dense og MoE (eliminerer 100 % av CPU attention på 26B-A4B!)
        self.try_init_gpu_kv(&cuda);
        true
    }

    /// Laster opp kun Attention + PLE + GPU-normer + FP16 GPU KV-cache (for Parallell Hybrid Split-FFN!).
    pub fn try_promote_attn_only_to_gpu(&mut self) -> bool {
        let Some(cuda) = crate::gpu::CudaEngine::global() else {
            return false;
        };
        if let Some(ref mut w) = self.attn_qkv {
            if !w.try_promote_to_gpu() {
                return false;
            }
        }
        if let Some(ref mut w) = self.attn_q {
            if !w.try_promote_to_gpu() {
                return false;
            }
        }
        if self.has_kv {
            if let Some(ref mut w) = self.attn_k {
                if !w.try_promote_to_gpu() {
                    return false;
                }
            }
            if let Some(ref mut w) = self.attn_v {
                if !w.try_promote_to_gpu() {
                    return false;
                }
            }
        }
        if !self.attn_output.try_promote_to_gpu() {
            return false;
        }
        if let Some(ref mut ple) = self.ple {
            if !ple.inp_gate.try_promote_to_gpu() || !ple.proj.try_promote_to_gpu() {
                return false;
            }
        }
        self.try_upload_gpu_norms(&cuda);
        self.try_init_gpu_kv(&cuda);
        self.is_attn_on_gpu() && self.gpu_norms.is_some() && (!self.has_kv || self.gpu_kv.is_some())
    }

    /// Laster opp en kanal-delt FFN-skive `0..gpu_inter` til VRAM for ekte parallell GPU+CPU Split-FFN!
    /// Rader `0..gpu_inter` av `ffn_gate`/`ffn_up` + kolonner `0..gpu_inter` av `ffn_down` (pakket sammenhengende).
    pub fn try_promote_split_ffn_to_gpu(&mut self, want_gpu_inter: usize, n_embd: usize) -> usize {
        if self.moe.is_some() {
            return 0;
        }
        let Some(cuda) = crate::gpu::CudaEngine::global() else {
            return 0;
        };
        let ffn_inter = self.ffn_gate.dims[0];
        let align = self.ffn_down.dtype.block_size().max(32);
        let gpu_inter = (want_gpu_inter.min(ffn_inter) / align) * align;
        if gpu_inter == 0 {
            self.split_ffn_gpu = None;
            return 0;
        }
        if gpu_inter >= ffn_inter {
            self.split_ffn_gpu = None;
            if self.ffn_gate.try_promote_to_gpu()
                && self.ffn_up.try_promote_to_gpu()
                && self.ffn_down.try_promote_to_gpu()
            {
                return ffn_inter;
            }
            self.ffn_gate.evict_from_gpu();
            self.ffn_up.evict_from_gpu();
            self.ffn_down.evict_from_gpu();
            return 0;
        }
        if (ffn_inter - gpu_inter) % align != 0 {
            return 0;
        }
        if !cuda.supports_dtype(self.ffn_gate.dtype)
            || !cuda.supports_dtype(self.ffn_up.dtype)
            || !cuda.supports_dtype(self.ffn_down.dtype)
        {
            return 0;
        }

        // Rydd full-FFN dersom noen deler var lastet før
        self.ffn_gate.evict_from_gpu();
        self.ffn_up.evict_from_gpu();
        self.ffn_down.evict_from_gpu();
        self.split_ffn_gpu = None;

        let g_rb = (n_embd / self.ffn_gate.dtype.block_size()) * self.ffn_gate.dtype.type_size();
        let u_rb = (n_embd / self.ffn_up.dtype.block_size()) * self.ffn_up.dtype.type_size();
        let d_bs = self.ffn_down.dtype.block_size();
        let d_ts = self.ffn_down.dtype.type_size();
        let d_full_rb = (ffn_inter / d_bs) * d_ts;
        let d_gpu_rb = (gpu_inter / d_bs) * d_ts;

        let g_bytes = gpu_inter * g_rb;
        let u_bytes = gpu_inter * u_rb;
        let d_bytes = n_embd * d_gpu_rb;
        if !cuda.can_safely_alloc(g_bytes + u_bytes + d_bytes) {
            return 0;
        }

        let Some(gate_buf) =
            cuda.try_upload_weight(&self.ffn_gate.bytes()[..g_bytes], self.ffn_gate.dtype)
        else {
            return 0;
        };
        let Some(up_buf) = cuda.try_upload_weight(&self.ffn_up.bytes()[..u_bytes], self.ffn_up.dtype)
        else {
            return 0;
        };

        // Pakk kolonnene `0..gpu_inter` for alle `n_embd` rader av `ffn_down` sammenhengende!
        let d_src = self.ffn_down.bytes();
        let mut d_packed = vec![0u8; d_bytes];
        for r in 0..n_embd {
            d_packed[r * d_gpu_rb..(r + 1) * d_gpu_rb]
                .copy_from_slice(&d_src[r * d_full_rb..r * d_full_rb + d_gpu_rb]);
        }
        let Some(down_buf) = cuda.try_upload_weight(&d_packed, self.ffn_down.dtype) else {
            return 0;
        };

        self.split_ffn_gpu = Some(Gemma4SplitFfnGpu {
            gpu_inter,
            gate_buf,
            up_buf,
            down_buf,
        });
        gpu_inter
    }

    fn try_upload_gpu_norms(&mut self, cuda: &Arc<crate::gpu::CudaEngine>) {
        if self.gpu_norms.is_some() {
            return;
        }
        let Some(attn_norm) = cuda.try_upload_f32(&self.attn_norm) else { return };
        let Some(attn_q_norm) = cuda.try_upload_f32(&self.attn_q_norm) else { return };
        let attn_k_norm = match &self.attn_k_norm {
            Some(v) => match cuda.try_upload_f32(v) {
                Some(b) => Some(b),
                None => return,
            },
            None => None,
        };
        let Some(attn_post_norm) = cuda.try_upload_f32(&self.attn_post_norm) else { return };
        let Some(ffn_norm) = cuda.try_upload_f32(&self.ffn_norm) else { return };
        let Some(ffn_post_norm) = cuda.try_upload_f32(&self.ffn_post_norm) else { return };
        let ple_post_norm = match &self.ple {
            Some(ple) => match cuda.try_upload_f32(&ple.post_norm) {
                Some(b) => Some(b),
                None => return,
            },
            None => None,
        };
        let (moe_gate_inp_scale, moe_pre_ffw_norm_2, moe_post_ffw_norm_1, moe_post_ffw_norm_2, moe_down_exps_scale) =
            if let Some(ref moe) = self.moe {
                let Some(gis) = cuda.try_upload_f32(&moe.gate_inp_scale) else { return };
                let Some(pf2) = cuda.try_upload_f32(&moe.pre_ffw_norm_2) else { return };
                let Some(po1) = cuda.try_upload_f32(&moe.post_ffw_norm_1) else { return };
                let Some(po2) = cuda.try_upload_f32(&moe.post_ffw_norm_2) else { return };
                let des = match &moe.down_exps_scale {
                    Some(v) => match cuda.try_upload_f32(v) {
                        Some(b) => Some(b),
                        None => return,
                    },
                    None => None,
                };
                (Some(gis), Some(pf2), Some(po1), Some(po2), des)
            } else {
                (None, None, None, None, None)
            };

        self.gpu_norms = Some(Gemma4GpuNorms {
            attn_norm,
            attn_q_norm,
            attn_k_norm,
            attn_post_norm,
            ffn_norm,
            ffn_post_norm,
            ple_post_norm,
            moe_gate_inp_scale,
            moe_pre_ffw_norm_2,
            moe_post_ffw_norm_1,
            moe_post_ffw_norm_2,
            moe_down_exps_scale,
        });
    }

    fn try_init_gpu_kv(&mut self, cuda: &Arc<crate::gpu::CudaEngine>) {
        if !self.has_kv || self.gpu_kv.is_some() {
            return;
        }
        let kv_dim = self.n_kv_heads * self.head_dim;
        self.gpu_kv = cuda.try_alloc_kv_cache_f16(kv_dim, 256);
    }

    fn is_dense_gpu_resident_ready(&self) -> bool {
        self.moe.is_none()
            && self.gpu_norms.is_some()
            && self.is_fully_non_expert_on_gpu()
            && (!self.has_kv || self.gpu_kv.is_some())
    }

    /// True når et Dense-lag har GPU Attention + FP16 GPU KV + GPU-normer og enten kanal-delt Split-FFN
    /// eller 100 % CPU-FFN (kjøres inne i `CudaDecodeSession::run_gemma4_dense_split_ffn_layer`!).
    fn is_dense_split_ffn_session_ready(&self) -> bool {
        self.moe.is_none()
            && !self.is_dense_gpu_resident_ready()
            && self.gpu_norms.is_some()
            && self.is_attn_on_gpu()
            && (!self.has_kv || self.gpu_kv.is_some())
            && self.ffn_gate.gpu_buf.is_none()
            && self.ffn_up.gpu_buf.is_none()
            && self.ffn_down.gpu_buf.is_none()
    }

    /// True når et MoE-lag kan kjøres inne i `CudaDecodeSession::run_gemma4_moe_layer`
    /// (både 100 % GPU-eksperter OG Hybrid 0%/delvis GPU+CPU-eksperter!).
    fn is_moe_gpu_session_ready(&self, cuda: &crate::gpu::CudaEngine, n_embd: usize) -> bool {
        let Some(ref moe) = self.moe else { return false };
        let Some(ref norms) = self.gpu_norms else { return false };
        if !self.is_fully_non_expert_on_gpu() || (self.has_kv && self.gpu_kv.is_none()) {
            return false;
        }
        if norms.moe_gate_inp_scale.is_none()
            || norms.moe_pre_ffw_norm_2.is_none()
            || norms.moe_post_ffw_norm_1.is_none()
            || norms.moe_post_ffw_norm_2.is_none()
            || (moe.down_exps_scale.is_some() && norms.moe_down_exps_scale.is_none())
        {
            return false;
        }
        if moe.n_expert > 512 || moe.n_expert_used == 0 || moe.n_expert_used > 16 {
            return false;
        }
        if moe.gpu_expert_count > 0 {
            let exps_bufs_ok = moe.down_exps.gpu_buf.is_some()
                && (moe.gate_up_exps.as_ref().map(|w| w.gpu_buf.is_some()).unwrap_or(false)
                    || (moe.gate_exps.as_ref().map(|w| w.gpu_buf.is_some()).unwrap_or(false)
                        && moe.up_exps.as_ref().map(|w| w.gpu_buf.is_some()).unwrap_or(false)));
            if !exps_bufs_ok {
                return false;
            }
            let gu_dtype = moe
                .gate_up_exps
                .as_ref()
                .map(|w| w.dtype)
                .or_else(|| moe.gate_exps.as_ref().map(|w| w.dtype))
                .unwrap_or(moe.down_exps.dtype);
            if !cuda.supports_moe_gpu_exps(gu_dtype, moe.down_exps.dtype, moe.n_ff_exp, n_embd) {
                return false;
            }
        }
        true
    }

    fn is_moe_full_gpu_resident_ready(&self, cuda: &crate::gpu::CudaEngine, n_embd: usize) -> bool {
        self.is_moe_gpu_session_ready(cuda, n_embd) && self.experts_on_gpu()
    }

    fn is_pure_gpu_graph_ready(&self, cuda: &crate::gpu::CudaEngine, n_embd: usize) -> bool {
        self.is_dense_gpu_resident_ready() || self.is_moe_full_gpu_resident_ready(cuda, n_embd)
    }

    fn is_any_gpu_session_ready(&self, cuda: &crate::gpu::CudaEngine, n_embd: usize) -> bool {
        self.is_dense_gpu_resident_ready()
            || self.is_dense_split_ffn_session_ready()
            || self.is_moe_gpu_session_ready(cuda, n_embd)
    }

    pub fn non_expert_gpu_bytes(&self) -> usize {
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
        if let Some(ref sf) = self.split_ffn_gpu {
            sum += sf.gate_buf.byte_len + sf.up_buf.byte_len + sf.down_buf.byte_len;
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
        }
        sum
    }

    /// Delvis grenselag-offloading: når et helt Gemma 4-lag ikke får plass i gjenværende VRAM,
    /// utnytter vi hver siste ledige MB ved å prioritere:
    /// 1) Fusjonert FFN-trio (`ffn_gate + ffn_up + ffn_down` = ~75 % av lagets båndbredde -> 1 GPU-kjerne!)
    /// 2) Attention-projeksjoner (`attn_qkv` eller `attn_q/k/v + attn_output`)
    /// 3) Største enkeltmatriser som får plass (kjøres med ekte GPU+CPU-overlapp i `matmul_group_hybrid`!)
    pub fn try_promote_partial_non_experts_to_gpu(&mut self) -> usize {
        let Some(cuda) = crate::gpu::CudaEngine::global() else {
            return 0;
        };
        let before = self.non_expert_gpu_bytes();

        // 1. Prøv hele FFN GeGLU-trioen først (største og mest båndbreddekritiske delen i Gemma 4)
        let ffn_bytes = self.ffn_gate.byte_len + self.ffn_up.byte_len + self.ffn_down.byte_len;
        if self.ffn_gate.gpu_buf.is_none() && cuda.can_safely_alloc(ffn_bytes) {
            if self.ffn_gate.try_promote_to_gpu()
                && self.ffn_up.try_promote_to_gpu()
                && self.ffn_down.try_promote_to_gpu()
            {
                // Prøv også PLE / router hvis de får plass ved siden av
                if let Some(ref mut ple) = self.ple {
                    let _ = ple.inp_gate.try_promote_to_gpu();
                    let _ = ple.proj.try_promote_to_gpu();
                }
                if let Some(ref mut moe) = self.moe {
                    let _ = moe.gate_inp.try_promote_to_gpu();
                }
            } else {
                self.ffn_gate.evict_from_gpu();
                self.ffn_up.evict_from_gpu();
                self.ffn_down.evict_from_gpu();
            }
        }

        // 2. Prøv attention-projeksjoner eller individuelle store vekter som passer i siste rest av VRAM
        if let Some(ref mut w) = self.attn_qkv {
            let _ = w.try_promote_to_gpu();
        }
        if let Some(ref mut w) = self.attn_q {
            let _ = w.try_promote_to_gpu();
        }
        if self.has_kv {
            if let Some(ref mut w) = self.attn_k {
                let _ = w.try_promote_to_gpu();
            }
            if let Some(ref mut w) = self.attn_v {
                let _ = w.try_promote_to_gpu();
            }
        }
        let _ = self.attn_output.try_promote_to_gpu();
        if self.ffn_down.gpu_buf.is_none() {
            let _ = self.ffn_down.try_promote_to_gpu();
        }
        if self.ffn_gate.gpu_buf.is_none() {
            let _ = self.ffn_gate.try_promote_to_gpu();
        }
        if self.ffn_up.gpu_buf.is_none() {
            let _ = self.ffn_up.try_promote_to_gpu();
        }
        if let Some(ref mut ple) = self.ple {
            let _ = ple.inp_gate.try_promote_to_gpu();
            let _ = ple.proj.try_promote_to_gpu();
        }
        if let Some(ref mut moe) = self.moe {
            let _ = moe.gate_inp.try_promote_to_gpu();
        }

        self.non_expert_gpu_bytes().saturating_sub(before)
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
        // Rydd evt. delvis opplasting før full opplasting
        self.evict_experts_from_gpu();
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
        if let Some(ref mut moe) = self.moe {
            moe.gpu_expert_count = moe.n_expert;
        }
        true
    }

    /// Delvis MoE-ekspert-offloading for grenselag i Gemma 4 26B-A4B:
    /// Laster opp et sammenhengende prefiks `0..fit_experts` til gjenværende VRAM slik at ingen
    /// hundrevis av MB VRAM blir liggende brakk! Under kjøring går valgte eksperter `< fit_experts`
    /// asynkront på GPU samtidig som eksperter `>= fit_experts` kjører fusjonert på CPU!
    /// Laster opp eksakt `want_k` (opptil `n_expert`) eksperter i dette laget til GPU VRAM
    /// (brukes til jevn/balansert ekspert-fordeling over ALLE 30 lag i Gemma 4 26B-A4B!).
    pub fn try_promote_k_experts_to_gpu(&mut self, want_k: usize, n_embd: usize) -> usize {
        let Some(cuda) = crate::gpu::CudaEngine::global() else {
            return 0;
        };
        let (n_exp, dn_exp_bytes, gu_exp_bytes, g_exp_bytes, u_exp_bytes) = {
            let Some(ref moe) = self.moe else {
                return 0;
            };
            let dn_eb = n_embd
                * (moe.n_ff_exp / moe.down_exps.dtype.block_size())
                * moe.down_exps.dtype.type_size();
            let (gu_eb, g_eb, u_eb) = if let Some(ref gu) = moe.gate_up_exps {
                let b = (2 * moe.n_ff_exp) * (n_embd / gu.dtype.block_size()) * gu.dtype.type_size();
                (b, 0, 0)
            } else {
                let ge = moe.gate_exps.as_ref().unwrap();
                let ue = moe.up_exps.as_ref().unwrap();
                let gb = moe.n_ff_exp * (n_embd / ge.dtype.block_size()) * ge.dtype.type_size();
                let ub = moe.n_ff_exp * (n_embd / ue.dtype.block_size()) * ue.dtype.type_size();
                (0, gb, ub)
            };
            (moe.n_expert, dn_eb, gu_eb, g_eb, u_eb)
        };
        let fit = want_k.min(n_exp);
        if fit == 0 {
            self.evict_experts_from_gpu();
            return 0;
        }
        if fit == n_exp {
            return if self.try_promote_experts_to_gpu() {
                n_exp
            } else {
                0
            };
        }
        let needed = fit * (dn_exp_bytes + gu_exp_bytes + g_exp_bytes + u_exp_bytes);
        if needed == 0 || !cuda.can_safely_alloc(needed) {
            return 0;
        }
        self.evict_experts_from_gpu();
        let Some(ref mut moe) = self.moe else { return 0 };
        let ok = if let Some(ref mut gu) = moe.gate_up_exps {
            gu.try_promote_prefix_to_gpu(fit * gu_exp_bytes)
                && moe.down_exps.try_promote_prefix_to_gpu(fit * dn_exp_bytes)
        } else {
            let ge = moe.gate_exps.as_mut().unwrap();
            let ue = moe.up_exps.as_mut().unwrap();
            ge.try_promote_prefix_to_gpu(fit * g_exp_bytes)
                && ue.try_promote_prefix_to_gpu(fit * u_exp_bytes)
                && moe.down_exps.try_promote_prefix_to_gpu(fit * dn_exp_bytes)
        };
        if ok {
            moe.gpu_expert_count = fit;
            fit
        } else {
            self.evict_experts_from_gpu();
            0
        }
    }

    pub fn try_promote_partial_experts_to_gpu(&mut self, n_embd: usize) -> usize {
        if self.experts_on_gpu() {
            return self.moe.as_ref().map(|m| m.n_expert).unwrap_or(0);
        }
        let Some(cuda) = crate::gpu::CudaEngine::global() else {
            return 0;
        };
        let Some(ref mut moe) = self.moe else {
            return 0;
        };
        if moe.n_expert == 0 {
            return 0;
        }
        let dn_exp_bytes =
            n_embd * (moe.n_ff_exp / moe.down_exps.dtype.block_size()) * moe.down_exps.dtype.type_size();
        let (gu_exp_bytes, g_exp_bytes, u_exp_bytes) = if let Some(ref gu) = moe.gate_up_exps {
            let b = (2 * moe.n_ff_exp) * (n_embd / gu.dtype.block_size()) * gu.dtype.type_size();
            (b, 0, 0)
        } else {
            let ge = moe.gate_exps.as_ref().unwrap();
            let ue = moe.up_exps.as_ref().unwrap();
            let gb = moe.n_ff_exp * (n_embd / ge.dtype.block_size()) * ge.dtype.type_size();
            let ub = moe.n_ff_exp * (n_embd / ue.dtype.block_size()) * ue.dtype.type_size();
            (0, gb, ub)
        };
        let bytes_per_expert = dn_exp_bytes + gu_exp_bytes + g_exp_bytes + u_exp_bytes;
        if bytes_per_expert == 0 {
            return 0;
        }

        let avail = cuda.safe_allocatable_bytes();
        let fit = (avail / bytes_per_expert).min(moe.n_expert);
        if fit < 4 {
            return 0;
        }

        moe.down_exps.evict_from_gpu();
        if let Some(ref mut w) = moe.gate_up_exps {
            w.evict_from_gpu();
        }
        if let Some(ref mut w) = moe.gate_exps {
            w.evict_from_gpu();
        }
        if let Some(ref mut w) = moe.up_exps {
            w.evict_from_gpu();
        }
        moe.gpu_expert_count = 0;

        let ok = if let Some(ref mut gu) = moe.gate_up_exps {
            gu.try_promote_prefix_to_gpu(fit * gu_exp_bytes)
                && moe.down_exps.try_promote_prefix_to_gpu(fit * dn_exp_bytes)
        } else {
            let ge = moe.gate_exps.as_mut().unwrap();
            let ue = moe.up_exps.as_mut().unwrap();
            ge.try_promote_prefix_to_gpu(fit * g_exp_bytes)
                && ue.try_promote_prefix_to_gpu(fit * u_exp_bytes)
                && moe.down_exps.try_promote_prefix_to_gpu(fit * dn_exp_bytes)
        };

        if ok {
            moe.gpu_expert_count = fit;
            fit
        } else {
            self.evict_experts_from_gpu();
            0
        }
    }

    pub fn evict_experts_from_gpu(&mut self) {
        if let Some(ref mut moe) = self.moe {
            moe.gpu_expert_count = 0;
        }
        for w in self.expert_weights_mut() {
            w.evict_from_gpu();
        }
    }

    pub fn prefetch_cpu_weights(&self, n_embd: usize) {
        if let Some(ref w) = self.attn_qkv {
            w.prefetch_to_ram();
        }
        if let Some(ref w) = self.attn_q {
            w.prefetch_to_ram();
        }
        if self.has_kv {
            if let Some(ref w) = self.attn_k {
                w.prefetch_to_ram();
            }
            if let Some(ref w) = self.attn_v {
                w.prefetch_to_ram();
            }
        }
        self.attn_output.prefetch_to_ram();
        self.ffn_gate.prefetch_to_ram();
        self.ffn_up.prefetch_to_ram();
        self.ffn_down.prefetch_to_ram();
        if let Some(ref ple) = self.ple {
            ple.inp_gate.prefetch_to_ram();
            ple.proj.prefetch_to_ram();
        }
        if let Some(ref moe) = self.moe {
            moe.gate_inp.prefetch_to_ram();
            if moe.gpu_expert_count < moe.n_expert {
                let cpu_exps = moe.n_expert - moe.gpu_expert_count;
                let dn_eb = n_embd
                    * (moe.n_ff_exp / moe.down_exps.dtype.block_size())
                    * moe.down_exps.dtype.type_size();
                moe.down_exps
                    .prefetch_subrange_to_ram(moe.gpu_expert_count * dn_eb, cpu_exps * dn_eb);
                if let Some(ref gu) = moe.gate_up_exps {
                    let gu_eb = (2 * moe.n_ff_exp)
                        * (n_embd / gu.dtype.block_size())
                        * gu.dtype.type_size();
                    gu.prefetch_subrange_to_ram(moe.gpu_expert_count * gu_eb, cpu_exps * gu_eb);
                } else {
                    if let Some(ref ge) = moe.gate_exps {
                        let eb = moe.n_ff_exp
                            * (n_embd / ge.dtype.block_size())
                            * ge.dtype.type_size();
                        ge.prefetch_subrange_to_ram(moe.gpu_expert_count * eb, cpu_exps * eb);
                    }
                    if let Some(ref ue) = moe.up_exps {
                        let eb = moe.n_ff_exp
                            * (n_embd / ue.dtype.block_size())
                            * ue.dtype.type_size();
                        ue.prefetch_subrange_to_ram(moe.gpu_expert_count * eb, cpu_exps * eb);
                    }
                }
            }
        }
    }

    pub fn evict_non_experts_from_gpu(&mut self) {
        if let Some(ref gkv) = self.gpu_kv {
            let _ = gkv.download_tail_to_cpu_f16(&mut self.k_cache, &mut self.v_cache);
        }
        self.gpu_kv = None;
        self.gpu_norms = None;
        self.split_ffn_gpu = None;
        for w in self.non_expert_weights_mut() {
            w.evict_from_gpu();
        }
    }

    pub fn evict_from_gpu(&mut self) {
        self.evict_experts_from_gpu();
        self.evict_non_experts_from_gpu();
    }
}

struct CachedGemma4Graph {
    exec: CudaGraphExecHandle,
    ws_gen: u64,
    gpu_prefix: usize,
    include_output: bool,
    use_gpu_ple: bool,
    kv_ptrs: Vec<(u64, u64)>,
}

/// Gjenbrukbare arbeidsbuffere + forhåndsberegnet RoPE cos/sin-cache for 0 heap-allokeringer per lag på CPU!
#[derive(Default)]
struct Gemma4CpuScratch {
    normed: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
    mlp_in: Vec<f32>,
    moe_in: Vec<f32>,
    split_ffn_in: Vec<f32>,
    split_cpu_out: Vec<f32>,
    tok_ple_row: Vec<f32>,
    k_f16_tmp: Vec<u16>,
    v_f16_tmp: Vec<u16>,
    rope_pos_swa: usize,
    rope_cos_swa: Vec<f32>,
    rope_sin_swa: Vec<f32>,
    rope_pos_full: usize,
    rope_cos_full: Vec<f32>,
    rope_sin_full: Vec<f32>,
}

impl Gemma4CpuScratch {
    #[inline]
    fn ensure_rope_swa(&mut self, pos: usize, inv_freq: &[f32]) {
        if self.rope_cos_swa.len() == inv_freq.len() && self.rope_pos_swa == pos {
            return;
        }
        let half = inv_freq.len();
        self.rope_cos_swa.resize(half, 1.0);
        self.rope_sin_swa.resize(half, 0.0);
        let pos_f = pos as f32;
        for j in 0..half {
            let freq = inv_freq[j];
            if freq == 0.0 {
                self.rope_cos_swa[j] = 1.0;
                self.rope_sin_swa[j] = 0.0;
            } else {
                let (s, c) = (pos_f * freq).sin_cos();
                self.rope_cos_swa[j] = c;
                self.rope_sin_swa[j] = s;
            }
        }
        self.rope_pos_swa = pos;
    }

    #[inline]
    fn ensure_rope_full(&mut self, pos: usize, inv_freq: &[f32]) {
        if self.rope_cos_full.len() == inv_freq.len() && self.rope_pos_full == pos {
            return;
        }
        let half = inv_freq.len();
        self.rope_cos_full.resize(half, 1.0);
        self.rope_sin_full.resize(half, 0.0);
        let pos_f = pos as f32;
        for j in 0..half {
            let freq = inv_freq[j];
            if freq == 0.0 {
                self.rope_cos_full[j] = 1.0;
                self.rope_sin_full[j] = 0.0;
            } else {
                let (s, c) = (pos_f * freq).sin_cos();
                self.rope_cos_full[j] = c;
                self.rope_sin_full[j] = s;
            }
        }
        self.rope_pos_full = pos;
    }
}

pub struct Gemma4NativeEngine {
    tok_embeddings: MmapWeight,
    output_norm: Vec<f32>,
    output_norm_gpu: Option<Arc<CudaF32Buffer>>,
    output: MmapWeight,
    /// Rad-delt `output.weight`-prefiks `(gpu_buf, gpu_rows)` ved stram VRAM (overlappet GPU+CPU lm_head!).
    output_split_gpu: Option<(Arc<CudaWeightBuffer>, usize)>,
    /// Per-Layer Embeddings (PLE) for E2B / E4B
    per_layer_tok_embd: Option<MmapWeight>,
    per_layer_model_proj: Option<MmapWeight>,
    per_layer_proj_norm: Option<Vec<f32>>,
    per_layer_proj_norm_gpu: Option<Arc<CudaF32Buffer>>,
    n_embd_per_layer: usize,
    /// Proportional RoPE frequency divisors (`rope_freqs.weight`) for full-attention layers
    rope_freqs_full: Option<Vec<f32>>,
    rope_freqs_full_gpu: Option<Arc<CudaF32Buffer>>,
    /// Forhåndsberegnede inverse RoPE-frekvenser (eliminerer ~128 000 `powf`+`sin_cos` per token på CPU!)
    rope_inv_freq_swa: Vec<f32>,
    rope_inv_freq_full: Vec<f32>,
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
    /// Tidspunkt for siste VRAM/KV-evakuering – hindrer oscillasjon (re-promotering rett tilbake i VRAM-taket)
    last_kv_evict: Option<std::time::Instant>,
    /// Innfanget CUDA Graph for 1-token GPU-dekoding (1 driver-kall i stedet for ~450!)
    cached_graph: Option<CachedGemma4Graph>,
    /// Gjenbrukbare arbeidsbuffere for 1-token CPU/hybrid dekoding (0 per-lag heap-allokering!)
    cpu_scratch: Gemma4CpuScratch,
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
                    gpu_expert_count: 0,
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
                split_ffn_gpu: None,
                moe,
                ple,
                layer_output_scale,
                k_cache: Vec::new(),
                v_cache: Vec::new(),
                gpu_norms: None,
                gpu_kv: None,
            });
        }

        // Forhåndsberegn RoPE inverse frekvenser ÉN gang (0 `powf` per token!)
        let build_inv_freq = |rope_dim: usize, base: f32, ff: Option<&[f32]>| -> Vec<f32> {
            let half = rope_dim / 2;
            let inv_rd = 1.0f32 / (rope_dim.max(1) as f32);
            (0..half)
                .map(|j| {
                    let f = ff.and_then(|arr| arr.get(j).copied()).unwrap_or(1.0);
                    if f > 1e15 || f.is_infinite() {
                        0.0
                    } else {
                        let eff_f = if f != 0.0 { f } else { 1.0 };
                        1.0f32 / (base.powf((2 * j) as f32 * inv_rd) * eff_f)
                    }
                })
                .collect()
        };
        let rope_inv_freq_swa = build_inv_freq(rope_dim_swa, rope_freq_base_swa, None);
        let rope_inv_freq_full =
            build_inv_freq(rope_dim_full, rope_freq_base_full, rope_freqs_full.as_deref());

        let mut engine = Self {
            tok_embeddings,
            output_norm,
            output_norm_gpu: None,
            output,
            output_split_gpu: None,
            per_layer_tok_embd,
            per_layer_model_proj,
            per_layer_proj_norm,
            per_layer_proj_norm_gpu: None,
            n_embd_per_layer,
            rope_freqs_full,
            rope_freqs_full_gpu: None,
            rope_inv_freq_swa,
            rope_inv_freq_full,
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
            last_kv_evict: None,
            cached_graph: None,
            cpu_scratch: Gemma4CpuScratch {
                rope_pos_swa: usize::MAX,
                rope_pos_full: usize::MAX,
                ..Default::default()
            },
        };

        // ====================================================================
        // SMART GEMMA 4 HYBRID GPU+CPU-PLASSERING (Full GPU / Split-FFN / Uniform MoE / Tight VRAM)
        // ====================================================================
        if let Some(cuda) = crate::gpu::CudaEngine::global() {
            println!(
                "Starter dynamisk Gemma 4 GPU-allokering ({}) på {} ...",
                engine.variant_label, cuda.device_name
            );
            if let Some(ref mut ple_proj) = engine.per_layer_model_proj {
                let _ = ple_proj.try_promote_to_gpu();
            }
            // Last opp små, kritiske 1D-normer og RoPE-faktorer FØRST (~20 KB totalt) før lagene fyller VRAM!
            engine.output_norm_gpu = cuda.try_upload_f32(&engine.output_norm);
            engine.per_layer_proj_norm_gpu = engine
                .per_layer_proj_norm
                .as_deref()
                .and_then(|v| cuda.try_upload_f32(v));
            engine.rope_freqs_full_gpu = engine
                .rope_freqs_full
                .as_deref()
                .and_then(|v| cuda.try_upload_f32(v));

            let safe_vram = cuda.safe_allocatable_bytes();
            let total_non_exp_bytes: usize = engine
                .blocks
                .iter()
                .map(|b| b.non_expert_weight_bytes())
                .sum();
            let total_dense_needed = total_non_exp_bytes + engine.output.byte_len;
            let all_attn_bytes: usize = engine
                .blocks
                .iter()
                .map(|b| b.attn_plus_ple_weight_bytes())
                .sum();
            let total_ffn_bytes: usize = engine.blocks.iter().map(|b| b.ffn_weight_bytes()).sum();
            let kv_init_bytes: usize = engine
                .blocks
                .iter()
                .filter(|b| b.has_kv)
                .map(|b| 256 * b.n_kv_heads * b.head_dim * 4)
                .sum();
            let kv_headroom = kv_init_bytes.max(64 * 1024 * 1024);

            let mut used_split_ffn = false;
            let mut split_dense_idx: Option<usize> = None;

            // REGIME A (Hybrid Dense med medium/stor VRAM): Hvis hele Dense-modellen ikke får plass
            // i VRAM, MEN all Attention + PLE + output.weight + KV-margin + >= 8 % FFN får plass:
            // Aktiver PARALLELL SPLIT-FFN på ALLE lag! Da kjøres Attention 100 % på GPU og
            // GPU-FFN + CPU-FFN kjører 100 % SAMTIDIG på hvert lag (+30%–65% høyere tok/s enn prefiks-splitt!).
            let split_ffn_eligible = !engine.is_moe
                && total_dense_needed + kv_init_bytes > safe_vram
                && total_ffn_bytes > 0
                && safe_vram
                    >= all_attn_bytes
                        + engine.output.byte_len
                        + kv_headroom
                        + (total_ffn_bytes / 12);

            if split_ffn_eligible {
                let _ = engine.output.try_promote_to_gpu();
                let mut all_attn_ok = true;
                for blk in &mut engine.blocks {
                    if !blk.try_promote_attn_only_to_gpu() {
                        all_attn_ok = false;
                        break;
                    }
                }
                if all_attn_ok {
                    used_split_ffn = true;
                    let rem_vram = cuda.safe_allocatable_bytes();
                    let ffn_frac = (rem_vram as f64 / total_ffn_bytes as f64).clamp(0.0, 0.99);
                    let mut sum_gpu_inter = 0usize;
                    let mut sum_tot_inter = 0usize;
                    for blk in &mut engine.blocks {
                        let ffn_inter = blk.ffn_gate.dims[0];
                        let want = ((ffn_inter as f64) * ffn_frac) as usize;
                        let placed = blk.try_promote_split_ffn_to_gpu(want, engine.n_embd);
                        sum_gpu_inter += placed;
                        sum_tot_inter += ffn_inter;
                    }
                    let pct = if sum_tot_inter > 0 {
                        (sum_gpu_inter as f64 * 100.0) / (sum_tot_inter as f64)
                    } else {
                        0.0
                    };
                    println!(
                        "⚡ Parallell Hybrid Split-FFN aktivert på alle {} lag: 100% GPU Attention + {:.1}% GPU / {:.1}% CPU samtidig FFN!",
                        engine.blocks.len(),
                        pct,
                        100.0 - pct
                    );
                } else {
                    for blk in &mut engine.blocks {
                        blk.evict_from_gpu();
                    }
                }
            }

            if !used_split_ffn {
                // REGIME B (Full GPU, Tight VRAM Dense, eller MoE):
                if engine.output.byte_len <= safe_vram / 2 {
                    let _ = engine.output.try_promote_to_gpu();
                }

                for (i, blk) in engine.blocks.iter_mut().enumerate() {
                    if !blk.try_promote_non_experts_to_gpu() {
                        split_dense_idx = Some(i);
                        // På grenselaget (Tight VRAM Dense): prøv Attention + Split-FFN først for
                        // å holde grenselaget inne i samme GPU-sesjon med parallell FFN!
                        let mut boundary_split_ok = false;
                        if !engine.is_moe
                            && cuda.can_safely_alloc(blk.attn_plus_ple_weight_bytes() + 16 * 1024 * 1024)
                            && blk.try_promote_attn_only_to_gpu()
                        {
                            let rem = cuda.safe_allocatable_bytes();
                            let ffn_b = blk.ffn_weight_bytes().max(1);
                            let frac = (rem as f64 / ffn_b as f64).clamp(0.0, 0.95);
                            let want = ((blk.ffn_gate.dims[0] as f64) * frac) as usize;
                            let placed = blk.try_promote_split_ffn_to_gpu(want, engine.n_embd);
                            if placed > 0 {
                                boundary_split_ok = true;
                                println!(
                                    "GPU VRAM nådde trygg grense ved Gemma 4 lag {} (grenselag kjører GPU Attention + {:.0}%/{:.0}% Parallell Split-FFN).",
                                    i,
                                    (placed as f64 * 100.0) / (blk.ffn_gate.dims[0] as f64),
                                    100.0 - (placed as f64 * 100.0) / (blk.ffn_gate.dims[0] as f64)
                                );
                            } else {
                                blk.evict_non_experts_from_gpu();
                            }
                        }
                        if !boundary_split_ok {
                            let partial_bytes = blk.try_promote_partial_non_experts_to_gpu();
                            if partial_bytes > 0 {
                                println!(
                                    "GPU VRAM nådde trygg grense ved Gemma 4 lag {} (+{:.0} MB delvis grenselag i VRAM). Resterende lag kjøres på CPU AVX2+F16C.",
                                    i,
                                    partial_bytes as f64 / (1024.0 * 1024.0)
                                );
                            } else {
                                println!(
                                    "GPU VRAM nådde trygg grense ved Gemma 4 lag {}. Resterende lag kjøres på CPU AVX2+F16C.",
                                    i
                                );
                            }
                        }
                        break;
                    }
                }
                if engine.output.gpu_buf.is_none() && !engine.output.try_promote_to_gpu() {
                    // Tight VRAM fallback: rad-del 262k `output.weight` mellom GPU og CPU i parallell!
                    let avail = cuda.safe_allocatable_bytes();
                    let vocab = engine.output.dims[0];
                    let rb = (engine.n_embd / engine.output.dtype.block_size())
                        * engine.output.dtype.type_size();
                    if avail >= 64 * 1024 * 1024 && rb > 0 && vocab >= 256 {
                        let fit_rows = ((avail / rb) / 256) * 256;
                        if fit_rows >= 256 && fit_rows < vocab {
                            if let Some(buf) = cuda.try_upload_weight(
                                &engine.output.bytes()[..fit_rows * rb],
                                engine.output.dtype,
                            ) {
                                println!(
                                    "⚡ Rad-delt output-hode aktivert: {}/{} rader på GPU overlappet med CPU!",
                                    fit_rows, vocab
                                );
                                engine.output_split_gpu = Some((buf, fit_rows));
                            }
                        }
                    }
                }
            }

            let mut has_cpu_experts = false;
            if engine.is_moe {
                let total_exp_bytes: usize =
                    engine.blocks.iter().map(|b| b.expert_weight_bytes()).sum();
                let avail = cuda.safe_allocatable_bytes();
                let moe_layers: Vec<usize> = engine
                    .blocks
                    .iter()
                    .enumerate()
                    .filter_map(|(i, b)| if b.moe.is_some() { Some(i) } else { None })
                    .collect();

                if avail >= total_exp_bytes && total_exp_bytes > 0 {
                    let mut moe_gpu_full = 0usize;
                    for &i in &moe_layers {
                        if engine.blocks[i].try_promote_experts_to_gpu() {
                            moe_gpu_full += 1;
                        } else {
                            has_cpu_experts = true;
                        }
                    }
                    println!(
                        "⚡ Gemma 4 Full-GPU MoE: {}/{} ekspert-lag i GPU VRAM (0-sync + CUDA Graphs)!",
                        moe_gpu_full,
                        moe_layers.len()
                    );
                } else if !moe_layers.is_empty() {
                    has_cpu_experts = true;
                    // REGIME C (Hybrid MoE – Balansert Jevn Ekspert-fordeling over ALLE 30 lag!):
                    // Fordel ledig ekspert-VRAM jevnt slik at HVERT eneste lag får parallell GPU+CPU
                    // ekspert-overlapp sammen med GPU Attention + GPU Router + GPU Shared MLP!
                    let n_exp_0 = engine.blocks[moe_layers[0]]
                        .moe
                        .as_ref()
                        .map(|m| m.n_expert)
                        .unwrap_or(1)
                        .max(1);
                    let avg_exp_bytes = (total_exp_bytes / (moe_layers.len() * n_exp_0)).max(1);
                    let total_fit_exps = avail / avg_exp_bytes;
                    let base_per_layer = total_fit_exps / moe_layers.len();
                    let extra_layers = total_fit_exps % moe_layers.len();

                    if base_per_layer >= 4 {
                        let mut placed_total = 0usize;
                        for (idx, &il) in moe_layers.iter().enumerate() {
                            let want_k = base_per_layer + usize::from(idx < extra_layers);
                            placed_total +=
                                engine.blocks[il].try_promote_k_experts_to_gpu(want_k, engine.n_embd);
                        }
                        println!(
                            "⚡ Gemma 4 Balansert Hybrid MoE: ~{} eksperter/lag ({} totalt) jevnt fordelt på GPU + parallell CPU-overlapp i alle {} lag!",
                            base_per_layer,
                            placed_total,
                            moe_layers.len()
                        );
                    } else {
                        // Ekstremt stram VRAM (< 4 eksperter/lag): behold 100 % GPU Attention+Router+Shared
                        // på ALLE lag (overlappet med 100 % CPU-eksperter per lag!) og evt. noen eksperter på lag 0.
                        let mut placed_total = 0usize;
                        for &il in &moe_layers {
                            let fit = engine.blocks[il].try_promote_partial_experts_to_gpu(engine.n_embd);
                            placed_total += fit;
                            if fit == 0 {
                                break;
                            }
                        }
                        println!(
                            "⚡ Gemma 4 Hybrid MoE: 100% GPU Attention+Router+Shared MLP + {} GPU-eksperter (resten overlappet CPU AVX2)!",
                            placed_total
                        );
                    }
                }
            }

            let session_layers = engine
                .blocks
                .iter()
                .take_while(|b| b.is_any_gpu_session_ready(&cuda, engine.n_embd))
                .count();
            let graph_layers = engine
                .blocks
                .iter()
                .take_while(|b| b.is_pure_gpu_graph_ready(&cuda, engine.n_embd))
                .count();
            if session_layers > 0 {
                println!(
                    "GPU-resident dekoding aktivert for {} / {} lag ({} CUDA-Graph-klare, FP16 GPU KV-cache + DP4A Q8_1)!",
                    session_layers,
                    engine.blocks.len(),
                    graph_layers
                );
            }

            // Frigjør dupliserte mmap-sider i Windows-RAM for vekter som nå ligger i VRAM (kritisk på 16 GB RAM!)
            // og forhåndslast kun gjenværende CPU-lag varmt i RAM ved hybrid splitt.
            let is_hybrid_split = used_split_ffn
                || split_dense_idx.is_some()
                || has_cpu_experts
                || engine.output.gpu_buf.is_none();
            if cuda.offloaded_bytes.load(Ordering::Relaxed) > 0 {
                crate::hardware::trim_process_working_set();
                if is_hybrid_split {
                    let start_idx = split_dense_idx.unwrap_or(0);
                    for blk in &engine.blocks[start_idx..] {
                        if !blk.is_fully_non_expert_on_gpu() || !blk.experts_on_gpu() {
                            blk.prefetch_cpu_weights(engine.n_embd);
                        }
                    }
                    if engine.output.gpu_buf.is_none() {
                        engine.output.prefetch_to_ram();
                    }
                }
            }
        }
        let status = engine.get_hybrid_status();
        println!("Allokeringsstatus ({}): {}", engine.variant_label, status.summary());
        Ok(engine)
    }

    #[inline]
    fn invalidate_graph(&mut self) {
        self.cached_graph = None;
    }

    pub fn get_hybrid_status(&self) -> HybridStatus {
        let total_layers = self.blocks.len();
        let gpu_layers = self.blocks.iter().filter(|b| b.is_on_gpu()).count();
        let cpu_layers = total_layers.saturating_sub(gpu_layers);
        let mut gpu_vram_bytes: usize = self.blocks.iter().map(|b| b.gpu_bytes()).sum();
        let output_on_gpu = self.output.gpu_buf.is_some() || self.output_split_gpu.is_some();
        if let Some(ref buf) = self.output.gpu_buf {
            gpu_vram_bytes += buf.byte_len;
        }
        if let Some((ref buf, _)) = self.output_split_gpu {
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
        // KRITISK: Evakuer KUN fra GPU VRAM ved reelt VRAM-trykk eller GPU-varme >= 88°C –
        // ALDRI pga. høyt system-RAM-forbruk fra CPU-lagene (det skaper en negativ spiral!).
        if cuda.is_vram_under_pressure() || snap.gpu_temp_c >= 88 {
            self.last_kv_evict = Some(std::time::Instant::now());
            self.invalidate_graph();
            // 1. Kast ut MoE-eksperter først (frigjør mest VRAM per lag uten å bremse attention)
            if self.is_moe {
                for i in (0..self.blocks.len()).rev() {
                    if self.blocks[i].has_any_experts_on_gpu() {
                        self.blocks[i].evict_experts_from_gpu();
                        return Some(format!(
                            "⚡ Dynamisk avlasting: flyttet MoE-eksperter i lag {} til CPU",
                            i
                        ));
                    }
                }
            }
            // 2. Evakuer evt. Split-FFN-skiver før hele lag (beholder GPU Attention intakt!)
            for i in (0..self.blocks.len()).rev() {
                if self.blocks[i].split_ffn_gpu.is_some() {
                    self.blocks[i].split_ffn_gpu = None;
                    return Some(format!(
                        "⚡ Dynamisk avlasting: flyttet Split-FFN i lag {} til CPU",
                        i
                    ));
                }
            }
            for i in (0..self.blocks.len()).rev() {
                if self.blocks[i].gpu_bytes() > 0 {
                    self.blocks[i].evict_from_gpu();
                    let st = self.get_hybrid_status();
                    return Some(format!(
                        "⚡ Dynamisk avlasting: flyttet Gemma 4 lag {} til CPU ({}/{} på GPU)",
                        i, st.gpu_layers, st.total_layers
                    ));
                }
            }
            if self.output.gpu_buf.is_some() || self.output_split_gpu.is_some() {
                self.output.evict_from_gpu();
                self.output_split_gpu = None;
                return Some("⚡ Dynamisk avlasting: flyttet output-lag til CPU".to_string());
            }
        } else if !cuda.is_vram_under_pressure()
            && snap.gpu_temp_c < 82
            && self
                .last_kv_evict
                .map(|t| t.elapsed() >= std::time::Duration::from_secs(30))
                .unwrap_or(true)
        {
            if self.output.gpu_buf.is_none() && self.output_split_gpu.is_none() && self.output.try_promote_to_gpu() {
                self.invalidate_graph();
                return Some(
                    "⚡ Dynamisk akselerasjon: forfremmet output-lag til GPU VRAM".to_string(),
                );
            }
            for i in 0..self.blocks.len() {
                if !self.blocks[i].is_fully_non_expert_on_gpu() && self.blocks[i].split_ffn_gpu.is_none() {
                    if self.blocks[i].try_promote_non_experts_to_gpu() {
                        self.invalidate_graph();
                        let st = self.get_hybrid_status();
                        return Some(format!(
                            "⚡ Dynamisk akselerasjon: forfremmet Gemma 4 lag {} til GPU ({}/{} på GPU)",
                            i, st.gpu_layers, st.total_layers
                        ));
                    }
                    break;
                }
            }
            if self.is_moe {
                for i in 0..self.blocks.len() {
                    if self.blocks[i].moe.is_some() && !self.blocks[i].experts_on_gpu() {
                        if self.blocks[i].try_promote_experts_to_gpu() {
                            self.invalidate_graph();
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

    #[cfg(test)]
    pub(crate) fn has_cached_graph(&self) -> bool {
        self.cached_graph.is_some()
    }

    /// Test-hjelper for å verifisere eksakt numerisk samsvar ved delt GPU+CPU-plassering
    /// (både delvis grenselag for Dense og delvis ekspert-prefiks + asynkron GPU+CPU-overlapp for MoE).
    #[cfg(test)]
    pub(crate) fn force_split_for_test(
        &mut self,
        full_gpu_layers: usize,
        partial_boundary_ffn_on_gpu: bool,
        partial_moe_gpu_experts: Option<(usize, usize)>,
        output_on_gpu: bool,
    ) {
        self.invalidate_graph();
        for blk in &mut self.blocks {
            blk.evict_from_gpu();
        }
        self.output.evict_from_gpu();
        self.output_split_gpu = None;
        if let Some(ref mut p) = self.per_layer_model_proj {
            p.evict_from_gpu();
        }

        for (i, blk) in self.blocks.iter_mut().enumerate() {
            if i < full_gpu_layers {
                let _ = blk.try_promote_non_experts_to_gpu();
                if blk.moe.is_some() {
                    let _ = blk.try_promote_experts_to_gpu();
                }
            } else if i == full_gpu_layers && partial_boundary_ffn_on_gpu {
                let _ = blk.ffn_gate.try_promote_to_gpu();
                let _ = blk.ffn_up.try_promote_to_gpu();
                let _ = blk.ffn_down.try_promote_to_gpu();
                if let Some(ref mut wq) = blk.attn_q {
                    let _ = wq.try_promote_to_gpu();
                }
            }
        }

        if let Some((moe_layer_idx, k_gpu_exps)) = partial_moe_gpu_experts {
            if let Some(blk) = self.blocks.get_mut(moe_layer_idx) {
                let _ = blk.try_promote_non_experts_to_gpu();
                let _ = blk.try_promote_k_experts_to_gpu(k_gpu_exps, self.n_embd);
            }
        }

        if output_on_gpu {
            let _ = self.output.try_promote_to_gpu();
            if let Some(ref mut p) = self.per_layer_model_proj {
                let _ = p.try_promote_to_gpu();
            }
        }
        if let Some(cuda) = crate::gpu::CudaEngine::global() {
            if output_on_gpu {
                self.output_norm_gpu = cuda.try_upload_f32(&self.output_norm);
                self.per_layer_proj_norm_gpu = self
                    .per_layer_proj_norm
                    .as_deref()
                    .and_then(|v| cuda.try_upload_f32(v));
                self.rope_freqs_full_gpu = self
                    .rope_freqs_full
                    .as_deref()
                    .and_then(|v| cuda.try_upload_f32(v));
            } else {
                self.output_norm_gpu = None;
                self.per_layer_proj_norm_gpu = None;
                self.rope_freqs_full_gpu = None;
            }
            for blk in &mut self.blocks {
                if blk.is_on_gpu() {
                    blk.try_upload_gpu_norms(&cuda);
                    blk.try_init_gpu_kv(&cuda);
                }
            }
        }
    }

    /// Test/benchmark-hjelper: plasserer ALL Attention + Output på GPU og deler FFN jevnt
    /// med `gpu_ffn_frac` (f.eks. 0.25 / 0.50 / 0.75) i Parallell Split-FFN på alle lag!
    #[cfg(test)]
    pub(crate) fn force_split_ffn_for_test(&mut self, gpu_ffn_frac: f32, output_on_gpu: bool) {
        self.invalidate_graph();
        for blk in &mut self.blocks {
            blk.evict_from_gpu();
        }
        self.output.evict_from_gpu();
        self.output_split_gpu = None;
        if let Some(ref mut p) = self.per_layer_model_proj {
            p.evict_from_gpu();
        }
        if let Some(cuda) = crate::gpu::CudaEngine::global() {
            self.output_norm_gpu = cuda.try_upload_f32(&self.output_norm);
            self.per_layer_proj_norm_gpu = self
                .per_layer_proj_norm
                .as_deref()
                .and_then(|v| cuda.try_upload_f32(v));
            self.rope_freqs_full_gpu = self
                .rope_freqs_full
                .as_deref()
                .and_then(|v| cuda.try_upload_f32(v));
            if output_on_gpu {
                let _ = self.output.try_promote_to_gpu();
            }
            if let Some(ref mut p) = self.per_layer_model_proj {
                let _ = p.try_promote_to_gpu();
            }
            for blk in &mut self.blocks {
                let _ = blk.try_promote_attn_only_to_gpu();
                let want = ((blk.ffn_gate.dims[0] as f32) * gpu_ffn_frac.clamp(0.0, 1.0)) as usize;
                let _ = blk.try_promote_split_ffn_to_gpu(want, self.n_embd);
            }
        }
    }

    /// Test/benchmark-hjelper: plasserer ALL MoE Attention+Router+Shared MLP+Output på GPU og
    /// `gpu_exps_per_layer` eksperter jevnt i hvert lag!
    #[cfg(test)]
    pub(crate) fn force_uniform_moe_for_test(&mut self, gpu_exps_per_layer: usize, output_on_gpu: bool) {
        self.invalidate_graph();
        for blk in &mut self.blocks {
            blk.evict_from_gpu();
        }
        self.output.evict_from_gpu();
        self.output_split_gpu = None;
        if let Some(cuda) = crate::gpu::CudaEngine::global() {
            self.output_norm_gpu = cuda.try_upload_f32(&self.output_norm);
            self.rope_freqs_full_gpu = self
                .rope_freqs_full
                .as_deref()
                .and_then(|v| cuda.try_upload_f32(v));
            if output_on_gpu {
                let _ = self.output.try_promote_to_gpu();
            }
            for blk in &mut self.blocks {
                let _ = blk.try_promote_non_experts_to_gpu();
                let _ = blk.try_promote_k_experts_to_gpu(gpu_exps_per_layer, self.n_embd);
            }
        }
    }

    pub fn clear_state(&mut self) {
        for blk in &mut self.blocks {
            blk.k_cache.clear();
            blk.v_cache.clear();
            if let Some(ref mut gkv) = blk.gpu_kv {
                gkv.clear();
            }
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
                if let Some(ref mut gkv) = blk.gpu_kv {
                    gkv.truncate(keep_tokens);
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
        match self.forward_core(tokens, start_pos, compute_logits, None, cancel_flag)? {
            Gemma4ForwardOut::Logits(v) => Ok(v),
            Gemma4ForwardOut::Empty => Ok(Vec::new()),
            Gemma4ForwardOut::FastToken(_) => Ok(Vec::new()),
        }
    }

    /// Hurtigspor for 1-token dekoding med GPU Logit Softcap + GPU Repeat Penalty + 8B/1KB Top-K sampling!
    pub fn forward_and_sample_1tok(
        &mut self,
        token: u32,
        start_pos: usize,
        sampler: &mut SelfMadeSampler,
        recent_tokens: &[u32],
        cancel_flag: Option<&AtomicBool>,
    ) -> Result<u32> {
        let tok_arr = [token];
        match self.forward_core(
            &tok_arr,
            start_pos,
            true,
            Some((sampler, recent_tokens)),
            cancel_flag,
        )? {
            Gemma4ForwardOut::FastToken(t) => Ok(t),
            Gemma4ForwardOut::Logits(mut v) => {
                Ok(sampler.sample_with_history_mut(&mut v, recent_tokens))
            }
            Gemma4ForwardOut::Empty => Ok(0),
        }
    }

    /// Hjelper for å kjøre ETT lag i `CudaDecodeSession` (Full Dense, Parallell Split-FFN, Full MoE, eller Hybrid MoE).
    #[allow(clippy::too_many_arguments)]
    fn dispatch_gpu_session_layer(
        blocks: &mut [Gemma4Block],
        cpu_scratch: &mut Gemma4CpuScratch,
        rope_freqs_full_gpu: Option<&CudaF32Buffer>,
        inp_per_layer: Option<&[Vec<f32>]>,
        use_gpu_ple: bool,
        n_embd: usize,
        n_embd_per_layer: usize,
        rms_eps: f32,
        sliding_window: usize,
        rope_freq_base_swa: f32,
        rope_freq_base_full: f32,
        il: usize,
        gpu_prefix: usize,
        start_pos: usize,
        session: &mut crate::gpu::CudaDecodeSession<'_>,
    ) -> bool {
        let is_swa = blocks[il].is_swa;
        let has_kv = blocks[il].has_kv;
        let kv_source = blocks[il].kv_source;
        let end_t = start_pos + 1;
        let start_t = if is_swa && sliding_window > 0 {
            end_t.saturating_sub(sliding_window)
        } else {
            0
        };
        let rope_base = if is_swa {
            rope_freq_base_swa
        } else {
            rope_freq_base_full
        };
        let rope_freqs = if is_swa { None } else { rope_freqs_full_gpu };
        let next_an_arc = if il + 1 < gpu_prefix {
            blocks[il + 1].gpu_norms.as_ref().map(|n| n.attn_norm.clone())
        } else {
            None
        };

        let is_moe_blk = blocks[il].moe.is_some();
        let is_split_ffn = blocks[il].is_dense_split_ffn_session_ready();

        // Del `blocks` trygt når `!has_kv` (kv_source < il) for samtidig borrow av `shared_kv` og `blk`
        let (blk, shared_kv): (&mut Gemma4Block, Option<&CudaKvCacheF16>) = if has_kv {
            (&mut blocks[il], None)
        } else {
            let (left_part, right_part) = blocks.split_at_mut(il);
            (&mut right_part[0], left_part[kv_source].gpu_kv.as_ref())
        };

        let norms = match blk.gpu_norms.as_ref() {
            Some(n) => n,
            None => return false,
        };

        if is_moe_blk {
            let Some(ref moe) = blk.moe else { return false };
            let exps = if moe.gpu_expert_count == 0 {
                Gemma4GpuMoeExps::None
            } else if let (Some(ref gu), Some(ref dn)) = (
                moe.gate_up_exps.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                moe.down_exps.gpu_buf.as_deref(),
            ) {
                Gemma4GpuMoeExps::Merged {
                    gate_up: gu,
                    down: dn,
                }
            } else if let (Some(ref g), Some(ref u), Some(ref dn)) = (
                moe.gate_exps.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                moe.up_exps.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                moe.down_exps.gpu_buf.as_deref(),
            ) {
                Gemma4GpuMoeExps::Separate {
                    gate: g,
                    up: u,
                    down: dn,
                }
            } else {
                Gemma4GpuMoeExps::None
            };

            let args = Gemma4GpuMoeLayerArgs {
                n_embd,
                n_heads: blk.n_heads,
                n_kv_heads: blk.n_kv_heads,
                head_dim: blk.head_dim,
                rope_dim: blk.rope_dim,
                rope_base,
                rms_eps,
                pos: start_pos,
                is_swa,
                has_kv,
                start_t,
                end_t,
                layer_output_scale: blk.layer_output_scale.unwrap_or(1.0),
                attn_norm: &norms.attn_norm,
                attn_qkv: blk.attn_qkv.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                attn_q: blk.attn_q.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                attn_k: if has_kv {
                    blk.attn_k.as_ref().and_then(|w| w.gpu_buf.as_deref())
                } else {
                    None
                },
                attn_v: if has_kv {
                    blk.attn_v.as_ref().and_then(|w| w.gpu_buf.as_deref())
                } else {
                    None
                },
                attn_q_norm: &norms.attn_q_norm,
                attn_k_norm: if has_kv { norms.attn_k_norm.as_deref() } else { None },
                rope_freqs,
                attn_output: blk.attn_output.gpu_buf.as_deref().unwrap(),
                attn_post_norm: &norms.attn_post_norm,
                ffn_norm: &norms.ffn_norm,
                ffn_gate: blk.ffn_gate.gpu_buf.as_deref().unwrap(),
                ffn_up: blk.ffn_up.gpu_buf.as_deref().unwrap(),
                ffn_down: blk.ffn_down.gpu_buf.as_deref().unwrap(),
                shared_ffn_inter: blk.ffn_gate.dims[0],
                ffn_post_norm: &norms.ffn_post_norm,
                gate_inp: moe.gate_inp.gpu_buf.as_deref().unwrap(),
                gate_inp_scale: norms.moe_gate_inp_scale.as_deref().unwrap(),
                pre_ffw_norm_2: norms.moe_pre_ffw_norm_2.as_deref().unwrap(),
                post_ffw_norm_1: norms.moe_post_ffw_norm_1.as_deref().unwrap(),
                post_ffw_norm_2: norms.moe_post_ffw_norm_2.as_deref().unwrap(),
                down_exps_scale: norms.moe_down_exps_scale.as_deref(),
                exps,
                n_expert: moe.n_expert,
                top_k: moe.n_expert_used.min(moe.n_expert),
                n_ff_exp: moe.n_ff_exp,
                gpu_expert_count: moe.gpu_expert_count,
                next_attn_norm: next_an_arc.as_deref(),
            };
            let own_kv = if has_kv { blk.gpu_kv.as_mut() } else { None };
            if moe.gpu_expert_count >= moe.n_expert {
                session.run_gemma4_moe_layer::<fn(&[f32], &[(usize, f32)], &mut [f32]) -> bool>(
                    &args,
                    own_kv,
                    shared_kv,
                    &mut [],
                    &mut [],
                    None,
                )
            } else {
                cpu_scratch.split_ffn_in.resize(n_embd, 0.0);
                cpu_scratch.split_cpu_out.resize(n_embd, 0.0);
                let n_ff_exp = moe.n_ff_exp;
                session.run_gemma4_moe_layer(
                    &args,
                    own_kv,
                    shared_kv,
                    &mut cpu_scratch.split_ffn_in[..n_embd],
                    &mut cpu_scratch.split_cpu_out[..n_embd],
                    Some(|moe_in: &[f32], cpu_sel: &[(usize, f32)], dst_out: &mut [f32]| {
                        MmapWeight::ffn_geglu_moe_experts_cpu_1tok(
                            moe.gate_up_exps.as_ref(),
                            moe.gate_exps.as_ref(),
                            moe.up_exps.as_ref(),
                            &moe.down_exps,
                            cpu_sel,
                            n_ff_exp,
                            n_embd,
                            moe_in,
                            dst_out,
                        )
                        .is_ok()
                    }),
                )
            }
        } else {
            let ple_arg = match (&blk.ple, &norms.ple_post_norm) {
                (Some(p), Some(pn)) => {
                    if use_gpu_ple {
                        Some(Gemma4GpuPleArg::GpuPrecomputed {
                            inp_gate: p.inp_gate.gpu_buf.as_deref().unwrap(),
                            proj: p.proj.gpu_buf.as_deref().unwrap(),
                            post_norm: pn.as_ref(),
                            layer_idx: il,
                            n_ple: n_embd_per_layer,
                        })
                    } else if let Some(all_p) = inp_per_layer {
                        Some(Gemma4GpuPleArg::HostSlice {
                            inp_gate: p.inp_gate.gpu_buf.as_deref().unwrap(),
                            proj: p.proj.gpu_buf.as_deref().unwrap(),
                            post_norm: pn.as_ref(),
                            ple_slice: &all_p[il][..],
                            n_ple: n_embd_per_layer,
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            };

            if is_split_ffn {
                let (gpu_ffn, cpu_start) = match blk.split_ffn_gpu.as_ref() {
                    Some(sf) => (
                        Some((
                            sf.gate_buf.as_ref(),
                            sf.up_buf.as_ref(),
                            sf.down_buf.as_ref(),
                            sf.gpu_inter,
                        )),
                        sf.gpu_inter,
                    ),
                    None => (None, 0usize),
                };
                let ffn_inter = blk.ffn_gate.dims[0];
                let args = Gemma4GpuSplitFfnArgs {
                    n_embd,
                    n_heads: blk.n_heads,
                    n_kv_heads: blk.n_kv_heads,
                    head_dim: blk.head_dim,
                    rope_dim: blk.rope_dim,
                    rope_base,
                    rms_eps,
                    pos: start_pos,
                    has_kv,
                    start_t,
                    end_t,
                    layer_output_scale: blk.layer_output_scale.unwrap_or(1.0),
                    attn_norm: &norms.attn_norm,
                    attn_qkv: blk.attn_qkv.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                    attn_q: blk.attn_q.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                    attn_k: if has_kv {
                        blk.attn_k.as_ref().and_then(|w| w.gpu_buf.as_deref())
                    } else {
                        None
                    },
                    attn_v: if has_kv {
                        blk.attn_v.as_ref().and_then(|w| w.gpu_buf.as_deref())
                    } else {
                        None
                    },
                    attn_q_norm: &norms.attn_q_norm,
                    attn_k_norm: if has_kv { norms.attn_k_norm.as_deref() } else { None },
                    rope_freqs,
                    attn_output: blk.attn_output.gpu_buf.as_deref().unwrap(),
                    attn_post_norm: &norms.attn_post_norm,
                    ffn_norm: &norms.ffn_norm,
                    gpu_ffn,
                    ffn_post_norm: &norms.ffn_post_norm,
                    ple: ple_arg,
                    next_attn_norm: next_an_arc.as_deref(),
                };
                cpu_scratch.split_ffn_in.resize(n_embd, 0.0);
                cpu_scratch.split_cpu_out.resize(n_embd, 0.0);
                let own_kv = if has_kv { blk.gpu_kv.as_mut() } else { None };
                let fg = &blk.ffn_gate;
                let fu = &blk.ffn_up;
                let fd = &blk.ffn_down;
                session.run_gemma4_dense_split_ffn_layer(
                    &args,
                    own_kv,
                    shared_kv,
                    &mut cpu_scratch.split_ffn_in[..n_embd],
                    &mut cpu_scratch.split_cpu_out[..n_embd],
                    |ffn_in, cpu_out| {
                        ffn_geglu_cpu_1tok_slice_into(
                            fg, fu, fd, ffn_in, n_embd, cpu_start, ffn_inter, cpu_out,
                        )
                        .is_ok()
                    },
                )
            } else {
                let args = Gemma4GpuLayerArgs {
                    n_embd,
                    n_heads: blk.n_heads,
                    n_kv_heads: blk.n_kv_heads,
                    head_dim: blk.head_dim,
                    rope_dim: blk.rope_dim,
                    rope_base,
                    rms_eps,
                    pos: start_pos,
                    is_swa,
                    has_kv,
                    start_t,
                    end_t,
                    layer_output_scale: blk.layer_output_scale.unwrap_or(1.0),
                    attn_norm: &norms.attn_norm,
                    attn_qkv: blk.attn_qkv.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                    attn_q: blk.attn_q.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                    attn_k: if has_kv {
                        blk.attn_k.as_ref().and_then(|w| w.gpu_buf.as_deref())
                    } else {
                        None
                    },
                    attn_v: if has_kv {
                        blk.attn_v.as_ref().and_then(|w| w.gpu_buf.as_deref())
                    } else {
                        None
                    },
                    attn_q_norm: &norms.attn_q_norm,
                    attn_k_norm: if has_kv { norms.attn_k_norm.as_deref() } else { None },
                    rope_freqs,
                    attn_output: blk.attn_output.gpu_buf.as_deref().unwrap(),
                    attn_post_norm: &norms.attn_post_norm,
                    ffn_norm: &norms.ffn_norm,
                    ffn_gate: blk.ffn_gate.gpu_buf.as_deref().unwrap(),
                    ffn_up: blk.ffn_up.gpu_buf.as_deref().unwrap(),
                    ffn_down: blk.ffn_down.gpu_buf.as_deref().unwrap(),
                    ffn_inter: blk.ffn_gate.dims[0],
                    ffn_post_norm: &norms.ffn_post_norm,
                    ple: ple_arg,
                    next_attn_norm: next_an_arc.as_deref(),
                };
                let own_kv = if has_kv { blk.gpu_kv.as_mut() } else { None };
                session.run_gemma4_dense_layer(&args, own_kv, shared_kv)
            }
        }
    }

    fn finish_output_head_from_host(
        &self,
        last_hidden: &[f32],
        mut fast_sample: Option<(&mut SelfMadeSampler, &[u32])>,
    ) -> Result<Gemma4ForwardOut> {
        let n_embd = self.n_embd;
        let rms_eps = self.rms_eps;
        let vocab_size = self.output.dims[0];

        // 1. Full GPU output-hode -> GPU softcap + 8B/1KB fast-sampling når mulig!
        if let (Some(ref on_gpu), Some(ref out_gpu)) = (&self.output_norm_gpu, &self.output.gpu_buf)
        {
            if let Some(cuda) = crate::gpu::CudaEngine::global() {
                if let Some(mut session) = cuda.begin_decode_session(last_hidden) {
                    if let Some((sampler, recent)) = fast_sample.as_mut() {
                        if let Some(fast) = session.finish_logits_fast_gpu(
                            on_gpu,
                            out_gpu,
                            n_embd,
                            vocab_size,
                            rms_eps,
                            self.final_logit_softcapping,
                            recent,
                            sampler.repeat_penalty,
                            sampler.temperature,
                        ) {
                            return Ok(Gemma4ForwardOut::FastToken(
                                sampler.sample_from_gpu_fast(fast),
                            ));
                        }
                        if let Some(mut logits) = session.finish_logits(
                            on_gpu,
                            out_gpu,
                            n_embd,
                            vocab_size,
                            rms_eps,
                            self.final_logit_softcapping,
                        ) {
                            return Ok(Gemma4ForwardOut::FastToken(
                                sampler.sample_with_history_mut(&mut logits, recent),
                            ));
                        }
                    } else if let Some(logits) = session.finish_logits(
                        on_gpu,
                        out_gpu,
                        n_embd,
                        vocab_size,
                        rms_eps,
                        self.final_logit_softcapping,
                    ) {
                        return Ok(Gemma4ForwardOut::Logits(logits));
                    }
                }
            }
        }

        // 2. Rad-delt overlappet GPU+CPU output-hode ved stram VRAM!
        let normed_last = rms_norm_rows(last_hidden, &self.output_norm, rms_eps);
        let mut logits = if let Some((ref out_gpu_buf, gpu_rows)) = self.output_split_gpu {
            if let Some(cuda) = crate::gpu::CudaEngine::global() {
                if let Some(job) =
                    cuda.begin_matmul_async(out_gpu_buf, &normed_last, 1, gpu_rows, n_embd)
                {
                    let mut out = vec![0.0f32; vocab_size];
                    self.output.matmul_rows_range_cpu_into(
                        &normed_last,
                        gpu_rows,
                        vocab_size,
                        n_embd,
                        &mut out[gpu_rows..vocab_size],
                    )?;
                    if job.finish_into(&mut out[..gpu_rows]) {
                        out
                    } else {
                        self.output.matmul_batched(&normed_last, 1, n_embd)?
                    }
                } else {
                    self.output.matmul_batched(&normed_last, 1, n_embd)?
                }
            } else {
                self.output.matmul_batched(&normed_last, 1, n_embd)?
            }
        } else {
            self.output.matmul_batched(&normed_last, 1, n_embd)?
        };

        if self.final_logit_softcapping > 0.0 {
            softcap_parallel_inplace(&mut logits, self.final_logit_softcapping);
        }

        if let Some((sampler, recent)) = fast_sample {
            Ok(Gemma4ForwardOut::FastToken(
                sampler.sample_with_history_mut(&mut logits, recent),
            ))
        } else {
            Ok(Gemma4ForwardOut::Logits(logits))
        }
    }

    fn forward_core(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_logits: bool,
        mut fast_sample: Option<(&mut SelfMadeSampler, &[u32])>,
        cancel_flag: Option<&AtomicBool>,
    ) -> Result<Gemma4ForwardOut> {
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

        let mut cur_seq_len = seq_len;
        let mut cur_start_pos = start_pos;
        let mut pruned_to_last = false;

        // Ved flertoken-prefill: synk evt. GPU-dekodede KV-tokens tilbake til CPU FP16-cache én gang
        if seq_len > 1 {
            for blk in &mut self.blocks {
                if blk.has_kv {
                    if let Some(ref gkv) = blk.gpu_kv {
                        let _ = gkv.download_tail_to_cpu_f16(&mut blk.k_cache, &mut blk.v_cache);
                    }
                }
            }
        }

        // Beregn GPU-sesjonsprefiks FØR PLE slik at E2B/E4B full-GPU kan kjøre 100 % GPU-resident PLE!
        let mut start_layer = 0usize;
        let mut gpu_session_prefix = 0usize;
        let mut pure_gpu_prefix = 0usize;
        let cuda_opt = if seq_len == 1 {
            crate::gpu::CudaEngine::global()
        } else {
            None
        };
        if let Some(ref cuda) = cuda_opt {
            while gpu_session_prefix < n_layers {
                let blk = &self.blocks[gpu_session_prefix];
                if !blk.is_any_gpu_session_ready(cuda, n_embd) {
                    break;
                }
                if !blk.has_kv && blk.kv_source >= gpu_session_prefix {
                    break;
                }
                gpu_session_prefix += 1;
            }
            while pure_gpu_prefix < gpu_session_prefix {
                let blk = &self.blocks[pure_gpu_prefix];
                if !blk.is_pure_gpu_graph_ready(cuda, n_embd) {
                    break;
                }
                pure_gpu_prefix += 1;
            }
        }

        let gpu_ple_possible = seq_len == 1
            && self.n_embd_per_layer > 0
            && gpu_session_prefix == n_layers
            && self
                .per_layer_model_proj
                .as_ref()
                .and_then(|w| w.gpu_buf.as_ref())
                .is_some()
            && self.per_layer_proj_norm_gpu.is_some()
            && n_layers * self.n_embd_per_layer * 4 <= 256 * 1024;

        // 2. Per-Layer Embeddings (PLE) for E2B / E4B:
        //    - Hvis alle lag kjøres på GPU: les kun 1 rad `tok_ple_row` (~40 KB) og beregn resten 100 % på GPU!
        //    - Ellers: beregn CPU `inp_per_layer` som før.
        let mut inp_per_layer: Option<Vec<Vec<f32>>> = None;
        if self.n_embd_per_layer > 0 {
            let n_ple = self.n_embd_per_layer;
            let ple_tok = self
                .per_layer_tok_embd
                .as_ref()
                .ok_or_else(|| anyhow!("Mangler per_layer_token_embd"))?;
            if gpu_ple_possible {
                self.cpu_scratch.tok_ple_row.resize(n_layers * n_ple, 0.0);
                ple_tok.get_row_f32(tokens[0] as usize, &mut self.cpu_scratch.tok_ple_row)?;
            } else {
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
                let proj_eps = rms_eps * (n_embd as f32);

                let proj_raw = ple_proj.matmul_batched(&x, seq_len, n_embd)?;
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
                            dst[d] = p_slice[d] * inv_rms * ple_norm[d] * inv_sqrt2
                                + t_slice[d] * tok_ple_scale;
                        }
                    }
                }
                inp_per_layer = Some(per_layer);
            }
        }

        // === HURTIGSPOR: GPU-RESIDENT DEKODING (CUDA GRAPHS + PARALLELL SPLIT-FFN + GPU/HYBRID MoE!) ===
        if seq_len == 1 {
            if let Some(cuda) = cuda_opt {
                let mut shared_sources_needed_by_cpu: Vec<usize> = Vec::new();
                for j in gpu_session_prefix..n_layers {
                    if !self.blocks[j].has_kv && self.blocks[j].kv_source < gpu_session_prefix {
                        let src = self.blocks[j].kv_source;
                        if !shared_sources_needed_by_cpu.contains(&src) {
                            shared_sources_needed_by_cpu.push(src);
                        }
                    }
                }

                // Synk og frigjør evt. ubrukte `gpu_kv` på lag >= gpu_session_prefix
                for blk in &mut self.blocks[gpu_session_prefix..] {
                    if blk.has_kv {
                        if let Some(ref gkv) = blk.gpu_kv {
                            let _ = gkv.download_tail_to_cpu_f16(&mut blk.k_cache, &mut blk.v_cache);
                        }
                        blk.gpu_kv = None;
                    }
                }

                if gpu_session_prefix > 0 {
                    // ATOMISK forhåndssjekk + kapasitetsvekst for ALLE GPU-lag 0..gpu_session_prefix!
                    let mut kv_sync_ok = false;
                    while gpu_session_prefix > 0 {
                        let mut all_ready = true;
                        for il in 0..gpu_session_prefix {
                            let blk = &mut self.blocks[il];
                            if !blk.has_kv {
                                continue;
                            }
                            let ok_blk = if let Some(ref mut gkv) = blk.gpu_kv {
                                let synced = if gkv.len_tokens != start_pos {
                                    let cpu_toks =
                                        blk.k_cache.len() / (blk.n_kv_heads * blk.head_dim);
                                    cpu_toks == start_pos
                                        && gkv.sync_from_cpu_f16(&blk.k_cache, &blk.v_cache)
                                } else {
                                    true
                                };
                                synced && gkv.ensure_capacity(start_pos + 1)
                            } else {
                                false
                            };
                            if !ok_blk {
                                all_ready = false;
                                break;
                            }
                        }
                        if all_ready {
                            kv_sync_ok = true;
                            break;
                        }
                        // Frigjør øverste GPU-lag tapsløst til CPU og forhindre re-promotering i 30s!
                        self.last_kv_evict = Some(std::time::Instant::now());
                        self.invalidate_graph();
                        let evict_idx = gpu_session_prefix - 1;
                        self.blocks[evict_idx].evict_from_gpu();
                        gpu_session_prefix -= 1;
                        pure_gpu_prefix = pure_gpu_prefix.min(gpu_session_prefix);

                        shared_sources_needed_by_cpu.clear();
                        for j in gpu_session_prefix..n_layers {
                            if !self.blocks[j].has_kv && self.blocks[j].kv_source < gpu_session_prefix
                            {
                                let src = self.blocks[j].kv_source;
                                if !shared_sources_needed_by_cpu.contains(&src) {
                                    shared_sources_needed_by_cpu.push(src);
                                }
                            }
                        }
                    }

                    if !kv_sync_ok {
                        self.last_kv_evict = Some(std::time::Instant::now());
                        self.invalidate_graph();
                        for blk in &mut self.blocks {
                            if blk.has_kv {
                                if let Some(ref gkv) = blk.gpu_kv {
                                    let _ =
                                        gkv.download_tail_to_cpu_f16(&mut blk.k_cache, &mut blk.v_cache);
                                }
                                blk.gpu_kv = None;
                            }
                        }
                    }

                    // Hvis vi evakuerte lag mens gpu_ple_possible var satt, bygg CPU PLE-vektor trygt nå!
                    let use_gpu_ple = gpu_ple_possible && gpu_session_prefix == n_layers;
                    if self.n_embd_per_layer > 0 && !use_gpu_ple && inp_per_layer.is_none() {
                        let n_ple = self.n_embd_per_layer;
                        let ple_proj = self.per_layer_model_proj.as_ref().unwrap();
                        let ple_norm = self.per_layer_proj_norm.as_ref().unwrap();
                        let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
                        let tok_ple_scale = (n_ple as f32).sqrt() * inv_sqrt2;
                        let proj_eps = rms_eps * (n_embd as f32);
                        let proj_raw = ple_proj.matmul_batched(&x, 1, n_embd)?;
                        let mut per_layer: Vec<Vec<f32>> =
                            (0..n_layers).map(|_| vec![0.0f32; n_ple]).collect();
                        for il in 0..n_layers {
                            let p_slice = &proj_raw[il * n_ple..(il + 1) * n_ple];
                            let t_slice = &self.cpu_scratch.tok_ple_row[il * n_ple..(il + 1) * n_ple];
                            let ss = unsafe { vec_dot_f32_avx2(p_slice, p_slice) };
                            let inv_rms = 1.0f32 / ((ss / (n_ple as f32)) + proj_eps).sqrt();
                            for d in 0..n_ple {
                                per_layer[il][d] = p_slice[d] * inv_rms * ple_norm[d] * inv_sqrt2
                                    + t_slice[d] * tok_ple_scale;
                            }
                        }
                        inp_per_layer = Some(per_layer);
                    }

                    // ------------------------------------------------------------------------
                    // PATH 1: CUDA GRAPH CAPTURE & 1-CALL REPLAY (Full-GPU Dense / Full-GPU MoE / GPU Prefix!)
                    // ------------------------------------------------------------------------
                    let graph_eligible = kv_sync_ok
                        && gpu_session_prefix > 0
                        && pure_gpu_prefix == gpu_session_prefix
                        && cuda.supports_cuda_graphs()
                        && (self.n_embd_per_layer == 0 || use_gpu_ple);

                    if graph_eligible {
                        if let Some(flag) = cancel_flag {
                            if flag.load(Ordering::Relaxed) {
                                bail!("Avbrutt av bruker");
                            }
                        }
                        let vocab_size = self.output.dims[0];
                        let include_output = gpu_session_prefix == n_layers
                            && compute_logits
                            && self.output_norm_gpu.is_some()
                            && self.output.gpu_buf.is_some();

                        let kv_ptrs: Vec<(u64, u64)> = self.blocks[..gpu_session_prefix]
                            .iter()
                            .filter(|b| b.has_kv)
                            .filter_map(|b| b.gpu_kv.as_ref().map(|kv| (kv.d_k, kv.d_v)))
                            .collect();
                        let ws_gen = cuda.workspace_generation();

                        let cache_hit = self.cached_graph.as_ref().map_or(false, |cg| {
                            cg.ws_gen == ws_gen
                                && cg.gpu_prefix == gpu_session_prefix
                                && cg.include_output == include_output
                                && cg.use_gpu_ple == use_gpu_ple
                                && cg.kv_ptrs == kv_ptrs
                        });

                        if !cache_hit {
                            // Fang en ny CUDA Graph for alle 0..gpu_session_prefix (+ valgfri output-head)!
                            self.cached_graph = None;
                            let min_x_bytes = if use_gpu_ple {
                                n_layers * self.n_embd_per_layer * 4
                            } else {
                                0
                            };
                            let min_out_bytes = if include_output {
                                (vocab_size * 4).max(n_embd * 4)
                            } else {
                                n_embd * 4
                            };
                            let max_inter: usize = self.blocks[..gpu_session_prefix]
                                .iter()
                                .map(|b| {
                                    let fi = b.ffn_gate.dims[0];
                                    let ne = b.moe.as_ref().map(|m| m.n_expert).unwrap_or(0);
                                    fi.max(ne)
                                })
                                .max()
                                .unwrap_or(0)
                                .max(if use_gpu_ple {
                                    n_layers * self.n_embd_per_layer
                                } else {
                                    0
                                });
                            let min_inter_bytes = max_inter * 4;

                            if let Some(mut cap_session) = cuda.begin_graph_capture_session(
                                min_x_bytes,
                                min_out_bytes,
                                min_inter_bytes,
                            ) {
                                let mut cap_ok = true;
                                if use_gpu_ple {
                                    let ple_args = Gemma4GpuPleSetupArgs {
                                        per_layer_model_proj: self
                                            .per_layer_model_proj
                                            .as_ref()
                                            .and_then(|w| w.gpu_buf.as_deref())
                                            .unwrap(),
                                        per_layer_proj_norm: self
                                            .per_layer_proj_norm_gpu
                                            .as_deref()
                                            .unwrap(),
                                        n_embd,
                                        n_layers,
                                        n_ple: self.n_embd_per_layer,
                                        rms_eps,
                                    };
                                    cap_ok = cap_session.prepare_gemma4_ple_gpu(&ple_args, None);
                                }
                                if cap_ok {
                                    for il in 0..gpu_session_prefix {
                                        if !Self::dispatch_gpu_session_layer(
                                            &mut self.blocks,
                                            &mut self.cpu_scratch,
                                            self.rope_freqs_full_gpu.as_deref(),
                                            None,
                                            use_gpu_ple,
                                            n_embd,
                                            self.n_embd_per_layer,
                                            rms_eps,
                                            self.sliding_window,
                                            self.rope_freq_base_swa,
                                            self.rope_freq_base_full,
                                            il,
                                            gpu_session_prefix,
                                            start_pos,
                                            &mut cap_session,
                                        ) {
                                            cap_ok = false;
                                            break;
                                        }
                                    }
                                }
                                if cap_ok && include_output {
                                    cap_ok = cap_session.launch_output_head_raw(
                                        self.output_norm_gpu.as_deref().unwrap(),
                                        self.output.gpu_buf.as_deref().unwrap(),
                                        n_embd,
                                        vocab_size,
                                        rms_eps,
                                    );
                                }
                                if cap_ok {
                                    if let Some(exec) = cap_session.end_graph_capture(&cuda) {
                                        self.cached_graph = Some(CachedGemma4Graph {
                                            exec,
                                            ws_gen: cuda.workspace_generation(),
                                            gpu_prefix: gpu_session_prefix,
                                            include_output,
                                            use_gpu_ple,
                                            kv_ptrs,
                                        });
                                    }
                                }
                            }
                        }

                        // Spill av innfanget CUDA Graph i ÉTT driver-kall!
                        if let Some(ref cg) = self.cached_graph {
                            let end_t = start_pos + 1;
                            let start_t_swa = if self.sliding_window > 0 {
                                end_t.saturating_sub(self.sliding_window)
                            } else {
                                0
                            };
                            let meta = [start_pos as i32, start_t_swa as i32, 0i32, end_t as i32];
                            let tok_ple_opt = if use_gpu_ple {
                                Some(&self.cpu_scratch.tok_ple_row[..n_layers * self.n_embd_per_layer])
                            } else {
                                None
                            };

                            if include_output {
                                if let Some((sampler, recent)) = fast_sample.as_mut() {
                                    if let Some(fast) = cuda.replay_graph_for_fast_logits(
                                        &cg.exec,
                                        &x,
                                        meta,
                                        tok_ple_opt,
                                        vocab_size,
                                        self.final_logit_softcapping,
                                        recent,
                                        sampler.repeat_penalty,
                                        sampler.temperature,
                                    ) {
                                        for blk in &mut self.blocks[..gpu_session_prefix] {
                                            if blk.has_kv {
                                                if let Some(ref mut gkv) = blk.gpu_kv {
                                                    if end_t > gkv.len_tokens {
                                                        gkv.len_tokens = end_t;
                                                    }
                                                }
                                            }
                                        }
                                        return Ok(Gemma4ForwardOut::FastToken(
                                            sampler.sample_from_gpu_fast(fast),
                                        ));
                                    }
                                } else if let Some(logits) = cuda.replay_graph_for_logits(
                                    &cg.exec,
                                    &x,
                                    meta,
                                    tok_ple_opt,
                                    vocab_size,
                                    self.final_logit_softcapping,
                                ) {
                                    for blk in &mut self.blocks[..gpu_session_prefix] {
                                        if blk.has_kv {
                                            if let Some(ref mut gkv) = blk.gpu_kv {
                                                if end_t > gkv.len_tokens {
                                                    gkv.len_tokens = end_t;
                                                }
                                            }
                                        }
                                    }
                                    return Ok(Gemma4ForwardOut::Logits(logits));
                                }
                            } else {
                                let need_x_back =
                                    gpu_session_prefix < n_layers || compute_logits;
                                let mut x_out_buf = if need_x_back {
                                    vec![0.0f32; n_embd]
                                } else {
                                    Vec::new()
                                };
                                let ok = cuda.replay_graph_for_state_x(
                                    &cg.exec,
                                    &x,
                                    meta,
                                    tok_ple_opt,
                                    if need_x_back {
                                        Some(&mut x_out_buf[..])
                                    } else {
                                        None
                                    },
                                );
                                if ok {
                                    if need_x_back {
                                        x.copy_from_slice(&x_out_buf);
                                    }
                                    for blk in &mut self.blocks[..gpu_session_prefix] {
                                        if blk.has_kv {
                                            if let Some(ref mut gkv) = blk.gpu_kv {
                                                if end_t > gkv.len_tokens {
                                                    gkv.len_tokens = end_t;
                                                }
                                            }
                                        }
                                    }
                                    start_layer = gpu_session_prefix;
                                    if start_layer == n_layers {
                                        if !compute_logits {
                                            return Ok(Gemma4ForwardOut::Empty);
                                        }
                                        return self.finish_output_head_from_host(&x, fast_sample);
                                    }
                                    for &src_idx in &shared_sources_needed_by_cpu {
                                        if src_idx < start_layer {
                                            let blk = &mut self.blocks[src_idx];
                                            if let Some(ref gkv) = blk.gpu_kv {
                                                let _ = gkv.download_tail_to_cpu_f16(
                                                    &mut blk.k_cache,
                                                    &mut blk.v_cache,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // ------------------------------------------------------------------------
                    // PATH 2: UNIFIED CUDA DECODE SESSION
                    // (Parallell Split-FFN Dense, Event-Overlappet Hybrid MoE, eller fallback uten Graph!)
                    // ------------------------------------------------------------------------
                    if kv_sync_ok && gpu_session_prefix > 0 && start_layer == 0 {
                        if let Some(mut session) = cuda.begin_decode_session(&x) {
                            let mut all_gpu_ok = true;
                            if use_gpu_ple {
                                let ple_args = Gemma4GpuPleSetupArgs {
                                    per_layer_model_proj: self
                                        .per_layer_model_proj
                                        .as_ref()
                                        .and_then(|w| w.gpu_buf.as_deref())
                                        .unwrap(),
                                    per_layer_proj_norm: self
                                        .per_layer_proj_norm_gpu
                                        .as_deref()
                                        .unwrap(),
                                    n_embd,
                                    n_layers,
                                    n_ple: self.n_embd_per_layer,
                                    rms_eps,
                                };
                                let tok_ple_slice =
                                    &self.cpu_scratch.tok_ple_row[..n_layers * self.n_embd_per_layer];
                                if !session.prepare_gemma4_ple_gpu(&ple_args, Some(tok_ple_slice)) {
                                    all_gpu_ok = false;
                                }
                            }

                            if all_gpu_ok {
                                for il in 0..gpu_session_prefix {
                                    if let Some(flag) = cancel_flag {
                                        if flag.load(Ordering::Relaxed) {
                                            bail!("Avbrutt av bruker");
                                        }
                                    }
                                    if !Self::dispatch_gpu_session_layer(
                                        &mut self.blocks,
                                        &mut self.cpu_scratch,
                                        self.rope_freqs_full_gpu.as_deref(),
                                        inp_per_layer.as_deref(),
                                        use_gpu_ple,
                                        n_embd,
                                        self.n_embd_per_layer,
                                        rms_eps,
                                        self.sliding_window,
                                        self.rope_freq_base_swa,
                                        self.rope_freq_base_full,
                                        il,
                                        gpu_session_prefix,
                                        start_pos,
                                        &mut session,
                                    ) {
                                        all_gpu_ok = false;
                                        break;
                                    }
                                    start_layer = il + 1;
                                }
                            }

                            if all_gpu_ok && start_layer == n_layers {
                                drop(inp_per_layer);
                                if !compute_logits {
                                    return Ok(Gemma4ForwardOut::Empty);
                                }
                                if let (Some(ref on_gpu), Some(ref out_gpu)) =
                                    (&self.output_norm_gpu, &self.output.gpu_buf)
                                {
                                    let vocab_size = self.output.dims[0];
                                    if let Some((sampler, recent)) = fast_sample.as_mut() {
                                        if let Some(fast) = session.finish_logits_fast_gpu(
                                            on_gpu,
                                            out_gpu,
                                            n_embd,
                                            vocab_size,
                                            rms_eps,
                                            self.final_logit_softcapping,
                                            recent,
                                            sampler.repeat_penalty,
                                            sampler.temperature,
                                        ) {
                                            return Ok(Gemma4ForwardOut::FastToken(
                                                sampler.sample_from_gpu_fast(fast),
                                            ));
                                        }
                                    } else if let Some(logits) = session.finish_logits(
                                        on_gpu,
                                        out_gpu,
                                        n_embd,
                                        vocab_size,
                                        rms_eps,
                                        self.final_logit_softcapping,
                                    ) {
                                        return Ok(Gemma4ForwardOut::Logits(logits));
                                    }
                                }
                                let _ = session.download_state_x(&mut x);
                                drop(session);
                                return self.finish_output_head_from_host(&x, fast_sample);
                            } else if start_layer > 0 {
                                // Hybrid-overgang fra GPU-prefiks til gjenværende CPU-lag: kun ÉN 15 KB DtoH!
                                if !session.download_state_x(&mut x) {
                                    start_layer = 0;
                                }
                                drop(session);
                                for &src_idx in &shared_sources_needed_by_cpu {
                                    if src_idx < start_layer {
                                        let blk = &mut self.blocks[src_idx];
                                        if let Some(ref gkv) = blk.gpu_kv {
                                            let _ = gkv.download_tail_to_cpu_f16(
                                                &mut blk.k_cache,
                                                &mut blk.v_cache,
                                            );
                                        }
                                    }
                                }
                                if !all_gpu_ok {
                                    for blk in &mut self.blocks[start_layer..] {
                                        if blk.has_kv {
                                            if let Some(ref gkv) = blk.gpu_kv {
                                                let _ = gkv.download_tail_to_cpu_f16(
                                                    &mut blk.k_cache,
                                                    &mut blk.v_cache,
                                                );
                                            }
                                        }
                                    }
                                }
                            } else if !all_gpu_ok {
                                drop(session);
                                for blk in &mut self.blocks {
                                    if blk.has_kv {
                                        if let Some(ref gkv) = blk.gpu_kv {
                                            let _ = gkv.download_tail_to_cpu_f16(
                                                &mut blk.k_cache,
                                                &mut blk.v_cache,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Transformator-lag start_layer..n_layers
        for il in start_layer..n_layers {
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
                    return Ok(Gemma4ForwardOut::Empty);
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

            self.cpu_scratch.normed.resize(cur_seq_len * n_embd, 0.0);
            rms_norm_rows_into(
                &x,
                &self.blocks[il].attn_norm,
                rms_eps,
                &mut self.cpu_scratch.normed[..cur_seq_len * n_embd],
            );
            let normed = &self.cpu_scratch.normed[..cur_seq_len * n_embd];

            // Q, K, V projeksjoner
            let (mut q, k_opt, v_opt) = if let Some(ref wqkv) = self.blocks[il].attn_qkv {
                let qkv = wqkv.matmul_batched(normed, cur_seq_len, n_embd)?;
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
                            normed,
                            cur_seq_len,
                            n_embd,
                        )?;
                        (q_b, Some(k_b), Some(v_b))
                    } else {
                        // Alternative attention (V = K på full-attention lag i Gemma 4 26B/31B)
                        let (q_b, k_b) = MmapWeight::matmul_pair_same_input(
                            wq,
                            wk,
                            normed,
                            cur_seq_len,
                            n_embd,
                        )?;
                        let v_b = k_b.clone();
                        (q_b, Some(k_b), Some(v_b))
                    }
                } else {
                    let q_b = wq.matmul_batched(normed, cur_seq_len, n_embd)?;
                    (q_b, None, None)
                }
            };

            // Q RMSNorm + AVX2 Forhåndsberegnet NEOX RoPE (0 `powf` / 0 `sin_cos` per hode/lag!)
            rms_norm_inplace(&mut q, &self.blocks[il].attn_q_norm, rms_eps);
            for s in 0..cur_seq_len {
                let pos = cur_start_pos + s;
                let (cos_tab, sin_tab) = if is_swa {
                    self.cpu_scratch.ensure_rope_swa(pos, &self.rope_inv_freq_swa);
                    (&self.cpu_scratch.rope_cos_swa[..], &self.cpu_scratch.rope_sin_swa[..])
                } else {
                    self.cpu_scratch.ensure_rope_full(pos, &self.rope_inv_freq_full);
                    (&self.cpu_scratch.rope_cos_full[..], &self.cpu_scratch.rope_sin_full[..])
                };
                for h in 0..n_heads {
                    let base = (s * n_heads + h) * head_dim;
                    unsafe {
                        apply_rope_neox_cached_avx2(
                            &mut q[base..base + head_dim],
                            cos_tab,
                            sin_tab,
                        );
                    }
                }
            }

            // K RMSNorm + Unweighted V RMSNorm + K RoPE + FP16 KV-cache oppdatering (lat vekst: 0 OOM!)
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
                    let (cos_tab, sin_tab) = if is_swa {
                        self.cpu_scratch.ensure_rope_swa(pos, &self.rope_inv_freq_swa);
                        (&self.cpu_scratch.rope_cos_swa[..], &self.cpu_scratch.rope_sin_swa[..])
                    } else {
                        self.cpu_scratch.ensure_rope_full(pos, &self.rope_inv_freq_full);
                        (&self.cpu_scratch.rope_cos_full[..], &self.cpu_scratch.rope_sin_full[..])
                    };
                    for kh in 0..n_kv_heads {
                        let base = (s * n_kv_heads + kh) * head_dim;
                        unsafe {
                            apply_rope_neox_cached_avx2(
                                &mut k[base..base + head_dim],
                                cos_tab,
                                sin_tab,
                            );
                        }
                    }
                }

                // Konverter til FP16 med maskinvare F16C og legg til i FP16 KV-cache (lat reservasjon!)
                let elems = k.len();
                self.cpu_scratch.k_f16_tmp.resize(elems, 0);
                self.cpu_scratch.v_f16_tmp.resize(elems, 0);
                unsafe {
                    f32_to_f16_slice_avx2(&k, &mut self.cpu_scratch.k_f16_tmp[..elems]);
                    f32_to_f16_slice_avx2(&v, &mut self.cpu_scratch.v_f16_tmp[..elems]);
                }
                let blk = &mut self.blocks[il];
                if blk.k_cache.capacity() == 0 {
                    // Lat 256-tokens reservasjon (halvert pga FP16 -> ~256 KB i stedet for 16 MB per lag!)
                    let cap = (cur_seq_len.max(256)) * n_kv_heads * head_dim;
                    blk.k_cache.reserve(cap);
                    blk.v_cache.reserve(cap);
                }
                blk.k_cache.extend_from_slice(&self.cpu_scratch.k_f16_tmp[..elems]);
                blk.v_cache.extend_from_slice(&self.cpu_scratch.v_f16_tmp[..elems]);
            }

            // GQA-Gruppert FP16 F16C Self-Attention (leser k_t og v_t ÉN gang for alle gqa_ratio Q-hoder -> 4x-16x raskere!)
            // Merk: Gemma 4 bruker f_attention_scale = 1.0 (ingen 1/sqrt(head_dim)!)
            let src_blk = &self.blocks[kv_source];
            let k_cache_ref = &src_blk.k_cache;
            let v_cache_ref = &src_blk.v_cache;
            let kv_stride = n_kv_heads * head_dim;
            let total_seq = k_cache_ref.len() / kv_stride;
            let gqa_ratio = (n_heads / n_kv_heads).max(1);
            let sliding_win = self.sliding_window;

            let attn_elems = cur_seq_len * n_heads * head_dim;
            self.cpu_scratch.attn_out.resize(attn_elems, 0.0);
            self.cpu_scratch.attn_out[..attn_elems].fill(0.0);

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
                let out_s = &mut self.cpu_scratch.attn_out
                    [s * n_heads * head_dim..(s + 1) * n_heads * head_dim];

                let group_stride = gqa_ratio * head_dim;
                let compute_kv_group = |kh: usize, out_group: &mut [f32]| {
                    let h_base = kh * gqa_ratio;
                    let mut g = 0usize;
                    // 4-veis GQA-gruppering (f.eks. Gemma 4 Full-attention gqa_ratio=8 -> 2x4!)
                    while g + 4 <= gqa_ratio {
                        let q0 = &q_s[(h_base + g) * head_dim..(h_base + g + 1) * head_dim];
                        let q1 = &q_s[(h_base + g + 1) * head_dim..(h_base + g + 2) * head_dim];
                        let q2 = &q_s[(h_base + g + 2) * head_dim..(h_base + g + 3) * head_dim];
                        let q3 = &q_s[(h_base + g + 3) * head_dim..(h_base + g + 4) * head_dim];
                        let mut s_stack = [0.0f32; 4 * 512];
                        let mut s_heap;
                        let scores: &mut [f32] = if win_len <= 512 {
                            &mut s_stack[..4 * win_len]
                        } else {
                            s_heap = vec![0.0f32; 4 * win_len];
                            &mut s_heap[..]
                        };
                        let mut m0 = f32::NEG_INFINITY;
                        let mut m1 = f32::NEG_INFINITY;
                        let mut m2 = f32::NEG_INFINITY;
                        let mut m3 = f32::NEG_INFINITY;
                        for (idx, t) in (start_t..end_t).enumerate() {
                            let k_off = (t * n_kv_heads + kh) * head_dim;
                            let k_t = &k_cache_ref[k_off..k_off + head_dim];
                            let (d0, d1, d2, d3) =
                                unsafe { gqa_dot_f32_f16_x4_avx2(q0, q1, q2, q3, k_t) };
                            scores[idx * 4] = d0;
                            scores[idx * 4 + 1] = d1;
                            scores[idx * 4 + 2] = d2;
                            scores[idx * 4 + 3] = d3;
                            if d0 > m0 { m0 = d0; }
                            if d1 > m1 { m1 = d1; }
                            if d2 > m2 { m2 = d2; }
                            if d3 > m3 { m3 = d3; }
                        }
                        let (mut sum0, mut sum1, mut sum2, mut sum3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        for idx in 0..win_len {
                            let e0 = (scores[idx * 4] - m0).exp();
                            let e1 = (scores[idx * 4 + 1] - m1).exp();
                            let e2 = (scores[idx * 4 + 2] - m2).exp();
                            let e3 = (scores[idx * 4 + 3] - m3).exp();
                            scores[idx * 4] = e0;
                            scores[idx * 4 + 1] = e1;
                            scores[idx * 4 + 2] = e2;
                            scores[idx * 4 + 3] = e3;
                            sum0 += e0;
                            sum1 += e1;
                            sum2 += e2;
                            sum3 += e3;
                        }
                        let (i0, i1, i2, i3) = (
                            1.0f32 / sum0.max(1e-12),
                            1.0f32 / sum1.max(1e-12),
                            1.0f32 / sum2.max(1e-12),
                            1.0f32 / sum3.max(1e-12),
                        );
                        let (o01, o23) = out_group[g * head_dim..(g + 4) * head_dim]
                            .split_at_mut(2 * head_dim);
                        let (o0, o1) = o01.split_at_mut(head_dim);
                        let (o2, o3) = o23.split_at_mut(head_dim);
                        for (idx, t) in (start_t..end_t).enumerate() {
                            let v_off = (t * n_kv_heads + kh) * head_dim;
                            let v_t = &v_cache_ref[v_off..v_off + head_dim];
                            unsafe {
                                gqa_axpy_f32_f16_x4_avx2(
                                    o0,
                                    o1,
                                    o2,
                                    o3,
                                    scores[idx * 4] * i0,
                                    scores[idx * 4 + 1] * i1,
                                    scores[idx * 4 + 2] * i2,
                                    scores[idx * 4 + 3] * i3,
                                    v_t,
                                );
                            }
                        }
                        g += 4;
                    }
                    // 2-veis GQA-gruppering (Gemma 4 SWA gqa_ratio=2!)
                    while g + 2 <= gqa_ratio {
                        let q0 = &q_s[(h_base + g) * head_dim..(h_base + g + 1) * head_dim];
                        let q1 = &q_s[(h_base + g + 1) * head_dim..(h_base + g + 2) * head_dim];
                        let mut s_stack = [0.0f32; 2 * 1024];
                        let mut s_heap;
                        let scores: &mut [f32] = if win_len <= 1024 {
                            &mut s_stack[..2 * win_len]
                        } else {
                            s_heap = vec![0.0f32; 2 * win_len];
                            &mut s_heap[..]
                        };
                        let (mut m0, mut m1) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                        for (idx, t) in (start_t..end_t).enumerate() {
                            let k_off = (t * n_kv_heads + kh) * head_dim;
                            let k_t = &k_cache_ref[k_off..k_off + head_dim];
                            let (d0, d1) = unsafe { gqa_dot_f32_f16_x2_avx2(q0, q1, k_t) };
                            scores[idx * 2] = d0;
                            scores[idx * 2 + 1] = d1;
                            if d0 > m0 { m0 = d0; }
                            if d1 > m1 { m1 = d1; }
                        }
                        let (mut sum0, mut sum1) = (0.0f32, 0.0f32);
                        for idx in 0..win_len {
                            let e0 = (scores[idx * 2] - m0).exp();
                            let e1 = (scores[idx * 2 + 1] - m1).exp();
                            scores[idx * 2] = e0;
                            scores[idx * 2 + 1] = e1;
                            sum0 += e0;
                            sum1 += e1;
                        }
                        let (i0, i1) = (1.0f32 / sum0.max(1e-12), 1.0f32 / sum1.max(1e-12));
                        let (o0, o1) =
                            out_group[g * head_dim..(g + 2) * head_dim].split_at_mut(head_dim);
                        for (idx, t) in (start_t..end_t).enumerate() {
                            let v_off = (t * n_kv_heads + kh) * head_dim;
                            let v_t = &v_cache_ref[v_off..v_off + head_dim];
                            unsafe {
                                gqa_axpy_f32_f16_x2_avx2(
                                    o0,
                                    o1,
                                    scores[idx * 2] * i0,
                                    scores[idx * 2 + 1] * i1,
                                    v_t,
                                );
                            }
                        }
                        g += 2;
                    }
                    // Resterende enkelt-hode
                    while g < gqa_ratio {
                        let q_h = &q_s[(h_base + g) * head_dim..(h_base + g + 1) * head_dim];
                        let mut s_stack = [0.0f32; 2048];
                        let mut s_heap;
                        let scores: &mut [f32] = if win_len <= 2048 {
                            &mut s_stack[..win_len]
                        } else {
                            s_heap = vec![0.0f32; win_len];
                            &mut s_heap[..]
                        };
                        let mut max_score = f32::NEG_INFINITY;
                        for (idx, t) in (start_t..end_t).enumerate() {
                            let k_off = (t * n_kv_heads + kh) * head_dim;
                            let k_t = &k_cache_ref[k_off..k_off + head_dim];
                            let sc = unsafe { vec_dot_f32_f16_avx2(q_h, k_t) };
                            scores[idx] = sc;
                            if sc > max_score { max_score = sc; }
                        }
                        let mut sum_exp = 0.0f32;
                        for sc in scores.iter_mut() {
                            *sc = (*sc - max_score).exp();
                            sum_exp += *sc;
                        }
                        let inv_sum = 1.0f32 / sum_exp.max(1e-12);
                        let out_h = &mut out_group[g * head_dim..(g + 1) * head_dim];
                        for (idx, t) in (start_t..end_t).enumerate() {
                            let v_off = (t * n_kv_heads + kh) * head_dim;
                            let v_t = &v_cache_ref[v_off..v_off + head_dim];
                            unsafe {
                                vec_axpy_f32_f16_avx2(out_h, scores[idx] * inv_sum, v_t);
                            }
                        }
                        g += 1;
                    }
                };

                if n_heads * win_len < 1536 || n_kv_heads < 2 {
                    for (kh, out_group) in out_s.chunks_mut(group_stride).enumerate() {
                        compute_kv_group(kh, out_group);
                    }
                } else {
                    out_s
                        .par_chunks_mut(group_stride)
                        .enumerate()
                        .for_each(|(kh, out_group)| compute_kv_group(kh, out_group));
                }
            }

            let proj_elems = cur_seq_len * n_embd;
            self.cpu_scratch.proj.resize(proj_elems, 0.0);
            self.blocks[il].attn_output.matmul_batched_into(
                &self.cpu_scratch.attn_out[..attn_elems],
                cur_seq_len,
                n_heads * head_dim,
                &mut self.cpu_scratch.proj[..proj_elems],
            )?;
            rms_norm_inplace(
                &mut self.cpu_scratch.proj[..proj_elems],
                &self.blocks[il].attn_post_norm,
                rms_eps,
            );
            // attn_res = x + proj
            unsafe {
                vec_add_f32_avx2(&mut x, &self.cpu_scratch.proj[..proj_elems]);
            }

            // Feed-Forward Network (Dense GeGLU eller Parallell Shared GeGLU + MoE GeGLU med ekte GPU+CPU-overlapp!)
            let mut ffn_out = if let Some(ref moe) = self.blocks[il].moe {
                // 1) Klargjør input for både Shared Dense MLP og MoE Router + Eksperter (gjenbrukt scratch!)
                let emb_elems = cur_seq_len * n_embd;
                self.cpu_scratch.mlp_in.resize(emb_elems, 0.0);
                self.cpu_scratch.moe_in.resize(emb_elems, 0.0);
                rms_norm_rows_into(
                    &x,
                    &self.blocks[il].ffn_norm,
                    rms_eps,
                    &mut self.cpu_scratch.mlp_in[..emb_elems],
                );
                rms_norm_rows_into(
                    &x,
                    &moe.pre_ffw_norm_2,
                    rms_eps,
                    &mut self.cpu_scratch.moe_in[..emb_elems],
                );
                let mlp_in = &self.cpu_scratch.mlp_in[..emb_elems];
                let moe_in = &self.cpu_scratch.moe_in[..emb_elems];

                // 2) Kjør den lille MoE-routeren FØRST (~20 µs på GPU) slik at vi vet nøyaktig
                //    hvilke 8 eksperter som er aktive og kan starte GPU Shared MLP + GPU-eksperter
                //    ASYNKRONT samtidig som CPU kjører CPU-ekspertene i én fusjonert 2-barriere pass!
                let mut router_in = rms_norm_unweighted_rows(&x, n_embd, rms_eps);
                let inv_sqrt_embd = 1.0f32 / (n_embd as f32).sqrt();
                for s in 0..cur_seq_len {
                    let row = &mut router_in[s * n_embd..(s + 1) * n_embd];
                    for d in 0..n_embd {
                        row[d] *= inv_sqrt_embd * moe.gate_inp_scale[d];
                    }
                }
                let router_logits = moe.gate_inp.matmul_batched(&router_in, cur_seq_len, n_embd)?;

                let n_exp = moe.n_expert;
                let top_k = moe.n_expert_used.min(n_exp);
                let n_ff_exp = moe.n_ff_exp;
                let gpu_exp_cnt = moe.gpu_expert_count;

                // Beregn byte-offsets per ekspert for rask oppslag
                let dn_exp_bytes = n_embd
                    * (n_ff_exp / moe.down_exps.dtype.block_size())
                    * moe.down_exps.dtype.type_size();
                let gu_exp_bytes = moe.gate_up_exps.as_ref().map(|w| {
                    (2 * n_ff_exp) * (n_embd / w.dtype.block_size()) * w.dtype.type_size()
                });
                let g_exp_bytes = moe.gate_exps.as_ref().map(|w| {
                    n_ff_exp * (n_embd / w.dtype.block_size()) * w.dtype.type_size()
                });
                let u_exp_bytes = moe.up_exps.as_ref().map(|w| {
                    n_ff_exp * (n_embd / w.dtype.block_size()) * w.dtype.type_size()
                });

                let mut cur_mlp;
                let mut cur_moe = vec![0.0f32; cur_seq_len * n_embd];

                if cur_seq_len == 1 {
                    // --- HURTIG-SPOR FOR DEKODING (1 TOKEN): EKTE ASYNKRON GPU+CPU-OVERLAPP ---
                    let r_logits = &router_logits[..n_exp];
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

                    let mut gpu_sel: Vec<(usize, f32)> = Vec::with_capacity(top_k);
                    let mut cpu_sel: Vec<(usize, f32)> = Vec::with_capacity(top_k);
                    for &(exp_id, raw_p) in &probs {
                        let exp_w = raw_p / w_sum;
                        let down_scale = moe
                            .down_exps_scale
                            .as_ref()
                            .and_then(|sc| sc.get(exp_id).copied())
                            .unwrap_or(1.0f32);
                        let combined_w = exp_w * down_scale;
                        if exp_id < gpu_exp_cnt && moe.down_exps.gpu_buf.is_some() {
                            gpu_sel.push((exp_id, combined_w));
                        } else {
                            cpu_sel.push((exp_id, combined_w));
                        }
                    }

                    let shared_gpu = match (
                        &self.blocks[il].ffn_gate.gpu_buf,
                        &self.blocks[il].ffn_up.gpu_buf,
                        &self.blocks[il].ffn_down.gpu_buf,
                    ) {
                        (Some(bg), Some(bu), Some(bd)) => Some((
                            bg.as_ref(),
                            bu.as_ref(),
                            bd.as_ref(),
                            self.blocks[il].ffn_gate.dims[0],
                            &mlp_in[..n_embd],
                        )),
                        _ => None,
                    };

                    let mut merged_offsets: Vec<(usize, usize)> = Vec::new();
                    let mut sep_offsets: Vec<(usize, usize, usize)> = Vec::new();
                    let gpu_batch = if gpu_sel.is_empty() {
                        crate::gpu::Gemma4GpuExpertBatch::None
                    } else if let (Some(ref gu_w), Some(gu_eb)) = (&moe.gate_up_exps, gu_exp_bytes)
                    {
                        if let (Some(ref b_gu), Some(ref b_dn)) =
                            (&gu_w.gpu_buf, &moe.down_exps.gpu_buf)
                        {
                            merged_offsets.extend(
                                gpu_sel
                                    .iter()
                                    .map(|&(eid, _)| (eid * gu_eb, eid * dn_exp_bytes)),
                            );
                            crate::gpu::Gemma4GpuExpertBatch::Merged {
                                gate_up_buf: b_gu.as_ref(),
                                down_buf: b_dn.as_ref(),
                                offsets: &merged_offsets,
                            }
                        } else {
                            cpu_sel.extend(gpu_sel.drain(..));
                            crate::gpu::Gemma4GpuExpertBatch::None
                        }
                    } else if let (Some(ref ge), Some(ref ue), Some(g_eb), Some(u_eb)) =
                        (&moe.gate_exps, &moe.up_exps, g_exp_bytes, u_exp_bytes)
                    {
                        if let (Some(ref bg), Some(ref bu), Some(ref bd)) =
                            (&ge.gpu_buf, &ue.gpu_buf, &moe.down_exps.gpu_buf)
                        {
                            sep_offsets.extend(
                                gpu_sel
                                    .iter()
                                    .map(|&(eid, _)| (eid * g_eb, eid * u_eb, eid * dn_exp_bytes)),
                            );
                            crate::gpu::Gemma4GpuExpertBatch::Separate {
                                gate_buf: bg.as_ref(),
                                up_buf: bu.as_ref(),
                                down_buf: bd.as_ref(),
                                offsets: &sep_offsets,
                            }
                        } else {
                            cpu_sel.extend(gpu_sel.drain(..));
                            crate::gpu::Gemma4GpuExpertBatch::None
                        }
                    } else {
                        cpu_sel.extend(gpu_sel.drain(..));
                        crate::gpu::Gemma4GpuExpertBatch::None
                    };

                    let cuda_opt = crate::gpu::CudaEngine::global();
                    let async_job = cuda_opt.as_ref().and_then(|cuda| {
                        cuda.begin_gemma4_moe_gpu_async(
                            shared_gpu,
                            &moe_in[..n_embd],
                            gpu_batch,
                            n_embd,
                            n_ff_exp,
                        )
                    });

                    // SAMTIDIG på CPU mens GPU beregner Shared MLP + evt. GPU-eksperter!
                    let mut cpu_mlp_opt: Option<Vec<f32>> = None;
                    if shared_gpu.is_none() || async_job.is_none() {
                        cpu_mlp_opt = Some(MmapWeight::ffn_geglu_batched(
                            &self.blocks[il].ffn_gate,
                            &self.blocks[il].ffn_up,
                            &self.blocks[il].ffn_down,
                            &mlp_in,
                            1,
                            n_embd,
                        )?);
                    }
                    if async_job.is_none() && !gpu_sel.is_empty() {
                        cpu_sel.extend(gpu_sel.drain(..));
                    }
                    if !cpu_sel.is_empty() {
                        MmapWeight::ffn_geglu_moe_experts_cpu_1tok(
                            moe.gate_up_exps.as_ref(),
                            moe.gate_exps.as_ref(),
                            moe.up_exps.as_ref(),
                            &moe.down_exps,
                            &cpu_sel,
                            n_ff_exp,
                            n_embd,
                            &moe_in[..n_embd],
                            &mut cur_moe[..n_embd],
                        )?;
                    }

                    // Hent tilbake asynkront GPU-resultat (ofte 0 µs ventetid fordi GPU allerede er ferdig!)
                    if let Some(job) = async_job {
                        let gpu_flat = job
                            .finish()
                            .ok_or_else(|| anyhow!("Asynkron GPU MoE-jobb feilet i lag {}", il))?;
                        let mut off = 0usize;
                        if shared_gpu.is_some() {
                            cur_mlp = gpu_flat[0..n_embd].to_vec();
                            off = n_embd;
                        } else {
                            cur_mlp = cpu_mlp_opt.unwrap();
                        }
                        for &(_, combined_w) in &gpu_sel {
                            let exp_slice = &gpu_flat[off..off + n_embd];
                            unsafe {
                                vec_axpy_f32_avx2(&mut cur_moe[..n_embd], combined_w, exp_slice);
                            }
                            off += n_embd;
                        }
                    } else {
                        cur_mlp = cpu_mlp_opt.unwrap();
                    }
                } else {
                    // Multi-token prefill
                    cur_mlp = MmapWeight::ffn_geglu_batched(
                        &self.blocks[il].ffn_gate,
                        &self.blocks[il].ffn_up,
                        &self.blocks[il].ffn_down,
                        &mlp_in,
                        cur_seq_len,
                        n_embd,
                    )?;
                    let cuda_opt = crate::gpu::CudaEngine::global();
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

                        let token_in = &moe_in[s * n_embd..(s + 1) * n_embd];
                        let dst_tok = &mut cur_moe[s * n_embd..(s + 1) * n_embd];

                        let mut gpu_sel: Vec<(usize, f32)> = Vec::with_capacity(top_k);
                        let mut cpu_sel: Vec<(usize, f32)> = Vec::with_capacity(top_k);
                        for &(exp_id, raw_p) in &probs {
                            let combined_w = (raw_p / w_sum)
                                * moe
                                    .down_exps_scale
                                    .as_ref()
                                    .and_then(|sc| sc.get(exp_id).copied())
                                    .unwrap_or(1.0f32);
                            if exp_id < gpu_exp_cnt && moe.down_exps.gpu_buf.is_some() {
                                gpu_sel.push((exp_id, combined_w));
                            } else {
                                cpu_sel.push((exp_id, combined_w));
                            }
                        }

                        let mut merged_offsets: Vec<(usize, usize)> = Vec::new();
                        let mut sep_offsets: Vec<(usize, usize, usize)> = Vec::new();
                        let gpu_batch = if gpu_sel.is_empty() {
                            crate::gpu::Gemma4GpuExpertBatch::None
                        } else if let (Some(ref gu_w), Some(gu_eb)) =
                            (&moe.gate_up_exps, gu_exp_bytes)
                        {
                            if let (Some(ref b_gu), Some(ref b_dn)) =
                                (&gu_w.gpu_buf, &moe.down_exps.gpu_buf)
                            {
                                merged_offsets.extend(
                                    gpu_sel
                                        .iter()
                                        .map(|&(eid, _)| (eid * gu_eb, eid * dn_exp_bytes)),
                                );
                                crate::gpu::Gemma4GpuExpertBatch::Merged {
                                    gate_up_buf: b_gu.as_ref(),
                                    down_buf: b_dn.as_ref(),
                                    offsets: &merged_offsets,
                                }
                            } else {
                                cpu_sel.extend(gpu_sel.drain(..));
                                crate::gpu::Gemma4GpuExpertBatch::None
                            }
                        } else if let (Some(ref ge), Some(ref ue), Some(g_eb), Some(u_eb)) =
                            (&moe.gate_exps, &moe.up_exps, g_exp_bytes, u_exp_bytes)
                        {
                            if let (Some(ref bg), Some(ref bu), Some(ref bd)) =
                                (&ge.gpu_buf, &ue.gpu_buf, &moe.down_exps.gpu_buf)
                            {
                                sep_offsets.extend(gpu_sel.iter().map(|&(eid, _)| {
                                    (eid * g_eb, eid * u_eb, eid * dn_exp_bytes)
                                }));
                                crate::gpu::Gemma4GpuExpertBatch::Separate {
                                    gate_buf: bg.as_ref(),
                                    up_buf: bu.as_ref(),
                                    down_buf: bd.as_ref(),
                                    offsets: &sep_offsets,
                                }
                            } else {
                                cpu_sel.extend(gpu_sel.drain(..));
                                crate::gpu::Gemma4GpuExpertBatch::None
                            }
                        } else {
                            cpu_sel.extend(gpu_sel.drain(..));
                            crate::gpu::Gemma4GpuExpertBatch::None
                        };

                        let async_job = cuda_opt.as_ref().and_then(|cuda| {
                            cuda.begin_gemma4_moe_gpu_async(
                                None, token_in, gpu_batch, n_embd, n_ff_exp,
                            )
                        });
                        if async_job.is_none() && !gpu_sel.is_empty() {
                            cpu_sel.extend(gpu_sel.drain(..));
                        }
                        if !cpu_sel.is_empty() {
                            MmapWeight::ffn_geglu_moe_experts_cpu_1tok(
                                moe.gate_up_exps.as_ref(),
                                moe.gate_exps.as_ref(),
                                moe.up_exps.as_ref(),
                                &moe.down_exps,
                                &cpu_sel,
                                n_ff_exp,
                                n_embd,
                                token_in,
                                dst_tok,
                            )?;
                        }
                        if let Some(job) = async_job {
                            if let Some(gpu_flat) = job.finish() {
                                for (idx, &(_, combined_w)) in gpu_sel.iter().enumerate() {
                                    let exp_slice = &gpu_flat[idx * n_embd..(idx + 1) * n_embd];
                                    unsafe {
                                        vec_axpy_f32_avx2(dst_tok, combined_w, exp_slice);
                                    }
                                }
                            }
                        }
                    }
                }

                rms_norm_inplace(&mut cur_mlp, &moe.post_ffw_norm_1, rms_eps);
                rms_norm_inplace(&mut cur_moe, &moe.post_ffw_norm_2, rms_eps);
                unsafe {
                    vec_add_f32_avx2(&mut cur_mlp, &cur_moe);
                }
                cur_mlp
            } else {
                self.cpu_scratch.normed.resize(cur_seq_len * n_embd, 0.0);
                rms_norm_rows_into(
                    &x,
                    &self.blocks[il].ffn_norm,
                    rms_eps,
                    &mut self.cpu_scratch.normed[..cur_seq_len * n_embd],
                );
                MmapWeight::ffn_geglu_batched(
                    &self.blocks[il].ffn_gate,
                    &self.blocks[il].ffn_up,
                    &self.blocks[il].ffn_down,
                    &self.cpu_scratch.normed[..cur_seq_len * n_embd],
                    cur_seq_len,
                    n_embd,
                )?
            };

            rms_norm_inplace(&mut ffn_out, &self.blocks[il].ffn_post_norm, rms_eps);
            unsafe {
                vec_add_f32_avx2(&mut x, &ffn_out);
            }

            // 4. Per-Layer Embedding (PLE) residual (E2B / E4B – fusjonert på GPU i ÉN PCIe-rundtur!)
            if let (Some(ref ple_w), Some(ref ple_all)) = (&self.blocks[il].ple, &inp_per_layer) {
                let n_ple = self.n_embd_per_layer;
                let ple_layer_slice = if pruned_to_last {
                    let off = (seq_len - 1) * n_ple;
                    &ple_all[il][off..off + n_ple]
                } else {
                    &ple_all[il][..]
                };
                let mut pe_out = if let (Some(ref b_in), Some(ref b_pr)) =
                    (&ple_w.inp_gate.gpu_buf, &ple_w.proj.gpu_buf)
                {
                    if let Some(cuda) = crate::gpu::CudaEngine::global() {
                        if let Some(fused) = cuda.ple_geglu_fused(
                            b_in,
                            b_pr,
                            &x,
                            ple_layer_slice,
                            cur_seq_len,
                            n_embd,
                            n_ple,
                        ) {
                            fused
                        } else {
                            let mut pe_gate =
                                ple_w.inp_gate.matmul_batched(&x, cur_seq_len, n_embd)?;
                            for i in 0..pe_gate.len() {
                                pe_gate[i] = gelu_tanh(pe_gate[i]) * ple_layer_slice[i];
                            }
                            ple_w.proj.matmul_batched(&pe_gate, cur_seq_len, n_ple)?
                        }
                    } else {
                        let mut pe_gate = ple_w.inp_gate.matmul_batched(&x, cur_seq_len, n_embd)?;
                        for i in 0..pe_gate.len() {
                            pe_gate[i] = gelu_tanh(pe_gate[i]) * ple_layer_slice[i];
                        }
                        ple_w.proj.matmul_batched(&pe_gate, cur_seq_len, n_ple)?
                    }
                } else {
                    let mut pe_gate = ple_w.inp_gate.matmul_batched(&x, cur_seq_len, n_embd)?;
                    for i in 0..pe_gate.len() {
                        pe_gate[i] = gelu_tanh(pe_gate[i]) * ple_layer_slice[i];
                    }
                    ple_w.proj.matmul_batched(&pe_gate, cur_seq_len, n_ple)?
                };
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
            return Ok(Gemma4ForwardOut::Empty);
        }

        let last_hidden = &x[(cur_seq_len - 1) * n_embd..cur_seq_len * n_embd];
        self.finish_output_head_from_host(last_hidden, fast_sample)
    }
}

enum Gemma4ForwardOut {
    Logits(Vec<f32>),
    FastToken(u32),
    Empty,
}
