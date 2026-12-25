use crate::gpu::{CudaF32Buffer, CudaKvCacheF16, Gemma4GpuLayerArgs};
use crate::inference::{
    apply_rope_neox_single_row, gelu_tanh, rms_norm_inplace, rms_norm_rows,
    rms_norm_unweighted_inplace, rms_norm_unweighted_rows, vec_add_f32_avx2, vec_axpy_f32_avx2,
    vec_dot_f32_avx2, GgufModelFile, HybridStatus, MmapWeight,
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
        if self.moe.is_none() {
            self.try_init_gpu_kv(&cuda);
        }
        true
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
        self.gpu_norms = Some(Gemma4GpuNorms {
            attn_norm,
            attn_q_norm,
            attn_k_norm,
            attn_post_norm,
            ffn_norm,
            ffn_post_norm,
            ple_post_norm,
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
        if self.moe.is_some() || self.gpu_norms.is_none() || !self.is_on_gpu() {
            return false;
        }
        if self.attn_output.gpu_buf.is_none()
            || self.ffn_gate.gpu_buf.is_none()
            || self.ffn_up.gpu_buf.is_none()
            || self.ffn_down.gpu_buf.is_none()
        {
            return false;
        }
        if let Some(ref ple) = self.ple {
            if ple.inp_gate.gpu_buf.is_none() || ple.proj.gpu_buf.is_none() {
                return false;
            }
        }
        if self.has_kv {
            let k_ok = self.attn_qkv.as_ref().map(|w| w.gpu_buf.is_some()).unwrap_or(false)
                || self.attn_k.as_ref().map(|w| w.gpu_buf.is_some()).unwrap_or(false);
            let v_ok = self.attn_qkv.as_ref().map(|w| w.gpu_buf.is_some()).unwrap_or(false)
                || self.attn_v.as_ref().map(|w| w.gpu_buf.is_some()).unwrap_or(true); // None = V=K!
            k_ok && v_ok && self.gpu_kv.is_some()
        } else {
            true
        }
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
            let _ = gkv.download_tail_to_cpu_f32(&mut self.k_cache, &mut self.v_cache);
        }
        self.gpu_kv = None;
        self.gpu_norms = None;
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
    output_norm_gpu: Option<Arc<CudaF32Buffer>>,
    output: MmapWeight,
    /// Per-Layer Embeddings (PLE) for E2B / E4B
    per_layer_tok_embd: Option<MmapWeight>,
    per_layer_model_proj: Option<MmapWeight>,
    per_layer_proj_norm: Option<Vec<f32>>,
    n_embd_per_layer: usize,
    /// Proportional RoPE frequency divisors (`rope_freqs.weight`) for full-attention layers
    rope_freqs_full: Option<Vec<f32>>,
    rope_freqs_full_gpu: Option<Arc<CudaF32Buffer>>,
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
                moe,
                ple,
                layer_output_scale,
                k_cache: Vec::new(),
                v_cache: Vec::new(),
                gpu_norms: None,
                gpu_kv: None,
            });
        }

        let mut engine = Self {
            tok_embeddings,
            output_norm,
            output_norm_gpu: None,
            output,
            per_layer_tok_embd,
            per_layer_model_proj,
            per_layer_proj_norm,
            n_embd_per_layer,
            rope_freqs_full,
            rope_freqs_full_gpu: None,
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
        };

        // Smart Gemma 4 Hybrid GPU-offload:
        // 1. Last opp `per_layer_model_proj` (liten, kjøres hvert token på E2B/E4B).
        // 2. Prioriter Gemma 4 sitt enorme 262k-ordliste `output.weight` (lm_head) på GPU FØRST
        //    dersom det tar <= 50 % av tilgjengelig VRAM (1 massiv GPU-kjerne på ~1.5 ms vs ~20 ms på CPU!).
        // 3. Last opp alle ikke-ekspert-lag (attention + shared FFN + PLE-proj) – på 26B-A4B gir det
        //    100 % GPU på alle 30 oppmerksomhetslag og delte MLP-er selv på 8 GB VRAM!
        // 4. På grenselaget (der helt lag ikke får plass): utfør DELVIS tensor-offloading (FFN-trio / attention)
        //    slik at siste 100–350 MB VRAM utnyttes med ekte GPU+CPU-overlapp!
        // 5. For 26B-A4B MoE: fyll resterende VRAM med hele ekspert-lag + delvis ekspert-prefiks på grenselaget!
        // 6. Ved hybrid GPU+CPU-splitt: trim prosessens working set ÉN gang (frigjør 6+ GB duplisert
        //    RAM-cache for lag som allerede ligger i VRAM) og forhåndslast CPU-lagene varmt i RAM!
        if let Some(cuda) = crate::gpu::CudaEngine::global() {
            println!(
                "Starter dynamisk Gemma 4 GPU-allokering ({}) på {} ...",
                engine.variant_label, cuda.device_name
            );
            if let Some(ref mut ple_proj) = engine.per_layer_model_proj {
                let _ = ple_proj.try_promote_to_gpu();
            }
            // Last opp små, kritiske 1D-normer og RoPE-faktorer FØRST (ca. 16 KB totalt) før lagene fyller VRAM!
            engine.output_norm_gpu = cuda.try_upload_f32(&engine.output_norm);
            engine.rope_freqs_full_gpu = engine
                .rope_freqs_full
                .as_deref()
                .and_then(|v| cuda.try_upload_f32(v));

            let safe_vram = cuda.safe_allocatable_bytes();
            if engine.output.byte_len <= safe_vram / 2 {
                let _ = engine.output.try_promote_to_gpu();
            }

            let mut split_dense_idx: Option<usize> = None;
            for (i, blk) in engine.blocks.iter_mut().enumerate() {
                if !blk.try_promote_non_experts_to_gpu() {
                    split_dense_idx = Some(i);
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
                    break;
                }
            }
            if engine.output.gpu_buf.is_none() {
                let _ = engine.output.try_promote_to_gpu();
            }
            let zero_sync_layers = engine
                .blocks
                .iter()
                .take_while(|b| b.is_dense_gpu_resident_ready())
                .count();
            if zero_sync_layers > 0 {
                println!(
                    "GPU-resident null-sync dekoding aktivert for {} / {} lag (FP16 GPU KV-cache + DP4A Q8_1)!",
                    zero_sync_layers,
                    engine.blocks.len()
                );
            }

            let mut has_cpu_experts = false;
            if engine.is_moe {
                let mut moe_gpu_full = 0usize;
                let mut partial_msg = String::new();
                for (i, blk) in engine.blocks.iter_mut().enumerate() {
                    if blk.try_promote_experts_to_gpu() {
                        moe_gpu_full += 1;
                    } else {
                        let fit_exp = blk.try_promote_partial_experts_to_gpu(engine.n_embd);
                        if fit_exp > 0 {
                            let tot_e = blk.moe.as_ref().map(|m| m.n_expert).unwrap_or(0);
                            partial_msg = format!(
                                " + {}/{} eksperter i grenselag {}",
                                fit_exp, tot_e, i
                            );
                        }
                        has_cpu_experts = true;
                        break;
                    }
                }
                println!(
                    "Gemma 4 MoE ekspert-plassering: {}/{} fulle lag{} i GPU VRAM (resten fusjonert CPU AVX2+F16C med GPU-overlapp)",
                    moe_gpu_full,
                    engine.blocks.len(),
                    partial_msg
                );
            }

            // Hvis modellen er fordelt mellom GPU og CPU: frigjør dupliserte mmap-sider for GPU-lagene
            // fra Windows-RAM og forhåndslast kun CPU-delen varmt i RAM!
            let is_hybrid_split =
                split_dense_idx.is_some() || has_cpu_experts || engine.output.gpu_buf.is_none();
            if is_hybrid_split && cuda.offloaded_bytes.load(Ordering::Relaxed) > 0 {
                crate::hardware::trim_process_working_set();
                let start_idx = split_dense_idx.unwrap_or(0);
                for blk in &engine.blocks[start_idx..] {
                    if !blk.is_on_gpu() || !blk.experts_on_gpu() {
                        blk.prefetch_cpu_weights(engine.n_embd);
                    }
                }
                engine.output.prefetch_to_ram();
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
        // KRITISK: Evakuer KUN fra GPU VRAM ved reelt VRAM-trykk eller GPU-varme >= 88°C –
        // ALDRI pga. høyt system-RAM-forbruk fra CPU-lagene (det skaper en negativ spiral!).
        if cuda.is_vram_under_pressure() || snap.gpu_temp_c >= 88 {
            self.last_kv_evict = Some(std::time::Instant::now());
            // Kast ut MoE-eksperter først (frigjør mest VRAM per lag uten å bremse attention)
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
            if self.output.gpu_buf.is_some() {
                self.output.evict_from_gpu();
                return Some("⚡ Dynamisk avlasting: flyttet output-lag til CPU".to_string());
            }
        } else if !cuda.is_vram_under_pressure()
            && snap.gpu_temp_c < 82
            && self
                .last_kv_evict
                .map(|t| t.elapsed() >= std::time::Duration::from_secs(30))
                .unwrap_or(true)
        {
            if self.output.gpu_buf.is_none() && self.output.try_promote_to_gpu() {
                return Some(
                    "⚡ Dynamisk akselerasjon: forfremmet output-lag til GPU VRAM".to_string(),
                );
            }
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
        for blk in &mut self.blocks {
            blk.evict_from_gpu();
        }
        self.output.evict_from_gpu();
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
                // Legg FFN-trio på GPU og attention på CPU (eller Q på GPU og K/V på CPU)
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
                blk.evict_experts_from_gpu();
                if let Some(ref mut moe) = blk.moe {
                    let fit = k_gpu_exps.min(moe.n_expert);
                    if fit > 0 {
                        let dn_eb = self.n_embd
                            * (moe.n_ff_exp / moe.down_exps.dtype.block_size())
                            * moe.down_exps.dtype.type_size();
                        let ok = if let Some(ref mut gu) = moe.gate_up_exps {
                            let gu_eb = (2 * moe.n_ff_exp)
                                * (self.n_embd / gu.dtype.block_size())
                                * gu.dtype.type_size();
                            gu.try_promote_prefix_to_gpu(fit * gu_eb)
                                && moe.down_exps.try_promote_prefix_to_gpu(fit * dn_eb)
                        } else {
                            let ge = moe.gate_exps.as_mut().unwrap();
                            let ue = moe.up_exps.as_mut().unwrap();
                            let g_eb = moe.n_ff_exp
                                * (self.n_embd / ge.dtype.block_size())
                                * ge.dtype.type_size();
                            let u_eb = moe.n_ff_exp
                                * (self.n_embd / ue.dtype.block_size())
                                * ue.dtype.type_size();
                            ge.try_promote_prefix_to_gpu(fit * g_eb)
                                && ue.try_promote_prefix_to_gpu(fit * u_eb)
                                && moe.down_exps.try_promote_prefix_to_gpu(fit * dn_eb)
                        };
                        if ok {
                            moe.gpu_expert_count = fit;
                        }
                    }
                }
            }
        }

        if output_on_gpu {
            let _ = self.output.try_promote_to_gpu();
        }
        if let Some(cuda) = crate::gpu::CudaEngine::global() {
            if output_on_gpu {
                self.output_norm_gpu = cuda.try_upload_f32(&self.output_norm);
                self.rope_freqs_full_gpu = self
                    .rope_freqs_full
                    .as_deref()
                    .and_then(|v| cuda.try_upload_f32(v));
            } else {
                self.output_norm_gpu = None;
                self.rope_freqs_full_gpu = None;
            }
            if !self.is_moe {
                for blk in &mut self.blocks {
                    if blk.is_on_gpu() {
                        blk.try_init_gpu_kv(&cuda);
                    }
                }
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

        // Ved flertoken-prefill: synk evt. GPU-dekodede KV-tokens tilbake til CPU-cache én gang
        if seq_len > 1 {
            for blk in &mut self.blocks {
                if blk.has_kv {
                    if let Some(ref gkv) = blk.gpu_kv {
                        let _ = gkv.download_tail_to_cpu_f32(&mut blk.k_cache, &mut blk.v_cache);
                    }
                }
            }
        }

        // === HURTIGSPOR: GPU-RESIDENT ZERO-SYNC DEKODING FOR ALLE SAMMENHENGENDE GPU-LAG (seq_len == 1) ===
        // Kjører 40–48 lag back-to-back i VRAM med NULL CPU<->GPU-syncs mellom lagene!
        let mut start_layer = 0usize;
        if seq_len == 1 {
            let mut gpu_prefix = 0usize;
            while gpu_prefix < n_layers {
                let blk = &self.blocks[gpu_prefix];
                if !blk.is_dense_gpu_resident_ready() {
                    break;
                }
                if !blk.has_kv && blk.kv_source >= gpu_prefix {
                    break;
                }
                gpu_prefix += 1;
            }
            // Fikspunkt-løkke: sikre at INGEN CPU-lag etter `gpu_prefix` leser en delt `kv_source`
            // som bare oppdateres i `gpu_kv` (f.eks. både SWA- og Full-kilde i Gemma 4 E2B/E4B/12B!).
            loop {
                let prev_prefix = gpu_prefix;
                for j in gpu_prefix..n_layers {
                    if !self.blocks[j].has_kv && self.blocks[j].kv_source < gpu_prefix {
                        gpu_prefix = self.blocks[j].kv_source;
                    }
                }
                if gpu_prefix == prev_prefix {
                    break;
                }
            }

            // Synk og frigjør eventuelle ubrukte `gpu_kv`-buffere på lag >= gpu_prefix slik at
            // CPU-løkken alltid leser/skriver fersk `k_cache`/`v_cache` uten desynkronisering!
            for blk in &mut self.blocks[gpu_prefix..] {
                if blk.has_kv {
                    if let Some(ref gkv) = blk.gpu_kv {
                        let _ = gkv.download_tail_to_cpu_f32(&mut blk.k_cache, &mut blk.v_cache);
                    }
                    blk.gpu_kv = None;
                }
            }

            if gpu_prefix > 0 {
                // ATOMISK forhåndssjekk + kapasitetsvekst for ALLE GPU-lag 0..gpu_prefix FØR lag 0 starter!
                // Dersom VRAM går tomt under KV-vekst, avlastes øverste GPU-lag + avhengige delte KV-kilder
                // tapsløst til CPU (lagrer all KV-historikk + frigjør VRAM og aktiverer 30s cooldown)!
                let mut kv_sync_ok = false;
                while gpu_prefix > 0 {
                    let mut all_ready = true;
                    for il in 0..gpu_prefix {
                        let blk = &mut self.blocks[il];
                        if !blk.has_kv {
                            continue;
                        }
                        let ok_blk = if let Some(ref mut gkv) = blk.gpu_kv {
                            let synced = if gkv.len_tokens != start_pos {
                                let cpu_toks = blk.k_cache.len() / (blk.n_kv_heads * blk.head_dim);
                                cpu_toks == start_pos
                                    && gkv.sync_from_cpu_f32(&blk.k_cache, &blk.v_cache)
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
                    let evict_idx = gpu_prefix - 1;
                    self.blocks[evict_idx].evict_non_experts_from_gpu();
                    gpu_prefix -= 1;

                    // Fikspunkt-kutt for delte KV-lag + ekte evakuering av kuttet intervall slik at
                    // både VRAM frigjøres og `gpu_kv` ALDRI kommer i utakt med CPU `k_cache`!
                    let old_prefix = gpu_prefix;
                    loop {
                        let prev_prefix = gpu_prefix;
                        for j in gpu_prefix..n_layers {
                            if !self.blocks[j].has_kv && self.blocks[j].kv_source < gpu_prefix {
                                gpu_prefix = self.blocks[j].kv_source;
                            }
                        }
                        if gpu_prefix == prev_prefix {
                            break;
                        }
                    }
                    for k in gpu_prefix..old_prefix {
                        self.blocks[k].evict_non_experts_from_gpu();
                    }
                }

                if !kv_sync_ok {
                    self.last_kv_evict = Some(std::time::Instant::now());
                    // Tapsløs fallback til CPU: last ned evt. GPU KV-cache-haler og tøm gpu_kv!
                    for blk in &mut self.blocks {
                        if blk.has_kv {
                            if let Some(ref gkv) = blk.gpu_kv {
                                let _ = gkv.download_tail_to_cpu_f32(&mut blk.k_cache, &mut blk.v_cache);
                            }
                            blk.gpu_kv = None;
                        }
                    }
                }

                if kv_sync_ok && gpu_prefix > 0 {
                    if let Some(cuda) = crate::gpu::CudaEngine::global() {
                        if let Some(mut session) = cuda.begin_decode_session(&x) {
                            let mut all_gpu_ok = true;
                            for il in 0..gpu_prefix {
                                if let Some(flag) = cancel_flag {
                                    if flag.load(Ordering::Relaxed) {
                                        bail!("Avbrutt av bruker");
                                    }
                                }
                                let is_swa = self.blocks[il].is_swa;
                                let has_kv = self.blocks[il].has_kv;
                                let kv_source = self.blocks[il].kv_source;
                                let end_t = start_pos + 1;
                                let start_t = if is_swa && self.sliding_window > 0 {
                                    end_t.saturating_sub(self.sliding_window)
                                } else {
                                    0
                                };
                                let rope_base = if is_swa {
                                    self.rope_freq_base_swa
                                } else {
                                    self.rope_freq_base_full
                                };
                                let rope_freqs = if is_swa {
                                    None
                                } else {
                                    self.rope_freqs_full_gpu.as_deref()
                                };

                                let next_an_arc = if il + 1 < gpu_prefix {
                                    self.blocks[il + 1]
                                        .gpu_norms
                                        .as_ref()
                                        .map(|n| n.attn_norm.clone())
                                } else {
                                    None
                                };

                                // Split `self.blocks` trygt når `!has_kv` (kv_source < il) for samtidig borrow
                                let ok = if has_kv {
                                    let blk = &mut self.blocks[il];
                                    let norms = blk.gpu_norms.as_ref().unwrap();
                                    let ple_arg = match (&blk.ple, &inp_per_layer, &norms.ple_post_norm) {
                                        (Some(p), Some(all_p), Some(pn)) => Some((
                                            p.inp_gate.gpu_buf.as_deref().unwrap(),
                                            p.proj.gpu_buf.as_deref().unwrap(),
                                            pn.as_ref(),
                                            &all_p[il][..],
                                            self.n_embd_per_layer,
                                        )),
                                        _ => None,
                                    };
                                    let args = Gemma4GpuLayerArgs {
                                        n_embd,
                                        n_heads: blk.n_heads,
                                        n_kv_heads: blk.n_kv_heads,
                                        head_dim: blk.head_dim,
                                        rope_dim: blk.rope_dim,
                                        rope_base,
                                        rms_eps,
                                        pos: start_pos,
                                        has_kv: true,
                                        start_t,
                                        end_t,
                                        layer_output_scale: blk.layer_output_scale.unwrap_or(1.0),
                                        attn_norm: &norms.attn_norm,
                                        attn_qkv: blk.attn_qkv.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                                        attn_q: blk.attn_q.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                                        attn_k: blk.attn_k.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                                        attn_v: blk.attn_v.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                                        attn_q_norm: &norms.attn_q_norm,
                                        attn_k_norm: norms.attn_k_norm.as_deref(),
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
                                    session.run_gemma4_dense_layer(&args, blk.gpu_kv.as_mut(), None)
                                } else {
                                    let (left_part, right_part) = self.blocks.split_at_mut(il);
                                    let shared_kv = left_part[kv_source].gpu_kv.as_ref();
                                    let blk = &right_part[0];
                                    let norms = blk.gpu_norms.as_ref().unwrap();
                                    let ple_arg = match (&blk.ple, &inp_per_layer, &norms.ple_post_norm) {
                                        (Some(p), Some(all_p), Some(pn)) => Some((
                                            p.inp_gate.gpu_buf.as_deref().unwrap(),
                                            p.proj.gpu_buf.as_deref().unwrap(),
                                            pn.as_ref(),
                                            &all_p[il][..],
                                            self.n_embd_per_layer,
                                        )),
                                        _ => None,
                                    };
                                    let args = Gemma4GpuLayerArgs {
                                        n_embd,
                                        n_heads: blk.n_heads,
                                        n_kv_heads: blk.n_kv_heads,
                                        head_dim: blk.head_dim,
                                        rope_dim: blk.rope_dim,
                                        rope_base,
                                        rms_eps,
                                        pos: start_pos,
                                        has_kv: false,
                                        start_t,
                                        end_t,
                                        layer_output_scale: blk.layer_output_scale.unwrap_or(1.0),
                                        attn_norm: &norms.attn_norm,
                                        attn_qkv: blk.attn_qkv.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                                        attn_q: blk.attn_q.as_ref().and_then(|w| w.gpu_buf.as_deref()),
                                        attn_k: None,
                                        attn_v: None,
                                        attn_q_norm: &norms.attn_q_norm,
                                        attn_k_norm: None,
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
                                    session.run_gemma4_dense_layer(&args, None, shared_kv)
                                };

                                if !ok {
                                    all_gpu_ok = false;
                                    break;
                                }
                                start_layer = il + 1;
                            }

                            if all_gpu_ok && start_layer == n_layers {
                                drop(inp_per_layer);
                                if !compute_logits {
                                    return Ok(Vec::new());
                                }
                                if let (Some(ref on_gpu), Some(ref out_gpu)) =
                                    (&self.output_norm_gpu, &self.output.gpu_buf)
                                {
                                    let vocab_size = self.output.dims[0];
                                    if let Some(logits) = session.finish_logits(
                                        on_gpu,
                                        out_gpu,
                                        n_embd,
                                        vocab_size,
                                        rms_eps,
                                        self.final_logit_softcapping,
                                    ) {
                                        return Ok(logits);
                                    }
                                }
                                let _ = session.download_state_x(&mut x);
                                drop(session);
                                let normed_last = rms_norm_rows(&x, &self.output_norm, rms_eps);
                                let mut logits = self.output.matmul_batched(&normed_last, 1, n_embd)?;
                                if self.final_logit_softcapping > 0.0 {
                                    let cap = self.final_logit_softcapping;
                                    let inv_cap = 1.0f32 / cap;
                                    for v in logits.iter_mut() {
                                        *v = cap * (*v * inv_cap).tanh();
                                    }
                                }
                                return Ok(logits);
                            } else if start_layer > 0 {
                                // Hybrid-overgang fra GPU-prefiks til gjenværende CPU-lag: kun ÉN 15 KB DtoH!
                                if !session.download_state_x(&mut x) {
                                    start_layer = 0;
                                }
                                // Sikkerhetsnett: hvis noen gjenværende lag hadde nyere GPU KV-hale (f.eks. ved
                                // uventet midt-lag-avbrudd), synk dem tapsløst til CPU før CPU-løkken!
                                if !all_gpu_ok {
                                    drop(session);
                                    for blk in &mut self.blocks[start_layer..] {
                                        if blk.has_kv {
                                            if let Some(ref gkv) = blk.gpu_kv {
                                                let _ = gkv.download_tail_to_cpu_f32(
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
                                            let _ = gkv.download_tail_to_cpu_f32(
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

                let compute_head = |h: usize, out_h: &mut [f32]| {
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
                };

                // Unngå Rayon tråd-barriere overhead på kort kontekst (f.eks. 8 hoder × <128 tokens)
                if n_heads * win_len < 1024 {
                    for (h, out_h) in out_s.chunks_mut(head_dim).enumerate() {
                        compute_head(h, out_h);
                    }
                } else {
                    out_s
                        .par_chunks_mut(head_dim)
                        .enumerate()
                        .for_each(|(h, out_h)| compute_head(h, out_h));
                }
            }

            let mut proj = self.blocks[il]
                .attn_output
                .matmul_batched(&attn_out, cur_seq_len, n_heads * head_dim)?;
            rms_norm_inplace(&mut proj, &self.blocks[il].attn_post_norm, rms_eps);
            // attn_res = x + proj
            unsafe {
                vec_add_f32_avx2(&mut x, &proj);
            }

            // Feed-Forward Network (Dense GeGLU eller Parallell Shared GeGLU + MoE GeGLU med ekte GPU+CPU-overlapp!)
            let mut ffn_out = if let Some(ref moe) = self.blocks[il].moe {
                // 1) Klargjør input for både Shared Dense MLP og MoE Router + Eksperter
                let mlp_in = rms_norm_rows(&x, &self.blocks[il].ffn_norm, rms_eps);
                let moe_in = rms_norm_rows(&x, &moe.pre_ffw_norm_2, rms_eps);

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
            return Ok(Vec::new());
        }

        let last_hidden = &x[(cur_seq_len - 1) * n_embd..cur_seq_len * n_embd];
        // Kjør siste output_norm + 262k lm_head + GPU logit_softcap i ÉN GPU-rundtur dersom output ligger i VRAM!
        if let (Some(ref on_gpu), Some(ref out_gpu)) = (&self.output_norm_gpu, &self.output.gpu_buf) {
            if let Some(cuda) = crate::gpu::CudaEngine::global() {
                if let Some(mut session) = cuda.begin_decode_session(last_hidden) {
                    let vocab_size = self.output.dims[0];
                    if let Some(logits) = session.finish_logits(
                        on_gpu,
                        out_gpu,
                        n_embd,
                        vocab_size,
                        rms_eps,
                        self.final_logit_softcapping,
                    ) {
                        return Ok(logits);
                    }
                }
            }
        }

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
