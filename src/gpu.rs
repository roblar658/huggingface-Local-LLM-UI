use crate::inference::GgmlDType;
use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

thread_local! {
    static BOUND_CUDA_CTX: Cell<usize> = const { Cell::new(0) };
}

static PTX_IMAGE: &[u8] = include_bytes!("gguf_kernels.ptx");

#[derive(Debug, Clone, Copy, Default)]
pub struct GpuTelemetry {
    pub gpu_util_pct: u32,
    #[allow(dead_code)]
    pub mem_util_pct: u32,
    pub vram_used_mb: u64,
    pub vram_free_mb: u64,
    pub vram_total_mb: u64,
    pub temp_c: u32,
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lpLibFileName: *const u8) -> *mut c_void;
    fn GetProcAddress(hModule: *mut c_void, lpProcName: *const u8) -> *mut c_void;
}

// ============================================================================
// 1. SANNTIDS GPU-TELEMETRI VIA NVIDIA NVML (nvml.dll)
// ============================================================================

#[repr(C)]
struct NvmlUtilization {
    gpu: u32,
    memory: u32,
}

#[repr(C)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

type FnNvmlInit = unsafe extern "C" fn() -> i32;
type FnNvmlGetHandle = unsafe extern "C" fn(u32, *mut usize) -> i32;
type FnNvmlGetUtil = unsafe extern "C" fn(usize, *mut NvmlUtilization) -> i32;
type FnNvmlGetMem = unsafe extern "C" fn(usize, *mut NvmlMemory) -> i32;
type FnNvmlGetTemp = unsafe extern "C" fn(usize, u32, *mut u32) -> i32;

struct NvmlMonitor {
    dev: usize,
    get_util: FnNvmlGetUtil,
    get_mem: FnNvmlGetMem,
    get_temp: Option<FnNvmlGetTemp>,
}

static NVML_INSTANCE: OnceLock<Option<NvmlMonitor>> = OnceLock::new();

impl NvmlMonitor {
    fn init() -> Option<Self> {
        #[cfg(windows)]
        unsafe {
            let lib = LoadLibraryA(b"nvml.dll\0".as_ptr());
            if lib.is_null() {
                return None;
            }
            let init_ptr = GetProcAddress(lib, b"nvmlInit_v2\0".as_ptr());
            let handle_ptr = GetProcAddress(lib, b"nvmlDeviceGetHandleByIndex_v2\0".as_ptr());
            let util_ptr = GetProcAddress(lib, b"nvmlDeviceGetUtilizationRates\0".as_ptr());
            let mem_ptr = GetProcAddress(lib, b"nvmlDeviceGetMemoryInfo\0".as_ptr());
            let temp_ptr = GetProcAddress(lib, b"nvmlDeviceGetTemperature\0".as_ptr());

            if init_ptr.is_null()
                || handle_ptr.is_null()
                || util_ptr.is_null()
                || mem_ptr.is_null()
            {
                return None;
            }

            let nvml_init: FnNvmlInit = std::mem::transmute(init_ptr);
            let nvml_get_handle: FnNvmlGetHandle = std::mem::transmute(handle_ptr);
            let get_util: FnNvmlGetUtil = std::mem::transmute(util_ptr);
            let get_mem: FnNvmlGetMem = std::mem::transmute(mem_ptr);
            let get_temp: Option<FnNvmlGetTemp> = if !temp_ptr.is_null() {
                Some(std::mem::transmute(temp_ptr))
            } else {
                None
            };

            if nvml_init() != 0 {
                return None;
            }
            let mut dev = 0usize;
            if nvml_get_handle(0, &mut dev) != 0 {
                return None;
            }

            Some(Self {
                dev,
                get_util,
                get_mem,
                get_temp,
            })
        }
        #[cfg(not(windows))]
        {
            None
        }
    }
}

pub fn query_gpu_telemetry() -> Option<GpuTelemetry> {
    let mon = NVML_INSTANCE.get_or_init(NvmlMonitor::init).as_ref()?;
    unsafe {
        let mut util = NvmlUtilization { gpu: 0, memory: 0 };
        let _ = (mon.get_util)(mon.dev, &mut util);

        let mut mem = NvmlMemory {
            total: 0,
            free: 0,
            used: 0,
        };
        if (mon.get_mem)(mon.dev, &mut mem) != 0 {
            return None;
        }

        let mut temp_c = 0u32;
        if let Some(get_temp) = mon.get_temp {
            let _ = get_temp(mon.dev, 0, &mut temp_c);
        }

        Some(GpuTelemetry {
            gpu_util_pct: util.gpu,
            mem_util_pct: util.memory,
            vram_used_mb: mem.used / (1024 * 1024),
            vram_free_mb: mem.free / (1024 * 1024),
            vram_total_mb: mem.total / (1024 * 1024),
            temp_c,
        })
    }
}

// ============================================================================
// 2. EGEN CUDA DRIVER API (nvcuda.dll) + PTX GPU-AKSELERATOR FOR GGUF
//    (Med dedikert CUDA stream, pinned host-staging & 19 PTX-kjerner)
// ============================================================================

type FnCuInit = unsafe extern "system" fn(u32) -> i32;
type FnCuDeviceGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
type FnCuDeviceGetName = unsafe extern "system" fn(*mut u8, i32, i32) -> i32;
type FnCuCtxCreate = unsafe extern "system" fn(*mut usize, u32, i32) -> i32;
type FnCuCtxSetCurrent = unsafe extern "system" fn(usize) -> i32;
type FnCuCtxSynchronize = unsafe extern "system" fn() -> i32;
type FnCuMemGetInfo = unsafe extern "system" fn(*mut usize, *mut usize) -> i32;
type FnCuMemAlloc = unsafe extern "system" fn(*mut u64, usize) -> i32;
type FnCuMemFree = unsafe extern "system" fn(u64) -> i32;
type FnCuMemHostAlloc = unsafe extern "system" fn(*mut *mut c_void, usize, u32) -> i32;
type FnCuMemFreeHost = unsafe extern "system" fn(*mut c_void) -> i32;
type FnCuMemcpyHtoD = unsafe extern "system" fn(u64, *const c_void, usize) -> i32;
type FnCuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, u64, usize) -> i32;
type FnCuMemcpyDtoD = unsafe extern "system" fn(u64, u64, usize) -> i32;
type FnCuMemcpyDtoDAsync = unsafe extern "system" fn(u64, u64, usize, usize) -> i32;
type FnCuMemcpyHtoDAsync = unsafe extern "system" fn(u64, *const c_void, usize, usize) -> i32;
type FnCuMemcpyDtoHAsync = unsafe extern "system" fn(*mut c_void, u64, usize, usize) -> i32;
type FnCuStreamCreate = unsafe extern "system" fn(*mut usize, u32) -> i32;
type FnCuStreamSynchronize = unsafe extern "system" fn(usize) -> i32;
type FnCuEventCreate = unsafe extern "system" fn(*mut usize, u32) -> i32;
type FnCuEventDestroy = unsafe extern "system" fn(usize) -> i32;
type FnCuEventRecord = unsafe extern "system" fn(usize, usize) -> i32;
type FnCuEventSynchronize = unsafe extern "system" fn(usize) -> i32;
type FnCuEventQuery = unsafe extern "system" fn(usize) -> i32;
type FnCuStreamBeginCapture = unsafe extern "system" fn(usize, u32) -> i32;
type FnCuStreamEndCapture = unsafe extern "system" fn(usize, *mut usize) -> i32;
type FnCuGraphInstantiateWithFlags = unsafe extern "system" fn(*mut usize, usize, u64) -> i32;
type FnCuGraphLaunch = unsafe extern "system" fn(usize, usize) -> i32;
type FnCuGraphExecDestroy = unsafe extern "system" fn(usize) -> i32;
type FnCuGraphDestroy = unsafe extern "system" fn(usize) -> i32;
type FnCuModuleLoadData = unsafe extern "system" fn(*mut usize, *const c_void) -> i32;
type FnCuModuleGetFunction = unsafe extern "system" fn(*mut usize, usize, *const u8) -> i32;
type FnCuLaunchKernel = unsafe extern "system" fn(
    usize,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    usize,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;

const CU_MEMHOSTALLOC_WRITECOMBINED: u32 = 4;
const CU_EVENT_DISABLE_TIMING: u32 = 2;
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: u32 = 1;

struct CudaWorkspace {
    d_x: u64,
    x_cap_bytes: usize,
    d_out: u64,
    out_cap_bytes: usize,
    d_inter1: u64,
    inter1_cap_bytes: usize,
    d_inter2: u64,
    inter2_cap_bytes: usize,
    /// Pre-kvantisert Q8_1-buffer for lynrask M=1 __dp4a GEMV (40 bytes / 32 floats)
    d_q8: u64,
    q8_cap_bytes: usize,
    /// Resident GPU decode scratch buffers (zero PCIe syncs between consecutive GPU layers!)
    d_state_x: u64,
    d_norm: u64,
    d_q: u64,
    d_k: u64,
    d_v: u64,
    d_attn_out: u64,
    state_cap_bytes: usize,
    /// Ekstra scratch-buffere for CUDA Graph meta, GPU MoE, GPU PLE, Split-FFN og GPU Logit Top-K!
    d_decode_meta: u64,    // 16 bytes: [pos, start_t_swa, start_t_full, end_t]
    d_moe_in: u64,         // state_cap_bytes
    d_router_in: u64,      // state_cap_bytes
    d_moe_cur: u64,        // state_cap_bytes
    d_moe_cpu: u64,        // state_cap_bytes
    d_q8_moe: u64,         // 256 KB
    d_q8_exp: u64,         // 512 KB (top_k <= 16 experts Q8_1)
    d_exp_f32: u64,        // 512 KB (top_k <= 16 experts F32)
    d_exp_ids: u64,        // 256 bytes
    d_exp_weights: u64,    // 256 bytes
    d_ple_all: u64,        // 256 KB (opptil 64 lag * 1024 PLE floats)
    d_tok_meta: u64,       // 64 KB (recent_tokens + block max + candidates)
    sync_event: usize,     // CUevent (CU_EVENT_DISABLE_TIMING) for 100 % GPU+CPU overlapp
    /// Page-locked (pinned) host staging buffers for fast DMA without driver bounce-buffer overhead
    h_x_pinned: *mut c_void,
    h_x_cap_bytes: usize,
    h_out_pinned: *mut c_void,
    h_out_cap_bytes: usize,
    /// Økes hver gang noen scratch-buffer reallokeres (invaliderer CUDA Graphs trygt!)
    ws_generation: u64,
}

unsafe impl Send for CudaWorkspace {}

pub struct CudaEngine {
    pub device_name: String,
    ctx: usize,
    stream: usize,
    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_ctx_sync: Option<FnCuCtxSynchronize>,
    cu_mem_get_info: FnCuMemGetInfo,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    #[allow(dead_code)]
    cu_mem_free_host: Option<FnCuMemFreeHost>,
    cu_memcpy_htod: FnCuMemcpyHtoD,
    cu_memcpy_dtoh: FnCuMemcpyDtoH,
    cu_memcpy_dtod: Option<FnCuMemcpyDtoD>,
    cu_memcpy_dtod_async: Option<FnCuMemcpyDtoDAsync>,
    cu_memcpy_htod_async: Option<FnCuMemcpyHtoDAsync>,
    cu_memcpy_dtoh_async: Option<FnCuMemcpyDtoHAsync>,
    cu_stream_sync: Option<FnCuStreamSynchronize>,
    cu_event_record: Option<FnCuEventRecord>,
    cu_event_sync: Option<FnCuEventSynchronize>,
    cu_event_query: Option<FnCuEventQuery>,
    #[allow(dead_code)]
    cu_event_destroy: Option<FnCuEventDestroy>,
    cu_stream_begin_capture: Option<FnCuStreamBeginCapture>,
    cu_stream_end_capture: Option<FnCuStreamEndCapture>,
    cu_graph_instantiate: Option<FnCuGraphInstantiateWithFlags>,
    cu_graph_launch: Option<FnCuGraphLaunch>,
    cu_graph_exec_destroy: Option<FnCuGraphExecDestroy>,
    cu_graph_destroy: Option<FnCuGraphDestroy>,
    cu_launch_kernel: FnCuLaunchKernel,
    // 16 general batched (M >= 1) GEMV/GEMM kernels
    fn_q4k: usize,
    fn_q6k: usize,
    fn_q5k: usize,
    fn_q3k: usize,
    fn_q2k: usize,
    fn_iq4_xs: usize,
    fn_q8_0: usize,
    fn_q4_0: usize,
    fn_q4_1: usize,
    fn_q5_0: usize,
    fn_q5_1: usize,
    fn_iq4_nl: usize,
    fn_mxfp4: usize,
    fn_f16: usize,
    fn_bf16: usize,
    fn_f32: usize,
    // 3 fused activation kernels
    fn_swiglu: usize,
    fn_geglu: usize,
    fn_geglu_split: usize,
    // 12 high-bandwidth M=1 Q8_1 + hardware __dp4a multi-row kernels (inkl. MXFP4 & IQ4_XS!)
    fn_quantize_q8_1: usize,
    fn_q4_0_q8_1: usize,
    fn_q4_0_q8_1_2row: usize,
    fn_q4k_q8_1: usize,
    fn_q5k_q8_1: usize,
    fn_q6k_q8_1: usize,
    fn_q5_1_q8_1: usize,
    fn_q5_0_q8_1: usize,
    fn_q4_1_q8_1: usize,
    fn_q8_0_q8_1: usize,
    fn_mxfp4_q8_1: usize,
    fn_iq4_xs_q8_1: usize,
    // 5 batched M-tiled DP4A prefill GEMM kernels (reads W ONCE per 4 tokens -> 8x-15x faster TTFT!)
    fn_q4_0_q8_1_mm: usize,
    fn_q4k_q8_1_mm: usize,
    fn_q6k_q8_1_mm: usize,
    fn_q5_1_q8_1_mm: usize,
    fn_q8_0_q8_1_mm: usize,
    // 6 GPU-resident zero-sync decode kernels (RMSNorm, RoPE, FP16 KV-cache, Flash-Decode Attn, Softcap)
    fn_rms_norm: usize,
    fn_rope_neox: usize,
    fn_rope_norm: usize,
    fn_kv_append_f16: usize,
    fn_flash_attn_f16: usize,
    fn_logit_softcap: usize,
    // Super-fused zero-sync kernels + CUDA Graph meta + GPU PLE + GPU MoE + GPU Top-K!
    fn_gemma4_qkv_norm_rope_kv: usize,
    fn_gemma4_qkv_norm_rope_kv_meta: usize,
    fn_flash_attn_f16_meta: usize,
    fn_post_norm_add_norm_q8: usize,
    fn_post_norm_add2_norm_q8: usize,
    fn_q4_0_q8_1_qkv: usize,
    fn_q4k_q8_1_qkv: usize,
    fn_q5_1_q8_1_qkv: usize,
    fn_q4_0_q8_1_gate_up_act: usize,
    fn_q4k_q8_1_gate_up_act: usize,
    fn_q4_0_q8_1_gate_up_act_q8: usize,
    fn_q4k_q8_1_gate_up_act_q8: usize,
    fn_q5_1_q8_1_gate_up_act_q8: usize,
    fn_gemma4_ple_norm_add: usize,
    fn_gemma4_moe_post_attn_prep: usize,
    fn_gemma4_moe_router_topk: usize,
    fn_gemma4_moe_combine_post_norm_q8: usize,
    fn_moe_gu_q4_0: usize,
    fn_moe_gu_q5_1: usize,
    fn_moe_gu_mxfp4: usize,
    fn_moe_gu_q8_0: usize,
    fn_moe_gu_q4k: usize,
    fn_moe_gu_f32: usize,
    fn_moe_dn_q4_0: usize,
    fn_moe_dn_q5_1: usize,
    fn_moe_dn_mxfp4: usize,
    fn_moe_dn_q8_0: usize,
    fn_moe_dn_f32: usize,
    fn_logit_softcap_max: usize,
    fn_logit_argmax_reduce: usize,
    fn_logit_filter_candidates: usize,
    workspace: Mutex<CudaWorkspace>,
    pub offloaded_bytes: AtomicUsize,
    pub offloaded_tensors: AtomicUsize,
    /// Dynamisk tak på antall aktive CUDA thread-blocks per kjerne-lansering (styres av ResourceGovernor)
    pub max_grid_x: AtomicU32,
}

/// Innfanget CUDA Graph (`CUgraphExec`) for hele 1-token GPU-dekodingsløypen (1 driver-kall i stedet for ~450!)
pub struct CudaGraphExecHandle {
    graph_exec: usize,
    engine: Arc<CudaEngine>,
}

unsafe impl Send for CudaGraphExecHandle {}
unsafe impl Sync for CudaGraphExecHandle {}

impl Drop for CudaGraphExecHandle {
    fn drop(&mut self) {
        if self.graph_exec != 0 {
            unsafe {
                let _ = (self.engine.cu_ctx_set_current)(self.engine.ctx);
                if let Some(destroy) = self.engine.cu_graph_exec_destroy {
                    let _ = destroy(self.graph_exec);
                }
            }
            self.graph_exec = 0;
        }
    }
}

/// Komprimert GPU-logit-resultat (8 bytes for greedy / <1 KB for sampling i stedet for 1.05 MB PCIe D2H!)
pub enum GpuFastLogits {
    Greedy(u32),
    Candidates {
        max_logit: f32,
        candidates: Vec<(u32, f32)>,
    },
    Full(Vec<f32>),
}

unsafe impl Send for CudaEngine {}
unsafe impl Sync for CudaEngine {}

pub struct CudaWeightBuffer {
    pub d_ptr: u64,
    pub byte_len: usize,
    pub dtype: GgmlDType,
    engine: Arc<CudaEngine>,
}

unsafe impl Send for CudaWeightBuffer {}
unsafe impl Sync for CudaWeightBuffer {}

impl Drop for CudaWeightBuffer {
    fn drop(&mut self) {
        if self.d_ptr != 0 {
            unsafe {
                let _ = (self.engine.cu_ctx_set_current)(self.engine.ctx);
                let _ = (self.engine.cu_mem_free)(self.d_ptr);
            }
            self.engine
                .offloaded_bytes
                .fetch_sub(self.byte_len, Ordering::Relaxed);
            self.engine
                .offloaded_tensors
                .fetch_sub(1, Ordering::Relaxed);
            self.d_ptr = 0;
        }
    }
}

/// Liten GPU-resident f32-vektor (f.eks. 1D RMSNorm-vekter eller RoPE freq_factors)
pub struct CudaF32Buffer {
    pub d_ptr: u64,
    #[allow(dead_code)]
    pub len: usize,
    byte_len: usize,
    engine: Arc<CudaEngine>,
}

unsafe impl Send for CudaF32Buffer {}
unsafe impl Sync for CudaF32Buffer {}

impl Drop for CudaF32Buffer {
    fn drop(&mut self) {
        if self.d_ptr != 0 {
            unsafe {
                let _ = (self.engine.cu_ctx_set_current)(self.engine.ctx);
                let _ = (self.engine.cu_mem_free)(self.d_ptr);
            }
            self.engine
                .offloaded_bytes
                .fetch_sub(self.byte_len, Ordering::Relaxed);
            self.d_ptr = 0;
        }
    }
}

/// GPU-resident FP16 KV-cache for ett transformatorlag (halvert minne, 2x båndbredde, 0 PCIe-syncs!)
pub struct CudaKvCacheF16 {
    pub d_k: u64,
    pub d_v: u64,
    pub kv_dim: usize,
    pub cap_tokens: usize,
    pub len_tokens: usize,
    byte_len: usize,
    engine: Arc<CudaEngine>,
}

unsafe impl Send for CudaKvCacheF16 {}
unsafe impl Sync for CudaKvCacheF16 {}

impl CudaKvCacheF16 {
    pub fn ensure_capacity(&mut self, need_tokens: usize) -> bool {
        if need_tokens <= self.cap_tokens {
            return true;
        }
        // Myk stegvis vekst over 1024 tokens (+512 av gangen i stedet for brå dobling 2048 -> 4096)
        // for å hindre brå VRAM-topper ved lang Gemma 4-resonnering!
        let new_cap = if need_tokens <= 1024 {
            (need_tokens.next_power_of_two())
                .max(self.cap_tokens.saturating_mul(2))
                .max(256)
                .min(1024)
        } else {
            ((need_tokens + 511) / 512) * 512
        };
        let new_side_bytes = new_cap * self.kv_dim * 2;
        let new_total_bytes = new_side_bytes * 2;
        // Under reallokering eksisterer både ny og gammel buffer samtidig før gammel frigjøres!
        if !self.engine.can_safely_alloc_runtime(new_total_bytes) {
            return false;
        }
        unsafe {
            if !self.engine.ensure_ctx_current() {
                return false;
            }
            let mut new_k = 0u64;
            let mut new_v = 0u64;
            if (self.engine.cu_mem_alloc)(&mut new_k, new_side_bytes) != 0 || new_k == 0 {
                return false;
            }
            if (self.engine.cu_mem_alloc)(&mut new_v, new_side_bytes) != 0 || new_v == 0 {
                let _ = (self.engine.cu_mem_free)(new_k);
                return false;
            }
            // KRITISK: Synkroniser kopiering PÅ SAMME STRØM før gammel buffer frigjøres og før
            // etterfølgende kjerner leser new_k/new_v! (cuMemcpyDtoD_v2 er ellers asynkron mot host!)
            if self.len_tokens > 0 && self.d_k != 0 && self.d_v != 0 {
                let copy_bytes = self.len_tokens * self.kv_dim * 2;
                let ok_v = if let (Some(dtod_async), Some(sync)) =
                    (self.engine.cu_memcpy_dtod_async, self.engine.cu_stream_sync)
                {
                    dtod_async(new_k, self.d_k, copy_bytes, self.engine.stream) == 0
                        && dtod_async(new_v, self.d_v, copy_bytes, self.engine.stream) == 0
                        && sync(self.engine.stream) == 0
                } else if let Some(dtod) = self.engine.cu_memcpy_dtod {
                    if let Some(sync) = self.engine.cu_stream_sync {
                        if self.engine.stream != 0 {
                            let _ = sync(self.engine.stream);
                        }
                    }
                    let ok = dtod(new_k, self.d_k, copy_bytes) == 0
                        && dtod(new_v, self.d_v, copy_bytes) == 0;
                    if ok {
                        if let Some(ctx_sync) = self.engine.cu_ctx_sync {
                            ctx_sync() == 0
                        } else if let Some(sync) = self.engine.cu_stream_sync {
                            sync(0) == 0
                        } else {
                            true
                        }
                    } else {
                        false
                    }
                } else {
                    if let Some(sync) = self.engine.cu_stream_sync {
                        if self.engine.stream != 0 {
                            let _ = sync(self.engine.stream);
                        }
                    }
                    let mut tmp = vec![0u8; copy_bytes];
                    (self.engine.cu_memcpy_dtoh)(tmp.as_mut_ptr() as *mut c_void, self.d_k, copy_bytes) == 0
                        && (self.engine.cu_memcpy_htod)(new_k, tmp.as_ptr() as *const c_void, copy_bytes) == 0
                        && (self.engine.cu_memcpy_dtoh)(tmp.as_mut_ptr() as *mut c_void, self.d_v, copy_bytes) == 0
                        && (self.engine.cu_memcpy_htod)(new_v, tmp.as_ptr() as *const c_void, copy_bytes) == 0
                };
                if !ok_v {
                    let _ = (self.engine.cu_mem_free)(new_k);
                    let _ = (self.engine.cu_mem_free)(new_v);
                    return false;
                }
            }
            if self.d_k != 0 {
                let _ = (self.engine.cu_mem_free)(self.d_k);
            }
            if self.d_v != 0 {
                let _ = (self.engine.cu_mem_free)(self.d_v);
            }
            self.engine
                .offloaded_bytes
                .fetch_sub(self.byte_len, Ordering::Relaxed);
            self.engine
                .offloaded_bytes
                .fetch_add(new_total_bytes, Ordering::Relaxed);
            self.d_k = new_k;
            self.d_v = new_v;
            self.cap_tokens = new_cap;
            self.byte_len = new_total_bytes;
            true
        }
    }

    pub fn sync_from_cpu_f32(&mut self, k_f32: &[f32], v_f32: &[f32]) -> bool {
        if self.kv_dim == 0 {
            return false;
        }
        let n_tok = k_f32.len() / self.kv_dim;
        if n_tok == 0 {
            self.len_tokens = 0;
            return true;
        }
        if !self.ensure_capacity(n_tok) {
            return false;
        }
        let elems = n_tok * self.kv_dim;
        let mut k16 = Vec::with_capacity(elems);
        let mut v16 = Vec::with_capacity(elems);
        for &val in &k_f32[..elems] {
            k16.push(f32_to_f16_bits_cpu(val));
        }
        for &val in &v_f32[..elems] {
            v16.push(f32_to_f16_bits_cpu(val));
        }
        let bytes = elems * 2;
        unsafe {
            if !self.engine.ensure_ctx_current() {
                return false;
            }
            if let Some(sync) = self.engine.cu_stream_sync {
                if self.engine.stream != 0 {
                    let _ = sync(self.engine.stream);
                }
            }
            let ok = (self.engine.cu_memcpy_htod)(self.d_k, k16.as_ptr() as *const c_void, bytes) == 0
                && (self.engine.cu_memcpy_htod)(self.d_v, v16.as_ptr() as *const c_void, bytes) == 0;
            if ok {
                if let Some(ctx_sync) = self.engine.cu_ctx_sync {
                    let _ = ctx_sync();
                }
                self.len_tokens = n_tok;
            }
            ok
        }
    }

    /// Null-konverterings opplasting fra FP16 (`Vec<u16>`) CPU KV-cache rett til GPU FP16 KV-cache!
    pub fn sync_from_cpu_f16(&mut self, k_f16: &[u16], v_f16: &[u16]) -> bool {
        if self.kv_dim == 0 {
            return false;
        }
        let n_tok = k_f16.len() / self.kv_dim;
        if n_tok == 0 {
            self.len_tokens = 0;
            return true;
        }
        if !self.ensure_capacity(n_tok) {
            return false;
        }
        let bytes = n_tok * self.kv_dim * 2;
        unsafe {
            if !self.engine.ensure_ctx_current() {
                return false;
            }
            if let Some(sync) = self.engine.cu_stream_sync {
                if self.engine.stream != 0 {
                    let _ = sync(self.engine.stream);
                }
            }
            let ok = (self.engine.cu_memcpy_htod)(self.d_k, k_f16.as_ptr() as *const c_void, bytes) == 0
                && (self.engine.cu_memcpy_htod)(self.d_v, v_f16.as_ptr() as *const c_void, bytes) == 0;
            if ok {
                if let Some(ctx_sync) = self.engine.cu_ctx_sync {
                    let _ = ctx_sync();
                }
                self.len_tokens = n_tok;
            }
            ok
        }
    }

    /// Null-konverterings nedlasting av manglende FP16-tokens `[cpu_len..self.len_tokens]` direkte inn i CPU `Vec<u16>`!
    pub fn download_tail_to_cpu_f16(&self, k_cpu: &mut Vec<u16>, v_cpu: &mut Vec<u16>) -> bool {
        if self.kv_dim == 0 || self.d_k == 0 || self.d_v == 0 {
            return true;
        }
        let cpu_tokens = k_cpu.len() / self.kv_dim;
        if self.len_tokens <= cpu_tokens {
            return true;
        }
        let delta_tokens = self.len_tokens - cpu_tokens;
        let elems = delta_tokens * self.kv_dim;
        let bytes = elems * 2;
        let byte_off = (cpu_tokens * self.kv_dim * 2) as u64;
        let old_len = k_cpu.len();
        k_cpu.resize(old_len + elems, 0);
        v_cpu.resize(old_len + elems, 0);
        unsafe {
            if !self.engine.ensure_ctx_current() {
                k_cpu.truncate(old_len);
                v_cpu.truncate(old_len);
                return false;
            }
            if let Some(sync) = self.engine.cu_stream_sync {
                if self.engine.stream != 0 {
                    let _ = sync(self.engine.stream);
                }
            }
            if (self.engine.cu_memcpy_dtoh)(
                k_cpu[old_len..].as_mut_ptr() as *mut c_void,
                self.d_k + byte_off,
                bytes,
            ) != 0
                || (self.engine.cu_memcpy_dtoh)(
                    v_cpu[old_len..].as_mut_ptr() as *mut c_void,
                    self.d_v + byte_off,
                    bytes,
                ) != 0
            {
                k_cpu.truncate(old_len);
                v_cpu.truncate(old_len);
                return false;
            }
        }
        true
    }

    pub fn clear(&mut self) {
        self.len_tokens = 0;
    }

    pub fn truncate(&mut self, keep_tokens: usize) {
        if keep_tokens < self.len_tokens {
            self.len_tokens = keep_tokens;
        }
    }

    /// Laster ned manglende dekodede FP16-tokens `[cpu_len..self.len_tokens]` tilbake til CPU f32 KV-cache
    /// (kjøres kun én gang ved starten av en ny flerturs-prefill eller ved eventuell VRAM-evakuering).
    pub fn download_tail_to_cpu_f32(&self, k_cpu: &mut Vec<f32>, v_cpu: &mut Vec<f32>) -> bool {
        if self.kv_dim == 0 || self.d_k == 0 || self.d_v == 0 {
            return true;
        }
        let cpu_tokens = k_cpu.len() / self.kv_dim;
        if self.len_tokens <= cpu_tokens {
            return true;
        }
        let delta_tokens = self.len_tokens - cpu_tokens;
        let elems = delta_tokens * self.kv_dim;
        let bytes = elems * 2;
        let byte_off = (cpu_tokens * self.kv_dim * 2) as u64;

        let mut k16 = vec![0u16; elems];
        let mut v16 = vec![0u16; elems];
        unsafe {
            if !self.engine.ensure_ctx_current() {
                return false;
            }
            if let Some(sync) = self.engine.cu_stream_sync {
                if self.engine.stream != 0 {
                    let _ = sync(self.engine.stream);
                }
            }
            if (self.engine.cu_memcpy_dtoh)(
                k16.as_mut_ptr() as *mut c_void,
                self.d_k + byte_off,
                bytes,
            ) != 0
                || (self.engine.cu_memcpy_dtoh)(
                    v16.as_mut_ptr() as *mut c_void,
                    self.d_v + byte_off,
                    bytes,
                ) != 0
            {
                return false;
            }
        }
        k_cpu.reserve(elems);
        v_cpu.reserve(elems);
        for &h in &k16 {
            k_cpu.push(f16_bits_to_f32_cpu(h));
        }
        for &h in &v16 {
            v_cpu.push(f16_bits_to_f32_cpu(h));
        }
        true
    }
}

#[inline(always)]
fn f16_bits_to_f32_cpu(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

impl Drop for CudaKvCacheF16 {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.engine.cu_ctx_set_current)(self.engine.ctx);
            if self.d_k != 0 {
                let _ = (self.engine.cu_mem_free)(self.d_k);
                self.d_k = 0;
            }
            if self.d_v != 0 {
                let _ = (self.engine.cu_mem_free)(self.d_v);
                self.d_v = 0;
            }
        }
        if self.byte_len > 0 {
            self.engine
                .offloaded_bytes
                .fetch_sub(self.byte_len, Ordering::Relaxed);
            self.byte_len = 0;
        }
    }
}

#[inline(always)]
fn f32_to_f16_bits_cpu(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00;
        }
        return sign | 0x7C00;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - new_exp);
        return sign | (m as u16);
    }
    let rounded = mant + 0x1000;
    if rounded >= 0x0080_0000 {
        return sign | (((new_exp + 1) as u16) << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

static CUDA_GLOBAL: OnceLock<Option<Arc<CudaEngine>>> = OnceLock::new();

impl CudaEngine {
    pub fn global() -> Option<Arc<CudaEngine>> {
        CUDA_GLOBAL.get_or_init(Self::init_internal).clone()
    }

    fn init_internal() -> Option<Arc<Self>> {
        #[cfg(windows)]
        unsafe {
            let lib = LoadLibraryA(b"nvcuda.dll\0".as_ptr());
            if lib.is_null() {
                return None;
            }

            macro_rules! load_sym {
                ($name:literal, $ty:ty) => {{
                    let p = GetProcAddress(lib, concat!($name, "\0").as_ptr());
                    if p.is_null() {
                        return None;
                    }
                    std::mem::transmute::<*mut c_void, $ty>(p)
                }};
            }
            macro_rules! load_opt_sym {
                ($name:literal, $ty:ty) => {{
                    let p = GetProcAddress(lib, concat!($name, "\0").as_ptr());
                    if p.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute::<*mut c_void, $ty>(p))
                    }
                }};
            }

            let cu_init = load_sym!("cuInit", FnCuInit);
            let cu_device_get = load_sym!("cuDeviceGet", FnCuDeviceGet);
            let cu_device_get_name = load_sym!("cuDeviceGetName", FnCuDeviceGetName);
            let cu_ctx_create = load_sym!("cuCtxCreate_v2", FnCuCtxCreate);
            let cu_ctx_set_current = load_sym!("cuCtxSetCurrent", FnCuCtxSetCurrent);
            let cu_ctx_sync = load_opt_sym!("cuCtxSynchronize", FnCuCtxSynchronize);
            let cu_mem_get_info = load_sym!("cuMemGetInfo_v2", FnCuMemGetInfo);
            let cu_mem_alloc = load_sym!("cuMemAlloc_v2", FnCuMemAlloc);
            let cu_mem_free = load_sym!("cuMemFree_v2", FnCuMemFree);
            let cu_memcpy_htod = load_sym!("cuMemcpyHtoD_v2", FnCuMemcpyHtoD);
            let cu_memcpy_dtoh = load_sym!("cuMemcpyDtoH_v2", FnCuMemcpyDtoH);
            let cu_memcpy_dtod = load_opt_sym!("cuMemcpyDtoD_v2", FnCuMemcpyDtoD);
            let cu_memcpy_dtod_async = load_opt_sym!("cuMemcpyDtoDAsync_v2", FnCuMemcpyDtoDAsync);
            let cu_module_load_data = load_sym!("cuModuleLoadData", FnCuModuleLoadData);
            let cu_module_get_function = load_sym!("cuModuleGetFunction", FnCuModuleGetFunction);
            let cu_launch_kernel = load_sym!("cuLaunchKernel", FnCuLaunchKernel);

            // Valgfrie hurtig-DMA symboler (CUDA stream + pinned host memory + Events + CUDA Graphs)
            let cu_stream_create = load_opt_sym!("cuStreamCreate", FnCuStreamCreate);
            let cu_stream_sync = load_opt_sym!("cuStreamSynchronize", FnCuStreamSynchronize);
            let cu_event_create = load_opt_sym!("cuEventCreate", FnCuEventCreate);
            let cu_event_destroy = load_opt_sym!("cuEventDestroy_v2", FnCuEventDestroy);
            let cu_event_record = load_opt_sym!("cuEventRecord", FnCuEventRecord);
            let cu_event_sync = load_opt_sym!("cuEventSynchronize", FnCuEventSynchronize);
            let cu_event_query = load_opt_sym!("cuEventQuery", FnCuEventQuery);
            let cu_stream_begin_capture =
                load_opt_sym!("cuStreamBeginCapture_v2", FnCuStreamBeginCapture);
            let cu_stream_end_capture =
                load_opt_sym!("cuStreamEndCapture", FnCuStreamEndCapture);
            let cu_graph_instantiate =
                load_opt_sym!("cuGraphInstantiateWithFlags", FnCuGraphInstantiateWithFlags);
            let cu_graph_launch = load_opt_sym!("cuGraphLaunch", FnCuGraphLaunch);
            let cu_graph_exec_destroy = load_opt_sym!("cuGraphExecDestroy", FnCuGraphExecDestroy);
            let cu_graph_destroy = load_opt_sym!("cuGraphDestroy", FnCuGraphDestroy);
            let cu_mem_host_alloc = load_opt_sym!("cuMemHostAlloc", FnCuMemHostAlloc);
            let cu_mem_free_host = load_opt_sym!("cuMemFreeHost", FnCuMemFreeHost);
            let cu_memcpy_htod_async = load_opt_sym!("cuMemcpyHtoDAsync_v2", FnCuMemcpyHtoDAsync);
            let cu_memcpy_dtoh_async = load_opt_sym!("cuMemcpyDtoHAsync_v2", FnCuMemcpyDtoHAsync);

            if cu_init(0) != 0 {
                return None;
            }
            let mut dev = 0i32;
            if cu_device_get(&mut dev, 0) != 0 {
                return None;
            }

            let mut name_buf = [0u8; 128];
            let _ = cu_device_get_name(name_buf.as_mut_ptr(), 128, dev);
            let name_end = name_buf
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(name_buf.len());
            let device_name = String::from_utf8_lossy(&name_buf[..name_end]).to_string();

            let mut ctx = 0usize;
            if cu_ctx_create(&mut ctx, 0, dev) != 0 {
                return None;
            }

            // Bruk standard-synkronisert strøm (flags = 0) slik at strøm-0 HtoD/DtoH alltid er
            // 100 % ordnet mot inferensstrømmen (ingen race conditions mot CU_STREAM_NON_BLOCKING!).
            let mut stream = 0usize;
            if let Some(create_stream) = cu_stream_create {
                if create_stream(&mut stream, 0) != 0 {
                    stream = 0;
                }
            }

            let mut module = 0usize;
            if cu_module_load_data(&mut module, PTX_IMAGE.as_ptr() as *const c_void) != 0 {
                eprintln!("Advarsel: cuModuleLoadData feilet for gguf_kernels.ptx");
                return None;
            }

            let get_fn = |fname: &[u8]| -> Option<usize> {
                let mut f = 0usize;
                if cu_module_get_function(&mut f, module, fname.as_ptr()) == 0 {
                    Some(f)
                } else {
                    None
                }
            };

            let fn_q4k = get_fn(b"matmul_q4k\0")?;
            let fn_q6k = get_fn(b"matmul_q6k\0")?;
            let fn_q5k = get_fn(b"matmul_q5k\0")?;
            let fn_q3k = get_fn(b"matmul_q3k\0")?;
            let fn_q2k = get_fn(b"matmul_q2k\0")?;
            let fn_iq4_xs = get_fn(b"matmul_iq4_xs\0")?;
            let fn_q8_0 = get_fn(b"matmul_q8_0\0")?;
            let fn_q4_0 = get_fn(b"matmul_q4_0\0")?;
            let fn_q4_1 = get_fn(b"matmul_q4_1\0")?;
            let fn_q5_0 = get_fn(b"matmul_q5_0\0")?;
            let fn_q5_1 = get_fn(b"matmul_q5_1\0")?;
            let fn_iq4_nl = get_fn(b"matmul_iq4_nl\0")?;
            let fn_mxfp4 = get_fn(b"matmul_mxfp4\0")?;
            let fn_f16 = get_fn(b"matmul_f16\0")?;
            let fn_bf16 = get_fn(b"matmul_bf16\0")?;
            let fn_f32 = get_fn(b"matmul_f32\0")?;
            let fn_swiglu = get_fn(b"swiglu_f32\0")?;
            let fn_geglu = get_fn(b"geglu_f32\0")?;
            let fn_geglu_split = get_fn(b"geglu_split_f32\0")?;

            let fn_quantize_q8_1 = get_fn(b"quantize_q8_1_f32\0")?;
            let fn_q4_0_q8_1 = get_fn(b"matmul_q4_0_q8_1\0")?;
            let fn_q4_0_q8_1_2row = get_fn(b"matmul_q4_0_q8_1_2row\0")?;
            let fn_q4k_q8_1 = get_fn(b"matmul_q4k_q8_1\0")?;
            let fn_q5k_q8_1 = get_fn(b"matmul_q5k_q8_1\0")?;
            let fn_q6k_q8_1 = get_fn(b"matmul_q6k_q8_1\0")?;
            let fn_q5_1_q8_1 = get_fn(b"matmul_q5_1_q8_1\0")?;
            let fn_q5_0_q8_1 = get_fn(b"matmul_q5_0_q8_1\0")?;
            let fn_q4_1_q8_1 = get_fn(b"matmul_q4_1_q8_1\0")?;
            let fn_q8_0_q8_1 = get_fn(b"matmul_q8_0_q8_1\0")?;
            let fn_mxfp4_q8_1 = get_fn(b"matmul_mxfp4_q8_1\0")?;
            let fn_iq4_xs_q8_1 = get_fn(b"matmul_iq4_xs_q8_1\0")?;

            let fn_q4_0_q8_1_mm = get_fn(b"matmul_q4_0_q8_1_mm\0")?;
            let fn_q4k_q8_1_mm = get_fn(b"matmul_q4k_q8_1_mm\0")?;
            let fn_q6k_q8_1_mm = get_fn(b"matmul_q6k_q8_1_mm\0")?;
            let fn_q5_1_q8_1_mm = get_fn(b"matmul_q5_1_q8_1_mm\0")?;
            let fn_q8_0_q8_1_mm = get_fn(b"matmul_q8_0_q8_1_mm\0")?;

            let fn_rms_norm = get_fn(b"rms_norm_f32\0")?;
            let fn_rope_neox = get_fn(b"rope_neox_f32\0")?;
            let fn_rope_norm = get_fn(b"rope_norm_f32\0")?;
            let fn_kv_append_f16 = get_fn(b"kv_cache_append_f16\0")?;
            let fn_flash_attn_f16 = get_fn(b"flash_decode_attn_f16\0")?;
            let fn_logit_softcap = get_fn(b"logit_softcap_f32\0")?;
            let fn_gemma4_qkv_norm_rope_kv = get_fn(b"gemma4_qkv_norm_rope_kv_f16\0")?;
            let fn_gemma4_qkv_norm_rope_kv_meta = get_fn(b"gemma4_qkv_norm_rope_kv_f16_meta\0")?;
            let fn_flash_attn_f16_meta = get_fn(b"flash_decode_attn_f16_meta\0")?;
            let fn_post_norm_add_norm_q8 = get_fn(b"post_norm_add_rms_norm_q8_1_f32\0")?;
            let fn_post_norm_add2_norm_q8 = get_fn(b"post_norm_add2_rms_norm_q8_1_f32\0")?;
            let fn_q4_0_q8_1_qkv = get_fn(b"matmul_q4_0_q8_1_qkv\0")?;
            let fn_q4k_q8_1_qkv = get_fn(b"matmul_q4k_q8_1_qkv\0")?;
            let fn_q5_1_q8_1_qkv = get_fn(b"matmul_q5_1_q8_1_qkv\0")?;
            let fn_q4_0_q8_1_gate_up_act = get_fn(b"matmul_q4_0_q8_1_gate_up_act\0")?;
            let fn_q4k_q8_1_gate_up_act = get_fn(b"matmul_q4k_q8_1_gate_up_act\0")?;
            let fn_q4_0_q8_1_gate_up_act_q8 = get_fn(b"matmul_q4_0_q8_1_gate_up_act_q8\0")?;
            let fn_q4k_q8_1_gate_up_act_q8 = get_fn(b"matmul_q4k_q8_1_gate_up_act_q8\0")?;
            let fn_q5_1_q8_1_gate_up_act_q8 = get_fn(b"matmul_q5_1_q8_1_gate_up_act_q8\0")?;
            let fn_gemma4_ple_norm_add = get_fn(b"gemma4_ple_norm_add_f32\0")?;
            let fn_gemma4_moe_post_attn_prep = get_fn(b"gemma4_moe_post_attn_prep_f32\0")?;
            let fn_gemma4_moe_router_topk = get_fn(b"gemma4_moe_router_topk_f32\0")?;
            let fn_gemma4_moe_combine_post_norm_q8 =
                get_fn(b"gemma4_moe_combine_post_norm_q8\0")?;
            let fn_moe_gu_q4_0 = get_fn(b"gemma4_moe_gate_up_act_q8_q4_0\0")?;
            let fn_moe_gu_q5_1 = get_fn(b"gemma4_moe_gate_up_act_q8_q5_1\0")?;
            let fn_moe_gu_mxfp4 = get_fn(b"gemma4_moe_gate_up_act_q8_mxfp4\0")?;
            let fn_moe_gu_q8_0 = get_fn(b"gemma4_moe_gate_up_act_q8_q8_0\0")?;
            let fn_moe_gu_q4k = get_fn(b"gemma4_moe_gate_up_act_q8_q4k\0")?;
            let fn_moe_gu_f32 = get_fn(b"gemma4_moe_gate_up_act_f32\0")?;
            let fn_moe_dn_q4_0 = get_fn(b"gemma4_moe_down_acc_q4_0\0")?;
            let fn_moe_dn_q5_1 = get_fn(b"gemma4_moe_down_acc_q5_1\0")?;
            let fn_moe_dn_mxfp4 = get_fn(b"gemma4_moe_down_acc_mxfp4\0")?;
            let fn_moe_dn_q8_0 = get_fn(b"gemma4_moe_down_acc_q8_0\0")?;
            let fn_moe_dn_f32 = get_fn(b"gemma4_moe_down_acc_f32\0")?;
            let fn_logit_softcap_max = get_fn(b"logit_softcap_max_f32\0")?;
            let fn_logit_argmax_reduce = get_fn(b"logit_argmax_reduce_f32\0")?;
            let fn_logit_filter_candidates = get_fn(b"logit_filter_candidates_f32\0")?;

            // Slank initial arbeidsplass (~25 MB inkl. GPU MoE, PLE, Graph-meta & Top-K -> mer VRAM til vekter!)
            let x_cap_bytes = 4 * 1024 * 1024;
            let out_cap_bytes = 8 * 1024 * 1024;
            let inter1_cap_bytes = 4 * 1024 * 1024;
            let inter2_cap_bytes = 4 * 1024 * 1024;
            let q8_cap_bytes = 1 * 1024 * 1024;
            let state_cap_bytes = 256 * 1024;

            let mut d_x = 0u64;
            let mut d_out = 0u64;
            let mut d_inter1 = 0u64;
            let mut d_inter2 = 0u64;
            let mut d_q8 = 0u64;
            let mut d_state_x = 0u64;
            let mut d_norm = 0u64;
            let mut d_q = 0u64;
            let mut d_k = 0u64;
            let mut d_v = 0u64;
            let mut d_attn_out = 0u64;
            let mut d_decode_meta = 0u64;
            let mut d_moe_in = 0u64;
            let mut d_router_in = 0u64;
            let mut d_moe_cur = 0u64;
            let mut d_moe_cpu = 0u64;
            let mut d_q8_moe = 0u64;
            let mut d_q8_exp = 0u64;
            let mut d_exp_f32 = 0u64;
            let mut d_exp_ids = 0u64;
            let mut d_exp_weights = 0u64;
            let mut d_ple_all = 0u64;
            let mut d_tok_meta = 0u64;

            if cu_mem_alloc(&mut d_x, x_cap_bytes) != 0
                || cu_mem_alloc(&mut d_out, out_cap_bytes) != 0
                || cu_mem_alloc(&mut d_inter1, inter1_cap_bytes) != 0
                || cu_mem_alloc(&mut d_inter2, inter2_cap_bytes) != 0
                || cu_mem_alloc(&mut d_q8, q8_cap_bytes) != 0
                || cu_mem_alloc(&mut d_state_x, state_cap_bytes) != 0
                || cu_mem_alloc(&mut d_norm, state_cap_bytes) != 0
                || cu_mem_alloc(&mut d_q, state_cap_bytes) != 0
                || cu_mem_alloc(&mut d_k, state_cap_bytes) != 0
                || cu_mem_alloc(&mut d_v, state_cap_bytes) != 0
                || cu_mem_alloc(&mut d_attn_out, state_cap_bytes) != 0
                || cu_mem_alloc(&mut d_decode_meta, 64) != 0
                || cu_mem_alloc(&mut d_moe_in, state_cap_bytes) != 0
                || cu_mem_alloc(&mut d_router_in, state_cap_bytes) != 0
                || cu_mem_alloc(&mut d_moe_cur, state_cap_bytes) != 0
                || cu_mem_alloc(&mut d_moe_cpu, state_cap_bytes) != 0
                || cu_mem_alloc(&mut d_q8_moe, 256 * 1024) != 0
                || cu_mem_alloc(&mut d_q8_exp, 512 * 1024) != 0
                || cu_mem_alloc(&mut d_exp_f32, 512 * 1024) != 0
                || cu_mem_alloc(&mut d_exp_ids, 256) != 0
                || cu_mem_alloc(&mut d_exp_weights, 256) != 0
                || cu_mem_alloc(&mut d_ple_all, 256 * 1024) != 0
                || cu_mem_alloc(&mut d_tok_meta, 64 * 1024) != 0
            {
                for ptr in [
                    d_x, d_out, d_inter1, d_inter2, d_q8, d_state_x, d_norm, d_q, d_k, d_v,
                    d_attn_out, d_decode_meta, d_moe_in, d_router_in, d_moe_cur, d_moe_cpu,
                    d_q8_moe, d_q8_exp, d_exp_f32, d_exp_ids, d_exp_weights, d_ple_all, d_tok_meta,
                ] {
                    if ptr != 0 {
                        let _ = cu_mem_free(ptr);
                    }
                }
                return None;
            }

            let mut sync_event = 0usize;
            if let Some(ev_create) = cu_event_create {
                if ev_create(&mut sync_event, CU_EVENT_DISABLE_TIMING) != 0 {
                    sync_event = 0;
                }
            }

            // Alloker page-locked pinned host-buffere for lynrask PCIe DMA (8 MB inn / 16 MB ut)
            let mut h_x_pinned: *mut c_void = std::ptr::null_mut();
            let mut h_x_cap_bytes = 0usize;
            let mut h_out_pinned: *mut c_void = std::ptr::null_mut();
            let mut h_out_cap_bytes = 0usize;
            if let Some(host_alloc) = cu_mem_host_alloc {
                let want_x = 8 * 1024 * 1024;
                let want_out = 16 * 1024 * 1024;
                if host_alloc(&mut h_x_pinned, want_x, CU_MEMHOSTALLOC_WRITECOMBINED) == 0
                    && !h_x_pinned.is_null()
                {
                    h_x_cap_bytes = want_x;
                }
                if host_alloc(&mut h_out_pinned, want_out, 0) == 0 && !h_out_pinned.is_null() {
                    h_out_cap_bytes = want_out;
                }
            }

            let dma_mode = if stream != 0
                && !h_x_pinned.is_null()
                && !h_out_pinned.is_null()
                && cu_memcpy_htod_async.is_some()
                && cu_memcpy_dtoh_async.is_some()
                && cu_stream_sync.is_some()
            {
                if cu_stream_begin_capture.is_some() && cu_graph_launch.is_some() {
                    "Pinned Async DMA + CUDA Graphs"
                } else {
                    "Pinned Async DMA"
                }
            } else {
                "Standard DMA"
            };

            println!(
                "CUDA Driver API initialisert på '{}' (70 PTX-kjerner: Super-Fused DP4A Q8_1 + GPU MoE + Split-FFN + Top-K, {})!",
                device_name, dma_mode
            );

            Some(Arc::new(Self {
                device_name,
                ctx,
                stream,
                cu_ctx_set_current,
                cu_ctx_sync,
                cu_mem_get_info,
                cu_mem_alloc,
                cu_mem_free,
                cu_mem_free_host,
                cu_memcpy_htod,
                cu_memcpy_dtoh,
                cu_memcpy_dtod,
                cu_memcpy_dtod_async,
                cu_memcpy_htod_async,
                cu_memcpy_dtoh_async,
                cu_stream_sync,
                cu_event_record,
                cu_event_sync,
                cu_event_query,
                cu_event_destroy,
                cu_stream_begin_capture,
                cu_stream_end_capture,
                cu_graph_instantiate,
                cu_graph_launch,
                cu_graph_exec_destroy,
                cu_graph_destroy,
                cu_launch_kernel,
                fn_q4k,
                fn_q6k,
                fn_q5k,
                fn_q3k,
                fn_q2k,
                fn_iq4_xs,
                fn_q8_0,
                fn_q4_0,
                fn_q4_1,
                fn_q5_0,
                fn_q5_1,
                fn_iq4_nl,
                fn_mxfp4,
                fn_f16,
                fn_bf16,
                fn_f32,
                fn_swiglu,
                fn_geglu,
                fn_geglu_split,
                fn_quantize_q8_1,
                fn_q4_0_q8_1,
                fn_q4_0_q8_1_2row,
                fn_q4k_q8_1,
                fn_q5k_q8_1,
                fn_q6k_q8_1,
                fn_q5_1_q8_1,
                fn_q5_0_q8_1,
                fn_q4_1_q8_1,
                fn_q8_0_q8_1,
                fn_mxfp4_q8_1,
                fn_iq4_xs_q8_1,
                fn_q4_0_q8_1_mm,
                fn_q4k_q8_1_mm,
                fn_q6k_q8_1_mm,
                fn_q5_1_q8_1_mm,
                fn_q8_0_q8_1_mm,
                fn_rms_norm,
                fn_rope_neox,
                fn_rope_norm,
                fn_kv_append_f16,
                fn_flash_attn_f16,
                fn_logit_softcap,
                fn_gemma4_qkv_norm_rope_kv,
                fn_gemma4_qkv_norm_rope_kv_meta,
                fn_flash_attn_f16_meta,
                fn_post_norm_add_norm_q8,
                fn_post_norm_add2_norm_q8,
                fn_q4_0_q8_1_qkv,
                fn_q4k_q8_1_qkv,
                fn_q5_1_q8_1_qkv,
                fn_q4_0_q8_1_gate_up_act,
                fn_q4k_q8_1_gate_up_act,
                fn_q4_0_q8_1_gate_up_act_q8,
                fn_q4k_q8_1_gate_up_act_q8,
                fn_q5_1_q8_1_gate_up_act_q8,
                fn_gemma4_ple_norm_add,
                fn_gemma4_moe_post_attn_prep,
                fn_gemma4_moe_router_topk,
                fn_gemma4_moe_combine_post_norm_q8,
                fn_moe_gu_q4_0,
                fn_moe_gu_q5_1,
                fn_moe_gu_mxfp4,
                fn_moe_gu_q8_0,
                fn_moe_gu_q4k,
                fn_moe_gu_f32,
                fn_moe_dn_q4_0,
                fn_moe_dn_q5_1,
                fn_moe_dn_mxfp4,
                fn_moe_dn_q8_0,
                fn_moe_dn_f32,
                fn_logit_softcap_max,
                fn_logit_argmax_reduce,
                fn_logit_filter_candidates,
                workspace: Mutex::new(CudaWorkspace {
                    d_x,
                    x_cap_bytes,
                    d_out,
                    out_cap_bytes,
                    d_inter1,
                    inter1_cap_bytes,
                    d_inter2,
                    inter2_cap_bytes,
                    d_q8,
                    q8_cap_bytes,
                    d_state_x,
                    d_norm,
                    d_q,
                    d_k,
                    d_v,
                    d_attn_out,
                    state_cap_bytes,
                    d_decode_meta,
                    d_moe_in,
                    d_router_in,
                    d_moe_cur,
                    d_moe_cpu,
                    d_q8_moe,
                    d_q8_exp,
                    d_exp_f32,
                    d_exp_ids,
                    d_exp_weights,
                    d_ple_all,
                    d_tok_meta,
                    sync_event,
                    h_x_pinned,
                    h_x_cap_bytes,
                    h_out_pinned,
                    h_out_cap_bytes,
                    ws_generation: 1,
                }),
                offloaded_bytes: AtomicUsize::new(0),
                offloaded_tensors: AtomicUsize::new(0),
                max_grid_x: AtomicU32::new(16384),
            }))
        }
        #[cfg(not(windows))]
        {
            None
        }
    }

    #[inline(always)]
    pub fn supports_dtype(&self, dtype: GgmlDType) -> bool {
        self.kernel_for_dtype(dtype).is_some()
    }

    #[inline(always)]
    fn kernel_for_dtype(&self, dtype: GgmlDType) -> Option<usize> {
        match dtype {
            GgmlDType::Q4K => Some(self.fn_q4k),
            GgmlDType::Q6K => Some(self.fn_q6k),
            GgmlDType::Q5K => Some(self.fn_q5k),
            GgmlDType::Q3K => Some(self.fn_q3k),
            GgmlDType::Q2K => Some(self.fn_q2k),
            GgmlDType::IQ4XS => Some(self.fn_iq4_xs),
            GgmlDType::Q8_0 => Some(self.fn_q8_0),
            GgmlDType::Q4_0 => Some(self.fn_q4_0),
            GgmlDType::Q4_1 => Some(self.fn_q4_1),
            GgmlDType::Q5_0 => Some(self.fn_q5_0),
            GgmlDType::Q5_1 => Some(self.fn_q5_1),
            GgmlDType::IQ4NL => Some(self.fn_iq4_nl),
            GgmlDType::MXFP4 => Some(self.fn_mxfp4),
            GgmlDType::F16 => Some(self.fn_f16),
            GgmlDType::BF16 => Some(self.fn_bf16),
            GgmlDType::F32 => Some(self.fn_f32),
            _ => None,
        }
    }

    #[inline(always)]
    unsafe fn ensure_ctx_current(&self) -> bool {
        let already = BOUND_CUDA_CTX.with(|c| c.get() == self.ctx);
        if already {
            return true;
        }
        if (self.cu_ctx_set_current)(self.ctx) == 0 {
            BOUND_CUDA_CTX.with(|c| c.set(self.ctx));
            true
        } else {
            false
        }
    }

    #[inline(always)]
    unsafe fn htod_fast(&self, ws: &CudaWorkspace, d_dst: u64, src: &[f32]) -> bool {
        let bytes = src.len() * 4;
        if let (Some(htod_async), true) = (
            self.cu_memcpy_htod_async,
            self.stream != 0 && !ws.h_x_pinned.is_null() && bytes <= ws.h_x_cap_bytes,
        ) {
            std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, ws.h_x_pinned as *mut u8, bytes);
            htod_async(d_dst, ws.h_x_pinned as *const c_void, bytes, self.stream) == 0
        } else {
            (self.cu_memcpy_htod)(d_dst, src.as_ptr() as *const c_void, bytes) == 0
        }
    }

    /// Asynkron HtoD av to etterfølgende f32-slices via pinned staging buffer (kun én sammenhengende kopi).
    #[inline(always)]
    unsafe fn htod_two_slices_fast(
        &self,
        ws: &CudaWorkspace,
        d_dst1: u64,
        src1: &[f32],
        d_dst2: u64,
        src2: &[f32],
    ) -> bool {
        let b1 = src1.len() * 4;
        let b2 = src2.len() * 4;
        let total = b1 + b2;
        if let (Some(htod_async), true) = (
            self.cu_memcpy_htod_async,
            self.stream != 0 && !ws.h_x_pinned.is_null() && total <= ws.h_x_cap_bytes,
        ) {
            let p1 = ws.h_x_pinned as *mut u8;
            let p2 = p1.add(b1);
            std::ptr::copy_nonoverlapping(src1.as_ptr() as *const u8, p1, b1);
            std::ptr::copy_nonoverlapping(src2.as_ptr() as *const u8, p2, b2);
            htod_async(d_dst1, p1 as *const c_void, b1, self.stream) == 0
                && htod_async(d_dst2, p2 as *const c_void, b2, self.stream) == 0
        } else {
            (self.cu_memcpy_htod)(d_dst1, src1.as_ptr() as *const c_void, b1) == 0
                && (self.cu_memcpy_htod)(d_dst2, src2.as_ptr() as *const c_void, b2) == 0
        }
    }

    #[inline(always)]
    unsafe fn dtoh_fast(&self, ws: &CudaWorkspace, dst: &mut [f32], d_src: u64) -> bool {
        let bytes = dst.len() * 4;
        if let (Some(dtoh_async), Some(sync), true) = (
            self.cu_memcpy_dtoh_async,
            self.cu_stream_sync,
            self.stream != 0 && !ws.h_out_pinned.is_null() && bytes <= ws.h_out_cap_bytes,
        ) {
            if dtoh_async(ws.h_out_pinned, d_src, bytes, self.stream) != 0 {
                return false;
            }
            if sync(self.stream) != 0 {
                return false;
            }
            std::ptr::copy_nonoverlapping(ws.h_out_pinned as *const u8, dst.as_mut_ptr() as *mut u8, bytes);
            true
        } else {
            if let Some(sync) = self.cu_stream_sync {
                if self.stream != 0 {
                    let _ = sync(self.stream);
                }
            }
            (self.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, d_src, bytes) == 0
        }
    }

    /// Returnerer hvor mange ekstra bytes som trygt kan allokeres i dedikert GPU VRAM akkurat nå.
    /// Bruker reell fysisk NVML-VRAM når tilgjengelig (unngår dobbelt-fradrag mot Windows WDDM sitt
    /// virtuelle ~1 GB-budsjett i `cuMemGetInfo`), og holder alltid ~520–720 MB ekte fysisk VRAM ledig!
    pub fn safe_allocatable_bytes(&self) -> usize {
        unsafe {
            if !self.ensure_ctx_current() {
                return 0;
            }
            let mut cu_free = 0usize;
            let mut total_vram = 0usize;
            if (self.cu_mem_get_info)(&mut cu_free, &mut total_vram) != 0 {
                return 0;
            }
            let (free_vram, safety_reserve) = if let Some(tel) = query_gpu_telemetry() {
                if tel.vram_total_mb > 0 {
                    let nvml_free = (tel.vram_free_mb as usize) * 1024 * 1024;
                    let nvml_total = (tel.vram_total_mb as usize) * 1024 * 1024;
                    total_vram = total_vram.max(nvml_total);
                    // NVML rapporterer ekte fysisk VRAM -> behold alltid ~560–760 MB dedikert VRAM til GUI + OS + KV-cache!
                    let res = (total_vram / 14).clamp(520 * 1024 * 1024, 760 * 1024 * 1024);
                    (nvml_free, res)
                } else {
                    (cu_free, 220 * 1024 * 1024)
                }
            } else {
                // Uten NVML har Windows WDDM cuMemGetInfo allerede trukket fra OS-budsjettet
                (cu_free, 220 * 1024 * 1024)
            };

            let max_offload_bytes = (total_vram * 92) / 100;
            let current_offloaded = self.offloaded_bytes.load(Ordering::Relaxed);
            let cap_headroom = max_offload_bytes.saturating_sub(current_offloaded);
            let free_headroom = free_vram.saturating_sub(safety_reserve);

            cap_headroom.min(free_headroom)
        }
    }

    /// Sjekker om det er trygt å allokere `bytes` i GPU VRAM uten å overskride sikkerhetsmarginen.
    pub fn can_safely_alloc(&self, bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        self.safe_allocatable_bytes() >= bytes
    }

    /// Sikkerhetssjekk for små, kritiske kjøretidsbuffere (GPU FP16 KV-cache, 1D RMSNorm-vekter og scratch).
    /// Bruker reell fysisk NVML-VRAM med romslig margin (~280–420 MB) for Windows WDDM + OpenGL GUI!
    pub fn can_safely_alloc_runtime(&self, bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        unsafe {
            if !self.ensure_ctx_current() {
                return false;
            }
            let mut cu_free = 0usize;
            let mut total_vram = 0usize;
            if (self.cu_mem_get_info)(&mut cu_free, &mut total_vram) != 0 {
                return false;
            }
            let (free_vram, min_os_floor) = if let Some(tel) = query_gpu_telemetry() {
                if tel.vram_total_mb > 0 {
                    let nvml_free = (tel.vram_free_mb as usize) * 1024 * 1024;
                    let nvml_total = (tel.vram_total_mb as usize) * 1024 * 1024;
                    total_vram = total_vram.max(nvml_total);
                    (
                        nvml_free,
                        (total_vram / 28).clamp(280 * 1024 * 1024, 420 * 1024 * 1024),
                    )
                } else {
                    (cu_free, 192 * 1024 * 1024)
                }
            } else {
                (cu_free, 192 * 1024 * 1024)
            };
            let max_runtime_bytes = (total_vram * 94) / 100;
            let current_offloaded = self.offloaded_bytes.load(Ordering::Relaxed);
            free_vram.saturating_sub(min_os_floor) >= bytes
                && current_offloaded.saturating_add(bytes) <= max_runtime_bytes
        }
    }

    /// Returnerer true dersom GPU VRAM er under reelt minnepress (med hysterese mot oscillasjon).
    pub fn is_vram_under_pressure(&self) -> bool {
        unsafe {
            if !self.ensure_ctx_current() {
                return true;
            }
            let mut cu_free = 0usize;
            let mut total_vram = 0usize;
            if (self.cu_mem_get_info)(&mut cu_free, &mut total_vram) != 0 {
                return true;
            }
            let (free_vram, pressure_floor) = if let Some(tel) = query_gpu_telemetry() {
                if tel.vram_total_mb > 0 {
                    let nvml_free = (tel.vram_free_mb as usize) * 1024 * 1024;
                    let nvml_total = (tel.vram_total_mb as usize) * 1024 * 1024;
                    total_vram = total_vram.max(nvml_total);
                    (
                        nvml_free,
                        (total_vram / 24).clamp(320 * 1024 * 1024, 480 * 1024 * 1024),
                    )
                } else {
                    (cu_free, 160 * 1024 * 1024)
                }
            } else {
                (cu_free, 160 * 1024 * 1024)
            };

            let max_offload_bytes = (total_vram * 93) / 100;
            let current_offloaded = self.offloaded_bytes.load(Ordering::Relaxed);
            free_vram < pressure_floor || current_offloaded > max_offload_bytes
        }
    }

    pub fn try_upload_f32(self: &Arc<Self>, vals: &[f32]) -> Option<Arc<CudaF32Buffer>> {
        if vals.is_empty() {
            return None;
        }
        let byte_len = vals.len() * 4;
        if !self.can_safely_alloc_runtime(byte_len) {
            return None;
        }
        unsafe {
            if !self.ensure_ctx_current() {
                return None;
            }
            let mut d_ptr = 0u64;
            if (self.cu_mem_alloc)(&mut d_ptr, byte_len) != 0 || d_ptr == 0 {
                return None;
            }
            if (self.cu_memcpy_htod)(d_ptr, vals.as_ptr() as *const c_void, byte_len) != 0 {
                let _ = (self.cu_mem_free)(d_ptr);
                return None;
            }
            self.offloaded_bytes.fetch_add(byte_len, Ordering::Relaxed);
            Some(Arc::new(CudaF32Buffer {
                d_ptr,
                len: vals.len(),
                byte_len,
                engine: self.clone(),
            }))
        }
    }

    pub fn try_alloc_kv_cache_f16(
        self: &Arc<Self>,
        kv_dim: usize,
        initial_tokens: usize,
    ) -> Option<CudaKvCacheF16> {
        if kv_dim == 0 {
            return None;
        }
        let cap_tokens = initial_tokens.max(128);
        let side_bytes = cap_tokens * kv_dim * 2;
        let total_bytes = side_bytes * 2;
        if !self.can_safely_alloc_runtime(total_bytes) {
            return None;
        }
        unsafe {
            if !self.ensure_ctx_current() {
                return None;
            }
            let mut d_k = 0u64;
            let mut d_v = 0u64;
            if (self.cu_mem_alloc)(&mut d_k, side_bytes) != 0 || d_k == 0 {
                return None;
            }
            if (self.cu_mem_alloc)(&mut d_v, side_bytes) != 0 || d_v == 0 {
                let _ = (self.cu_mem_free)(d_k);
                return None;
            }
            self.offloaded_bytes.fetch_add(total_bytes, Ordering::Relaxed);
            Some(CudaKvCacheF16 {
                d_k,
                d_v,
                kv_dim,
                cap_tokens,
                len_tokens: 0,
                byte_len: total_bytes,
                engine: self.clone(),
            })
        }
    }

    pub fn try_upload_weight(
        self: &Arc<Self>,
        bytes: &[u8],
        dtype: GgmlDType,
    ) -> Option<Arc<CudaWeightBuffer>> {
        self.kernel_for_dtype(dtype)?;
        if bytes.is_empty() {
            return None;
        }

        if !self.can_safely_alloc(bytes.len()) {
            return None;
        }

        unsafe {
            if !self.ensure_ctx_current() {
                return None;
            }

            let mut d_ptr = 0u64;
            if (self.cu_mem_alloc)(&mut d_ptr, bytes.len()) != 0 || d_ptr == 0 {
                return None;
            }

            if (self.cu_memcpy_htod)(d_ptr, bytes.as_ptr() as *const c_void, bytes.len()) != 0 {
                let _ = (self.cu_mem_free)(d_ptr);
                return None;
            }

            self.offloaded_bytes.fetch_add(bytes.len(), Ordering::Relaxed);
            self.offloaded_tensors.fetch_add(1, Ordering::Relaxed);

            Some(Arc::new(CudaWeightBuffer {
                d_ptr,
                byte_len: bytes.len(),
                dtype,
                engine: self.clone(),
            }))
        }
    }

    #[inline(always)]
    fn q8_1_kernel_for_dtype(&self, dtype: GgmlDType) -> Option<(usize, u32)> {
        match dtype {
            GgmlDType::Q4_0 => Some((self.fn_q4_0_q8_1, 4)),
            GgmlDType::Q4K => Some((self.fn_q4k_q8_1, 2)),
            GgmlDType::Q5K => Some((self.fn_q5k_q8_1, 2)),
            GgmlDType::Q6K => Some((self.fn_q6k_q8_1, 1)),
            GgmlDType::Q5_1 => Some((self.fn_q5_1_q8_1, 4)),
            GgmlDType::Q5_0 => Some((self.fn_q5_0_q8_1, 4)),
            GgmlDType::Q4_1 => Some((self.fn_q4_1_q8_1, 4)),
            GgmlDType::Q8_0 => Some((self.fn_q8_0_q8_1, 4)),
            GgmlDType::MXFP4 => Some((self.fn_mxfp4_q8_1, 4)),
            GgmlDType::IQ4XS => Some((self.fn_iq4_xs_q8_1, 2)),
            _ => None,
        }
    }

    #[inline(always)]
    fn q8_1_mm_kernel_for_dtype(&self, dtype: GgmlDType) -> Option<(usize, u32)> {
        match dtype {
            GgmlDType::Q4_0 => Some((self.fn_q4_0_q8_1_mm, 2)),
            GgmlDType::Q4K => Some((self.fn_q4k_q8_1_mm, 1)),
            GgmlDType::Q6K => Some((self.fn_q6k_q8_1_mm, 1)),
            GgmlDType::Q5_1 => Some((self.fn_q5_1_q8_1_mm, 1)),
            GgmlDType::Q8_0 => Some((self.fn_q8_0_q8_1_mm, 2)),
            _ => None,
        }
    }

    #[inline(always)]
    unsafe fn launch_quantize_q8_1(&self, d_x: u64, d_q8: u64, m: usize, k: usize) -> bool {
        let mut arg_x = d_x;
        let mut arg_y = d_q8;
        let mut arg_k = k as i32;
        let mut params: [*mut c_void; 3] = [
            &mut arg_x as *mut u64 as *mut c_void,
            &mut arg_y as *mut u64 as *mut c_void,
            &mut arg_k as *mut i32 as *mut c_void,
        ];
        let nb = (k as u32) >> 5;
        let grid_x = ((nb + 7) / 8).max(1);
        (self.cu_launch_kernel)(
            self.fn_quantize_q8_1,
            grid_x,
            m as u32,
            1,
            256,
            1,
            1,
            0,
            self.stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ) == 0
    }

    #[inline(always)]
    unsafe fn launch_matmul_q8_1_ptr(
        &self,
        d_w: u64,
        dtype: GgmlDType,
        d_q8: u64,
        d_out: u64,
        n: usize,
        k: usize,
    ) -> bool {
        let (func, rows_per_warp) = if dtype == GgmlDType::Q4_0 && n <= 4096 && k >= 4096 {
            (self.fn_q4_0_q8_1_2row, 2u32)
        } else {
            let Some(pair) = self.q8_1_kernel_for_dtype(dtype) else {
                return false;
            };
            pair
        };
        let mut arg_w = d_w;
        let mut arg_x = d_q8;
        let mut arg_out = d_out;
        let mut arg_n = n as i32;
        let mut arg_k = k as i32;
        let mut params: [*mut c_void; 5] = [
            &mut arg_w as *mut u64 as *mut c_void,
            &mut arg_x as *mut u64 as *mut c_void,
            &mut arg_out as *mut u64 as *mut c_void,
            &mut arg_n as *mut i32 as *mut c_void,
            &mut arg_k as *mut i32 as *mut c_void,
        ];
        // 4 warps/block * rows_per_warp output rows per threadblock!
        let rows_per_blk = 4 * rows_per_warp;
        let needed_blocks = ((n as u32) + rows_per_blk - 1) / rows_per_blk;
        let cap = self.max_grid_x.load(Ordering::Relaxed).max(8);
        let grid_x = needed_blocks.min(cap).max(1);
        (self.cu_launch_kernel)(
            func,
            grid_x,
            1,
            1,
            128,
            1,
            1,
            0,
            self.stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ) == 0
    }

    #[inline(always)]
    unsafe fn launch_matmul_q8_1_mm_ptr(
        &self,
        d_w: u64,
        dtype: GgmlDType,
        d_q8: u64,
        d_out: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> bool {
        let Some((func, rows_per_warp)) = self.q8_1_mm_kernel_for_dtype(dtype) else {
            return false;
        };
        let mut arg_w = d_w;
        let mut arg_x = d_q8;
        let mut arg_out = d_out;
        let mut arg_m = m as i32;
        let mut arg_n = n as i32;
        let mut arg_k = k as i32;
        let mut params: [*mut c_void; 6] = [
            &mut arg_w as *mut u64 as *mut c_void,
            &mut arg_x as *mut u64 as *mut c_void,
            &mut arg_out as *mut u64 as *mut c_void,
            &mut arg_m as *mut i32 as *mut c_void,
            &mut arg_n as *mut i32 as *mut c_void,
            &mut arg_k as *mut i32 as *mut c_void,
        ];
        let rows_per_blk = 4 * rows_per_warp;
        let needed_blocks = ((n as u32) + rows_per_blk - 1) / rows_per_blk;
        let cap = self.max_grid_x.load(Ordering::Relaxed).max(8);
        let grid_x = needed_blocks.min(cap).max(1);
        let grid_y = ((m as u32) + 3) / 4;
        (self.cu_launch_kernel)(
            func,
            grid_x,
            grid_y,
            1,
            128,
            1,
            1,
            0,
            self.stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ) == 0
    }

    #[inline(always)]
    unsafe fn launch_matmul_ptr(
        &self,
        d_w: u64,
        dtype: GgmlDType,
        d_x: u64,
        d_out: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> bool {
        let Some(func) = self.kernel_for_dtype(dtype) else {
            return false;
        };
        let mut arg_w = d_w;
        let mut arg_x = d_x;
        let mut arg_out = d_out;
        let mut arg_m = m as i32;
        let mut arg_n = n as i32;
        let mut arg_k = k as i32;

        let mut params: [*mut c_void; 6] = [
            &mut arg_w as *mut u64 as *mut c_void,
            &mut arg_x as *mut u64 as *mut c_void,
            &mut arg_out as *mut u64 as *mut c_void,
            &mut arg_m as *mut i32 as *mut c_void,
            &mut arg_n as *mut i32 as *mut c_void,
            &mut arg_k as *mut i32 as *mut c_void,
        ];

        let needed_blocks = ((n as u32) + 7) / 8;
        let cap = self.max_grid_x.load(Ordering::Relaxed).max(8);
        let grid_x = needed_blocks.min(cap).max(1);

        (self.cu_launch_kernel)(
            func,
            grid_x,
            m as u32,
            1,
            256,
            1,
            1,
            0,
            self.stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ) == 0
    }

    #[inline(always)]
    unsafe fn launch_matmul_1tok_smart(
        &self,
        d_w: u64,
        dtype: GgmlDType,
        d_x_f32: u64,
        d_q8_ready: Option<u64>,
        d_out: u64,
        n: usize,
        k: usize,
    ) -> bool {
        if let Some(d_q8) = d_q8_ready {
            if self.q8_1_kernel_for_dtype(dtype).is_some() && k % dtype.block_size() == 0 {
                return self.launch_matmul_q8_1_ptr(d_w, dtype, d_q8, d_out, n, k);
            }
        }
        self.launch_matmul_ptr(d_w, dtype, d_x_f32, d_out, 1, n, k)
    }

    #[inline(always)]
    unsafe fn launch_matmul_smart(
        &self,
        d_w: u64,
        dtype: GgmlDType,
        d_x_f32: u64,
        d_q8_ready: Option<u64>,
        d_out: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> bool {
        if let Some(d_q8) = d_q8_ready {
            if k % dtype.block_size() == 0 {
                if m == 1 && self.q8_1_kernel_for_dtype(dtype).is_some() {
                    return self.launch_matmul_q8_1_ptr(d_w, dtype, d_q8, d_out, n, k);
                }
                if m >= 4 && self.q8_1_mm_kernel_for_dtype(dtype).is_some() {
                    return self.launch_matmul_q8_1_mm_ptr(d_w, dtype, d_q8, d_out, m, n, k);
                }
            }
        }
        self.launch_matmul_ptr(d_w, dtype, d_x_f32, d_out, m, n, k)
    }

    #[inline(always)]
    unsafe fn maybe_quantize_q8_for_1tok(
        &self,
        ws: &CudaWorkspace,
        d_x: u64,
        m: usize,
        k: usize,
    ) -> Option<u64> {
        if m == 1 && k % 32 == 0 {
            let need_q8 = (k / 32) * 40;
            if need_q8 <= ws.q8_cap_bytes && self.launch_quantize_q8_1(d_x, ws.d_q8, 1, k) {
                return Some(ws.d_q8);
            }
        }
        None
    }

    #[inline(always)]
    unsafe fn maybe_quantize_q8_for_batch(
        &self,
        ws: &mut CudaWorkspace,
        d_x: u64,
        m: usize,
        k: usize,
    ) -> Option<u64> {
        if (m == 1 || m >= 4) && k % 32 == 0 {
            let need_q8 = m * (k / 32) * 40;
            if need_q8 > ws.q8_cap_bytes {
                const MAX_Q8_BUF: usize = 16 * 1024 * 1024;
                if need_q8 > MAX_Q8_BUF || !self.can_safely_alloc_runtime(need_q8) {
                    return None;
                }
                let mut new_ptr = 0u64;
                if (self.cu_mem_alloc)(&mut new_ptr, need_q8) != 0 || new_ptr == 0 {
                    return None;
                }
                let _ = (self.cu_mem_free)(ws.d_q8);
                ws.d_q8 = new_ptr;
                ws.q8_cap_bytes = need_q8;
                ws.ws_generation = ws.ws_generation.wrapping_add(1);
            }
            if self.launch_quantize_q8_1(d_x, ws.d_q8, m, k) {
                return Some(ws.d_q8);
            }
        }
        None
    }

    #[allow(dead_code)]
    #[inline(always)]
    unsafe fn launch_matmul_raw(
        &self,
        buf: &CudaWeightBuffer,
        d_x: u64,
        d_out: u64,
        m: usize,
        n: usize,
        k: usize,
    ) -> bool {
        self.launch_matmul_ptr(buf.d_ptr, buf.dtype, d_x, d_out, m, n, k)
    }

    unsafe fn ensure_ws_capacity(
        &self,
        ws: &mut CudaWorkspace,
        need_x: usize,
        need_out: usize,
        need_inter1: usize,
        need_inter2: usize,
    ) -> bool {
        const MAX_WS_BUF: usize = 64 * 1024 * 1024;
        if need_x > ws.x_cap_bytes {
            if need_x > MAX_WS_BUF || !self.can_safely_alloc_runtime(need_x) {
                return false;
            }
            let mut new_ptr = 0u64;
            if (self.cu_mem_alloc)(&mut new_ptr, need_x) != 0 || new_ptr == 0 {
                return false;
            }
            let _ = (self.cu_mem_free)(ws.d_x);
            ws.d_x = new_ptr;
            ws.x_cap_bytes = need_x;
            ws.ws_generation = ws.ws_generation.wrapping_add(1);
        }
        if need_out > ws.out_cap_bytes {
            if need_out > MAX_WS_BUF || !self.can_safely_alloc_runtime(need_out) {
                return false;
            }
            let mut new_ptr = 0u64;
            if (self.cu_mem_alloc)(&mut new_ptr, need_out) != 0 || new_ptr == 0 {
                return false;
            }
            let _ = (self.cu_mem_free)(ws.d_out);
            ws.d_out = new_ptr;
            ws.out_cap_bytes = need_out;
            ws.ws_generation = ws.ws_generation.wrapping_add(1);
        }
        if need_inter1 > ws.inter1_cap_bytes {
            if need_inter1 > MAX_WS_BUF || !self.can_safely_alloc_runtime(need_inter1) {
                return false;
            }
            let mut new_ptr = 0u64;
            if (self.cu_mem_alloc)(&mut new_ptr, need_inter1) != 0 || new_ptr == 0 {
                return false;
            }
            let _ = (self.cu_mem_free)(ws.d_inter1);
            ws.d_inter1 = new_ptr;
            ws.inter1_cap_bytes = need_inter1;
            ws.ws_generation = ws.ws_generation.wrapping_add(1);
        }
        if need_inter2 > ws.inter2_cap_bytes {
            if need_inter2 > MAX_WS_BUF || !self.can_safely_alloc_runtime(need_inter2) {
                return false;
            }
            let mut new_ptr = 0u64;
            if (self.cu_mem_alloc)(&mut new_ptr, need_inter2) != 0 || new_ptr == 0 {
                return false;
            }
            let _ = (self.cu_mem_free)(ws.d_inter2);
            ws.d_inter2 = new_ptr;
            ws.inter2_cap_bytes = need_inter2;
            ws.ws_generation = ws.ws_generation.wrapping_add(1);
        }
        true
    }

    pub fn matmul_batched(
        &self,
        buf: &CudaWeightBuffer,
        x: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<Vec<f32>> {
        self.matmul_batched_offset(buf, 0, x, m, n, k)
    }

    pub fn matmul_batched_offset(
        &self,
        buf: &CudaWeightBuffer,
        byte_offset: usize,
        x: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<Vec<f32>> {
        let mut out = vec![0.0f32; m * n];
        if self.matmul_batched_offset_into(buf, byte_offset, x, &mut out, m, n, k) {
            Some(out)
        } else {
            None
        }
    }

    pub fn matmul_batched_offset_into(
        &self,
        buf: &CudaWeightBuffer,
        byte_offset: usize,
        x: &[f32],
        out: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> bool {
        if m == 0 || n == 0 || k == 0 || x.len() < m * k || out.len() < m * n {
            return false;
        }
        let x_bytes = m * k * 4;
        let out_bytes = m * n * 4;

        let mut ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if !self.ensure_ctx_current() {
                return false;
            }
            if !self.ensure_ws_capacity(&mut ws, x_bytes, out_bytes, 0, 0) {
                return false;
            }
            if !self.htod_fast(&ws, ws.d_x, &x[..m * k]) {
                return false;
            }
            let want_q8 = (m == 1 && self.q8_1_kernel_for_dtype(buf.dtype).is_some())
                || (m >= 4 && self.q8_1_mm_kernel_for_dtype(buf.dtype).is_some());
            let d_x_ptr = ws.d_x;
            let d_q8 = if want_q8 {
                self.maybe_quantize_q8_for_batch(&mut ws, d_x_ptr, m, k)
            } else {
                None
            };
            if !self.launch_matmul_smart(
                buf.d_ptr + byte_offset as u64,
                buf.dtype,
                ws.d_x,
                d_q8,
                ws.d_out,
                m,
                n,
                k,
            ) {
                return false;
            }
            self.dtoh_fast(&ws, &mut out[..m * n], ws.d_out)
        }
    }

    /// Kjører flere projeksjoner som deler nøyaktig samme input `x` (f.eks. Q, K, V eller SSM QKV, Gate, Alpha, Beta)
    /// med kun ÉN PCIe-opplasting av `x`, back-to-back kjerner og ÉN samlet pinned DtoH DMA!
    pub fn matmul_group_same_input(
        &self,
        targets: &[(&CudaWeightBuffer, usize)],
        x: &[f32],
        m: usize,
        k: usize,
    ) -> Option<Vec<Vec<f32>>> {
        let x_bytes = m * k * 4;
        let total_n: usize = targets.iter().map(|&(_, n)| n).sum();
        let total_out_bytes = m * total_n * 4;

        let mut ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if !self.ensure_ctx_current() {
                return None;
            }
            if !self.ensure_ws_capacity(&mut ws, x_bytes, total_out_bytes, 0, 0) {
                return None;
            }
            if !self.htod_fast(&ws, ws.d_x, &x[..m * k]) {
                return None;
            }

            let want_q8 = (m == 1
                && targets
                    .iter()
                    .any(|&(b, _)| self.q8_1_kernel_for_dtype(b.dtype).is_some()))
                || (m >= 4
                    && targets
                        .iter()
                        .any(|&(b, _)| self.q8_1_mm_kernel_for_dtype(b.dtype).is_some()));
            let d_x_ptr = ws.d_x;
            let d_q8 = if want_q8 {
                self.maybe_quantize_q8_for_batch(&mut ws, d_x_ptr, m, k)
            } else {
                None
            };

            let mut offset_bytes = 0usize;
            for &(buf, n) in targets {
                let d_out_slice = ws.d_out + (offset_bytes as u64);
                let slice_bytes = m * n * 4;
                if !self.launch_matmul_smart(
                    buf.d_ptr,
                    buf.dtype,
                    ws.d_x,
                    d_q8,
                    d_out_slice,
                    m,
                    n,
                    k,
                ) {
                    return None;
                }
                offset_bytes += slice_bytes;
            }

            let mut results = Vec::with_capacity(targets.len());
            if let (Some(dtoh_async), Some(sync), true) = (
                self.cu_memcpy_dtoh_async,
                self.cu_stream_sync,
                self.stream != 0
                    && !ws.h_out_pinned.is_null()
                    && total_out_bytes <= ws.h_out_cap_bytes,
            ) {
                if dtoh_async(ws.h_out_pinned, ws.d_out, total_out_bytes, self.stream) != 0
                    || sync(self.stream) != 0
                {
                    return None;
                }
                let pinned_f32 =
                    std::slice::from_raw_parts(ws.h_out_pinned as *const f32, m * total_n);
                let mut current_offset = 0usize;
                for &(_, n) in targets {
                    let count = m * n;
                    results.push(pinned_f32[current_offset..current_offset + count].to_vec());
                    current_offset += count;
                }
            } else {
                let mut flat_results = vec![0.0f32; m * total_n];
                if !self.dtoh_fast(&ws, &mut flat_results, ws.d_out) {
                    return None;
                }
                let mut current_offset = 0usize;
                for &(_, n) in targets {
                    let count = m * n;
                    results.push(flat_results[current_offset..current_offset + count].to_vec());
                    current_offset += count;
                }
            }

            Some(results)
        }
    }

    /// Felles implementasjon for fusjonert SwiGLU (Llama/Qwen) og GeGLU (Gemma 2/3/4) FFN på GPU.
    fn ffn_gated_fused_impl(
        &self,
        gate_buf: &CudaWeightBuffer,
        gate_offset: usize,
        up_buf: &CudaWeightBuffer,
        up_offset: usize,
        down_buf: &CudaWeightBuffer,
        down_offset: usize,
        ffn_in: &[f32],
        m: usize,
        n_embd: usize,
        ffn_inter: usize,
        use_gelu: bool,
    ) -> Option<Vec<f32>> {
        let in_bytes = m * n_embd * 4;
        let inter_bytes = m * ffn_inter * 4;
        let out_bytes = m * n_embd * 4;

        let mut ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if !self.ensure_ctx_current() {
                return None;
            }
            if !self.ensure_ws_capacity(&mut ws, in_bytes, out_bytes, inter_bytes, inter_bytes) {
                return None;
            }
            if !self.htod_fast(&ws, ws.d_x, &ffn_in[..m * n_embd]) {
                return None;
            }

            let want_q8_in = (m == 1
                && (self.q8_1_kernel_for_dtype(gate_buf.dtype).is_some()
                    || self.q8_1_kernel_for_dtype(up_buf.dtype).is_some()))
                || (m >= 4
                    && (self.q8_1_mm_kernel_for_dtype(gate_buf.dtype).is_some()
                        || self.q8_1_mm_kernel_for_dtype(up_buf.dtype).is_some()));
            let d_x_ptr = ws.d_x;
            let d_q8_in = if want_q8_in {
                self.maybe_quantize_q8_for_batch(&mut ws, d_x_ptr, m, n_embd)
            } else {
                None
            };

            let ok_g = self.launch_matmul_smart(
                gate_buf.d_ptr + gate_offset as u64,
                gate_buf.dtype,
                ws.d_x,
                d_q8_in,
                ws.d_inter1,
                m,
                ffn_inter,
                n_embd,
            );
            let ok_u = ok_g
                && self.launch_matmul_smart(
                    up_buf.d_ptr + up_offset as u64,
                    up_buf.dtype,
                    ws.d_x,
                    d_q8_in,
                    ws.d_inter2,
                    m,
                    ffn_inter,
                    n_embd,
                );
            if !ok_u {
                return None;
            }

            let mut arg_gate = ws.d_inter1;
            let mut arg_up = ws.d_inter2;
            let mut arg_elems = (m * ffn_inter) as i32;
            let mut act_params: [*mut c_void; 3] = [
                &mut arg_gate as *mut u64 as *mut c_void,
                &mut arg_up as *mut u64 as *mut c_void,
                &mut arg_elems as *mut i32 as *mut c_void,
            ];
            let needed_blocks = (((m * ffn_inter) as u32) + 255) / 256;
            let cap = self.max_grid_x.load(Ordering::Relaxed).max(8);
            let grid_x = needed_blocks.min(cap).max(1);
            let act_fn = if use_gelu { self.fn_geglu } else { self.fn_swiglu };

            if (self.cu_launch_kernel)(
                act_fn,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                act_params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != 0
            {
                return None;
            }

            let want_q8_d = (m == 1 && self.q8_1_kernel_for_dtype(down_buf.dtype).is_some())
                || (m >= 4 && self.q8_1_mm_kernel_for_dtype(down_buf.dtype).is_some());
            let d_inter1_ptr = ws.d_inter1;
            let d_q8_inter = if want_q8_d {
                self.maybe_quantize_q8_for_batch(&mut ws, d_inter1_ptr, m, ffn_inter)
            } else {
                None
            };
            let ok_d = self.launch_matmul_smart(
                down_buf.d_ptr + down_offset as u64,
                down_buf.dtype,
                ws.d_inter1,
                d_q8_inter,
                ws.d_out,
                m,
                n_embd,
                ffn_inter,
            );
            if !ok_d {
                return None;
            }

            let mut out = vec![0.0f32; m * n_embd];
            if !self.dtoh_fast(&ws, &mut out, ws.d_out) {
                return None;
            }
            Some(out)
        }
    }

    pub fn ffn_swiglu_fused(
        &self,
        gate_buf: &CudaWeightBuffer,
        up_buf: &CudaWeightBuffer,
        down_buf: &CudaWeightBuffer,
        ffn_in: &[f32],
        m: usize,
        n_embd: usize,
        ffn_inter: usize,
    ) -> Option<Vec<f32>> {
        self.ffn_gated_fused_impl(
            gate_buf, 0, up_buf, 0, down_buf, 0, ffn_in, m, n_embd, ffn_inter, false,
        )
    }

    pub fn ffn_geglu_fused(
        &self,
        gate_buf: &CudaWeightBuffer,
        up_buf: &CudaWeightBuffer,
        down_buf: &CudaWeightBuffer,
        ffn_in: &[f32],
        m: usize,
        n_embd: usize,
        ffn_inter: usize,
    ) -> Option<Vec<f32>> {
        self.ffn_gated_fused_impl(
            gate_buf, 0, up_buf, 0, down_buf, 0, ffn_in, m, n_embd, ffn_inter, true,
        )
    }

    pub fn ffn_geglu_fused_offset(
        &self,
        gate_buf: &CudaWeightBuffer,
        gate_offset: usize,
        up_buf: &CudaWeightBuffer,
        up_offset: usize,
        down_buf: &CudaWeightBuffer,
        down_offset: usize,
        ffn_in: &[f32],
        m: usize,
        n_embd: usize,
        ffn_inter: usize,
    ) -> Option<Vec<f32>> {
        self.ffn_gated_fused_impl(
            gate_buf,
            gate_offset,
            up_buf,
            up_offset,
            down_buf,
            down_offset,
            ffn_in,
            m,
            n_embd,
            ffn_inter,
            true,
        )
    }

    /// Fusjonert Gemma 4 MoE-ekspert FFN når gate+up er sammenslått i én 3D-tensor (`ffn_gate_up_exps`):
    /// 1) `d_inter1 = x @ W_gate_up_e^T` (`[m, 2*ffn_inter]`)
    /// 2) `d_inter2 = geglu_split(d_inter1)` (`[m, ffn_inter]`)
    /// 3) `d_out = d_inter2 @ W_down_e^T` (`[m, n_embd]`)
    pub fn ffn_geglu_merged_fused_offset(
        &self,
        gate_up_buf: &CudaWeightBuffer,
        gate_up_offset: usize,
        down_buf: &CudaWeightBuffer,
        down_offset: usize,
        ffn_in: &[f32],
        m: usize,
        n_embd: usize,
        ffn_inter: usize,
    ) -> Option<Vec<f32>> {
        let in_bytes = m * n_embd * 4;
        let inter1_bytes = m * (2 * ffn_inter) * 4;
        let inter2_bytes = m * ffn_inter * 4;
        let out_bytes = m * n_embd * 4;

        let mut ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if !self.ensure_ctx_current() {
                return None;
            }
            if !self.ensure_ws_capacity(&mut ws, in_bytes, out_bytes, inter1_bytes, inter2_bytes) {
                return None;
            }
            if !self.htod_fast(&ws, ws.d_x, &ffn_in[..m * n_embd]) {
                return None;
            }
            let want_q8_gu = (m == 1 && self.q8_1_kernel_for_dtype(gate_up_buf.dtype).is_some())
                || (m >= 4 && self.q8_1_mm_kernel_for_dtype(gate_up_buf.dtype).is_some());
            let d_x_ptr = ws.d_x;
            let d_q8_gu = if want_q8_gu {
                self.maybe_quantize_q8_for_batch(&mut ws, d_x_ptr, m, n_embd)
            } else {
                None
            };
            let ok_gu = self.launch_matmul_smart(
                gate_up_buf.d_ptr + gate_up_offset as u64,
                gate_up_buf.dtype,
                ws.d_x,
                d_q8_gu,
                ws.d_inter1,
                m,
                2 * ffn_inter,
                n_embd,
            );
            if !ok_gu {
                return None;
            }

            let mut arg_gu = ws.d_inter1;
            let mut arg_out_act = ws.d_inter2;
            let mut arg_m = m as i32;
            let mut arg_nff = ffn_inter as i32;
            let mut act_params: [*mut c_void; 4] = [
                &mut arg_gu as *mut u64 as *mut c_void,
                &mut arg_out_act as *mut u64 as *mut c_void,
                &mut arg_m as *mut i32 as *mut c_void,
                &mut arg_nff as *mut i32 as *mut c_void,
            ];
            let needed_blocks = (((m * ffn_inter) as u32) + 255) / 256;
            let cap = self.max_grid_x.load(Ordering::Relaxed).max(8);
            let grid_x = needed_blocks.min(cap).max(1);
            if (self.cu_launch_kernel)(
                self.fn_geglu_split,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                act_params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != 0
            {
                return None;
            }

            let want_q8_dn = (m == 1 && self.q8_1_kernel_for_dtype(down_buf.dtype).is_some())
                || (m >= 4 && self.q8_1_mm_kernel_for_dtype(down_buf.dtype).is_some());
            let d_inter2_ptr = ws.d_inter2;
            let d_q8_dn = if want_q8_dn {
                self.maybe_quantize_q8_for_batch(&mut ws, d_inter2_ptr, m, ffn_inter)
            } else {
                None
            };
            let ok_dn = self.launch_matmul_smart(
                down_buf.d_ptr + down_offset as u64,
                down_buf.dtype,
                ws.d_inter2,
                d_q8_dn,
                ws.d_out,
                m,
                n_embd,
                ffn_inter,
            );
            if !ok_dn {
                return None;
            }

            let mut out = vec![0.0f32; m * n_embd];
            if !self.dtoh_fast(&ws, &mut out, ws.d_out) {
                return None;
            }
            Some(out)
        }
    }

    /// Fusjonert Gemma 4 PLE-residual på GPU (`proj(gelu_tanh(inp_gate(x)) * ple_slice)`):
    /// Kjører begge PLE-matrisene + GeGLU i ÉN PCIe-rundtur i stedet for to (sparer 42 syncs/token på E4B!).
    pub fn ple_geglu_fused(
        &self,
        inp_gate_buf: &CudaWeightBuffer,
        proj_buf: &CudaWeightBuffer,
        x: &[f32],
        ple_slice: &[f32],
        m: usize,
        n_embd: usize,
        n_ple: usize,
    ) -> Option<Vec<f32>> {
        let in_bytes = m * n_embd * 4;
        let ple_bytes = m * n_ple * 4;
        let out_bytes = m * n_embd * 4;

        let mut ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if !self.ensure_ctx_current() {
                return None;
            }
            if !self.ensure_ws_capacity(&mut ws, in_bytes, out_bytes, ple_bytes, ple_bytes) {
                return None;
            }
            if !self.htod_two_slices_fast(
                &ws,
                ws.d_x,
                &x[..m * n_embd],
                ws.d_inter2,
                &ple_slice[..m * n_ple],
            ) {
                return None;
            }
            let want_q8_in = (m == 1 && self.q8_1_kernel_for_dtype(inp_gate_buf.dtype).is_some())
                || (m >= 4 && self.q8_1_mm_kernel_for_dtype(inp_gate_buf.dtype).is_some());
            let d_x_ptr = ws.d_x;
            let d_q8_in = if want_q8_in {
                self.maybe_quantize_q8_for_batch(&mut ws, d_x_ptr, m, n_embd)
            } else {
                None
            };
            let ok_in = self.launch_matmul_smart(
                inp_gate_buf.d_ptr,
                inp_gate_buf.dtype,
                ws.d_x,
                d_q8_in,
                ws.d_inter1,
                m,
                n_ple,
                n_embd,
            );
            if !ok_in {
                return None;
            }
            let mut arg_gate = ws.d_inter1;
            let mut arg_up = ws.d_inter2;
            let mut arg_elems = (m * n_ple) as i32;
            let mut act_params: [*mut c_void; 3] = [
                &mut arg_gate as *mut u64 as *mut c_void,
                &mut arg_up as *mut u64 as *mut c_void,
                &mut arg_elems as *mut i32 as *mut c_void,
            ];
            let needed_blocks = (((m * n_ple) as u32) + 255) / 256;
            let cap = self.max_grid_x.load(Ordering::Relaxed).max(8);
            let grid_x = needed_blocks.min(cap).max(1);
            if (self.cu_launch_kernel)(
                self.fn_geglu,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                act_params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != 0
            {
                return None;
            }
            let want_q8_pr = (m == 1 && self.q8_1_kernel_for_dtype(proj_buf.dtype).is_some())
                || (m >= 4 && self.q8_1_mm_kernel_for_dtype(proj_buf.dtype).is_some());
            let d_inter1_ptr = ws.d_inter1;
            let d_q8_pr = if want_q8_pr {
                self.maybe_quantize_q8_for_batch(&mut ws, d_inter1_ptr, m, n_ple)
            } else {
                None
            };
            let ok_pr = self.launch_matmul_smart(
                proj_buf.d_ptr,
                proj_buf.dtype,
                ws.d_inter1,
                d_q8_pr,
                ws.d_out,
                m,
                n_embd,
                n_ple,
            );
            if !ok_pr {
                return None;
            }
            let mut out = vec![0.0f32; m * n_embd];
            if !self.dtoh_fast(&ws, &mut out, ws.d_out) {
                return None;
            }
            Some(out)
        }
    }

    #[inline(always)]
    unsafe fn queue_dtoh_async_job<'a>(
        &'a self,
        ws: MutexGuard<'a, CudaWorkspace>,
        out_elems: usize,
    ) -> Option<AsyncGpuJob<'a>> {
        let out_bytes = out_elems * 4;
        if let (Some(dtoh_async), Some(_sync), true) = (
            self.cu_memcpy_dtoh_async,
            self.cu_stream_sync,
            self.stream != 0 && !ws.h_out_pinned.is_null() && out_bytes <= ws.h_out_cap_bytes,
        ) {
            if dtoh_async(ws.h_out_pinned, ws.d_out, out_bytes, self.stream) != 0 {
                return None;
            }
            Some(AsyncGpuJob {
                engine: self,
                ws,
                out_elems,
                in_flight: true,
                fallback_result: None,
            })
        } else {
            let mut out = vec![0.0f32; out_elems];
            if !self.dtoh_fast(&ws, &mut out, ws.d_out) {
                return None;
            }
            Some(AsyncGpuJob {
                engine: self,
                ws,
                out_elems,
                in_flight: false,
                fallback_result: Some(out),
            })
        }
    }

    /// Starter en ikke-blokkerende GPU-matmul (for ekte GPU+CPU-overlapp på delte grenselag!).
    #[allow(dead_code)]
    pub fn begin_matmul_async<'a>(
        &'a self,
        buf: &CudaWeightBuffer,
        x: &[f32],
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<AsyncGpuJob<'a>> {
        if m == 0 || n == 0 || k == 0 || x.len() < m * k {
            return None;
        }
        let x_bytes = m * k * 4;
        let out_elems = m * n;
        let out_bytes = out_elems * 4;

        let mut ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if !self.ensure_ctx_current() {
                return None;
            }
            if !self.ensure_ws_capacity(&mut ws, x_bytes, out_bytes, 0, 0) {
                return None;
            }
            if !self.htod_fast(&ws, ws.d_x, &x[..m * k]) {
                return None;
            }
            if !self.launch_matmul_raw(buf, ws.d_x, ws.d_out, m, n, k) {
                return None;
            }
            self.queue_dtoh_async_job(ws, out_elems)
        }
    }

    /// Starter en ikke-blokkerende samlet GPU-kjøring for flere projeksjoner på samme input `x`
    /// (brukes f.eks. når Q er på GPU og K/V er på CPU på et grenselag).
    pub fn begin_matmul_group_async<'a>(
        &'a self,
        targets: &[(&CudaWeightBuffer, usize)],
        x: &[f32],
        m: usize,
        k: usize,
    ) -> Option<AsyncGpuJob<'a>> {
        if targets.is_empty() || m == 0 || k == 0 || x.len() < m * k {
            return None;
        }
        let x_bytes = m * k * 4;
        let total_n: usize = targets.iter().map(|&(_, n)| n).sum();
        let out_elems = m * total_n;
        let out_bytes = out_elems * 4;

        let mut ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if !self.ensure_ctx_current() {
                return None;
            }
            if !self.ensure_ws_capacity(&mut ws, x_bytes, out_bytes, 0, 0) {
                return None;
            }
            if !self.htod_fast(&ws, ws.d_x, &x[..m * k]) {
                return None;
            }
            let want_q8 = (m == 1
                && targets
                    .iter()
                    .any(|&(b, _)| self.q8_1_kernel_for_dtype(b.dtype).is_some()))
                || (m >= 4
                    && targets
                        .iter()
                        .any(|&(b, _)| self.q8_1_mm_kernel_for_dtype(b.dtype).is_some()));
            let d_x_ptr = ws.d_x;
            let d_q8 = if want_q8 {
                self.maybe_quantize_q8_for_batch(&mut ws, d_x_ptr, m, k)
            } else {
                None
            };
            let mut offset_bytes = 0usize;
            for &(buf, n) in targets {
                let ok = self.launch_matmul_smart(
                    buf.d_ptr,
                    buf.dtype,
                    ws.d_x,
                    d_q8,
                    ws.d_out + offset_bytes as u64,
                    m,
                    n,
                    k,
                );
                if !ok {
                    return None;
                }
                offset_bytes += m * n * 4;
            }
            self.queue_dtoh_async_job(ws, out_elems)
        }
    }

    /// Starter Gemma 4 MoE Shared Dense MLP + eventuelle GPU-bosatte eksperter i ÉN asynkron CUDA-batch!
    /// Returnerer umiddelbart slik at CPU kan kjøre CPU-bosatte eksperter 100 % parallelt med GPU!
    /// Output-layout i resultatet:
    /// - Hvis `shared_mlp.is_some()`: først `n_embd` floats for `cur_mlp`, deretter `k_gpu * n_embd` floats for hver GPU-ekspert.
    /// - Ellers: `k_gpu * n_embd` floats for hver GPU-ekspert.
    pub fn begin_gemma4_moe_gpu_async<'a>(
        &'a self,
        shared_mlp: Option<(
            &CudaWeightBuffer,
            &CudaWeightBuffer,
            &CudaWeightBuffer,
            usize,
            &[f32],
        )>,
        moe_in: &[f32],
        gpu_experts: Gemma4GpuExpertBatch<'_>,
        n_embd: usize,
        n_ff_exp: usize,
    ) -> Option<AsyncGpuJob<'a>> {
        let k_gpu = gpu_experts.len();
        let has_shared = shared_mlp.is_some();
        if !has_shared && k_gpu == 0 {
            return None;
        }

        let need_x = ((if has_shared { 1 } else { 0 }) + (if k_gpu > 0 { 1 } else { 0 }))
            * n_embd
            * 4;
        let out_vecs = (if has_shared { 1 } else { 0 }) + k_gpu;
        let out_elems = out_vecs * n_embd;
        let need_out = out_elems * 4;

        let shared_inter = shared_mlp.map(|s| s.3).unwrap_or(0);
        let exp_inter1 = match gpu_experts {
            Gemma4GpuExpertBatch::None => 0,
            Gemma4GpuExpertBatch::Merged { .. } => 2 * n_ff_exp,
            Gemma4GpuExpertBatch::Separate { .. } => n_ff_exp,
        };
        let need_inter1 = shared_inter.max(exp_inter1) * 4;
        let need_inter2 = shared_inter.max(n_ff_exp) * 4;

        let mut ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if !self.ensure_ctx_current() {
                return None;
            }
            if !self.ensure_ws_capacity(&mut ws, need_x, need_out, need_inter1, need_inter2) {
                return None;
            }

            let d_x_mlp = ws.d_x;
            let d_x_moe = if has_shared {
                ws.d_x + (n_embd * 4) as u64
            } else {
                ws.d_x
            };

            match (shared_mlp, k_gpu > 0) {
                (Some((_, _, _, _, mlp_in)), true) => {
                    if !self.htod_two_slices_fast(
                        &ws,
                        d_x_mlp,
                        &mlp_in[..n_embd],
                        d_x_moe,
                        &moe_in[..n_embd],
                    ) {
                        return None;
                    }
                }
                (Some((_, _, _, _, mlp_in)), false) => {
                    if !self.htod_fast(&ws, d_x_mlp, &mlp_in[..n_embd]) {
                        return None;
                    }
                }
                (None, true) => {
                    if !self.htod_fast(&ws, d_x_moe, &moe_in[..n_embd]) {
                        return None;
                    }
                }
                (None, false) => return None,
            }

            let cap = self.max_grid_x.load(Ordering::Relaxed).max(8);
            let mut out_offset_bytes = 0u64;

            // 1. Kjør Shared Dense GeGLU MLP på GPU (med DP4A Q8_1)
            if let Some((g_buf, u_buf, d_buf, ffn_inter, _)) = shared_mlp {
                let d_q8_s = self.maybe_quantize_q8_for_1tok(&ws, d_x_mlp, 1, n_embd);
                if !self.launch_matmul_1tok_smart(
                    g_buf.d_ptr,
                    g_buf.dtype,
                    d_x_mlp,
                    d_q8_s,
                    ws.d_inter1,
                    ffn_inter,
                    n_embd,
                ) || !self.launch_matmul_1tok_smart(
                    u_buf.d_ptr,
                    u_buf.dtype,
                    d_x_mlp,
                    d_q8_s,
                    ws.d_inter2,
                    ffn_inter,
                    n_embd,
                ) {
                    return None;
                }
                let mut arg_gate = ws.d_inter1;
                let mut arg_up = ws.d_inter2;
                let mut arg_elems = ffn_inter as i32;
                let mut act_params: [*mut c_void; 3] = [
                    &mut arg_gate as *mut u64 as *mut c_void,
                    &mut arg_up as *mut u64 as *mut c_void,
                    &mut arg_elems as *mut i32 as *mut c_void,
                ];
                let grid_x = (((ffn_inter as u32) + 255) / 256).min(cap).max(1);
                if (self.cu_launch_kernel)(
                    self.fn_geglu,
                    grid_x,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream,
                    act_params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != 0
                {
                    return None;
                }
                let d_q8_dn = self.maybe_quantize_q8_for_1tok(&ws, ws.d_inter1, 1, ffn_inter);
                if !self.launch_matmul_1tok_smart(
                    d_buf.d_ptr,
                    d_buf.dtype,
                    ws.d_inter1,
                    d_q8_dn,
                    ws.d_out + out_offset_bytes,
                    n_embd,
                    ffn_inter,
                ) {
                    return None;
                }
                out_offset_bytes += (n_embd * 4) as u64;
            }

            // 2. Kjør alle GPU-bosatte MoE-eksperter back-to-back på samme strøm (med DP4A Q8_1!)
            // Kvantiser d_x_moe ÉN gang til første halvdel av d_q8, og bruk andre halvdel til ekspert-down!
            let moe_q8_bytes = (n_embd / 32) * 40;
            let exp_dn_q8_bytes = (n_ff_exp / 32) * 40;
            let d_q8_moe = if k_gpu > 0
                && n_embd % 32 == 0
                && moe_q8_bytes + exp_dn_q8_bytes <= ws.q8_cap_bytes
                && self.launch_quantize_q8_1(d_x_moe, ws.d_q8, 1, n_embd)
            {
                Some(ws.d_q8)
            } else {
                None
            };
            let d_q8_exp_dn_slot = ws.d_q8 + moe_q8_bytes as u64;

            match gpu_experts {
                Gemma4GpuExpertBatch::None => {}
                Gemma4GpuExpertBatch::Merged {
                    gate_up_buf,
                    down_buf,
                    offsets,
                } => {
                    let grid_x = (((n_ff_exp as u32) + 255) / 256).min(cap).max(1);
                    for &(gu_off, dn_off) in offsets {
                        if !self.launch_matmul_1tok_smart(
                            gate_up_buf.d_ptr + gu_off as u64,
                            gate_up_buf.dtype,
                            d_x_moe,
                            d_q8_moe,
                            ws.d_inter1,
                            2 * n_ff_exp,
                            n_embd,
                        ) {
                            return None;
                        }
                        let mut arg_gu = ws.d_inter1;
                        let mut arg_out_act = ws.d_inter2;
                        let mut arg_m = 1i32;
                        let mut arg_nff = n_ff_exp as i32;
                        let mut act_params: [*mut c_void; 4] = [
                            &mut arg_gu as *mut u64 as *mut c_void,
                            &mut arg_out_act as *mut u64 as *mut c_void,
                            &mut arg_m as *mut i32 as *mut c_void,
                            &mut arg_nff as *mut i32 as *mut c_void,
                        ];
                        if (self.cu_launch_kernel)(
                            self.fn_geglu_split,
                            grid_x,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            self.stream,
                            act_params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ) != 0
                        {
                            return None;
                        }
                        let d_q8_dn = if d_q8_moe.is_some()
                            && n_ff_exp % 32 == 0
                            && self.q8_1_kernel_for_dtype(down_buf.dtype).is_some()
                            && self.launch_quantize_q8_1(ws.d_inter2, d_q8_exp_dn_slot, 1, n_ff_exp)
                        {
                            Some(d_q8_exp_dn_slot)
                        } else {
                            None
                        };
                        if !self.launch_matmul_1tok_smart(
                            down_buf.d_ptr + dn_off as u64,
                            down_buf.dtype,
                            ws.d_inter2,
                            d_q8_dn,
                            ws.d_out + out_offset_bytes,
                            n_embd,
                            n_ff_exp,
                        ) {
                            return None;
                        }
                        out_offset_bytes += (n_embd * 4) as u64;
                    }
                }
                Gemma4GpuExpertBatch::Separate {
                    gate_buf,
                    up_buf,
                    down_buf,
                    offsets,
                } => {
                    let grid_x = (((n_ff_exp as u32) + 255) / 256).min(cap).max(1);
                    for &(g_off, u_off, d_off) in offsets {
                        if !self.launch_matmul_1tok_smart(
                            gate_buf.d_ptr + g_off as u64,
                            gate_buf.dtype,
                            d_x_moe,
                            d_q8_moe,
                            ws.d_inter1,
                            n_ff_exp,
                            n_embd,
                        ) || !self.launch_matmul_1tok_smart(
                            up_buf.d_ptr + u_off as u64,
                            up_buf.dtype,
                            d_x_moe,
                            d_q8_moe,
                            ws.d_inter2,
                            n_ff_exp,
                            n_embd,
                        ) {
                            return None;
                        }
                        let mut arg_gate = ws.d_inter1;
                        let mut arg_up = ws.d_inter2;
                        let mut arg_elems = n_ff_exp as i32;
                        let mut act_params: [*mut c_void; 3] = [
                            &mut arg_gate as *mut u64 as *mut c_void,
                            &mut arg_up as *mut u64 as *mut c_void,
                            &mut arg_elems as *mut i32 as *mut c_void,
                        ];
                        if (self.cu_launch_kernel)(
                            self.fn_geglu,
                            grid_x,
                            1,
                            1,
                            256,
                            1,
                            1,
                            0,
                            self.stream,
                            act_params.as_mut_ptr(),
                            std::ptr::null_mut(),
                        ) != 0
                        {
                            return None;
                        }
                        let d_q8_dn = if d_q8_moe.is_some()
                            && n_ff_exp % 32 == 0
                            && self.q8_1_kernel_for_dtype(down_buf.dtype).is_some()
                            && self.launch_quantize_q8_1(ws.d_inter1, d_q8_exp_dn_slot, 1, n_ff_exp)
                        {
                            Some(d_q8_exp_dn_slot)
                        } else {
                            None
                        };
                        if !self.launch_matmul_1tok_smart(
                            down_buf.d_ptr + d_off as u64,
                            down_buf.dtype,
                            ws.d_inter1,
                            d_q8_dn,
                            ws.d_out + out_offset_bytes,
                            n_embd,
                            n_ff_exp,
                        ) {
                            return None;
                        }
                        out_offset_bytes += (n_embd * 4) as u64;
                    }
                }
            }

            self.queue_dtoh_async_job(ws, out_elems)
        }
    }
}

pub enum Gemma4GpuExpertBatch<'a> {
    None,
    Merged {
        gate_up_buf: &'a CudaWeightBuffer,
        down_buf: &'a CudaWeightBuffer,
        offsets: &'a [(usize, usize)],
    },
    Separate {
        gate_buf: &'a CudaWeightBuffer,
        up_buf: &'a CudaWeightBuffer,
        down_buf: &'a CudaWeightBuffer,
        offsets: &'a [(usize, usize, usize)],
    },
}

impl<'a> Gemma4GpuExpertBatch<'a> {
    fn len(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Merged { offsets, .. } => offsets.len(),
            Self::Separate { offsets, .. } => offsets.len(),
        }
    }
}

/// Asynkron GPU-jobb som lar CPU utføre andre beregninger samtidig mens CUDA-strømmen jobber.
pub struct AsyncGpuJob<'a> {
    engine: &'a CudaEngine,
    ws: MutexGuard<'a, CudaWorkspace>,
    out_elems: usize,
    in_flight: bool,
    fallback_result: Option<Vec<f32>>,
}

impl<'a> AsyncGpuJob<'a> {
    pub fn finish(mut self) -> Option<Vec<f32>> {
        if let Some(res) = self.fallback_result.take() {
            self.in_flight = false;
            return Some(res);
        }
        let mut out = vec![0.0f32; self.out_elems];
        if self.finish_into_inner(&mut out) {
            Some(out)
        } else {
            None
        }
    }

    #[allow(dead_code)]
    pub fn finish_into(mut self, dst: &mut [f32]) -> bool {
        if dst.len() < self.out_elems {
            return false;
        }
        if let Some(res) = self.fallback_result.take() {
            self.in_flight = false;
            dst[..self.out_elems].copy_from_slice(&res[..self.out_elems]);
            return true;
        }
        self.finish_into_inner(dst)
    }

    fn finish_into_inner(&mut self, dst: &mut [f32]) -> bool {
        if !self.in_flight {
            return false;
        }
        self.in_flight = false;
        unsafe {
            if let Some(sync) = self.engine.cu_stream_sync {
                if sync(self.engine.stream) != 0 {
                    return false;
                }
            }
            std::ptr::copy_nonoverlapping(
                self.ws.h_out_pinned as *const u8,
                dst.as_mut_ptr() as *mut u8,
                self.out_elems * 4,
            );
            true
        }
    }
}

impl<'a> Drop for AsyncGpuJob<'a> {
    fn drop(&mut self) {
        if self.in_flight {
            self.in_flight = false;
            unsafe {
                if let Some(sync) = self.engine.cu_stream_sync {
                    let _ = sync(self.engine.stream);
                }
            }
        }
    }
}

// ============================================================================
// GPU-RESIDENT ZERO-SYNC DECODE SESSION (0 CPU<->GPU SYNCS MELLOM GPU-LAG!)
// Støtter: Dense, GPU PLE, Parallel Hybrid Split-FFN, GPU/Hybrid MoE, CUDA Graphs & GPU Top-K!
// ============================================================================

pub enum Gemma4GpuPleArg<'a> {
    HostSlice {
        inp_gate: &'a CudaWeightBuffer,
        proj: &'a CudaWeightBuffer,
        post_norm: &'a CudaF32Buffer,
        ple_slice: &'a [f32],
        n_ple: usize,
    },
    GpuPrecomputed {
        inp_gate: &'a CudaWeightBuffer,
        proj: &'a CudaWeightBuffer,
        post_norm: &'a CudaF32Buffer,
        layer_idx: usize,
        n_ple: usize,
    },
}

pub struct Gemma4GpuPleSetupArgs<'a> {
    pub per_layer_model_proj: &'a CudaWeightBuffer,
    pub per_layer_proj_norm: &'a CudaF32Buffer,
    pub n_embd: usize,
    pub n_layers: usize,
    pub n_ple: usize,
    pub rms_eps: f32,
}

pub struct Gemma4GpuLayerArgs<'a> {
    pub n_embd: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub pos: usize,
    pub is_swa: bool,
    pub has_kv: bool,
    pub start_t: usize,
    pub end_t: usize,
    pub layer_output_scale: f32,
    pub attn_norm: &'a CudaF32Buffer,
    pub attn_qkv: Option<&'a CudaWeightBuffer>,
    pub attn_q: Option<&'a CudaWeightBuffer>,
    pub attn_k: Option<&'a CudaWeightBuffer>,
    pub attn_v: Option<&'a CudaWeightBuffer>,
    pub attn_q_norm: &'a CudaF32Buffer,
    pub attn_k_norm: Option<&'a CudaF32Buffer>,
    pub rope_freqs: Option<&'a CudaF32Buffer>,
    pub attn_output: &'a CudaWeightBuffer,
    pub attn_post_norm: &'a CudaF32Buffer,
    pub ffn_norm: &'a CudaF32Buffer,
    pub ffn_gate: &'a CudaWeightBuffer,
    pub ffn_up: &'a CudaWeightBuffer,
    pub ffn_down: &'a CudaWeightBuffer,
    pub ffn_inter: usize,
    pub ffn_post_norm: &'a CudaF32Buffer,
    pub ple: Option<Gemma4GpuPleArg<'a>>,
    pub next_attn_norm: Option<&'a CudaF32Buffer>,
}

/// Argumenter for Parallell Hybrid Split-FFN (GPU Attention + samtidig GPU/CPU Split-FFN per lag!)
pub struct Gemma4GpuSplitFfnArgs<'a> {
    pub n_embd: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub pos: usize,
    pub has_kv: bool,
    pub start_t: usize,
    pub end_t: usize,
    pub layer_output_scale: f32,
    pub attn_norm: &'a CudaF32Buffer,
    pub attn_qkv: Option<&'a CudaWeightBuffer>,
    pub attn_q: Option<&'a CudaWeightBuffer>,
    pub attn_k: Option<&'a CudaWeightBuffer>,
    pub attn_v: Option<&'a CudaWeightBuffer>,
    pub attn_q_norm: &'a CudaF32Buffer,
    pub attn_k_norm: Option<&'a CudaF32Buffer>,
    pub rope_freqs: Option<&'a CudaF32Buffer>,
    pub attn_output: &'a CudaWeightBuffer,
    pub attn_post_norm: &'a CudaF32Buffer,
    pub ffn_norm: &'a CudaF32Buffer,
    /// `Some((gate_gpu, up_gpu, down_gpu, gpu_inter))` eller `None` hvis 100 % av FFN kjører på CPU
    pub gpu_ffn: Option<(
        &'a CudaWeightBuffer,
        &'a CudaWeightBuffer,
        &'a CudaWeightBuffer,
        usize,
    )>,
    pub ffn_post_norm: &'a CudaF32Buffer,
    pub ple: Option<Gemma4GpuPleArg<'a>>,
    pub next_attn_norm: Option<&'a CudaF32Buffer>,
}

pub enum Gemma4GpuMoeExps<'a> {
    None,
    Merged {
        gate_up: &'a CudaWeightBuffer,
        down: &'a CudaWeightBuffer,
    },
    Separate {
        gate: &'a CudaWeightBuffer,
        up: &'a CudaWeightBuffer,
        down: &'a CudaWeightBuffer,
    },
}

pub struct Gemma4GpuMoeLayerArgs<'a> {
    pub n_embd: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub pos: usize,
    pub is_swa: bool,
    pub has_kv: bool,
    pub start_t: usize,
    pub end_t: usize,
    pub layer_output_scale: f32,
    pub attn_norm: &'a CudaF32Buffer,
    pub attn_qkv: Option<&'a CudaWeightBuffer>,
    pub attn_q: Option<&'a CudaWeightBuffer>,
    pub attn_k: Option<&'a CudaWeightBuffer>,
    pub attn_v: Option<&'a CudaWeightBuffer>,
    pub attn_q_norm: &'a CudaF32Buffer,
    pub attn_k_norm: Option<&'a CudaF32Buffer>,
    pub rope_freqs: Option<&'a CudaF32Buffer>,
    pub attn_output: &'a CudaWeightBuffer,
    pub attn_post_norm: &'a CudaF32Buffer,
    pub ffn_norm: &'a CudaF32Buffer,
    pub ffn_gate: &'a CudaWeightBuffer,
    pub ffn_up: &'a CudaWeightBuffer,
    pub ffn_down: &'a CudaWeightBuffer,
    pub shared_ffn_inter: usize,
    pub ffn_post_norm: &'a CudaF32Buffer,
    pub gate_inp: &'a CudaWeightBuffer,
    pub gate_inp_scale: &'a CudaF32Buffer,
    pub pre_ffw_norm_2: &'a CudaF32Buffer,
    pub post_ffw_norm_1: &'a CudaF32Buffer,
    pub post_ffw_norm_2: &'a CudaF32Buffer,
    pub down_exps_scale: Option<&'a CudaF32Buffer>,
    pub exps: Gemma4GpuMoeExps<'a>,
    pub n_expert: usize,
    pub top_k: usize,
    pub n_ff_exp: usize,
    pub gpu_expert_count: usize,
    pub next_attn_norm: Option<&'a CudaF32Buffer>,
}

pub struct StandardGpuLayerArgs<'a> {
    pub n_embd: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub use_neox_rope: bool,
    pub use_geglu: bool,
    pub rms_eps: f32,
    pub pos: usize,
    pub start_t: usize,
    pub end_t: usize,
    pub attn_scale: f32,
    pub attn_softcap: f32,
    pub attn_norm: &'a CudaF32Buffer,
    pub attn_q: &'a CudaWeightBuffer,
    pub attn_k: &'a CudaWeightBuffer,
    pub attn_v: &'a CudaWeightBuffer,
    pub attn_q_norm: Option<&'a CudaF32Buffer>,
    pub attn_k_norm: Option<&'a CudaF32Buffer>,
    pub attn_output: &'a CudaWeightBuffer,
    pub attn_post_norm: Option<&'a CudaF32Buffer>,
    pub ffn_norm: &'a CudaF32Buffer,
    pub ffn_gate: &'a CudaWeightBuffer,
    pub ffn_up: &'a CudaWeightBuffer,
    pub ffn_down: &'a CudaWeightBuffer,
    pub ffn_inter: usize,
    pub ffn_post_norm: Option<&'a CudaF32Buffer>,
    pub next_attn_norm: Option<&'a CudaF32Buffer>,
}

/// Holder CUDA-arbeidsplassen og kjører vilkårlig mange sammenhengende GPU-lag back-to-back
/// på én strøm med ZERO CPU-synkroniseringer og ZERO PCIe-kopier mellom lagene!
pub struct CudaDecodeSession<'a> {
    engine: &'a CudaEngine,
    ws: MutexGuard<'a, CudaWorkspace>,
    precomputed_attn_norm: bool,
    /// Skrivepeker inn i `ws.h_x_pinned` slik at flere asynkrone HtoD (f.eks. x + 42 PLE-lag)
    /// ALDRI overskriver samme pinned host-minne mens tidligere DMA fortsatt står i kø!
    h_x_write_off: usize,
    needs_sync_on_drop: bool,
    capturing_graph: bool,
}

impl<'a> Drop for CudaDecodeSession<'a> {
    fn drop(&mut self) {
        if self.capturing_graph {
            self.capturing_graph = false;
            unsafe {
                if let Some(end_cap) = self.engine.cu_stream_end_capture {
                    let mut g = 0usize;
                    let _ = end_cap(self.engine.stream, &mut g);
                    if g != 0 {
                        if let Some(destroy_g) = self.engine.cu_graph_destroy {
                            let _ = destroy_g(g);
                        }
                    }
                }
            }
            self.needs_sync_on_drop = false;
            return;
        }
        if self.needs_sync_on_drop {
            self.needs_sync_on_drop = false;
            unsafe {
                if let Some(sync) = self.engine.cu_stream_sync {
                    if self.engine.stream != 0 {
                        let _ = sync(self.engine.stream);
                    }
                }
            }
        }
    }
}

impl CudaEngine {
    pub fn workspace_generation(&self) -> u64 {
        let ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        ws.ws_generation
    }

    pub fn supports_cuda_graphs(&self) -> bool {
        self.stream != 0
            && self.cu_stream_begin_capture.is_some()
            && self.cu_stream_end_capture.is_some()
            && self.cu_graph_instantiate.is_some()
            && self.cu_graph_launch.is_some()
            && self.cu_graph_exec_destroy.is_some()
            && self.cu_graph_destroy.is_some()
            && self.cu_memcpy_htod_async.is_some()
            && self.cu_stream_sync.is_some()
    }

    pub fn supports_moe_gpu_exps(
        &self,
        gu_dtype: GgmlDType,
        down_dtype: GgmlDType,
        n_ff_exp: usize,
        n_embd: usize,
    ) -> bool {
        let gu_ok = match gu_dtype {
            GgmlDType::F32 => true,
            GgmlDType::Q4_0 | GgmlDType::Q5_1 | GgmlDType::MXFP4 | GgmlDType::Q8_0 => {
                n_ff_exp % 32 == 0 && n_embd % 32 == 0
            }
            GgmlDType::Q4K => n_ff_exp % 32 == 0 && n_embd % 256 == 0,
            _ => false,
        };
        let dn_ok = match down_dtype {
            GgmlDType::F32 => true,
            GgmlDType::Q4_0 | GgmlDType::Q5_1 | GgmlDType::MXFP4 | GgmlDType::Q8_0 => {
                n_ff_exp % 32 == 0
            }
            _ => false,
        };
        gu_ok && dn_ok
    }

    /// Starter en GPU-resident 1-token dekodingsøkt ved å laste opp initielt `x` til `d_state_x` ÉN gang.
    pub fn begin_decode_session<'a>(&'a self, x_init: &[f32]) -> Option<CudaDecodeSession<'a>> {
        let x_bytes = x_init.len() * 4;
        let ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        if x_bytes > ws.state_cap_bytes {
            return None;
        }
        unsafe {
            if !self.ensure_ctx_current() {
                return None;
            }
            if !self.htod_fast(&ws, ws.d_state_x, x_init) {
                return None;
            }
        }
        let aligned_off = (x_bytes + 255) & !255;
        Some(CudaDecodeSession {
            engine: self,
            ws,
            precomputed_attn_norm: false,
            h_x_write_off: aligned_off,
            needs_sync_on_drop: true,
            capturing_graph: false,
        })
    }

    /// Starter en CUDA Graph Capture-økt (forhåndssikrer alle bufferkapasiteter FØR `cuStreamBeginCapture_v2`!).
    pub fn begin_graph_capture_session<'a>(
        &'a self,
        min_x_bytes: usize,
        min_out_bytes: usize,
        min_inter_bytes: usize,
    ) -> Option<CudaDecodeSession<'a>> {
        if !self.supports_cuda_graphs() {
            return None;
        }
        let begin_cap = self.cu_stream_begin_capture?;
        let mut ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if !self.ensure_ctx_current() {
                return None;
            }
            if !self.ensure_ws_capacity(
                &mut ws,
                min_x_bytes,
                min_out_bytes,
                min_inter_bytes,
                min_inter_bytes,
            ) {
                return None;
            }
            if let Some(sync) = self.cu_stream_sync {
                if sync(self.stream) != 0 {
                    return None;
                }
            }
            if begin_cap(self.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != 0 {
                return None;
            }
        }
        Some(CudaDecodeSession {
            engine: self,
            ws,
            precomputed_attn_norm: false,
            h_x_write_off: 0,
            needs_sync_on_drop: false,
            capturing_graph: true,
        })
    }

    #[inline(always)]
    unsafe fn upload_graph_inputs_and_launch(
        &self,
        ws: &CudaWorkspace,
        graph: &CudaGraphExecHandle,
        x_init: &[f32],
        meta: [i32; 4],
        tok_ple_row: Option<&[f32]>,
    ) -> bool {
        let launch = match self.cu_graph_launch {
            Some(f) => f,
            None => return false,
        };
        let x_bytes = x_init.len() * 4;
        if x_bytes > ws.state_cap_bytes {
            return false;
        }
        let ple_bytes = tok_ple_row.map(|p| p.len() * 4).unwrap_or(0);
        if ple_bytes > ws.x_cap_bytes {
            return false;
        }
        let off_meta = (x_bytes + 255) & !255;
        let off_ple = (off_meta + 256) & !255;
        let total_staged = off_ple + ple_bytes;

        if let (Some(htod_async), true) = (
            self.cu_memcpy_htod_async,
            self.stream != 0 && !ws.h_x_pinned.is_null() && total_staged <= ws.h_x_cap_bytes,
        ) {
            let base = ws.h_x_pinned as *mut u8;
            std::ptr::copy_nonoverlapping(x_init.as_ptr() as *const u8, base, x_bytes);
            std::ptr::copy_nonoverlapping(meta.as_ptr() as *const u8, base.add(off_meta), 16);
            if htod_async(ws.d_state_x, base as *const c_void, x_bytes, self.stream) != 0
                || htod_async(
                    ws.d_decode_meta,
                    base.add(off_meta) as *const c_void,
                    16,
                    self.stream,
                ) != 0
            {
                return false;
            }
            if let Some(ple) = tok_ple_row {
                std::ptr::copy_nonoverlapping(ple.as_ptr() as *const u8, base.add(off_ple), ple_bytes);
                if htod_async(
                    ws.d_x,
                    base.add(off_ple) as *const c_void,
                    ple_bytes,
                    self.stream,
                ) != 0
                {
                    return false;
                }
            }
        } else {
            if (self.cu_memcpy_htod)(ws.d_state_x, x_init.as_ptr() as *const c_void, x_bytes) != 0
                || (self.cu_memcpy_htod)(ws.d_decode_meta, meta.as_ptr() as *const c_void, 16) != 0
            {
                return false;
            }
            if let Some(ple) = tok_ple_row {
                if (self.cu_memcpy_htod)(ws.d_x, ple.as_ptr() as *const c_void, ple_bytes) != 0 {
                    return false;
                }
            }
        }
        launch(graph.graph_exec, self.stream) == 0
    }

    /// Kjører en innfanget CUDA Graph i 1 driver-kall og henter `d_state_x` (for hybrid prefiks / no-logits!).
    pub fn replay_graph_for_state_x(
        &self,
        graph: &CudaGraphExecHandle,
        x_init: &[f32],
        meta: [i32; 4],
        tok_ple_row: Option<&[f32]>,
        dst_x: Option<&mut [f32]>,
    ) -> bool {
        let ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if !self.ensure_ctx_current() {
                return false;
            }
            if !self.upload_graph_inputs_and_launch(&ws, graph, x_init, meta, tok_ple_row) {
                return false;
            }
            if let Some(dst) = dst_x {
                self.dtoh_fast(&ws, dst, ws.d_state_x)
            } else if let Some(sync) = self.cu_stream_sync {
                sync(self.stream) == 0
            } else {
                true
            }
        }
    }

    /// Kjører en innfanget CUDA Graph (inkl. `output_norm + lm_head` -> `d_out`), påfører GPU softcap og returnerer logits!
    pub fn replay_graph_for_logits(
        &self,
        graph: &CudaGraphExecHandle,
        x_init: &[f32],
        meta: [i32; 4],
        tok_ple_row: Option<&[f32]>,
        vocab_size: usize,
        softcap: f32,
    ) -> Option<Vec<f32>> {
        let ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        if vocab_size * 4 > ws.out_cap_bytes {
            return None;
        }
        unsafe {
            if !self.ensure_ctx_current() {
                return None;
            }
            if !self.upload_graph_inputs_and_launch(&ws, graph, x_init, meta, tok_ple_row) {
                return None;
            }
            if softcap > 0.0 {
                let mut a_l = ws.d_out;
                let mut a_n = vocab_size as i32;
                let mut a_c = softcap;
                let mut params: [*mut c_void; 3] = [
                    &mut a_l as *mut u64 as *mut c_void,
                    &mut a_n as *mut i32 as *mut c_void,
                    &mut a_c as *mut f32 as *mut c_void,
                ];
                let grid_x = (((vocab_size as u32) + 255) / 256).min(16384).max(1);
                if (self.cu_launch_kernel)(
                    self.fn_logit_softcap,
                    grid_x,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != 0
                {
                    return None;
                }
            }
            let mut logits = vec![0.0f32; vocab_size];
            if !self.dtoh_fast(&ws, &mut logits, ws.d_out) {
                return None;
            }
            Some(logits)
        }
    }

    /// Kjører innfanget CUDA Graph + GPU Softcap + GPU Repeat Penalty + 8B Greedy / <1KB Candidate Extraction!
    pub fn replay_graph_for_fast_logits(
        &self,
        graph: &CudaGraphExecHandle,
        x_init: &[f32],
        meta: [i32; 4],
        tok_ple_row: Option<&[f32]>,
        vocab_size: usize,
        softcap: f32,
        recent_tokens: &[u32],
        repeat_penalty: f32,
        temperature: f32,
    ) -> Option<GpuFastLogits> {
        let ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        if vocab_size * 4 > ws.out_cap_bytes {
            return None;
        }
        unsafe {
            if !self.ensure_ctx_current() {
                return None;
            }
            if !self.upload_graph_inputs_and_launch(&ws, graph, x_init, meta, tok_ple_row) {
                return None;
            }
            self.postprocess_logits_fast_inner(
                &ws,
                vocab_size,
                softcap,
                recent_tokens,
                repeat_penalty,
                temperature,
            )
        }
    }

    /// Felles GPU-postprosessering på `ws.d_out`: softcap + repeat penalty + argmax/kandidat-filtrering (8B eller <1KB DtoH!).
    unsafe fn postprocess_logits_fast_inner(
        &self,
        ws: &CudaWorkspace,
        vocab_size: usize,
        softcap: f32,
        recent_tokens: &[u32],
        repeat_penalty: f32,
        temperature: f32,
    ) -> Option<GpuFastLogits> {
        const D_RECENT_OFF: u64 = 0;
        const D_BMAX_VAL_OFF: u64 = 256;
        const D_BMAX_IDX_OFF: u64 = 768;
        const D_OUT_MAX_VAL_OFF: u64 = 1280;
        const D_OUT_MAX_IDX_OFF: u64 = 1284;
        const D_CAND_CNT_OFF: u64 = 1288;
        const D_CAND_PAIRS_OFF: u64 = 1296;
        const MAX_CANDS: usize = 4096;
        const FAST_INLINE_CANDS: usize = 256;

        let d_recent = ws.d_tok_meta + D_RECENT_OFF;
        let d_bmax_val = ws.d_tok_meta + D_BMAX_VAL_OFF;
        let d_bmax_idx = ws.d_tok_meta + D_BMAX_IDX_OFF;
        let d_out_max_val = ws.d_tok_meta + D_OUT_MAX_VAL_OFF;
        let d_out_max_idx = ws.d_tok_meta + D_OUT_MAX_IDX_OFF;
        let d_cand_cnt = ws.d_tok_meta + D_CAND_CNT_OFF;
        let d_cand_pairs = ws.d_tok_meta + D_CAND_PAIRS_OFF;

        // Dedupliser de siste 64 unike nylige tokenene på host (maks 256 bytes, ~100 ns!)
        let mut uniq_recent = [0u32; 64];
        let mut n_recent = 0usize;
        if repeat_penalty > 1.001 && !recent_tokens.is_empty() {
            let start = recent_tokens.len().saturating_sub(64);
            for &tok in &recent_tokens[start..] {
                if (tok as usize) < vocab_size && !uniq_recent[..n_recent].contains(&tok) {
                    uniq_recent[n_recent] = tok;
                    n_recent += 1;
                    if n_recent == 64 {
                        break;
                    }
                }
            }
            if n_recent > 0 {
                let bytes = n_recent * 4;
                if let (Some(htod_async), true) = (
                    self.cu_memcpy_htod_async,
                    self.stream != 0 && !ws.h_x_pinned.is_null() && ws.h_x_cap_bytes >= 512,
                ) {
                    // Bruk siste 512 bytes av h_x_pinned slik at evt. pågående graph-HtoD ved offset 0 ikke berøres!
                    let ptr = (ws.h_x_pinned as *mut u8).add(ws.h_x_cap_bytes - 512);
                    std::ptr::copy_nonoverlapping(uniq_recent.as_ptr() as *const u8, ptr, bytes);
                    if htod_async(d_recent, ptr as *const c_void, bytes, self.stream) != 0 {
                        return None;
                    }
                } else if (self.cu_memcpy_htod)(
                    d_recent,
                    uniq_recent.as_ptr() as *const c_void,
                    bytes,
                ) != 0
                {
                    return None;
                }
            }
        }

        // Steg 1: Softcap + Repeat Penalty + per-blokk argmax (128 blokker x 256 tråder)
        let n_blocks = 128i32;
        let mut a_l = ws.d_out;
        let mut a_v = vocab_size as i32;
        let mut a_cap = softcap;
        let mut a_rec = if n_recent > 0 { d_recent } else { 0u64 };
        let mut a_nr = n_recent as i32;
        let mut a_pen = repeat_penalty;
        let mut a_bmv = d_bmax_val;
        let mut a_bmi = d_bmax_idx;
        let mut p1: [*mut c_void; 8] = [
            &mut a_l as *mut u64 as *mut c_void,
            &mut a_v as *mut i32 as *mut c_void,
            &mut a_cap as *mut f32 as *mut c_void,
            &mut a_rec as *mut u64 as *mut c_void,
            &mut a_nr as *mut i32 as *mut c_void,
            &mut a_pen as *mut f32 as *mut c_void,
            &mut a_bmv as *mut u64 as *mut c_void,
            &mut a_bmi as *mut u64 as *mut c_void,
        ];
        if (self.cu_launch_kernel)(
            self.fn_logit_softcap_max,
            n_blocks as u32,
            1,
            1,
            256,
            1,
            1,
            0,
            self.stream,
            p1.as_mut_ptr(),
            std::ptr::null_mut(),
        ) != 0
        {
            return None;
        }

        // Steg 2a: Reduser 128 blokk-maks til global (max_val, max_idx) og nullstill cand_count
        let mut a_nb = n_blocks;
        let mut a_omv = d_out_max_val;
        let mut a_omi = d_out_max_idx;
        let mut a_cc = d_cand_cnt;
        let mut p2a: [*mut c_void; 6] = [
            &mut a_bmv as *mut u64 as *mut c_void,
            &mut a_bmi as *mut u64 as *mut c_void,
            &mut a_nb as *mut i32 as *mut c_void,
            &mut a_omv as *mut u64 as *mut c_void,
            &mut a_omi as *mut u64 as *mut c_void,
            &mut a_cc as *mut u64 as *mut c_void,
        ];
        if (self.cu_launch_kernel)(
            self.fn_logit_argmax_reduce,
            1,
            1,
            1,
            128,
            1,
            1,
            0,
            self.stream,
            p2a.as_mut_ptr(),
            std::ptr::null_mut(),
        ) != 0
        {
            return None;
        }

        // Greedy hurtigutgang: kun 8 bytes PCIe DtoH!
        if temperature <= 1e-5 {
            let mut hdr = [0u32; 2];
            if let (Some(dtoh_async), Some(sync), true) = (
                self.cu_memcpy_dtoh_async,
                self.cu_stream_sync,
                self.stream != 0 && !ws.h_out_pinned.is_null() && ws.h_out_cap_bytes >= 16,
            ) {
                if dtoh_async(ws.h_out_pinned, d_out_max_val, 8, self.stream) != 0
                    || sync(self.stream) != 0
                {
                    return None;
                }
                std::ptr::copy_nonoverlapping(ws.h_out_pinned as *const u8, hdr.as_mut_ptr() as *mut u8, 8);
            } else {
                if let Some(sync) = self.cu_stream_sync {
                    if self.stream != 0 {
                        let _ = sync(self.stream);
                    }
                }
                if (self.cu_memcpy_dtoh)(hdr.as_mut_ptr() as *mut c_void, d_out_max_val, 8) != 0 {
                    return None;
                }
            }
            return Some(GpuFastLogits::Greedy(hdr[1]));
        }

        // Steg 2b: Filtrer alle kandidater >= global_max - 14.0*temp på GPU!
        let mut a_temp = temperature;
        let mut a_cpairs = d_cand_pairs;
        let mut a_mc = MAX_CANDS as i32;
        let mut p2b: [*mut c_void; 7] = [
            &mut a_l as *mut u64 as *mut c_void,
            &mut a_v as *mut i32 as *mut c_void,
            &mut a_omv as *mut u64 as *mut c_void,
            &mut a_temp as *mut f32 as *mut c_void,
            &mut a_cpairs as *mut u64 as *mut c_void,
            &mut a_cc as *mut u64 as *mut c_void,
            &mut a_mc as *mut i32 as *mut c_void,
        ];
        if (self.cu_launch_kernel)(
            self.fn_logit_filter_candidates,
            128,
            1,
            1,
            256,
            1,
            1,
            0,
            self.stream,
            p2b.as_mut_ptr(),
            std::ptr::null_mut(),
        ) != 0
        {
            return None;
        }

        // Last ned kun 12 bytes header (max_val, max_idx, cand_count) først!
        const INLINE_BYTES: usize = 16 + FAST_INLINE_CANDS * 8;
        let mut inline_buf = [0u32; INLINE_BYTES / 4];
        if let (Some(dtoh_async), Some(sync), true) = (
            self.cu_memcpy_dtoh_async,
            self.cu_stream_sync,
            self.stream != 0 && !ws.h_out_pinned.is_null() && ws.h_out_cap_bytes >= INLINE_BYTES,
        ) {
            if dtoh_async(ws.h_out_pinned, d_out_max_val, INLINE_BYTES, self.stream) != 0
                || sync(self.stream) != 0
            {
                return None;
            }
            std::ptr::copy_nonoverlapping(
                ws.h_out_pinned as *const u8,
                inline_buf.as_mut_ptr() as *mut u8,
                INLINE_BYTES,
            );
        } else {
            if let Some(sync) = self.cu_stream_sync {
                if self.stream != 0 {
                    let _ = sync(self.stream);
                }
            }
            if (self.cu_memcpy_dtoh)(
                inline_buf.as_mut_ptr() as *mut c_void,
                d_out_max_val,
                INLINE_BYTES,
            ) != 0
            {
                return None;
            }
        }

        let max_logit = f32::from_bits(inline_buf[0]);
        let max_idx = inline_buf[1];
        let cand_cnt = inline_buf[2] as usize;
        if !max_logit.is_finite() || cand_cnt <= 1 {
            return Some(GpuFastLogits::Greedy(max_idx));
        }
        if cand_cnt > MAX_CANDS {
            // Sjelden ekstrem-temp fallback: hent hele logit-vektoren (allerede softcapped + penalized!)
            let mut logits = vec![0.0f32; vocab_size];
            if !self.dtoh_fast(ws, &mut logits, ws.d_out) {
                return None;
            }
            return Some(GpuFastLogits::Full(logits));
        }

        let mut candidates: Vec<(u32, f32)> = Vec::with_capacity(cand_cnt);
        let inline_take = cand_cnt.min(FAST_INLINE_CANDS);
        for i in 0..inline_take {
            let id = inline_buf[4 + i * 2];
            let val = f32::from_bits(inline_buf[4 + i * 2 + 1]);
            candidates.push((id, val));
        }
        if cand_cnt > FAST_INLINE_CANDS {
            let rem = cand_cnt - FAST_INLINE_CANDS;
            let mut extra = vec![0u32; rem * 2];
            if (self.cu_memcpy_dtoh)(
                extra.as_mut_ptr() as *mut c_void,
                d_cand_pairs + (FAST_INLINE_CANDS * 8) as u64,
                rem * 8,
            ) != 0
            {
                return None;
            }
            for i in 0..rem {
                candidates.push((extra[i * 2], f32::from_bits(extra[i * 2 + 1])));
            }
        }
        Some(GpuFastLogits::Candidates {
            max_logit,
            candidates,
        })
    }
}

impl<'a> CudaDecodeSession<'a> {
    /// Asynkron pinned HtoD fra et unikt, ubrukt offset i `ws.h_x_pinned` (0 race conditions!).
    #[inline(always)]
    unsafe fn htod_staged_async(&mut self, d_dst: u64, src: &[f32]) -> bool {
        let bytes = src.len() * 4;
        if let (Some(htod_async), true) = (
            self.engine.cu_memcpy_htod_async,
            self.engine.stream != 0
                && !self.ws.h_x_pinned.is_null()
                && bytes <= self.ws.h_x_cap_bytes,
        ) {
            if self.h_x_write_off + bytes > self.ws.h_x_cap_bytes {
                if let Some(sync) = self.engine.cu_stream_sync {
                    if sync(self.engine.stream) != 0 {
                        return false;
                    }
                }
                self.h_x_write_off = 0;
            }
            let ptr = (self.ws.h_x_pinned as *mut u8).add(self.h_x_write_off);
            std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, ptr, bytes);
            self.h_x_write_off += (bytes + 255) & !255;
            htod_async(d_dst, ptr as *const c_void, bytes, self.engine.stream) == 0
        } else {
            (self.engine.cu_memcpy_htod)(d_dst, src.as_ptr() as *const c_void, bytes) == 0
        }
    }
    #[inline(always)]
    unsafe fn launch_rms_norm(
        &self,
        d_in: u64,
        d_w: u64,
        d_out: u64,
        n_rows: usize,
        dim: usize,
        eps: f32,
    ) -> bool {
        let mut a_in = d_in;
        let mut a_w = d_w;
        let mut a_out = d_out;
        let mut a_dim = dim as i32;
        let mut a_eps = eps;
        let mut params: [*mut c_void; 5] = [
            &mut a_in as *mut u64 as *mut c_void,
            &mut a_w as *mut u64 as *mut c_void,
            &mut a_out as *mut u64 as *mut c_void,
            &mut a_dim as *mut i32 as *mut c_void,
            &mut a_eps as *mut f32 as *mut c_void,
        ];
        (self.engine.cu_launch_kernel)(
            self.engine.fn_rms_norm,
            n_rows as u32,
            1,
            1,
            256,
            1,
            1,
            0,
            self.engine.stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ) == 0
    }

    #[inline(always)]
    unsafe fn launch_rope_neox(
        &self,
        d_vec: u64,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        rope_base: f32,
        d_freq_factors: u64,
    ) -> bool {
        let mut a_vec = d_vec;
        let mut a_hd = head_dim as i32;
        let mut a_rd = rope_dim as i32;
        let mut a_pos = pos as i32;
        let mut a_base = rope_base;
        let mut a_ff = d_freq_factors;
        let mut params: [*mut c_void; 6] = [
            &mut a_vec as *mut u64 as *mut c_void,
            &mut a_hd as *mut i32 as *mut c_void,
            &mut a_rd as *mut i32 as *mut c_void,
            &mut a_pos as *mut i32 as *mut c_void,
            &mut a_base as *mut f32 as *mut c_void,
            &mut a_ff as *mut u64 as *mut c_void,
        ];
        (self.engine.cu_launch_kernel)(
            self.engine.fn_rope_neox,
            n_heads as u32,
            1,
            1,
            128,
            1,
            1,
            0,
            self.engine.stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ) == 0
    }

    #[inline(always)]
    unsafe fn launch_rope_norm(
        &self,
        d_vec: u64,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        rope_base: f32,
    ) -> bool {
        let mut a_vec = d_vec;
        let mut a_hd = head_dim as i32;
        let mut a_rd = rope_dim as i32;
        let mut a_pos = pos as i32;
        let mut a_base = rope_base;
        let mut params: [*mut c_void; 5] = [
            &mut a_vec as *mut u64 as *mut c_void,
            &mut a_hd as *mut i32 as *mut c_void,
            &mut a_rd as *mut i32 as *mut c_void,
            &mut a_pos as *mut i32 as *mut c_void,
            &mut a_base as *mut f32 as *mut c_void,
        ];
        (self.engine.cu_launch_kernel)(
            self.engine.fn_rope_norm,
            n_heads as u32,
            1,
            1,
            128,
            1,
            1,
            0,
            self.engine.stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ) == 0
    }

    #[inline(always)]
    unsafe fn launch_kv_append(
        &self,
        d_k: u64,
        d_v: u64,
        kv: &mut CudaKvCacheF16,
        pos: usize,
    ) -> bool {
        if !kv.ensure_capacity(pos + 1) {
            return false;
        }
        let mut a_ks = d_k;
        let mut a_vs = d_v;
        let mut a_kc = kv.d_k;
        let mut a_vc = kv.d_v;
        let mut a_dim = kv.kv_dim as i32;
        let mut a_pos = pos as i32;
        let mut params: [*mut c_void; 6] = [
            &mut a_ks as *mut u64 as *mut c_void,
            &mut a_vs as *mut u64 as *mut c_void,
            &mut a_kc as *mut u64 as *mut c_void,
            &mut a_vc as *mut u64 as *mut c_void,
            &mut a_dim as *mut i32 as *mut c_void,
            &mut a_pos as *mut i32 as *mut c_void,
        ];
        let grid_x = (((kv.kv_dim as u32) + 255) / 256).max(1);
        let ok = (self.engine.cu_launch_kernel)(
            self.engine.fn_kv_append_f16,
            grid_x,
            1,
            1,
            256,
            1,
            1,
            0,
            self.engine.stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ) == 0;
        if ok && pos + 1 > kv.len_tokens {
            kv.len_tokens = pos + 1;
        }
        ok
    }

    #[inline(always)]
    unsafe fn launch_flash_attn(
        &self,
        d_q: u64,
        kv: &CudaKvCacheF16,
        d_out: u64,
        d_out_q8: u64,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        start_t: usize,
        end_t: usize,
        is_swa: bool,
        scale: f32,
        softcap: f32,
    ) -> bool {
        if head_dim > 512 {
            return false;
        }
        let gqa_ratio = (n_heads / n_kv_heads).max(1);
        let mut a_q = d_q;
        let mut a_kc = kv.d_k;
        let mut a_vc = kv.d_v;
        let mut a_out = d_out;
        let mut a_q8 = d_out_q8;
        let mut a_nkv = n_kv_heads as i32;
        let mut a_hd = head_dim as i32;
        let mut a_gqa = gqa_ratio as i32;
        let mut a_sc = scale;
        let mut a_cap = softcap;
        // Shared memory: (head_dim + 16 + 8 * head_dim) * 4 bytes
        let smem_bytes = ((9 * head_dim + 16) * 4) as u32;
        if self.capturing_graph {
            let mut a_meta = self.ws.d_decode_meta;
            let mut a_swa = if is_swa { 1i32 } else { 0i32 };
            let mut params: [*mut c_void; 12] = [
                &mut a_q as *mut u64 as *mut c_void,
                &mut a_kc as *mut u64 as *mut c_void,
                &mut a_vc as *mut u64 as *mut c_void,
                &mut a_out as *mut u64 as *mut c_void,
                &mut a_q8 as *mut u64 as *mut c_void,
                &mut a_nkv as *mut i32 as *mut c_void,
                &mut a_hd as *mut i32 as *mut c_void,
                &mut a_gqa as *mut i32 as *mut c_void,
                &mut a_meta as *mut u64 as *mut c_void,
                &mut a_swa as *mut i32 as *mut c_void,
                &mut a_sc as *mut f32 as *mut c_void,
                &mut a_cap as *mut f32 as *mut c_void,
            ];
            (self.engine.cu_launch_kernel)(
                self.engine.fn_flash_attn_f16_meta,
                n_heads as u32,
                1,
                1,
                256,
                1,
                1,
                smem_bytes,
                self.engine.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == 0
        } else {
            let mut a_st = start_t as i32;
            let mut a_et = end_t as i32;
            let mut params: [*mut c_void; 12] = [
                &mut a_q as *mut u64 as *mut c_void,
                &mut a_kc as *mut u64 as *mut c_void,
                &mut a_vc as *mut u64 as *mut c_void,
                &mut a_out as *mut u64 as *mut c_void,
                &mut a_q8 as *mut u64 as *mut c_void,
                &mut a_nkv as *mut i32 as *mut c_void,
                &mut a_hd as *mut i32 as *mut c_void,
                &mut a_gqa as *mut i32 as *mut c_void,
                &mut a_st as *mut i32 as *mut c_void,
                &mut a_et as *mut i32 as *mut c_void,
                &mut a_sc as *mut f32 as *mut c_void,
                &mut a_cap as *mut f32 as *mut c_void,
            ];
            (self.engine.cu_launch_kernel)(
                self.engine.fn_flash_attn_f16,
                n_heads as u32,
                1,
                1,
                256,
                1,
                1,
                smem_bytes,
                self.engine.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == 0
        }
    }

    #[inline(always)]
    unsafe fn launch_gemma4_qkv_norm_rope_kv(
        &self,
        d_q: u64,
        d_k_in: u64,
        d_v_in: u64,
        d_q_norm: u64,
        d_k_norm: u64,
        d_freq_factors: u64,
        mut own_kv: Option<&mut CudaKvCacheF16>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        rope_base: f32,
        eps: f32,
    ) -> bool {
        let (has_kv_i, d_kc, d_vc) = match own_kv.as_deref_mut() {
            Some(kv) => {
                if self.capturing_graph {
                    if pos + 1 > kv.cap_tokens {
                        return false;
                    }
                } else if !kv.ensure_capacity(pos + 1) {
                    return false;
                }
                (1i32, kv.d_k, kv.d_v)
            }
            None => (0i32, 0u64, 0u64),
        };
        let mut a_q = d_q;
        let mut a_kin = d_k_in;
        let mut a_vin = d_v_in;
        let mut a_qn = d_q_norm;
        let mut a_kn = d_k_norm;
        let mut a_ff = d_freq_factors;
        let mut a_kc = d_kc;
        let mut a_vc = d_vc;
        let mut a_nh = n_heads as i32;
        let mut a_nkv = n_kv_heads as i32;
        let mut a_hd = head_dim as i32;
        let mut a_rd = rope_dim as i32;
        let mut a_base = rope_base;
        let mut a_eps = eps;
        let mut a_hkv = has_kv_i;
        let grid_x = (n_heads + if has_kv_i != 0 { 2 * n_kv_heads } else { 0 }) as u32;
        let smem_bytes = (head_dim * 4) as u32;
        let ok = if self.capturing_graph {
            let mut a_meta = self.ws.d_decode_meta;
            let mut params: [*mut c_void; 16] = [
                &mut a_q as *mut u64 as *mut c_void,
                &mut a_kin as *mut u64 as *mut c_void,
                &mut a_vin as *mut u64 as *mut c_void,
                &mut a_qn as *mut u64 as *mut c_void,
                &mut a_kn as *mut u64 as *mut c_void,
                &mut a_ff as *mut u64 as *mut c_void,
                &mut a_kc as *mut u64 as *mut c_void,
                &mut a_vc as *mut u64 as *mut c_void,
                &mut a_nh as *mut i32 as *mut c_void,
                &mut a_nkv as *mut i32 as *mut c_void,
                &mut a_hd as *mut i32 as *mut c_void,
                &mut a_rd as *mut i32 as *mut c_void,
                &mut a_meta as *mut u64 as *mut c_void,
                &mut a_base as *mut f32 as *mut c_void,
                &mut a_eps as *mut f32 as *mut c_void,
                &mut a_hkv as *mut i32 as *mut c_void,
            ];
            (self.engine.cu_launch_kernel)(
                self.engine.fn_gemma4_qkv_norm_rope_kv_meta,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                smem_bytes,
                self.engine.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == 0
        } else {
            let mut a_pos = pos as i32;
            let mut params: [*mut c_void; 16] = [
                &mut a_q as *mut u64 as *mut c_void,
                &mut a_kin as *mut u64 as *mut c_void,
                &mut a_vin as *mut u64 as *mut c_void,
                &mut a_qn as *mut u64 as *mut c_void,
                &mut a_kn as *mut u64 as *mut c_void,
                &mut a_ff as *mut u64 as *mut c_void,
                &mut a_kc as *mut u64 as *mut c_void,
                &mut a_vc as *mut u64 as *mut c_void,
                &mut a_nh as *mut i32 as *mut c_void,
                &mut a_nkv as *mut i32 as *mut c_void,
                &mut a_hd as *mut i32 as *mut c_void,
                &mut a_rd as *mut i32 as *mut c_void,
                &mut a_pos as *mut i32 as *mut c_void,
                &mut a_base as *mut f32 as *mut c_void,
                &mut a_eps as *mut f32 as *mut c_void,
                &mut a_hkv as *mut i32 as *mut c_void,
            ];
            (self.engine.cu_launch_kernel)(
                self.engine.fn_gemma4_qkv_norm_rope_kv,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                smem_bytes,
                self.engine.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == 0
        };
        if ok && !self.capturing_graph {
            if let Some(kv) = own_kv {
                if pos + 1 > kv.len_tokens {
                    kv.len_tokens = pos + 1;
                }
            }
        }
        ok
    }

    #[inline(always)]
    unsafe fn launch_post_norm_add2_norm_q8(
        &self,
        d_x: u64,
        d_delta1: u64,
        d_delta2: u64,
        d_post_norm_w: u64,
        res_scale: f32,
        d_next_norm_w: u64,
        d_out_norm_f32: u64,
        d_out_q8: u64,
        dim: usize,
        eps: f32,
    ) -> bool {
        let mut a_x = d_x;
        let mut a_d1 = d_delta1;
        let mut a_d2 = d_delta2;
        let mut a_pw = d_post_norm_w;
        let mut a_sc = res_scale;
        let mut a_nw = d_next_norm_w;
        let mut a_of = d_out_norm_f32;
        let mut a_oq = d_out_q8;
        let mut a_dim = dim as i32;
        let mut a_eps = eps;
        let mut params: [*mut c_void; 10] = [
            &mut a_x as *mut u64 as *mut c_void,
            &mut a_d1 as *mut u64 as *mut c_void,
            &mut a_d2 as *mut u64 as *mut c_void,
            &mut a_pw as *mut u64 as *mut c_void,
            &mut a_sc as *mut f32 as *mut c_void,
            &mut a_nw as *mut u64 as *mut c_void,
            &mut a_of as *mut u64 as *mut c_void,
            &mut a_oq as *mut u64 as *mut c_void,
            &mut a_dim as *mut i32 as *mut c_void,
            &mut a_eps as *mut f32 as *mut c_void,
        ];
        (self.engine.cu_launch_kernel)(
            self.engine.fn_post_norm_add2_norm_q8,
            1,
            1,
            1,
            256,
            1,
            1,
            0,
            self.engine.stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ) == 0
    }

    #[inline(always)]
    unsafe fn launch_post_norm_add_norm_q8(
        &self,
        d_x: u64,
        d_delta: u64,
        d_post_norm_w: u64,
        res_scale: f32,
        d_next_norm_w: u64,
        d_out_norm_f32: u64,
        d_out_q8: u64,
        dim: usize,
        eps: f32,
    ) -> bool {
        let mut a_x = d_x;
        let mut a_d = d_delta;
        let mut a_pw = d_post_norm_w;
        let mut a_sc = res_scale;
        let mut a_nw = d_next_norm_w;
        let mut a_of = d_out_norm_f32;
        let mut a_oq = d_out_q8;
        let mut a_dim = dim as i32;
        let mut a_eps = eps;
        let mut params: [*mut c_void; 9] = [
            &mut a_x as *mut u64 as *mut c_void,
            &mut a_d as *mut u64 as *mut c_void,
            &mut a_pw as *mut u64 as *mut c_void,
            &mut a_sc as *mut f32 as *mut c_void,
            &mut a_nw as *mut u64 as *mut c_void,
            &mut a_of as *mut u64 as *mut c_void,
            &mut a_oq as *mut u64 as *mut c_void,
            &mut a_dim as *mut i32 as *mut c_void,
            &mut a_eps as *mut f32 as *mut c_void,
        ];
        (self.engine.cu_launch_kernel)(
            self.engine.fn_post_norm_add_norm_q8,
            1,
            1,
            1,
            256,
            1,
            1,
            0,
            self.engine.stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ) == 0
    }

    #[inline(always)]
    unsafe fn launch_qkv_fused(
        &self,
        dtype: GgmlDType,
        d_wq: u64,
        d_wk: u64,
        d_wv: u64,
        d_q8: u64,
        d_oq: u64,
        d_ok: u64,
        d_ov: u64,
        n_q: usize,
        n_k: usize,
        n_v: usize,
        k: usize,
    ) -> Option<bool> {
        let (func, rows_per_blk) = match dtype {
            GgmlDType::Q4_0
                if n_q % 4 == 0 && n_k % 4 == 0 && n_v % 4 == 0 && k % 32 == 0 =>
            {
                (self.engine.fn_q4_0_q8_1_qkv, 16u32)
            }
            GgmlDType::Q5_1
                if n_q % 4 == 0 && n_k % 4 == 0 && n_v % 4 == 0 && k % 32 == 0 =>
            {
                (self.engine.fn_q5_1_q8_1_qkv, 16u32)
            }
            GgmlDType::Q4K
                if n_q % 2 == 0 && n_k % 2 == 0 && n_v % 2 == 0 && k % 256 == 0 =>
            {
                (self.engine.fn_q4k_q8_1_qkv, 8u32)
            }
            _ => return None,
        };
        let mut a_wq = d_wq;
        let mut a_wk = d_wk;
        let mut a_wv = d_wv;
        let mut a_x = d_q8;
        let mut a_oq = d_oq;
        let mut a_ok = d_ok;
        let mut a_ov = d_ov;
        let mut a_nq = n_q as i32;
        let mut a_nk = n_k as i32;
        let mut a_nv = n_v as i32;
        let mut a_k = k as i32;
        let mut params: [*mut c_void; 11] = [
            &mut a_wq as *mut u64 as *mut c_void,
            &mut a_wk as *mut u64 as *mut c_void,
            &mut a_wv as *mut u64 as *mut c_void,
            &mut a_x as *mut u64 as *mut c_void,
            &mut a_oq as *mut u64 as *mut c_void,
            &mut a_ok as *mut u64 as *mut c_void,
            &mut a_ov as *mut u64 as *mut c_void,
            &mut a_nq as *mut i32 as *mut c_void,
            &mut a_nk as *mut i32 as *mut c_void,
            &mut a_nv as *mut i32 as *mut c_void,
            &mut a_k as *mut i32 as *mut c_void,
        ];
        let total_n = (n_q + n_k + n_v) as u32;
        let needed_blocks = (total_n + rows_per_blk - 1) / rows_per_blk;
        let cap = self.engine.max_grid_x.load(Ordering::Relaxed).max(8);
        let grid_x = needed_blocks.min(cap).max(1);
        Some(
            (self.engine.cu_launch_kernel)(
                func,
                grid_x,
                1,
                1,
                128,
                1,
                1,
                0,
                self.engine.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == 0,
        )
    }

    /// Super-fusjonert Gate+Up+GeGLU/SwiGLU -> direkte Q8_1 i `d_out_q8` (eliminerer 1 launch + 5.8 MB global trafik/tok!).
    /// MERK: `d_out_q8` MÅ IKKE overlappe `d_q8_in` (bruk `ws.d_inter1` som `d_out_q8`)!
    #[inline(always)]
    unsafe fn launch_gate_up_act_q8_fused(
        &self,
        gate: &CudaWeightBuffer,
        up: &CudaWeightBuffer,
        d_q8_in: u64,
        d_out_q8: u64,
        n: usize,
        k: usize,
        use_gelu: bool,
    ) -> Option<bool> {
        if gate.dtype != up.dtype || n % 32 != 0 || k % gate.dtype.block_size() != 0 {
            return None;
        }
        let func = match gate.dtype {
            GgmlDType::Q4_0 => self.engine.fn_q4_0_q8_1_gate_up_act_q8,
            GgmlDType::Q4K => self.engine.fn_q4k_q8_1_gate_up_act_q8,
            GgmlDType::Q5_1 => self.engine.fn_q5_1_q8_1_gate_up_act_q8,
            _ => return None,
        };
        let mut a_wg = gate.d_ptr;
        let mut a_wu = up.d_ptr;
        let mut a_x = d_q8_in;
        let mut a_of = 0u64;
        let mut a_oq = d_out_q8;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut a_g = if use_gelu { 1i32 } else { 0i32 };
        let mut params: [*mut c_void; 8] = [
            &mut a_wg as *mut u64 as *mut c_void,
            &mut a_wu as *mut u64 as *mut c_void,
            &mut a_x as *mut u64 as *mut c_void,
            &mut a_of as *mut u64 as *mut c_void,
            &mut a_oq as *mut u64 as *mut c_void,
            &mut a_n as *mut i32 as *mut c_void,
            &mut a_k as *mut i32 as *mut c_void,
            &mut a_g as *mut i32 as *mut c_void,
        ];
        let n_q8_blks = (n / 32) as u32;
        let cap = self.engine.max_grid_x.load(Ordering::Relaxed).max(8);
        let grid_x = n_q8_blks.min(cap).max(1);
        Some(
            (self.engine.cu_launch_kernel)(
                func,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                0,
                self.engine.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == 0,
        )
    }

    #[inline(always)]
    unsafe fn launch_gate_up_act_fused(
        &self,
        gate: &CudaWeightBuffer,
        up: &CudaWeightBuffer,
        d_q8: u64,
        d_out: u64,
        n: usize,
        k: usize,
        use_gelu: bool,
    ) -> Option<bool> {
        if gate.dtype != up.dtype || k % gate.dtype.block_size() != 0 {
            return None;
        }
        let (func, rows_per_blk) = match gate.dtype {
            GgmlDType::Q4_0 => (self.engine.fn_q4_0_q8_1_gate_up_act, 8u32),
            GgmlDType::Q4K => (self.engine.fn_q4k_q8_1_gate_up_act, 4u32),
            _ => return None,
        };
        let mut a_wg = gate.d_ptr;
        let mut a_wu = up.d_ptr;
        let mut a_x = d_q8;
        let mut a_out = d_out;
        let mut a_n = n as i32;
        let mut a_k = k as i32;
        let mut a_g = if use_gelu { 1i32 } else { 0i32 };
        let mut params: [*mut c_void; 7] = [
            &mut a_wg as *mut u64 as *mut c_void,
            &mut a_wu as *mut u64 as *mut c_void,
            &mut a_x as *mut u64 as *mut c_void,
            &mut a_out as *mut u64 as *mut c_void,
            &mut a_n as *mut i32 as *mut c_void,
            &mut a_k as *mut i32 as *mut c_void,
            &mut a_g as *mut i32 as *mut c_void,
        ];
        let needed_blocks = ((n as u32) + rows_per_blk - 1) / rows_per_blk;
        let cap = self.engine.max_grid_x.load(Ordering::Relaxed).max(8);
        let grid_x = needed_blocks.min(cap).max(1);
        Some(
            (self.engine.cu_launch_kernel)(
                func,
                grid_x,
                1,
                1,
                128,
                1,
                1,
                0,
                self.engine.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == 0,
        )
    }

    /// Felles super-fusjonert FFN-kjøring: `ffn_gate + ffn_up + GeGLU/SwiGLU + Q8_1 -> ffn_down` -> `d_out`.
    #[inline(always)]
    unsafe fn launch_ffn_block_to_out(
        &self,
        ffn_gate: &CudaWeightBuffer,
        ffn_up: &CudaWeightBuffer,
        ffn_down: &CudaWeightBuffer,
        d_in_f32: u64,
        d_in_q8: Option<u64>,
        d_out: u64,
        n_embd: usize,
        ffn_inter: usize,
        use_gelu: bool,
    ) -> bool {
        let down_uses_q8 = ffn_inter % 32 == 0
            && ffn_inter % ffn_down.dtype.block_size() == 0
            && self.engine.q8_1_kernel_for_dtype(ffn_down.dtype).is_some()
            && (ffn_inter / 32) * 40 <= self.ws.inter1_cap_bytes;

        if down_uses_q8 {
            if let Some(dq8) = d_in_q8 {
                if let Some(ok) = self.launch_gate_up_act_q8_fused(
                    ffn_gate,
                    ffn_up,
                    dq8,
                    self.ws.d_inter1,
                    ffn_inter,
                    n_embd,
                    use_gelu,
                ) {
                    if !ok {
                        return false;
                    }
                    return self.engine.launch_matmul_q8_1_ptr(
                        ffn_down.d_ptr,
                        ffn_down.dtype,
                        self.ws.d_inter1,
                        d_out,
                        n_embd,
                        ffn_inter,
                    );
                }
            }
        }

        let fused_gu_res = d_in_q8.and_then(|dq8| {
            self.launch_gate_up_act_fused(
                ffn_gate,
                ffn_up,
                dq8,
                self.ws.d_inter1,
                ffn_inter,
                n_embd,
                use_gelu,
            )
        });
        if let Some(ok) = fused_gu_res {
            if !ok {
                return false;
            }
        } else if !self.engine.launch_matmul_1tok_smart(
            ffn_gate.d_ptr,
            ffn_gate.dtype,
            d_in_f32,
            d_in_q8,
            self.ws.d_inter1,
            ffn_inter,
            n_embd,
        ) || !self.engine.launch_matmul_1tok_smart(
            ffn_up.d_ptr,
            ffn_up.dtype,
            d_in_f32,
            d_in_q8,
            self.ws.d_inter2,
            ffn_inter,
            n_embd,
        ) || !self.launch_act_gated(self.ws.d_inter1, self.ws.d_inter2, ffn_inter, use_gelu)
        {
            return false;
        }
        let d_q8_dn = self
            .engine
            .maybe_quantize_q8_for_1tok(&self.ws, self.ws.d_inter1, 1, ffn_inter);
        self.engine.launch_matmul_1tok_smart(
            ffn_down.d_ptr,
            ffn_down.dtype,
            self.ws.d_inter1,
            d_q8_dn,
            d_out,
            n_embd,
            ffn_inter,
        )
    }

    /// Beregner ALL Gemma 4 PLE (`per_layer_model_proj` + RMSNorm + add `tok_ple_row`) 100 % på GPU
    /// inn i `ws.d_ple_all`! Hvis `tok_ple_row` er `Some`, lastes den opp asynkront til `ws.d_x` først
    /// (i CUDA Graph capture-modus lastes `tok_ple_row` opp til `ws.d_x` FØR `cuGraphLaunch`!).
    pub fn prepare_gemma4_ple_gpu(
        &mut self,
        args: &Gemma4GpuPleSetupArgs<'_>,
        tok_ple_row: Option<&[f32]>,
    ) -> bool {
        let total_ple = args.n_layers * args.n_ple;
        let ple_bytes = total_ple * 4;
        if total_ple == 0 || ple_bytes > 256 * 1024 || ple_bytes > self.ws.x_cap_bytes {
            return false;
        }
        unsafe {
            if !self.capturing_graph {
                if !self
                    .engine
                    .ensure_ws_capacity(&mut self.ws, ple_bytes, 0, ple_bytes, 0)
                {
                    return false;
                }
                if let Some(row) = tok_ple_row {
                    if row.len() < total_ple || !self.htod_staged_async(self.ws.d_x, &row[..total_ple])
                    {
                        return false;
                    }
                }
            } else if ple_bytes > self.ws.inter1_cap_bytes {
                return false;
            }

            let d_q8_emb = self
                .engine
                .maybe_quantize_q8_for_1tok(&self.ws, self.ws.d_state_x, 1, args.n_embd);
            if !self.engine.launch_matmul_1tok_smart(
                args.per_layer_model_proj.d_ptr,
                args.per_layer_model_proj.dtype,
                self.ws.d_state_x,
                d_q8_emb,
                self.ws.d_inter1,
                total_ple,
                args.n_embd,
            ) {
                return false;
            }

            let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
            let tok_ple_scale = (args.n_ple as f32).sqrt() * inv_sqrt2;
            let proj_eps = args.rms_eps * (args.n_embd as f32);

            let mut a_pr = self.ws.d_inter1;
            let mut a_tp = self.ws.d_x;
            let mut a_nw = args.per_layer_proj_norm.d_ptr;
            let mut a_out = self.ws.d_ple_all;
            let mut a_nple = args.n_ple as i32;
            let mut a_eps = proj_eps;
            let mut a_is2 = inv_sqrt2;
            let mut a_tsc = tok_ple_scale;
            let mut params: [*mut c_void; 8] = [
                &mut a_pr as *mut u64 as *mut c_void,
                &mut a_tp as *mut u64 as *mut c_void,
                &mut a_nw as *mut u64 as *mut c_void,
                &mut a_out as *mut u64 as *mut c_void,
                &mut a_nple as *mut i32 as *mut c_void,
                &mut a_eps as *mut f32 as *mut c_void,
                &mut a_is2 as *mut f32 as *mut c_void,
                &mut a_tsc as *mut f32 as *mut c_void,
            ];
            (self.engine.cu_launch_kernel)(
                self.engine.fn_gemma4_ple_norm_add,
                args.n_layers as u32,
                1,
                1,
                256,
                1,
                1,
                0,
                self.engine.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) == 0
        }
    }

    /// Avslutter CUDA Graph-innfanging og instansierer en kjørbar `CudaGraphExecHandle`.
    pub fn end_graph_capture(
        mut self,
        engine_arc: &Arc<CudaEngine>,
    ) -> Option<CudaGraphExecHandle> {
        if !self.capturing_graph {
            return None;
        }
        self.capturing_graph = false;
        self.needs_sync_on_drop = false;
        let end_cap = self.engine.cu_stream_end_capture?;
        let instantiate = self.engine.cu_graph_instantiate?;
        let destroy_g = self.engine.cu_graph_destroy?;
        unsafe {
            let mut graph = 0usize;
            if end_cap(self.engine.stream, &mut graph) != 0 || graph == 0 {
                return None;
            }
            let mut graph_exec = 0usize;
            let rc = instantiate(&mut graph_exec, graph, 0);
            let _ = destroy_g(graph);
            if rc != 0 || graph_exec == 0 {
                return None;
            }
            Some(CudaGraphExecHandle {
                graph_exec,
                engine: engine_arc.clone(),
            })
        }
    }

    #[inline(always)]
    unsafe fn launch_act_gated(&self, d_gate: u64, d_up: u64, n: usize, use_gelu: bool) -> bool {
        let mut a_g = d_gate;
        let mut a_u = d_up;
        let mut a_n = n as i32;
        let mut params: [*mut c_void; 3] = [
            &mut a_g as *mut u64 as *mut c_void,
            &mut a_u as *mut u64 as *mut c_void,
            &mut a_n as *mut i32 as *mut c_void,
        ];
        let grid_x = (((n as u32) + 255) / 256).max(1);
        let func = if use_gelu {
            self.engine.fn_geglu
        } else {
            self.engine.fn_swiglu
        };
        (self.engine.cu_launch_kernel)(
            func,
            grid_x,
            1,
            1,
            256,
            1,
            1,
            0,
            self.engine.stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ) == 0
    }

    /// Felles Gemma 4 Attention-blokk (norm -> fusjonert QKV -> norm+RoPE+FP16 KV -> Flash-Decode -> attn_output -> `ws.d_out`).
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_gemma4_attn_to_out(
        &mut self,
        n_embd: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        rope_base: f32,
        rms_eps: f32,
        pos: usize,
        is_swa: bool,
        has_kv: bool,
        start_t: usize,
        end_t: usize,
        attn_norm: &CudaF32Buffer,
        attn_qkv: Option<&CudaWeightBuffer>,
        attn_q: Option<&CudaWeightBuffer>,
        attn_k: Option<&CudaWeightBuffer>,
        attn_v: Option<&CudaWeightBuffer>,
        attn_q_norm: &CudaF32Buffer,
        attn_k_norm: Option<&CudaF32Buffer>,
        rope_freqs: Option<&CudaF32Buffer>,
        attn_output: &CudaWeightBuffer,
        own_kv: Option<&mut CudaKvCacheF16>,
        shared_kv: Option<&CudaKvCacheF16>,
    ) -> bool {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let can_q8_embd = n_embd % 32 == 0 && (n_embd / 32) * 40 <= self.ws.q8_cap_bytes;
        let d_q8_ptr = if can_q8_embd { self.ws.d_q8 } else { 0 };

        // 1. Attention RMSNorm + Q8_1 (hopp over hvis forrige lag allerede fusjonerte den!)
        if !self.precomputed_attn_norm {
            if !self.launch_post_norm_add_norm_q8(
                self.ws.d_state_x,
                0,
                0,
                1.0,
                attn_norm.d_ptr,
                self.ws.d_norm,
                d_q8_ptr,
                n_embd,
                rms_eps,
            ) {
                return false;
            }
        }
        self.precomputed_attn_norm = false;
        let d_q8 = if can_q8_embd { Some(self.ws.d_q8) } else { None };

        // 2. Q, K, V projeksjoner (fusjonert 1-launch Q+K+V for Q4_0 / Q4_K / Q5_1!)
        let (d_q_ptr, d_k_ptr, d_v_ptr, v_equals_k) = if let Some(wqkv) = attn_qkv {
            let total_qkv = q_dim + 2 * kv_dim;
            if !self.engine.launch_matmul_1tok_smart(
                wqkv.d_ptr,
                wqkv.dtype,
                self.ws.d_norm,
                d_q8,
                self.ws.d_q,
                total_qkv,
                n_embd,
            ) {
                return false;
            }
            (
                self.ws.d_q,
                self.ws.d_q + (q_dim * 4) as u64,
                self.ws.d_q + ((q_dim + kv_dim) * 4) as u64,
                false,
            )
        } else {
            let Some(wq) = attn_q else { return false };
            let fused_qkv_ok = if let (Some(dq8), true) = (d_q8, has_kv) {
                if let Some(wk) = attn_k {
                    if wk.dtype == wq.dtype {
                        if let Some(wv) = attn_v {
                            if wv.dtype == wq.dtype {
                                self.launch_qkv_fused(
                                    wq.dtype,
                                    wq.d_ptr,
                                    wk.d_ptr,
                                    wv.d_ptr,
                                    dq8,
                                    self.ws.d_q,
                                    self.ws.d_k,
                                    self.ws.d_v,
                                    q_dim,
                                    kv_dim,
                                    kv_dim,
                                    n_embd,
                                )
                                .map(|ok| (ok, (self.ws.d_q, self.ws.d_k, self.ws.d_v, false)))
                            } else {
                                None
                            }
                        } else {
                            // Alternative Attention V = K: fusjoner Q + K i 1 launch!
                            self.launch_qkv_fused(
                                wq.dtype,
                                wq.d_ptr,
                                wk.d_ptr,
                                0,
                                dq8,
                                self.ws.d_q,
                                self.ws.d_k,
                                0,
                                q_dim,
                                kv_dim,
                                0,
                                n_embd,
                            )
                            .map(|ok| (ok, (self.ws.d_q, self.ws.d_k, 0u64, true)))
                        }
                    } else {
                        None
                    }
                } else {
                    return false;
                }
            } else {
                None
            };

            if let Some((ok, ptrs)) = fused_qkv_ok {
                if !ok {
                    return false;
                }
                ptrs
            } else {
                if !self.engine.launch_matmul_1tok_smart(
                    wq.d_ptr,
                    wq.dtype,
                    self.ws.d_norm,
                    d_q8,
                    self.ws.d_q,
                    q_dim,
                    n_embd,
                ) {
                    return false;
                }
                if has_kv {
                    let Some(wk) = attn_k else { return false };
                    if !self.engine.launch_matmul_1tok_smart(
                        wk.d_ptr,
                        wk.dtype,
                        self.ws.d_norm,
                        d_q8,
                        self.ws.d_k,
                        kv_dim,
                        n_embd,
                    ) {
                        return false;
                    }
                    if let Some(wv) = attn_v {
                        if !self.engine.launch_matmul_1tok_smart(
                            wv.d_ptr,
                            wv.dtype,
                            self.ws.d_norm,
                            d_q8,
                            self.ws.d_v,
                            kv_dim,
                            n_embd,
                        ) {
                            return false;
                        }
                        (self.ws.d_q, self.ws.d_k, self.ws.d_v, false)
                    } else {
                        (self.ws.d_q, self.ws.d_k, 0u64, true)
                    }
                } else {
                    (self.ws.d_q, 0, 0, false)
                }
            }
        };

        // 3+4. SUPER-FUSJONERT Q-norm+RoPE + K-norm+RoPE+FP16-KV + V-uvektet-norm+FP16-KV (6 kjerner -> 1!)
        let d_ff = rope_freqs.map(|f| f.d_ptr).unwrap_or(0);
        let d_kn = attn_k_norm.map(|k| k.d_ptr).unwrap_or(0);
        let ao_uses_q8 = q_dim % 32 == 0
            && head_dim % 32 == 0
            && (q_dim / 32) * 40 <= self.ws.q8_cap_bytes
            && self.engine.q8_1_kernel_for_dtype(attn_output.dtype).is_some();
        let d_ao_q8_ptr = if ao_uses_q8 { self.ws.d_q8 } else { 0 };

        if has_kv {
            let Some(kv_mut) = own_kv else { return false };
            let v_in_ptr = if v_equals_k { 0 } else { d_v_ptr };
            if !self.launch_gemma4_qkv_norm_rope_kv(
                d_q_ptr,
                d_k_ptr,
                v_in_ptr,
                attn_q_norm.d_ptr,
                d_kn,
                d_ff,
                Some(kv_mut),
                n_heads,
                n_kv_heads,
                head_dim,
                rope_dim,
                pos,
                rope_base,
                rms_eps,
            ) || !self.launch_flash_attn(
                d_q_ptr,
                kv_mut,
                self.ws.d_attn_out,
                d_ao_q8_ptr,
                n_heads,
                n_kv_heads,
                head_dim,
                start_t,
                end_t,
                is_swa,
                1.0,
                0.0,
            ) {
                return false;
            }
        } else {
            let Some(kv_ref) = shared_kv else { return false };
            if !self.launch_gemma4_qkv_norm_rope_kv(
                d_q_ptr,
                0,
                0,
                attn_q_norm.d_ptr,
                0,
                d_ff,
                None,
                n_heads,
                n_kv_heads,
                head_dim,
                rope_dim,
                pos,
                rope_base,
                rms_eps,
            ) || !self.launch_flash_attn(
                d_q_ptr,
                kv_ref,
                self.ws.d_attn_out,
                d_ao_q8_ptr,
                n_heads,
                n_kv_heads,
                head_dim,
                start_t,
                end_t,
                is_swa,
                1.0,
                0.0,
            ) {
                return false;
            }
        }

        // 5. Attention output projeksjon -> `ws.d_out`
        let d_q8_ao = if ao_uses_q8 {
            Some(self.ws.d_q8)
        } else {
            self.engine
                .maybe_quantize_q8_for_1tok(&self.ws, self.ws.d_attn_out, 1, q_dim)
        };
        self.engine.launch_matmul_1tok_smart(
            attn_output.d_ptr,
            attn_output.dtype,
            self.ws.d_attn_out,
            d_q8_ao,
            self.ws.d_out,
            n_embd,
            q_dim,
        )
    }

    /// Felles Gemma 4 PLE-hale (etter at FFN-residual allerede er lagt til `d_state_x`).
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_gemma4_ple_tail(
        &mut self,
        ple: &Gemma4GpuPleArg<'_>,
        n_embd: usize,
        rms_eps: f32,
        layer_output_scale: f32,
        next_attn_norm: Option<&CudaF32Buffer>,
        d_q8_ptr: u64,
    ) -> bool {
        let (ple_in, ple_proj, ple_post_norm, d_ple_slice, n_ple) = match ple {
            Gemma4GpuPleArg::HostSlice {
                inp_gate,
                proj,
                post_norm,
                ple_slice,
                n_ple,
            } => {
                if self.capturing_graph
                    || !self.htod_staged_async(self.ws.d_inter2, &ple_slice[..*n_ple])
                {
                    return false;
                }
                (*inp_gate, *proj, *post_norm, self.ws.d_inter2, *n_ple)
            }
            Gemma4GpuPleArg::GpuPrecomputed {
                inp_gate,
                proj,
                post_norm,
                layer_idx,
                n_ple,
            } => {
                let d_slice = self.ws.d_ple_all + ((*layer_idx) * (*n_ple) * 4) as u64;
                (*inp_gate, *proj, *post_norm, d_slice, *n_ple)
            }
        };

        let d_q8_ple_in = self
            .engine
            .maybe_quantize_q8_for_1tok(&self.ws, self.ws.d_state_x, 1, n_embd);
        if !self.engine.launch_matmul_1tok_smart(
            ple_in.d_ptr,
            ple_in.dtype,
            self.ws.d_state_x,
            d_q8_ple_in,
            self.ws.d_inter1,
            n_ple,
            n_embd,
        ) || !self.launch_act_gated(self.ws.d_inter1, d_ple_slice, n_ple, true)
        {
            return false;
        }
        let d_q8_ple_pr = self
            .engine
            .maybe_quantize_q8_for_1tok(&self.ws, self.ws.d_inter1, 1, n_ple);
        let next_an = next_attn_norm.map(|n| n.d_ptr).unwrap_or(0);
        if !self.engine.launch_matmul_1tok_smart(
            ple_proj.d_ptr,
            ple_proj.dtype,
            self.ws.d_inter1,
            d_q8_ple_pr,
            self.ws.d_out,
            n_embd,
            n_ple,
        ) || !self.launch_post_norm_add_norm_q8(
            self.ws.d_state_x,
            self.ws.d_out,
            ple_post_norm.d_ptr,
            layer_output_scale,
            next_an,
            if next_an != 0 { self.ws.d_norm } else { 0 },
            if next_an != 0 { d_q8_ptr } else { 0 },
            n_embd,
            rms_eps,
        ) {
            return false;
        }
        self.precomputed_attn_norm = next_an != 0;
        true
    }

    /// Kjører ETT komplett Gemma 4 Dense-lag (Attention + KV-cache + FFN + PLE) 100 % i VRAM med 0 CPU-syncs!
    /// Fullt kompatibel med både vanlig zero-sync dekoding OG CUDA Graph Capture!
    pub fn run_gemma4_dense_layer(
        &mut self,
        args: &Gemma4GpuLayerArgs<'_>,
        own_kv: Option<&mut CudaKvCacheF16>,
        shared_kv: Option<&CudaKvCacheF16>,
    ) -> bool {
        let q_dim = args.n_heads * args.head_dim;
        let kv_dim = args.n_kv_heads * args.head_dim;
        let need_state = (q_dim.max(args.n_embd).max(q_dim + 2 * kv_dim)) * 4;
        if need_state > self.ws.state_cap_bytes {
            return false;
        }
        let inter_bytes = args.ffn_inter * 4;
        unsafe {
            if self.capturing_graph {
                if args.n_embd * 4 > self.ws.out_cap_bytes
                    || inter_bytes > self.ws.inter1_cap_bytes
                    || inter_bytes > self.ws.inter2_cap_bytes
                {
                    return false;
                }
            } else if !self.engine.ensure_ws_capacity(
                &mut self.ws,
                0,
                args.n_embd * 4,
                inter_bytes,
                inter_bytes,
            ) {
                return false;
            }

            if !self.run_gemma4_attn_to_out(
                args.n_embd,
                args.n_heads,
                args.n_kv_heads,
                args.head_dim,
                args.rope_dim,
                args.rope_base,
                args.rms_eps,
                args.pos,
                args.is_swa,
                args.has_kv,
                args.start_t,
                args.end_t,
                args.attn_norm,
                args.attn_qkv,
                args.attn_q,
                args.attn_k,
                args.attn_v,
                args.attn_q_norm,
                args.attn_k_norm,
                args.rope_freqs,
                args.attn_output,
                own_kv,
                shared_kv,
            ) {
                return false;
            }

            let can_q8_embd = args.n_embd % 32 == 0 && (args.n_embd / 32) * 40 <= self.ws.q8_cap_bytes;
            let d_q8_ptr = if can_q8_embd { self.ws.d_q8 } else { 0 };

            // 6. Post-attention norm + residual + ffn_norm + Q8_1
            if !self.launch_post_norm_add_norm_q8(
                self.ws.d_state_x,
                self.ws.d_out,
                args.attn_post_norm.d_ptr,
                1.0,
                args.ffn_norm.d_ptr,
                self.ws.d_norm,
                d_q8_ptr,
                args.n_embd,
                args.rms_eps,
            ) {
                return false;
            }

            // 7. Super-fusjonert FFN (gate_up_act_q8 -> down i 2 launches!)
            let d_q8_ffn = if can_q8_embd { Some(self.ws.d_q8) } else { None };
            if !self.launch_ffn_block_to_out(
                args.ffn_gate,
                args.ffn_up,
                args.ffn_down,
                self.ws.d_norm,
                d_q8_ffn,
                self.ws.d_out,
                args.n_embd,
                args.ffn_inter,
                true,
            ) {
                return false;
            }

            if let Some(ref ple_arg) = args.ple {
                if !self.launch_post_norm_add_norm_q8(
                    self.ws.d_state_x,
                    self.ws.d_out,
                    args.ffn_post_norm.d_ptr,
                    1.0,
                    0,
                    0,
                    0,
                    args.n_embd,
                    args.rms_eps,
                ) {
                    return false;
                }
                self.run_gemma4_ple_tail(
                    ple_arg,
                    args.n_embd,
                    args.rms_eps,
                    args.layer_output_scale,
                    args.next_attn_norm,
                    d_q8_ptr,
                )
            } else {
                let next_an = args.next_attn_norm.map(|n| n.d_ptr).unwrap_or(0);
                if !self.launch_post_norm_add_norm_q8(
                    self.ws.d_state_x,
                    self.ws.d_out,
                    args.ffn_post_norm.d_ptr,
                    args.layer_output_scale,
                    next_an,
                    if next_an != 0 { self.ws.d_norm } else { 0 },
                    if next_an != 0 { d_q8_ptr } else { 0 },
                    args.n_embd,
                    args.rms_eps,
                ) {
                    return false;
                }
                self.precomputed_attn_norm = next_an != 0;
                true
            }
        }
    }

    /// Kjører ETT Gemma 4 Dense-lag med **PARALLELL HYBRID SPLIT-FFN**:
    /// - Attention + FP16 KV-cache kjøres 100 % på GPU.
    /// - `ffn_in` (~15 KB) lastes ned asynkront + `CUevent` registreres.
    /// - GPU-FFN (`0..gpu_inter`) køes UMIDDELBART før `cuEventSynchronize`.
    /// - CPU-FFN (`gpu_inter..ffn_inter`) kjører 100 % PARALLELT på alle fysiske CPU-kjerner mens GPU regner!
    /// - `cpu_out` (~15 KB) lastes opp asynkront og kombineres på GPU via `post_norm_add2_rms_norm_q8_1_f32`!
    pub fn run_gemma4_dense_split_ffn_layer<F>(
        &mut self,
        args: &Gemma4GpuSplitFfnArgs<'_>,
        own_kv: Option<&mut CudaKvCacheF16>,
        shared_kv: Option<&CudaKvCacheF16>,
        ffn_in_host: &mut [f32],
        cpu_out_host: &mut [f32],
        cpu_ffn_fn: F,
    ) -> bool
    where
        F: FnOnce(&[f32], &mut [f32]) -> bool,
    {
        if self.capturing_graph || ffn_in_host.len() < args.n_embd || cpu_out_host.len() < args.n_embd
        {
            return false;
        }
        let q_dim = args.n_heads * args.head_dim;
        let kv_dim = args.n_kv_heads * args.head_dim;
        let need_state = (q_dim.max(args.n_embd).max(q_dim + 2 * kv_dim)) * 4;
        if need_state > self.ws.state_cap_bytes {
            return false;
        }
        let gpu_inter = args.gpu_ffn.map(|g| g.3).unwrap_or(0);
        let inter_bytes = gpu_inter * 4;
        unsafe {
            if !self.engine.ensure_ws_capacity(
                &mut self.ws,
                0,
                args.n_embd * 4,
                inter_bytes,
                inter_bytes,
            ) {
                return false;
            }

            if !self.run_gemma4_attn_to_out(
                args.n_embd,
                args.n_heads,
                args.n_kv_heads,
                args.head_dim,
                args.rope_dim,
                args.rope_base,
                args.rms_eps,
                args.pos,
                false,
                args.has_kv,
                args.start_t,
                args.end_t,
                args.attn_norm,
                args.attn_qkv,
                args.attn_q,
                args.attn_k,
                args.attn_v,
                args.attn_q_norm,
                args.attn_k_norm,
                args.rope_freqs,
                args.attn_output,
                own_kv,
                shared_kv,
            ) {
                return false;
            }

            let can_q8_embd = args.n_embd % 32 == 0 && (args.n_embd / 32) * 40 <= self.ws.q8_cap_bytes;
            let d_q8_ptr = if can_q8_embd { self.ws.d_q8 } else { 0 };

            // Post-attention norm + residual + ffn_norm -> `d_norm` (f32) og `d_q8` (Q8_1)
            if !self.launch_post_norm_add_norm_q8(
                self.ws.d_state_x,
                self.ws.d_out,
                args.attn_post_norm.d_ptr,
                1.0,
                args.ffn_norm.d_ptr,
                self.ws.d_norm,
                d_q8_ptr,
                args.n_embd,
                args.rms_eps,
            ) {
                return false;
            }

            let embd_bytes = args.n_embd * 4;
            let has_event_overlap = self.ws.sync_event != 0
                && self.engine.stream != 0
                && !self.ws.h_out_pinned.is_null()
                && embd_bytes <= self.ws.h_out_cap_bytes
                && self.engine.cu_memcpy_dtoh_async.is_some()
                && self.engine.cu_event_record.is_some()
                && self.engine.cu_event_sync.is_some();

            if has_event_overlap {
                // 1. Kø 15 KB async D2H av `d_norm` + event FØR GPU-FFN starter!
                if (self.engine.cu_memcpy_dtoh_async.unwrap())(
                    self.ws.h_out_pinned,
                    self.ws.d_norm,
                    embd_bytes,
                    self.engine.stream,
                ) != 0
                    || (self.engine.cu_event_record.unwrap())(
                        self.ws.sync_event,
                        self.engine.stream,
                    ) != 0
                {
                    return false;
                }
                // 2. Kø GPU-FFN UMIDDELBART på samme strøm (begynner å kjøre på GPU mens CPU venter/kjører!)
                if let Some((g_gpu, u_gpu, d_gpu, g_inter)) = args.gpu_ffn {
                    let d_q8_ffn = if can_q8_embd { Some(self.ws.d_q8) } else { None };
                    if !self.launch_ffn_block_to_out(
                        g_gpu,
                        u_gpu,
                        d_gpu,
                        self.ws.d_norm,
                        d_q8_ffn,
                        self.ws.d_out,
                        args.n_embd,
                        g_inter,
                        true,
                    ) {
                        return false;
                    }
                }
                // 3. Flush WDDM-kø + vent KUN på at 15 KB `ffn_in`-D2H er klar (GPU-FFN kjører samtidig!)
                if let Some(ev_q) = self.engine.cu_event_query {
                    let _ = ev_q(self.ws.sync_event);
                }
                if (self.engine.cu_event_sync.unwrap())(self.ws.sync_event) != 0 {
                    return false;
                }
                std::ptr::copy_nonoverlapping(
                    self.ws.h_out_pinned as *const u8,
                    ffn_in_host.as_mut_ptr() as *mut u8,
                    embd_bytes,
                );
            } else {
                // Fallback uten CUevent: last ned først, kø GPU-FFN, kjør CPU-FFN samtidig!
                if !self
                    .engine
                    .dtoh_fast(&self.ws, &mut ffn_in_host[..args.n_embd], self.ws.d_norm)
                {
                    return false;
                }
                if let Some((g_gpu, u_gpu, d_gpu, g_inter)) = args.gpu_ffn {
                    let d_q8_ffn = if can_q8_embd { Some(self.ws.d_q8) } else { None };
                    if !self.launch_ffn_block_to_out(
                        g_gpu,
                        u_gpu,
                        d_gpu,
                        self.ws.d_norm,
                        d_q8_ffn,
                        self.ws.d_out,
                        args.n_embd,
                        g_inter,
                        true,
                    ) {
                        return false;
                    }
                }
            }

            // 4. Kjør CPU-halvdelen av FFN 100 % parallelt mens GPU fullfører sin FFN-del!
            if !cpu_ffn_fn(&ffn_in_host[..args.n_embd], &mut cpu_out_host[..args.n_embd]) {
                return false;
            }

            // 5. Last opp 15 KB `cpu_out` asynkront til `d_moe_cpu` og kombiner på GPU!
            if !self.htod_staged_async(self.ws.d_moe_cpu, &cpu_out_host[..args.n_embd]) {
                return false;
            }

            let has_gpu_ffn = args.gpu_ffn.is_some();
            if let Some(ref ple_arg) = args.ple {
                let ok_comb = if has_gpu_ffn {
                    self.launch_post_norm_add2_norm_q8(
                        self.ws.d_state_x,
                        self.ws.d_out,
                        self.ws.d_moe_cpu,
                        args.ffn_post_norm.d_ptr,
                        1.0,
                        0,
                        0,
                        0,
                        args.n_embd,
                        args.rms_eps,
                    )
                } else {
                    self.launch_post_norm_add_norm_q8(
                        self.ws.d_state_x,
                        self.ws.d_moe_cpu,
                        args.ffn_post_norm.d_ptr,
                        1.0,
                        0,
                        0,
                        0,
                        args.n_embd,
                        args.rms_eps,
                    )
                };
                if !ok_comb {
                    return false;
                }
                self.run_gemma4_ple_tail(
                    ple_arg,
                    args.n_embd,
                    args.rms_eps,
                    args.layer_output_scale,
                    args.next_attn_norm,
                    d_q8_ptr,
                )
            } else {
                let next_an = args.next_attn_norm.map(|n| n.d_ptr).unwrap_or(0);
                let ok_comb = if has_gpu_ffn {
                    self.launch_post_norm_add2_norm_q8(
                        self.ws.d_state_x,
                        self.ws.d_out,
                        self.ws.d_moe_cpu,
                        args.ffn_post_norm.d_ptr,
                        args.layer_output_scale,
                        next_an,
                        if next_an != 0 { self.ws.d_norm } else { 0 },
                        if next_an != 0 { d_q8_ptr } else { 0 },
                        args.n_embd,
                        args.rms_eps,
                    )
                } else {
                    self.launch_post_norm_add_norm_q8(
                        self.ws.d_state_x,
                        self.ws.d_moe_cpu,
                        args.ffn_post_norm.d_ptr,
                        args.layer_output_scale,
                        next_an,
                        if next_an != 0 { self.ws.d_norm } else { 0 },
                        if next_an != 0 { d_q8_ptr } else { 0 },
                        args.n_embd,
                        args.rms_eps,
                    )
                };
                if !ok_comb {
                    return false;
                }
                self.precomputed_attn_norm = next_an != 0;
                true
            }
        }
    }

    /// Kjører indirekte indekserte GPU MoE-eksperter (`gate+up+GeGLU` + `down_acc`) i kun **2 kernel-lanseringer**
    /// for ALLE top-K eksperter samtidig! Hopper automatisk over `exp_id >= gpu_expert_count` i Hybrid-modus!
    unsafe fn launch_gemma4_moe_exps_gpu(
        &self,
        exps: &Gemma4GpuMoeExps<'_>,
        n_embd: usize,
        n_ff_exp: usize,
        top_k: usize,
        gpu_expert_count: usize,
    ) -> bool {
        let (d_wg, d_wu, gu_dtype, d_wd, dn_dtype) = match exps {
            Gemma4GpuMoeExps::None => return true,
            Gemma4GpuMoeExps::Merged { gate_up, down } => {
                (gate_up.d_ptr, 0u64, gate_up.dtype, down.d_ptr, down.dtype)
            }
            Gemma4GpuMoeExps::Separate { gate, up, down } => {
                if gate.dtype != up.dtype {
                    return false;
                }
                (gate.d_ptr, up.d_ptr, gate.dtype, down.d_ptr, down.dtype)
            }
        };
        if gpu_expert_count == 0 {
            return true;
        }
        let need_exp_q8 = top_k * (n_ff_exp / 32) * 40;
        let need_exp_f32 = top_k * n_ff_exp * 4;
        if need_exp_q8 > 512 * 1024 || need_exp_f32 > 512 * 1024 {
            return false;
        }

        let dn_is_f32 = dn_dtype == GgmlDType::F32;
        let cap = self.engine.max_grid_x.load(Ordering::Relaxed).max(8);

        // Steg 1: Batched Gate+Up+GeGLU (gridDim.y = top_k!)
        if gu_dtype == GgmlDType::F32 {
            let mut a_wg = d_wg;
            let mut a_wu = d_wu;
            let mut a_x = self.ws.d_moe_in;
            let mut a_ids = self.ws.d_exp_ids;
            let mut a_of = self.ws.d_exp_f32;
            let mut a_nff = n_ff_exp as i32;
            let mut a_k = n_embd as i32;
            let mut a_gec = gpu_expert_count as i32;
            let mut params: [*mut c_void; 8] = [
                &mut a_wg as *mut u64 as *mut c_void,
                &mut a_wu as *mut u64 as *mut c_void,
                &mut a_x as *mut u64 as *mut c_void,
                &mut a_ids as *mut u64 as *mut c_void,
                &mut a_of as *mut u64 as *mut c_void,
                &mut a_nff as *mut i32 as *mut c_void,
                &mut a_k as *mut i32 as *mut c_void,
                &mut a_gec as *mut i32 as *mut c_void,
            ];
            let grid_x = (((n_ff_exp as u32) + 3) / 4).min(cap).max(1);
            if (self.engine.cu_launch_kernel)(
                self.engine.fn_moe_gu_f32,
                grid_x,
                top_k as u32,
                1,
                128,
                1,
                1,
                0,
                self.engine.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != 0
            {
                return false;
            }
            if !dn_is_f32 {
                if n_ff_exp % 32 != 0
                    || !self
                        .engine
                        .launch_quantize_q8_1(self.ws.d_exp_f32, self.ws.d_q8_exp, top_k, n_ff_exp)
                {
                    return false;
                }
            }
        } else {
            let gu_fn = match gu_dtype {
                GgmlDType::Q4_0 => self.engine.fn_moe_gu_q4_0,
                GgmlDType::Q5_1 => self.engine.fn_moe_gu_q5_1,
                GgmlDType::MXFP4 => self.engine.fn_moe_gu_mxfp4,
                GgmlDType::Q8_0 => self.engine.fn_moe_gu_q8_0,
                GgmlDType::Q4K => self.engine.fn_moe_gu_q4k,
                _ => return false,
            };
            if n_ff_exp % 32 != 0 || n_embd % gu_dtype.block_size() != 0 {
                return false;
            }
            let mut a_wg = d_wg;
            let mut a_wu = d_wu;
            let mut a_x = self.ws.d_q8_moe;
            let mut a_ids = self.ws.d_exp_ids;
            let mut a_of = if dn_is_f32 { self.ws.d_exp_f32 } else { 0u64 };
            let mut a_oq = if dn_is_f32 { 0u64 } else { self.ws.d_q8_exp };
            let mut a_nff = n_ff_exp as i32;
            let mut a_k = n_embd as i32;
            let mut a_gec = gpu_expert_count as i32;
            let mut params: [*mut c_void; 9] = [
                &mut a_wg as *mut u64 as *mut c_void,
                &mut a_wu as *mut u64 as *mut c_void,
                &mut a_x as *mut u64 as *mut c_void,
                &mut a_ids as *mut u64 as *mut c_void,
                &mut a_of as *mut u64 as *mut c_void,
                &mut a_oq as *mut u64 as *mut c_void,
                &mut a_nff as *mut i32 as *mut c_void,
                &mut a_k as *mut i32 as *mut c_void,
                &mut a_gec as *mut i32 as *mut c_void,
            ];
            let grid_x = ((n_ff_exp / 32) as u32).min(cap).max(1);
            if (self.engine.cu_launch_kernel)(
                gu_fn,
                grid_x,
                top_k as u32,
                1,
                256,
                1,
                1,
                0,
                self.engine.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != 0
            {
                return false;
            }
        }

        // Steg 2: Batched Down + Weighted Accumulate -> `ws.d_moe_cur` (1 launch for alle top-K eksperter!)
        let (dn_fn, d_h_in) = match dn_dtype {
            GgmlDType::Q4_0 => (self.engine.fn_moe_dn_q4_0, self.ws.d_q8_exp),
            GgmlDType::Q5_1 => (self.engine.fn_moe_dn_q5_1, self.ws.d_q8_exp),
            GgmlDType::MXFP4 => (self.engine.fn_moe_dn_mxfp4, self.ws.d_q8_exp),
            GgmlDType::Q8_0 => (self.engine.fn_moe_dn_q8_0, self.ws.d_q8_exp),
            GgmlDType::F32 => (self.engine.fn_moe_dn_f32, self.ws.d_exp_f32),
            _ => return false,
        };
        if !dn_is_f32 && n_ff_exp % 32 != 0 {
            return false;
        }
        let mut a_wd = d_wd;
        let mut a_h = d_h_in;
        let mut a_ids = self.ws.d_exp_ids;
        let mut a_w = self.ws.d_exp_weights;
        let mut a_out = self.ws.d_moe_cur;
        let mut a_n = n_embd as i32;
        let mut a_k = n_ff_exp as i32;
        let mut a_tk = top_k as i32;
        let mut a_gec = gpu_expert_count as i32;
        let mut params: [*mut c_void; 9] = [
            &mut a_wd as *mut u64 as *mut c_void,
            &mut a_h as *mut u64 as *mut c_void,
            &mut a_ids as *mut u64 as *mut c_void,
            &mut a_w as *mut u64 as *mut c_void,
            &mut a_out as *mut u64 as *mut c_void,
            &mut a_n as *mut i32 as *mut c_void,
            &mut a_k as *mut i32 as *mut c_void,
            &mut a_tk as *mut i32 as *mut c_void,
            &mut a_gec as *mut i32 as *mut c_void,
        ];
        let grid_x = (((n_embd as u32) + 3) / 4).min(cap).max(1);
        (self.engine.cu_launch_kernel)(
            dn_fn,
            grid_x,
            1,
            1,
            128,
            1,
            1,
            0,
            self.engine.stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        ) == 0
    }

    /// Kjører ETT komplett Gemma 4 MoE-lag (26B-A4B) inne i `CudaDecodeSession`:
    /// - Full GPU (`gpu_expert_count >= n_expert`): 100 % null-sync VRAM + CUDA Graph-kompatibel!
    /// - Hybrid (`gpu_expert_count < n_expert`): GPU Attention + GPU Router + GPU Shared MLP + GPU-eksperter
    ///   100 % OVERLAPPET i parallell med CPU-eksperter via `CUevent` (~22 KB PCIe/lag i stedet for 7 syncs)!
    pub fn run_gemma4_moe_layer<F>(
        &mut self,
        args: &Gemma4GpuMoeLayerArgs<'_>,
        own_kv: Option<&mut CudaKvCacheF16>,
        shared_kv: Option<&CudaKvCacheF16>,
        moe_in_host: &mut [f32],
        cpu_moe_out_host: &mut [f32],
        cpu_experts_fn: Option<F>,
    ) -> bool
    where
        F: FnOnce(&[f32], &[(usize, f32)], &mut [f32]) -> bool,
    {
        if args.n_expert > 512 || args.top_k > 16 || args.top_k == 0 {
            return false;
        }
        let is_full_gpu_exps =
            args.gpu_expert_count >= args.n_expert && !matches!(args.exps, Gemma4GpuMoeExps::None);
        if self.capturing_graph && !is_full_gpu_exps {
            return false;
        }
        let q_dim = args.n_heads * args.head_dim;
        let kv_dim = args.n_kv_heads * args.head_dim;
        let need_state = (q_dim.max(args.n_embd).max(q_dim + 2 * kv_dim)) * 4;
        if need_state > self.ws.state_cap_bytes {
            return false;
        }
        let inter_bytes = args.shared_ffn_inter.max(args.n_expert) * 4;
        unsafe {
            if self.capturing_graph {
                if args.n_embd * 4 > self.ws.out_cap_bytes
                    || inter_bytes > self.ws.inter1_cap_bytes
                    || inter_bytes > self.ws.inter2_cap_bytes
                {
                    return false;
                }
            } else if !self.engine.ensure_ws_capacity(
                &mut self.ws,
                0,
                args.n_embd * 4,
                inter_bytes,
                inter_bytes,
            ) {
                return false;
            }

            // 1. Attention + KV-cache + Flash-Decode + O-proj -> `ws.d_out`
            if !self.run_gemma4_attn_to_out(
                args.n_embd,
                args.n_heads,
                args.n_kv_heads,
                args.head_dim,
                args.rope_dim,
                args.rope_base,
                args.rms_eps,
                args.pos,
                args.is_swa,
                args.has_kv,
                args.start_t,
                args.end_t,
                args.attn_norm,
                args.attn_qkv,
                args.attn_q,
                args.attn_k,
                args.attn_v,
                args.attn_q_norm,
                args.attn_k_norm,
                args.rope_freqs,
                args.attn_output,
                own_kv,
                shared_kv,
            ) {
                return false;
            }

            let can_q8_embd = args.n_embd % 32 == 0
                && (args.n_embd / 32) * 40 <= self.ws.q8_cap_bytes
                && (args.n_embd / 32) * 40 <= 256 * 1024;
            let d_q8_mlp = if can_q8_embd { self.ws.d_q8 } else { 0 };
            let d_q8_moe = if can_q8_embd { self.ws.d_q8_moe } else { 0 };

            // 2. Super-fusjonert Attention post_norm + residual + 3 MoE-innganger (`mlp_in`, `moe_in`, `router_in`) + Q8_1!
            {
                let mut a_x = self.ws.d_state_x;
                let mut a_ap = self.ws.d_out;
                let mut a_apn = args.attn_post_norm.d_ptr;
                let mut a_fn = args.ffn_norm.d_ptr;
                let mut a_pf2 = args.pre_ffw_norm_2.d_ptr;
                let mut a_gis = args.gate_inp_scale.d_ptr;
                let mut a_omlp = self.ws.d_norm;
                let mut a_omlpq = d_q8_mlp;
                let mut a_omoe = self.ws.d_moe_in;
                let mut a_omoeq = d_q8_moe;
                let mut a_or = self.ws.d_router_in;
                let mut a_dim = args.n_embd as i32;
                let mut a_eps = args.rms_eps;
                let mut params: [*mut c_void; 13] = [
                    &mut a_x as *mut u64 as *mut c_void,
                    &mut a_ap as *mut u64 as *mut c_void,
                    &mut a_apn as *mut u64 as *mut c_void,
                    &mut a_fn as *mut u64 as *mut c_void,
                    &mut a_pf2 as *mut u64 as *mut c_void,
                    &mut a_gis as *mut u64 as *mut c_void,
                    &mut a_omlp as *mut u64 as *mut c_void,
                    &mut a_omlpq as *mut u64 as *mut c_void,
                    &mut a_omoe as *mut u64 as *mut c_void,
                    &mut a_omoeq as *mut u64 as *mut c_void,
                    &mut a_or as *mut u64 as *mut c_void,
                    &mut a_dim as *mut i32 as *mut c_void,
                    &mut a_eps as *mut f32 as *mut c_void,
                ];
                if (self.engine.cu_launch_kernel)(
                    self.engine.fn_gemma4_moe_post_attn_prep,
                    1,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.engine.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != 0
                {
                    return false;
                }
            }

            // 3. GPU Router (`gate_inp`) -> `ws.d_inter2`, deretter GPU Softmax + Top-K + Down-Scale -> `d_exp_ids` / `d_exp_weights`!
            let d_q8_router = if args.n_embd % 32 == 0
                && self.engine.q8_1_kernel_for_dtype(args.gate_inp.dtype).is_some()
                && (args.n_embd / 32) * 40 <= 512 * 1024
                && self
                    .engine
                    .launch_quantize_q8_1(self.ws.d_router_in, self.ws.d_q8_exp, 1, args.n_embd)
            {
                Some(self.ws.d_q8_exp)
            } else {
                None
            };
            if !self.engine.launch_matmul_1tok_smart(
                args.gate_inp.d_ptr,
                args.gate_inp.dtype,
                self.ws.d_router_in,
                d_q8_router,
                self.ws.d_inter2,
                args.n_expert,
                args.n_embd,
            ) {
                return false;
            }
            {
                let mut a_rl = self.ws.d_inter2;
                let mut a_ds = args.down_exps_scale.map(|b| b.d_ptr).unwrap_or(0u64);
                let mut a_ids = self.ws.d_exp_ids;
                let mut a_w = self.ws.d_exp_weights;
                let mut a_ne = args.n_expert as i32;
                let mut a_tk = args.top_k as i32;
                let mut params: [*mut c_void; 6] = [
                    &mut a_rl as *mut u64 as *mut c_void,
                    &mut a_ds as *mut u64 as *mut c_void,
                    &mut a_ids as *mut u64 as *mut c_void,
                    &mut a_w as *mut u64 as *mut c_void,
                    &mut a_ne as *mut i32 as *mut c_void,
                    &mut a_tk as *mut i32 as *mut c_void,
                ];
                if (self.engine.cu_launch_kernel)(
                    self.engine.fn_gemma4_moe_router_topk,
                    1,
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    self.engine.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != 0
                {
                    return false;
                }
            }

            let d_q8_mlp_opt = if can_q8_embd { Some(self.ws.d_q8) } else { None };
            let mut d_moe_gpu_ptr = 0u64;
            let mut d_moe_cpu_ptr = 0u64;

            if is_full_gpu_exps {
                // --- FULL GPU ZERO-SYNC MoE (0 PCIe-kopier, CUDA Graph-klar!) ---
                if !self.launch_ffn_block_to_out(
                    args.ffn_gate,
                    args.ffn_up,
                    args.ffn_down,
                    self.ws.d_norm,
                    d_q8_mlp_opt,
                    self.ws.d_out,
                    args.n_embd,
                    args.shared_ffn_inter,
                    true,
                ) || !self.launch_gemma4_moe_exps_gpu(
                    &args.exps,
                    args.n_embd,
                    args.n_ff_exp,
                    args.top_k,
                    args.gpu_expert_count,
                ) {
                    return false;
                }
                d_moe_gpu_ptr = self.ws.d_moe_cur;
            } else {
                // --- HYBRID EVENT-OVERLAPPET MoE (GPU Shared+GPU-eksperter || CPU-eksperter samtidig!) ---
                let Some(cpu_fn) = cpu_experts_fn else {
                    return false;
                };
                if moe_in_host.len() < args.n_embd || cpu_moe_out_host.len() < args.n_embd {
                    return false;
                }
                let embd_bytes = args.n_embd * 4;
                let tk_bytes = args.top_k * 4;
                let off_ids = (embd_bytes + 63) & !63;
                let off_w = (off_ids + tk_bytes + 63) & !63;
                let total_d2h = off_w + tk_bytes;

                let has_event_overlap = self.ws.sync_event != 0
                    && self.engine.stream != 0
                    && !self.ws.h_out_pinned.is_null()
                    && total_d2h <= self.ws.h_out_cap_bytes
                    && self.engine.cu_memcpy_dtoh_async.is_some()
                    && self.engine.cu_event_record.is_some()
                    && self.engine.cu_event_sync.is_some();

                let mut exp_ids = [0i32; 16];
                let mut exp_weights = [0.0f32; 16];

                if has_event_overlap {
                    let dtoh = self.engine.cu_memcpy_dtoh_async.unwrap();
                    let p_base = self.ws.h_out_pinned as *mut u8;
                    if dtoh(p_base as *mut c_void, self.ws.d_moe_in, embd_bytes, self.engine.stream) != 0
                        || dtoh(
                            p_base.add(off_ids) as *mut c_void,
                            self.ws.d_exp_ids,
                            tk_bytes,
                            self.engine.stream,
                        ) != 0
                        || dtoh(
                            p_base.add(off_w) as *mut c_void,
                            self.ws.d_exp_weights,
                            tk_bytes,
                            self.engine.stream,
                        ) != 0
                        || (self.engine.cu_event_record.unwrap())(
                            self.ws.sync_event,
                            self.engine.stream,
                        ) != 0
                    {
                        return false;
                    }

                    // Kø GPU Shared MLP + evt. GPU-eksperter UMIDDELBART før vi synker eventet!
                    if !self.launch_ffn_block_to_out(
                        args.ffn_gate,
                        args.ffn_up,
                        args.ffn_down,
                        self.ws.d_norm,
                        d_q8_mlp_opt,
                        self.ws.d_out,
                        args.n_embd,
                        args.shared_ffn_inter,
                        true,
                    ) {
                        return false;
                    }
                    if args.gpu_expert_count > 0 && !matches!(args.exps, Gemma4GpuMoeExps::None) {
                        if !self.launch_gemma4_moe_exps_gpu(
                            &args.exps,
                            args.n_embd,
                            args.n_ff_exp,
                            args.top_k,
                            args.gpu_expert_count,
                        ) {
                            return false;
                        }
                        d_moe_gpu_ptr = self.ws.d_moe_cur;
                    }

                    // Flush WDDM + vent kun på 11 KB D2H (GPU kjører Shared MLP + GPU-eksperter nå!)
                    if let Some(ev_q) = self.engine.cu_event_query {
                        let _ = ev_q(self.ws.sync_event);
                    }
                    if (self.engine.cu_event_sync.unwrap())(self.ws.sync_event) != 0 {
                        return false;
                    }
                    std::ptr::copy_nonoverlapping(
                        p_base,
                        moe_in_host.as_mut_ptr() as *mut u8,
                        embd_bytes,
                    );
                    std::ptr::copy_nonoverlapping(
                        p_base.add(off_ids),
                        exp_ids.as_mut_ptr() as *mut u8,
                        tk_bytes,
                    );
                    std::ptr::copy_nonoverlapping(
                        p_base.add(off_w),
                        exp_weights.as_mut_ptr() as *mut u8,
                        tk_bytes,
                    );
                } else {
                    if let Some(sync) = self.engine.cu_stream_sync {
                        if self.engine.stream != 0 && sync(self.engine.stream) != 0 {
                            return false;
                        }
                    }
                    if (self.engine.cu_memcpy_dtoh)(
                        moe_in_host.as_mut_ptr() as *mut c_void,
                        self.ws.d_moe_in,
                        embd_bytes,
                    ) != 0
                        || (self.engine.cu_memcpy_dtoh)(
                            exp_ids.as_mut_ptr() as *mut c_void,
                            self.ws.d_exp_ids,
                            tk_bytes,
                        ) != 0
                        || (self.engine.cu_memcpy_dtoh)(
                            exp_weights.as_mut_ptr() as *mut c_void,
                            self.ws.d_exp_weights,
                            tk_bytes,
                        ) != 0
                    {
                        return false;
                    }
                    if !self.launch_ffn_block_to_out(
                        args.ffn_gate,
                        args.ffn_up,
                        args.ffn_down,
                        self.ws.d_norm,
                        d_q8_mlp_opt,
                        self.ws.d_out,
                        args.n_embd,
                        args.shared_ffn_inter,
                        true,
                    ) {
                        return false;
                    }
                    if args.gpu_expert_count > 0 && !matches!(args.exps, Gemma4GpuMoeExps::None) {
                        if !self.launch_gemma4_moe_exps_gpu(
                            &args.exps,
                            args.n_embd,
                            args.n_ff_exp,
                            args.top_k,
                            args.gpu_expert_count,
                        ) {
                            return false;
                        }
                        d_moe_gpu_ptr = self.ws.d_moe_cur;
                    }
                }

                // Filtrer CPU-bosatte eksperter og kjør dem 100 % parallelt med GPU!
                let mut cpu_sel: Vec<(usize, f32)> = Vec::with_capacity(args.top_k);
                let gpu_cnt = if d_moe_gpu_ptr != 0 {
                    args.gpu_expert_count
                } else {
                    0
                };
                for k in 0..args.top_k {
                    let eid = exp_ids[k];
                    if eid >= 0 && (eid as usize) >= gpu_cnt {
                        cpu_sel.push((eid as usize, exp_weights[k]));
                    }
                }
                if !cpu_sel.is_empty() {
                    cpu_moe_out_host[..args.n_embd].fill(0.0);
                    if !cpu_fn(
                        &moe_in_host[..args.n_embd],
                        &cpu_sel,
                        &mut cpu_moe_out_host[..args.n_embd],
                    ) {
                        return false;
                    }
                    if !self.htod_staged_async(self.ws.d_moe_cpu, &cpu_moe_out_host[..args.n_embd]) {
                        return false;
                    }
                    d_moe_cpu_ptr = self.ws.d_moe_cpu;
                }
            }

            // 4. Super-fusjonert MoE combine + 3x RMSNorm + residual * scale + neste lag attn_norm + Q8_1!
            let next_an = args.next_attn_norm.map(|n| n.d_ptr).unwrap_or(0);
            let mut a_x = self.ws.d_state_x;
            let mut a_mlp = self.ws.d_out;
            let mut a_mg = d_moe_gpu_ptr;
            let mut a_mc = d_moe_cpu_ptr;
            let mut a_p1 = args.post_ffw_norm_1.d_ptr;
            let mut a_p2 = args.post_ffw_norm_2.d_ptr;
            let mut a_fpn = args.ffn_post_norm.d_ptr;
            let mut a_sc = args.layer_output_scale;
            let mut a_nan = next_an;
            let mut a_of = if next_an != 0 { self.ws.d_norm } else { 0 };
            let mut a_oq = if next_an != 0 { d_q8_mlp } else { 0 };
            let mut a_dim = args.n_embd as i32;
            let mut a_eps = args.rms_eps;
            let mut params: [*mut c_void; 13] = [
                &mut a_x as *mut u64 as *mut c_void,
                &mut a_mlp as *mut u64 as *mut c_void,
                &mut a_mg as *mut u64 as *mut c_void,
                &mut a_mc as *mut u64 as *mut c_void,
                &mut a_p1 as *mut u64 as *mut c_void,
                &mut a_p2 as *mut u64 as *mut c_void,
                &mut a_fpn as *mut u64 as *mut c_void,
                &mut a_sc as *mut f32 as *mut c_void,
                &mut a_nan as *mut u64 as *mut c_void,
                &mut a_of as *mut u64 as *mut c_void,
                &mut a_oq as *mut u64 as *mut c_void,
                &mut a_dim as *mut i32 as *mut c_void,
                &mut a_eps as *mut f32 as *mut c_void,
            ];
            if (self.engine.cu_launch_kernel)(
                self.engine.fn_gemma4_moe_combine_post_norm_q8,
                1,
                1,
                1,
                256,
                1,
                1,
                0,
                self.engine.stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            ) != 0
            {
                return false;
            }
            self.precomputed_attn_norm = next_an != 0;
            true
        }
    }

    /// Kjører ETT komplett Standard Transformer-lag (Llama 3 / Qwen 3 / Gemma 2/3 / Mistral / Phi-4) 100 % i VRAM!
    pub fn run_standard_layer(
        &mut self,
        args: &StandardGpuLayerArgs<'_>,
        kv: &mut CudaKvCacheF16,
    ) -> bool {
        let q_dim = args.n_heads * args.head_dim;
        let kv_dim = args.n_kv_heads * args.head_dim;
        let need_state = q_dim.max(args.n_embd).max(kv_dim) * 4;
        if need_state > self.ws.state_cap_bytes {
            return false;
        }
        let inter_bytes = args.ffn_inter * 4;
        unsafe {
            if !self
                .engine
                .ensure_ws_capacity(&mut self.ws, 0, args.n_embd * 4, inter_bytes, inter_bytes)
            {
                return false;
            }
            let can_q8_embd = args.n_embd % 32 == 0 && (args.n_embd / 32) * 40 <= self.ws.q8_cap_bytes;
            let d_q8_ptr = if can_q8_embd { self.ws.d_q8 } else { 0 };
            if !self.precomputed_attn_norm {
                if !self.launch_post_norm_add_norm_q8(
                    self.ws.d_state_x,
                    0,
                    0,
                    1.0,
                    args.attn_norm.d_ptr,
                    self.ws.d_norm,
                    d_q8_ptr,
                    args.n_embd,
                    args.rms_eps,
                ) {
                    return false;
                }
            }
            self.precomputed_attn_norm = false;
            let d_q8 = if can_q8_embd { Some(self.ws.d_q8) } else { None };
            let fused_std_qkv = if let (Some(dq8), true) = (
                d_q8,
                args.attn_q.dtype == args.attn_k.dtype && args.attn_q.dtype == args.attn_v.dtype,
            ) {
                self.launch_qkv_fused(
                    args.attn_q.dtype,
                    args.attn_q.d_ptr,
                    args.attn_k.d_ptr,
                    args.attn_v.d_ptr,
                    dq8,
                    self.ws.d_q,
                    self.ws.d_k,
                    self.ws.d_v,
                    q_dim,
                    kv_dim,
                    kv_dim,
                    args.n_embd,
                )
            } else {
                None
            };
            if let Some(ok) = fused_std_qkv {
                if !ok {
                    return false;
                }
            } else if !self.engine.launch_matmul_1tok_smart(
                args.attn_q.d_ptr,
                args.attn_q.dtype,
                self.ws.d_norm,
                d_q8,
                self.ws.d_q,
                q_dim,
                args.n_embd,
            ) || !self.engine.launch_matmul_1tok_smart(
                args.attn_k.d_ptr,
                args.attn_k.dtype,
                self.ws.d_norm,
                d_q8,
                self.ws.d_k,
                kv_dim,
                args.n_embd,
            ) || !self.engine.launch_matmul_1tok_smart(
                args.attn_v.d_ptr,
                args.attn_v.dtype,
                self.ws.d_norm,
                d_q8,
                self.ws.d_v,
                kv_dim,
                args.n_embd,
            ) {
                return false;
            }
            if let Some(qn) = args.attn_q_norm {
                if !self.launch_rms_norm(
                    self.ws.d_q,
                    qn.d_ptr,
                    self.ws.d_q,
                    args.n_heads,
                    args.head_dim,
                    args.rms_eps,
                ) {
                    return false;
                }
            }
            if let Some(kn) = args.attn_k_norm {
                if !self.launch_rms_norm(
                    self.ws.d_k,
                    kn.d_ptr,
                    self.ws.d_k,
                    args.n_kv_heads,
                    args.head_dim,
                    args.rms_eps,
                ) {
                    return false;
                }
            }
            if args.use_neox_rope {
                if !self.launch_rope_neox(
                    self.ws.d_q,
                    args.n_heads,
                    args.head_dim,
                    args.rope_dim,
                    args.pos,
                    args.rope_base,
                    0,
                ) || !self.launch_rope_neox(
                    self.ws.d_k,
                    args.n_kv_heads,
                    args.head_dim,
                    args.rope_dim,
                    args.pos,
                    args.rope_base,
                    0,
                ) {
                    return false;
                }
            } else if !self.launch_rope_norm(
                self.ws.d_q,
                args.n_heads,
                args.head_dim,
                args.rope_dim,
                args.pos,
                args.rope_base,
            ) || !self.launch_rope_norm(
                self.ws.d_k,
                args.n_kv_heads,
                args.head_dim,
                args.rope_dim,
                args.pos,
                args.rope_base,
            ) {
                return false;
            }
            let ao_uses_q8 = q_dim % 32 == 0
                && args.head_dim % 32 == 0
                && (q_dim / 32) * 40 <= self.ws.q8_cap_bytes
                && self.engine.q8_1_kernel_for_dtype(args.attn_output.dtype).is_some();
            let d_ao_q8_ptr = if ao_uses_q8 { self.ws.d_q8 } else { 0 };
            if !self.launch_kv_append(self.ws.d_k, self.ws.d_v, kv, args.pos)
                || !self.launch_flash_attn(
                    self.ws.d_q,
                    kv,
                    self.ws.d_attn_out,
                    d_ao_q8_ptr,
                    args.n_heads,
                    args.n_kv_heads,
                    args.head_dim,
                    args.start_t,
                    args.end_t,
                    false,
                    args.attn_scale,
                    args.attn_softcap,
                )
            {
                return false;
            }
            let d_q8_ao = if ao_uses_q8 {
                Some(self.ws.d_q8)
            } else {
                self.engine
                    .maybe_quantize_q8_for_1tok(&self.ws, self.ws.d_attn_out, 1, q_dim)
            };
            let d_apn = args.attn_post_norm.map(|p| p.d_ptr).unwrap_or(0);
            if !self.engine.launch_matmul_1tok_smart(
                args.attn_output.d_ptr,
                args.attn_output.dtype,
                self.ws.d_attn_out,
                d_q8_ao,
                self.ws.d_out,
                args.n_embd,
                q_dim,
            ) || !self.launch_post_norm_add_norm_q8(
                self.ws.d_state_x,
                self.ws.d_out,
                d_apn,
                1.0,
                args.ffn_norm.d_ptr,
                self.ws.d_norm,
                d_q8_ptr,
                args.n_embd,
                args.rms_eps,
            ) {
                return false;
            }
            let d_q8_ffn = if can_q8_embd { Some(self.ws.d_q8) } else { None };
            if !self.launch_ffn_block_to_out(
                args.ffn_gate,
                args.ffn_up,
                args.ffn_down,
                self.ws.d_norm,
                d_q8_ffn,
                self.ws.d_out,
                args.n_embd,
                args.ffn_inter,
                args.use_geglu,
            ) {
                return false;
            }
            let d_fpn = args.ffn_post_norm.map(|p| p.d_ptr).unwrap_or(0);
            let next_an = args.next_attn_norm.map(|n| n.d_ptr).unwrap_or(0);
            if !self.launch_post_norm_add_norm_q8(
                self.ws.d_state_x,
                self.ws.d_out,
                d_fpn,
                1.0,
                next_an,
                if next_an != 0 { self.ws.d_norm } else { 0 },
                if next_an != 0 { d_q8_ptr } else { 0 },
                args.n_embd,
                args.rms_eps,
            ) {
                return false;
            }
            self.precomputed_attn_norm = next_an != 0;
            true
        }
    }

    pub fn download_state_x(&mut self, dst: &mut [f32]) -> bool {
        let ok = unsafe { self.engine.dtoh_fast(&self.ws, dst, self.ws.d_state_x) };
        if ok {
            self.needs_sync_on_drop = false;
        }
        ok
    }

    /// Kjører kun `output_norm` + `output.weight` -> `ws.d_out` (for CUDA Graph Capture!).
    pub fn launch_output_head_raw(
        &mut self,
        output_norm: &CudaF32Buffer,
        output_w: &CudaWeightBuffer,
        n_embd: usize,
        vocab_size: usize,
        rms_eps: f32,
    ) -> bool {
        let out_bytes = vocab_size * 4;
        unsafe {
            if self.capturing_graph {
                if out_bytes > self.ws.out_cap_bytes {
                    return false;
                }
            } else if !self
                .engine
                .ensure_ws_capacity(&mut self.ws, 0, out_bytes, 0, 0)
            {
                return false;
            }
            let can_q8 = n_embd % 32 == 0 && (n_embd / 32) * 40 <= self.ws.q8_cap_bytes;
            let d_q8_ptr = if can_q8 { self.ws.d_q8 } else { 0 };
            if !self.launch_post_norm_add_norm_q8(
                self.ws.d_state_x,
                0,
                0,
                1.0,
                output_norm.d_ptr,
                self.ws.d_norm,
                d_q8_ptr,
                n_embd,
                rms_eps,
            ) {
                return false;
            }
            let d_q8 = if can_q8 { Some(self.ws.d_q8) } else { None };
            self.engine.launch_matmul_1tok_smart(
                output_w.d_ptr,
                output_w.dtype,
                self.ws.d_norm,
                d_q8,
                self.ws.d_out,
                vocab_size,
                n_embd,
            )
        }
    }

    /// Kjører avsluttende RMSNorm + Output-head matmul (262k vokab) + GPU Logit Softcapping
    /// i ÉN samlet strøm og returnerer ferdige logits!
    pub fn finish_logits(
        &mut self,
        output_norm: &CudaF32Buffer,
        output_w: &CudaWeightBuffer,
        n_embd: usize,
        vocab_size: usize,
        rms_eps: f32,
        softcap: f32,
    ) -> Option<Vec<f32>> {
        if !self.launch_output_head_raw(output_norm, output_w, n_embd, vocab_size, rms_eps) {
            return None;
        }
        unsafe {
            if softcap > 0.0 {
                let mut a_l = self.ws.d_out;
                let mut a_n = vocab_size as i32;
                let mut a_c = softcap;
                let mut params: [*mut c_void; 3] = [
                    &mut a_l as *mut u64 as *mut c_void,
                    &mut a_n as *mut i32 as *mut c_void,
                    &mut a_c as *mut f32 as *mut c_void,
                ];
                let grid_x = (((vocab_size as u32) + 255) / 256).min(16384).max(1);
                if (self.engine.cu_launch_kernel)(
                    self.engine.fn_logit_softcap,
                    grid_x,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    self.engine.stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ) != 0
                {
                    return None;
                }
            }
            let mut logits = vec![0.0f32; vocab_size];
            if !self.engine.dtoh_fast(&self.ws, &mut logits, self.ws.d_out) {
                return None;
            }
            self.needs_sync_on_drop = false;
            Some(logits)
        }
    }

    /// Kjører `output_norm` + `output_w` + GPU Softcap + GPU Repeat Penalty + 8B Greedy / <1KB Candidate Extraction!
    pub fn finish_logits_fast_gpu(
        &mut self,
        output_norm: &CudaF32Buffer,
        output_w: &CudaWeightBuffer,
        n_embd: usize,
        vocab_size: usize,
        rms_eps: f32,
        softcap: f32,
        recent_tokens: &[u32],
        repeat_penalty: f32,
        temperature: f32,
    ) -> Option<GpuFastLogits> {
        if !self.launch_output_head_raw(output_norm, output_w, n_embd, vocab_size, rms_eps) {
            return None;
        }
        let res = unsafe {
            self.engine.postprocess_logits_fast_inner(
                &self.ws,
                vocab_size,
                softcap,
                recent_tokens,
                repeat_penalty,
                temperature,
            )
        };
        if res.is_some() {
            self.needs_sync_on_drop = false;
        }
        res
    }
}
