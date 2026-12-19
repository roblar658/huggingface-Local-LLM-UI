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
type FnCuMemGetInfo = unsafe extern "system" fn(*mut usize, *mut usize) -> i32;
type FnCuMemAlloc = unsafe extern "system" fn(*mut u64, usize) -> i32;
type FnCuMemFree = unsafe extern "system" fn(u64) -> i32;
type FnCuMemHostAlloc = unsafe extern "system" fn(*mut *mut c_void, usize, u32) -> i32;
type FnCuMemFreeHost = unsafe extern "system" fn(*mut c_void) -> i32;
type FnCuMemcpyHtoD = unsafe extern "system" fn(u64, *const c_void, usize) -> i32;
type FnCuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, u64, usize) -> i32;
type FnCuMemcpyHtoDAsync = unsafe extern "system" fn(u64, *const c_void, usize, usize) -> i32;
type FnCuMemcpyDtoHAsync = unsafe extern "system" fn(*mut c_void, u64, usize, usize) -> i32;
type FnCuStreamCreate = unsafe extern "system" fn(*mut usize, u32) -> i32;
type FnCuStreamSynchronize = unsafe extern "system" fn(usize) -> i32;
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

const CU_STREAM_NON_BLOCKING: u32 = 1;
const CU_MEMHOSTALLOC_WRITECOMBINED: u32 = 4;

struct CudaWorkspace {
    d_x: u64,
    x_cap_bytes: usize,
    d_out: u64,
    out_cap_bytes: usize,
    d_inter1: u64,
    inter1_cap_bytes: usize,
    d_inter2: u64,
    inter2_cap_bytes: usize,
    /// Page-locked (pinned) host staging buffers for fast DMA without driver bounce-buffer overhead
    h_x_pinned: *mut c_void,
    h_x_cap_bytes: usize,
    h_out_pinned: *mut c_void,
    h_out_cap_bytes: usize,
}

unsafe impl Send for CudaWorkspace {}

pub struct CudaEngine {
    pub device_name: String,
    ctx: usize,
    stream: usize,
    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_mem_get_info: FnCuMemGetInfo,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    #[allow(dead_code)]
    cu_mem_free_host: Option<FnCuMemFreeHost>,
    cu_memcpy_htod: FnCuMemcpyHtoD,
    cu_memcpy_dtoh: FnCuMemcpyDtoH,
    cu_memcpy_htod_async: Option<FnCuMemcpyHtoDAsync>,
    cu_memcpy_dtoh_async: Option<FnCuMemcpyDtoHAsync>,
    cu_stream_sync: Option<FnCuStreamSynchronize>,
    cu_launch_kernel: FnCuLaunchKernel,
    // 16 quantized / floating-point GEMV/GEMM kernels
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
    workspace: Mutex<CudaWorkspace>,
    pub offloaded_bytes: AtomicUsize,
    pub offloaded_tensors: AtomicUsize,
    /// Dynamisk tak på antall aktive CUDA thread-blocks per kjerne-lansering (styres av ResourceGovernor)
    pub max_grid_x: AtomicU32,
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
            let cu_mem_get_info = load_sym!("cuMemGetInfo_v2", FnCuMemGetInfo);
            let cu_mem_alloc = load_sym!("cuMemAlloc_v2", FnCuMemAlloc);
            let cu_mem_free = load_sym!("cuMemFree_v2", FnCuMemFree);
            let cu_memcpy_htod = load_sym!("cuMemcpyHtoD_v2", FnCuMemcpyHtoD);
            let cu_memcpy_dtoh = load_sym!("cuMemcpyDtoH_v2", FnCuMemcpyDtoH);
            let cu_module_load_data = load_sym!("cuModuleLoadData", FnCuModuleLoadData);
            let cu_module_get_function = load_sym!("cuModuleGetFunction", FnCuModuleGetFunction);
            let cu_launch_kernel = load_sym!("cuLaunchKernel", FnCuLaunchKernel);

            // Valgfrie hurtig-DMA symboler (CUDA stream + pinned host memory)
            let cu_stream_create = load_opt_sym!("cuStreamCreate", FnCuStreamCreate);
            let cu_stream_sync = load_opt_sym!("cuStreamSynchronize", FnCuStreamSynchronize);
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

            let mut stream = 0usize;
            if let Some(create_stream) = cu_stream_create {
                if create_stream(&mut stream, CU_STREAM_NON_BLOCKING) != 0 {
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

            let x_cap_bytes = 16 * 1024 * 1024;
            let out_cap_bytes = 32 * 1024 * 1024;
            let inter1_cap_bytes = 16 * 1024 * 1024;
            let inter2_cap_bytes = 16 * 1024 * 1024;

            let mut d_x = 0u64;
            let mut d_out = 0u64;
            let mut d_inter1 = 0u64;
            let mut d_inter2 = 0u64;

            if cu_mem_alloc(&mut d_x, x_cap_bytes) != 0
                || cu_mem_alloc(&mut d_out, out_cap_bytes) != 0
                || cu_mem_alloc(&mut d_inter1, inter1_cap_bytes) != 0
                || cu_mem_alloc(&mut d_inter2, inter2_cap_bytes) != 0
            {
                if d_x != 0 { let _ = cu_mem_free(d_x); }
                if d_out != 0 { let _ = cu_mem_free(d_out); }
                if d_inter1 != 0 { let _ = cu_mem_free(d_inter1); }
                if d_inter2 != 0 { let _ = cu_mem_free(d_inter2); }
                return None;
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
                "Pinned Async DMA"
            } else {
                "Standard DMA"
            };

            println!(
                "CUDA Driver API initialisert på '{}' (19 PTX-kjerner inkl. Gemma 4 GeGLU/IQ4/MXFP4, {})!",
                device_name, dma_mode
            );

            Some(Arc::new(Self {
                device_name,
                ctx,
                stream,
                cu_ctx_set_current,
                cu_mem_get_info,
                cu_mem_alloc,
                cu_mem_free,
                cu_mem_free_host,
                cu_memcpy_htod,
                cu_memcpy_dtoh,
                cu_memcpy_htod_async,
                cu_memcpy_dtoh_async,
                cu_stream_sync,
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
                workspace: Mutex::new(CudaWorkspace {
                    d_x,
                    x_cap_bytes,
                    d_out,
                    out_cap_bytes,
                    d_inter1,
                    inter1_cap_bytes,
                    d_inter2,
                    inter2_cap_bytes,
                    h_x_pinned,
                    h_x_cap_bytes,
                    h_out_pinned,
                    h_out_cap_bytes,
                }),
                offloaded_bytes: AtomicUsize::new(0),
                offloaded_tensors: AtomicUsize::new(0),
                max_grid_x: AtomicU32::new(1024),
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

    /// Returnerer hvor mange ekstra bytes som trygt kan allokeres i GPU VRAM akkurat nå.
    /// Reserverer ~10 % (minst 900 MB) til Windows DWM/skjermvisning og tillater opptil 85 %
    /// av total VRAM til modellvekter (f.eks. ~6,8 GB på 8 GB RTX 4060 -> 3–4 flere Gemma 4-lag på GPU!).
    pub fn safe_allocatable_bytes(&self) -> usize {
        unsafe {
            if !self.ensure_ctx_current() {
                return 0;
            }
            let mut free_vram = 0usize;
            let mut total_vram = 0usize;
            if (self.cu_mem_get_info)(&mut free_vram, &mut total_vram) != 0 {
                return 0;
            }
            if let Some(tel) = query_gpu_telemetry() {
                if tel.vram_total_mb > 0 {
                    let nvml_free = (tel.vram_free_mb as usize) * 1024 * 1024;
                    let nvml_total = (tel.vram_total_mb as usize) * 1024 * 1024;
                    free_vram = free_vram.min(nvml_free);
                    total_vram = total_vram.max(nvml_total);
                }
            }

            let max_offload_bytes = (total_vram * 85) / 100;
            let current_offloaded = self.offloaded_bytes.load(Ordering::Relaxed);
            let cap_headroom = max_offload_bytes.saturating_sub(current_offloaded);

            let safety_reserve = (total_vram / 10).max(900 * 1024 * 1024);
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

    /// Returnerer true dersom GPU VRAM er under reelt minnepress (med hysterese mot oscillasjon).
    pub fn is_vram_under_pressure(&self) -> bool {
        unsafe {
            if !self.ensure_ctx_current() {
                return true;
            }
            let mut free_vram = 0usize;
            let mut total_vram = 0usize;
            if (self.cu_mem_get_info)(&mut free_vram, &mut total_vram) != 0 {
                return true;
            }
            if let Some(tel) = query_gpu_telemetry() {
                if tel.vram_total_mb > 0 {
                    let nvml_free = (tel.vram_free_mb as usize) * 1024 * 1024;
                    let nvml_total = (tel.vram_total_mb as usize) * 1024 * 1024;
                    free_vram = free_vram.min(nvml_free);
                    total_vram = total_vram.max(nvml_total);
                }
            }

            let pressure_floor = (total_vram / 12).max(650 * 1024 * 1024);
            let max_offload_bytes = (total_vram * 88) / 100;
            let current_offloaded = self.offloaded_bytes.load(Ordering::Relaxed);
            free_vram < pressure_floor || current_offloaded > max_offload_bytes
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
            if need_x > MAX_WS_BUF || !self.can_safely_alloc(need_x) {
                return false;
            }
            let mut new_ptr = 0u64;
            if (self.cu_mem_alloc)(&mut new_ptr, need_x) != 0 || new_ptr == 0 {
                return false;
            }
            let _ = (self.cu_mem_free)(ws.d_x);
            ws.d_x = new_ptr;
            ws.x_cap_bytes = need_x;
        }
        if need_out > ws.out_cap_bytes {
            if need_out > MAX_WS_BUF || !self.can_safely_alloc(need_out) {
                return false;
            }
            let mut new_ptr = 0u64;
            if (self.cu_mem_alloc)(&mut new_ptr, need_out) != 0 || new_ptr == 0 {
                return false;
            }
            let _ = (self.cu_mem_free)(ws.d_out);
            ws.d_out = new_ptr;
            ws.out_cap_bytes = need_out;
        }
        if need_inter1 > ws.inter1_cap_bytes {
            if need_inter1 > MAX_WS_BUF || !self.can_safely_alloc(need_inter1) {
                return false;
            }
            let mut new_ptr = 0u64;
            if (self.cu_mem_alloc)(&mut new_ptr, need_inter1) != 0 || new_ptr == 0 {
                return false;
            }
            let _ = (self.cu_mem_free)(ws.d_inter1);
            ws.d_inter1 = new_ptr;
            ws.inter1_cap_bytes = need_inter1;
        }
        if need_inter2 > ws.inter2_cap_bytes {
            if need_inter2 > MAX_WS_BUF || !self.can_safely_alloc(need_inter2) {
                return false;
            }
            let mut new_ptr = 0u64;
            if (self.cu_mem_alloc)(&mut new_ptr, need_inter2) != 0 || new_ptr == 0 {
                return false;
            }
            let _ = (self.cu_mem_free)(ws.d_inter2);
            ws.d_inter2 = new_ptr;
            ws.inter2_cap_bytes = need_inter2;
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
            if !self.launch_matmul_ptr(
                buf.d_ptr + byte_offset as u64,
                buf.dtype,
                ws.d_x,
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

            let mut offset_bytes = 0usize;
            for &(buf, n) in targets {
                let d_out_slice = ws.d_out + (offset_bytes as u64);
                let slice_bytes = m * n * 4;
                if !self.launch_matmul_raw(buf, ws.d_x, d_out_slice, m, n, k) {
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

            if !self.launch_matmul_ptr(
                gate_buf.d_ptr + gate_offset as u64,
                gate_buf.dtype,
                ws.d_x,
                ws.d_inter1,
                m,
                ffn_inter,
                n_embd,
            ) {
                return None;
            }
            if !self.launch_matmul_ptr(
                up_buf.d_ptr + up_offset as u64,
                up_buf.dtype,
                ws.d_x,
                ws.d_inter2,
                m,
                ffn_inter,
                n_embd,
            ) {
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

            if !self.launch_matmul_ptr(
                down_buf.d_ptr + down_offset as u64,
                down_buf.dtype,
                ws.d_inter1,
                ws.d_out,
                m,
                n_embd,
                ffn_inter,
            ) {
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
            if !self.launch_matmul_ptr(
                gate_up_buf.d_ptr + gate_up_offset as u64,
                gate_up_buf.dtype,
                ws.d_x,
                ws.d_inter1,
                m,
                2 * ffn_inter,
                n_embd,
            ) {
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

            if !self.launch_matmul_ptr(
                down_buf.d_ptr + down_offset as u64,
                down_buf.dtype,
                ws.d_inter2,
                ws.d_out,
                m,
                n_embd,
                ffn_inter,
            ) {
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
            if !self.launch_matmul_raw(inp_gate_buf, ws.d_x, ws.d_inter1, m, n_ple, n_embd) {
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
            if !self.launch_matmul_raw(proj_buf, ws.d_inter1, ws.d_out, m, n_embd, n_ple) {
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
            let mut offset_bytes = 0usize;
            for &(buf, n) in targets {
                if !self.launch_matmul_raw(buf, ws.d_x, ws.d_out + offset_bytes as u64, m, n, k) {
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

            // 1. Kjør Shared Dense GeGLU MLP på GPU
            if let Some((g_buf, u_buf, d_buf, ffn_inter, _)) = shared_mlp {
                if !self.launch_matmul_raw(g_buf, d_x_mlp, ws.d_inter1, 1, ffn_inter, n_embd)
                    || !self.launch_matmul_raw(u_buf, d_x_mlp, ws.d_inter2, 1, ffn_inter, n_embd)
                {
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
                if !self.launch_matmul_raw(
                    d_buf,
                    ws.d_inter1,
                    ws.d_out + out_offset_bytes,
                    1,
                    n_embd,
                    ffn_inter,
                ) {
                    return None;
                }
                out_offset_bytes += (n_embd * 4) as u64;
            }

            // 2. Kjør alle GPU-bosatte MoE-eksperter back-to-back på samme strøm (null CPU-sync mellom eksperter!)
            match gpu_experts {
                Gemma4GpuExpertBatch::None => {}
                Gemma4GpuExpertBatch::Merged {
                    gate_up_buf,
                    down_buf,
                    offsets,
                } => {
                    let grid_x = (((n_ff_exp as u32) + 255) / 256).min(cap).max(1);
                    for &(gu_off, dn_off) in offsets {
                        if !self.launch_matmul_ptr(
                            gate_up_buf.d_ptr + gu_off as u64,
                            gate_up_buf.dtype,
                            d_x_moe,
                            ws.d_inter1,
                            1,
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
                        if !self.launch_matmul_ptr(
                            down_buf.d_ptr + dn_off as u64,
                            down_buf.dtype,
                            ws.d_inter2,
                            ws.d_out + out_offset_bytes,
                            1,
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
                        if !self.launch_matmul_ptr(
                            gate_buf.d_ptr + g_off as u64,
                            gate_buf.dtype,
                            d_x_moe,
                            ws.d_inter1,
                            1,
                            n_ff_exp,
                            n_embd,
                        ) || !self.launch_matmul_ptr(
                            up_buf.d_ptr + u_off as u64,
                            up_buf.dtype,
                            d_x_moe,
                            ws.d_inter2,
                            1,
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
                        if !self.launch_matmul_ptr(
                            down_buf.d_ptr + d_off as u64,
                            down_buf.dtype,
                            ws.d_inter1,
                            ws.d_out + out_offset_bytes,
                            1,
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
