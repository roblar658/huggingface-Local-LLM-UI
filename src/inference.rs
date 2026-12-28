use crate::chat_template::{
    build_tokenizer_from_gguf, format_conversation, format_followup_turn, resolve_eos_token_ids,
    ChatMessage, ChatTemplateStyle,
};
use crate::gemma4::Gemma4NativeEngine;
use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokenizers::Tokenizer;

// ============================================================================
// 1. EGEN WINDOWS ZERO-COPY MINNEKARTLEGGING (Win32 MapViewOfFile)
// ============================================================================

#[cfg(windows)]
mod mmap {
    use anyhow::{bail, Result};
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::windows::io::AsRawHandle;
    use std::sync::OnceLock;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;

    #[repr(C)]
    struct Win32MemoryRangeEntry {
        virtual_address: *const c_void,
        number_of_bytes: usize,
    }

    type FnPrefetchVirtualMemory =
        unsafe extern "system" fn(*mut c_void, usize, *const Win32MemoryRangeEntry, u32) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(
            hFile: *mut c_void,
            lpFileMappingAttributes: *const c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> *mut c_void;

        fn MapViewOfFile(
            hFileMappingObject: *mut c_void,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *const u8;

        fn UnmapViewOfFile(lpBaseAddress: *const u8) -> i32;
        fn CloseHandle(hObject: *mut c_void) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn GetModuleHandleA(lpModuleName: *const u8) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const u8) -> *mut c_void;
    }

    static PREFETCH_FN: OnceLock<Option<FnPrefetchVirtualMemory>> = OnceLock::new();

    fn get_prefetch_fn() -> Option<FnPrefetchVirtualMemory> {
        *PREFETCH_FN.get_or_init(|| unsafe {
            let hmod = GetModuleHandleA(b"kernel32.dll\0".as_ptr());
            if hmod.is_null() {
                return None;
            }
            let p = GetProcAddress(hmod, b"PrefetchVirtualMemory\0".as_ptr());
            if p.is_null() {
                None
            } else {
                Some(std::mem::transmute::<*mut c_void, FnPrefetchVirtualMemory>(p))
            }
        })
    }

    pub struct MmapFile {
        ptr: *const u8,
        len: usize,
        mapping_handle: *mut c_void,
        _file: File,
    }

    unsafe impl Send for MmapFile {}
    unsafe impl Sync for MmapFile {}

    impl MmapFile {
        pub fn open(file: File) -> Result<Self> {
            let len = file.metadata()?.len() as usize;
            if len == 0 {
                bail!("Kan ikke minnekartlegge en tom GGUF-fil");
            }
            unsafe {
                let raw_handle = file.as_raw_handle() as *mut c_void;
                let mapping = CreateFileMappingW(
                    raw_handle,
                    std::ptr::null(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                );
                if mapping.is_null() {
                    bail!("Win32 CreateFileMappingW feilet ved åpning av GGUF-fil");
                }
                let ptr = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
                if ptr.is_null() {
                    CloseHandle(mapping);
                    bail!("Win32 MapViewOfFile feilet ved minnekartlegging av GGUF-fil");
                }
                Ok(Self {
                    ptr,
                    len,
                    mapping_handle: mapping,
                    _file: file,
                })
            }
        }

        #[inline(always)]
        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }

        /// Sender ikke-blokkerende OS-hint om å forhåndslaste CPU-lagets sider i RAM
        /// (ideelt mens GPU-lagene kjører, slik at CPU slipper page-faults ved overgangen!).
        pub fn prefetch_range(&self, offset: usize, byte_len: usize) {
            if byte_len == 0 || offset >= self.len {
                return;
            }
            let clamped = byte_len.min(self.len - offset);
            if let Some(prefetch) = get_prefetch_fn() {
                unsafe {
                    let entry = Win32MemoryRangeEntry {
                        virtual_address: self.ptr.add(offset) as *const c_void,
                        number_of_bytes: clamped,
                    };
                    let _ = prefetch(GetCurrentProcess(), 1, &entry, 0);
                }
            }
        }
    }

    impl Drop for MmapFile {
        fn drop(&mut self) {
            unsafe {
                if !self.ptr.is_null() {
                    UnmapViewOfFile(self.ptr);
                }
                if !self.mapping_handle.is_null() {
                    CloseHandle(self.mapping_handle);
                }
            }
        }
    }
}

use mmap::MmapFile;

// ============================================================================
// 2. EGEN GGUF v1/v2/v3 BINÆRPARSER (MED STØTTE FOR ALLE MODERNE KVANTISERINGER)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlDType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    IQ4NL,
    IQ4XS,
    BF16,
    MXFP4,
}

impl GgmlDType {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            20 => Ok(Self::IQ4NL),
            23 => Ok(Self::IQ4XS),
            30 => Ok(Self::BF16),
            39 => Ok(Self::MXFP4),
            other => bail!(
                "Ustøttet GGML-datatype {} i GGUF (støtter F32/F16/BF16, Q4_0..Q8_0, Q2_K..Q8_K, IQ4_NL, IQ4_XS, MXFP4)",
                other
            ),
        }
    }

    #[inline(always)]
    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::IQ4NL
            | Self::MXFP4 => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K | Self::IQ4XS => {
                256
            }
        }
    }

    #[inline(always)]
    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::MXFP4 => 17,
            Self::Q4_0 | Self::IQ4NL => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::IQ4XS => 136,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::U32(v) => Some(*v as usize),
            Self::I32(v) if *v >= 0 => Some(*v as usize),
            Self::U64(v) => Some(*v as usize),
            Self::I64(v) if *v >= 0 => Some(*v as usize),
            Self::U16(v) => Some(*v as usize),
            Self::U8(v) => Some(*v as usize),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            Self::U32(v) => Some(*v as f32),
            Self::I32(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            Self::U8(v) => Some(*v != 0),
            Self::U32(v) => Some(*v != 0),
            Self::I32(v) => Some(*v != 0),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Rask, lettvekts metadata-oppsummering av en lokal GGUF-fil (for automatisk tokenizer-oppslag).
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct GgufHeaderInfo {
    pub architecture: String,
    pub name: String,
    pub base_model_repo: Option<String>,
    pub context_length: Option<usize>,
    pub has_embedded_tokenizer: bool,
}

#[derive(Debug, Clone)]
pub struct GgufTensorDesc {
    /// Dimensjoner i standard rekkefølge `[outer.., inner]` (reversert fra GGMLs `[inner, outer..]`)
    pub dims: Vec<usize>,
    pub dtype: GgmlDType,
    /// Absolutt byte-offset i GGUF-filen (`data_offset + tensor_offset`)
    pub abs_offset: usize,
    pub byte_len: usize,
}

pub struct GgufModelFile {
    pub mmap: Arc<MmapFile>,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorDesc>,
}

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
    version: u32,
}

impl<'a> ByteCursor<'a> {
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow!("Heltallsoverflyt i GGUF-leser"))?;
        if end > self.data.len() {
            bail!(
                "Uventet slutt på GGUF-fil ved posisjon {} (trengte {} bytes, fil er {} bytes)",
                self.pos,
                n,
                self.data.len()
            );
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_bytes(1)?[0] as i8)
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> Result<f64> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_len(&mut self) -> Result<usize> {
        if self.version == 1 {
            Ok(self.read_u32()? as usize)
        } else {
            Ok(self.read_u64()? as usize)
        }
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_len()?;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn skip_value(&mut self, vtype: u32) -> Result<()> {
        match vtype {
            0 | 1 | 7 => {
                let _ = self.read_bytes(1)?;
            }
            2 | 3 => {
                let _ = self.read_bytes(2)?;
            }
            4 | 5 | 6 => {
                let _ = self.read_bytes(4)?;
            }
            10 | 11 | 12 => {
                let _ = self.read_bytes(8)?;
            }
            8 => {
                let len = self.read_len()?;
                let _ = self.read_bytes(len)?;
            }
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_len()?;
                let fixed = match elem_type {
                    0 | 1 | 7 => Some(1usize),
                    2 | 3 => Some(2usize),
                    4 | 5 | 6 => Some(4usize),
                    10 | 11 | 12 => Some(8usize),
                    _ => None,
                };
                if let Some(sz) = fixed {
                    let _ = self.read_bytes(len.saturating_mul(sz))?;
                } else {
                    for _ in 0..len {
                        self.skip_value(elem_type)?;
                    }
                }
            }
            other => bail!("Ukjent GGUF metadata-verdi-type: {}", other),
        }
        Ok(())
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_len()?;
                let mut arr = Vec::with_capacity(len.min(4096));
                for _ in 0..len {
                    arr.push(self.read_value(elem_type)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => bail!("Ukjent GGUF metadata-verdi-type: {}", other),
        }
    }
}

impl GgufModelFile {
    /// Leser lynraskt kun nøkkel-metadata fra GGUF-header (hopper over store ordliste-arrays)
    /// slik at tokenizer-oppløser og UI kan identifisere eksakt arkitektur og basemodell på < 5 ms!
    pub fn peek_header(path: &Path) -> Result<GgufHeaderInfo> {
        let file = File::open(path)
            .with_context(|| format!("Kunne ikke åpne GGUF-fil: {:?}", path))?;
        let mmap = MmapFile::open(file)?;
        let data = mmap.as_slice();
        if data.len() < 16 || &data[0..4] != b"GGUF" {
            bail!("Filen er ikke en gyldig GGUF-fil (mangler 'GGUF'-header)");
        }
        let version = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        if !(1..=3).contains(&version) {
            bail!("Ustøttet GGUF-versjon: {}", version);
        }
        let mut cur = ByteCursor {
            data,
            pos: 8,
            version,
        };
        let _tensor_count = cur.read_len()?;
        let kv_count = cur.read_len()?;

        let mut architecture = "llama".to_string();
        let mut name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("GGUF-modell")
            .to_string();
        let mut base_model_repo: Option<String> = None;
        let mut context_length: Option<usize> = None;
        let mut has_embedded_tokenizer = false;

        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            if key == "general.architecture" {
                if let Ok(GgufValue::String(s)) = cur.read_value(vtype) {
                    architecture = s;
                }
            } else if key == "general.name" {
                if let Ok(GgufValue::String(s)) = cur.read_value(vtype) {
                    name = s;
                }
            } else if key == "general.base_model.0.repo_url" {
                if let Ok(GgufValue::String(url)) = cur.read_value(vtype) {
                    if let Some(repo) = url
                        .trim()
                        .trim_end_matches('/')
                        .strip_prefix("https://huggingface.co/")
                    {
                        base_model_repo = Some(repo.to_string());
                    }
                }
            } else if key.ends_with(".context_length") {
                if let Ok(v) = cur.read_value(vtype) {
                    context_length = v.as_usize();
                }
            } else if key == "tokenizer.ggml.tokens" {
                has_embedded_tokenizer = true;
                cur.skip_value(vtype)?;
            } else {
                cur.skip_value(vtype)?;
            }
        }

        Ok(GgufHeaderInfo {
            architecture,
            name,
            base_model_repo,
            context_length,
            has_embedded_tokenizer,
        })
    }

    pub fn open(path: &Path) -> Result<Self> {
        Self::open_internal(path, false)
    }

    pub fn open_with_tokenizer_meta(path: &Path) -> Result<Self> {
        Self::open_internal(path, true)
    }

    fn open_internal(path: &Path, load_large_tok_arrays: bool) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("Kunne ikke åpne GGUF-fil: {:?}", path))?;
        let mmap = Arc::new(MmapFile::open(file)?);
        let data = mmap.as_slice();

        if data.len() < 16 || &data[0..4] != b"GGUF" {
            bail!("Filen er ikke en gyldig GGUF-fil (mangler 'GGUF'-header)");
        }
        let version = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        if !(1..=3).contains(&version) {
            bail!("Ustøttet GGUF-versjon: {}", version);
        }

        let mut cur = ByteCursor {
            data,
            pos: 8,
            version,
        };

        let tensor_count = cur.read_len()?;
        let kv_count = cur.read_len()?;

        let mut metadata = HashMap::with_capacity(kv_count);
        for _ in 0..kv_count {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            // Hopp over store tokenizer-arrays (~262k elementer på Gemma 4) når ekstern tokenizer.json brukes -> lynrask lasting!
            let is_large_tok = matches!(
                key.as_str(),
                "tokenizer.ggml.tokens"
                    | "tokenizer.ggml.scores"
                    | "tokenizer.ggml.token_type"
                    | "tokenizer.ggml.merges"
            );
            if is_large_tok && !load_large_tok_arrays {
                cur.skip_value(vtype)?;
                continue;
            }
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let mut raw_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            let mut ggml_dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                ggml_dims.push(cur.read_len()?);
            }
            ggml_dims.reverse(); // Konverter fra [inner, outer..] til [outer.., inner]
            let dtype = GgmlDType::from_u32(cur.read_u32()?)?;
            let rel_offset = cur.read_u64()? as usize;
            raw_tensors.push((name, ggml_dims, dtype, rel_offset));
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .unwrap_or(32)
            .max(1);
        let pad = (alignment - (cur.pos % alignment)) % alignment;
        let data_offset = cur.pos + pad;

        let mut tensors = HashMap::with_capacity(tensor_count);
        for (name, dims, dtype, rel_offset) in raw_tensors {
            let mut elem_count: usize = 1;
            for &d in &dims {
                elem_count = elem_count
                    .checked_mul(d)
                    .ok_or_else(|| anyhow!("Dimensjonsoverflyt i tensor '{}'", name))?;
            }
            let bs = dtype.block_size();
            if elem_count % bs != 0 {
                bail!(
                    "Tensor '{}' har {} elementer som ikke går opp i blokkstørrelse {} for {:?}",
                    name,
                    elem_count,
                    bs,
                    dtype
                );
            }
            let byte_len = (elem_count / bs)
                .checked_mul(dtype.type_size())
                .ok_or_else(|| anyhow!("Byte-overflyt i tensor '{}'", name))?;
            let abs_offset = data_offset
                .checked_add(rel_offset)
                .ok_or_else(|| anyhow!("Offset-overflyt i tensor '{}'", name))?;
            if abs_offset.saturating_add(byte_len) > data.len() {
                bail!(
                    "Tensor '{}' går utenfor GGUF-filens slutt ({} > {}) – filen kan være ufullstendig nedlastet",
                    name,
                    abs_offset.saturating_add(byte_len),
                    data.len()
                );
            }
            tensors.insert(
                name,
                GgufTensorDesc {
                    dims,
                    dtype,
                    abs_offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            mmap,
            metadata,
            tensors,
        })
    }

    pub fn get_usize(&self, key: &str) -> Result<usize> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_usize())
            .ok_or_else(|| anyhow!("Mangler heltalls-metadata '{}' i GGUF", key))
    }

    /// Leser enten én skalar `usize` (gjentas `n_layers` ganger) eller et array av `usize` per lag.
    /// Kritisk for Gemma 4 (`feed_forward_length`, `attention.head_count_kv`, `expert_feed_forward_length`).
    pub fn get_usize_or_arr(&self, key: &str, n_layers: usize) -> Result<Vec<usize>> {
        match self.metadata.get(key) {
            Some(GgufValue::Array(arr)) => {
                let mut out = Vec::with_capacity(n_layers);
                for i in 0..n_layers {
                    let val = arr
                        .get(i)
                        .or_else(|| arr.last())
                        .and_then(|v| v.as_usize())
                        .ok_or_else(|| anyhow!("Ugyldig element i metadata-array '{}'", key))?;
                    out.push(val);
                }
                Ok(out)
            }
            Some(v) => {
                let single = v
                    .as_usize()
                    .ok_or_else(|| anyhow!("Ugyldig heltalls-metadata '{}'", key))?;
                Ok(vec![single; n_layers])
            }
            None => Err(anyhow!("Mangler metadata '{}' i GGUF", key)),
        }
    }

    pub fn get_bool_arr(&self, key: &str) -> Option<Vec<bool>> {
        match self.metadata.get(key) {
            Some(GgufValue::Array(arr)) => Some(
                arr.iter()
                    .map(|v| v.as_bool().unwrap_or(false))
                    .collect(),
            ),
            _ => None,
        }
    }

    pub fn get_f32(&self, key: &str) -> Result<f32> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_f32())
            .ok_or_else(|| anyhow!("Mangler flyttalls-metadata '{}' i GGUF", key))
    }

    pub fn tensor_no_gpu(&self, name: &str) -> Result<MmapWeight> {
        let desc = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("Fant ikke tensor '{}' i GGUF", name))?;
        Ok(MmapWeight {
            mmap: self.mmap.clone(),
            dims: desc.dims.clone(),
            dtype: desc.dtype,
            abs_offset: desc.abs_offset,
            byte_len: desc.byte_len,
            gpu_buf: None,
        })
    }

    #[allow(dead_code)]
    pub fn tensor(&self, name: &str) -> Result<MmapWeight> {
        let desc = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("Fant ikke tensor '{}' i GGUF", name))?;
        let slice = &self.mmap.as_slice()[desc.abs_offset..desc.abs_offset + desc.byte_len];
        let gpu_buf = crate::gpu::CudaEngine::global()
            .and_then(|cuda| cuda.try_upload_weight(slice, desc.dtype));
        Ok(MmapWeight {
            mmap: self.mmap.clone(),
            dims: desc.dims.clone(),
            dtype: desc.dtype,
            abs_offset: desc.abs_offset,
            byte_len: desc.byte_len,
            gpu_buf,
        })
    }

    pub fn tensor_f32_1d(&self, name: &str) -> Result<Vec<f32>> {
        let w = self.tensor_no_gpu(name)?;
        let elem_count: usize = w.dims.iter().product();
        let mut out = vec![0.0f32; elem_count];
        dequantize_slice(w.bytes(), w.dtype, &mut out)?;
        Ok(out)
    }

    pub fn tensor_f32_flat(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let w = self.tensor_no_gpu(name)?;
        let elem_count: usize = w.dims.iter().product();
        let mut out = vec![0.0f32; elem_count];
        dequantize_slice(w.bytes(), w.dtype, &mut out)?;
        Ok((out, w.dims))
    }
}

/// Zero-copy vektmatrise knyttet direkte til den minnekartlagte GGUF-filen (`MapViewOfFile`)
/// med valgfri direkte GPU VRAM-akselerasjon via CUDA PTX (`CudaWeightBuffer`).
#[derive(Clone)]
pub struct MmapWeight {
    mmap: Arc<MmapFile>,
    pub dims: Vec<usize>,
    pub dtype: GgmlDType,
    abs_offset: usize,
    pub byte_len: usize,
    pub gpu_buf: Option<Arc<crate::gpu::CudaWeightBuffer>>,
}

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct HybridStatus {
    pub total_layers: usize,
    pub gpu_layers: usize,
    pub cpu_layers: usize,
    pub gpu_vram_bytes: usize,
    pub output_on_gpu: bool,
}

impl HybridStatus {
    pub fn summary(&self) -> String {
        let vram_gb = (self.gpu_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        if self.gpu_layers == self.total_layers && self.total_layers > 0 {
            format!(
                "Full GPU (alle {}/{} lag i VRAM: {:.2} GB)",
                self.gpu_layers, self.total_layers, vram_gb
            )
        } else if self.gpu_layers > 0 {
            format!(
                "Partiell ({} / {} lag i GPU [{:.2} GB VRAM] + {} lag i RAM - dynamisk)",
                self.gpu_layers, self.total_layers, vram_gb, self.cpu_layers
            )
        } else {
            format!(
                "CPU AVX2+FMA (alle {} lag i RAM)",
                self.total_layers
            )
        }
    }
}

/// Sanntids ytelsesmåling for prefill og token-generering ("utprintingshastighet").
#[derive(Debug, Clone, Copy, Default)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
}

impl GenerationStats {
    pub fn format_badge(&self) -> String {
        let cache_note = if self.cached_prefix_tokens > 0 {
            format!(" | {} KV-cache gjenbrukt", self.cached_prefix_tokens)
        } else {
            String::new()
        };
        if self.generated_tokens > 0 && self.decode_tok_s > 0.0 {
            format!(
                "⚡ {:.1} tok/s | TTFT {:.0} ms | {} tokens{}",
                self.decode_tok_s, self.ttft_ms, self.generated_tokens, cache_note
            )
        } else if self.prefill_tok_s > 0.0 {
            format!(
                "⚡ Prefill {:.1} tok/s ({} tok){}",
                self.prefill_tok_s, self.prompt_tokens, cache_note
            )
        } else {
            String::new()
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CpuQuantFamily {
    Q8K,
    Q8_0,
    DirectF32,
    FallbackDequant,
}

#[inline(always)]
fn cpu_quant_family(dtype: GgmlDType) -> CpuQuantFamily {
    match dtype {
        GgmlDType::Q4K | GgmlDType::Q6K | GgmlDType::Q5K | GgmlDType::IQ4XS => CpuQuantFamily::Q8K,
        GgmlDType::Q8_0
        | GgmlDType::Q4_0
        | GgmlDType::Q4_1
        | GgmlDType::Q5_0
        | GgmlDType::Q5_1
        | GgmlDType::IQ4NL
        | GgmlDType::MXFP4 => CpuQuantFamily::Q8_0,
        GgmlDType::F16 | GgmlDType::BF16 | GgmlDType::F32 => CpuQuantFamily::DirectF32,
        _ => CpuQuantFamily::FallbackDequant,
    }
}

#[inline(always)]
unsafe fn dot_row_q8k(dtype: GgmlDType, w_row: &[u8], x_row: &[BlockQ8K]) -> f32 {
    match dtype {
        GgmlDType::Q4K => vec_dot_q4k_q8k_avx2(w_row, x_row),
        GgmlDType::Q6K => vec_dot_q6k_q8k_avx2(w_row, x_row),
        GgmlDType::Q5K => vec_dot_q5k_q8k_avx2(w_row, x_row),
        GgmlDType::IQ4XS => vec_dot_iq4xs_q8k_avx2(w_row, x_row),
        _ => unreachable!(),
    }
}

#[inline(always)]
unsafe fn dot_2row_q8k(
    dtype: GgmlDType,
    w0: &[u8],
    w1: &[u8],
    x_row: &[BlockQ8K],
) -> (f32, f32) {
    match dtype {
        GgmlDType::Q4K => vec_dot_q4k_q8k_2row_avx2(w0, w1, x_row),
        GgmlDType::Q6K => vec_dot_q6k_q8k_2row_avx2(w0, w1, x_row),
        GgmlDType::Q5K => vec_dot_q5k_q8k_2row_avx2(w0, w1, x_row),
        GgmlDType::IQ4XS => vec_dot_iq4xs_q8k_2row_avx2(w0, w1, x_row),
        _ => unreachable!(),
    }
}

#[inline(always)]
unsafe fn dot_row_q8_0(dtype: GgmlDType, w_row: &[u8], x_row: &[BlockQ8_0]) -> f32 {
    match dtype {
        GgmlDType::Q8_0 => vec_dot_q8_0_q8_0_avx2(w_row, x_row),
        GgmlDType::Q4_0 => vec_dot_q4_0_q8_0_avx2(w_row, x_row),
        GgmlDType::Q4_1 => vec_dot_q4_1_q8_0_avx2(w_row, x_row),
        GgmlDType::Q5_0 => vec_dot_q5_0_q8_0_avx2(w_row, x_row),
        GgmlDType::Q5_1 => vec_dot_q5_1_q8_0_avx2(w_row, x_row),
        GgmlDType::IQ4NL => vec_dot_iq4nl_q8_0_avx2(w_row, x_row),
        GgmlDType::MXFP4 => vec_dot_mxfp4_q8_0_avx2(w_row, x_row),
        _ => unreachable!(),
    }
}

#[inline(always)]
unsafe fn dot_2row_q8_0(
    dtype: GgmlDType,
    w0: &[u8],
    w1: &[u8],
    x_row: &[BlockQ8_0],
) -> (f32, f32) {
    match dtype {
        GgmlDType::Q8_0 => vec_dot_q8_0_q8_0_2row_avx2(w0, w1, x_row),
        GgmlDType::Q4_0 => vec_dot_q4_0_q8_0_2row_avx2(w0, w1, x_row),
        GgmlDType::Q5_1 => vec_dot_q5_1_q8_0_2row_avx2(w0, w1, x_row),
        GgmlDType::IQ4NL => vec_dot_iq4nl_q8_0_2row_avx2(w0, w1, x_row),
        GgmlDType::MXFP4 => vec_dot_mxfp4_q8_0_2row_avx2(w0, w1, x_row),
        GgmlDType::Q4_1 => (
            vec_dot_q4_1_q8_0_avx2(w0, x_row),
            vec_dot_q4_1_q8_0_avx2(w1, x_row),
        ),
        GgmlDType::Q5_0 => (
            vec_dot_q5_0_q8_0_avx2(w0, x_row),
            vec_dot_q5_0_q8_0_avx2(w1, x_row),
        ),
        _ => unreachable!(),
    }
}

#[inline(always)]
unsafe fn dot_row_direct_f32(dtype: GgmlDType, w_row: &[u8], x_row: &[f32]) -> f32 {
    match dtype {
        GgmlDType::F16 => vec_dot_f16_f32_avx2(w_row, x_row),
        GgmlDType::BF16 => vec_dot_bf16_f32_avx2(w_row, x_row),
        GgmlDType::F32 => vec_dot_f32_bytes_avx2(w_row, x_row),
        _ => unreachable!(),
    }
}

/// Forhåndskvantisert input-cache (slik at Q/K/V, Gate/Up og 8 MoE-eksperter kun kvantiserer `x` ÉN gang!).
struct PreQuantInput<'a> {
    x_f32: &'a [f32],
    x_q8k: Option<Vec<BlockQ8K>>,
    x_q8_0: Option<Vec<BlockQ8_0>>,
    k: usize,
}

impl<'a> PreQuantInput<'a> {
    fn new(x_f32: &'a [f32], m: usize, k: usize, dtypes: &[GgmlDType]) -> Self {
        let mut need_q8k = false;
        let mut need_q8_0 = false;
        for &dt in dtypes {
            match cpu_quant_family(dt) {
                CpuQuantFamily::Q8K => need_q8k = true,
                CpuQuantFamily::Q8_0 => need_q8_0 = true,
                _ => {}
            }
        }
        let x_q8k = if need_q8k && k % 256 == 0 {
            let nb = k / 256;
            let mut buf = vec![BlockQ8K::zeroed(); m * nb];
            for m_idx in 0..m {
                quantize_row_q8_k(
                    &x_f32[m_idx * k..(m_idx + 1) * k],
                    &mut buf[m_idx * nb..(m_idx + 1) * nb],
                );
            }
            Some(buf)
        } else {
            None
        };
        let x_q8_0 = if need_q8_0 && k % 32 == 0 {
            let nb = k / 32;
            let mut buf = vec![BlockQ8_0::zeroed(); m * nb];
            for m_idx in 0..m {
                quantize_row_q8_0(
                    &x_f32[m_idx * k..(m_idx + 1) * k],
                    &mut buf[m_idx * nb..(m_idx + 1) * nb],
                );
            }
            Some(buf)
        } else {
            None
        };
        Self {
            x_f32,
            x_q8k,
            x_q8_0,
            k,
        }
    }

    #[inline(always)]
    fn dot_4rows_1tok(
        &self,
        w_bytes: &[u8],
        dtype: GgmlDType,
        row_bytes: usize,
        col: usize,
        dequant_buf: &mut Vec<f32>,
    ) -> (f32, f32, f32, f32) {
        let w0 = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
        let w1 = &w_bytes[(col + 1) * row_bytes..(col + 2) * row_bytes];
        let w2 = &w_bytes[(col + 2) * row_bytes..(col + 3) * row_bytes];
        let w3 = &w_bytes[(col + 3) * row_bytes..(col + 4) * row_bytes];
        match dtype {
            GgmlDType::Q4_0 => {
                if let Some(ref q8_0) = self.x_q8_0 {
                    return unsafe { vec_dot_q4_0_q8_0_4row_avx2(w0, w1, w2, w3, q8_0) };
                }
            }
            GgmlDType::Q5_1 => {
                if let Some(ref q8_0) = self.x_q8_0 {
                    return unsafe { vec_dot_q5_1_q8_0_4row_avx2(w0, w1, w2, w3, q8_0) };
                }
            }
            GgmlDType::Q8_0 => {
                if let Some(ref q8_0) = self.x_q8_0 {
                    return unsafe { vec_dot_q8_0_q8_0_4row_avx2(w0, w1, w2, w3, q8_0) };
                }
            }
            GgmlDType::MXFP4 => {
                if let Some(ref q8_0) = self.x_q8_0 {
                    return unsafe { vec_dot_mxfp4_q8_0_4row_avx2(w0, w1, w2, w3, q8_0) };
                }
            }
            GgmlDType::Q4K => {
                if let Some(ref q8k) = self.x_q8k {
                    return unsafe { vec_dot_q4k_q8k_4row_avx2(w0, w1, w2, w3, q8k) };
                }
            }
            _ => {}
        }
        let (r0, r1) = self.dot_2rows_1tok(w_bytes, dtype, row_bytes, col, dequant_buf);
        let (r2, r3) = self.dot_2rows_1tok(w_bytes, dtype, row_bytes, col + 2, dequant_buf);
        (r0, r1, r2, r3)
    }

    #[inline(always)]
    fn dot_2rows_1tok(
        &self,
        w_bytes: &[u8],
        dtype: GgmlDType,
        row_bytes: usize,
        col: usize,
        dequant_buf: &mut Vec<f32>,
    ) -> (f32, f32) {
        let w0 = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
        let w1 = &w_bytes[(col + 1) * row_bytes..(col + 2) * row_bytes];
        match cpu_quant_family(dtype) {
            CpuQuantFamily::Q8K => {
                if let Some(ref q8k) = self.x_q8k {
                    return unsafe { dot_2row_q8k(dtype, w0, w1, q8k) };
                }
            }
            CpuQuantFamily::Q8_0 => {
                if let Some(ref q8_0) = self.x_q8_0 {
                    return unsafe { dot_2row_q8_0(dtype, w0, w1, q8_0) };
                }
            }
            CpuQuantFamily::DirectF32 => {
                return unsafe {
                    (
                        dot_row_direct_f32(dtype, w0, self.x_f32),
                        dot_row_direct_f32(dtype, w1, self.x_f32),
                    )
                };
            }
            CpuQuantFamily::FallbackDequant => {}
        }
        if dequant_buf.len() < self.k {
            dequant_buf.resize(self.k, 0.0);
        }
        let _ = dequantize_slice(w0, dtype, &mut dequant_buf[..self.k]);
        let r0 = unsafe { vec_dot_f32_avx2(&dequant_buf[..self.k], self.x_f32) };
        let _ = dequantize_slice(w1, dtype, &mut dequant_buf[..self.k]);
        let r1 = unsafe { vec_dot_f32_avx2(&dequant_buf[..self.k], self.x_f32) };
        (r0, r1)
    }

    #[inline(always)]
    fn dot_1row_1tok(
        &self,
        w_bytes: &[u8],
        dtype: GgmlDType,
        row_bytes: usize,
        col: usize,
        dequant_buf: &mut Vec<f32>,
    ) -> f32 {
        let w0 = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
        match cpu_quant_family(dtype) {
            CpuQuantFamily::Q8K => {
                if let Some(ref q8k) = self.x_q8k {
                    return unsafe { dot_row_q8k(dtype, w0, q8k) };
                }
            }
            CpuQuantFamily::Q8_0 => {
                if let Some(ref q8_0) = self.x_q8_0 {
                    return unsafe { dot_row_q8_0(dtype, w0, q8_0) };
                }
            }
            CpuQuantFamily::DirectF32 => {
                return unsafe { dot_row_direct_f32(dtype, w0, self.x_f32) };
            }
            CpuQuantFamily::FallbackDequant => {}
        }
        if dequant_buf.len() < self.k {
            dequant_buf.resize(self.k, 0.0);
        }
        let _ = dequantize_slice(w0, dtype, &mut dequant_buf[..self.k]);
        unsafe { vec_dot_f32_avx2(&dequant_buf[..self.k], self.x_f32) }
    }
}

/// Kjører CPU AVX2+FMA+F16C matmul på pre-kvantisert 1-token `Q8_K`-vektor direkte inn i `out`.
/// Bruker 4-raders AVX2-kjerner (`Q4K`, `Q6K`) og fin-granulær chunking (32-64 rader) for
/// hybrid Intel P-core + E-core balanse uten tail-stragglers!
fn matmul_cpu_q8k_1tok_into(
    w_bytes: &[u8],
    dtype: GgmlDType,
    x_q8k: &[BlockQ8K],
    row_bytes: usize,
    out: &mut [f32],
) {
    let chunk_rows = if out.len() >= 16384 { 64 } else { 32 };
    let use_4row = cfg!(target_arch = "x86_64")
        && dtype == GgmlDType::Q4K
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c");
    out.par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let base_col = chunk_idx * chunk_rows;
            let len = out_chunk.len();
            let mut i = 0;
            if use_4row {
                while i + 3 < len {
                    let col = base_col + i;
                    let w0 = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                    let w1 = &w_bytes[(col + 1) * row_bytes..(col + 2) * row_bytes];
                    let w2 = &w_bytes[(col + 2) * row_bytes..(col + 3) * row_bytes];
                    let w3 = &w_bytes[(col + 3) * row_bytes..(col + 4) * row_bytes];
                    let (r0, r1, r2, r3) =
                        unsafe { vec_dot_q4k_q8k_4row_avx2(w0, w1, w2, w3, x_q8k) };
                    out_chunk[i] = r0;
                    out_chunk[i + 1] = r1;
                    out_chunk[i + 2] = r2;
                    out_chunk[i + 3] = r3;
                    i += 4;
                }
            }
            while i + 1 < len {
                let col = base_col + i;
                let w0 = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                let w1 = &w_bytes[(col + 1) * row_bytes..(col + 2) * row_bytes];
                let (r0, r1) = unsafe { dot_2row_q8k(dtype, w0, w1, x_q8k) };
                out_chunk[i] = r0;
                out_chunk[i + 1] = r1;
                i += 2;
            }
            if i < len {
                let col = base_col + i;
                let w0 = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                out_chunk[i] = unsafe { dot_row_q8k(dtype, w0, x_q8k) };
            }
        });
}

/// Kjører CPU AVX2+FMA+F16C matmul på pre-kvantisert 1-token `Q8_0`-vektor direkte inn i `out`.
/// Bruker vektoriserte 4-raders AVX2+F16C-kjerner (`Q4_0`, `Q5_1`, `Q8_0`, `MXFP4`) og fin-granulær
/// work-stealing (32-64 rader) for maksimal DDR5-båndbredde!
fn matmul_cpu_q8_0_1tok_into(
    w_bytes: &[u8],
    dtype: GgmlDType,
    x_q8_0: &[BlockQ8_0],
    row_bytes: usize,
    out: &mut [f32],
) {
    let chunk_rows = if out.len() >= 16384 { 64 } else { 32 };
    let use_4row = cfg!(target_arch = "x86_64")
        && matches!(
            dtype,
            GgmlDType::Q4_0 | GgmlDType::Q5_1 | GgmlDType::Q8_0 | GgmlDType::MXFP4
        )
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c");
    out.par_chunks_mut(chunk_rows)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let base_col = chunk_idx * chunk_rows;
            let len = out_chunk.len();
            let mut i = 0;
            if use_4row {
                while i + 3 < len {
                    let col = base_col + i;
                    let w0 = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                    let w1 = &w_bytes[(col + 1) * row_bytes..(col + 2) * row_bytes];
                    let w2 = &w_bytes[(col + 2) * row_bytes..(col + 3) * row_bytes];
                    let w3 = &w_bytes[(col + 3) * row_bytes..(col + 4) * row_bytes];
                    let (r0, r1, r2, r3) = unsafe {
                        match dtype {
                            GgmlDType::Q4_0 => vec_dot_q4_0_q8_0_4row_avx2(w0, w1, w2, w3, x_q8_0),
                            GgmlDType::Q5_1 => vec_dot_q5_1_q8_0_4row_avx2(w0, w1, w2, w3, x_q8_0),
                            GgmlDType::Q8_0 => vec_dot_q8_0_q8_0_4row_avx2(w0, w1, w2, w3, x_q8_0),
                            GgmlDType::MXFP4 => {
                                vec_dot_mxfp4_q8_0_4row_avx2(w0, w1, w2, w3, x_q8_0)
                            }
                            _ => unreachable!(),
                        }
                    };
                    out_chunk[i] = r0;
                    out_chunk[i + 1] = r1;
                    out_chunk[i + 2] = r2;
                    out_chunk[i + 3] = r3;
                    i += 4;
                }
            }
            while i + 1 < len {
                let col = base_col + i;
                let w0 = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                let w1 = &w_bytes[(col + 1) * row_bytes..(col + 2) * row_bytes];
                let (r0, r1) = unsafe { dot_2row_q8_0(dtype, w0, w1, x_q8_0) };
                out_chunk[i] = r0;
                out_chunk[i + 1] = r1;
                i += 2;
            }
            if i < len {
                let col = base_col + i;
                let w0 = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                out_chunk[i] = unsafe { dot_row_q8_0(dtype, w0, x_q8_0) };
            }
        });
}

/// Kjør CPU AVX2+FMA+F16C matmul på vilkårlig byte-slice av en kvantisert vektmatrise `[n, k]`.
pub(crate) fn matmul_cpu_raw(
    w_bytes: &[u8],
    dtype: GgmlDType,
    x: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    let mut out = vec![0.0f32; m * n];
    matmul_cpu_raw_into(w_bytes, dtype, x, m, n, k, &mut out)?;
    Ok(out)
}

pub(crate) fn matmul_cpu_raw_into(
    w_bytes: &[u8],
    dtype: GgmlDType,
    x: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [f32],
) -> Result<()> {
    let row_bytes = (k / dtype.block_size()) * dtype.type_size();
    let pq = PreQuantInput::new(x, m, k, &[dtype]);

    match cpu_quant_family(dtype) {
        CpuQuantFamily::Q8K if pq.x_q8k.is_some() => {
            let x_q8k = pq.x_q8k.as_ref().unwrap();
            let nb = k / 256;
            if m == 1 {
                matmul_cpu_q8k_1tok_into(w_bytes, dtype, &x_q8k[0..nb], row_bytes, &mut out[..n]);
            } else {
                let mut out_nm = vec![0.0f32; n * m];
                out_nm
                    .par_chunks_mut(m * 32)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base_col = chunk_idx * 32;
                        let cols_in_chunk = chunk.len() / m;
                        let mut c = 0;
                        while c + 1 < cols_in_chunk {
                            let col = base_col + c;
                            let w0 = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                            let w1 = &w_bytes[(col + 1) * row_bytes..(col + 2) * row_bytes];
                            for m_idx in 0..m {
                                let x_row = &x_q8k[m_idx * nb..(m_idx + 1) * nb];
                                let (r0, r1) = unsafe { dot_2row_q8k(dtype, w0, w1, x_row) };
                                chunk[c * m + m_idx] = r0;
                                chunk[(c + 1) * m + m_idx] = r1;
                            }
                            c += 2;
                        }
                        if c < cols_in_chunk {
                            let col = base_col + c;
                            let w0 = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                            for m_idx in 0..m {
                                let x_row = &x_q8k[m_idx * nb..(m_idx + 1) * nb];
                                chunk[c * m + m_idx] = unsafe { dot_row_q8k(dtype, w0, x_row) };
                            }
                        }
                    });
                for m_idx in 0..m {
                    let dst_row = &mut out[m_idx * n..(m_idx + 1) * n];
                    for col in 0..n {
                        dst_row[col] = out_nm[col * m + m_idx];
                    }
                }
            }
        }
        CpuQuantFamily::Q8_0 if pq.x_q8_0.is_some() => {
            let x_q8_0 = pq.x_q8_0.as_ref().unwrap();
            let nb = k / 32;
            if m == 1 {
                matmul_cpu_q8_0_1tok_into(w_bytes, dtype, &x_q8_0[0..nb], row_bytes, &mut out[..n]);
            } else {
                let mut out_nm = vec![0.0f32; n * m];
                out_nm
                    .par_chunks_mut(m * 32)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base_col = chunk_idx * 32;
                        let cols_in_chunk = chunk.len() / m;
                        let mut c = 0;
                        while c + 1 < cols_in_chunk {
                            let col = base_col + c;
                            let w0 = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                            let w1 = &w_bytes[(col + 1) * row_bytes..(col + 2) * row_bytes];
                            for m_idx in 0..m {
                                let x_row = &x_q8_0[m_idx * nb..(m_idx + 1) * nb];
                                let (r0, r1) = unsafe { dot_2row_q8_0(dtype, w0, w1, x_row) };
                                chunk[c * m + m_idx] = r0;
                                chunk[(c + 1) * m + m_idx] = r1;
                            }
                            c += 2;
                        }
                        if c < cols_in_chunk {
                            let col = base_col + c;
                            let w0 = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                            for m_idx in 0..m {
                                let x_row = &x_q8_0[m_idx * nb..(m_idx + 1) * nb];
                                chunk[c * m + m_idx] = unsafe { dot_row_q8_0(dtype, w0, x_row) };
                            }
                        }
                    });
                for m_idx in 0..m {
                    let dst_row = &mut out[m_idx * n..(m_idx + 1) * n];
                    for col in 0..n {
                        dst_row[col] = out_nm[col * m + m_idx];
                    }
                }
            }
        }
        CpuQuantFamily::DirectF32 => {
            if m == 1 {
                let x_row = &x[0..k];
                out[..n]
                    .par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(chunk_idx, out_chunk)| {
                        let base_col = chunk_idx * 64;
                        for (i, dst) in out_chunk.iter_mut().enumerate() {
                            let col = base_col + i;
                            let w_row = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                            *dst = unsafe { dot_row_direct_f32(dtype, w_row, x_row) };
                        }
                    });
            } else {
                let mut out_nm = vec![0.0f32; n * m];
                out_nm
                    .par_chunks_mut(m * 32)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base_col = chunk_idx * 32;
                        let cols_in_chunk = chunk.len() / m;
                        for c in 0..cols_in_chunk {
                            let col = base_col + c;
                            let w_row = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                            let dst_col = &mut chunk[c * m..(c + 1) * m];
                            for m_idx in 0..m {
                                let x_row = &x[m_idx * k..(m_idx + 1) * k];
                                dst_col[m_idx] = unsafe { dot_row_direct_f32(dtype, w_row, x_row) };
                            }
                        }
                    });
                for m_idx in 0..m {
                    let dst_row = &mut out[m_idx * n..(m_idx + 1) * n];
                    for col in 0..n {
                        dst_row[col] = out_nm[col * m + m_idx];
                    }
                }
            }
        }
        _ => {
            if m == 1 {
                let x_row = &x[0..k];
                out[..n]
                    .par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(chunk_idx, out_chunk)| {
                        let base_col = chunk_idx * 64;
                        let mut w_f32 = vec![0.0f32; k];
                        for (i, dst) in out_chunk.iter_mut().enumerate() {
                            let col = base_col + i;
                            let w_row = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                            let _ = dequantize_slice(w_row, dtype, &mut w_f32);
                            *dst = unsafe { vec_dot_f32_avx2(&w_f32, x_row) };
                        }
                    });
            } else {
                let mut out_nm = vec![0.0f32; n * m];
                out_nm
                    .par_chunks_mut(m * 32)
                    .enumerate()
                    .for_each(|(chunk_idx, chunk)| {
                        let base_col = chunk_idx * 32;
                        let cols_in_chunk = chunk.len() / m;
                        let mut w_f32 = vec![0.0f32; k];
                        for c in 0..cols_in_chunk {
                            let col = base_col + c;
                            let w_row = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                            let _ = dequantize_slice(w_row, dtype, &mut w_f32);
                            let dst_col = &mut chunk[c * m..(c + 1) * m];
                            for m_idx in 0..m {
                                let x_row = &x[m_idx * k..(m_idx + 1) * k];
                                dst_col[m_idx] = unsafe { vec_dot_f32_avx2(&w_f32, x_row) };
                            }
                        }
                    });
                for m_idx in 0..m {
                    let dst_row = &mut out[m_idx * n..(m_idx + 1) * n];
                    for col in 0..n {
                        dst_row[col] = out_nm[col * m + m_idx];
                    }
                }
            }
        }
    }

    Ok(())
}

/// Kjører flere CPU-matriser som deler samme input `x` i ÉN samlet Rayon-pass og kun ÉN kvantisering av `x`!
fn matmul_group_cpu_same_input(
    weights: &[&MmapWeight],
    x: &[f32],
    m: usize,
    k: usize,
) -> Result<Vec<Vec<f32>>> {
    if weights.is_empty() {
        return Ok(Vec::new());
    }
    if weights.len() == 1 {
        let w = weights[0];
        return Ok(vec![matmul_cpu_raw(w.bytes(), w.dtype, x, m, w.dims[0], k)?]);
    }

    let dtypes: Vec<GgmlDType> = weights.iter().map(|w| w.dtype).collect();
    let pq = PreQuantInput::new(x, m, k, &dtypes);

    if m == 1 {
        // Én samlet Rayon-barriere på tvers av alle matriser (f.eks. Q + K + V)
        // Gir langt bedre lastbalansering for små GQA K/V-matriser og kutter barriere-overhead med 3x!
        let mut ranges: Vec<(usize, usize, usize)> = Vec::with_capacity(weights.len());
        let mut total_rows = 0usize;
        for w in weights {
            let n = w.dims[0];
            let rb = (k / w.dtype.block_size()) * w.dtype.type_size();
            ranges.push((total_rows, n, rb));
            total_rows += n;
        }
        let mut flat = vec![0.0f32; total_rows];
        flat.par_chunks_mut(32)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let mut global_row = chunk_idx * 32;
                let mut local_i = 0usize;
                let chunk_len = out_chunk.len();
                let mut deq_buf = Vec::new();
                while local_i < chunk_len {
                    // Finn hvilken vektmatrise `global_row` tilhører
                    let mut m_idx = 0usize;
                    while m_idx + 1 < ranges.len()
                        && global_row >= ranges[m_idx].0 + ranges[m_idx].1
                    {
                        m_idx += 1;
                    }
                    let (start, n, rb) = ranges[m_idx];
                    let w = weights[m_idx];
                    let w_bytes = w.bytes();
                    let w_row_idx = global_row - start;
                    let avail = (n - w_row_idx).min(chunk_len - local_i);
                    let mut j = 0usize;
                    while j + 3 < avail {
                        let (r0, r1, r2, r3) =
                            pq.dot_4rows_1tok(w_bytes, w.dtype, rb, w_row_idx + j, &mut deq_buf);
                        out_chunk[local_i + j] = r0;
                        out_chunk[local_i + j + 1] = r1;
                        out_chunk[local_i + j + 2] = r2;
                        out_chunk[local_i + j + 3] = r3;
                        j += 4;
                    }
                    while j + 1 < avail {
                        let (r0, r1) =
                            pq.dot_2rows_1tok(w_bytes, w.dtype, rb, w_row_idx + j, &mut deq_buf);
                        out_chunk[local_i + j] = r0;
                        out_chunk[local_i + j + 1] = r1;
                        j += 2;
                    }
                    if j < avail {
                        out_chunk[local_i + j] =
                            pq.dot_1row_1tok(w_bytes, w.dtype, rb, w_row_idx + j, &mut deq_buf);
                    }
                    local_i += avail;
                    global_row += avail;
                }
            });

        let mut results = Vec::with_capacity(weights.len());
        for (start, n, _) in ranges {
            results.push(flat[start..start + n].to_vec());
        }
        Ok(results)
    } else {
        // Multi-token prefill: gjenbruk pre-kvantisert `pq` for alle matriser uten å re-kvantisere `x`!
        let mut results = Vec::with_capacity(weights.len());
        for w in weights {
            let n = w.dims[0];
            let rb = (k / w.dtype.block_size()) * w.dtype.type_size();
            let w_bytes = w.bytes();
            let mut out = vec![0.0f32; m * n];
            let mut out_nm = vec![0.0f32; n * m];
            match cpu_quant_family(w.dtype) {
                CpuQuantFamily::Q8K if pq.x_q8k.is_some() => {
                    let x_q8k = pq.x_q8k.as_ref().unwrap();
                    let nb = k / 256;
                    out_nm.par_chunks_mut(m * 32).enumerate().for_each(|(ci, ch)| {
                        let base_col = ci * 32;
                        let cols = ch.len() / m;
                        let mut c = 0;
                        while c + 1 < cols {
                            let col = base_col + c;
                            let w0 = &w_bytes[col * rb..(col + 1) * rb];
                            let w1 = &w_bytes[(col + 1) * rb..(col + 2) * rb];
                            for mi in 0..m {
                                let xr = &x_q8k[mi * nb..(mi + 1) * nb];
                                let (r0, r1) = unsafe { dot_2row_q8k(w.dtype, w0, w1, xr) };
                                ch[c * m + mi] = r0;
                                ch[(c + 1) * m + mi] = r1;
                            }
                            c += 2;
                        }
                        if c < cols {
                            let col = base_col + c;
                            let w0 = &w_bytes[col * rb..(col + 1) * rb];
                            for mi in 0..m {
                                let xr = &x_q8k[mi * nb..(mi + 1) * nb];
                                ch[c * m + mi] = unsafe { dot_row_q8k(w.dtype, w0, xr) };
                            }
                        }
                    });
                }
                CpuQuantFamily::Q8_0 if pq.x_q8_0.is_some() => {
                    let x_q8_0 = pq.x_q8_0.as_ref().unwrap();
                    let nb = k / 32;
                    out_nm.par_chunks_mut(m * 32).enumerate().for_each(|(ci, ch)| {
                        let base_col = ci * 32;
                        let cols = ch.len() / m;
                        let mut c = 0;
                        while c + 1 < cols {
                            let col = base_col + c;
                            let w0 = &w_bytes[col * rb..(col + 1) * rb];
                            let w1 = &w_bytes[(col + 1) * rb..(col + 2) * rb];
                            for mi in 0..m {
                                let xr = &x_q8_0[mi * nb..(mi + 1) * nb];
                                let (r0, r1) = unsafe { dot_2row_q8_0(w.dtype, w0, w1, xr) };
                                ch[c * m + mi] = r0;
                                ch[(c + 1) * m + mi] = r1;
                            }
                            c += 2;
                        }
                        if c < cols {
                            let col = base_col + c;
                            let w0 = &w_bytes[col * rb..(col + 1) * rb];
                            for mi in 0..m {
                                let xr = &x_q8_0[mi * nb..(mi + 1) * nb];
                                ch[c * m + mi] = unsafe { dot_row_q8_0(w.dtype, w0, xr) };
                            }
                        }
                    });
                }
                _ => {
                    matmul_cpu_raw_into(w_bytes, w.dtype, x, m, n, k, &mut out)?;
                    results.push(out);
                    continue;
                }
            }
            for mi in 0..m {
                let dst = &mut out[mi * n..(mi + 1) * n];
                for col in 0..n {
                    dst[col] = out_nm[col * m + mi];
                }
            }
            results.push(out);
        }
        Ok(results)
    }
}

/// Felles hybrid dispatcher for N matriser med samme input `x`:
/// - Alle på GPU -> 1 samlet PCIe-batch (`matmul_group_same_input`)
/// - Delt GPU + CPU (grenselag!) -> asynkron GPU-kjøring overlappet 100 % med CPU-kjøring!
/// - Alle på CPU -> 1 kvantisering + 1 samlet Rayon-pass!
fn matmul_group_hybrid(
    weights: &[&MmapWeight],
    x: &[f32],
    m: usize,
    k: usize,
) -> Result<Vec<Vec<f32>>> {
    let mut gpu_indices: Vec<usize> = Vec::with_capacity(weights.len());
    let mut cpu_indices: Vec<usize> = Vec::with_capacity(weights.len());
    for (i, w) in weights.iter().enumerate() {
        if w.gpu_buf.is_some() {
            gpu_indices.push(i);
        } else {
            cpu_indices.push(i);
        }
    }

    if cpu_indices.is_empty() {
        if let Some(cuda) = crate::gpu::CudaEngine::global() {
            let targets: Vec<(&crate::gpu::CudaWeightBuffer, usize)> = weights
                .iter()
                .map(|w| (w.gpu_buf.as_ref().unwrap().as_ref(), w.dims[0]))
                .collect();
            if let Some(res) = cuda.matmul_group_same_input(&targets, x, m, k) {
                if res.len() == weights.len() {
                    return Ok(res);
                }
            }
        }
        return matmul_group_cpu_same_input(weights, x, m, k);
    }

    if gpu_indices.is_empty() {
        return matmul_group_cpu_same_input(weights, x, m, k);
    }

    // EKTE GPU+CPU-OVERLAPP på delte grenselag!
    if let Some(cuda) = crate::gpu::CudaEngine::global() {
        let targets: Vec<(&crate::gpu::CudaWeightBuffer, usize)> = gpu_indices
            .iter()
            .map(|&i| (weights[i].gpu_buf.as_ref().unwrap().as_ref(), weights[i].dims[0]))
            .collect();
        let cpu_weights: Vec<&MmapWeight> = cpu_indices.iter().map(|&i| weights[i]).collect();

        if let Some(gpu_job) = cuda.begin_matmul_group_async(&targets, x, m, k) {
            // CPU kjører mens GPU jobber i bakgrunnen!
            let cpu_res = matmul_group_cpu_same_input(&cpu_weights, x, m, k)?;
            if let Some(gpu_flat) = gpu_job.finish() {
                let mut out: Vec<Option<Vec<f32>>> = vec![None; weights.len()];
                let mut off = 0usize;
                for &gi in &gpu_indices {
                    let cnt = m * weights[gi].dims[0];
                    out[gi] = Some(gpu_flat[off..off + cnt].to_vec());
                    off += cnt;
                }
                for (&ci, v) in cpu_indices.iter().zip(cpu_res.into_iter()) {
                    out[ci] = Some(v);
                }
                return Ok(out.into_iter().map(|o| o.unwrap()).collect());
            }
        }
    }

    let mut out = Vec::with_capacity(weights.len());
    for w in weights {
        out.push(w.matmul_batched(x, m, k)?);
    }
    Ok(out)
}

/// L1-fusjonert CPU FFN (`GeGLU` / `SwiGLU`) for 1-token dekoding:
/// - Kvantiserer `ffn_in` kun ÉN gang (i stedet for to!)
/// - Beregner `gate` + `up` + parallell `gelu_tanh`/`silu` + parallell L1-kvantisering av mellomvektoren
///   i ÉN Rayon-barriere (0 mellomliggende `gate`/`up` Vec-allokeringer!)
/// - Kjører rett inn i `w_down` med 2-raders AVX2+F16C-kjerne!
fn ffn_gated_cpu_1tok(
    w_gate: &MmapWeight,
    w_up: &MmapWeight,
    w_down: &MmapWeight,
    ffn_in: &[f32],
    n_embd: usize,
    use_gelu: bool,
) -> Result<Vec<f32>> {
    let ffn_inter = w_gate.dims[0];
    let g_bytes = w_gate.bytes();
    let u_bytes = w_up.bytes();
    let d_bytes = w_down.bytes();
    let g_rb = (n_embd / w_gate.dtype.block_size()) * w_gate.dtype.type_size();
    let u_rb = (n_embd / w_up.dtype.block_size()) * w_up.dtype.type_size();
    let d_rb = (ffn_inter / w_down.dtype.block_size()) * w_down.dtype.type_size();
    let pq = PreQuantInput::new(ffn_in, 1, n_embd, &[w_gate.dtype, w_up.dtype]);

    let mut out = vec![0.0f32; n_embd];

    match cpu_quant_family(w_down.dtype) {
        CpuQuantFamily::Q8K if ffn_inter % 256 == 0 => {
            let nb_down = ffn_inter / 256;
            let mut inter_q8k = vec![BlockQ8K::zeroed(); nb_down];
            inter_q8k
                .par_iter_mut()
                .enumerate()
                .for_each(|(blk_idx, q_blk)| {
                    let base = blk_idx * 256;
                    let mut g_buf = [0.0f32; 256];
                    let mut u_buf = [0.0f32; 256];
                    let mut deq = Vec::new();
                    let mut r = 0;
                    while r < 256 {
                        let (g0, g1, g2, g3) =
                            pq.dot_4rows_1tok(g_bytes, w_gate.dtype, g_rb, base + r, &mut deq);
                        g_buf[r] = g0;
                        g_buf[r + 1] = g1;
                        g_buf[r + 2] = g2;
                        g_buf[r + 3] = g3;
                        r += 4;
                    }
                    let mut r = 0;
                    while r < 256 {
                        let (u0, u1, u2, u3) =
                            pq.dot_4rows_1tok(u_bytes, w_up.dtype, u_rb, base + r, &mut deq);
                        u_buf[r] = u0;
                        u_buf[r + 1] = u1;
                        u_buf[r + 2] = u2;
                        u_buf[r + 3] = u3;
                        r += 4;
                    }
                    let mut act = [0.0f32; 256];
                    if use_gelu {
                        for i in 0..256 {
                            act[i] = gelu_tanh(g_buf[i]) * u_buf[i];
                        }
                    } else {
                        for i in 0..256 {
                            act[i] = silu(g_buf[i]) * u_buf[i];
                        }
                    }
                    quantize_row_q8_k(&act, std::slice::from_mut(q_blk));
                });
            matmul_cpu_q8k_1tok_into(d_bytes, w_down.dtype, &inter_q8k, d_rb, &mut out);
        }
        CpuQuantFamily::Q8_0 if ffn_inter % 32 == 0 => {
            let nb_down = ffn_inter / 32;
            let mut inter_q8_0 = vec![BlockQ8_0::zeroed(); nb_down];
            inter_q8_0
                .par_chunks_mut(4)
                .enumerate()
                .for_each(|(chunk_idx, q_chunk)| {
                    let chunk_base = chunk_idx * 128;
                    let n_rows = q_chunk.len() * 32;
                    let mut deq = Vec::new();
                    let mut g_buf = [0.0f32; 128];
                    let mut u_buf = [0.0f32; 128];
                    let mut act = [0.0f32; 32];
                    // Sekvensiell 128-raders skann av gate og deretter up gir 4x færre DRAM row-buffer misses!
                    let mut r = 0;
                    while r < n_rows {
                        let (g0, g1, g2, g3) = pq.dot_4rows_1tok(
                            g_bytes,
                            w_gate.dtype,
                            g_rb,
                            chunk_base + r,
                            &mut deq,
                        );
                        g_buf[r] = g0;
                        g_buf[r + 1] = g1;
                        g_buf[r + 2] = g2;
                        g_buf[r + 3] = g3;
                        r += 4;
                    }
                    let mut r = 0;
                    while r < n_rows {
                        let (u0, u1, u2, u3) = pq.dot_4rows_1tok(
                            u_bytes,
                            w_up.dtype,
                            u_rb,
                            chunk_base + r,
                            &mut deq,
                        );
                        u_buf[r] = u0;
                        u_buf[r + 1] = u1;
                        u_buf[r + 2] = u2;
                        u_buf[r + 3] = u3;
                        r += 4;
                    }
                    for (sub, q_blk) in q_chunk.iter_mut().enumerate() {
                        let off = sub * 32;
                        if use_gelu {
                            for i in 0..32 {
                                act[i] = gelu_tanh(g_buf[off + i]) * u_buf[off + i];
                            }
                        } else {
                            for i in 0..32 {
                                act[i] = silu(g_buf[off + i]) * u_buf[off + i];
                            }
                        }
                        quantize_row_q8_0(&act, std::slice::from_mut(q_blk));
                    }
                });
            matmul_cpu_q8_0_1tok_into(d_bytes, w_down.dtype, &inter_q8_0, d_rb, &mut out);
        }
        _ => {
            let mut inter = vec![0.0f32; ffn_inter];
            inter
                .par_chunks_mut(64)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let base = ci * 64;
                    let mut deq = Vec::new();
                    let mut r = 0;
                    while r + 1 < chunk.len() {
                        let (g0, g1) =
                            pq.dot_2rows_1tok(g_bytes, w_gate.dtype, g_rb, base + r, &mut deq);
                        let (u0, u1) =
                            pq.dot_2rows_1tok(u_bytes, w_up.dtype, u_rb, base + r, &mut deq);
                        if use_gelu {
                            chunk[r] = gelu_tanh(g0) * u0;
                            chunk[r + 1] = gelu_tanh(g1) * u1;
                        } else {
                            chunk[r] = silu(g0) * u0;
                            chunk[r + 1] = silu(g1) * u1;
                        }
                        r += 2;
                    }
                    if r < chunk.len() {
                        let g0 = pq.dot_1row_1tok(g_bytes, w_gate.dtype, g_rb, base + r, &mut deq);
                        let u0 = pq.dot_1row_1tok(u_bytes, w_up.dtype, u_rb, base + r, &mut deq);
                        chunk[r] = if use_gelu {
                            gelu_tanh(g0) * u0
                        } else {
                            silu(g0) * u0
                        };
                    }
                });
            matmul_cpu_raw_into(d_bytes, w_down.dtype, &inter, 1, n_embd, ffn_inter, &mut out)?;
        }
    }

    Ok(out)
}

/// L1-fusjonert CPU FFN-kanal-slice `[start_inter..end_inter]` for PARALLELL HYBRID SPLIT-FFN!
/// Kjører CPU-delen av GeGLU FFN 100 % samtidig som GPU regner `[0..start_inter]`, helt zero-copy
/// direkte fra mmap-vektene uten ekstra RAM-kopiering av `w_down`!
pub(crate) fn ffn_geglu_cpu_1tok_slice_into(
    w_gate: &MmapWeight,
    w_up: &MmapWeight,
    w_down: &MmapWeight,
    ffn_in: &[f32],
    n_embd: usize,
    start_inter: usize,
    end_inter: usize,
    out: &mut [f32],
) -> Result<()> {
    let slice_inter = end_inter.saturating_sub(start_inter);
    if slice_inter == 0 {
        for v in out.iter_mut() {
            *v = 0.0;
        }
        return Ok(());
    }
    let full_inter = w_gate.dims[0];
    let g_bytes = w_gate.bytes();
    let u_bytes = w_up.bytes();
    let d_bytes = w_down.bytes();
    let g_rb = (n_embd / w_gate.dtype.block_size()) * w_gate.dtype.type_size();
    let u_rb = (n_embd / w_up.dtype.block_size()) * w_up.dtype.type_size();
    let d_bs = w_down.dtype.block_size();
    let d_ts = w_down.dtype.type_size();
    let d_full_rb = (full_inter / d_bs) * d_ts;
    let d_col_start_byte = (start_inter / d_bs) * d_ts;
    let d_slice_rb = (slice_inter / d_bs) * d_ts;

    let pq = PreQuantInput::new(ffn_in, 1, n_embd, &[w_gate.dtype, w_up.dtype]);
    let d_dtype = w_down.dtype;

    match cpu_quant_family(d_dtype) {
        CpuQuantFamily::Q8_0 if start_inter % 32 == 0 && slice_inter % 32 == 0 => {
            let nb_down = slice_inter / 32;
            let mut inter_q8_0 = vec![BlockQ8_0::zeroed(); nb_down];
            inter_q8_0
                .par_chunks_mut(4)
                .enumerate()
                .for_each(|(chunk_idx, q_chunk)| {
                    let chunk_base = start_inter + chunk_idx * 128;
                    let mut deq = Vec::new();
                    let mut g_buf = [0.0f32; 32];
                    let mut u_buf = [0.0f32; 32];
                    let mut act = [0.0f32; 32];
                    for (sub, q_blk) in q_chunk.iter_mut().enumerate() {
                        let base = chunk_base + sub * 32;
                        let mut r = 0;
                        while r < 32 {
                            let (g0, g1, g2, g3) =
                                pq.dot_4rows_1tok(g_bytes, w_gate.dtype, g_rb, base + r, &mut deq);
                            g_buf[r] = g0;
                            g_buf[r + 1] = g1;
                            g_buf[r + 2] = g2;
                            g_buf[r + 3] = g3;
                            r += 4;
                        }
                        let mut r = 0;
                        while r < 32 {
                            let (u0, u1, u2, u3) =
                                pq.dot_4rows_1tok(u_bytes, w_up.dtype, u_rb, base + r, &mut deq);
                            u_buf[r] = u0;
                            u_buf[r + 1] = u1;
                            u_buf[r + 2] = u2;
                            u_buf[r + 3] = u3;
                            r += 4;
                        }
                        for i in 0..32 {
                            act[i] = gelu_tanh(g_buf[i]) * u_buf[i];
                        }
                        quantize_row_q8_0(&act, std::slice::from_mut(q_blk));
                    }
                });

            let use_4row = cfg!(target_arch = "x86_64")
                && matches!(
                    d_dtype,
                    GgmlDType::Q4_0 | GgmlDType::Q5_1 | GgmlDType::Q8_0 | GgmlDType::MXFP4
                )
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c");

            out[..n_embd]
                .par_chunks_mut(32)
                .enumerate()
                .for_each(|(ci, out_chunk)| {
                    let base_col = ci * 32;
                    let len = out_chunk.len();
                    let mut i = 0;
                    if use_4row {
                        while i + 3 < len {
                            let c = base_col + i;
                            let o0 = c * d_full_rb + d_col_start_byte;
                            let o1 = (c + 1) * d_full_rb + d_col_start_byte;
                            let o2 = (c + 2) * d_full_rb + d_col_start_byte;
                            let o3 = (c + 3) * d_full_rb + d_col_start_byte;
                            let w0 = &d_bytes[o0..o0 + d_slice_rb];
                            let w1 = &d_bytes[o1..o1 + d_slice_rb];
                            let w2 = &d_bytes[o2..o2 + d_slice_rb];
                            let w3 = &d_bytes[o3..o3 + d_slice_rb];
                            let (r0, r1, r2, r3) = unsafe {
                                match d_dtype {
                                    GgmlDType::Q4_0 => {
                                        vec_dot_q4_0_q8_0_4row_avx2(w0, w1, w2, w3, &inter_q8_0)
                                    }
                                    GgmlDType::Q5_1 => {
                                        vec_dot_q5_1_q8_0_4row_avx2(w0, w1, w2, w3, &inter_q8_0)
                                    }
                                    GgmlDType::Q8_0 => {
                                        vec_dot_q8_0_q8_0_4row_avx2(w0, w1, w2, w3, &inter_q8_0)
                                    }
                                    GgmlDType::MXFP4 => {
                                        vec_dot_mxfp4_q8_0_4row_avx2(w0, w1, w2, w3, &inter_q8_0)
                                    }
                                    _ => unreachable!(),
                                }
                            };
                            out_chunk[i] = r0;
                            out_chunk[i + 1] = r1;
                            out_chunk[i + 2] = r2;
                            out_chunk[i + 3] = r3;
                            i += 4;
                        }
                    }
                    while i + 1 < len {
                        let c = base_col + i;
                        let o0 = c * d_full_rb + d_col_start_byte;
                        let o1 = (c + 1) * d_full_rb + d_col_start_byte;
                        let (r0, r1) = unsafe {
                            dot_2row_q8_0(
                                d_dtype,
                                &d_bytes[o0..o0 + d_slice_rb],
                                &d_bytes[o1..o1 + d_slice_rb],
                                &inter_q8_0,
                            )
                        };
                        out_chunk[i] = r0;
                        out_chunk[i + 1] = r1;
                        i += 2;
                    }
                    if i < len {
                        let c = base_col + i;
                        let o0 = c * d_full_rb + d_col_start_byte;
                        out_chunk[i] = unsafe {
                            dot_row_q8_0(d_dtype, &d_bytes[o0..o0 + d_slice_rb], &inter_q8_0)
                        };
                    }
                });
        }
        CpuQuantFamily::Q8K if start_inter % 256 == 0 && slice_inter % 256 == 0 => {
            let nb_down = slice_inter / 256;
            let mut inter_q8k = vec![BlockQ8K::zeroed(); nb_down];
            inter_q8k
                .par_iter_mut()
                .enumerate()
                .for_each(|(blk_idx, q_blk)| {
                    let base = start_inter + blk_idx * 256;
                    let mut g_buf = [0.0f32; 256];
                    let mut u_buf = [0.0f32; 256];
                    let mut act = [0.0f32; 256];
                    let mut deq = Vec::new();
                    let mut r = 0;
                    while r < 256 {
                        let (g0, g1, g2, g3) =
                            pq.dot_4rows_1tok(g_bytes, w_gate.dtype, g_rb, base + r, &mut deq);
                        g_buf[r] = g0;
                        g_buf[r + 1] = g1;
                        g_buf[r + 2] = g2;
                        g_buf[r + 3] = g3;
                        r += 4;
                    }
                    let mut r = 0;
                    while r < 256 {
                        let (u0, u1, u2, u3) =
                            pq.dot_4rows_1tok(u_bytes, w_up.dtype, u_rb, base + r, &mut deq);
                        u_buf[r] = u0;
                        u_buf[r + 1] = u1;
                        u_buf[r + 2] = u2;
                        u_buf[r + 3] = u3;
                        r += 4;
                    }
                    for i in 0..256 {
                        act[i] = gelu_tanh(g_buf[i]) * u_buf[i];
                    }
                    quantize_row_q8_k(&act, std::slice::from_mut(q_blk));
                });

            let use_4row = cfg!(target_arch = "x86_64")
                && matches!(d_dtype, GgmlDType::Q4K | GgmlDType::Q6K)
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c");

            out[..n_embd]
                .par_chunks_mut(32)
                .enumerate()
                .for_each(|(ci, out_chunk)| {
                    let base_col = ci * 32;
                    let len = out_chunk.len();
                    let mut i = 0;
                    if use_4row {
                        while i + 3 < len {
                            let c = base_col + i;
                            let o0 = c * d_full_rb + d_col_start_byte;
                            let o1 = (c + 1) * d_full_rb + d_col_start_byte;
                            let o2 = (c + 2) * d_full_rb + d_col_start_byte;
                            let o3 = (c + 3) * d_full_rb + d_col_start_byte;
                            let w0 = &d_bytes[o0..o0 + d_slice_rb];
                            let w1 = &d_bytes[o1..o1 + d_slice_rb];
                            let w2 = &d_bytes[o2..o2 + d_slice_rb];
                            let w3 = &d_bytes[o3..o3 + d_slice_rb];
                            let (r0, r1, r2, r3) = unsafe {
                                match d_dtype {
                                    GgmlDType::Q6K => {
                                        let (a, b) = vec_dot_q6k_q8k_2row_avx2(w0, w1, &inter_q8k);
                                        let (c, d) = vec_dot_q6k_q8k_2row_avx2(w2, w3, &inter_q8k);
                                        (a, b, c, d)
                                    }
                                    _ => vec_dot_q4k_q8k_4row_avx2(w0, w1, w2, w3, &inter_q8k),
                                }
                            };
                            out_chunk[i] = r0;
                            out_chunk[i + 1] = r1;
                            out_chunk[i + 2] = r2;
                            out_chunk[i + 3] = r3;
                            i += 4;
                        }
                    }
                    while i + 1 < len {
                        let c = base_col + i;
                        let o0 = c * d_full_rb + d_col_start_byte;
                        let o1 = (c + 1) * d_full_rb + d_col_start_byte;
                        let (r0, r1) = unsafe {
                            dot_2row_q8k(
                                d_dtype,
                                &d_bytes[o0..o0 + d_slice_rb],
                                &d_bytes[o1..o1 + d_slice_rb],
                                &inter_q8k,
                            )
                        };
                        out_chunk[i] = r0;
                        out_chunk[i + 1] = r1;
                        i += 2;
                    }
                    if i < len {
                        let c = base_col + i;
                        let o0 = c * d_full_rb + d_col_start_byte;
                        out_chunk[i] = unsafe {
                            dot_row_q8k(d_dtype, &d_bytes[o0..o0 + d_slice_rb], &inter_q8k)
                        };
                    }
                });
        }
        _ => {
            let mut inter = vec![0.0f32; slice_inter];
            inter
                .par_chunks_mut(32)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let base = start_inter + ci * 32;
                    let mut deq = Vec::new();
                    let mut r = 0;
                    while r + 3 < chunk.len() {
                        let (g0, g1, g2, g3) =
                            pq.dot_4rows_1tok(g_bytes, w_gate.dtype, g_rb, base + r, &mut deq);
                        let (u0, u1, u2, u3) =
                            pq.dot_4rows_1tok(u_bytes, w_up.dtype, u_rb, base + r, &mut deq);
                        chunk[r] = gelu_tanh(g0) * u0;
                        chunk[r + 1] = gelu_tanh(g1) * u1;
                        chunk[r + 2] = gelu_tanh(g2) * u2;
                        chunk[r + 3] = gelu_tanh(g3) * u3;
                        r += 4;
                    }
                    while r < chunk.len() {
                        let g0 = pq.dot_1row_1tok(g_bytes, w_gate.dtype, g_rb, base + r, &mut deq);
                        let u0 = pq.dot_1row_1tok(u_bytes, w_up.dtype, u_rb, base + r, &mut deq);
                        chunk[r] = gelu_tanh(g0) * u0;
                        r += 1;
                    }
                });
            let direct = cpu_quant_family(d_dtype) == CpuQuantFamily::DirectF32;
            out[..n_embd]
                .par_chunks_mut(32)
                .enumerate()
                .for_each(|(ci, out_chunk)| {
                    let base_col = ci * 32;
                    let mut w_f32 = if direct { Vec::new() } else { vec![0.0f32; slice_inter] };
                    for (i, dst) in out_chunk.iter_mut().enumerate() {
                        let c = base_col + i;
                        let o0 = c * d_full_rb + d_col_start_byte;
                        let w_row = &d_bytes[o0..o0 + d_slice_rb];
                        *dst = if direct {
                            unsafe { dot_row_direct_f32(d_dtype, w_row, &inter) }
                        } else {
                            let _ = dequantize_slice(w_row, d_dtype, &mut w_f32);
                            unsafe { vec_dot_f32_avx2(&w_f32, &inter) }
                        };
                    }
                });
        }
    }

    Ok(())
}

impl MmapWeight {
    pub fn try_promote_to_gpu(&mut self) -> bool {
        if self.gpu_buf.is_some() {
            return true;
        }
        let Some(cuda) = crate::gpu::CudaEngine::global() else {
            return false;
        };
        if !cuda.supports_dtype(self.dtype) || !cuda.can_safely_alloc(self.byte_len) {
            return false;
        }
        if let Some(buf) = cuda.try_upload_weight(self.bytes(), self.dtype) {
            self.gpu_buf = Some(buf);
            true
        } else {
            false
        }
    }

    /// Laster opp kun et sammenhengende prefiks `0..prefix_bytes` til GPU VRAM
    /// (brukes til delvis ekspert-offloading på grenselag i Gemma 4 26B-A4B MoE!).
    pub fn try_promote_prefix_to_gpu(&mut self, prefix_bytes: usize) -> bool {
        if prefix_bytes == 0 || prefix_bytes > self.byte_len {
            return false;
        }
        let Some(cuda) = crate::gpu::CudaEngine::global() else {
            return false;
        };
        if !cuda.supports_dtype(self.dtype) || !cuda.can_safely_alloc(prefix_bytes) {
            return false;
        }
        if let Some(buf) = cuda.try_upload_weight(&self.bytes()[..prefix_bytes], self.dtype) {
            self.gpu_buf = Some(buf);
            true
        } else {
            false
        }
    }

    pub fn evict_from_gpu(&mut self) {
        self.gpu_buf = None;
    }

    /// Sender ikke-blokkerende Windows `PrefetchVirtualMemory`-hint hvis vekten ligger på CPU.
    #[inline]
    pub fn prefetch_to_ram(&self) {
        if self.gpu_buf.is_none() {
            self.mmap.prefetch_range(self.abs_offset, self.byte_len);
        }
    }

    /// Prefetcher en spesifikk byte-del av en 3D MoE-eksperttensor på CPU (f.eks. eksperter >= gpu_expert_count).
    #[inline]
    pub fn prefetch_subrange_to_ram(&self, rel_offset: usize, byte_len: usize) {
        if byte_len > 0 && rel_offset < self.byte_len {
            let clamped = byte_len.min(self.byte_len - rel_offset);
            self.mmap.prefetch_range(self.abs_offset + rel_offset, clamped);
        }
    }

    #[inline(always)]
    pub fn bytes(&self) -> &[u8] {
        &self.mmap.as_slice()[self.abs_offset..self.abs_offset + self.byte_len]
    }

    /// Henter ut gitt rad (`row_idx`) som `f32`-vektor (brukes til ordliste-oppslag og PLE).
    pub fn get_row_f32(&self, row_idx: usize, out: &mut [f32]) -> Result<()> {
        let rows = *self.dims.first().unwrap_or(&0);
        let cols = *self.dims.last().unwrap_or(&0);
        if row_idx >= rows {
            bail!(
                "Token/rad-indeks {} er utenfor tensor-rekkevidde (maks {})",
                row_idx,
                rows
            );
        }
        let row_bytes = (cols / self.dtype.block_size()) * self.dtype.type_size();
        let start = row_idx * row_bytes;
        let slice = &self.bytes()[start..start + row_bytes];
        dequantize_slice(slice, self.dtype, out)
    }

    pub fn matmul_batched(&self, x: &[f32], m: usize, k: usize) -> Result<Vec<f32>> {
        let n = self.dims[0];
        let w_k = self.dims[1];
        if k != w_k {
            bail!(
                "Dimensjonsfeil i matmul_batched: X har k={}, men W har [{}, {}]",
                k,
                n,
                w_k
            );
        }
        if let Some(ref gpu_buf) = self.gpu_buf {
            if let Some(cuda) = crate::gpu::CudaEngine::global() {
                if let Some(gpu_out) = cuda.matmul_batched(gpu_buf, x, m, n, k) {
                    return Ok(gpu_out);
                }
            }
        }
        matmul_cpu_raw(self.bytes(), self.dtype, x, m, n, k)
    }

    pub fn matmul_batched_into(
        &self,
        x: &[f32],
        m: usize,
        k: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let n = self.dims[0];
        let w_k = self.dims[1];
        if k != w_k {
            bail!(
                "Dimensjonsfeil i matmul_batched_into: X har k={}, men W har [{}, {}]",
                k,
                n,
                w_k
            );
        }
        if let Some(ref gpu_buf) = self.gpu_buf {
            if let Some(cuda) = crate::gpu::CudaEngine::global() {
                if cuda.matmul_batched_offset_into(gpu_buf, 0, x, out, m, n, k) {
                    return Ok(());
                }
            }
        }
        matmul_cpu_raw_into(self.bytes(), self.dtype, x, m, n, k, out)
    }

    /// Kjører CPU-matmul på et vilkårlig radintervall `row_start..row_end` (brukes til rad-delt
    /// `output.weight` med ekte GPU+CPU-overlapp i stram VRAM!).
    pub fn matmul_rows_range_cpu_into(
        &self,
        x_1tok: &[f32],
        row_start: usize,
        row_end: usize,
        k: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let n_rows = row_end.saturating_sub(row_start);
        if n_rows == 0 {
            return Ok(());
        }
        let row_bytes = (k / self.dtype.block_size()) * self.dtype.type_size();
        let start_b = row_start * row_bytes;
        let end_b = row_end * row_bytes;
        matmul_cpu_raw_into(
            &self.bytes()[start_b..end_b],
            self.dtype,
            x_1tok,
            1,
            n_rows,
            k,
            &mut out[..n_rows],
        )
    }

    pub fn matmul_pair_same_input(
        w1: &Self,
        w2: &Self,
        x: &[f32],
        m: usize,
        k: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut res = matmul_group_hybrid(&[w1, w2], x, m, k)?;
        let r2 = res.pop().unwrap();
        let r1 = res.pop().unwrap();
        Ok((r1, r2))
    }

    pub fn matmul_triple_same_input(
        w1: &Self,
        w2: &Self,
        w3: &Self,
        x: &[f32],
        m: usize,
        k: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let mut res = matmul_group_hybrid(&[w1, w2, w3], x, m, k)?;
        let r3 = res.pop().unwrap();
        let r2 = res.pop().unwrap();
        let r1 = res.pop().unwrap();
        Ok((r1, r2, r3))
    }

    pub fn matmul_quad_same_input(
        w1: &Self,
        w2: &Self,
        w3: &Self,
        w4: &Self,
        x: &[f32],
        m: usize,
        k: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let mut res = matmul_group_hybrid(&[w1, w2, w3, w4], x, m, k)?;
        let r4 = res.pop().unwrap();
        let r3 = res.pop().unwrap();
        let r2 = res.pop().unwrap();
        let r1 = res.pop().unwrap();
        Ok((r1, r2, r3, r4))
    }

    pub fn ffn_swiglu_batched(
        w_gate: &Self,
        w_up: &Self,
        w_down: &Self,
        ffn_in: &[f32],
        m: usize,
        n_embd: usize,
    ) -> Result<Vec<f32>> {
        if let (Some(ref b_gate), Some(ref b_up), Some(ref b_down)) =
            (&w_gate.gpu_buf, &w_up.gpu_buf, &w_down.gpu_buf)
        {
            if let Some(cuda) = crate::gpu::CudaEngine::global() {
                let ffn_inter = w_gate.dims[0];
                if let Some(down) =
                    cuda.ffn_swiglu_fused(b_gate, b_up, b_down, ffn_in, m, n_embd, ffn_inter)
                {
                    return Ok(down);
                }
            }
        }
        if m == 1 && w_gate.gpu_buf.is_none() && w_up.gpu_buf.is_none() && w_down.gpu_buf.is_none()
        {
            return ffn_gated_cpu_1tok(w_gate, w_up, w_down, ffn_in, n_embd, false);
        }
        // Grenselag (delt GPU+CPU) eller m > 1: kjør gate & up sammen (med ekte GPU+CPU-overlapp eller 1x kvantisering!)
        let (mut gate, up) = Self::matmul_pair_same_input(w_gate, w_up, ffn_in, m, n_embd)?;
        let ffn_inter = gate.len() / m;
        gate.par_chunks_mut(1024)
            .zip(up.par_chunks(1024))
            .for_each(|(g_ch, u_ch)| {
                for i in 0..g_ch.len() {
                    g_ch[i] = silu(g_ch[i]) * u_ch[i];
                }
            });
        w_down.matmul_batched(&gate, m, ffn_inter)
    }

    /// Fusjonert GeGLU Feed-Forward Network (Gemma 2 / Gemma 3 / Gemma 4):
    /// - Full GPU -> dedikert `geglu_f32` CUDA PTX-kjerne
    /// - Full CPU (m=1) -> 1x kvantisering, L1-fusjonert parallell GeGLU + kvantisering, 2-raders AVX2+F16C!
    /// - Grenselag (delt GPU+CPU) -> ekte asynkron GPU+CPU-overlapp mellom gate & up!
    pub fn ffn_geglu_batched(
        w_gate: &Self,
        w_up: &Self,
        w_down: &Self,
        ffn_in: &[f32],
        m: usize,
        n_embd: usize,
    ) -> Result<Vec<f32>> {
        if let (Some(ref b_gate), Some(ref b_up), Some(ref b_down)) =
            (&w_gate.gpu_buf, &w_up.gpu_buf, &w_down.gpu_buf)
        {
            if let Some(cuda) = crate::gpu::CudaEngine::global() {
                let ffn_inter = w_gate.dims[0];
                if let Some(down) =
                    cuda.ffn_geglu_fused(b_gate, b_up, b_down, ffn_in, m, n_embd, ffn_inter)
                {
                    return Ok(down);
                }
            }
        }
        if m == 1 && w_gate.gpu_buf.is_none() && w_up.gpu_buf.is_none() && w_down.gpu_buf.is_none()
        {
            return ffn_gated_cpu_1tok(w_gate, w_up, w_down, ffn_in, n_embd, true);
        }
        let (mut gate, up) = Self::matmul_pair_same_input(w_gate, w_up, ffn_in, m, n_embd)?;
        let ffn_inter = gate.len() / m;
        gate.par_chunks_mut(1024)
            .zip(up.par_chunks(1024))
            .for_each(|(g_ch, u_ch)| {
                for i in 0..g_ch.len() {
                    g_ch[i] = gelu_tanh(g_ch[i]) * u_ch[i];
                }
            });
        w_down.matmul_batched(&gate, m, ffn_inter)
    }

    /// FUSJONERT multi-ekspert CPU-motor for Gemma 4 26B-A4B MoE (1-token dekoding):
    /// Kjører ALLE CPU-bosatte valgte eksperter (f.eks. top-8) i kun **2 Rayon-barrierer totalt**
    /// (i stedet for 16!), med **1x kvantisering av `x_1tok`** (i stedet for 8x!), 0 per-ekspert
    /// heap-vektorer, og akkumulerer vektet sum direkte inn i `dst_out`!
    /// Kjøres 100 % parallelt mens GPU samtidig regner Shared Dense MLP + evt. GPU-eksperter!
    pub fn ffn_geglu_moe_experts_cpu_1tok(
        gate_up_exps: Option<&Self>,
        gate_exps: Option<&Self>,
        up_exps: Option<&Self>,
        down_exps: &Self,
        experts: &[(usize, f32)],
        n_ff_exp: usize,
        n_embd: usize,
        x_1tok: &[f32],
        dst_out: &mut [f32],
    ) -> Result<()> {
        let k_cpu = experts.len();
        if k_cpu == 0 {
            return Ok(());
        }

        let is_merged = gate_up_exps.is_some();
        let (gu_bytes, gu_dtype, gu_rb, gu_exp_bytes, g_bytes, g_dtype, g_rb, g_exp_bytes, u_bytes, u_dtype, u_rb, u_exp_bytes) =
            if let Some(gu) = gate_up_exps {
                let rb = (n_embd / gu.dtype.block_size()) * gu.dtype.type_size();
                let eb = (2 * n_ff_exp) * rb;
                (
                    gu.bytes(),
                    gu.dtype,
                    rb,
                    eb,
                    &[][..],
                    gu.dtype,
                    0,
                    0,
                    &[][..],
                    gu.dtype,
                    0,
                    0,
                )
            } else {
                let ge = gate_exps.ok_or_else(|| anyhow!("Mangler gate_exps"))?;
                let ue = up_exps.ok_or_else(|| anyhow!("Mangler up_exps"))?;
                let g_rb = (n_embd / ge.dtype.block_size()) * ge.dtype.type_size();
                let u_rb = (n_embd / ue.dtype.block_size()) * ue.dtype.type_size();
                (
                    &[][..],
                    ge.dtype,
                    0,
                    0,
                    ge.bytes(),
                    ge.dtype,
                    g_rb,
                    n_ff_exp * g_rb,
                    ue.bytes(),
                    ue.dtype,
                    u_rb,
                    n_ff_exp * u_rb,
                )
            };

        let d_bytes = down_exps.bytes();
        let d_dtype = down_exps.dtype;
        let d_rb = (n_ff_exp / d_dtype.block_size()) * d_dtype.type_size();
        let d_exp_bytes = n_embd * d_rb;

        // 1. Kvantiser `x_1tok` KUN ÉN GANG for alle aktive eksperter!
        let in_dtypes = if is_merged {
            vec![gu_dtype]
        } else {
            vec![g_dtype, u_dtype]
        };
        let pq = PreQuantInput::new(x_1tok, 1, n_embd, &in_dtypes);

        let compute_geglu_block = |exp_id: usize, base_row: usize, dst_act: &mut [f32], deq: &mut Vec<f32>| {
            let len = dst_act.len();
            if is_merged {
                let slice = &gu_bytes[exp_id * gu_exp_bytes..(exp_id + 1) * gu_exp_bytes];
                let mut r = 0;
                while r + 3 < len {
                    let (g0, g1, g2, g3) =
                        pq.dot_4rows_1tok(slice, gu_dtype, gu_rb, base_row + r, deq);
                    let (u0, u1, u2, u3) = pq.dot_4rows_1tok(
                        slice,
                        gu_dtype,
                        gu_rb,
                        n_ff_exp + base_row + r,
                        deq,
                    );
                    dst_act[r] = gelu_tanh(g0) * u0;
                    dst_act[r + 1] = gelu_tanh(g1) * u1;
                    dst_act[r + 2] = gelu_tanh(g2) * u2;
                    dst_act[r + 3] = gelu_tanh(g3) * u3;
                    r += 4;
                }
                while r + 1 < len {
                    let (g0, g1) =
                        pq.dot_2rows_1tok(slice, gu_dtype, gu_rb, base_row + r, deq);
                    let (u0, u1) = pq.dot_2rows_1tok(
                        slice,
                        gu_dtype,
                        gu_rb,
                        n_ff_exp + base_row + r,
                        deq,
                    );
                    dst_act[r] = gelu_tanh(g0) * u0;
                    dst_act[r + 1] = gelu_tanh(g1) * u1;
                    r += 2;
                }
                if r < len {
                    let g0 = pq.dot_1row_1tok(slice, gu_dtype, gu_rb, base_row + r, deq);
                    let u0 =
                        pq.dot_1row_1tok(slice, gu_dtype, gu_rb, n_ff_exp + base_row + r, deq);
                    dst_act[r] = gelu_tanh(g0) * u0;
                }
            } else {
                let gs = &g_bytes[exp_id * g_exp_bytes..(exp_id + 1) * g_exp_bytes];
                let us = &u_bytes[exp_id * u_exp_bytes..(exp_id + 1) * u_exp_bytes];
                let mut r = 0;
                while r + 3 < len {
                    let (g0, g1, g2, g3) = pq.dot_4rows_1tok(gs, g_dtype, g_rb, base_row + r, deq);
                    let (u0, u1, u2, u3) = pq.dot_4rows_1tok(us, u_dtype, u_rb, base_row + r, deq);
                    dst_act[r] = gelu_tanh(g0) * u0;
                    dst_act[r + 1] = gelu_tanh(g1) * u1;
                    dst_act[r + 2] = gelu_tanh(g2) * u2;
                    dst_act[r + 3] = gelu_tanh(g3) * u3;
                    r += 4;
                }
                while r + 1 < len {
                    let (g0, g1) = pq.dot_2rows_1tok(gs, g_dtype, g_rb, base_row + r, deq);
                    let (u0, u1) = pq.dot_2rows_1tok(us, u_dtype, u_rb, base_row + r, deq);
                    dst_act[r] = gelu_tanh(g0) * u0;
                    dst_act[r + 1] = gelu_tanh(g1) * u1;
                    r += 2;
                }
                if r < len {
                    let g0 = pq.dot_1row_1tok(gs, g_dtype, g_rb, base_row + r, deq);
                    let u0 = pq.dot_1row_1tok(us, u_dtype, u_rb, base_row + r, deq);
                    dst_act[r] = gelu_tanh(g0) * u0;
                }
            }
        };

        // 2. Sweep 1 + Sweep 2 (2 Rayon-barrierer totalt for ALLE aktive CPU-eksperter!)
        match cpu_quant_family(d_dtype) {
            CpuQuantFamily::Q8_0 if n_ff_exp % 32 == 0 => {
                // Hovedsporet for Gemma 4 26B-A4B (`n_ff_exp = 704 = 22 * 32`, `Q5_1`/`Q4_0`/`Q8_0`/`MXFP4`)!
                let nb_down = n_ff_exp / 32;
                let mut h_q8_0 = vec![BlockQ8_0::zeroed(); k_cpu * nb_down];
                h_q8_0
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(task_idx, dst_blk)| {
                        let ei = task_idx / nb_down;
                        let blk32 = task_idx % nb_down;
                        let exp_id = experts[ei].0;
                        let mut act = [0.0f32; 32];
                        let mut deq = Vec::new();
                        compute_geglu_block(exp_id, blk32 * 32, &mut act, &mut deq);
                        quantize_row_q8_0(&act, std::slice::from_mut(dst_blk));
                    });

                let use_4row = cfg!(target_arch = "x86_64")
                    && matches!(
                        d_dtype,
                        GgmlDType::Q4_0 | GgmlDType::Q5_1 | GgmlDType::Q8_0 | GgmlDType::MXFP4
                    )
                    && std::is_x86_feature_detected!("avx2")
                    && std::is_x86_feature_detected!("fma")
                    && std::is_x86_feature_detected!("f16c");

                dst_out[..n_embd]
                    .par_chunks_mut(32)
                    .enumerate()
                    .for_each(|(ci, out_chunk)| {
                        let base_col = ci * 32;
                        let len = out_chunk.len();
                        for (ei, &(exp_id, w_comb)) in experts.iter().enumerate() {
                            let h_exp = &h_q8_0[ei * nb_down..(ei + 1) * nb_down];
                            let d_slice =
                                &d_bytes[exp_id * d_exp_bytes..(exp_id + 1) * d_exp_bytes];
                            let mut i = 0;
                            if use_4row {
                                while i + 3 < len {
                                    let col = base_col + i;
                                    let w0 = &d_slice[col * d_rb..(col + 1) * d_rb];
                                    let w1 = &d_slice[(col + 1) * d_rb..(col + 2) * d_rb];
                                    let w2 = &d_slice[(col + 2) * d_rb..(col + 3) * d_rb];
                                    let w3 = &d_slice[(col + 3) * d_rb..(col + 4) * d_rb];
                                    let (r0, r1, r2, r3) = unsafe {
                                        match d_dtype {
                                            GgmlDType::Q4_0 => {
                                                vec_dot_q4_0_q8_0_4row_avx2(w0, w1, w2, w3, h_exp)
                                            }
                                            GgmlDType::Q5_1 => {
                                                vec_dot_q5_1_q8_0_4row_avx2(w0, w1, w2, w3, h_exp)
                                            }
                                            GgmlDType::Q8_0 => {
                                                vec_dot_q8_0_q8_0_4row_avx2(w0, w1, w2, w3, h_exp)
                                            }
                                            GgmlDType::MXFP4 => {
                                                vec_dot_mxfp4_q8_0_4row_avx2(w0, w1, w2, w3, h_exp)
                                            }
                                            _ => unreachable!(),
                                        }
                                    };
                                    out_chunk[i] += w_comb * r0;
                                    out_chunk[i + 1] += w_comb * r1;
                                    out_chunk[i + 2] += w_comb * r2;
                                    out_chunk[i + 3] += w_comb * r3;
                                    i += 4;
                                }
                            }
                            while i + 1 < len {
                                let col = base_col + i;
                                let w0 = &d_slice[col * d_rb..(col + 1) * d_rb];
                                let w1 = &d_slice[(col + 1) * d_rb..(col + 2) * d_rb];
                                let (r0, r1) = unsafe { dot_2row_q8_0(d_dtype, w0, w1, h_exp) };
                                out_chunk[i] += w_comb * r0;
                                out_chunk[i + 1] += w_comb * r1;
                                i += 2;
                            }
                            if i < len {
                                let col = base_col + i;
                                let w0 = &d_slice[col * d_rb..(col + 1) * d_rb];
                                out_chunk[i] += w_comb * unsafe { dot_row_q8_0(d_dtype, w0, h_exp) };
                            }
                        }
                    });
            }
            CpuQuantFamily::Q8K if n_ff_exp % 256 == 0 => {
                let nb_down = n_ff_exp / 256;
                let mut h_q8k = vec![BlockQ8K::zeroed(); k_cpu * nb_down];
                h_q8k
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(task_idx, dst_blk)| {
                        let ei = task_idx / nb_down;
                        let blk256 = task_idx % nb_down;
                        let exp_id = experts[ei].0;
                        let mut act = [0.0f32; 256];
                        let mut deq = Vec::new();
                        compute_geglu_block(exp_id, blk256 * 256, &mut act, &mut deq);
                        quantize_row_q8_k(&act, std::slice::from_mut(dst_blk));
                    });

                let use_4row = cfg!(target_arch = "x86_64")
                    && matches!(d_dtype, GgmlDType::Q4K | GgmlDType::Q6K)
                    && std::is_x86_feature_detected!("avx2")
                    && std::is_x86_feature_detected!("fma")
                    && std::is_x86_feature_detected!("f16c");

                dst_out[..n_embd]
                    .par_chunks_mut(32)
                    .enumerate()
                    .for_each(|(ci, out_chunk)| {
                        let base_col = ci * 32;
                        let len = out_chunk.len();
                        for (ei, &(exp_id, w_comb)) in experts.iter().enumerate() {
                            let h_exp = &h_q8k[ei * nb_down..(ei + 1) * nb_down];
                            let d_slice =
                                &d_bytes[exp_id * d_exp_bytes..(exp_id + 1) * d_exp_bytes];
                            let mut i = 0;
                            if use_4row {
                                while i + 3 < len {
                                    let col = base_col + i;
                                    let w0 = &d_slice[col * d_rb..(col + 1) * d_rb];
                                    let w1 = &d_slice[(col + 1) * d_rb..(col + 2) * d_rb];
                                    let w2 = &d_slice[(col + 2) * d_rb..(col + 3) * d_rb];
                                    let w3 = &d_slice[(col + 3) * d_rb..(col + 4) * d_rb];
                                    let (r0, r1, r2, r3) = unsafe {
                                        match d_dtype {
                                            GgmlDType::Q6K => {
                                                let (a, b) = vec_dot_q6k_q8k_2row_avx2(w0, w1, h_exp);
                                                let (c, d) = vec_dot_q6k_q8k_2row_avx2(w2, w3, h_exp);
                                                (a, b, c, d)
                                            }
                                            _ => vec_dot_q4k_q8k_4row_avx2(w0, w1, w2, w3, h_exp),
                                        }
                                    };
                                    out_chunk[i] += w_comb * r0;
                                    out_chunk[i + 1] += w_comb * r1;
                                    out_chunk[i + 2] += w_comb * r2;
                                    out_chunk[i + 3] += w_comb * r3;
                                    i += 4;
                                }
                            }
                            while i + 1 < len {
                                let col = base_col + i;
                                let w0 = &d_slice[col * d_rb..(col + 1) * d_rb];
                                let w1 = &d_slice[(col + 1) * d_rb..(col + 2) * d_rb];
                                let (r0, r1) = unsafe { dot_2row_q8k(d_dtype, w0, w1, h_exp) };
                                out_chunk[i] += w_comb * r0;
                                out_chunk[i + 1] += w_comb * r1;
                                i += 2;
                            }
                            if i < len {
                                let col = base_col + i;
                                let w0 = &d_slice[col * d_rb..(col + 1) * d_rb];
                                out_chunk[i] += w_comb * unsafe { dot_row_q8k(d_dtype, w0, h_exp) };
                            }
                        }
                    });
            }
            _ => {
                let mut h_f32 = vec![0.0f32; k_cpu * n_ff_exp];
                h_f32
                    .par_chunks_mut(n_ff_exp)
                    .enumerate()
                    .for_each(|(ei, h_slice)| {
                        let exp_id = experts[ei].0;
                        let mut deq = Vec::new();
                        compute_geglu_block(exp_id, 0, h_slice, &mut deq);
                    });
                let direct = cpu_quant_family(d_dtype) == CpuQuantFamily::DirectF32;
                dst_out[..n_embd]
                    .par_chunks_mut(64)
                    .enumerate()
                    .for_each(|(ci, out_chunk)| {
                        let base_col = ci * 64;
                        let len = out_chunk.len();
                        let mut w_f32 = if direct { Vec::new() } else { vec![0.0f32; n_ff_exp] };
                        for (ei, &(exp_id, w_comb)) in experts.iter().enumerate() {
                            let h_exp = &h_f32[ei * n_ff_exp..(ei + 1) * n_ff_exp];
                            let d_slice =
                                &d_bytes[exp_id * d_exp_bytes..(exp_id + 1) * d_exp_bytes];
                            for i in 0..len {
                                let col = base_col + i;
                                let w0 = &d_slice[col * d_rb..(col + 1) * d_rb];
                                let val = if direct {
                                    unsafe { dot_row_direct_f32(d_dtype, w0, h_exp) }
                                } else {
                                    let _ = dequantize_slice(w0, d_dtype, &mut w_f32);
                                    unsafe { vec_dot_f32_avx2(&w_f32, h_exp) }
                                };
                                out_chunk[i] += w_comb * val;
                            }
                        }
                    });
            }
        }

        Ok(())
    }

    /// Kjører én valgt Gemma 4 MoE-ekspert fra sammenslått 3D `ffn_gate_up_exps` + `ffn_down_exps`.
    #[allow(dead_code)]
    pub fn ffn_geglu_merged_expert_1tok(
        gate_up_exps: &Self,
        down_exps: &Self,
        expert_id: usize,
        n_ff_exp: usize,
        n_embd: usize,
        x_1tok: &[f32],
    ) -> Result<Vec<f32>> {
        let gu_row_bytes = (n_embd / gate_up_exps.dtype.block_size()) * gate_up_exps.dtype.type_size();
        let gu_exp_bytes = (2 * n_ff_exp) * gu_row_bytes;
        let gu_off = expert_id * gu_exp_bytes;

        let dn_row_bytes = (n_ff_exp / down_exps.dtype.block_size()) * down_exps.dtype.type_size();
        let dn_exp_bytes = n_embd * dn_row_bytes;
        let dn_off = expert_id * dn_exp_bytes;

        if let (Some(ref b_gu), Some(ref b_dn)) = (&gate_up_exps.gpu_buf, &down_exps.gpu_buf) {
            if gu_off + gu_exp_bytes <= b_gu.byte_len && dn_off + dn_exp_bytes <= b_dn.byte_len {
                if let Some(cuda) = crate::gpu::CudaEngine::global() {
                    if let Some(out) = cuda.ffn_geglu_merged_fused_offset(
                        b_gu,
                        gu_off,
                        b_dn,
                        dn_off,
                        x_1tok,
                        1,
                        n_embd,
                        n_ff_exp,
                    ) {
                        return Ok(out);
                    }
                }
            }
        }

        let mut out = vec![0.0f32; n_embd];
        Self::ffn_geglu_moe_experts_cpu_1tok(
            Some(gate_up_exps),
            None,
            None,
            down_exps,
            &[(expert_id, 1.0f32)],
            n_ff_exp,
            n_embd,
            x_1tok,
            &mut out,
        )?;
        Ok(out)
    }

    /// Kjører én valgt Gemma 4 MoE-ekspert fra separate 3D `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`.
    #[allow(dead_code)]
    pub fn ffn_geglu_separate_expert_1tok(
        gate_exps: &Self,
        up_exps: &Self,
        down_exps: &Self,
        expert_id: usize,
        n_ff_exp: usize,
        n_embd: usize,
        x_1tok: &[f32],
    ) -> Result<Vec<f32>> {
        let g_exp_bytes =
            n_ff_exp * (n_embd / gate_exps.dtype.block_size()) * gate_exps.dtype.type_size();
        let u_exp_bytes =
            n_ff_exp * (n_embd / up_exps.dtype.block_size()) * up_exps.dtype.type_size();
        let d_exp_bytes =
            n_embd * (n_ff_exp / down_exps.dtype.block_size()) * down_exps.dtype.type_size();
        let g_off = expert_id * g_exp_bytes;
        let u_off = expert_id * u_exp_bytes;
        let d_off = expert_id * d_exp_bytes;

        if let (Some(ref bg), Some(ref bu), Some(ref bd)) =
            (&gate_exps.gpu_buf, &up_exps.gpu_buf, &down_exps.gpu_buf)
        {
            if g_off + g_exp_bytes <= bg.byte_len
                && u_off + u_exp_bytes <= bu.byte_len
                && d_off + d_exp_bytes <= bd.byte_len
            {
                if let Some(cuda) = crate::gpu::CudaEngine::global() {
                    if let Some(out) = cuda.ffn_geglu_fused_offset(
                        bg,
                        g_off,
                        bu,
                        u_off,
                        bd,
                        d_off,
                        x_1tok,
                        1,
                        n_embd,
                        n_ff_exp,
                    ) {
                        return Ok(out);
                    }
                }
            }
        }

        let mut out = vec![0.0f32; n_embd];
        Self::ffn_geglu_moe_experts_cpu_1tok(
            None,
            Some(gate_exps),
            Some(up_exps),
            down_exps,
            &[(expert_id, 1.0f32)],
            n_ff_exp,
            n_embd,
            x_1tok,
            &mut out,
        )?;
        Ok(out)
    }
}

// ============================================================================
// 3. EGNE KVANTISERINGSBLOKKER OG EKTE AVX2 + FMA SIMD-KJERNER
// ============================================================================

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
/// Forskjøvet med +12 slik at alle verdier er [0..24] (0 overflow i `pmaddubsw`: 2*24*127=6096 << 32767!)
/// Fjerner `vpabsb` + `vpsignb` helt fra AVX2 MXFP4-kjernen!
const KVALUES_MXFP4_U8: [u8; 16] = [12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0];

#[inline(always)]
fn e8m0_to_fp32_half(x: u8) -> f32 {
    let bits: u32 = if x < 2 {
        0x0020_0000u32 << x
    } else {
        ((x - 1) as u32) << 23
    };
    f32::from_bits(bits)
}

#[inline(always)]
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x03ff) as u32;
    if e == 0 {
        if m == 0 {
            f32::from_bits(s)
        } else {
            let mut m = m;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            f32::from_bits(s | (e << 23) | (m << 13))
        }
    } else if e == 31 {
        f32::from_bits(s | 0x7f800000 | (m << 13))
    } else {
        f32::from_bits(s | ((e + 112) << 23) | (m << 13))
    }
}

#[inline(always)]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[derive(Clone, Copy)]
#[repr(C)]
struct BlockQ8K {
    d: f32,
    qs: [i8; 256],
    bsums: [i16; 16],
}

impl BlockQ8K {
    #[inline(always)]
    const fn zeroed() -> Self {
        Self {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i16; 16],
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
struct BlockQ8_0 {
    d: f32,
    s: f32,    // sum(x_f32) for Q4_1 / Q5_1 offset term
    bsum: i32, // eksakt sum(qs) for lynrask null-abs Q4_0 / Q5_0 offset term!
    qs: [i8; 32],
}

impl BlockQ8_0 {
    #[inline(always)]
    const fn zeroed() -> Self {
        Self {
            d: 0.0,
            s: 0.0,
            bsum: 0,
            qs: [0i8; 32],
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_row_q8_k_avx2(x: &[f32], out: &mut [BlockQ8K]) {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let vmin = _mm256_set1_ps(-127.0f32);
    let vmax = _mm256_set1_ps(127.0f32);

    for (blk_idx, blk) in out.iter_mut().enumerate() {
        let src = x.as_ptr().add(blk_idx * 256);
        let mut max_v0 = _mm256_setzero_ps();
        let mut max_v1 = _mm256_setzero_ps();
        for i in (0..256).step_by(16) {
            let v0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src.add(i)));
            let v1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src.add(i + 8)));
            max_v0 = _mm256_max_ps(max_v0, v0);
            max_v1 = _mm256_max_ps(max_v1, v1);
        }
        let max_v = _mm256_max_ps(max_v0, max_v1);
        let hi128 = _mm256_extractf128_ps(max_v, 1);
        let lo128 = _mm256_castps256_ps128(max_v);
        let m128 = _mm_max_ps(lo128, hi128);
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let max_abs = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1)));

        if max_abs == 0.0 {
            *blk = BlockQ8K::zeroed();
            continue;
        }
        let d = max_abs / 127.0f32;
        let iscale = 127.0f32 / max_abs;
        blk.d = d;
        let vscale = _mm256_set1_ps(iscale);
        let qs_ptr = blk.qs.as_mut_ptr();

        for g in 0..8 {
            let base = g * 32;
            let f0 = _mm256_min_ps(
                _mm256_max_ps(
                    _mm256_round_ps(
                        _mm256_mul_ps(_mm256_loadu_ps(src.add(base)), vscale),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                    ),
                    vmin,
                ),
                vmax,
            );
            let f1 = _mm256_min_ps(
                _mm256_max_ps(
                    _mm256_round_ps(
                        _mm256_mul_ps(_mm256_loadu_ps(src.add(base + 8)), vscale),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                    ),
                    vmin,
                ),
                vmax,
            );
            let f2 = _mm256_min_ps(
                _mm256_max_ps(
                    _mm256_round_ps(
                        _mm256_mul_ps(_mm256_loadu_ps(src.add(base + 16)), vscale),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                    ),
                    vmin,
                ),
                vmax,
            );
            let f3 = _mm256_min_ps(
                _mm256_max_ps(
                    _mm256_round_ps(
                        _mm256_mul_ps(_mm256_loadu_ps(src.add(base + 24)), vscale),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                    ),
                    vmin,
                ),
                vmax,
            );

            let i0 = _mm256_cvtps_epi32(f0);
            let i1 = _mm256_cvtps_epi32(f1);
            let i2 = _mm256_cvtps_epi32(f2);
            let i3 = _mm256_cvtps_epi32(f3);

            blk.bsums[g * 2] = hsum_epi32_avx2(_mm256_add_epi32(i0, i1)) as i16;
            blk.bsums[g * 2 + 1] = hsum_epi32_avx2(_mm256_add_epi32(i2, i3)) as i16;

            let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
            let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
            let b32 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
            _mm256_storeu_si256(qs_ptr.add(base) as *mut __m256i, b32);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_row_q8_0_avx2(x: &[f32], out: &mut [BlockQ8_0]) {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0f32);
    let vmin = _mm256_set1_ps(-127.0f32);
    let vmax = _mm256_set1_ps(127.0f32);

    for (blk_idx, blk) in out.iter_mut().enumerate() {
        let src = x.as_ptr().add(blk_idx * 32);
        let x0 = _mm256_loadu_ps(src);
        let x1 = _mm256_loadu_ps(src.add(8));
        let x2 = _mm256_loadu_ps(src.add(16));
        let x3 = _mm256_loadu_ps(src.add(24));

        let sum_v = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
        let max_v = _mm256_max_ps(
            _mm256_max_ps(
                _mm256_andnot_ps(sign_mask, x0),
                _mm256_andnot_ps(sign_mask, x1),
            ),
            _mm256_max_ps(
                _mm256_andnot_ps(sign_mask, x2),
                _mm256_andnot_ps(sign_mask, x3),
            ),
        );
        let hi128 = _mm256_extractf128_ps(max_v, 1);
        let lo128 = _mm256_castps256_ps128(max_v);
        let m128 = _mm_max_ps(lo128, hi128);
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let max_abs = _mm_cvtss_f32(_mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1)));

        if max_abs == 0.0 {
            *blk = BlockQ8_0::zeroed();
            continue;
        }
        let d = max_abs / 127.0f32;
        let id = 127.0f32 / max_abs;
        blk.d = d;
        blk.s = hsum_ps_avx2(sum_v);
        let vid = _mm256_set1_ps(id);

        let i0 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps(
                    _mm256_mul_ps(x0, vid),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                ),
                vmin,
            ),
            vmax,
        ));
        let i1 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps(
                    _mm256_mul_ps(x1, vid),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                ),
                vmin,
            ),
            vmax,
        ));
        let i2 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps(
                    _mm256_mul_ps(x2, vid),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                ),
                vmin,
            ),
            vmax,
        ));
        let i3 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps(
                    _mm256_mul_ps(x3, vid),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
                ),
                vmin,
            ),
            vmax,
        ));

        blk.bsum = hsum_epi32_avx2(_mm256_add_epi32(
            _mm256_add_epi32(i0, i1),
            _mm256_add_epi32(i2, i3),
        ));
        let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        let b32 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256(blk.qs.as_mut_ptr() as *mut __m256i, b32);
    }
}

#[inline(always)]
fn quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        quantize_row_q8_k_avx2(x, out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for (blk_idx, blk) in out.iter_mut().enumerate() {
            let src = &x[blk_idx * 256..(blk_idx + 1) * 256];
            let mut max_abs = 0.0f32;
            for &v in src {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs == 0.0 {
                *blk = BlockQ8K::zeroed();
                continue;
            }
            let iscale = 127.0f32 / max_abs;
            blk.d = max_abs / 127.0f32;
            for j in 0..16 {
                let mut bsum = 0i16;
                let base = j * 16;
                for l in 0..16 {
                    let q = (src[base + l] * iscale).round().clamp(-127.0, 127.0) as i8;
                    blk.qs[base + l] = q;
                    bsum += q as i16;
                }
                blk.bsums[j] = bsum;
            }
        }
    }
}

#[inline(always)]
fn quantize_row_q8_0(x: &[f32], out: &mut [BlockQ8_0]) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        quantize_row_q8_0_avx2(x, out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        for (blk_idx, blk) in out.iter_mut().enumerate() {
            let src = &x[blk_idx * 32..(blk_idx + 1) * 32];
            let mut max_abs = 0.0f32;
            let mut sum_x = 0.0f32;
            for &v in src {
                sum_x += v;
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs == 0.0 {
                *blk = BlockQ8_0::zeroed();
                continue;
            }
            let d = max_abs / 127.0f32;
            let id = 127.0f32 / max_abs;
            blk.d = d;
            blk.s = sum_x;
            let mut bsum = 0i32;
            for i in 0..32 {
                let q = (src[i] * id).round().clamp(-127.0, 127.0) as i8;
                blk.qs[i] = q;
                bsum += q as i32;
            }
            blk.bsum = bsum;
        }
    }
}

#[inline(always)]
fn decode_q4k_scales(scales: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut sc = [0u8; 8];
    let mut m = [0u8; 8];
    for j in 0..4 {
        sc[j] = scales[j] & 63;
        m[j] = scales[j + 4] & 63;
    }
    for j in 4..8 {
        sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        m[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
    (sc, m)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn f16_to_f32_hw(h: u16) -> f32 {
    use std::arch::x86_64::*;
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_epi32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi128 = _mm256_extracti128_si256(v, 1);
    let lo128 = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo128, hi128);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi32(sum128, hi64);
    let hi32 = _mm_shuffle_epi32(sum64, 0b01_01_01_01);
    _mm_cvtsi128_si32(_mm_add_epi32(sum64, hi32))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_ps_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi128 = _mm256_extractf128_ps(v, 1);
    let lo128 = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// AVX2 + FMA + F16C prikkprodukt for `Q4_K` (0 indre horisontale reduksjoner + prefetch!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q4k_q8k_avx2(w_bytes: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut acc = _mm256_setzero_ps();
    let mut sum_min = 0.0f32;
    let w_base = w_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b = w_base.add(blk_idx * 144);
        if blk_idx + 1 < nb {
            _mm_prefetch(b.add(144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b.add(208) as *const i8, _MM_HINT_T0);
        }
        let d = f16_to_f32_hw(u16::from_le_bytes([*b, *b.add(1)])) * x_blk.d;
        let dmin = f16_to_f32_hw(u16::from_le_bytes([*b.add(2), *b.add(3)])) * x_blk.d;
        let (sc, m) = decode_q4k_scales(std::slice::from_raw_parts(b.add(4), 12));
        let qs_ptr = b.add(16);
        let x_ptr = x_blk.qs.as_ptr();

        let mut sumi = _mm256_setzero_si256();
        let mut msum = 0i32;

        for chunk in 0..4 {
            let is = chunk * 2;
            let q_bytes = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);
            let q_lo = _mm256_and_si256(q_bytes, mask_0f);
            let q_hi = _mm256_and_si256(_mm256_srli_epi16(q_bytes, 4), mask_0f);

            let x_lo = _mm256_loadu_si256(x_ptr.add(chunk * 64) as *const __m256i);
            let x_hi = _mm256_loadu_si256(x_ptr.add(chunk * 64 + 32) as *const __m256i);

            let p_lo = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q_lo, x_lo),
                _mm256_set1_epi16(sc[is] as i16),
            );
            let p_hi = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q_hi, x_hi),
                _mm256_set1_epi16(sc[is + 1] as i16),
            );
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p_lo, p_hi));

            let bsum_lo = (x_blk.bsums[chunk * 4] as i32) + (x_blk.bsums[chunk * 4 + 1] as i32);
            let bsum_hi =
                (x_blk.bsums[chunk * 4 + 2] as i32) + (x_blk.bsums[chunk * 4 + 3] as i32);
            msum += bsum_lo * (m[is] as i32) + bsum_hi * (m[is + 1] as i32);
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        sum_min += dmin * (msum as f32);
    }

    hsum_ps_avx2(acc) - sum_min
}

/// 2-raders register-blokkert AVX2 + FMA + F16C `Q4_K`-kjerne (halverer `x`-last og dobler FMA-IPC!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q4k_q8k_2row_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    x_blocks: &[BlockQ8K],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut sum_min0 = 0.0f32;
    let mut sum_min1 = 0.0f32;
    let w0_base = w0_bytes.as_ptr();
    let w1_base = w1_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b0 = w0_base.add(blk_idx * 144);
        let b1 = w1_base.add(blk_idx * 144);
        if blk_idx + 1 < nb {
            _mm_prefetch(b0.add(144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b0.add(208) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(144) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(208) as *const i8, _MM_HINT_T0);
        }

        let d0 = f16_to_f32_hw(u16::from_le_bytes([*b0, *b0.add(1)])) * x_blk.d;
        let dmin0 = f16_to_f32_hw(u16::from_le_bytes([*b0.add(2), *b0.add(3)])) * x_blk.d;
        let (sc0, m0) = decode_q4k_scales(std::slice::from_raw_parts(b0.add(4), 12));

        let d1 = f16_to_f32_hw(u16::from_le_bytes([*b1, *b1.add(1)])) * x_blk.d;
        let dmin1 = f16_to_f32_hw(u16::from_le_bytes([*b1.add(2), *b1.add(3)])) * x_blk.d;
        let (sc1, m1) = decode_q4k_scales(std::slice::from_raw_parts(b1.add(4), 12));

        let qs0 = b0.add(16);
        let qs1 = b1.add(16);
        let x_ptr = x_blk.qs.as_ptr();

        let mut sumi0 = _mm256_setzero_si256();
        let mut sumi1 = _mm256_setzero_si256();
        let mut msum0 = 0i32;
        let mut msum1 = 0i32;

        for chunk in 0..4 {
            let is = chunk * 2;
            let x_lo = _mm256_loadu_si256(x_ptr.add(chunk * 64) as *const __m256i);
            let x_hi = _mm256_loadu_si256(x_ptr.add(chunk * 64 + 32) as *const __m256i);

            let q0 = _mm256_loadu_si256(qs0.add(chunk * 32) as *const __m256i);
            let q0_lo = _mm256_and_si256(q0, mask_0f);
            let q0_hi = _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask_0f);
            let p0_lo = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q0_lo, x_lo),
                _mm256_set1_epi16(sc0[is] as i16),
            );
            let p0_hi = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q0_hi, x_hi),
                _mm256_set1_epi16(sc0[is + 1] as i16),
            );
            sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(p0_lo, p0_hi));

            let q1 = _mm256_loadu_si256(qs1.add(chunk * 32) as *const __m256i);
            let q1_lo = _mm256_and_si256(q1, mask_0f);
            let q1_hi = _mm256_and_si256(_mm256_srli_epi16(q1, 4), mask_0f);
            let p1_lo = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q1_lo, x_lo),
                _mm256_set1_epi16(sc1[is] as i16),
            );
            let p1_hi = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q1_hi, x_hi),
                _mm256_set1_epi16(sc1[is + 1] as i16),
            );
            sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p1_lo, p1_hi));

            let bsum_lo = (x_blk.bsums[chunk * 4] as i32) + (x_blk.bsums[chunk * 4 + 1] as i32);
            let bsum_hi =
                (x_blk.bsums[chunk * 4 + 2] as i32) + (x_blk.bsums[chunk * 4 + 3] as i32);
            msum0 += bsum_lo * (m0[is] as i32) + bsum_hi * (m0[is + 1] as i32);
            msum1 += bsum_lo * (m1[is] as i32) + bsum_hi * (m1[is + 1] as i32);
        }

        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sumi0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
        sum_min0 += dmin0 * (msum0 as f32);
        sum_min1 += dmin1 * (msum1 as f32);
    }

    (hsum_ps_avx2(acc0) - sum_min0, hsum_ps_avx2(acc1) - sum_min1)
}

/// AVX2 + FMA + F16C prikkprodukt for `Q6_K` (fjerner alle 16 indre hsum-reduksjoner per blokk!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q6k_q8k_avx2(w_bytes: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_30 = _mm256_set1_epi8(0x30);
    let mut acc = _mm256_setzero_ps();
    let mut sum_bias = 0.0f32;
    let w_base = w_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b = w_base.add(blk_idx * 210);
        if blk_idx + 1 < nb {
            _mm_prefetch(b.add(210) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b.add(274) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b.add(338) as *const i8, _MM_HINT_T0);
        }
        let ql_ptr = b;
        let qh_ptr = b.add(128);
        let sc_ptr = b.add(192) as *const i8;
        let d = f16_to_f32_hw(u16::from_le_bytes([*b.add(208), *b.add(209)])) * x_blk.d;
        let x_ptr = x_blk.qs.as_ptr();

        let mut sumi = _mm256_setzero_si256();
        let mut bsum_acc = 0i32;

        for half in 0..2 {
            let ql0 = _mm256_loadu_si256(ql_ptr.add(half * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(ql_ptr.add(half * 64 + 32) as *const __m256i);
            let qh0 = _mm256_loadu_si256(qh_ptr.add(half * 32) as *const __m256i);

            let q1_u = _mm256_or_si256(
                _mm256_and_si256(ql0, mask_0f),
                _mm256_and_si256(_mm256_slli_epi16(qh0, 4), mask_30),
            );
            let q2_u = _mm256_or_si256(
                _mm256_and_si256(ql1, mask_0f),
                _mm256_and_si256(_mm256_slli_epi16(qh0, 2), mask_30),
            );
            let q3_u = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                _mm256_and_si256(qh0, mask_30),
            );
            let q4_u = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                _mm256_and_si256(_mm256_srli_epi16(qh0, 2), mask_30),
            );

            let x1 = _mm256_loadu_si256(x_ptr.add(half * 128) as *const __m256i);
            let x2 = _mm256_loadu_si256(x_ptr.add(half * 128 + 32) as *const __m256i);
            let x3 = _mm256_loadu_si256(x_ptr.add(half * 128 + 64) as *const __m256i);
            let x4 = _mm256_loadu_si256(x_ptr.add(half * 128 + 96) as *const __m256i);

            let g = half * 8;
            let s0 = *sc_ptr.add(g) as i16;
            let s1 = *sc_ptr.add(g + 1) as i16;
            let s2 = *sc_ptr.add(g + 2) as i16;
            let s3 = *sc_ptr.add(g + 3) as i16;
            let s4 = *sc_ptr.add(g + 4) as i16;
            let s5 = *sc_ptr.add(g + 5) as i16;
            let s6 = *sc_ptr.add(g + 6) as i16;
            let s7 = *sc_ptr.add(g + 7) as i16;

            let sc01 = _mm256_set_m128i(_mm_set1_epi16(s1), _mm_set1_epi16(s0));
            let sc23 = _mm256_set_m128i(_mm_set1_epi16(s3), _mm_set1_epi16(s2));
            let sc45 = _mm256_set_m128i(_mm_set1_epi16(s5), _mm_set1_epi16(s4));
            let sc67 = _mm256_set_m128i(_mm_set1_epi16(s7), _mm_set1_epi16(s6));

            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1_u, x1), sc01);
            let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q2_u, x2), sc23);
            let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(q3_u, x3), sc45);
            let p4 = _mm256_madd_epi16(_mm256_maddubs_epi16(q4_u, x4), sc67);

            sumi = _mm256_add_epi32(
                sumi,
                _mm256_add_epi32(_mm256_add_epi32(p1, p2), _mm256_add_epi32(p3, p4)),
            );

            bsum_acc += (x_blk.bsums[g] as i32) * (s0 as i32)
                + (x_blk.bsums[g + 1] as i32) * (s1 as i32)
                + (x_blk.bsums[g + 2] as i32) * (s2 as i32)
                + (x_blk.bsums[g + 3] as i32) * (s3 as i32)
                + (x_blk.bsums[g + 4] as i32) * (s4 as i32)
                + (x_blk.bsums[g + 5] as i32) * (s5 as i32)
                + (x_blk.bsums[g + 6] as i32) * (s6 as i32)
                + (x_blk.bsums[g + 7] as i32) * (s7 as i32);
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        sum_bias += d * (-32.0f32 * (bsum_acc as f32));
    }

    hsum_ps_avx2(acc) + sum_bias
}

/// 2-raders AVX2 + FMA + F16C `Q6_K`-kjerne (kritisk for Gemma 4 `output.weight` / `ffn_down`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q6k_q8k_2row_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    x_blocks: &[BlockQ8K],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_30 = _mm256_set1_epi8(0x30);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut bias0 = 0.0f32;
    let mut bias1 = 0.0f32;
    let w0_base = w0_bytes.as_ptr();
    let w1_base = w1_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        let b0 = w0_base.add(blk_idx * 210);
        let b1 = w1_base.add(blk_idx * 210);
        if blk_idx + 1 < nb {
            _mm_prefetch(b0.add(210) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b0.add(274) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(210) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(274) as *const i8, _MM_HINT_T0);
        }
        let d0 = f16_to_f32_hw(u16::from_le_bytes([*b0.add(208), *b0.add(209)])) * x_blk.d;
        let d1 = f16_to_f32_hw(u16::from_le_bytes([*b1.add(208), *b1.add(209)])) * x_blk.d;
        let sc0_ptr = b0.add(192) as *const i8;
        let sc1_ptr = b1.add(192) as *const i8;
        let x_ptr = x_blk.qs.as_ptr();

        let mut sumi0 = _mm256_setzero_si256();
        let mut sumi1 = _mm256_setzero_si256();
        let mut bsum0 = 0i32;
        let mut bsum1 = 0i32;

        for half in 0..2 {
            let x1 = _mm256_loadu_si256(x_ptr.add(half * 128) as *const __m256i);
            let x2 = _mm256_loadu_si256(x_ptr.add(half * 128 + 32) as *const __m256i);
            let x3 = _mm256_loadu_si256(x_ptr.add(half * 128 + 64) as *const __m256i);
            let x4 = _mm256_loadu_si256(x_ptr.add(half * 128 + 96) as *const __m256i);
            let g = half * 8;

            // Rad 0
            {
                let ql0 = _mm256_loadu_si256(b0.add(half * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(b0.add(half * 64 + 32) as *const __m256i);
                let qh0 = _mm256_loadu_si256(b0.add(128 + half * 32) as *const __m256i);
                let q1_u = _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_0f),
                    _mm256_and_si256(_mm256_slli_epi16(qh0, 4), mask_30),
                );
                let q2_u = _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_0f),
                    _mm256_and_si256(_mm256_slli_epi16(qh0, 2), mask_30),
                );
                let q3_u = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                    _mm256_and_si256(qh0, mask_30),
                );
                let q4_u = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16(qh0, 2), mask_30),
                );
                let s0 = *sc0_ptr.add(g) as i16;
                let s1 = *sc0_ptr.add(g + 1) as i16;
                let s2 = *sc0_ptr.add(g + 2) as i16;
                let s3 = *sc0_ptr.add(g + 3) as i16;
                let s4 = *sc0_ptr.add(g + 4) as i16;
                let s5 = *sc0_ptr.add(g + 5) as i16;
                let s6 = *sc0_ptr.add(g + 6) as i16;
                let s7 = *sc0_ptr.add(g + 7) as i16;
                let p1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q1_u, x1),
                    _mm256_set_m128i(_mm_set1_epi16(s1), _mm_set1_epi16(s0)),
                );
                let p2 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q2_u, x2),
                    _mm256_set_m128i(_mm_set1_epi16(s3), _mm_set1_epi16(s2)),
                );
                let p3 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q3_u, x3),
                    _mm256_set_m128i(_mm_set1_epi16(s5), _mm_set1_epi16(s4)),
                );
                let p4 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4_u, x4),
                    _mm256_set_m128i(_mm_set1_epi16(s7), _mm_set1_epi16(s6)),
                );
                sumi0 = _mm256_add_epi32(
                    sumi0,
                    _mm256_add_epi32(_mm256_add_epi32(p1, p2), _mm256_add_epi32(p3, p4)),
                );
                bsum0 += (x_blk.bsums[g] as i32) * (s0 as i32)
                    + (x_blk.bsums[g + 1] as i32) * (s1 as i32)
                    + (x_blk.bsums[g + 2] as i32) * (s2 as i32)
                    + (x_blk.bsums[g + 3] as i32) * (s3 as i32)
                    + (x_blk.bsums[g + 4] as i32) * (s4 as i32)
                    + (x_blk.bsums[g + 5] as i32) * (s5 as i32)
                    + (x_blk.bsums[g + 6] as i32) * (s6 as i32)
                    + (x_blk.bsums[g + 7] as i32) * (s7 as i32);
            }

            // Rad 1
            {
                let ql0 = _mm256_loadu_si256(b1.add(half * 64) as *const __m256i);
                let ql1 = _mm256_loadu_si256(b1.add(half * 64 + 32) as *const __m256i);
                let qh0 = _mm256_loadu_si256(b1.add(128 + half * 32) as *const __m256i);
                let q1_u = _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_0f),
                    _mm256_and_si256(_mm256_slli_epi16(qh0, 4), mask_30),
                );
                let q2_u = _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_0f),
                    _mm256_and_si256(_mm256_slli_epi16(qh0, 2), mask_30),
                );
                let q3_u = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_0f),
                    _mm256_and_si256(qh0, mask_30),
                );
                let q4_u = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16(qh0, 2), mask_30),
                );
                let s0 = *sc1_ptr.add(g) as i16;
                let s1 = *sc1_ptr.add(g + 1) as i16;
                let s2 = *sc1_ptr.add(g + 2) as i16;
                let s3 = *sc1_ptr.add(g + 3) as i16;
                let s4 = *sc1_ptr.add(g + 4) as i16;
                let s5 = *sc1_ptr.add(g + 5) as i16;
                let s6 = *sc1_ptr.add(g + 6) as i16;
                let s7 = *sc1_ptr.add(g + 7) as i16;
                let p1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q1_u, x1),
                    _mm256_set_m128i(_mm_set1_epi16(s1), _mm_set1_epi16(s0)),
                );
                let p2 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q2_u, x2),
                    _mm256_set_m128i(_mm_set1_epi16(s3), _mm_set1_epi16(s2)),
                );
                let p3 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q3_u, x3),
                    _mm256_set_m128i(_mm_set1_epi16(s5), _mm_set1_epi16(s4)),
                );
                let p4 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(q4_u, x4),
                    _mm256_set_m128i(_mm_set1_epi16(s7), _mm_set1_epi16(s6)),
                );
                sumi1 = _mm256_add_epi32(
                    sumi1,
                    _mm256_add_epi32(_mm256_add_epi32(p1, p2), _mm256_add_epi32(p3, p4)),
                );
                bsum1 += (x_blk.bsums[g] as i32) * (s0 as i32)
                    + (x_blk.bsums[g + 1] as i32) * (s1 as i32)
                    + (x_blk.bsums[g + 2] as i32) * (s2 as i32)
                    + (x_blk.bsums[g + 3] as i32) * (s3 as i32)
                    + (x_blk.bsums[g + 4] as i32) * (s4 as i32)
                    + (x_blk.bsums[g + 5] as i32) * (s5 as i32)
                    + (x_blk.bsums[g + 6] as i32) * (s6 as i32)
                    + (x_blk.bsums[g + 7] as i32) * (s7 as i32);
            }
        }

        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sumi0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
        bias0 += d0 * (-32.0f32 * (bsum0 as f32));
        bias1 += d1 * (-32.0f32 * (bsum1 as f32));
    }

    (hsum_ps_avx2(acc0) + bias0, hsum_ps_avx2(acc1) + bias1)
}

/// AVX2 + FMA + F16C prikkprodukt for `Q5_K` (0 indre horisontale reduksjoner!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q5k_q8k_avx2(w_bytes: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_10 = _mm256_set1_epi8(0x10);
    let mut acc = _mm256_setzero_ps();
    let mut sum_min = 0.0f32;
    let w_base = w_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b = w_base.add(blk_idx * 176);
        if blk_idx + 1 < nb {
            _mm_prefetch(b.add(176) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b.add(240) as *const i8, _MM_HINT_T0);
        }
        let d = f16_to_f32_hw(u16::from_le_bytes([*b, *b.add(1)])) * x_blk.d;
        let dmin = f16_to_f32_hw(u16::from_le_bytes([*b.add(2), *b.add(3)])) * x_blk.d;
        let (sc, m) = decode_q4k_scales(std::slice::from_raw_parts(b.add(4), 12));
        let mut qh_cur = _mm256_loadu_si256(b.add(16) as *const __m256i);
        let qs_ptr = b.add(48);
        let x_ptr = x_blk.qs.as_ptr();

        let mut sumi = _mm256_setzero_si256();
        let mut msum = 0i32;

        for chunk in 0..4 {
            let is = chunk * 2;
            let q_bytes = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);

            let h0 = _mm256_and_si256(_mm256_slli_epi16(qh_cur, 4), mask_10);
            let h1 = _mm256_and_si256(_mm256_slli_epi16(qh_cur, 3), mask_10);
            qh_cur = _mm256_srli_epi16(qh_cur, 2);

            let q_lo = _mm256_or_si256(_mm256_and_si256(q_bytes, mask_0f), h0);
            let q_hi = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(q_bytes, 4), mask_0f),
                h1,
            );

            let x_lo = _mm256_loadu_si256(x_ptr.add(chunk * 64) as *const __m256i);
            let x_hi = _mm256_loadu_si256(x_ptr.add(chunk * 64 + 32) as *const __m256i);

            let p_lo = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q_lo, x_lo),
                _mm256_set1_epi16(sc[is] as i16),
            );
            let p_hi = _mm256_madd_epi16(
                _mm256_maddubs_epi16(q_hi, x_hi),
                _mm256_set1_epi16(sc[is + 1] as i16),
            );
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p_lo, p_hi));

            let bsum_lo = (x_blk.bsums[chunk * 4] as i32) + (x_blk.bsums[chunk * 4 + 1] as i32);
            let bsum_hi =
                (x_blk.bsums[chunk * 4 + 2] as i32) + (x_blk.bsums[chunk * 4 + 3] as i32);
            msum += bsum_lo * (m[is] as i32) + bsum_hi * (m[is + 1] as i32);
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
        sum_min += dmin * (msum as f32);
    }

    hsum_ps_avx2(acc) - sum_min
}

/// 2-raders AVX2 + FMA + F16C `Q5_K`-kjerne.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q5k_q8k_2row_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    x_blocks: &[BlockQ8K],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_10 = _mm256_set1_epi8(0x10);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut sum_min0 = 0.0f32;
    let mut sum_min1 = 0.0f32;
    let w0_base = w0_bytes.as_ptr();
    let w1_base = w1_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b0 = w0_base.add(blk_idx * 176);
        let b1 = w1_base.add(blk_idx * 176);
        if blk_idx + 1 < nb {
            _mm_prefetch(b0.add(176) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(176) as *const i8, _MM_HINT_T0);
        }
        let d0 = f16_to_f32_hw(u16::from_le_bytes([*b0, *b0.add(1)])) * x_blk.d;
        let dmin0 = f16_to_f32_hw(u16::from_le_bytes([*b0.add(2), *b0.add(3)])) * x_blk.d;
        let (sc0, m0) = decode_q4k_scales(std::slice::from_raw_parts(b0.add(4), 12));
        let mut qh0 = _mm256_loadu_si256(b0.add(16) as *const __m256i);

        let d1 = f16_to_f32_hw(u16::from_le_bytes([*b1, *b1.add(1)])) * x_blk.d;
        let dmin1 = f16_to_f32_hw(u16::from_le_bytes([*b1.add(2), *b1.add(3)])) * x_blk.d;
        let (sc1, m1) = decode_q4k_scales(std::slice::from_raw_parts(b1.add(4), 12));
        let mut qh1 = _mm256_loadu_si256(b1.add(16) as *const __m256i);

        let qs0 = b0.add(48);
        let qs1 = b1.add(48);
        let x_ptr = x_blk.qs.as_ptr();

        let mut sumi0 = _mm256_setzero_si256();
        let mut sumi1 = _mm256_setzero_si256();
        let mut msum0 = 0i32;
        let mut msum1 = 0i32;

        for chunk in 0..4 {
            let is = chunk * 2;
            let x_lo = _mm256_loadu_si256(x_ptr.add(chunk * 64) as *const __m256i);
            let x_hi = _mm256_loadu_si256(x_ptr.add(chunk * 64 + 32) as *const __m256i);

            let q0_b = _mm256_loadu_si256(qs0.add(chunk * 32) as *const __m256i);
            let h00 = _mm256_and_si256(_mm256_slli_epi16(qh0, 4), mask_10);
            let h01 = _mm256_and_si256(_mm256_slli_epi16(qh0, 3), mask_10);
            qh0 = _mm256_srli_epi16(qh0, 2);
            let q0_lo = _mm256_or_si256(_mm256_and_si256(q0_b, mask_0f), h00);
            let q0_hi = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(q0_b, 4), mask_0f),
                h01,
            );
            sumi0 = _mm256_add_epi32(
                sumi0,
                _mm256_add_epi32(
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q0_lo, x_lo),
                        _mm256_set1_epi16(sc0[is] as i16),
                    ),
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q0_hi, x_hi),
                        _mm256_set1_epi16(sc0[is + 1] as i16),
                    ),
                ),
            );

            let q1_b = _mm256_loadu_si256(qs1.add(chunk * 32) as *const __m256i);
            let h10 = _mm256_and_si256(_mm256_slli_epi16(qh1, 4), mask_10);
            let h11 = _mm256_and_si256(_mm256_slli_epi16(qh1, 3), mask_10);
            qh1 = _mm256_srli_epi16(qh1, 2);
            let q1_lo = _mm256_or_si256(_mm256_and_si256(q1_b, mask_0f), h10);
            let q1_hi = _mm256_or_si256(
                _mm256_and_si256(_mm256_srli_epi16(q1_b, 4), mask_0f),
                h11,
            );
            sumi1 = _mm256_add_epi32(
                sumi1,
                _mm256_add_epi32(
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q1_lo, x_lo),
                        _mm256_set1_epi16(sc1[is] as i16),
                    ),
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q1_hi, x_hi),
                        _mm256_set1_epi16(sc1[is + 1] as i16),
                    ),
                ),
            );

            let bsum_lo = (x_blk.bsums[chunk * 4] as i32) + (x_blk.bsums[chunk * 4 + 1] as i32);
            let bsum_hi =
                (x_blk.bsums[chunk * 4 + 2] as i32) + (x_blk.bsums[chunk * 4 + 3] as i32);
            msum0 += bsum_lo * (m0[is] as i32) + bsum_hi * (m0[is + 1] as i32);
            msum1 += bsum_lo * (m1[is] as i32) + bsum_hi * (m1[is + 1] as i32);
        }

        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sumi0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
        sum_min0 += dmin0 * (msum0 as f32);
        sum_min1 += dmin1 * (msum1 as f32);
    }

    (hsum_ps_avx2(acc0) - sum_min0, hsum_ps_avx2(acc1) - sum_min1)
}

/// AVX2 + FMA + F16C prikkprodukt for `IQ4_XS` (0 indre horisontale reduksjoner!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_iq4xs_q8k_avx2(w_bytes: &[u8], x_blocks: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;
    let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut acc = _mm256_setzero_ps();
    let w_base = w_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b = w_base.add(blk_idx * 136);
        if blk_idx + 1 < nb {
            _mm_prefetch(b.add(136) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b.add(200) as *const i8, _MM_HINT_T0);
        }
        let d = f16_to_f32_hw(u16::from_le_bytes([*b, *b.add(1)])) * x_blk.d;
        let scales_h = u16::from_le_bytes([*b.add(2), *b.add(3)]);
        let scales_l = std::slice::from_raw_parts(b.add(4), 4);
        let qs_ptr = b.add(8);
        let x_ptr = x_blk.qs.as_ptr();

        let mut sumi = _mm256_setzero_si256();
        for ib in 0..8 {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = (ls - 32) as i16;

            let q16 = _mm_loadu_si128(qs_ptr.add(ib * 16) as *const __m128i);
            let q_lo = _mm_and_si128(q16, mask_0f);
            let q_hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask_0f);
            let w_vec = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(q_hi, q_lo));
            let x_vec = _mm256_loadu_si256(x_ptr.add(ib * 32) as *const __m256i);

            let w_abs = _mm256_abs_epi8(w_vec);
            let x_signed = _mm256_sign_epi8(x_vec, w_vec);
            let prod_16 = _mm256_maddubs_epi16(w_abs, x_signed);
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(prod_16, _mm256_set1_epi16(dl)));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum_ps_avx2(acc)
}

/// 2-raders AVX2 + FMA + F16C `IQ4_XS`-kjerne.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_iq4xs_q8k_2row_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    x_blocks: &[BlockQ8K],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let w0_base = w0_bytes.as_ptr();
    let w1_base = w1_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b0 = w0_base.add(blk_idx * 136);
        let b1 = w1_base.add(blk_idx * 136);
        if blk_idx + 1 < nb {
            _mm_prefetch(b0.add(136) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(136) as *const i8, _MM_HINT_T0);
        }
        let d0 = f16_to_f32_hw(u16::from_le_bytes([*b0, *b0.add(1)])) * x_blk.d;
        let sh0 = u16::from_le_bytes([*b0.add(2), *b0.add(3)]);
        let sl0 = std::slice::from_raw_parts(b0.add(4), 4);
        let qs0 = b0.add(8);

        let d1 = f16_to_f32_hw(u16::from_le_bytes([*b1, *b1.add(1)])) * x_blk.d;
        let sh1 = u16::from_le_bytes([*b1.add(2), *b1.add(3)]);
        let sl1 = std::slice::from_raw_parts(b1.add(4), 4);
        let qs1 = b1.add(8);

        let x_ptr = x_blk.qs.as_ptr();
        let mut sumi0 = _mm256_setzero_si256();
        let mut sumi1 = _mm256_setzero_si256();

        for ib in 0..8 {
            let x_vec = _mm256_loadu_si256(x_ptr.add(ib * 32) as *const __m256i);

            let dl0 = ((((sl0[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                | ((((sh0 >> (2 * ib)) & 3) as i32) << 4)
                - 32) as i16;
            let q16_0 = _mm_loadu_si128(qs0.add(ib * 16) as *const __m128i);
            let w0 = _mm256_shuffle_epi8(
                lut256,
                _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(q16_0, 4), mask_0f),
                    _mm_and_si128(q16_0, mask_0f),
                ),
            );
            let p0 = _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x_vec, w0));
            sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(p0, _mm256_set1_epi16(dl0)));

            let dl1 = ((((sl1[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                | ((((sh1 >> (2 * ib)) & 3) as i32) << 4)
                - 32) as i16;
            let q16_1 = _mm_loadu_si128(qs1.add(ib * 16) as *const __m128i);
            let w1 = _mm256_shuffle_epi8(
                lut256,
                _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(q16_1, 4), mask_0f),
                    _mm_and_si128(q16_1, mask_0f),
                ),
            );
            let p1 = _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x_vec, w1));
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(p1, _mm256_set1_epi16(dl1)));
        }
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sumi0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
    }
    (hsum_ps_avx2(acc0), hsum_ps_avx2(acc1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q8_0_q8_0_avx2(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let w_base = w_bytes.as_ptr();
    let nb = x_blocks.len();
    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b = w_base.add(blk_idx * 34);
        if blk_idx + 4 < nb {
            _mm_prefetch(b.add(4 * 34) as *const i8, _MM_HINT_T0);
        }
        let d = f16_to_f32_hw(u16::from_le_bytes([*b, *b.add(1)])) * x_blk.d;
        let w_vec = _mm256_loadu_si256(b.add(2) as *const __m256i);
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);
        let prod_16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w_vec), _mm256_sign_epi8(x_vec, w_vec));
        let dot32 = _mm256_madd_epi16(prod_16, ones_16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dot32), acc);
    }
    hsum_ps_avx2(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q8_0_q8_0_2row_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    x_blocks: &[BlockQ8_0],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let w0_base = w0_bytes.as_ptr();
    let w1_base = w1_bytes.as_ptr();
    let nb = x_blocks.len();
    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b0 = w0_base.add(blk_idx * 34);
        let b1 = w1_base.add(blk_idx * 34);
        if blk_idx + 4 < nb {
            _mm_prefetch(b0.add(4 * 34) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(4 * 34) as *const i8, _MM_HINT_T0);
        }
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);

        let d0 = f16_to_f32_hw(u16::from_le_bytes([*b0, *b0.add(1)])) * x_blk.d;
        let w0 = _mm256_loadu_si256(b0.add(2) as *const __m256i);
        let p0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x_vec, w0)),
            ones_16,
        );
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(p0), acc0);

        let d1 = f16_to_f32_hw(u16::from_le_bytes([*b1, *b1.add(1)])) * x_blk.d;
        let w1 = _mm256_loadu_si256(b1.add(2) as *const __m256i);
        let p1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x_vec, w1)),
            ones_16,
        );
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(p1), acc1);
    }
    (hsum_ps_avx2(acc0), hsum_ps_avx2(acc1))
}

/// 4-raders AVX2 + FMA + F16C `Q8_0`-kjerne (deler X-laster over 4 rader + 1 vcvtph2ps per 4 rader!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q8_0_q8_0_4row_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    w3_bytes: &[u8],
    x_blocks: &[BlockQ8_0],
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let p0 = w0_bytes.as_ptr();
    let p1 = w1_bytes.as_ptr();
    let p2 = w2_bytes.as_ptr();
    let p3 = w3_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        let off_b = blk_idx * 34;
        let b0 = p0.add(off_b);
        let b1 = p1.add(off_b);
        let b2 = p2.add(off_b);
        let b3 = p3.add(off_b);
        if (blk_idx & 1) == 0 && blk_idx + 4 < nb {
            _mm_prefetch(b0.add(4 * 34) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(4 * 34) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b2.add(4 * 34) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b3.add(4 * 34) as *const i8, _MM_HINT_T0);
        }
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);
        let h0 = u16::from_le_bytes([*b0, *b0.add(1)]) as u64;
        let h1 = u16::from_le_bytes([*b1, *b1.add(1)]) as u64;
        let h2 = u16::from_le_bytes([*b2, *b2.add(1)]) as u64;
        let h3 = u16::from_le_bytes([*b3, *b3.add(1)]) as u64;
        let d4 = _mm_mul_ps(
            _mm_cvtph_ps(_mm_cvtsi64_si128((h0 | (h1 << 16) | (h2 << 32) | (h3 << 48)) as i64)),
            _mm_set1_ps(x_blk.d),
        );

        let w0 = _mm256_loadu_si256(b0.add(2) as *const __m256i);
        let p0_v = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x_vec, w0)),
            ones_16,
        );
        acc0 = _mm256_fmadd_ps(_mm256_broadcastss_ps(d4), _mm256_cvtepi32_ps(p0_v), acc0);

        let w1 = _mm256_loadu_si256(b1.add(2) as *const __m256i);
        let p1_v = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x_vec, w1)),
            ones_16,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_broadcastss_ps(_mm_shuffle_ps(d4, d4, 0x55)),
            _mm256_cvtepi32_ps(p1_v),
            acc1,
        );

        let w2 = _mm256_loadu_si256(b2.add(2) as *const __m256i);
        let p2_v = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(w2), _mm256_sign_epi8(x_vec, w2)),
            ones_16,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_broadcastss_ps(_mm_shuffle_ps(d4, d4, 0xAA)),
            _mm256_cvtepi32_ps(p2_v),
            acc2,
        );

        let w3 = _mm256_loadu_si256(b3.add(2) as *const __m256i);
        let p3_v = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(w3), _mm256_sign_epi8(x_vec, w3)),
            ones_16,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_broadcastss_ps(_mm_shuffle_ps(d4, d4, 0xFF)),
            _mm256_cvtepi32_ps(p3_v),
            acc3,
        );
    }
    (
        hsum_ps_avx2(acc0),
        hsum_ps_avx2(acc1),
        hsum_ps_avx2(acc2),
        hsum_ps_avx2(acc3),
    )
}

/// Lynrask AVX2 + FMA + F16C `Q4_0`-kjerne (bruker `bsum`-identiteten `(u-8)*x = u*x - 8*bsum`
/// uten `abs`/`sign`/`sub` og uten indre `hsum` – kritisk for Google Gemma 4 QAT Q4_0!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q4_0_q8_0_avx2(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let mut sum_off = 0.0f32;
    let w_base = w_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b = w_base.add(blk_idx * 18);
        if blk_idx + 4 < nb {
            _mm_prefetch(b.add(4 * 18) as *const i8, _MM_HINT_T0);
        }
        let d = f16_to_f32_hw(u16::from_le_bytes([*b, *b.add(1)])) * x_blk.d;
        let q16 = _mm_loadu_si128(b.add(2) as *const __m128i);
        let w_u = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(q16, 4), mask_0f),
            _mm_and_si128(q16, mask_0f),
        );
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);
        let dot32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u, x_vec), ones_16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dot32), acc);
        sum_off += d * (x_blk.bsum as f32);
    }
    hsum_ps_avx2(acc) - 8.0f32 * sum_off
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q4_0_q8_0_2row_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    x_blocks: &[BlockQ8_0],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut off0 = 0.0f32;
    let mut off1 = 0.0f32;
    let w0_base = w0_bytes.as_ptr();
    let w1_base = w1_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b0 = w0_base.add(blk_idx * 18);
        let b1 = w1_base.add(blk_idx * 18);
        if blk_idx + 4 < nb {
            _mm_prefetch(b0.add(4 * 18) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(4 * 18) as *const i8, _MM_HINT_T0);
        }
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);
        let bs = x_blk.bsum as f32;

        let d0 = f16_to_f32_hw(u16::from_le_bytes([*b0, *b0.add(1)])) * x_blk.d;
        let q0 = _mm_loadu_si128(b0.add(2) as *const __m128i);
        let w0 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(q0, 4), mask_0f),
            _mm_and_si128(q0, mask_0f),
        );
        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x_vec), ones_16);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(p0), acc0);
        off0 += d0 * bs;

        let d1 = f16_to_f32_hw(u16::from_le_bytes([*b1, *b1.add(1)])) * x_blk.d;
        let q1 = _mm_loadu_si128(b1.add(2) as *const __m128i);
        let w1 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(q1, 4), mask_0f),
            _mm_and_si128(q1, mask_0f),
        );
        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x_vec), ones_16);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(p1), acc1);
        off1 += d1 * bs;
    }
    (
        hsum_ps_avx2(acc0) - 8.0f32 * off0,
        hsum_ps_avx2(acc1) - 8.0f32 * off1,
    )
}

/// 4-raders vektorisert AVX2 + FMA + F16C `Q4_0`-kjerne:
/// - 1 enkelt `vcvtph2ps` konverterer alle 4 f16-skalaer samtidig (4x færre F16C-ops!)
/// - Ingen indre `x_blk.d == 0.0` gren, kun 1 prefetch per 4 blokker (72B = 1 cache-linje!)
/// - Vektorisert offset-akkumulering (`off4 = fmadd(d4, bs, off4)`)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q4_0_q8_0_4row_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    w3_bytes: &[u8],
    x_blocks: &[BlockQ8_0],
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut off4 = _mm_setzero_ps();
    let p0_base = w0_bytes.as_ptr();
    let p1_base = w1_bytes.as_ptr();
    let p2_base = w2_bytes.as_ptr();
    let p3_base = w3_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        let off_b = blk_idx * 18;
        let b0 = p0_base.add(off_b);
        let b1 = p1_base.add(off_b);
        let b2 = p2_base.add(off_b);
        let b3 = p3_base.add(off_b);
        if (blk_idx & 3) == 0 && blk_idx + 8 < nb {
            _mm_prefetch(b0.add(8 * 18) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(8 * 18) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b2.add(8 * 18) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b3.add(8 * 18) as *const i8, _MM_HINT_T0);
        }
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);
        let h0 = u16::from_le_bytes([*b0, *b0.add(1)]) as u64;
        let h1 = u16::from_le_bytes([*b1, *b1.add(1)]) as u64;
        let h2 = u16::from_le_bytes([*b2, *b2.add(1)]) as u64;
        let h3 = u16::from_le_bytes([*b3, *b3.add(1)]) as u64;
        let d4 = _mm_mul_ps(
            _mm_cvtph_ps(_mm_cvtsi64_si128((h0 | (h1 << 16) | (h2 << 32) | (h3 << 48)) as i64)),
            _mm_set1_ps(x_blk.d),
        );
        off4 = _mm_fmadd_ps(d4, _mm_set1_ps(x_blk.bsum as f32), off4);

        let q0 = _mm_loadu_si128(b0.add(2) as *const __m128i);
        let w0 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(q0, 4), mask_0f),
            _mm_and_si128(q0, mask_0f),
        );
        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x_vec), ones_16);
        acc0 = _mm256_fmadd_ps(_mm256_broadcastss_ps(d4), _mm256_cvtepi32_ps(p0), acc0);

        let q1 = _mm_loadu_si128(b1.add(2) as *const __m128i);
        let w1 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(q1, 4), mask_0f),
            _mm_and_si128(q1, mask_0f),
        );
        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x_vec), ones_16);
        acc1 = _mm256_fmadd_ps(
            _mm256_broadcastss_ps(_mm_shuffle_ps(d4, d4, 0x55)),
            _mm256_cvtepi32_ps(p1),
            acc1,
        );

        let q2 = _mm_loadu_si128(b2.add(2) as *const __m128i);
        let w2 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(q2, 4), mask_0f),
            _mm_and_si128(q2, mask_0f),
        );
        let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(w2, x_vec), ones_16);
        acc2 = _mm256_fmadd_ps(
            _mm256_broadcastss_ps(_mm_shuffle_ps(d4, d4, 0xAA)),
            _mm256_cvtepi32_ps(p2),
            acc2,
        );

        let q3 = _mm_loadu_si128(b3.add(2) as *const __m128i);
        let w3 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(q3, 4), mask_0f),
            _mm_and_si128(q3, mask_0f),
        );
        let p3 = _mm256_madd_epi16(_mm256_maddubs_epi16(w3, x_vec), ones_16);
        acc3 = _mm256_fmadd_ps(
            _mm256_broadcastss_ps(_mm_shuffle_ps(d4, d4, 0xFF)),
            _mm256_cvtepi32_ps(p3),
            acc3,
        );
    }
    let mut offs = [0.0f32; 4];
    _mm_storeu_ps(offs.as_mut_ptr(), off4);
    (
        hsum_ps_avx2(acc0) - 8.0f32 * offs[0],
        hsum_ps_avx2(acc1) - 8.0f32 * offs[1],
        hsum_ps_avx2(acc2) - 8.0f32 * offs[2],
        hsum_ps_avx2(acc3) - 8.0f32 * offs[3],
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q4k_q8k_4row_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    w3_bytes: &[u8],
    x_blocks: &[BlockQ8K],
) -> (f32, f32, f32, f32) {
    let (r0, r1) = vec_dot_q4k_q8k_2row_avx2(w0_bytes, w1_bytes, x_blocks);
    let (r2, r3) = vec_dot_q4k_q8k_2row_avx2(w2_bytes, w3_bytes, x_blocks);
    (r0, r1, r2, r3)
}

/// AVX2 + FMA + F16C prikkprodukt for `Q4_1` (20 bytes per 32 vekter, 0 indre `hsum`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q4_1_q8_0_avx2(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let mut sum_m = 0.0f32;
    let w_base = w_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b = w_base.add(blk_idx * 20);
        if blk_idx + 4 < nb {
            _mm_prefetch(b.add(4 * 20) as *const i8, _MM_HINT_T0);
        }
        let d = f16_to_f32_hw(u16::from_le_bytes([*b, *b.add(1)])) * x_blk.d;
        let m = f16_to_f32_hw(u16::from_le_bytes([*b.add(2), *b.add(3)]));
        let q16 = _mm_loadu_si128(b.add(4) as *const __m128i);
        let w_u = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(q16, 4), mask_0f),
            _mm_and_si128(q16, mask_0f),
        );
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);
        let dot32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u, x_vec), ones_16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dot32), acc);
        sum_m += m * x_blk.s;
    }
    hsum_ps_avx2(acc) + sum_m
}

/// 100 % SIMD AVX2 + FMA + F16C prikkprodukt for `Q5_0` (ingen skalar løkke, ingen stack-array!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q5_0_q8_0_avx2(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let mask_0f = _mm_set1_epi8(0x0F);
    let mask_10 = _mm256_set1_epi8(0x10);
    let ones_16 = _mm256_set1_epi16(1);
    let shuf_mask = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_mask = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    let mut acc = _mm256_setzero_ps();
    let mut sum_off = 0.0f32;
    let w_base = w_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b = w_base.add(blk_idx * 22);
        if blk_idx + 4 < nb {
            _mm_prefetch(b.add(4 * 22) as *const i8, _MM_HINT_T0);
        }
        let d = f16_to_f32_hw(u16::from_le_bytes([*b, *b.add(1)])) * x_blk.d;
        let qh = u32::from_le_bytes([*b.add(2), *b.add(3), *b.add(4), *b.add(5)]);
        let q16 = _mm_loadu_si128(b.add(6) as *const __m128i);
        let q_nib = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(q16, 4), mask_0f),
            _mm_and_si128(q16, mask_0f),
        );
        let qh_b = _mm256_shuffle_epi8(_mm256_set1_epi32(qh as i32), shuf_mask);
        let qh_hi = _mm256_and_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(qh_b, bit_mask), bit_mask),
            mask_10,
        );
        let w_u = _mm256_or_si256(q_nib, qh_hi);
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);
        let dot32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u, x_vec), ones_16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dot32), acc);
        sum_off += d * (x_blk.bsum as f32);
    }
    hsum_ps_avx2(acc) - 16.0f32 * sum_off
}

/// 100 % SIMD AVX2 + FMA + F16C prikkprodukt for `Q5_1` (24 bytes per 32 vekter – Gemma 4 26B-A4B `UD-Q4_K_M`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q5_1_q8_0_avx2(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let mask_0f = _mm_set1_epi8(0x0F);
    let mask_10 = _mm256_set1_epi8(0x10);
    let ones_16 = _mm256_set1_epi16(1);
    let shuf_mask = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_mask = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    let mut acc = _mm256_setzero_ps();
    let mut sum_m = 0.0f32;
    let w_base = w_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b = w_base.add(blk_idx * 24);
        if blk_idx + 4 < nb {
            _mm_prefetch(b.add(4 * 24) as *const i8, _MM_HINT_T0);
        }
        let d = f16_to_f32_hw(u16::from_le_bytes([*b, *b.add(1)])) * x_blk.d;
        let m = f16_to_f32_hw(u16::from_le_bytes([*b.add(2), *b.add(3)]));
        let qh = u32::from_le_bytes([*b.add(4), *b.add(5), *b.add(6), *b.add(7)]);
        let q16 = _mm_loadu_si128(b.add(8) as *const __m128i);
        let q_nib = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(q16, 4), mask_0f),
            _mm_and_si128(q16, mask_0f),
        );
        let qh_b = _mm256_shuffle_epi8(_mm256_set1_epi32(qh as i32), shuf_mask);
        let qh_hi = _mm256_and_si256(
            _mm256_cmpeq_epi8(_mm256_and_si256(qh_b, bit_mask), bit_mask),
            mask_10,
        );
        let w_u = _mm256_or_si256(q_nib, qh_hi);
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);
        let dot32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u, x_vec), ones_16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dot32), acc);
        sum_m += m * x_blk.s;
    }
    hsum_ps_avx2(acc) + sum_m
}

/// 2-raders 100 % SIMD AVX2 + FMA + F16C `Q5_1`-kjerne (Gemma 4 26B-A4B `UD-Q4_K_M` CPU-eksperter!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q5_1_q8_0_2row_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    x_blocks: &[BlockQ8_0],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let mask_0f = _mm_set1_epi8(0x0F);
    let mask_10 = _mm256_set1_epi8(0x10);
    let ones_16 = _mm256_set1_epi16(1);
    let shuf_mask = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_mask = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut sum_m0 = 0.0f32;
    let mut sum_m1 = 0.0f32;
    let w0_base = w0_bytes.as_ptr();
    let w1_base = w1_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b0 = w0_base.add(blk_idx * 24);
        let b1 = w1_base.add(blk_idx * 24);
        if blk_idx + 4 < nb {
            _mm_prefetch(b0.add(4 * 24) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(4 * 24) as *const i8, _MM_HINT_T0);
        }
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);

        let d0 = f16_to_f32_hw(u16::from_le_bytes([*b0, *b0.add(1)])) * x_blk.d;
        let m0 = f16_to_f32_hw(u16::from_le_bytes([*b0.add(2), *b0.add(3)]));
        let qh0 = u32::from_le_bytes([*b0.add(4), *b0.add(5), *b0.add(6), *b0.add(7)]);
        let q16_0 = _mm_loadu_si128(b0.add(8) as *const __m128i);
        let qn0 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(q16_0, 4), mask_0f),
            _mm_and_si128(q16_0, mask_0f),
        );
        let qhb0 = _mm256_shuffle_epi8(_mm256_set1_epi32(qh0 as i32), shuf_mask);
        let w0 = _mm256_or_si256(
            qn0,
            _mm256_and_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(qhb0, bit_mask), bit_mask),
                mask_10,
            ),
        );
        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x_vec), ones_16);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(p0), acc0);
        sum_m0 += m0 * x_blk.s;

        let d1 = f16_to_f32_hw(u16::from_le_bytes([*b1, *b1.add(1)])) * x_blk.d;
        let m1 = f16_to_f32_hw(u16::from_le_bytes([*b1.add(2), *b1.add(3)]));
        let qh1 = u32::from_le_bytes([*b1.add(4), *b1.add(5), *b1.add(6), *b1.add(7)]);
        let q16_1 = _mm_loadu_si128(b1.add(8) as *const __m128i);
        let qn1 = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(q16_1, 4), mask_0f),
            _mm_and_si128(q16_1, mask_0f),
        );
        let qhb1 = _mm256_shuffle_epi8(_mm256_set1_epi32(qh1 as i32), shuf_mask);
        let w1 = _mm256_or_si256(
            qn1,
            _mm256_and_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(qhb1, bit_mask), bit_mask),
                mask_10,
            ),
        );
        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x_vec), ones_16);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(p1), acc1);
        sum_m1 += m1 * x_blk.s;
    }
    (hsum_ps_avx2(acc0) + sum_m0, hsum_ps_avx2(acc1) + sum_m1)
}

/// 4-raders vektorisert AVX2 + FMA + F16C `Q5_1`-kjerne (Gemma 4 26B-A4B `UD-Q4_K_M` CPU-eksperter!).
/// Konverterer (d0, m0, d1, m1) i ÉN `vcvtph2ps`-instruksjon (4x færre F16C-ops!) og deler `x_vec` over 4 rader!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_q5_1_q8_0_4row_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    w3_bytes: &[u8],
    x_blocks: &[BlockQ8_0],
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;
    let mask_0f = _mm_set1_epi8(0x0F);
    let mask_10 = _mm256_set1_epi8(0x10);
    let ones_16 = _mm256_set1_epi16(1);
    let shuf_mask = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_mask = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut sum_m01 = _mm_setzero_ps();
    let mut sum_m23 = _mm_setzero_ps();
    let p0 = w0_bytes.as_ptr();
    let p1 = w1_bytes.as_ptr();
    let p2 = w2_bytes.as_ptr();
    let p3 = w3_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        let off_b = blk_idx * 24;
        let b0 = p0.add(off_b);
        let b1 = p1.add(off_b);
        let b2 = p2.add(off_b);
        let b3 = p3.add(off_b);
        if (blk_idx & 3) == 0 && blk_idx + 8 < nb {
            _mm_prefetch(b0.add(8 * 24) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(8 * 24) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b2.add(8 * 24) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b3.add(8 * 24) as *const i8, _MM_HINT_T0);
        }
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);
        let x_dm = _mm_set_ps(x_blk.s, x_blk.d, x_blk.s, x_blk.d);

        let dm0_u32 = u32::from_le_bytes([*b0, *b0.add(1), *b0.add(2), *b0.add(3)]) as u64;
        let dm1_u32 = u32::from_le_bytes([*b1, *b1.add(1), *b1.add(2), *b1.add(3)]) as u64;
        let dm01 = _mm_mul_ps(
            _mm_cvtph_ps(_mm_cvtsi64_si128((dm0_u32 | (dm1_u32 << 32)) as i64)),
            x_dm,
        );
        sum_m01 = _mm_add_ps(sum_m01, dm01);

        let dm2_u32 = u32::from_le_bytes([*b2, *b2.add(1), *b2.add(2), *b2.add(3)]) as u64;
        let dm3_u32 = u32::from_le_bytes([*b3, *b3.add(1), *b3.add(2), *b3.add(3)]) as u64;
        let dm23 = _mm_mul_ps(
            _mm_cvtph_ps(_mm_cvtsi64_si128((dm2_u32 | (dm3_u32 << 32)) as i64)),
            x_dm,
        );
        sum_m23 = _mm_add_ps(sum_m23, dm23);

        macro_rules! step_q51 {
            ($b:expr, $d_bcast:expr, $acc:expr) => {{
                let qh = u32::from_le_bytes([*$b.add(4), *$b.add(5), *$b.add(6), *$b.add(7)]);
                let q16 = _mm_loadu_si128($b.add(8) as *const __m128i);
                let qn = _mm256_set_m128i(
                    _mm_and_si128(_mm_srli_epi16(q16, 4), mask_0f),
                    _mm_and_si128(q16, mask_0f),
                );
                let qhb = _mm256_shuffle_epi8(_mm256_set1_epi32(qh as i32), shuf_mask);
                let w = _mm256_or_si256(
                    qn,
                    _mm256_and_si256(
                        _mm256_cmpeq_epi8(_mm256_and_si256(qhb, bit_mask), bit_mask),
                        mask_10,
                    ),
                );
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(w, x_vec), ones_16);
                $acc = _mm256_fmadd_ps($d_bcast, _mm256_cvtepi32_ps(p), $acc);
            }};
        }

        step_q51!(b0, _mm256_broadcastss_ps(dm01), acc0);
        step_q51!(b1, _mm256_broadcastss_ps(_mm_shuffle_ps(dm01, dm01, 0xAA)), acc1);
        step_q51!(b2, _mm256_broadcastss_ps(dm23), acc2);
        step_q51!(b3, _mm256_broadcastss_ps(_mm_shuffle_ps(dm23, dm23, 0xAA)), acc3);
    }
    let mut m01 = [0.0f32; 4];
    let mut m23 = [0.0f32; 4];
    _mm_storeu_ps(m01.as_mut_ptr(), sum_m01);
    _mm_storeu_ps(m23.as_mut_ptr(), sum_m23);
    (
        hsum_ps_avx2(acc0) + m01[1],
        hsum_ps_avx2(acc1) + m01[3],
        hsum_ps_avx2(acc2) + m23[1],
        hsum_ps_avx2(acc3) + m23[3],
    )
}

/// AVX2 + FMA + F16C prikkprodukt for `IQ4_NL` (0 indre `hsum`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_iq4nl_q8_0_avx2(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let w_base = w_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b = w_base.add(blk_idx * 18);
        if blk_idx + 4 < nb {
            _mm_prefetch(b.add(4 * 18) as *const i8, _MM_HINT_T0);
        }
        let d = f16_to_f32_hw(u16::from_le_bytes([*b, *b.add(1)])) * x_blk.d;
        let q16 = _mm_loadu_si128(b.add(2) as *const __m128i);
        let w_vec = _mm256_shuffle_epi8(
            lut256,
            _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(q16, 4), mask_0f),
                _mm_and_si128(q16, mask_0f),
            ),
        );
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);
        let dot32 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(w_vec), _mm256_sign_epi8(x_vec, w_vec)),
            ones_16,
        );
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dot32), acc);
    }
    hsum_ps_avx2(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_iq4nl_q8_0_2row_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    x_blocks: &[BlockQ8_0],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let w0_base = w0_bytes.as_ptr();
    let w1_base = w1_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        if x_blk.d == 0.0 {
            continue;
        }
        let b0 = w0_base.add(blk_idx * 18);
        let b1 = w1_base.add(blk_idx * 18);
        if blk_idx + 4 < nb {
            _mm_prefetch(b0.add(4 * 18) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(4 * 18) as *const i8, _MM_HINT_T0);
        }
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);

        let d0 = f16_to_f32_hw(u16::from_le_bytes([*b0, *b0.add(1)])) * x_blk.d;
        let q0 = _mm_loadu_si128(b0.add(2) as *const __m128i);
        let w0 = _mm256_shuffle_epi8(
            lut256,
            _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(q0, 4), mask_0f),
                _mm_and_si128(q0, mask_0f),
            ),
        );
        let p0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(x_vec, w0)),
            ones_16,
        );
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(p0), acc0);

        let d1 = f16_to_f32_hw(u16::from_le_bytes([*b1, *b1.add(1)])) * x_blk.d;
        let q1 = _mm_loadu_si128(b1.add(2) as *const __m128i);
        let w1 = _mm256_shuffle_epi8(
            lut256,
            _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(q1, 4), mask_0f),
                _mm_and_si128(q1, mask_0f),
            ),
        );
        let p1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(x_vec, w1)),
            ones_16,
        );
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(p1), acc1);
    }
    (hsum_ps_avx2(acc0), hsum_ps_avx2(acc1))
}

/// AVX2 + FMA prikkprodukt for `MXFP4` (17 bytes per 32 vekter – Gemma 4 MXFP4_MOE).
/// Bruker +12-forskjøvet unsigned LUT (`KVALUES_MXFP4_U8`, maks 24 -> 0 overflow i `pmaddubsw`)
/// og eliminerer `vpabsb` + `vpsignb` helt!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_mxfp4_q8_0_avx2(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    use std::arch::x86_64::*;
    let lut128 = _mm_loadu_si128(KVALUES_MXFP4_U8.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let mut sum_off = 0.0f32;
    let w_base = w_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        let b = w_base.add(blk_idx * 17);
        if (blk_idx & 3) == 0 && blk_idx + 8 < nb {
            _mm_prefetch(b.add(8 * 17) as *const i8, _MM_HINT_T0);
        }
        let d = e8m0_to_fp32_half(*b) * x_blk.d;
        let q16 = _mm_loadu_si128(b.add(1) as *const __m128i);
        let w_u = _mm256_shuffle_epi8(
            lut256,
            _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(q16, 4), mask_0f),
                _mm_and_si128(q16, mask_0f),
            ),
        );
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);
        let dot32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_u, x_vec), ones_16);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dot32), acc);
        sum_off += d * (x_blk.bsum as f32);
    }
    hsum_ps_avx2(acc) - 12.0f32 * sum_off
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_mxfp4_q8_0_2row_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    x_blocks: &[BlockQ8_0],
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let lut128 = _mm_loadu_si128(KVALUES_MXFP4_U8.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut off0 = 0.0f32;
    let mut off1 = 0.0f32;
    let w0_base = w0_bytes.as_ptr();
    let w1_base = w1_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        let b0 = w0_base.add(blk_idx * 17);
        let b1 = w1_base.add(blk_idx * 17);
        if (blk_idx & 3) == 0 && blk_idx + 8 < nb {
            _mm_prefetch(b0.add(8 * 17) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(8 * 17) as *const i8, _MM_HINT_T0);
        }
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);
        let bs = x_blk.bsum as f32;

        let d0 = e8m0_to_fp32_half(*b0) * x_blk.d;
        let q0 = _mm_loadu_si128(b0.add(1) as *const __m128i);
        let w0 = _mm256_shuffle_epi8(
            lut256,
            _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(q0, 4), mask_0f),
                _mm_and_si128(q0, mask_0f),
            ),
        );
        let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x_vec), ones_16);
        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(p0), acc0);
        off0 += d0 * bs;

        let d1 = e8m0_to_fp32_half(*b1) * x_blk.d;
        let q1 = _mm_loadu_si128(b1.add(1) as *const __m128i);
        let w1 = _mm256_shuffle_epi8(
            lut256,
            _mm256_set_m128i(
                _mm_and_si128(_mm_srli_epi16(q1, 4), mask_0f),
                _mm_and_si128(q1, mask_0f),
            ),
        );
        let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x_vec), ones_16);
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(p1), acc1);
        off1 += d1 * bs;
    }
    (
        hsum_ps_avx2(acc0) - 12.0f32 * off0,
        hsum_ps_avx2(acc1) - 12.0f32 * off1,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_mxfp4_q8_0_4row_avx2(
    w0_bytes: &[u8],
    w1_bytes: &[u8],
    w2_bytes: &[u8],
    w3_bytes: &[u8],
    x_blocks: &[BlockQ8_0],
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;
    let lut128 = _mm_loadu_si128(KVALUES_MXFP4_U8.as_ptr() as *const __m128i);
    let lut256 = _mm256_broadcastsi128_si256(lut128);
    let mask_0f = _mm_set1_epi8(0x0F);
    let ones_16 = _mm256_set1_epi16(1);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut off4 = _mm_setzero_ps();
    let p0 = w0_bytes.as_ptr();
    let p1 = w1_bytes.as_ptr();
    let p2 = w2_bytes.as_ptr();
    let p3 = w3_bytes.as_ptr();
    let nb = x_blocks.len();

    for blk_idx in 0..nb {
        let x_blk = x_blocks.get_unchecked(blk_idx);
        let off_b = blk_idx * 17;
        let b0 = p0.add(off_b);
        let b1 = p1.add(off_b);
        let b2 = p2.add(off_b);
        let b3 = p3.add(off_b);
        if (blk_idx & 3) == 0 && blk_idx + 8 < nb {
            _mm_prefetch(b0.add(8 * 17) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b1.add(8 * 17) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b2.add(8 * 17) as *const i8, _MM_HINT_T0);
            _mm_prefetch(b3.add(8 * 17) as *const i8, _MM_HINT_T0);
        }
        let x_vec = _mm256_loadu_si256(x_blk.qs.as_ptr() as *const __m256i);
        let d4 = _mm_mul_ps(
            _mm_set_ps(
                e8m0_to_fp32_half(*b3),
                e8m0_to_fp32_half(*b2),
                e8m0_to_fp32_half(*b1),
                e8m0_to_fp32_half(*b0),
            ),
            _mm_set1_ps(x_blk.d),
        );
        off4 = _mm_fmadd_ps(d4, _mm_set1_ps(x_blk.bsum as f32), off4);

        macro_rules! step_mx {
            ($b:expr, $d_bc:expr, $acc:expr) => {{
                let q = _mm_loadu_si128($b.add(1) as *const __m128i);
                let w = _mm256_shuffle_epi8(
                    lut256,
                    _mm256_set_m128i(
                        _mm_and_si128(_mm_srli_epi16(q, 4), mask_0f),
                        _mm_and_si128(q, mask_0f),
                    ),
                );
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(w, x_vec), ones_16);
                $acc = _mm256_fmadd_ps($d_bc, _mm256_cvtepi32_ps(p), $acc);
            }};
        }
        step_mx!(b0, _mm256_broadcastss_ps(d4), acc0);
        step_mx!(b1, _mm256_broadcastss_ps(_mm_shuffle_ps(d4, d4, 0x55)), acc1);
        step_mx!(b2, _mm256_broadcastss_ps(_mm_shuffle_ps(d4, d4, 0xAA)), acc2);
        step_mx!(b3, _mm256_broadcastss_ps(_mm_shuffle_ps(d4, d4, 0xFF)), acc3);
    }
    let mut offs = [0.0f32; 4];
    _mm_storeu_ps(offs.as_mut_ptr(), off4);
    (
        hsum_ps_avx2(acc0) - 12.0f32 * offs[0],
        hsum_ps_avx2(acc1) - 12.0f32 * offs[1],
        hsum_ps_avx2(acc2) - 12.0f32 * offs[2],
        hsum_ps_avx2(acc3) - 12.0f32 * offs[3],
    )
}

/// Direkte zero-copy AVX2 + FMA + F16C prikkprodukt for `F16` (ingen midlertidig dequant-buffer!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn vec_dot_f16_f32_avx2(w_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let w_ptr = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(i * 2) as *const __m128i));
        let x0 = _mm256_loadu_ps(x_ptr.add(i));
        acc0 = _mm256_fmadd_ps(w0, x0, acc0);

        let w1 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add((i + 8) * 2) as *const __m128i));
        let x1 = _mm256_loadu_ps(x_ptr.add(i + 8));
        acc1 = _mm256_fmadd_ps(w1, x1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(i * 2) as *const __m128i));
        let x0 = _mm256_loadu_ps(x_ptr.add(i));
        acc0 = _mm256_fmadd_ps(w0, x0, acc0);
        i += 8;
    }
    let mut sum = hsum_ps_avx2(acc0);
    while i < n {
        let h = u16::from_le_bytes([*w_ptr.add(i * 2), *w_ptr.add(i * 2 + 1)]);
        sum += f16_to_f32_hw(h) * (*x_ptr.add(i));
        i += 1;
    }
    sum
}

/// Direkte zero-copy AVX2 + FMA prikkprodukt for `BF16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_bf16_f32_avx2(w_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let w_ptr = w_bytes.as_ptr();
    let x_ptr = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(w_ptr.add(i * 2) as *const __m128i)),
            16,
        ));
        let x0 = _mm256_loadu_ps(x_ptr.add(i));
        acc0 = _mm256_fmadd_ps(w0, x0, acc0);

        let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(w_ptr.add((i + 8) * 2) as *const __m128i)),
            16,
        ));
        let x1 = _mm256_loadu_ps(x_ptr.add(i + 8));
        acc1 = _mm256_fmadd_ps(w1, x1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(w_ptr.add(i * 2) as *const __m128i)),
            16,
        ));
        let x0 = _mm256_loadu_ps(x_ptr.add(i));
        acc0 = _mm256_fmadd_ps(w0, x0, acc0);
        i += 8;
    }
    let mut sum = hsum_ps_avx2(acc0);
    while i < n {
        let b = u16::from_le_bytes([*w_ptr.add(i * 2), *w_ptr.add(i * 2 + 1)]);
        sum += bf16_to_f32(b) * (*x_ptr.add(i));
        i += 1;
    }
    sum
}

/// Direkte zero-copy AVX2 + FMA prikkprodukt for ujusterte `F32`-bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_f32_bytes_avx2(w_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let w_ptr = w_bytes.as_ptr() as *const f32;
    let x_ptr = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(w_ptr.add(i)),
            _mm256_loadu_ps(x_ptr.add(i)),
            acc0,
        );
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(w_ptr.add(i + 8)),
            _mm256_loadu_ps(x_ptr.add(i + 8)),
            acc1,
        );
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(w_ptr.add(i)),
            _mm256_loadu_ps(x_ptr.add(i)),
            acc0,
        );
        i += 8;
    }
    let mut sum = hsum_ps_avx2(acc0);
    while i < n {
        let f = f32::from_le_bytes([
            *w_bytes.get_unchecked(i * 4),
            *w_bytes.get_unchecked(i * 4 + 1),
            *w_bytes.get_unchecked(i * 4 + 2),
            *w_bytes.get_unchecked(i * 4 + 3),
        ]);
        sum += f * (*x_ptr.add(i));
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn vec_dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    while i + 16 <= n {
        let va0 = _mm256_loadu_ps(a_ptr.add(i));
        let vb0 = _mm256_loadu_ps(b_ptr.add(i));
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);

        let va1 = _mm256_loadu_ps(a_ptr.add(i + 8));
        let vb1 = _mm256_loadu_ps(b_ptr.add(i + 8));
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a_ptr.add(i));
        let vb = _mm256_loadu_ps(b_ptr.add(i));
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
        i += 8;
    }
    let mut sum = hsum_ps_avx2(acc0);
    while i < n {
        sum += (*a_ptr.add(i)) * (*b_ptr.add(i));
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn vec_axpy_f32_avx2(dst: &mut [f32], scale: f32, src: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let s_vec = _mm256_set1_ps(scale);
    let mut i = 0;
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    while i + 16 <= n {
        let vd0 = _mm256_loadu_ps(d_ptr.add(i));
        let vs0 = _mm256_loadu_ps(s_ptr.add(i));
        let vd1 = _mm256_loadu_ps(d_ptr.add(i + 8));
        let vs1 = _mm256_loadu_ps(s_ptr.add(i + 8));
        _mm256_storeu_ps(d_ptr.add(i), _mm256_fmadd_ps(s_vec, vs0, vd0));
        _mm256_storeu_ps(d_ptr.add(i + 8), _mm256_fmadd_ps(s_vec, vs1, vd1));
        i += 16;
    }
    while i + 8 <= n {
        let vd = _mm256_loadu_ps(d_ptr.add(i));
        let vs = _mm256_loadu_ps(s_ptr.add(i));
        _mm256_storeu_ps(d_ptr.add(i), _mm256_fmadd_ps(s_vec, vs, vd));
        i += 8;
    }
    while i < n {
        *d_ptr.add(i) += scale * (*s_ptr.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn vec_add_f32_avx2(dst: &mut [f32], src: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let mut i = 0;
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    while i + 16 <= n {
        let vd0 = _mm256_loadu_ps(d_ptr.add(i));
        let vs0 = _mm256_loadu_ps(s_ptr.add(i));
        let vd1 = _mm256_loadu_ps(d_ptr.add(i + 8));
        let vs1 = _mm256_loadu_ps(s_ptr.add(i + 8));
        _mm256_storeu_ps(d_ptr.add(i), _mm256_add_ps(vd0, vs0));
        _mm256_storeu_ps(d_ptr.add(i + 8), _mm256_add_ps(vd1, vs1));
        i += 16;
    }
    while i + 8 <= n {
        let vd = _mm256_loadu_ps(d_ptr.add(i));
        let vs = _mm256_loadu_ps(s_ptr.add(i));
        _mm256_storeu_ps(d_ptr.add(i), _mm256_add_ps(vd, vs));
        i += 8;
    }
    while i < n {
        *d_ptr.add(i) += *s_ptr.add(i);
        i += 1;
    }
}

/// Konverterer `f32`-slice til FP16 (`u16`) med F16C `_mm256_cvtps_ph` (8 elementer per syklus!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
pub(crate) unsafe fn f32_to_f16_slice_avx2(src: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::*;
    let n = src.len().min(dst.len());
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let h0 = _mm256_cvtps_ph(_mm256_loadu_ps(sp.add(i)), _MM_FROUND_TO_NEAREST_INT);
        let h1 = _mm256_cvtps_ph(_mm256_loadu_ps(sp.add(i + 8)), _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(dp.add(i) as *mut __m128i, h0);
        _mm_storeu_si128(dp.add(i + 8) as *mut __m128i, h1);
        i += 16;
    }
    while i + 8 <= n {
        let h0 = _mm256_cvtps_ph(_mm256_loadu_ps(sp.add(i)), _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(dp.add(i) as *mut __m128i, h0);
        i += 8;
    }
    while i < n {
        let h = _mm_cvtps_ph(_mm_set_ss(*sp.add(i)), _MM_FROUND_TO_NEAREST_INT);
        *dp.add(i) = _mm_cvtsi128_si32(h) as u16;
        i += 1;
    }
}

/// FP16 KV-cache prikkprodukt `dot(q_f32, k_f16)` med maskinvare F16C + AVX2 FMA (halvert RAM-båndbredde!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn vec_dot_f32_f16_avx2(q: &[f32], k_f16: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len().min(k_f16.len());
    let qp = q.as_ptr();
    let kp = k_f16.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let k0 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(i) as *const __m128i));
        let k1 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(i + 8) as *const __m128i));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), k0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i + 8)), k1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let k0 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(i) as *const __m128i));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), k0, acc0);
        i += 8;
    }
    let mut sum = hsum_ps_avx2(acc0);
    while i < n {
        sum += (*qp.add(i)) * f16_to_f32_hw(*kp.add(i));
        i += 1;
    }
    sum
}

/// GQA-gruppert 2-hoders FP16 prikkprodukt: leser `k_f16` ÉN gang for 2 Q-hoder samtidig (4x lavere KV-båndbredde!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn gqa_dot_f32_f16_x2_avx2(q0: &[f32], q1: &[f32], k_f16: &[u16]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let n = k_f16.len();
    let qp0 = q0.as_ptr();
    let qp1 = q1.as_ptr();
    let kp = k_f16.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let k0 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(i) as *const __m128i));
        let k1 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(i + 8) as *const __m128i));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp0.add(i)), k0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp1.add(i)), k0, a1);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp0.add(i + 8)), k1, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp1.add(i + 8)), k1, a1);
        i += 16;
    }
    while i + 8 <= n {
        let k0 = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(i) as *const __m128i));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp0.add(i)), k0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp1.add(i)), k0, a1);
        i += 8;
    }
    let mut s0 = hsum_ps_avx2(a0);
    let mut s1 = hsum_ps_avx2(a1);
    while i < n {
        let kv = f16_to_f32_hw(*kp.add(i));
        s0 += (*qp0.add(i)) * kv;
        s1 += (*qp1.add(i)) * kv;
        i += 1;
    }
    (s0, s1)
}

/// GQA-gruppert 4-hoders FP16 prikkprodukt: leser `k_f16` ÉN gang for 4 Q-hoder samtidig (8x lavere KV-båndbredde!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn gqa_dot_f32_f16_x4_avx2(
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    k_f16: &[u16],
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;
    let n = k_f16.len();
    let qp0 = q0.as_ptr();
    let qp1 = q1.as_ptr();
    let qp2 = q2.as_ptr();
    let qp3 = q3.as_ptr();
    let kp = k_f16.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let kv = _mm256_cvtph_ps(_mm_loadu_si128(kp.add(i) as *const __m128i));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp0.add(i)), kv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp1.add(i)), kv, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(qp2.add(i)), kv, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(qp3.add(i)), kv, a3);
        i += 8;
    }
    let mut s0 = hsum_ps_avx2(a0);
    let mut s1 = hsum_ps_avx2(a1);
    let mut s2 = hsum_ps_avx2(a2);
    let mut s3 = hsum_ps_avx2(a3);
    while i < n {
        let kv = f16_to_f32_hw(*kp.add(i));
        s0 += (*qp0.add(i)) * kv;
        s1 += (*qp1.add(i)) * kv;
        s2 += (*qp2.add(i)) * kv;
        s3 += (*qp3.add(i)) * kv;
        i += 1;
    }
    (s0, s1, s2, s3)
}

/// FP16 KV-cache `dst += scale * v_f16` med F16C + AVX2 FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn vec_axpy_f32_f16_avx2(dst: &mut [f32], scale: f32, v_f16: &[u16]) {
    use std::arch::x86_64::*;
    let n = dst.len().min(v_f16.len());
    let s_vec = _mm256_set1_ps(scale);
    let dp = dst.as_mut_ptr();
    let vp = v_f16.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let v0 = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(i) as *const __m128i));
        let v1 = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(i + 8) as *const __m128i));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(s_vec, v0, _mm256_loadu_ps(dp.add(i))));
        _mm256_storeu_ps(
            dp.add(i + 8),
            _mm256_fmadd_ps(s_vec, v1, _mm256_loadu_ps(dp.add(i + 8))),
        );
        i += 16;
    }
    while i + 8 <= n {
        let v0 = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(i) as *const __m128i));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(s_vec, v0, _mm256_loadu_ps(dp.add(i))));
        i += 8;
    }
    while i < n {
        *dp.add(i) += scale * f16_to_f32_hw(*vp.add(i));
        i += 1;
    }
}

/// GQA-gruppert 2-hoders FP16 AXPY: leser `v_f16` ÉN gang for 2 utgangshoder samtidig!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn gqa_axpy_f32_f16_x2_avx2(
    o0: &mut [f32],
    o1: &mut [f32],
    s0: f32,
    s1: f32,
    v_f16: &[u16],
) {
    use std::arch::x86_64::*;
    let n = v_f16.len();
    let sv0 = _mm256_set1_ps(s0);
    let sv1 = _mm256_set1_ps(s1);
    let d0 = o0.as_mut_ptr();
    let d1 = o1.as_mut_ptr();
    let vp = v_f16.as_ptr();
    let mut i = 0;
    while i + 8 <= n {
        let vv = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(i) as *const __m128i));
        _mm256_storeu_ps(d0.add(i), _mm256_fmadd_ps(sv0, vv, _mm256_loadu_ps(d0.add(i))));
        _mm256_storeu_ps(d1.add(i), _mm256_fmadd_ps(sv1, vv, _mm256_loadu_ps(d1.add(i))));
        i += 8;
    }
    while i < n {
        let vv = f16_to_f32_hw(*vp.add(i));
        *d0.add(i) += s0 * vv;
        *d1.add(i) += s1 * vv;
        i += 1;
    }
}

/// GQA-gruppert 4-hoders FP16 AXPY: leser `v_f16` ÉN gang for 4 utgangshoder samtidig!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn gqa_axpy_f32_f16_x4_avx2(
    o0: &mut [f32],
    o1: &mut [f32],
    o2: &mut [f32],
    o3: &mut [f32],
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    v_f16: &[u16],
) {
    use std::arch::x86_64::*;
    let n = v_f16.len();
    let sv0 = _mm256_set1_ps(s0);
    let sv1 = _mm256_set1_ps(s1);
    let sv2 = _mm256_set1_ps(s2);
    let sv3 = _mm256_set1_ps(s3);
    let d0 = o0.as_mut_ptr();
    let d1 = o1.as_mut_ptr();
    let d2 = o2.as_mut_ptr();
    let d3 = o3.as_mut_ptr();
    let vp = v_f16.as_ptr();
    let mut i = 0;
    while i + 8 <= n {
        let vv = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(i) as *const __m128i));
        _mm256_storeu_ps(d0.add(i), _mm256_fmadd_ps(sv0, vv, _mm256_loadu_ps(d0.add(i))));
        _mm256_storeu_ps(d1.add(i), _mm256_fmadd_ps(sv1, vv, _mm256_loadu_ps(d1.add(i))));
        _mm256_storeu_ps(d2.add(i), _mm256_fmadd_ps(sv2, vv, _mm256_loadu_ps(d2.add(i))));
        _mm256_storeu_ps(d3.add(i), _mm256_fmadd_ps(sv3, vv, _mm256_loadu_ps(d3.add(i))));
        i += 8;
    }
    while i < n {
        let vv = f16_to_f32_hw(*vp.add(i));
        *d0.add(i) += s0 * vv;
        *d1.add(i) += s1 * vv;
        *d2.add(i) += s2 * vv;
        *d3.add(i) += s3 * vv;
        i += 1;
    }
}

/// AVX2+FMA NEOX RoPE ved bruk av forhåndsberegnede `cos`/`sin`-tabeller (0 `powf` / 0 `sin_cos`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn apply_rope_neox_cached_avx2(row: &mut [f32], cos: &[f32], sin: &[f32]) {
    use std::arch::x86_64::*;
    let half = cos.len();
    let rp = row.as_mut_ptr();
    let cp = cos.as_ptr();
    let sp = sin.as_ptr();
    let mut j = 0;
    while j + 8 <= half {
        let x0 = _mm256_loadu_ps(rp.add(j));
        let x1 = _mm256_loadu_ps(rp.add(half + j));
        let c = _mm256_loadu_ps(cp.add(j));
        let s = _mm256_loadu_ps(sp.add(j));
        let r0 = _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s));
        let r1 = _mm256_fmadd_ps(x1, c, _mm256_mul_ps(x0, s));
        _mm256_storeu_ps(rp.add(j), r0);
        _mm256_storeu_ps(rp.add(half + j), r1);
        j += 8;
    }
    while j < half {
        let x0 = *rp.add(j);
        let x1 = *rp.add(half + j);
        let c = *cp.add(j);
        let s = *sp.add(j);
        *rp.add(j) = x0 * c - x1 * s;
        *rp.add(half + j) = x1 * c + x0 * s;
        j += 1;
    }
}

/// Parallell logit softcapping på CPU for Gemma 4 sin 262k ordliste (~10x raskere enn skalar løkke!).
pub(crate) fn softcap_parallel_inplace(logits: &mut [f32], cap: f32) {
    if cap <= 0.0 {
        return;
    }
    let inv_cap = 1.0f32 / cap;
    if logits.len() >= 16384 {
        logits.par_chunks_mut(4096).for_each(|ch| {
            for v in ch.iter_mut() {
                *v = cap * (*v * inv_cap).tanh();
            }
        });
    } else {
        for v in logits.iter_mut() {
            *v = cap * (*v * inv_cap).tanh();
        }
    }
}

/// Dekvantiserer rå bytes for ALLE 18 støttede GGML-datatyper til `f32`.
pub(crate) fn dequantize_slice(bytes: &[u8], dtype: GgmlDType, out: &mut [f32]) -> Result<()> {
    match dtype {
        GgmlDType::F32 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let b = &bytes[i * 4..i * 4 + 4];
                *dst = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        GgmlDType::F16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let b = &bytes[i * 2..i * 2 + 2];
                *dst = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            }
        }
        GgmlDType::BF16 => {
            for (i, dst) in out.iter_mut().enumerate() {
                let b = &bytes[i * 2..i * 2 + 2];
                *dst = bf16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            }
        }
        GgmlDType::Q4K => {
            let nb = out.len() / 256;
            for blk in 0..nb {
                let b = &bytes[blk * 144..(blk + 1) * 144];
                let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
                let (sc, m) = decode_q4k_scales(&b[4..16]);
                let qs = &b[16..144];
                let dst_blk = &mut out[blk * 256..(blk + 1) * 256];
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let d1 = d * (sc[is] as f32);
                    let m1 = dmin * (m[is] as f32);
                    let d2 = d * (sc[is + 1] as f32);
                    let m2 = dmin * (m[is + 1] as f32);
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    for l in 0..32 {
                        dst_blk[chunk * 64 + l] = d1 * ((q[l] & 0x0F) as f32) - m1;
                        dst_blk[chunk * 64 + 32 + l] = d2 * ((q[l] >> 4) as f32) - m2;
                    }
                }
            }
        }
        GgmlDType::Q6K => {
            let nb = out.len() / 256;
            for blk in 0..nb {
                let b = &bytes[blk * 210..(blk + 1) * 210];
                let ql = &b[0..128];
                let qh = &b[128..192];
                let sc = &b[192..208];
                let d = f16_to_f32(u16::from_le_bytes([b[208], b[209]]));
                let dst_blk = &mut out[blk * 256..(blk + 1) * 256];
                for half in 0..2 {
                    let ql_h = &ql[half * 64..(half + 1) * 64];
                    let qh_h = &qh[half * 32..(half + 1) * 32];
                    let sc_h = &sc[half * 8..(half + 1) * 8];
                    let dst_h = &mut dst_blk[half * 128..(half + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql_h[l] & 0x0F) | (((qh_h[l] >> 0) & 3) << 4)) as i8 - 32;
                        let q2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i8 - 32;
                        let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i8 - 32;
                        let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i8 - 32;
                        dst_h[l] = d * ((sc_h[is] as i8) as f32) * (q1 as f32);
                        dst_h[l + 32] = d * ((sc_h[is + 2] as i8) as f32) * (q2 as f32);
                        dst_h[l + 64] = d * ((sc_h[is + 4] as i8) as f32) * (q3 as f32);
                        dst_h[l + 96] = d * ((sc_h[is + 6] as i8) as f32) * (q4 as f32);
                    }
                }
            }
        }
        GgmlDType::Q5K => {
            let nb = out.len() / 256;
            for blk in 0..nb {
                let b = &bytes[blk * 176..(blk + 1) * 176];
                let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
                let (sc, m) = decode_q4k_scales(&b[4..16]);
                let qh = &b[16..48];
                let qs = &b[48..176];
                let dst_blk = &mut out[blk * 256..(blk + 1) * 256];
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let d1 = d * (sc[is] as f32);
                    let m1 = dmin * (m[is] as f32);
                    let d2 = d * (sc[is + 1] as f32);
                    let m2 = dmin * (m[is + 1] as f32);
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    for l in 0..32 {
                        let v0 = (q[l] & 0x0F) | if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let v1 = (q[l] >> 4) | if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst_blk[chunk * 64 + l] = d1 * (v0 as f32) - m1;
                        dst_blk[chunk * 64 + 32 + l] = d2 * (v1 as f32) - m2;
                    }
                    u1 = u1.wrapping_shl(2);
                    u2 = u2.wrapping_shl(2);
                }
            }
        }
        GgmlDType::Q3K => {
            let nb = out.len() / 256;
            const KM1: u32 = 0x03030303;
            const KM2: u32 = 0x0f0f0f0f;
            for blk in 0..nb {
                let b = &bytes[blk * 110..(blk + 1) * 110];
                let hm = &b[0..32];
                let qs = &b[32..96];
                let sc_raw = &b[96..108];
                let d_all = f16_to_f32(u16::from_le_bytes([b[108], b[109]]));
                let aux0 = u32::from_le_bytes([sc_raw[0], sc_raw[1], sc_raw[2], sc_raw[3]]);
                let aux1 = u32::from_le_bytes([sc_raw[4], sc_raw[5], sc_raw[6], sc_raw[7]]);
                let tmp = u32::from_le_bytes([sc_raw[8], sc_raw[9], sc_raw[10], sc_raw[11]]);
                let s0 = (aux0 & KM2) | (((tmp >> 0) & KM1) << 4);
                let s1 = (aux1 & KM2) | (((tmp >> 2) & KM1) << 4);
                let s2 = ((aux0 >> 4) & KM2) | (((tmp >> 4) & KM1) << 4);
                let s3 = ((aux1 >> 4) & KM2) | (((tmp >> 6) & KM1) << 4);
                let mut scales = [0i8; 16];
                scales[0..4].copy_from_slice(&s0.to_le_bytes().map(|x| x as i8));
                scales[4..8].copy_from_slice(&s1.to_le_bytes().map(|x| x as i8));
                scales[8..12].copy_from_slice(&s2.to_le_bytes().map(|x| x as i8));
                scales[12..16].copy_from_slice(&s3.to_le_bytes().map(|x| x as i8));

                let dst_blk = &mut out[blk * 256..(blk + 1) * 256];
                let mut y_idx = 0usize;
                let mut is = 0usize;
                let mut m_bit = 1u8;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    let mut shift = 0u32;
                    for _j in 0..4 {
                        let dl0 = d_all * ((scales[is] as i32 - 32) as f32);
                        is += 1;
                        for l in 0..16 {
                            let qv = ((q[l] >> shift) & 3) as i32
                                - if (hm[l] & m_bit) != 0 { 0 } else { 4 };
                            dst_blk[y_idx] = dl0 * (qv as f32);
                            y_idx += 1;
                        }
                        let dl1 = d_all * ((scales[is] as i32 - 32) as f32);
                        is += 1;
                        for l in 0..16 {
                            let qv = ((q[l + 16] >> shift) & 3) as i32
                                - if (hm[l + 16] & m_bit) != 0 { 0 } else { 4 };
                            dst_blk[y_idx] = dl1 * (qv as f32);
                            y_idx += 1;
                        }
                        shift += 2;
                        m_bit = m_bit.wrapping_shl(1);
                    }
                }
            }
        }
        GgmlDType::Q2K => {
            let nb = out.len() / 256;
            for blk in 0..nb {
                let b = &bytes[blk * 84..(blk + 1) * 84];
                let scales = &b[0..16];
                let qs = &b[16..80];
                let d = f16_to_f32(u16::from_le_bytes([b[80], b[81]]));
                let dmin = f16_to_f32(u16::from_le_bytes([b[82], b[83]]));
                let dst_blk = &mut out[blk * 256..(blk + 1) * 256];
                let mut y_idx = 0usize;
                let mut is = 0usize;
                for half in 0..2 {
                    let q = &qs[half * 32..(half + 1) * 32];
                    let mut shift = 0u32;
                    for _j in 0..4 {
                        let sc0 = scales[is];
                        is += 1;
                        let dl0 = d * ((sc0 & 0x0F) as f32);
                        let ml0 = dmin * ((sc0 >> 4) as f32);
                        for l in 0..16 {
                            dst_blk[y_idx] = dl0 * (((q[l] >> shift) & 3) as f32) - ml0;
                            y_idx += 1;
                        }
                        let sc1 = scales[is];
                        is += 1;
                        let dl1 = d * ((sc1 & 0x0F) as f32);
                        let ml1 = dmin * ((sc1 >> 4) as f32);
                        for l in 0..16 {
                            dst_blk[y_idx] = dl1 * (((q[l + 16] >> shift) & 3) as f32) - ml1;
                            y_idx += 1;
                        }
                        shift += 2;
                    }
                }
            }
        }
        GgmlDType::Q8K => {
            let nb = out.len() / 256;
            for blk in 0..nb {
                let b = &bytes[blk * 292..(blk + 1) * 292];
                let d = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                let dst_blk = &mut out[blk * 256..(blk + 1) * 256];
                for i in 0..256 {
                    dst_blk[i] = d * ((b[4 + i] as i8) as f32);
                }
            }
        }
        GgmlDType::IQ4XS => {
            let nb = out.len() / 256;
            for blk in 0..nb {
                let b = &bytes[blk * 136..(blk + 1) * 136];
                let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                let scales_h = u16::from_le_bytes([b[2], b[3]]);
                let scales_l = &b[4..8];
                let qs = &b[8..136];
                let dst_blk = &mut out[blk * 256..(blk + 1) * 256];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                        | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * ((ls - 32) as f32);
                    let q = &qs[ib * 16..(ib + 1) * 16];
                    for j in 0..16 {
                        dst_blk[ib * 32 + j] = dl * (KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32);
                        dst_blk[ib * 32 + j + 16] =
                            dl * (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32);
                    }
                }
            }
        }
        GgmlDType::Q8_0 => {
            let nb = out.len() / 32;
            for blk in 0..nb {
                let b = &bytes[blk * 34..(blk + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                let dst_blk = &mut out[blk * 32..(blk + 1) * 32];
                for i in 0..32 {
                    dst_blk[i] = d * ((b[2 + i] as i8) as f32);
                }
            }
        }
        GgmlDType::Q8_1 => {
            let nb = out.len() / 32;
            for blk in 0..nb {
                let b = &bytes[blk * 36..(blk + 1) * 36];
                let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                let dst_blk = &mut out[blk * 32..(blk + 1) * 32];
                for i in 0..32 {
                    dst_blk[i] = d * ((b[4 + i] as i8) as f32);
                }
            }
        }
        GgmlDType::Q4_0 => {
            let nb = out.len() / 32;
            for blk in 0..nb {
                let b = &bytes[blk * 18..(blk + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                let dst_blk = &mut out[blk * 32..(blk + 1) * 32];
                for i in 0..16 {
                    dst_blk[i] = d * (((b[2 + i] & 0x0F) as i32 - 8) as f32);
                    dst_blk[i + 16] = d * (((b[2 + i] >> 4) as i32 - 8) as f32);
                }
            }
        }
        GgmlDType::Q4_1 => {
            let nb = out.len() / 32;
            for blk in 0..nb {
                let b = &bytes[blk * 20..(blk + 1) * 20];
                let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                let m = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
                let dst_blk = &mut out[blk * 32..(blk + 1) * 32];
                for i in 0..16 {
                    dst_blk[i] = d * ((b[4 + i] & 0x0F) as f32) + m;
                    dst_blk[i + 16] = d * ((b[4 + i] >> 4) as f32) + m;
                }
            }
        }
        GgmlDType::Q5_0 => {
            let nb = out.len() / 32;
            for blk in 0..nb {
                let b = &bytes[blk * 22..(blk + 1) * 22];
                let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
                let qs = &b[6..22];
                let dst_blk = &mut out[blk * 32..(blk + 1) * 32];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    let x0 = (((qs[j] & 0x0F) as u32 | xh0) as i32) - 16;
                    let x1 = (((qs[j] >> 4) as u32 | xh1) as i32) - 16;
                    dst_blk[j] = d * (x0 as f32);
                    dst_blk[j + 16] = d * (x1 as f32);
                }
            }
        }
        GgmlDType::Q5_1 => {
            let nb = out.len() / 32;
            for blk in 0..nb {
                let b = &bytes[blk * 24..(blk + 1) * 24];
                let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                let m = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
                let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                let qs = &b[8..24];
                let dst_blk = &mut out[blk * 32..(blk + 1) * 32];
                for j in 0..16 {
                    let xh0 = ((qh >> j) << 4) & 0x10;
                    let xh1 = (qh >> (j + 12)) & 0x10;
                    let x0 = (qs[j] & 0x0F) as u32 | xh0;
                    let x1 = (qs[j] >> 4) as u32 | xh1;
                    dst_blk[j] = d * (x0 as f32) + m;
                    dst_blk[j + 16] = d * (x1 as f32) + m;
                }
            }
        }
        GgmlDType::IQ4NL => {
            let nb = out.len() / 32;
            for blk in 0..nb {
                let b = &bytes[blk * 18..(blk + 1) * 18];
                let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                let qs = &b[2..18];
                let dst_blk = &mut out[blk * 32..(blk + 1) * 32];
                for j in 0..16 {
                    dst_blk[j] = d * (KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32);
                    dst_blk[j + 16] = d * (KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32);
                }
            }
        }
        GgmlDType::MXFP4 => {
            let nb = out.len() / 32;
            for blk in 0..nb {
                let b = &bytes[blk * 17..(blk + 1) * 17];
                let d = e8m0_to_fp32_half(b[0]);
                let qs = &b[1..17];
                let dst_blk = &mut out[blk * 32..(blk + 1) * 32];
                for j in 0..16 {
                    dst_blk[j] = d * (KVALUES_MXFP4[(qs[j] & 0x0F) as usize] as f32);
                    dst_blk[j + 16] = d * (KVALUES_MXFP4[(qs[j] >> 4) as usize] as f32);
                }
            }
        }
    }
    Ok(())
}

// ============================================================================
// 4. EGNE MATTE- OG NEVRALE OPERASJONER (RMSNorm, GeLU, SiLU, RoPE, SSM AVX2)
// ============================================================================

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Eksakt GGML / PyTorch `gelu_pytorch_tanh` brukt i Google Gemma 2, Gemma 3 og Gemma 4.
#[inline(always)]
pub(crate) fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_56;
    const GELU_COEF_A: f32 = 0.044_715;
    let inner = SQRT_2_OVER_PI * x * (1.0 + GELU_COEF_A * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_scale_row_avx2(src: &[f32], weight: &[f32], dst: &mut [f32], inv_rms: f32) {
    use std::arch::x86_64::*;
    let n = src.len();
    let v_inv = _mm256_set1_ps(inv_rms);
    let mut i = 0;
    let sp = src.as_ptr();
    let wp = weight.as_ptr();
    let dp = dst.as_mut_ptr();
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(sp.add(i));
        let vw = _mm256_loadu_ps(wp.add(i));
        let vr = _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), vw);
        _mm256_storeu_ps(dp.add(i), vr);
        i += 8;
    }
    while i < n {
        *dp.add(i) = (*sp.add(i)) * inv_rms * (*wp.add(i));
        i += 1;
    }
}

pub(crate) fn rms_norm_rows_into(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let dim = weight.len();
    for (row_in, row_out) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let ss = unsafe { vec_dot_f32_avx2(row_in, row_in) };
        let inv = 1.0f32 / ((ss / (dim as f32)) + eps).sqrt();
        unsafe {
            rms_norm_scale_row_avx2(row_in, weight, row_out, inv);
        }
    }
}

pub(crate) fn rms_norm_rows(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    rms_norm_rows_into(x, weight, eps, &mut out);
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rms_norm_scale_inplace_avx2(buf: &mut [f32], weight: &[f32], inv_rms: f32) {
    use std::arch::x86_64::*;
    let n = buf.len();
    let v_inv = _mm256_set1_ps(inv_rms);
    let bp = buf.as_mut_ptr();
    let wp = weight.as_ptr();
    let mut i = 0;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(bp.add(i));
        let vw = _mm256_loadu_ps(wp.add(i));
        _mm256_storeu_ps(bp.add(i), _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), vw));
        i += 8;
    }
    while i < n {
        *bp.add(i) = (*bp.add(i)) * inv_rms * (*wp.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_scale_inplace_avx2(buf: &mut [f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = buf.len();
    let vs = _mm256_set1_ps(scale);
    let bp = buf.as_mut_ptr();
    let mut i = 0;
    while i + 8 <= n {
        let vx = _mm256_loadu_ps(bp.add(i));
        _mm256_storeu_ps(bp.add(i), _mm256_mul_ps(vx, vs));
        i += 8;
    }
    while i < n {
        *bp.add(i) *= scale;
        i += 1;
    }
}

pub(crate) fn rms_norm_inplace(buf: &mut [f32], weight: &[f32], eps: f32) {
    let dim = weight.len();
    for chunk in buf.chunks_exact_mut(dim) {
        let ss = unsafe { vec_dot_f32_avx2(chunk, chunk) };
        let inv = 1.0f32 / ((ss / (dim as f32)) + eps).sqrt();
        unsafe {
            rms_norm_scale_inplace_avx2(chunk, weight, inv);
        }
    }
}

/// Uvektet RMSNorm (uten lært vekt-vektor) – kreves for Gemma 4 V-projeksjoner og MoE-router!
pub(crate) fn rms_norm_unweighted_inplace(buf: &mut [f32], dim: usize, eps: f32) {
    for chunk in buf.chunks_exact_mut(dim) {
        let ss = unsafe { vec_dot_f32_avx2(chunk, chunk) };
        let inv = 1.0f32 / ((ss / (dim as f32)) + eps).sqrt();
        unsafe {
            vec_scale_inplace_avx2(chunk, inv);
        }
    }
}

pub(crate) fn rms_norm_unweighted_rows(x: &[f32], dim: usize, eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    rms_norm_unweighted_inplace(&mut out, dim, eps);
    out
}

fn l2_norm_inplace(buf: &mut [f32], head_dim: usize, eps: f32) {
    for chunk in buf.chunks_exact_mut(head_dim) {
        let ss = unsafe { vec_dot_f32_avx2(chunk, chunk) };
        let inv = 1.0f32 / (ss + eps).sqrt();
        for v in chunk.iter_mut() {
            *v *= inv;
        }
    }
}

/// NEOX (split-half) RoPE med støtte for vilkårlig posisjon (> 8192) og Gemma 4 proportional RoPE (`rope_freqs`).
#[inline]
pub(crate) fn apply_rope_neox_single_row(
    row: &mut [f32],
    pos: usize,
    rope_dim: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
) {
    let half = (rope_dim / 2).min(row.len() / 2);
    let pos_f = pos as f32;
    let inv_rope_dim = 1.0f32 / (rope_dim as f32);
    for j in 0..half {
        let ff = freq_factors.and_then(|f| f.get(j).copied()).unwrap_or(1.0);
        // Proportional RoPE i Gemma 4 setter ukomprimerte/uroterte dimensjoner til ff = 1e30 -> angle ≈ 0
        if ff > 1e15 || ff.is_infinite() {
            continue;
        }
        let freq = 1.0f32 / (freq_base.powf((2 * j) as f32 * inv_rope_dim) * if ff != 0.0 { ff } else { 1.0 });
        let angle = pos_f * freq;
        let (sin_a, cos_a) = angle.sin_cos();
        let x0 = row[j];
        let x1 = row[half + j];
        row[j] = x0 * cos_a - x1 * sin_a;
        row[half + j] = x1 * cos_a + x0 * sin_a;
    }
}

/// Standard GGML interleaved (NORM) RoPE brukt av Llama 2 / Llama 3 / Mistral / DeepSeek.
#[inline]
pub(crate) fn apply_rope_norm_single_row(
    row: &mut [f32],
    pos: usize,
    rope_dim: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
) {
    let half = (rope_dim / 2).min(row.len() / 2);
    let pos_f = pos as f32;
    let inv_rope_dim = 1.0f32 / (rope_dim as f32);
    for j in 0..half {
        let ff = freq_factors.and_then(|f| f.get(j).copied()).unwrap_or(1.0);
        if ff > 1e15 || ff.is_infinite() {
            continue;
        }
        let freq = 1.0f32 / (freq_base.powf((2 * j) as f32 * inv_rope_dim) * if ff != 0.0 { ff } else { 1.0 });
        let angle = pos_f * freq;
        let (sin_a, cos_a) = angle.sin_cos();
        let i0 = j * 2;
        let x0 = row[i0];
        let x1 = row[i0 + 1];
        row[i0] = x0 * cos_a - x1 * sin_a;
        row[i0 + 1] = x1 * cos_a + x0 * sin_a;
    }
}

/// Fused AVX2 + FMA Gated DeltaNet SSM oppdatering for ett V-hode (`[d_v, d_k] = [128, 128]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ssm_head_step_avx2(
    s_head: &mut [f32],
    q_head: &[f32],
    k_head: &[f32],
    v_head: &[f32],
    g_exp: f32,
    beta: f32,
    scale: f32,
    d_k: usize,
    d_v: usize,
    out_head: &mut [f32],
) {
    use std::arch::x86_64::*;
    let g_vec = _mm256_set1_ps(g_exp);

    for v_idx in 0..d_v {
        let s_row = &mut s_head[v_idx * d_k..(v_idx + 1) * d_k];
        let sk_val = vec_dot_f32_avx2(s_row, k_head);
        let d_val = (v_head[v_idx] - g_exp * sk_val) * beta;
        let d_vec = _mm256_set1_ps(d_val);

        let mut acc_o0 = _mm256_setzero_ps();
        let mut acc_o1 = _mm256_setzero_ps();
        let mut i = 0;
        let s_ptr = s_row.as_mut_ptr();
        let k_ptr = k_head.as_ptr();
        let q_ptr = q_head.as_ptr();

        while i + 16 <= d_k {
            let s0 = _mm256_loadu_ps(s_ptr.add(i));
            let k0 = _mm256_loadu_ps(k_ptr.add(i));
            let q0 = _mm256_loadu_ps(q_ptr.add(i));
            let s0_new = _mm256_fmadd_ps(d_vec, k0, _mm256_mul_ps(g_vec, s0));
            _mm256_storeu_ps(s_ptr.add(i), s0_new);
            acc_o0 = _mm256_fmadd_ps(s0_new, q0, acc_o0);

            let s1 = _mm256_loadu_ps(s_ptr.add(i + 8));
            let k1 = _mm256_loadu_ps(k_ptr.add(i + 8));
            let q1 = _mm256_loadu_ps(q_ptr.add(i + 8));
            let s1_new = _mm256_fmadd_ps(d_vec, k1, _mm256_mul_ps(g_vec, s1));
            _mm256_storeu_ps(s_ptr.add(i + 8), s1_new);
            acc_o1 = _mm256_fmadd_ps(s1_new, q1, acc_o1);

            i += 16;
        }
        let sum_o = hsum_ps_avx2(_mm256_add_ps(acc_o0, acc_o1));
        out_head[v_idx] = sum_o * scale;
    }
}

// ============================================================================
// 5. MODERNE SAMPLER (Top-K, Top-P, Min-P, Repetisjonsstraff, Temperatur)
// ============================================================================

pub struct SelfMadeSampler {
    rng_state: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repeat_penalty: f32,
}

impl SelfMadeSampler {
    pub fn new(seed: u64, temperature: f32, top_p: f32) -> Self {
        Self {
            rng_state: if seed == 0 { 0x853c49e6748fea9b } else { seed },
            temperature,
            top_p,
            top_k: 64,
            min_p: 0.04,
            repeat_penalty: 1.06,
        }
    }

    #[inline(always)]
    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 40) as u32 as f32) / ((1u32 << 24) as f32)
    }

    fn sample_candidates_inner(&mut self, max_logit: f32, mut candidates: Vec<(u32, f32)>) -> u32 {
        if candidates.is_empty() || !max_logit.is_finite() {
            return 0;
        }
        let inv_temp = 1.0f32 / self.temperature;

        // O(N) Top-K beskjæring via select_nth_unstable_by!
        if self.top_k > 0 && candidates.len() > self.top_k {
            let k = self.top_k;
            candidates.select_nth_unstable_by(k, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            candidates.truncate(k);
        }

        candidates.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut sum_prob = 0.0f32;
        let mut probs: Vec<(u32, f32)> = Vec::with_capacity(candidates.len());
        let top_prob = ((candidates[0].1 - max_logit) * inv_temp).exp();
        let min_p_thresh = if self.min_p > 0.0 {
            top_prob * self.min_p
        } else {
            0.0
        };

        for &(id, logit) in &candidates {
            let p = ((logit - max_logit) * inv_temp).exp();
            if !probs.is_empty() && p < min_p_thresh {
                break;
            }
            probs.push((id, p));
            sum_prob += p;
        }

        if probs.is_empty() || sum_prob <= 0.0 {
            return candidates[0].0;
        }

        let target_mass = sum_prob * self.top_p.clamp(0.05, 1.0);
        let mut cum_prob = 0.0f32;
        let mut keep_count = probs.len();
        for (idx, &(_, p)) in probs.iter().enumerate() {
            cum_prob += p;
            if cum_prob >= target_mass {
                keep_count = idx + 1;
                break;
            }
        }
        probs.truncate(keep_count);

        let r = self.next_f32() * cum_prob.min(sum_prob);
        let mut acc = 0.0f32;
        for &(id, p) in &probs {
            acc += p;
            if r <= acc {
                return id;
            }
        }
        probs[0].0
    }

    fn sample_penalized_logits_inner(&mut self, effective_logits: &[f32]) -> u32 {
        if effective_logits.is_empty() {
            return 0;
        }
        if self.temperature <= 1e-5 {
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            let chunks = effective_logits.chunks_exact(8);
            let rem_start = chunks.len() * 8;
            for (ci, ch) in chunks.enumerate() {
                let mut m = ch[0];
                if ch[1] > m { m = ch[1]; }
                if ch[2] > m { m = ch[2]; }
                if ch[3] > m { m = ch[3]; }
                if ch[4] > m { m = ch[4]; }
                if ch[5] > m { m = ch[5]; }
                if ch[6] > m { m = ch[6]; }
                if ch[7] > m { m = ch[7]; }
                if m > best_val && m.is_finite() {
                    let base = ci * 8;
                    for j in 0..8 {
                        let v = ch[j];
                        if v.is_finite() && v > best_val {
                            best_val = v;
                            best_id = base + j;
                        }
                    }
                }
            }
            for (j, &v) in effective_logits[rem_start..].iter().enumerate() {
                if v.is_finite() && v > best_val {
                    best_val = v;
                    best_id = rem_start + j;
                }
            }
            return best_id as u32;
        }

        let mut max_logit = f32::NEG_INFINITY;
        for ch in effective_logits.chunks_exact(8) {
            let mut m = ch[0];
            if ch[1] > m { m = ch[1]; }
            if ch[2] > m { m = ch[2]; }
            if ch[3] > m { m = ch[3]; }
            if ch[4] > m { m = ch[4]; }
            if ch[5] > m { m = ch[5]; }
            if ch[6] > m { m = ch[6]; }
            if ch[7] > m { m = ch[7]; }
            if m > max_logit && m.is_finite() {
                max_logit = m;
            }
        }
        for &v in &effective_logits[(effective_logits.len() / 8) * 8..] {
            if v.is_finite() && v > max_logit {
                max_logit = v;
            }
        }
        if !max_logit.is_finite() {
            return 0;
        }

        // For 262k ordliste (Gemma 4 / Qwen 3.5): filtrer ut kandidater som har p < 1e-6 før sortering
        let cutoff = max_logit - (14.0f32 * self.temperature);
        let mut candidates: Vec<(u32, f32)> = Vec::with_capacity(256);
        for (i, &v) in effective_logits.iter().enumerate() {
            if v >= cutoff && v.is_finite() {
                candidates.push((i as u32, v));
            }
        }
        self.sample_candidates_inner(max_logit, candidates)
    }

    /// Null-kopi hurtigsampling direkte på GPU-filtrerte kandidater (8 bytes Greedy / <1 KB sampling)!
    pub fn sample_from_gpu_fast(&mut self, fast: crate::gpu::GpuFastLogits) -> u32 {
        match fast {
            crate::gpu::GpuFastLogits::Greedy(id) => id,
            crate::gpu::GpuFastLogits::Candidates {
                max_logit,
                candidates,
            } => self.sample_candidates_inner(max_logit, candidates),
            crate::gpu::GpuFastLogits::Full(logits) => self.sample_penalized_logits_inner(&logits),
        }
    }

    /// Null-kopi hurtigsampling direkte på `mut logits` (unngår 1.05 MB `logits.to_vec()`-kloning
    /// hvert eneste token på Gemma 4 sin 262k ordliste + 8-breddes unrolled maks-skann!).
    pub fn sample_with_history_mut(&mut self, logits: &mut [f32], recent_tokens: &[u32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }

        // Påfør repetisjonsstraff IN-PLACE på maks 64 unike nylige tokens (0 bytes kopiert!)
        if self.repeat_penalty > 1.001 && !recent_tokens.is_empty() {
            let window_start = recent_tokens.len().saturating_sub(64);
            let window = &recent_tokens[window_start..];
            let pen = self.repeat_penalty;
            let mut seen = [u32::MAX; 64];
            let mut seen_len = 0usize;
            for &tok in window {
                let idx = tok as usize;
                if idx < logits.len() && !seen[..seen_len].contains(&tok) {
                    if seen_len < 64 {
                        seen[seen_len] = tok;
                        seen_len += 1;
                    }
                    if logits[idx] > 0.0 {
                        logits[idx] /= pen;
                    } else {
                        logits[idx] *= pen;
                    }
                }
            }
        }

        self.sample_penalized_logits_inner(logits)
    }
}

// ============================================================================
// 6. EGEN QWEN35 HYBRID-ARKITEKTUR (Gated DeltaNet SSM + Full Attention)
// ============================================================================

struct Qwen35AttentionLayer {
    attn_q: MmapWeight,
    attn_k: MmapWeight,
    attn_v: MmapWeight,
    attn_output: MmapWeight,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
}

struct Qwen35SsmLayer {
    attn_qkv: MmapWeight,
    attn_gate: MmapWeight,
    ssm_alpha: MmapWeight,
    ssm_beta: MmapWeight,
    ssm_out: MmapWeight,
    ssm_conv1d: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_dt_bias: Vec<f32>,
    ssm_norm: Vec<f32>,
    conv_state: Vec<f32>,
    ssm_state: Vec<f32>,
}

enum Qwen35Mixer {
    FullAttention(Qwen35AttentionLayer),
    GatedDeltaNet(Qwen35SsmLayer),
}

struct Qwen35Block {
    attn_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    mixer: Qwen35Mixer,
    ffn_gate: MmapWeight,
    ffn_up: MmapWeight,
    ffn_down: MmapWeight,
}

impl Qwen35Block {
    pub fn is_on_gpu(&self) -> bool {
        match &self.mixer {
            Qwen35Mixer::FullAttention(attn) => {
                attn.attn_q.gpu_buf.is_some() && self.ffn_gate.gpu_buf.is_some()
            }
            Qwen35Mixer::GatedDeltaNet(ssm) => {
                ssm.attn_qkv.gpu_buf.is_some() && self.ffn_gate.gpu_buf.is_some()
            }
        }
    }

    pub fn total_weight_bytes(&self) -> usize {
        let ffn = self.ffn_gate.byte_len + self.ffn_up.byte_len + self.ffn_down.byte_len;
        let mixer = match &self.mixer {
            Qwen35Mixer::FullAttention(attn) => {
                attn.attn_q.byte_len
                    + attn.attn_k.byte_len
                    + attn.attn_v.byte_len
                    + attn.attn_output.byte_len
            }
            Qwen35Mixer::GatedDeltaNet(ssm) => {
                ssm.attn_qkv.byte_len
                    + ssm.attn_gate.byte_len
                    + ssm.ssm_alpha.byte_len
                    + ssm.ssm_beta.byte_len
                    + ssm.ssm_out.byte_len
            }
        };
        ffn + mixer
    }

    pub fn gpu_bytes(&self) -> usize {
        let mut sum = 0usize;
        for w in [&self.ffn_gate, &self.ffn_up, &self.ffn_down] {
            if let Some(ref b) = w.gpu_buf {
                sum += b.byte_len;
            }
        }
        match &self.mixer {
            Qwen35Mixer::FullAttention(attn) => {
                for w in [&attn.attn_q, &attn.attn_k, &attn.attn_v, &attn.attn_output] {
                    if let Some(ref b) = w.gpu_buf {
                        sum += b.byte_len;
                    }
                }
            }
            Qwen35Mixer::GatedDeltaNet(ssm) => {
                for w in [
                    &ssm.attn_qkv,
                    &ssm.attn_gate,
                    &ssm.ssm_alpha,
                    &ssm.ssm_beta,
                    &ssm.ssm_out,
                ] {
                    if let Some(ref b) = w.gpu_buf {
                        sum += b.byte_len;
                    }
                }
            }
        }
        sum
    }

    pub fn try_promote_to_gpu(&mut self) -> bool {
        if self.is_on_gpu() {
            return true;
        }
        let Some(cuda) = crate::gpu::CudaEngine::global() else {
            return false;
        };
        let needed = self.total_weight_bytes();
        if !cuda.can_safely_alloc(needed) {
            return false;
        }

        let b_gate = cuda.try_upload_weight(self.ffn_gate.bytes(), self.ffn_gate.dtype);
        let b_up = cuda.try_upload_weight(self.ffn_up.bytes(), self.ffn_up.dtype);
        let b_down = cuda.try_upload_weight(self.ffn_down.bytes(), self.ffn_down.dtype);

        match &mut self.mixer {
            Qwen35Mixer::FullAttention(attn) => {
                let b_q = cuda.try_upload_weight(attn.attn_q.bytes(), attn.attn_q.dtype);
                let b_k = cuda.try_upload_weight(attn.attn_k.bytes(), attn.attn_k.dtype);
                let b_v = cuda.try_upload_weight(attn.attn_v.bytes(), attn.attn_v.dtype);
                let b_out = cuda.try_upload_weight(attn.attn_output.bytes(), attn.attn_output.dtype);

                if b_q.is_some()
                    && b_k.is_some()
                    && b_v.is_some()
                    && b_out.is_some()
                    && b_gate.is_some()
                    && b_up.is_some()
                    && b_down.is_some()
                {
                    attn.attn_q.gpu_buf = b_q;
                    attn.attn_k.gpu_buf = b_k;
                    attn.attn_v.gpu_buf = b_v;
                    attn.attn_output.gpu_buf = b_out;
                    self.ffn_gate.gpu_buf = b_gate;
                    self.ffn_up.gpu_buf = b_up;
                    self.ffn_down.gpu_buf = b_down;
                    true
                } else {
                    self.evict_from_gpu();
                    false
                }
            }
            Qwen35Mixer::GatedDeltaNet(ssm) => {
                let b_qkv = cuda.try_upload_weight(ssm.attn_qkv.bytes(), ssm.attn_qkv.dtype);
                let b_g = cuda.try_upload_weight(ssm.attn_gate.bytes(), ssm.attn_gate.dtype);
                let b_alpha = cuda.try_upload_weight(ssm.ssm_alpha.bytes(), ssm.ssm_alpha.dtype);
                let b_beta = cuda.try_upload_weight(ssm.ssm_beta.bytes(), ssm.ssm_beta.dtype);
                let b_out = cuda.try_upload_weight(ssm.ssm_out.bytes(), ssm.ssm_out.dtype);

                if b_qkv.is_some()
                    && b_g.is_some()
                    && b_alpha.is_some()
                    && b_beta.is_some()
                    && b_out.is_some()
                    && b_gate.is_some()
                    && b_up.is_some()
                    && b_down.is_some()
                {
                    ssm.attn_qkv.gpu_buf = b_qkv;
                    ssm.attn_gate.gpu_buf = b_g;
                    ssm.ssm_alpha.gpu_buf = b_alpha;
                    ssm.ssm_beta.gpu_buf = b_beta;
                    ssm.ssm_out.gpu_buf = b_out;
                    self.ffn_gate.gpu_buf = b_gate;
                    self.ffn_up.gpu_buf = b_up;
                    self.ffn_down.gpu_buf = b_down;
                    true
                } else {
                    self.evict_from_gpu();
                    false
                }
            }
        }
    }

    pub fn evict_from_gpu(&mut self) {
        self.ffn_gate.gpu_buf = None;
        self.ffn_up.gpu_buf = None;
        self.ffn_down.gpu_buf = None;
        match &mut self.mixer {
            Qwen35Mixer::FullAttention(attn) => {
                attn.attn_q.gpu_buf = None;
                attn.attn_k.gpu_buf = None;
                attn.attn_v.gpu_buf = None;
                attn.attn_output.gpu_buf = None;
            }
            Qwen35Mixer::GatedDeltaNet(ssm) => {
                ssm.attn_qkv.gpu_buf = None;
                ssm.attn_gate.gpu_buf = None;
                ssm.ssm_alpha.gpu_buf = None;
                ssm.ssm_beta.gpu_buf = None;
                ssm.ssm_out.gpu_buf = None;
            }
        }
    }
}

pub struct Qwen35NativeEngine {
    tok_embeddings: MmapWeight,
    output_norm: Vec<f32>,
    output: MmapWeight,
    blocks: Vec<Qwen35Block>,
    n_embd: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    rope_theta: f32,
    rms_eps: f32,
    ssm_conv_kernel: usize,
    ssm_inner_size: usize,
    ssm_state_size: usize,
    ssm_time_step_rank: usize,
    ssm_n_group: usize,
    last_kv_evict: Option<std::time::Instant>,
}

impl Qwen35NativeEngine {
    pub fn from_gguf(gguf: &GgufModelFile) -> Result<Self> {
        let n_layers = gguf.get_usize("qwen35.block_count")?;
        let n_embd = gguf.get_usize("qwen35.embedding_length")?;
        let n_heads = gguf.get_usize("qwen35.attention.head_count")?;
        let n_kv_heads = gguf.get_usize("qwen35.attention.head_count_kv")?;
        let head_dim = gguf
            .get_usize("qwen35.attention.key_length")
            .unwrap_or(256);
        let rope_dim = gguf
            .get_usize("qwen35.rope.dimension_count")
            .unwrap_or(64);
        let rms_eps = gguf
            .get_f32("qwen35.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6);
        let rope_theta = gguf
            .get_f32("qwen35.rope.freq_base")
            .unwrap_or(10_000_000.0);

        let ssm_conv_kernel = gguf.get_usize("qwen35.ssm.conv_kernel").unwrap_or(4);
        let ssm_inner_size = gguf.get_usize("qwen35.ssm.inner_size").unwrap_or(4096);
        let ssm_state_size = gguf.get_usize("qwen35.ssm.state_size").unwrap_or(128);
        let ssm_time_step_rank = gguf.get_usize("qwen35.ssm.time_step_rank").unwrap_or(32);
        let ssm_n_group = gguf.get_usize("qwen35.ssm.group_count").unwrap_or(16);

        let tok_embeddings = gguf.tensor_no_gpu("token_embd.weight")?;
        let output_norm = gguf.tensor_f32_1d("output_norm.weight")?;
        let output = gguf
            .tensor_no_gpu("output.weight")
            .or_else(|_| gguf.tensor_no_gpu("token_embd.weight"))?;

        let mut blocks = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let prefix = format!("blk.{}", i);
            let attn_norm = gguf.tensor_f32_1d(&format!("{}.attn_norm.weight", prefix))?;
            let post_attention_norm =
                gguf.tensor_f32_1d(&format!("{}.post_attention_norm.weight", prefix))?;
            let ffn_gate = gguf.tensor_no_gpu(&format!("{}.ffn_gate.weight", prefix))?;
            let ffn_up = gguf.tensor_no_gpu(&format!("{}.ffn_up.weight", prefix))?;
            let ffn_down = gguf.tensor_no_gpu(&format!("{}.ffn_down.weight", prefix))?;

            let has_full_attn = gguf
                .tensors
                .contains_key(&format!("{}.attn_q.weight", prefix));
            let mixer = if has_full_attn {
                let attn_q = gguf.tensor_no_gpu(&format!("{}.attn_q.weight", prefix))?;
                let attn_k = gguf.tensor_no_gpu(&format!("{}.attn_k.weight", prefix))?;
                let attn_v = gguf.tensor_no_gpu(&format!("{}.attn_v.weight", prefix))?;
                let attn_output = gguf.tensor_no_gpu(&format!("{}.attn_output.weight", prefix))?;
                let attn_q_norm = gguf.tensor_f32_1d(&format!("{}.attn_q_norm.weight", prefix))?;
                let attn_k_norm = gguf.tensor_f32_1d(&format!("{}.attn_k_norm.weight", prefix))?;
                Qwen35Mixer::FullAttention(Qwen35AttentionLayer {
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_output,
                    attn_q_norm,
                    attn_k_norm,
                    k_cache: Vec::new(),
                    v_cache: Vec::new(),
                })
            } else {
                let attn_qkv = gguf.tensor_no_gpu(&format!("{}.attn_qkv.weight", prefix))?;
                let attn_gate = gguf.tensor_no_gpu(&format!("{}.attn_gate.weight", prefix))?;
                let ssm_alpha = gguf.tensor_no_gpu(&format!("{}.ssm_alpha.weight", prefix))?;
                let ssm_beta = gguf.tensor_no_gpu(&format!("{}.ssm_beta.weight", prefix))?;
                let ssm_out = gguf.tensor_no_gpu(&format!("{}.ssm_out.weight", prefix))?;
                let (ssm_conv1d, conv_dims) =
                    gguf.tensor_f32_flat(&format!("{}.ssm_conv1d.weight", prefix))?;
                let conv_channels = conv_dims[0];
                let ssm_a = gguf.tensor_f32_1d(&format!("{}.ssm_a", prefix))?;
                let ssm_dt_bias = gguf
                    .tensor_f32_1d(&format!("{}.ssm_dt.bias", prefix))
                    .or_else(|_| gguf.tensor_f32_1d(&format!("{}.ssm_dt_bias", prefix)))?;
                let ssm_norm = gguf.tensor_f32_1d(&format!("{}.ssm_norm.weight", prefix))?;
                let d_v = ssm_inner_size / ssm_time_step_rank;
                Qwen35Mixer::GatedDeltaNet(Qwen35SsmLayer {
                    attn_qkv,
                    attn_gate,
                    ssm_alpha,
                    ssm_beta,
                    ssm_out,
                    ssm_conv1d,
                    ssm_a,
                    ssm_dt_bias,
                    ssm_norm,
                    conv_state: vec![0.0f32; conv_channels * (ssm_conv_kernel - 1)],
                    ssm_state: vec![0.0f32; ssm_time_step_rank * ssm_state_size * d_v],
                })
            };

            blocks.push(Qwen35Block {
                attn_norm,
                post_attention_norm,
                mixer,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let mut engine = Self {
            tok_embeddings,
            output_norm,
            output,
            blocks,
            n_embd,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_theta,
            rms_eps,
            ssm_conv_kernel,
            ssm_inner_size,
            ssm_state_size,
            ssm_time_step_rank,
            ssm_n_group,
            last_kv_evict: None,
        };

        if let Some(cuda) = crate::gpu::CudaEngine::global() {
            println!("Starter dynamisk lag-allokering på GPU ({}) ...", cuda.device_name);
            let safe_vram = cuda.safe_allocatable_bytes();
            if engine.output.byte_len <= safe_vram / 2 {
                let _ = engine.output.try_promote_to_gpu();
            }
            let mut split_idx = None;
            for (i, blk) in engine.blocks.iter_mut().enumerate() {
                if !blk.try_promote_to_gpu() {
                    split_idx = Some(i);
                    // Delvis grenselag-offloading: utnytt siste ledige MB VRAM til FFN-trio (størst båndbreddegevinst)
                    let ffn_bytes =
                        blk.ffn_gate.byte_len + blk.ffn_up.byte_len + blk.ffn_down.byte_len;
                    if cuda.can_safely_alloc(ffn_bytes) {
                        let _ = blk.ffn_gate.try_promote_to_gpu();
                        let _ = blk.ffn_up.try_promote_to_gpu();
                        let _ = blk.ffn_down.try_promote_to_gpu();
                    } else {
                        let _ = blk.ffn_down.try_promote_to_gpu();
                        let _ = blk.ffn_gate.try_promote_to_gpu();
                    }
                    println!(
                        "GPU VRAM nådde trygg grense ved lag {} (delvis grenselag aktivert). Resterende lag kjøres på CPU AVX2+F16C.",
                        i
                    );
                    break;
                }
            }
            if engine.output.gpu_buf.is_none() {
                let _ = engine.output.try_promote_to_gpu();
            }
            if let Some(start_cpu) = split_idx {
                crate::hardware::trim_process_working_set();
                for blk in &engine.blocks[start_cpu..] {
                    blk.ffn_gate.prefetch_to_ram();
                    blk.ffn_up.prefetch_to_ram();
                    blk.ffn_down.prefetch_to_ram();
                }
                engine.output.prefetch_to_ram();
            }
        }
        let status = engine.get_hybrid_status();
        println!("Allokeringsstatus: {}", status.summary());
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

        // KRITISK: Evakuer KUN fra GPU VRAM ved reelt VRAM-trykk eller overoppheting –
        // ALDRI pga. høyt system-RAM-forbruk (det ville flyttet lag INN i den fulle system-RAM-en!).
        if cuda.is_vram_under_pressure() || snap.gpu_temp_c >= 88 {
            self.last_kv_evict = Some(std::time::Instant::now());
            for i in (0..self.blocks.len()).rev() {
                if self.blocks[i].gpu_bytes() > 0 {
                    self.blocks[i].evict_from_gpu();
                    let st = self.get_hybrid_status();
                    let msg = format!(
                        "⚡ Dynamisk avlasting: flyttet lag {} til CPU (VRAM-trykk). Nå: {}/{} på GPU",
                        i, st.gpu_layers, st.total_layers
                    );
                    println!("{}", msg);
                    return Some(msg);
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
            for i in 0..self.blocks.len() {
                if !self.blocks[i].is_on_gpu() {
                    let needed = self.blocks[i]
                        .total_weight_bytes()
                        .saturating_sub(self.blocks[i].gpu_bytes());
                    if cuda.can_safely_alloc(needed) && self.blocks[i].try_promote_to_gpu() {
                        let st = self.get_hybrid_status();
                        let msg = format!(
                            "⚡ Dynamisk akselerasjon: forfremmet lag {} til GPU VRAM. Nå: {}/{} på GPU",
                            i, st.gpu_layers, st.total_layers
                        );
                        println!("{}", msg);
                        return Some(msg);
                    }
                    break;
                }
            }
            if self.output.gpu_buf.is_none()
                && cuda.can_safely_alloc(self.output.byte_len)
                && self.output.try_promote_to_gpu()
            {
                return Some(
                    "⚡ Dynamisk akselerasjon: forfremmet output-lag til GPU VRAM".to_string(),
                );
            }
        }
        None
    }

    pub fn clear_state(&mut self) {
        for blk in &mut self.blocks {
            match &mut blk.mixer {
                Qwen35Mixer::FullAttention(attn) => {
                    attn.k_cache.clear();
                    attn.v_cache.clear();
                }
                Qwen35Mixer::GatedDeltaNet(ssm) => {
                    ssm.conv_state.fill(0.0);
                    ssm.ssm_state.fill(0.0);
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
            bail!("Tom token-liste til Qwen35NativeEngine::forward");
        }

        let mut x = vec![0.0f32; seq_len * self.n_embd];
        for (t_idx, &tok) in tokens.iter().enumerate() {
            self.tok_embeddings.get_row_f32(
                tok as usize,
                &mut x[t_idx * self.n_embd..(t_idx + 1) * self.n_embd],
            )?;
        }

        let n_heads = self.n_heads;
        let n_kv_heads = self.n_kv_heads;
        let head_dim = self.head_dim;
        let rope_dim = self.rope_dim;
        let rope_theta = self.rope_theta;
        let rms_eps = self.rms_eps;
        let n_embd = self.n_embd;

        let ssm_conv_kernel = self.ssm_conv_kernel;
        let ssm_inner_size = self.ssm_inner_size;
        let ssm_state_size = self.ssm_state_size;
        let ssm_time_step_rank = self.ssm_time_step_rank;
        let ssm_n_group = self.ssm_n_group;

        for blk in &mut self.blocks {
            if let Some(flag) = cancel_flag {
                if flag.load(Ordering::Relaxed) {
                    bail!("Avbrutt av bruker");
                }
            }
            let normed = rms_norm_rows(&x, &blk.attn_norm, rms_eps);

            let mixer_out = match &mut blk.mixer {
                Qwen35Mixer::FullAttention(attn) => {
                    let (q_gate_raw, mut k_raw, v_raw) = MmapWeight::matmul_triple_same_input(
                        &attn.attn_q,
                        &attn.attn_k,
                        &attn.attn_v,
                        &normed,
                        seq_len,
                        n_embd,
                    )?;

                    let mut q_only = vec![0.0f32; seq_len * n_heads * head_dim];
                    let mut gate_only = vec![0.0f32; seq_len * n_heads * head_dim];
                    for s in 0..seq_len {
                        for h in 0..n_heads {
                            let src_base = (s * n_heads + h) * (2 * head_dim);
                            let dst_base = (s * n_heads + h) * head_dim;
                            q_only[dst_base..dst_base + head_dim]
                                .copy_from_slice(&q_gate_raw[src_base..src_base + head_dim]);
                            gate_only[dst_base..dst_base + head_dim].copy_from_slice(
                                &q_gate_raw[src_base + head_dim..src_base + 2 * head_dim],
                            );
                        }
                    }

                    rms_norm_inplace(&mut q_only, &attn.attn_q_norm, rms_eps);
                    rms_norm_inplace(&mut k_raw, &attn.attn_k_norm, rms_eps);

                    for s in 0..seq_len {
                        let pos = start_pos + s;
                        for h in 0..n_heads {
                            let base = (s * n_heads + h) * head_dim;
                            apply_rope_neox_single_row(
                                &mut q_only[base..base + head_dim],
                                pos,
                                rope_dim,
                                rope_theta,
                                None,
                            );
                        }
                        for kh in 0..n_kv_heads {
                            let base = (s * n_kv_heads + kh) * head_dim;
                            apply_rope_neox_single_row(
                                &mut k_raw[base..base + head_dim],
                                pos,
                                rope_dim,
                                rope_theta,
                                None,
                            );
                        }
                    }

                    attn.k_cache.extend_from_slice(&k_raw);
                    attn.v_cache.extend_from_slice(&v_raw);

                    let total_seq = attn.k_cache.len() / (n_kv_heads * head_dim);
                    let gqa_ratio = n_heads / n_kv_heads;
                    let scale = 1.0f32 / (head_dim as f32).sqrt();

                    let k_cache_ref = &attn.k_cache;
                    let v_cache_ref = &attn.v_cache;
                    let mut attn_out = vec![0.0f32; seq_len * n_heads * head_dim];

                    for s in 0..seq_len {
                        let valid_t = (start_pos + s + 1).min(total_seq);
                        let q_s = &q_only[s * n_heads * head_dim..(s + 1) * n_heads * head_dim];
                        let gate_s =
                            &gate_only[s * n_heads * head_dim..(s + 1) * n_heads * head_dim];
                        let out_s =
                            &mut attn_out[s * n_heads * head_dim..(s + 1) * n_heads * head_dim];

                        out_s
                            .par_chunks_mut(head_dim)
                            .enumerate()
                            .for_each(|(h, out_h)| {
                                let kh = h / gqa_ratio;
                                let q_h = &q_s[h * head_dim..(h + 1) * head_dim];
                                let gate_h = &gate_s[h * head_dim..(h + 1) * head_dim];
                                let mut stack_scores = [0.0f32; 2048];
                                let mut heap_scores;
                                let scores: &mut [f32] = if valid_t <= 2048 {
                                    &mut stack_scores[..valid_t]
                                } else {
                                    heap_scores = vec![0.0f32; valid_t];
                                    &mut heap_scores[..]
                                };
                                let mut max_score = f32::NEG_INFINITY;
                                for t in 0..valid_t {
                                    let k_t = &k_cache_ref[(t * n_kv_heads + kh) * head_dim
                                        ..(t * n_kv_heads + kh + 1) * head_dim];
                                    let sc = unsafe { vec_dot_f32_avx2(q_h, k_t) } * scale;
                                    scores[t] = sc;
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
                                for t in 0..valid_t {
                                    let att = scores[t] * inv_sum;
                                    let v_t = &v_cache_ref[(t * n_kv_heads + kh) * head_dim
                                        ..(t * n_kv_heads + kh + 1) * head_dim];
                                    unsafe {
                                        vec_axpy_f32_avx2(out_h, att, v_t);
                                    }
                                }
                                for d in 0..head_dim {
                                    out_h[d] *= sigmoid(gate_h[d]);
                                }
                            });
                    }

                    attn.attn_output
                        .matmul_batched(&attn_out, seq_len, n_heads * head_dim)?
                }
                Qwen35Mixer::GatedDeltaNet(ssm) => {
                    let (qkv_raw, z_raw, alpha_raw, beta_raw) = MmapWeight::matmul_quad_same_input(
                        &ssm.attn_qkv,
                        &ssm.attn_gate,
                        &ssm.ssm_alpha,
                        &ssm.ssm_beta,
                        &normed,
                        seq_len,
                        n_embd,
                    )?;

                    let d_k = ssm_state_size;
                    let n_k_heads = ssm_n_group;
                    let n_v_heads = ssm_time_step_rank;
                    let d_v = ssm_inner_size / n_v_heads;
                    let q_dim = n_k_heads * d_k;
                    let k_dim = n_k_heads * d_k;
                    let v_dim = n_v_heads * d_v;
                    let conv_channels = q_dim + k_dim + v_dim;
                    let hist_len = ssm_conv_kernel - 1;
                    let scale = 1.0f32 / (d_k as f32).sqrt();

                    let mut y_all = vec![0.0f32; seq_len * v_dim];
                    let mut conv_out = vec![0.0f32; conv_channels];

                    for s in 0..seq_len {
                        let qkv_s = &qkv_raw[s * conv_channels..(s + 1) * conv_channels];
                        let z_s = &z_raw[s * v_dim..(s + 1) * v_dim];
                        let alpha_s = &alpha_raw[s * n_v_heads..(s + 1) * n_v_heads];
                        let beta_s = &beta_raw[s * n_v_heads..(s + 1) * n_v_heads];
                        for c in 0..conv_channels {
                            let w_base = c * ssm_conv_kernel;
                            let st_base = c * hist_len;
                            let mut acc = 0.0f32;
                            for k_idx in 0..hist_len {
                                acc += ssm.conv_state[st_base + k_idx]
                                    * ssm.ssm_conv1d[w_base + k_idx];
                            }
                            acc += qkv_s[c] * ssm.ssm_conv1d[w_base + hist_len];
                            conv_out[c] = silu(acc);

                            for k_idx in 0..(hist_len - 1) {
                                ssm.conv_state[st_base + k_idx] =
                                    ssm.conv_state[st_base + k_idx + 1];
                            }
                            ssm.conv_state[st_base + hist_len - 1] = qkv_s[c];
                        }

                        let (q_slice, rest) = conv_out.split_at_mut(q_dim);
                        let (k_slice, v_slice) = rest.split_at_mut(k_dim);

                        l2_norm_inplace(q_slice, d_k, rms_eps);
                        l2_norm_inplace(k_slice, d_k, rms_eps);

                        let y_s = &mut y_all[s * v_dim..(s + 1) * v_dim];
                        let ssm_a_ref = &ssm.ssm_a;
                        let ssm_dt_bias_ref = &ssm.ssm_dt_bias;
                        let ssm_norm_ref = &ssm.ssm_norm;
                        let q_ref = &*q_slice;
                        let k_ref = &*k_slice;
                        let v_ref = &*v_slice;

                        ssm.ssm_state
                            .par_chunks_mut(d_k * d_v)
                            .zip(y_s.par_chunks_mut(d_v))
                            .enumerate()
                            .for_each(|(vh, (s_head, out_head))| {
                                let kh = vh % n_k_heads;
                                let q_head = &q_ref[kh * d_k..(kh + 1) * d_k];
                                let k_head = &k_ref[kh * d_k..(kh + 1) * d_k];
                                let v_head = &v_ref[vh * d_v..(vh + 1) * d_v];
                                let z_head = &z_s[vh * d_v..(vh + 1) * d_v];

                                let beta = sigmoid(beta_s[vh]);
                                let g =
                                    softplus(alpha_s[vh] + ssm_dt_bias_ref[vh]) * ssm_a_ref[vh];
                                let g_exp = g.exp();

                                unsafe {
                                    ssm_head_step_avx2(
                                        s_head, q_head, k_head, v_head, g_exp, beta, scale, d_k,
                                        d_v, out_head,
                                    );
                                }

                                let ss = unsafe { vec_dot_f32_avx2(out_head, out_head) };
                                let inv_rms = 1.0f32 / ((ss / (d_v as f32)) + rms_eps).sqrt();
                                for v_idx in 0..d_v {
                                    out_head[v_idx] = out_head[v_idx]
                                        * inv_rms
                                        * ssm_norm_ref[v_idx]
                                        * silu(z_head[v_idx]);
                                }
                            });
                    }

                    ssm.ssm_out.matmul_batched(&y_all, seq_len, v_dim)?
                }
            };

            unsafe {
                vec_add_f32_avx2(&mut x, &mixer_out);
            }

            let ffn_in = rms_norm_rows(&x, &blk.post_attention_norm, rms_eps);
            let down = MmapWeight::ffn_swiglu_batched(
                &blk.ffn_gate,
                &blk.ffn_up,
                &blk.ffn_down,
                &ffn_in,
                seq_len,
                n_embd,
            )?;
            unsafe {
                vec_add_f32_avx2(&mut x, &down);
            }
        }

        if !compute_logits {
            return Ok(Vec::new());
        }

        let last_hidden = &x[(seq_len - 1) * n_embd..seq_len * n_embd];
        let normed_last = rms_norm_rows(last_hidden, &self.output_norm, rms_eps);
        let logits = self.output.matmul_batched(&normed_last, 1, n_embd)?;
        Ok(logits)
    }
}

// ============================================================================
// 7. OPPGRADERT MODERNE STANDARD TRANSFORMER-MOTOR
//    (Gemma 2 / Gemma 3 / Qwen 3 / Qwen 2.5 / Llama 3 / Mistral / Phi-3/4 / DeepSeek)
// ============================================================================

struct StandardGpuNorms {
    attn_norm: Arc<crate::gpu::CudaF32Buffer>,
    attn_q_norm: Option<Arc<crate::gpu::CudaF32Buffer>>,
    attn_k_norm: Option<Arc<crate::gpu::CudaF32Buffer>>,
    attn_post_norm: Option<Arc<crate::gpu::CudaF32Buffer>>,
    ffn_norm: Arc<crate::gpu::CudaF32Buffer>,
    ffn_post_norm: Option<Arc<crate::gpu::CudaF32Buffer>>,
}

struct StandardBlock {
    is_swa: bool,
    attn_norm: Vec<f32>,
    attn_qkv: Option<MmapWeight>,
    attn_q: Option<MmapWeight>,
    attn_k: Option<MmapWeight>,
    attn_v: Option<MmapWeight>,
    attn_q_bias: Option<Vec<f32>>,
    attn_k_bias: Option<Vec<f32>>,
    attn_v_bias: Option<Vec<f32>>,
    attn_q_norm: Option<Vec<f32>>,
    attn_k_norm: Option<Vec<f32>>,
    attn_output: MmapWeight,
    attn_post_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn_gate: MmapWeight,
    ffn_up: MmapWeight,
    ffn_down: MmapWeight,
    ffn_post_norm: Option<Vec<f32>>,
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    gpu_norms: Option<StandardGpuNorms>,
    gpu_kv: Option<crate::gpu::CudaKvCacheF16>,
}

impl StandardBlock {
    pub fn is_on_gpu(&self) -> bool {
        let attn_ok = self
            .attn_q
            .as_ref()
            .map(|w| w.gpu_buf.is_some())
            .or_else(|| self.attn_qkv.as_ref().map(|w| w.gpu_buf.is_some()))
            .unwrap_or(false);
        attn_ok && self.ffn_gate.gpu_buf.is_some()
    }

    pub fn total_weight_bytes(&self) -> usize {
        let mut s = self.attn_output.byte_len
            + self.ffn_gate.byte_len
            + self.ffn_up.byte_len
            + self.ffn_down.byte_len;
        if let Some(ref w) = self.attn_qkv {
            s += w.byte_len;
        }
        if let Some(ref w) = self.attn_q {
            s += w.byte_len;
        }
        if let Some(ref w) = self.attn_k {
            s += w.byte_len;
        }
        if let Some(ref w) = self.attn_v {
            s += w.byte_len;
        }
        s
    }

    pub fn gpu_bytes(&self) -> usize {
        let mut s = 0;
        for w in [
            &self.attn_output,
            &self.ffn_gate,
            &self.ffn_up,
            &self.ffn_down,
        ] {
            if let Some(ref b) = w.gpu_buf {
                s += b.byte_len;
            }
        }
        for w_opt in [&self.attn_qkv, &self.attn_q, &self.attn_k, &self.attn_v] {
            if let Some(ref w) = w_opt {
                if let Some(ref b) = w.gpu_buf {
                    s += b.byte_len;
                }
            }
        }
        s
    }

    pub fn try_promote_to_gpu(&mut self) -> bool {
        if self.is_on_gpu() {
            return true;
        }
        let Some(cuda) = crate::gpu::CudaEngine::global() else {
            return false;
        };
        let needed = self.total_weight_bytes();
        if !cuda.can_safely_alloc(needed) {
            return false;
        }
        let mut ok = self.attn_output.try_promote_to_gpu()
            && self.ffn_gate.try_promote_to_gpu()
            && self.ffn_up.try_promote_to_gpu()
            && self.ffn_down.try_promote_to_gpu();
        if ok {
            if let Some(ref mut w) = self.attn_qkv {
                ok = w.try_promote_to_gpu();
            } else {
                ok = self.attn_q.as_mut().map(|w| w.try_promote_to_gpu()).unwrap_or(false)
                    && self.attn_k.as_mut().map(|w| w.try_promote_to_gpu()).unwrap_or(false)
                    && self.attn_v.as_mut().map(|w| w.try_promote_to_gpu()).unwrap_or(false);
            }
        }
        if !ok {
            self.evict_from_gpu();
            return false;
        }
        self.try_upload_gpu_norms(&cuda);
        true
    }

    fn try_upload_gpu_norms(&mut self, cuda: &Arc<crate::gpu::CudaEngine>) {
        if self.gpu_norms.is_some() {
            return;
        }
        let Some(attn_norm) = cuda.try_upload_f32(&self.attn_norm) else { return };
        let Some(ffn_norm) = cuda.try_upload_f32(&self.ffn_norm) else { return };
        let attn_q_norm = self.attn_q_norm.as_deref().and_then(|v| cuda.try_upload_f32(v));
        let attn_k_norm = self.attn_k_norm.as_deref().and_then(|v| cuda.try_upload_f32(v));
        let attn_post_norm = self.attn_post_norm.as_deref().and_then(|v| cuda.try_upload_f32(v));
        let ffn_post_norm = self.ffn_post_norm.as_deref().and_then(|v| cuda.try_upload_f32(v));
        if (self.attn_q_norm.is_some() && attn_q_norm.is_none())
            || (self.attn_k_norm.is_some() && attn_k_norm.is_none())
            || (self.attn_post_norm.is_some() && attn_post_norm.is_none())
            || (self.ffn_post_norm.is_some() && ffn_post_norm.is_none())
        {
            return;
        }
        self.gpu_norms = Some(StandardGpuNorms {
            attn_norm,
            attn_q_norm,
            attn_k_norm,
            attn_post_norm,
            ffn_norm,
            ffn_post_norm,
        });
    }

    fn is_gpu_resident_ready(&self) -> bool {
        self.is_on_gpu()
            && self.gpu_norms.is_some()
            && self.gpu_kv.is_some()
            && self.attn_qkv.is_none()
            && self.attn_q_bias.is_none()
            && self.attn_k_bias.is_none()
            && self.attn_v_bias.is_none()
            && self.attn_q.as_ref().map(|w| w.gpu_buf.is_some()).unwrap_or(false)
            && self.attn_k.as_ref().map(|w| w.gpu_buf.is_some()).unwrap_or(false)
            && self.attn_v.as_ref().map(|w| w.gpu_buf.is_some()).unwrap_or(false)
            && self.attn_output.gpu_buf.is_some()
            && self.ffn_gate.gpu_buf.is_some()
            && self.ffn_up.gpu_buf.is_some()
            && self.ffn_down.gpu_buf.is_some()
    }

    pub fn evict_from_gpu(&mut self) {
        if let Some(ref gkv) = self.gpu_kv {
            let _ = gkv.download_tail_to_cpu_f32(&mut self.k_cache, &mut self.v_cache);
        }
        self.gpu_kv = None;
        self.gpu_norms = None;
        if let Some(ref mut w) = self.attn_qkv {
            w.evict_from_gpu();
        }
        if let Some(ref mut w) = self.attn_q {
            w.evict_from_gpu();
        }
        if let Some(ref mut w) = self.attn_k {
            w.evict_from_gpu();
        }
        if let Some(ref mut w) = self.attn_v {
            w.evict_from_gpu();
        }
        self.attn_output.evict_from_gpu();
        self.ffn_gate.evict_from_gpu();
        self.ffn_up.evict_from_gpu();
        self.ffn_down.evict_from_gpu();
    }
}

pub struct StandardNativeEngine {
    tok_embeddings: MmapWeight,
    output_norm: Vec<f32>,
    output_norm_gpu: Option<Arc<crate::gpu::CudaF32Buffer>>,
    output: MmapWeight,
    blocks: Vec<StandardBlock>,
    n_embd: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    rms_eps: f32,
    rope_theta: f32,
    rope_theta_swa: f32,
    use_neox_rope: bool,
    use_geglu: bool,
    scale_embeddings: bool,
    attn_scale: f32,
    sliding_window: usize,
    attn_logit_softcapping: f32,
    final_logit_softcapping: f32,
    last_kv_evict: Option<std::time::Instant>,
}

impl StandardNativeEngine {
    pub fn from_gguf(gguf: &GgufModelFile, arch: &str) -> Result<Self> {
        let prefix_arch = if gguf.metadata.contains_key(&format!("{}.block_count", arch)) {
            arch
        } else {
            "llama"
        };
        let n_layers = gguf.get_usize(&format!("{}.block_count", prefix_arch))?;
        let n_embd = gguf.get_usize(&format!("{}.embedding_length", prefix_arch))?;
        let n_heads = gguf.get_usize(&format!("{}.attention.head_count", prefix_arch))?;
        let n_kv_heads = gguf
            .get_usize(&format!("{}.attention.head_count_kv", prefix_arch))
            .unwrap_or(n_heads);
        let head_dim = gguf
            .get_usize(&format!("{}.attention.key_length", prefix_arch))
            .unwrap_or(n_embd / n_heads);
        let rope_dim = gguf
            .get_usize(&format!("{}.rope.dimension_count", prefix_arch))
            .unwrap_or(head_dim);
        let rms_eps = gguf
            .get_f32(&format!(
                "{}.attention.layer_norm_rms_epsilon",
                prefix_arch
            ))
            .unwrap_or(1e-5);
        let rope_theta = gguf
            .get_f32(&format!("{}.rope.freq_base", prefix_arch))
            .unwrap_or(10_000.0);
        let rope_theta_swa = gguf
            .get_f32(&format!("{}.rope.freq_base_swa", prefix_arch))
            .unwrap_or(if arch == "gemma3" { 10_000.0 } else { rope_theta });

        let is_gemma = arch == "gemma" || arch == "gemma2" || arch == "gemma3";
        let use_geglu = is_gemma;
        let scale_embeddings = is_gemma;

        // Eksakt RoPE-modus per arkitektur (matcher llama.cpp):
        // Llama 2/3, Mistral, DeepSeek bruker NORM (interleaved pairs); Qwen2/3, Gemma 1/2/3, Phi3/4 bruker NEOX (split-half).
        let use_neox_rope = matches!(
            arch,
            "qwen"
                | "qwen2"
                | "qwen2moe"
                | "qwen3"
                | "qwen3moe"
                | "gemma"
                | "gemma2"
                | "gemma3"
                | "gemma3n"
                | "phi2"
                | "phi3"
                | "phimoe"
                | "starcoder2"
                | "stablelm"
                | "olmo2"
        );

        let sliding_window = gguf
            .get_usize(&format!("{}.attention.sliding_window", prefix_arch))
            .unwrap_or(if arch == "gemma2" { 4096 } else { 0 });

        let attn_logit_softcapping = gguf
            .get_f32(&format!("{}.attn_logit_softcapping", prefix_arch))
            .unwrap_or(0.0);
        let final_logit_softcapping = gguf
            .get_f32(&format!("{}.final_logit_softcapping", prefix_arch))
            .unwrap_or(0.0);

        // Gemma 2/3 27B bruker 1/sqrt(n_embd / n_heads) mens øvrige bruker 1/sqrt(head_dim)
        let attn_scale = if (arch == "gemma2" && n_layers == 46) || (arch == "gemma3" && n_layers == 62) {
            1.0f32 / ((n_embd / n_heads) as f32).sqrt()
        } else {
            1.0f32 / (head_dim as f32).sqrt()
        };

        let swa_pattern: Vec<bool> = if let Some(arr) =
            gguf.get_bool_arr(&format!("{}.attention.sliding_window_pattern", prefix_arch))
        {
            arr
        } else if arch == "gemma3" && sliding_window > 0 {
            (0..n_layers).map(|i| (i + 1) % 6 != 0).collect()
        } else if arch == "gemma2" && sliding_window > 0 {
            (0..n_layers).map(|i| i % 2 == 0).collect()
        } else if sliding_window > 0 {
            vec![true; n_layers]
        } else {
            vec![false; n_layers]
        };

        let tok_embeddings = gguf.tensor_no_gpu("token_embd.weight")?;
        let output_norm = gguf.tensor_f32_1d("output_norm.weight")?;
        let output = gguf
            .tensor_no_gpu("output.weight")
            .or_else(|_| gguf.tensor_no_gpu("token_embd.weight"))?;

        let mut blocks = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("blk.{}", i);
            let attn_norm = gguf.tensor_f32_1d(&format!("{}.attn_norm.weight", p))?;
            let attn_qkv = gguf.tensor_no_gpu(&format!("{}.attn_qkv.weight", p)).ok();
            let (attn_q, attn_k, attn_v) = if attn_qkv.is_some() {
                (None, None, None)
            } else {
                (
                    Some(gguf.tensor_no_gpu(&format!("{}.attn_q.weight", p))?),
                    Some(gguf.tensor_no_gpu(&format!("{}.attn_k.weight", p))?),
                    Some(gguf.tensor_no_gpu(&format!("{}.attn_v.weight", p))?),
                )
            };
            let attn_q_bias = gguf.tensor_f32_1d(&format!("{}.attn_q.bias", p)).ok();
            let attn_k_bias = gguf.tensor_f32_1d(&format!("{}.attn_k.bias", p)).ok();
            let attn_v_bias = gguf.tensor_f32_1d(&format!("{}.attn_v.bias", p)).ok();
            // Støtte for Qwen 3 og Gemma 3 Q/K RMSNorm!
            let attn_q_norm = gguf.tensor_f32_1d(&format!("{}.attn_q_norm.weight", p)).ok();
            let attn_k_norm = gguf.tensor_f32_1d(&format!("{}.attn_k_norm.weight", p)).ok();
            let attn_output = gguf.tensor_no_gpu(&format!("{}.attn_output.weight", p))?;
            // Støtte for Gemma 2 / Gemma 3 post-norms!
            let attn_post_norm = gguf
                .tensor_f32_1d(&format!("{}.post_attention_norm.weight", p))
                .ok();
            let ffn_norm = gguf.tensor_f32_1d(&format!("{}.ffn_norm.weight", p))?;
            let ffn_gate = gguf.tensor_no_gpu(&format!("{}.ffn_gate.weight", p))?;
            let ffn_up = gguf.tensor_no_gpu(&format!("{}.ffn_up.weight", p))?;
            let ffn_down = gguf.tensor_no_gpu(&format!("{}.ffn_down.weight", p))?;
            let ffn_post_norm = gguf
                .tensor_f32_1d(&format!("{}.post_ffw_norm.weight", p))
                .ok();

            blocks.push(StandardBlock {
                is_swa: swa_pattern.get(i).copied().unwrap_or(false),
                attn_norm,
                attn_qkv,
                attn_q,
                attn_k,
                attn_v,
                attn_q_bias,
                attn_k_bias,
                attn_v_bias,
                attn_q_norm,
                attn_k_norm,
                attn_output,
                attn_post_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                ffn_post_norm,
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
            blocks,
            n_embd,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rms_eps,
            rope_theta,
            rope_theta_swa,
            use_neox_rope,
            use_geglu,
            scale_embeddings,
            attn_scale,
            sliding_window,
            attn_logit_softcapping,
            final_logit_softcapping,
            last_kv_evict: None,
        };

        if let Some(cuda) = crate::gpu::CudaEngine::global() {
            println!("Starter dynamisk lag-allokering på GPU ({}) ...", cuda.device_name);
            engine.output_norm_gpu = cuda.try_upload_f32(&engine.output_norm);
            let kv_dim = engine.n_kv_heads * engine.head_dim;
            let safe_vram = cuda.safe_allocatable_bytes();
            if engine.output.byte_len <= safe_vram / 2 {
                let _ = engine.output.try_promote_to_gpu();
            }
            let mut split_idx = None;
            for (i, blk) in engine.blocks.iter_mut().enumerate() {
                if !blk.try_promote_to_gpu() {
                    split_idx = Some(i);
                    // Delvis grenselag-offloading: utnytt siste ledige MB VRAM til FFN-trio (størst båndbreddegevinst)
                    let ffn_bytes =
                        blk.ffn_gate.byte_len + blk.ffn_up.byte_len + blk.ffn_down.byte_len;
                    if cuda.can_safely_alloc(ffn_bytes) {
                        let _ = blk.ffn_gate.try_promote_to_gpu();
                        let _ = blk.ffn_up.try_promote_to_gpu();
                        let _ = blk.ffn_down.try_promote_to_gpu();
                    } else {
                        let _ = blk.ffn_down.try_promote_to_gpu();
                        let _ = blk.ffn_gate.try_promote_to_gpu();
                    }
                    println!(
                        "GPU VRAM nådde trygg grense ved lag {} (delvis grenselag aktivert). Resterende lag kjøres på CPU AVX2+F16C.",
                        i
                    );
                    break;
                }
                if blk.gpu_kv.is_none() {
                    blk.gpu_kv = cuda.try_alloc_kv_cache_f16(kv_dim, 256);
                }
            }
            if engine.output.gpu_buf.is_none() {
                let _ = engine.output.try_promote_to_gpu();
            }
            let zero_sync_layers = engine
                .blocks
                .iter()
                .take_while(|b| b.is_gpu_resident_ready())
                .count();
            if zero_sync_layers > 0 {
                println!(
                    "GPU-resident null-sync dekoding aktivert for {} / {} lag (FP16 GPU KV-cache + DP4A Q8_1)!",
                    zero_sync_layers,
                    engine.blocks.len()
                );
            }
            if let Some(start_cpu) = split_idx {
                crate::hardware::trim_process_working_set();
                for blk in &engine.blocks[start_cpu..] {
                    blk.ffn_gate.prefetch_to_ram();
                    blk.ffn_up.prefetch_to_ram();
                    blk.ffn_down.prefetch_to_ram();
                }
                engine.output.prefetch_to_ram();
            }
        }
        let status = engine.get_hybrid_status();
        println!("Allokeringsstatus: {}", status.summary());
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

        // KRITISK: Evakuer KUN fra GPU VRAM ved reelt VRAM-trykk eller overoppheting –
        // ALDRI pga. høyt system-RAM-forbruk (det ville flyttet lag INN i den fulle system-RAM-en!).
        if cuda.is_vram_under_pressure() || snap.gpu_temp_c >= 88 {
            self.last_kv_evict = Some(std::time::Instant::now());
            for i in (0..self.blocks.len()).rev() {
                if self.blocks[i].gpu_bytes() > 0 {
                    self.blocks[i].evict_from_gpu();
                    let st = self.get_hybrid_status();
                    let msg = format!(
                        "⚡ Dynamisk avlasting: flyttet lag {} til CPU (VRAM-trykk). Nå: {}/{} på GPU",
                        i, st.gpu_layers, st.total_layers
                    );
                    println!("{}", msg);
                    return Some(msg);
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
            for i in 0..self.blocks.len() {
                if !self.blocks[i].is_on_gpu() {
                    let needed = self.blocks[i]
                        .total_weight_bytes()
                        .saturating_sub(self.blocks[i].gpu_bytes());
                    if cuda.can_safely_alloc(needed) && self.blocks[i].try_promote_to_gpu() {
                        let st = self.get_hybrid_status();
                        let msg = format!(
                            "⚡ Dynamisk akselerasjon: forfremmet lag {} til GPU VRAM. Nå: {}/{} på GPU",
                            i, st.gpu_layers, st.total_layers
                        );
                        println!("{}", msg);
                        return Some(msg);
                    }
                    break;
                }
            }
            if self.output.gpu_buf.is_none()
                && cuda.can_safely_alloc(self.output.byte_len)
                && self.output.try_promote_to_gpu()
            {
                return Some(
                    "⚡ Dynamisk akselerasjon: forfremmet output-lag til GPU VRAM".to_string(),
                );
            }
        }
        None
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

    pub fn truncate_kv_cache(&mut self, keep_tokens: usize) {
        let stride = self.n_kv_heads * self.head_dim;
        let target_len = keep_tokens.saturating_mul(stride);
        for blk in &mut self.blocks {
            if blk.k_cache.len() > target_len {
                blk.k_cache.truncate(target_len);
                blk.v_cache.truncate(target_len);
            }
            if let Some(ref mut gkv) = blk.gpu_kv {
                gkv.truncate(keep_tokens);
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
            bail!("Tom token-liste til StandardNativeEngine::forward");
        }
        let n_embd = self.n_embd;
        let n_heads = self.n_heads;
        let n_kv_heads = self.n_kv_heads;
        let head_dim = self.head_dim;
        let rope_dim = self.rope_dim;
        let rms_eps = self.rms_eps;
        let embd_scale = if self.scale_embeddings {
            (n_embd as f32).sqrt()
        } else {
            1.0f32
        };

        let mut x = vec![0.0f32; seq_len * n_embd];
        for (t_idx, &tok) in tokens.iter().enumerate() {
            let row = &mut x[t_idx * n_embd..(t_idx + 1) * n_embd];
            self.tok_embeddings.get_row_f32(tok as usize, row)?;
            if self.scale_embeddings {
                for v in row.iter_mut() {
                    *v *= embd_scale;
                }
            }
        }

        // Ved flertoken-prefill: synk evt. GPU-dekodede KV-tokens tilbake til CPU-cache én gang
        if seq_len > 1 {
            for blk in &mut self.blocks {
                if let Some(ref gkv) = blk.gpu_kv {
                    let _ = gkv.download_tail_to_cpu_f32(&mut blk.k_cache, &mut blk.v_cache);
                }
            }
        }

        // === GPU-RESIDENT ZERO-SYNC DEKODING FOR STANDARD-ARKITEKTURER (Llama 3 / Qwen 3 / Gemma 2/3 / Mistral / Phi-4) ===
        let mut start_layer = 0usize;
        let n_layers = self.blocks.len();
        if seq_len == 1 {
            let mut gpu_prefix = 0usize;
            while gpu_prefix < n_layers && self.blocks[gpu_prefix].is_gpu_resident_ready() {
                gpu_prefix += 1;
            }
            if gpu_prefix > 0 {
                let kv_stride = n_kv_heads * head_dim;
                // ATOMISK forhåndssjekk + KV-vekst for alle GPU-lag før lag 0 starter (auto-evict ved VRAM-mangel)
                let mut kv_sync_ok = false;
                while gpu_prefix > 0 {
                    let mut all_ready = true;
                    for blk in &mut self.blocks[..gpu_prefix] {
                        let ok_blk = if let Some(ref mut gkv) = blk.gpu_kv {
                            let synced = if gkv.len_tokens != start_pos {
                                let cpu_toks = blk.k_cache.len() / kv_stride;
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
                    self.last_kv_evict = Some(std::time::Instant::now());
                    let evict_idx = gpu_prefix - 1;
                    self.blocks[evict_idx].evict_from_gpu();
                    gpu_prefix -= 1;
                }
                if !kv_sync_ok {
                    self.last_kv_evict = Some(std::time::Instant::now());
                    for blk in &mut self.blocks {
                        if let Some(ref gkv) = blk.gpu_kv {
                            let _ = gkv.download_tail_to_cpu_f32(&mut blk.k_cache, &mut blk.v_cache);
                        }
                        blk.gpu_kv = None;
                    }
                }
                if kv_sync_ok && gpu_prefix > 0 {
                    if let Some(cuda) = crate::gpu::CudaEngine::global() {
                        if let Some(mut session) = cuda.begin_decode_session(&x) {
                            let mut all_ok = true;
                            for il in 0..gpu_prefix {
                                if let Some(flag) = cancel_flag {
                                    if flag.load(Ordering::Relaxed) {
                                        bail!("Avbrutt av bruker");
                                    }
                                }
                                let next_an_arc = if il + 1 < gpu_prefix {
                                    self.blocks[il + 1]
                                        .gpu_norms
                                        .as_ref()
                                        .map(|n| n.attn_norm.clone())
                                } else {
                                    None
                                };
                                let blk = &mut self.blocks[il];
                                let norms = blk.gpu_norms.as_ref().unwrap();
                                let end_t = start_pos + 1;
                                let start_t = if blk.is_swa && self.sliding_window > 0 {
                                    end_t.saturating_sub(self.sliding_window)
                                } else {
                                    0
                                };
                                let rope_base = if blk.is_swa {
                                    self.rope_theta_swa
                                } else {
                                    self.rope_theta
                                };
                                let args = crate::gpu::StandardGpuLayerArgs {
                                    n_embd,
                                    n_heads,
                                    n_kv_heads,
                                    head_dim,
                                    rope_dim,
                                    rope_base,
                                    use_neox_rope: self.use_neox_rope,
                                    use_geglu: self.use_geglu,
                                    rms_eps,
                                    pos: start_pos,
                                    start_t,
                                    end_t,
                                    attn_scale: self.attn_scale,
                                    attn_softcap: self.attn_logit_softcapping,
                                    attn_norm: &norms.attn_norm,
                                    attn_q: blk.attn_q.as_ref().unwrap().gpu_buf.as_deref().unwrap(),
                                    attn_k: blk.attn_k.as_ref().unwrap().gpu_buf.as_deref().unwrap(),
                                    attn_v: blk.attn_v.as_ref().unwrap().gpu_buf.as_deref().unwrap(),
                                    attn_q_norm: norms.attn_q_norm.as_deref(),
                                    attn_k_norm: norms.attn_k_norm.as_deref(),
                                    attn_output: blk.attn_output.gpu_buf.as_deref().unwrap(),
                                    attn_post_norm: norms.attn_post_norm.as_deref(),
                                    ffn_norm: &norms.ffn_norm,
                                    ffn_gate: blk.ffn_gate.gpu_buf.as_deref().unwrap(),
                                    ffn_up: blk.ffn_up.gpu_buf.as_deref().unwrap(),
                                    ffn_down: blk.ffn_down.gpu_buf.as_deref().unwrap(),
                                    ffn_inter: blk.ffn_gate.dims[0],
                                    ffn_post_norm: norms.ffn_post_norm.as_deref(),
                                    next_attn_norm: next_an_arc.as_deref(),
                                };
                                if !session.run_standard_layer(&args, blk.gpu_kv.as_mut().unwrap()) {
                                    all_ok = false;
                                    break;
                                }
                                start_layer = il + 1;
                            }
                            if all_ok && start_layer == n_layers {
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
                                if !session.download_state_x(&mut x) {
                                    start_layer = 0;
                                }
                                if !all_ok {
                                    drop(session);
                                    for blk in &mut self.blocks[start_layer..] {
                                        if let Some(ref gkv) = blk.gpu_kv {
                                            let _ = gkv.download_tail_to_cpu_f32(
                                                &mut blk.k_cache,
                                                &mut blk.v_cache,
                                            );
                                        }
                                    }
                                }
                            } else if !all_ok {
                                drop(session);
                                for blk in &mut self.blocks {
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

        for blk in &mut self.blocks[start_layer..] {
            if let Some(flag) = cancel_flag {
                if flag.load(Ordering::Relaxed) {
                    bail!("Avbrutt av bruker");
                }
            }
            let normed = rms_norm_rows(&x, &blk.attn_norm, rms_eps);
            let (mut q, mut k, mut v) = if let Some(ref wqkv) = blk.attn_qkv {
                let qkv = wqkv.matmul_batched(&normed, seq_len, n_embd)?;
                let q_dim = n_heads * head_dim;
                let kv_dim = n_kv_heads * head_dim;
                let stride = q_dim + 2 * kv_dim;
                let mut qb = vec![0.0f32; seq_len * q_dim];
                let mut kb = vec![0.0f32; seq_len * kv_dim];
                let mut vb = vec![0.0f32; seq_len * kv_dim];
                for s in 0..seq_len {
                    let src = &qkv[s * stride..(s + 1) * stride];
                    qb[s * q_dim..(s + 1) * q_dim].copy_from_slice(&src[..q_dim]);
                    kb[s * kv_dim..(s + 1) * kv_dim].copy_from_slice(&src[q_dim..q_dim + kv_dim]);
                    vb[s * kv_dim..(s + 1) * kv_dim]
                        .copy_from_slice(&src[q_dim + kv_dim..q_dim + 2 * kv_dim]);
                }
                (qb, kb, vb)
            } else {
                MmapWeight::matmul_triple_same_input(
                    blk.attn_q.as_ref().unwrap(),
                    blk.attn_k.as_ref().unwrap(),
                    blk.attn_v.as_ref().unwrap(),
                    &normed,
                    seq_len,
                    n_embd,
                )?
            };

            if let Some(b) = &blk.attn_q_bias {
                for row in q.chunks_exact_mut(b.len()) {
                    for (dst, &bv) in row.iter_mut().zip(b.iter()) {
                        *dst += bv;
                    }
                }
            }
            if let Some(b) = &blk.attn_k_bias {
                for row in k.chunks_exact_mut(b.len()) {
                    for (dst, &bv) in row.iter_mut().zip(b.iter()) {
                        *dst += bv;
                    }
                }
            }
            if let Some(b) = &blk.attn_v_bias {
                for row in v.chunks_exact_mut(b.len()) {
                    for (dst, &bv) in row.iter_mut().zip(b.iter()) {
                        *dst += bv;
                    }
                }
            }

            if let Some(ref qn) = blk.attn_q_norm {
                rms_norm_inplace(&mut q, qn, rms_eps);
            }
            if let Some(ref kn) = blk.attn_k_norm {
                rms_norm_inplace(&mut k, kn, rms_eps);
            }

            let rope_base = if blk.is_swa {
                self.rope_theta_swa
            } else {
                self.rope_theta
            };
            for s in 0..seq_len {
                let pos = start_pos + s;
                for h in 0..n_heads {
                    let base = (s * n_heads + h) * head_dim;
                    if self.use_neox_rope {
                        apply_rope_neox_single_row(
                            &mut q[base..base + head_dim],
                            pos,
                            rope_dim,
                            rope_base,
                            None,
                        );
                    } else {
                        apply_rope_norm_single_row(
                            &mut q[base..base + head_dim],
                            pos,
                            rope_dim,
                            rope_base,
                            None,
                        );
                    }
                }
                for kh in 0..n_kv_heads {
                    let base = (s * n_kv_heads + kh) * head_dim;
                    if self.use_neox_rope {
                        apply_rope_neox_single_row(
                            &mut k[base..base + head_dim],
                            pos,
                            rope_dim,
                            rope_base,
                            None,
                        );
                    } else {
                        apply_rope_norm_single_row(
                            &mut k[base..base + head_dim],
                            pos,
                            rope_dim,
                            rope_base,
                            None,
                        );
                    }
                }
            }

            if blk.k_cache.capacity() == 0 {
                let cap = 2048 * n_kv_heads * head_dim;
                blk.k_cache.reserve(cap);
                blk.v_cache.reserve(cap);
            }
            blk.k_cache.extend_from_slice(&k);
            blk.v_cache.extend_from_slice(&v);

            let total_seq = blk.k_cache.len() / (n_kv_heads * head_dim);
            let gqa_ratio = (n_heads / n_kv_heads).max(1);
            let scale = self.attn_scale;
            let attn_softcap = self.attn_logit_softcapping;
            let swa_win = if blk.is_swa { self.sliding_window } else { 0 };
            let k_cache_ref = &blk.k_cache;
            let v_cache_ref = &blk.v_cache;
            let mut attn_out = vec![0.0f32; seq_len * n_heads * head_dim];

            for s in 0..seq_len {
                let end_t = (start_pos + s + 1).min(total_seq);
                let start_t = if swa_win > 0 {
                    end_t.saturating_sub(swa_win)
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
                            let k_t = &k_cache_ref[(t * n_kv_heads + kh) * head_dim
                                ..(t * n_kv_heads + kh + 1) * head_dim];
                            let mut sc = unsafe { vec_dot_f32_avx2(q_h, k_t) } * scale;
                            if attn_softcap > 0.0 {
                                sc = attn_softcap * (sc / attn_softcap).tanh();
                            }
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
                            let v_t = &v_cache_ref[(t * n_kv_heads + kh) * head_dim
                                ..(t * n_kv_heads + kh + 1) * head_dim];
                            unsafe {
                                vec_axpy_f32_avx2(out_h, att, v_t);
                            }
                        }
                    });
            }

            let mut proj = blk
                .attn_output
                .matmul_batched(&attn_out, seq_len, n_heads * head_dim)?;
            if let Some(ref pnorm) = blk.attn_post_norm {
                rms_norm_inplace(&mut proj, pnorm, rms_eps);
            }
            unsafe {
                vec_add_f32_avx2(&mut x, &proj);
            }

            let ffn_in = rms_norm_rows(&x, &blk.ffn_norm, rms_eps);
            let mut down = if self.use_geglu {
                MmapWeight::ffn_geglu_batched(
                    &blk.ffn_gate,
                    &blk.ffn_up,
                    &blk.ffn_down,
                    &ffn_in,
                    seq_len,
                    n_embd,
                )?
            } else {
                MmapWeight::ffn_swiglu_batched(
                    &blk.ffn_gate,
                    &blk.ffn_up,
                    &blk.ffn_down,
                    &ffn_in,
                    seq_len,
                    n_embd,
                )?
            };
            if let Some(ref fpn) = blk.ffn_post_norm {
                rms_norm_inplace(&mut down, fpn, rms_eps);
            }
            unsafe {
                vec_add_f32_avx2(&mut x, &down);
            }
        }

        if !compute_logits {
            return Ok(Vec::new());
        }

        let last_hidden = &x[(seq_len - 1) * n_embd..seq_len * n_embd];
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

// ============================================================================
// 8. HOVEDGRENSESNITT FOR LOKAL TEKSTGENERERING (CLI OG WINDOWS-GUI)
// ============================================================================

enum ActiveEngine {
    Gemma4(Gemma4NativeEngine),
    Qwen35(Qwen35NativeEngine),
    Standard(StandardNativeEngine),
}

impl ActiveEngine {
    pub fn get_hybrid_status(&self) -> HybridStatus {
        match self {
            Self::Gemma4(m) => m.get_hybrid_status(),
            Self::Qwen35(m) => m.get_hybrid_status(),
            Self::Standard(m) => m.get_hybrid_status(),
        }
    }

    pub fn dynamically_adjust_placement(
        &mut self,
        snap: &crate::hardware::ResourceSnapshot,
    ) -> Option<String> {
        match self {
            Self::Gemma4(m) => m.dynamically_adjust_placement(snap),
            Self::Qwen35(m) => m.dynamically_adjust_placement(snap),
            Self::Standard(m) => m.dynamically_adjust_placement(snap),
        }
    }

    fn clear_state(&mut self) {
        match self {
            Self::Gemma4(m) => m.clear_state(),
            Self::Qwen35(m) => m.clear_state(),
            Self::Standard(m) => m.clear_state(),
        }
    }

    fn supports_kv_truncate(&self) -> bool {
        matches!(self, Self::Gemma4(_) | Self::Standard(_))
    }

    fn truncate_kv_cache(&mut self, keep_tokens: usize) {
        match self {
            Self::Gemma4(m) => m.truncate_kv_cache(keep_tokens),
            Self::Standard(m) => m.truncate_kv_cache(keep_tokens),
            Self::Qwen35(_) => {}
        }
    }

    fn variant_summary(&self) -> Option<&str> {
        match self {
            Self::Gemma4(m) => Some(m.variant_label.as_str()),
            _ => None,
        }
    }

    fn forward(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_logits: bool,
        cancel_flag: Option<&AtomicBool>,
    ) -> Result<Vec<f32>> {
        match self {
            Self::Gemma4(m) => m.forward(tokens, start_pos, compute_logits, cancel_flag),
            Self::Qwen35(m) => m.forward(tokens, start_pos, compute_logits, cancel_flag),
            Self::Standard(m) => m.forward(tokens, start_pos, compute_logits, cancel_flag),
        }
    }

    fn forward_and_sample_1tok(
        &mut self,
        token: u32,
        pos: usize,
        sampler: &mut SelfMadeSampler,
        recent_tokens: &[u32],
        cancel_flag: Option<&AtomicBool>,
    ) -> Result<u32> {
        match self {
            Self::Gemma4(m) => {
                m.forward_and_sample_1tok(token, pos, sampler, recent_tokens, cancel_flag)
            }
            Self::Qwen35(m) => {
                let mut logits = m.forward(&[token], pos, true, cancel_flag)?;
                Ok(sampler.sample_with_history_mut(&mut logits, recent_tokens))
            }
            Self::Standard(m) => {
                let mut logits = m.forward(&[token], pos, true, cancel_flag)?;
                Ok(sampler.sample_with_history_mut(&mut logits, recent_tokens))
            }
        }
    }
}

pub struct LocalLlm {
    engine: ActiveEngine,
    tokenizer: Tokenizer,
    sampler: SelfMadeSampler,
    pub architecture: String,
    pub model_name: String,
    pub variant_info: String,
    pub chat_style: ChatTemplateStyle,
    pub default_temp: Option<f32>,
    pub default_top_p: Option<f32>,
    pub default_top_k: Option<usize>,
    #[allow(dead_code)]
    pub model_context_length: usize,
    safe_context_limit: usize,
    eos_ids: Vec<u32>,
    gemma4_end_channel_id: Option<u32>,
    qwen_end_think_id: Option<u32>,
    current_pos: usize,
    cached_tokens: Vec<u32>,
    pending_token: Option<u32>,
    stopped_at_limit: bool,
    hit_context_limit: bool,
    thought_guarded: bool,
    in_open_gemma4_thought: bool,
    pub last_stats: GenerationStats,
    governor: std::sync::Arc<crate::hardware::ResourceGovernor>,
    last_dynamic_adjust: std::time::Instant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum EvalDecision {
    Complete,
    NeedMoreTokens,
    ContinueWith(String),
}

fn looks_cut_off(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    let last_ch = trimmed.chars().last().unwrap_or('.');
    !matches!(
        last_ch,
        '.' | '!' | '?' | ')' | ']' | '}' | '"' | '»' | '\'' | '`' | '…' | ':'
    )
}

fn has_excessive_repetition(tokens: &[u32]) -> bool {
    let n = tokens.len();
    if n >= 16 {
        let last = tokens[n - 1];
        if tokens[n - 16..].iter().all(|&t| t == last) {
            return true;
        }
    }
    for pat_len in 2..=24 {
        if n >= pat_len * 4 {
            let pat = &tokens[n - pat_len..];
            let rep1 = &tokens[n - pat_len * 2..n - pat_len];
            let rep2 = &tokens[n - pat_len * 3..n - pat_len * 2];
            let rep3 = &tokens[n - pat_len * 4..n - pat_len * 3];
            if pat == rep1 && pat == rep2 && pat == rep3 {
                return true;
            }
        }
    }
    false
}

/// Optimalisert inkrementell token-dekoder (O(1) med 1 enkelt `decode`-kall per token i stedet for 2!).
/// Håndterer ufullstendige UTF-8 multi-byte tegn (`æ`, `ø`, `å`, emojier) helt uten panikk.
pub struct FastIncrementalDecoder {
    tokens: Vec<u32>,
    prev_index: usize,
    current_index: usize,
    cached_prev_text: String,
}

impl FastIncrementalDecoder {
    pub fn new() -> Self {
        Self {
            tokens: Vec::new(),
            prev_index: 0,
            current_index: 0,
            cached_prev_text: String::new(),
        }
    }

    pub fn push_token(&mut self, tokenizer: &Tokenizer, token: u32) -> Result<Option<String>> {
        self.tokens.push(token);
        let cur_text = tokenizer
            .decode(&self.tokens[self.prev_index..], true)
            .map_err(|e| anyhow!("{e}"))?;

        if cur_text.len() > self.cached_prev_text.len()
            && cur_text.is_char_boundary(self.cached_prev_text.len())
            && !cur_text.ends_with('\u{FFFD}')
        {
            let delta = cur_text[self.cached_prev_text.len()..].to_string();
            // Flytt vinduet fremover så vi bare dekoder maks 1-2 tokens neste gang!
            self.prev_index = self.current_index;
            self.current_index = self.tokens.len();
            self.cached_prev_text = if self.current_index > self.prev_index {
                tokenizer
                    .decode(&self.tokens[self.prev_index..self.current_index], true)
                    .unwrap_or_default()
            } else {
                String::new()
            };
            Ok(Some(delta))
        } else {
            Ok(None)
        }
    }

    pub fn finish(&mut self, tokenizer: &Tokenizer) -> Result<Option<String>> {
        if self.prev_index >= self.tokens.len() {
            return Ok(None);
        }
        let full = tokenizer
            .decode(&self.tokens[self.prev_index..], true)
            .map_err(|e| anyhow!("{e}"))?;
        let prev_len = self.cached_prev_text.len();
        self.prev_index = self.tokens.len();
        self.current_index = self.tokens.len();
        self.cached_prev_text.clear();
        if full.len() > prev_len && full.is_char_boundary(prev_len) {
            Ok(Some(full[prev_len..].to_string()))
        } else {
            Ok(None)
        }
    }
}

fn strip_continuation_prefix(s: &str) -> &str {
    let trimmed = s.trim_start();
    let upper = trimmed.to_uppercase();
    for prefix in [
        "FORTSETTELSE:",
        "FORTSETTELSE -",
        "FORTSETTELSE",
        "HER ER FORTSETTELSEN:",
    ] {
        if upper.starts_with(prefix) {
            return trimmed[prefix.len()..].trim_start();
        }
    }
    trimmed
}

fn classify_eval_buffer(buf: &str) -> EvalDecision {
    let trimmed = buf.trim_start();
    if trimmed.is_empty() {
        return EvalDecision::NeedMoreTokens;
    }
    let upper = trimmed.to_uppercase();

    for done_kw in [
        "GODT_NOK",
        "GODT NOK",
        "SVARET ER GODT NOK",
        "SVARET ER KOMPLETT",
        "JA, SVARET ER GODT NOK",
    ] {
        if upper.starts_with(done_kw) {
            return EvalDecision::Complete;
        }
        if done_kw.starts_with(&upper) && trimmed.len() < done_kw.len() {
            return EvalDecision::NeedMoreTokens;
        }
    }

    for cont_kw in ["FORTSETTELSE:", "HER ER FORTSETTELSEN:"] {
        if cont_kw.starts_with(&upper) && trimmed.len() < cont_kw.len() {
            return EvalDecision::NeedMoreTokens;
        }
    }

    if upper.starts_with("FORTSETTELSE:") || upper.starts_with("HER ER FORTSETTELSEN:") {
        let after = strip_continuation_prefix(trimmed);
        if after.is_empty() {
            return EvalDecision::NeedMoreTokens;
        }
        return EvalDecision::ContinueWith(after.to_string());
    }

    if trimmed.chars().count() < 16 {
        return EvalDecision::NeedMoreTokens;
    }

    EvalDecision::ContinueWith(trimmed.to_string())
}

impl LocalLlm {
    #[allow(dead_code)]
    pub fn load(model_path: &Path, tokenizer_path: &Path) -> Result<Self> {
        Self::load_optional_tokenizer(model_path, Some(tokenizer_path))
    }

    /// Laster GGUF-modell med valgfri ekstern `tokenizer.json`.
    /// Dersom ekstern tokenizer mangler eller har feil ordlistestørrelse (f.eks. fra en annen modell!),
    /// bygges en nøyaktig in-memory tokenizer direkte fra GGUF-filens innebygde vokabular!
    pub fn load_optional_tokenizer(
        model_path: &Path,
        tokenizer_path: Option<&Path>,
    ) -> Result<Self> {
        println!(
            "Minnekartlegger GGUF-modell (zero-copy MapViewOfFile) fra {:?}...",
            model_path
        );

        let mut gguf = GgufModelFile::open(model_path)?;
        let expected_vocab = gguf
            .tensors
            .get("token_embd.weight")
            .and_then(|t| t.dims.first().copied())
            .unwrap_or(0);

        let architecture = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
            .to_string();

        let model_name = gguf
            .metadata
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or_else(|| {
                model_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("GGUF-modell")
            })
            .to_string();

        // Last og valider tokenizer mot modellens faktiske ordlistestørrelse (stabilitetsvern!)
        let mut loaded_tok: Option<Tokenizer> = None;
        if let Some(tpath) = tokenizer_path {
            if tpath.exists() {
                match Tokenizer::from_file(tpath) {
                    Ok(tok) => {
                        let tok_vocab = tok.get_vocab_size(true);
                        // Sjekk at tokenizer faktisk passer modellen (f.eks. Gemma 4 har 262144, ikke 151936!)
                        let vocab_ok = expected_vocab == 0
                            || (tok_vocab <= expected_vocab
                                && (expected_vocab - tok_vocab) <= 8192)
                            || (tok_vocab > expected_vocab
                                && (tok_vocab - expected_vocab) <= 512);
                        if vocab_ok {
                            println!(
                                "Lastet verifisert tokenizer fra {:?} (vocab: {} / modell: {})",
                                tpath, tok_vocab, expected_vocab
                            );
                            loaded_tok = Some(tok);
                        } else {
                            println!(
                                "Advarsel: Ekstern tokenizer {:?} har vocab={}, men modellen krever {}. Bruker innebygd GGUF-tokenizer!",
                                tpath, tok_vocab, expected_vocab
                            );
                        }
                    }
                    Err(e) => {
                        println!(
                            "Advarsel: Kunne ikke laste ekstern tokenizer ({}). Prøver innebygd GGUF-tokenizer...",
                            e
                        );
                    }
                }
            }
        }

        let tokenizer = if let Some(t) = loaded_tok {
            t
        } else {
            println!("Bygger innebygd tokenizer direkte fra GGUF-metadata...");
            gguf = GgufModelFile::open_with_tokenizer_meta(model_path)?;
            build_tokenizer_from_gguf(&gguf)?
        };

        let chat_style = ChatTemplateStyle::detect(&gguf, &tokenizer);
        let eos_ids = resolve_eos_token_ids(&gguf, &tokenizer, chat_style);
        let gemma4_end_channel_id = if chat_style == ChatTemplateStyle::Gemma4 {
            tokenizer.token_to_id("<channel|>")
        } else {
            None
        };
        let qwen_end_think_id = tokenizer.token_to_id("</think>");

        let model_context_length = gguf
            .get_usize(&format!("{}.context_length", architecture))
            .or_else(|_| gguf.get_usize("llama.context_length"))
            .unwrap_or(8192)
            .max(1024);

        let hw_ctx_cap = {
            let mut sys = sysinfo::System::new();
            sys.refresh_memory();
            let total_ram_gb = sys.total_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
            let vram_mb = crate::gpu::query_gpu_telemetry()
                .map(|t| t.vram_total_mb)
                .unwrap_or(0);
            if vram_mb >= 20_000 && total_ram_gb >= 30.0 {
                32_768
            } else if vram_mb >= 11_000 && total_ram_gb >= 15.0 {
                16_384
            } else if total_ram_gb >= 24.0 {
                12_288
            } else {
                8_192
            }
        };
        let safe_context_limit = model_context_length.min(hw_ctx_cap).max(1024);

        let default_temp = gguf.get_f32("general.sampling.temp").ok();
        let default_top_p = gguf.get_f32("general.sampling.top_p").ok();
        let default_top_k = gguf.get_usize("general.sampling.top_k").ok();

        println!(
            "Bygger hybrid CUDA PTX / AVX2+FMA inferensmotor for '{}' (arkitektur: '{}', chat-mal: {}, trygg ctx: {}/{}, EOS: {:?})...",
            model_name,
            architecture,
            chat_style.display_name(),
            safe_context_limit,
            model_context_length,
            eos_ids
        );

        let engine = match architecture.as_str() {
            "gemma4" => ActiveEngine::Gemma4(Gemma4NativeEngine::from_gguf(&gguf)?),
            "qwen35" => ActiveEngine::Qwen35(Qwen35NativeEngine::from_gguf(&gguf)?),
            _ => ActiveEngine::Standard(StandardNativeEngine::from_gguf(&gguf, &architecture)?),
        };

        let variant_info = engine
            .variant_summary()
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("{} ({})", architecture, chat_style.display_name()));

        let mut sampler = SelfMadeSampler::new(
            299792458,
            default_temp.unwrap_or(0.7),
            default_top_p.unwrap_or(0.92),
        );
        if let Some(k) = default_top_k {
            sampler.top_k = k;
        }
        let governor = std::sync::Arc::new(crate::hardware::ResourceGovernor::new());

        Ok(Self {
            engine,
            tokenizer,
            sampler,
            architecture,
            model_name,
            variant_info,
            chat_style,
            default_temp,
            default_top_p,
            default_top_k,
            model_context_length,
            safe_context_limit,
            eos_ids,
            gemma4_end_channel_id,
            qwen_end_think_id,
            current_pos: 0,
            cached_tokens: Vec::new(),
            pending_token: None,
            stopped_at_limit: false,
            hit_context_limit: false,
            thought_guarded: false,
            in_open_gemma4_thought: false,
            last_stats: GenerationStats::default(),
            governor,
            last_dynamic_adjust: std::time::Instant::now() - std::time::Duration::from_secs(10),
        })
    }

    pub fn effective_context_limit(&self) -> usize {
        self.safe_context_limit
    }

    #[allow(dead_code)]
    pub fn current_kv_tokens(&self) -> usize {
        self.current_pos
    }

    pub fn last_stopped_at_limit(&self) -> bool {
        self.stopped_at_limit
    }

    pub fn last_hit_context_limit(&self) -> bool {
        self.hit_context_limit
    }

    #[allow(dead_code)]
    pub fn last_thought_guarded(&self) -> bool {
        self.thought_guarded
    }

    /// Beregner et trygt tak for antall resonnerings-tokens i Gemma 4 `<|channel>thought` slik at
    /// modellen ALDRI resonnerer seg forbi KV-/VRAM-grensen eller brenner opp hele svarbudsjettet.
    pub fn compute_gemma4_thought_budget(
        max_tokens: usize,
        current_pos: usize,
        effective_ctx: usize,
    ) -> usize {
        let answer_reserve = if max_tokens < 256 {
            (max_tokens / 2).max(48)
        } else {
            ((max_tokens * 35) / 100).clamp(128, 768)
        };
        let from_gen = max_tokens.saturating_sub(answer_reserve).min(2048);
        let ctx_headroom = effective_ctx
            .saturating_sub(current_pos)
            .saturating_sub(answer_reserve.max(192));
        from_gen.min(ctx_headroom).max(64)
    }

    pub fn set_sampling_extras(&mut self, top_k: usize, repeat_penalty: f32) {
        self.sampler.top_k = top_k;
        self.sampler.repeat_penalty = repeat_penalty;
    }

    pub fn reset_conversation_cache(&mut self) {
        self.engine.clear_state();
        self.cached_tokens.clear();
        self.current_pos = 0;
        self.pending_token = None;
        self.stopped_at_limit = false;
        self.hit_context_limit = false;
        self.thought_guarded = false;
        self.in_open_gemma4_thought = false;
    }

    fn check_and_adjust_placement(
        &mut self,
        snap: &crate::hardware::ResourceSnapshot,
    ) -> Option<String> {
        if self.last_dynamic_adjust.elapsed() >= std::time::Duration::from_secs(4) {
            self.last_dynamic_adjust = std::time::Instant::now();
            self.engine.dynamically_adjust_placement(snap)
        } else {
            None
        }
    }

    pub fn get_hybrid_status(&self) -> HybridStatus {
        self.engine.get_hybrid_status()
    }

    pub fn set_resource_governor(
        &mut self,
        governor: std::sync::Arc<crate::hardware::ResourceGovernor>,
    ) {
        self.governor = governor;
    }

    /// Prosesserer tokens i dynamiske del-batches tilpasset tilgjengelig RAM og GPU.
    /// Sender `compute_logits = false` på mellomliggende chunks (slik at Gemma 4 hopper over
    /// alle 20 delte KV-lag og alle modeller hopper over lm_head-matrisen på ikke-siste chunks!).
    fn prefill_tokens_chunked<S>(
        &mut self,
        tokens: &[u32],
        cancel_flag: Option<&AtomicBool>,
        on_status: &mut S,
    ) -> Result<Vec<f32>>
    where
        S: FnMut(&str),
    {
        if tokens.is_empty() {
            bail!("Ingen tokens å prosessere i prefill");
        }
        let ctx_limit = self.safe_context_limit;
        if self.current_pos.saturating_add(tokens.len()) >= ctx_limit {
            self.hit_context_limit = true;
            bail!(
                "Konteksten ({} tokens) overskrider trygg kontekstgrense ({} tokens). Start en ny tråd eller bruk «Fortsett der du slapp» med oppsummering.",
                self.current_pos.saturating_add(tokens.len()),
                ctx_limit
            );
        }
        let mut offset = 0usize;
        let mut last_logits = Vec::new();
        while offset < tokens.len() {
            let snap = self.governor.pace_and_recover(cancel_flag, &mut *on_status)?;
            if let Some(msg) = self.check_and_adjust_placement(&snap) {
                on_status(&msg);
            }
            let chunk_size = snap.prefill_chunk_size.max(1);
            let end = (offset + chunk_size).min(tokens.len());
            let is_last_chunk = end == tokens.len();

            if tokens.len() > 32 && offset > 0 {
                on_status(&format!(
                    "Prosesserer kontekst ({}/{} tokens) – {}...",
                    offset,
                    tokens.len(),
                    snap.status_badge()
                ));
            }

            let slice = &tokens[offset..end];
            let pos = self.current_pos;
            let engine_ref = &mut self.engine;
            last_logits = self.governor.run_in_optimal_pool(snap.level, || {
                engine_ref.forward(slice, pos, is_last_chunk, cancel_flag)
            })?;
            self.current_pos += slice.len();
            self.cached_tokens.extend_from_slice(slice);
            offset = end;
        }
        Ok(last_logits)
    }

    #[allow(dead_code)]
    pub fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<String> {
        self.generate_with_callback(
            "Du er en ekstremt kortfattet assistent. Svar kun med selve svaret på norsk i maksimalt 1–2 korte setninger uten innledning. Om ikke mulig, øk antall setninger med 1 inntil det gir mening.",
            true,
            prompt,
            max_tokens,
            0.7,
            0.9,
            None,
            |piece| {
                print!("{}", piece);
                let _ = std::io::stdout().flush();
                true
            },
        )
    }

    pub fn generate_with_callback<F>(
        &mut self,
        system_prompt: &str,
        disable_thinking: bool,
        prompt: &str,
        max_tokens: usize,
        temperature: f64,
        top_p: f64,
        cancel_flag: Option<&AtomicBool>,
        on_token: F,
    ) -> Result<String>
    where
        F: FnMut(&str) -> bool,
    {
        let msgs = vec![ChatMessage {
            role: "user".to_string(),
            content: prompt.to_string(),
        }];
        self.generate_messages_with_callback_and_status(
            system_prompt,
            disable_thinking,
            &msgs,
            max_tokens,
            temperature,
            top_p,
            cancel_flag,
            |_| {},
            on_token,
        )
    }

    /// Moderne fler-turs generering med automatisk modellspesifikk chat-mal (Gemma 4, Gemma 2/3,
    /// Llama 3, ChatML/Qwen, Phi-3/4, Mistral, DeepSeek), **Prefix KV-Cache Reuse**,
    /// Gemma 4 tenkekanal-formatering og sanntids tok/s-telemetri!
    pub fn generate_messages_with_callback_and_status<S, F>(
        &mut self,
        system_prompt: &str,
        disable_thinking: bool,
        messages: &[ChatMessage],
        max_tokens: usize,
        temperature: f64,
        top_p: f64,
        cancel_flag: Option<&AtomicBool>,
        mut on_status: S,
        mut on_token: F,
    ) -> Result<String>
    where
        S: FnMut(&str),
        F: FnMut(&str) -> bool,
    {
        crate::hardware::set_current_thread_priority_mode(0);
        self.sampler.temperature = temperature as f32;
        self.sampler.top_p = top_p as f32;
        self.pending_token = None;
        self.stopped_at_limit = false;
        self.hit_context_limit = false;
        self.thought_guarded = false;
        self.in_open_gemma4_thought = false;
        let effective_ctx = self.safe_context_limit;

        let sys_clean = if system_prompt.trim().is_empty() {
            "Du er en ekstremt kortfattet assistent. Svar kun med selve svaret på norsk i maksimalt 1–2 korte setninger uten innledning. Om ikke mulig, øk antall setninger med 1 inntil det gir mening."
        } else {
            system_prompt.trim()
        };

        let formatted_prompt = format_conversation(
            self.chat_style,
            &self.architecture,
            &self.model_name,
            sys_clean,
            messages,
            disable_thinking,
        );

        let tokens = self
            .tokenizer
            .encode(formatted_prompt, false)
            .map_err(|e| anyhow!("Tokeniseringsfeil: {}", e))?;

        let prompt_tokens = tokens.get_ids().to_vec();
        if prompt_tokens.is_empty() {
            return Ok(String::new());
        }
        if prompt_tokens.len().saturating_add(32) >= effective_ctx {
            self.hit_context_limit = true;
            self.stopped_at_limit = true;
            bail!(
                "Samtalekonteksten ({} tokens) er for nær trygg grense ({} tokens). Bruk oppsummering eller ny tråd for å fortsette trygt.",
                prompt_tokens.len(),
                effective_ctx
            );
        }

        // Prefix KV-Cache Reuse! Sammenlign med tidligere cached_tokens:
        // Hvis vi kan gjenbruke et prefiks, slipper vi å kjøre prefill på hele samtalehistorikken på nytt!
        let mut reuse_prefix = 0usize;
        if self.engine.supports_kv_truncate() && !self.cached_tokens.is_empty() {
            let max_match = self.cached_tokens.len().min(prompt_tokens.len());
            while reuse_prefix < max_match
                && self.cached_tokens[reuse_prefix] == prompt_tokens[reuse_prefix]
            {
                reuse_prefix += 1;
            }
            // Vi må alltid kjøre minst 1 token i forward for å få ferske logits for neste token
            if reuse_prefix == prompt_tokens.len() && reuse_prefix > 0 {
                reuse_prefix -= 1;
            }
        }

        if reuse_prefix > 0 {
            self.engine.truncate_kv_cache(reuse_prefix);
            self.cached_tokens.truncate(reuse_prefix);
            self.current_pos = reuse_prefix;
        } else {
            self.engine.clear_state();
            self.cached_tokens.clear();
            self.current_pos = 0;
        }

        let delta_prompt = &prompt_tokens[reuse_prefix..];
        let t_start = std::time::Instant::now();
        let eos_ids = self.eos_ids.clone();
        let gemma4_end_ch = self.gemma4_end_channel_id;
        let qwen_end_think = self.qwen_end_think_id;
        let mut in_gemma4_thought = self.chat_style == ChatTemplateStyle::Gemma4 && !disable_thinking;
        let mut emitted_thought_header = false;
        let mut thought_tokens_emitted = 0usize;
        let thought_budget = Self::compute_gemma4_thought_budget(
            max_tokens,
            prompt_tokens.len(),
            effective_ctx,
        );
        let mut in_xml_think = false;
        let mut xml_think_tokens = 0usize;

        let mut generated_tokens: Vec<u32> = Vec::with_capacity(max_tokens.min(1024));
        let mut decoder = FastIncrementalDecoder::new();

        // Dynamisk chunked prefill av nye prompt-tokens
        let mut logits = self.prefill_tokens_chunked(delta_prompt, cancel_flag, &mut on_status)?;
        let ttft_dur = t_start.elapsed();
        let ttft_ms = ttft_dur.as_secs_f64() * 1000.0;
        let prefill_tok_s = if ttft_dur.as_secs_f64() > 1e-6 {
            (delta_prompt.len() as f64) / ttft_dur.as_secs_f64()
        } else {
            0.0
        };

        self.last_stats = GenerationStats {
            prompt_tokens: prompt_tokens.len(),
            cached_prefix_tokens: reuse_prefix,
            generated_tokens: 0,
            ttft_ms,
            prefill_tok_s,
            decode_tok_s: 0.0,
        };

        let mut next_token = self
            .sampler
            .sample_with_history_mut(&mut logits, &generated_tokens);
        if eos_ids.contains(&next_token) {
            return Ok(String::new());
        }

        let t_decode_start = std::time::Instant::now();
        let mut visible_text = String::new();

        // Hjelpefunksjon for å håndtere Gemma 4 `<channel|>`-overgang fra tenking til endelig svar
        let mut emit_token_piece = |tok: u32,
                                    in_thought: &mut bool,
                                    dec: &mut FastIncrementalDecoder,
                                    tok_ref: &Tokenizer,
                                    vis: &mut String,
                                    cb: &mut F|
         -> Result<bool> {
            if Some(tok) == gemma4_end_ch && *in_thought {
                if let Ok(Some(rest)) = dec.finish(tok_ref) {
                    vis.push_str(&rest);
                    if !cb(&rest) {
                        return Ok(false);
                    }
                }
                *in_thought = false;
                if emitted_thought_header {
                    let sep = "\n---\n";
                    vis.push_str(sep);
                    if !cb(sep) {
                        return Ok(false);
                    }
                }
                return Ok(true);
            }
            if *in_thought && !emitted_thought_header {
                let hdr = "💭 Tenker:\n";
                emitted_thought_header = true;
                vis.push_str(hdr);
                if !cb(hdr) {
                    return Ok(false);
                }
            }
            if let Ok(Some(piece)) = dec.push_token(tok_ref, tok) {
                vis.push_str(&piece);
                if !cb(&piece) {
                    return Ok(false);
                }
            }
            Ok(true)
        };

        generated_tokens.push(next_token);
        self.pending_token = Some(next_token);
        if in_gemma4_thought && Some(next_token) != gemma4_end_ch {
            thought_tokens_emitted += 1;
        }
        if !emit_token_piece(
            next_token,
            &mut in_gemma4_thought,
            &mut decoder,
            &self.tokenizer,
            &mut visible_text,
            &mut on_token,
        )? {
            self.in_open_gemma4_thought = in_gemma4_thought;
            return Ok(visible_text);
        }

        let mut last_speed_report = std::time::Instant::now();
        let max_decode_steps = max_tokens.saturating_sub(1);

        for step_idx in 0..max_decode_steps {
            let snap = self.governor.pace_and_recover(cancel_flag, &mut on_status)?;
            if let Some(msg) = self.check_and_adjust_placement(&snap) {
                on_status(&msg);
            }
            if eos_ids.contains(&next_token) {
                self.pending_token = None;
                break;
            }
            // Hard kontekstgrense-vakt: stopp alltid ryddig FØR KV-cache kan krasje eller overskride VRAM/RAM!
            if self.current_pos.saturating_add(2) >= effective_ctx {
                self.stopped_at_limit = true;
                self.hit_context_limit = true;
                on_status("Nådde trygg kontekstgrense – avslutter svar ryddig.");
                break;
            }

            let tok_to_feed = self.pending_token.take().unwrap_or(next_token);

            // GEMMA 4 RESONNERINGSVAKT: Hvis modellen resonnerer for lenge inni `<|channel>thought`
            // uten å lukke med `<channel|>`, lukk tenkekanalen kontrollert slik at modellen skriver
            // det endelige svaret i stedet for å brenne opp VRAM/kontekst og krasje!
            let remaining_steps = max_decode_steps.saturating_sub(step_idx);
            let ctx_near_for_thought = self.current_pos.saturating_add(192) >= effective_ctx;
            let force_close_gemma4_thought = in_gemma4_thought
                && gemma4_end_ch.is_some()
                && (thought_tokens_emitted >= thought_budget
                    || ctx_near_for_thought
                    || (remaining_steps <= 96 && thought_tokens_emitted >= 64));

            if force_close_gemma4_thought {
                let end_ch_id = gemma4_end_ch.unwrap();
                if let Ok(Some(rest)) = decoder.finish(&self.tokenizer) {
                    visible_text.push_str(&rest);
                    if !on_token(&rest) {
                        self.in_open_gemma4_thought = false;
                        break;
                    }
                }
                in_gemma4_thought = false;
                self.thought_guarded = true;
                let notice = "\n[Resonneringsgrense nådd – skriver endelig svar]\n---\n";
                visible_text.push_str(notice);
                if !on_token(notice) {
                    break;
                }
                on_status("Gemma 4 resonneringsgrense nådd – går over til endelig svar...");

                // Mat siste tenke-token + `<channel|>` inn i KV-cachen i trygg rekkefølge
                let pos = self.current_pos;
                let pair = [tok_to_feed, end_ch_id];
                let engine_ref = &mut self.engine;
                let mut logits = self.governor.run_in_optimal_pool(snap.level, || {
                    engine_ref.forward(&pair, pos, true, cancel_flag)
                })?;
                self.current_pos += 2;
                self.cached_tokens.push(tok_to_feed);
                self.cached_tokens.push(end_ch_id);

                next_token = self
                    .sampler
                    .sample_with_history_mut(&mut logits, &generated_tokens);
                if eos_ids.contains(&next_token) {
                    self.pending_token = None;
                    break;
                }
                generated_tokens.push(next_token);
                self.pending_token = Some(next_token);
                if !emit_token_piece(
                    next_token,
                    &mut in_gemma4_thought,
                    &mut decoder,
                    &self.tokenizer,
                    &mut visible_text,
                    &mut on_token,
                )? {
                    break;
                }
                continue;
            }

            // Tilsvarende vakt for `<think>...</think>`-modeller (Qwen 3 / DeepSeek-R1)
            if in_xml_think
                && qwen_end_think.is_some()
                && (xml_think_tokens >= thought_budget || ctx_near_for_thought)
            {
                let end_th_id = qwen_end_think.unwrap();
                in_xml_think = false;
                self.thought_guarded = true;
                let notice = "\n</think>\n";
                visible_text.push_str(notice);
                if !on_token(notice) {
                    break;
                }
                let pos = self.current_pos;
                let pair = [tok_to_feed, end_th_id];
                let engine_ref = &mut self.engine;
                let mut logits = self.governor.run_in_optimal_pool(snap.level, || {
                    engine_ref.forward(&pair, pos, true, cancel_flag)
                })?;
                self.current_pos += 2;
                self.cached_tokens.push(tok_to_feed);
                self.cached_tokens.push(end_th_id);
                next_token = self
                    .sampler
                    .sample_with_history_mut(&mut logits, &generated_tokens);
                if eos_ids.contains(&next_token) {
                    self.pending_token = None;
                    break;
                }
                generated_tokens.push(next_token);
                self.pending_token = Some(next_token);
                if !emit_token_piece(
                    next_token,
                    &mut in_gemma4_thought,
                    &mut decoder,
                    &self.tokenizer,
                    &mut visible_text,
                    &mut on_token,
                )? {
                    break;
                }
                continue;
            }

            let pos = self.current_pos;
            let engine_ref = &mut self.engine;
            let sampler_ref = &mut self.sampler;
            next_token = self.governor.run_in_optimal_pool(snap.level, || {
                engine_ref.forward_and_sample_1tok(
                    tok_to_feed,
                    pos,
                    sampler_ref,
                    &generated_tokens,
                    cancel_flag,
                )
            })?;
            self.current_pos += 1;
            self.cached_tokens.push(tok_to_feed);

            if eos_ids.contains(&next_token) {
                self.pending_token = None;
                break;
            }

            generated_tokens.push(next_token);
            self.pending_token = Some(next_token);

            if in_gemma4_thought && Some(next_token) != gemma4_end_ch {
                thought_tokens_emitted += 1;
            }
            if !in_gemma4_thought {
                if !in_xml_think && visible_text.ends_with("<think>") {
                    in_xml_think = true;
                }
                if in_xml_think {
                    if Some(next_token) == qwen_end_think || visible_text.ends_with("</think>") {
                        in_xml_think = false;
                    } else {
                        xml_think_tokens += 1;
                    }
                }
            }

            if has_excessive_repetition(&generated_tokens) {
                break;
            }

            if !emit_token_piece(
                next_token,
                &mut in_gemma4_thought,
                &mut decoder,
                &self.tokenizer,
                &mut visible_text,
                &mut on_token,
            )? {
                break;
            }

            let decode_secs = t_decode_start.elapsed().as_secs_f64();
            let gen_n = generated_tokens.len();
            if decode_secs > 0.05 {
                self.last_stats.generated_tokens = gen_n;
                self.last_stats.decode_tok_s = (gen_n as f64) / decode_secs;
                if last_speed_report.elapsed() >= std::time::Duration::from_millis(250) {
                    on_status(&format!(
                        "Genererer svar... ({})",
                        self.last_stats.format_badge()
                    ));
                    last_speed_report = std::time::Instant::now();
                }
            }
        }

        self.in_open_gemma4_thought = in_gemma4_thought;

        if let Ok(Some(rest)) = decoder.finish(&self.tokenizer) {
            visible_text.push_str(&rest);
            let _ = on_token(&rest);
        }

        let decode_secs = t_decode_start.elapsed().as_secs_f64().max(1e-6);
        self.last_stats.generated_tokens = generated_tokens.len();
        self.last_stats.decode_tok_s = (generated_tokens.len() as f64) / decode_secs;

        if self.pending_token.is_some() {
            self.stopped_at_limit = true;
        }

        Ok(visible_text)
    }

    /// Gjenbruker eksisterende KV-cache / SSM-tilstand for å raskt fullføre avkuttede setninger
    /// og vurdere om svaret er godt nok – nå med støtte for ALLE chat-maler (inkl. Gemma 4)!
    pub fn evaluate_and_continue_with_callback<S, F>(
        &mut self,
        current_answer: &str,
        max_tokens: usize,
        temperature: f64,
        top_p: f64,
        cancel_flag: Option<&AtomicBool>,
        mut on_status: S,
        mut on_token: F,
    ) -> Result<String>
    where
        S: FnMut(&str),
        F: FnMut(&str) -> bool,
    {
        crate::hardware::set_current_thread_priority_mode(0);
        self.sampler.temperature = temperature as f32;
        self.sampler.top_p = top_p as f32;
        let eos_ids = self.eos_ids.clone();
        let effective_ctx = self.safe_context_limit;
        let mut accumulated_answer = current_answer.to_string();

        // Sikkerhetsvakt: aldri fortsett forbi trygg kontekstgrense (ellers risikerer vi OOM/krasj)
        if self.hit_context_limit || self.current_pos.saturating_add(96) >= effective_ctx {
            return Ok(accumulated_answer);
        }

        // Hurtigutgang: Hvis modellen stoppet naturlig på EOS og svaret IKKE er avkuttet,
        // unngå unødvendig ekstra genereringsrunde for raskest mulig svartid!
        if !self.stopped_at_limit && !looks_cut_off(&accumulated_answer) {
            return Ok(accumulated_answer);
        }

        // Steg 1: Hvis modellen traff maks-tokens midt i en setning (og ikke sitter fast inni åpen tenkekanal),
        // la den skrive ferdig den påbegynte setningen direkte fra eksisterende KV-posisjon uten avbrudd.
        if self.stopped_at_limit
            && !self.in_open_gemma4_thought
            && looks_cut_off(&accumulated_answer)
            && self.pending_token.is_some()
        {
            on_status("Fullfører påbegynt setning (gjenbruker KV-cache)...");
            let mut tail_tokens: Vec<u32> = Vec::new();
            let mut tail_decoder = FastIncrementalDecoder::new();
            let extra_budget = (max_tokens / 2).clamp(80, 260);

            for step in 0..extra_budget {
                if self.current_pos.saturating_add(2) >= effective_ctx {
                    self.hit_context_limit = true;
                    break;
                }
                let snap = self.governor.pace_and_recover(cancel_flag, &mut on_status)?;
                if let Some(msg) = self.check_and_adjust_placement(&snap) {
                    on_status(&msg);
                }
                let Some(tok_to_feed) = self.pending_token.take() else {
                    break;
                };
                let pos = self.current_pos;
                let engine_ref = &mut self.engine;
                let sampler_ref = &mut self.sampler;
                let next_token = self.governor.run_in_optimal_pool(snap.level, || {
                    engine_ref.forward_and_sample_1tok(
                        tok_to_feed,
                        pos,
                        sampler_ref,
                        &tail_tokens,
                        cancel_flag,
                    )
                })?;
                self.current_pos += 1;
                self.cached_tokens.push(tok_to_feed);

                if eos_ids.contains(&next_token) {
                    self.pending_token = None;
                    self.stopped_at_limit = false;
                    break;
                }
                tail_tokens.push(next_token);
                self.pending_token = Some(next_token);

                if has_excessive_repetition(&tail_tokens) {
                    break;
                }

                if let Ok(Some(piece)) = tail_decoder.push_token(&self.tokenizer, next_token) {
                    accumulated_answer.push_str(&piece);
                    if !on_token(&piece) {
                        return Ok(accumulated_answer);
                    }
                }

                if step >= 24 && !looks_cut_off(&accumulated_answer) {
                    self.stopped_at_limit = false;
                    break;
                }
            }

            if let Ok(Some(rest)) = tail_decoder.finish(&self.tokenizer) {
                accumulated_answer.push_str(&rest);
                let _ = on_token(&rest);
            }
        }

        // Steg 2: Hvis svaret fortsatt er avkuttet (og vi har trygg kontekstplass), be modellen
        // fortsette i sin egen chat-mal med TENKING DEAKTIVERT så den aldri starter en ny tenkespiral!
        if looks_cut_off(&accumulated_answer)
            && !self.hit_context_limit
            && self.current_pos.saturating_add(128) < effective_ctx
        {
            on_status("Svaret ble kuttet – fortsetter direkte fra hurtigbuffer...");
            let base_turn_prompt = format_followup_turn(
                self.chat_style,
                &self.architecture,
                &self.model_name,
                "Svaret ovenfor ble avbrutt før det var ferdig. Fortsett direkte der det sluttet, uten innledning og uten å gjenta noe.",
                true, // ALLTID disable_thinking = true i oppfølging for å hindre uendelig Gemma 4 tenkespiral!
            );
            let turn_prompt = if self.chat_style == ChatTemplateStyle::Gemma4
                && self.in_open_gemma4_thought
            {
                self.in_open_gemma4_thought = false;
                format!("<channel|>{}", base_turn_prompt)
            } else {
                base_turn_prompt
            };

            let encoded = self
                .tokenizer
                .encode(turn_prompt, false)
                .map_err(|e| anyhow!("Tokeniseringsfeil i vurdering: {}", e))?;
            let turn_ids = encoded.get_ids().to_vec();

            let mut delta_tokens: Vec<u32> = Vec::with_capacity(turn_ids.len() + 1);
            if let Some(unfed) = self.pending_token.take() {
                delta_tokens.push(unfed);
            }
            delta_tokens.extend_from_slice(&turn_ids);

            if self.current_pos.saturating_add(delta_tokens.len() + 32) >= effective_ctx {
                self.hit_context_limit = true;
                return Ok(accumulated_answer);
            }

            let mut logits = self.prefill_tokens_chunked(&delta_tokens, cancel_flag, &mut on_status)?;
            let mut next_token = self.sampler.sample_with_history_mut(&mut logits, &[]);
            if !eos_ids.contains(&next_token) {
                let mut round_tokens: Vec<u32> = vec![next_token];
                self.pending_token = Some(next_token);
                let mut eval_buffer = String::new();
                let mut streaming_started = false;
                let mut round_decoder = FastIncrementalDecoder::new();

                if let Ok(Some(piece)) = round_decoder.push_token(&self.tokenizer, next_token) {
                    eval_buffer.push_str(&piece);
                }

                let emit_separator = |acc: &mut String, cb: &mut F| -> bool {
                    if acc.is_empty() || acc.ends_with(char::is_whitespace) {
                        return true;
                    }
                    let sep = if looks_cut_off(acc) { " " } else { "\n\n" };
                    acc.push_str(sep);
                    cb(sep)
                };

                let round_budget = ((max_tokens * 3) / 4).clamp(160, 1024);
                for _ in 0..round_budget.saturating_sub(1) {
                    if self.current_pos.saturating_add(2) >= effective_ctx {
                        self.hit_context_limit = true;
                        break;
                    }
                    if !streaming_started {
                        match classify_eval_buffer(&eval_buffer) {
                            EvalDecision::Complete => {
                                self.pending_token = None;
                                self.stopped_at_limit = false;
                                break;
                            }
                            EvalDecision::ContinueWith(cleaned) => {
                                streaming_started = true;
                                if !emit_separator(&mut accumulated_answer, &mut on_token) {
                                    return Ok(accumulated_answer);
                                }
                                accumulated_answer.push_str(&cleaned);
                                if !on_token(&cleaned) {
                                    return Ok(accumulated_answer);
                                }
                            }
                            EvalDecision::NeedMoreTokens => {}
                        }
                    }

                    let snap = self.governor.pace_and_recover(cancel_flag, &mut on_status)?;
                    let tok_to_feed = self.pending_token.take().unwrap_or(next_token);
                    let pos = self.current_pos;
                    let engine_ref = &mut self.engine;
                    let sampler_ref = &mut self.sampler;
                    next_token = self.governor.run_in_optimal_pool(snap.level, || {
                        engine_ref.forward_and_sample_1tok(
                            tok_to_feed,
                            pos,
                            sampler_ref,
                            &round_tokens,
                            cancel_flag,
                        )
                    })?;
                    self.current_pos += 1;
                    self.cached_tokens.push(tok_to_feed);

                    if eos_ids.contains(&next_token) {
                        self.pending_token = None;
                        self.stopped_at_limit = false;
                        break;
                    }
                    round_tokens.push(next_token);
                    self.pending_token = Some(next_token);

                    if has_excessive_repetition(&round_tokens) {
                        break;
                    }

                    if let Ok(Some(piece)) = round_decoder.push_token(&self.tokenizer, next_token) {
                        if streaming_started {
                            accumulated_answer.push_str(&piece);
                            if !on_token(&piece) {
                                return Ok(accumulated_answer);
                            }
                        } else {
                            eval_buffer.push_str(&piece);
                        }
                    }
                }

                if let Ok(Some(rest)) = round_decoder.finish(&self.tokenizer) {
                    if streaming_started {
                        accumulated_answer.push_str(&rest);
                        let _ = on_token(&rest);
                    } else {
                        eval_buffer.push_str(&rest);
                    }
                }

                if !streaming_started {
                    let cleaned = strip_continuation_prefix(&eval_buffer);
                    if !cleaned.is_empty()
                        && !matches!(classify_eval_buffer(&eval_buffer), EvalDecision::Complete)
                    {
                        if emit_separator(&mut accumulated_answer, &mut on_token) {
                            accumulated_answer.push_str(cleaned);
                            let _ = on_token(cleaned);
                        }
                    }
                }
            }
        }

        Ok(accumulated_answer)
    }
}
