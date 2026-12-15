//! Native Rust ONNX Runtime dual-graph V9/V11 evaluator (`*_encoder.onnx` + `*_pointer.onnx`)
//! with dynamic `libonnxruntime.so*` auto-discovery, optional CUDA Execution Provider with
//! graceful CPU fallback, dynamic-batch GPU/CPU worker thread, zero-contention CPU session
//! pooling for Rayon, `UniformEvaluator`, temperature softmax, and V10 entropy-adaptive temperature.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::ffi::CString;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ndarray::{Array2, Array3};
use ort::environment::Environment;
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::session::{Session, SessionInputValue};
use ort::value::TensorRef;
use ort::AsPointer;
use serde::Deserialize;

use crate::types::{
    EncodedActions, EncodedState, EvalOutput, PolicyEvaluator, ACTION_DIM, BELIEF_DIM, DECK_DIM,
    ENTITY_DIM, GLOBAL_DIM, HAND_SEM_DIM, HISTORY_DIM, HISTORY_LEN, OPP_DIM, OPP_SLOTS,
};

const DEFAULT_ORT_BATCH_SIZE: usize = 32;
const DEFAULT_ORT_WAIT_US: u64 = 400;

/// Target ONNX Runtime execution provider selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OrtDevice {
    /// Use CUDA EP if `libonnxruntime_providers_cuda.*` is co-located with `libonnxruntime` and
    /// session initialization succeeds; otherwise fall back cleanly to CPU EP.
    #[default]
    Auto,
    /// Force `CPUExecutionProvider` (zero-contention per-worker session pool).
    Cpu,
    /// Attempt `CUDAExecutionProvider` (TF32 + dynamic batching), falling back to CPU EP on error.
    Cuda,
}

impl OrtDevice {
    pub fn as_str(&self) -> &'static str {
        match self {
            OrtDevice::Auto => "auto",
            OrtDevice::Cpu => "cpu",
            OrtDevice::Cuda => "cuda",
        }
    }
}

impl fmt::Display for OrtDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OrtDevice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(OrtDevice::Auto),
            "cpu" => Ok(OrtDevice::Cpu),
            "cuda" | "gpu" => Ok(OrtDevice::Cuda),
            other => Err(format!(
                "invalid ORT device '{other}' (expected 'auto', 'cpu', or 'cuda')"
            )),
        }
    }
}

/// Read default `OrtDevice` from `PHASE_AZ_ORT_DEVICE` or `ORT_DEVICE` (defaults to `Auto`).
pub fn env_ort_device() -> OrtDevice {
    for key in ["PHASE_AZ_ORT_DEVICE", "ORT_DEVICE"] {
        if let Ok(raw) = std::env::var(key) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                if let Ok(dev) = OrtDevice::from_str(trimmed) {
                    return dev;
                }
            }
        }
    }
    OrtDevice::Auto
}

/// Read default max dynamic batch size from `PHASE_AZ_ORT_BATCH_SIZE` (defaults to `32`).
pub fn env_ort_batch_size() -> usize {
    std::env::var("PHASE_AZ_ORT_BATCH_SIZE")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_ORT_BATCH_SIZE)
}

/// Read default dynamic-batch coalescing wait in microseconds from `PHASE_AZ_ORT_WAIT_US` (defaults to `400`).
pub fn env_ort_wait_us() -> u64 {
    std::env::var("PHASE_AZ_ORT_WAIT_US")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_ORT_WAIT_US)
}

fn env_force_batch() -> bool {
    std::env::var("PHASE_AZ_FORCE_BATCH")
        .ok()
        .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveEp {
    Cpu,
    Cuda,
}

impl ActiveEp {
    fn as_str(&self) -> &'static str {
        match self {
            ActiveEp::Cpu => "CPU",
            ActiveEp::Cuda => "CUDA",
        }
    }
}

#[derive(Clone)]
struct OrtRuntimeState {
    env: Environment,
    dylib_path: PathBuf,
}

static ORT_ENV: OnceLock<Result<OrtRuntimeState, String>> = OnceLock::new();

#[derive(Debug, Deserialize)]
struct OnnxManifest {
    #[serde(default)]
    format: String,
    encoder_onnx: String,
    pointer_onnx: String,
    #[serde(default = "default_global_dim")]
    global_dim: usize,
    #[serde(default = "default_opp_slots")]
    opp_slots: usize,
    #[serde(default = "default_opp_dim")]
    opp_dim: usize,
    #[serde(default = "default_entity_dim")]
    entity_dim: usize,
    #[serde(default = "default_action_dim")]
    action_dim: usize,
    #[serde(default)]
    deck_dim: usize,
    #[serde(default)]
    history_dim: usize,
    #[serde(default)]
    history_len: usize,
    #[serde(default)]
    has_belief_outputs: bool,
    #[serde(default)]
    has_val_std_output: bool,
    #[serde(default)]
    value_bins: usize,
    #[serde(default)]
    moe_token_level: bool,
}

fn default_global_dim() -> usize {
    GLOBAL_DIM
}
fn default_opp_slots() -> usize {
    OPP_SLOTS
}
fn default_opp_dim() -> usize {
    OPP_DIM
}
fn default_entity_dim() -> usize {
    ENTITY_DIM
}
fn default_action_dim() -> usize {
    ACTION_DIM
}

struct SessionPair {
    encoder: Session,
    pointer: Session,
}

#[derive(Debug, Clone, Copy)]
struct ModelDims {
    global_dim: usize,
    opp_slots: usize,
    opp_dim: usize,
    entity_dim: usize,
    action_dim: usize,
    deck_dim: usize,
    history_dim: usize,
    history_len: usize,
    use_self_deck: bool,
    use_history: bool,
    has_opp_belief_probs: bool,
    has_opp_hand_sem: bool,
    has_val_std: bool,
}

struct EvalRequest {
    state: EncodedState,
    actions: EncodedActions,
    reply: mpsc::SyncSender<Result<EvalOutput, String>>,
}

struct BatchQueueState {
    queue: VecDeque<EvalRequest>,
    shutdown: bool,
}

enum InferenceBackend {
    /// Zero-contention checkout pool of CPU `(encoder, pointer)` sessions for Rayon threads.
    CpuPool {
        env: Environment,
        encoder_bytes: Arc<Vec<u8>>,
        pointer_bytes: Arc<Vec<u8>>,
        pool: Mutex<Vec<SessionPair>>,
    },
    /// Single shared `(encoder, pointer)` session pair owned by one dedicated background thread
    /// that dynamically coalesces concurrent worker requests into batched GPU/CPU forward passes.
    BatchedWorker {
        queue: Arc<(Mutex<BatchQueueState>, Condvar)>,
        worker: Option<JoinHandle<()>>,
        max_batch_size: usize,
    },
}

/// Thread-safe native ONNX Runtime dual-graph V9/V11 Policy-Value evaluator.
///
/// Supports two execution backends behind the same `PolicyEvaluator` trait:
/// - **Dynamic-Batch Worker** (active when CUDA EP is enabled or `PHASE_AZ_FORCE_BATCH=1` with
///   `max_batch_size > 1`): owns ONE shared `(encoder, pointer)` session pair on a dedicated
///   background thread, coalescing concurrent Rayon worker calls into batched `B <= max_batch_size`
///   forward passes without duplicating VRAM across workers.
/// - **CPU Session Pool** (default on CPU-only machines): uses a zero-contention checkout pool
///   of `(encoder, pointer)` `Session` pairs built from cached ONNX bytes.
pub struct OnnxV9Evaluator {
    model_name: String,
    active_ep: ActiveEp,
    max_batch_size: usize,
    batch_wait_us: u64,
    backend: InferenceBackend,
    global_dim: usize,
    opp_slots: usize,
    opp_dim: usize,
    entity_dim: usize,
    action_dim: usize,
    deck_dim: usize,
    history_dim: usize,
    history_len: usize,
    use_self_deck: bool,
    use_history: bool,
    has_opp_belief_probs: bool,
    has_opp_hand_sem: bool,
    has_val_std: bool,
}

impl std::fmt::Debug for OnnxV9Evaluator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxV9Evaluator")
            .field("model_name", &self.model_name)
            .field("active_ep", &self.active_ep.as_str())
            .field("dynamic_batch", &self.is_dynamic_batch())
            .field("max_batch_size", &self.max_batch_size)
            .field("batch_wait_us", &self.batch_wait_us)
            .field("global_dim", &self.global_dim)
            .field("opp_dim", &self.opp_dim)
            .field("entity_dim", &self.entity_dim)
            .field("action_dim", &self.action_dim)
            .field("deck_dim", &self.deck_dim)
            .field("history_dim", &self.history_dim)
            .field("history_len", &self.history_len)
            .field("use_self_deck", &self.use_self_deck)
            .field("use_history", &self.use_history)
            .field("has_opp_belief_probs", &self.has_opp_belief_probs)
            .field("has_opp_hand_sem", &self.has_opp_hand_sem)
            .field("has_val_std", &self.has_val_std)
            .finish()
    }
}

impl Drop for OnnxV9Evaluator {
    fn drop(&mut self) {
        if let InferenceBackend::BatchedWorker { queue, worker, .. } = &mut self.backend {
            {
                let mut guard = match queue.0.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                guard.shutdown = true;
                queue.1.notify_all();
            }
            if let Some(handle) = worker.take() {
                let _ = handle.join();
            }
        }
    }
}

/// Auto-discover `libonnxruntime.so*` from explicit override, `ORT_DYLIB_PATH`, or Python's `onnxruntime`.
fn discover_ort_dylib(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!(
            "Explicit ORT dylib path does not exist: {}",
            p.display()
        ));
    }

    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_path.trim());
        if p.is_file() {
            return Ok(p);
        }
    }

    // Probe Python `onnxruntime/capi/{onnxruntime.dll,libonnxruntime*.dylib,libonnxruntime.so*}`
    for py in ["python3", "python"] {
        if let Ok(output) = Command::new(py)
            .args([
                "-c",
                "import os, sys, onnxruntime, pathlib; \
                 capi = pathlib.Path(onnxruntime.__file__).parent / 'capi'; \
                 pat = 'onnxruntime.dll' if os.name == 'nt' else ('libonnxruntime*.dylib' if sys.platform == 'darwin' else 'libonnxruntime.so*'); \
                 hits = sorted([p for p in capi.glob(pat) if 'providers' not in p.name], key=lambda x: len(x.name), reverse=True); \
                 print(hits[0] if hits else '')",
            ])
            .output()
        {
            if output.status.success() {
                let s = String::from_utf8_lossy(&output.stdout).trim().to_string();
                if !s.is_empty() {
                    let p = PathBuf::from(&s);
                    if p.is_file() {
                        return Ok(p);
                    }
                }
            }
        }
    }

    // Static fallback scan of common Linux / pyenv / Colab locations
    let static_dirs = [
        "/opt/pyenv/versions/3.12.16/lib/python3.12/site-packages/onnxruntime/capi",
        "/usr/local/lib/python3.12/dist-packages/onnxruntime/capi",
        "/usr/local/lib/python3.11/dist-packages/onnxruntime/capi",
        "/usr/local/lib/python3.10/dist-packages/onnxruntime/capi",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/local/lib",
        "/usr/lib",
    ];
    for dir in static_dirs {
        let d = Path::new(dir);
        if let Ok(entries) = fs::read_dir(d) {
            let mut candidates: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| {
                                n.starts_with("libonnxruntime.so") && !n.contains("providers")
                            })
                })
                .collect();
            candidates.sort();
            if let Some(best) = candidates.pop() {
                return Ok(best);
            }
        }
    }

    Err(
        "Could not locate libonnxruntime.so*; set ORT_DYLIB_PATH or install Python `onnxruntime`"
            .to_string(),
    )
}

fn has_cuda_provider_lib(dylib_path: &Path) -> bool {
    let Some(dir) = dylib_path.parent() else {
        return false;
    };
    let exact_names = [
        "libonnxruntime_providers_cuda.so",
        "onnxruntime_providers_cuda.dll",
        "libonnxruntime_providers_cuda.dylib",
    ];
    if exact_names.iter().any(|name| dir.join(name).is_file()) {
        return true;
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() {
                if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                    if name.contains("onnxruntime_providers_cuda") {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn get_or_init_ort_runtime(explicit_dylib: Option<&Path>) -> Result<OrtRuntimeState, String> {
    let res = ORT_ENV.get_or_init(|| {
        let dylib = discover_ort_dylib(explicit_dylib)?;
        let builder = ort::init_from(&dylib).map_err(|e| {
            format!(
                "Failed to load ONNX Runtime library from {}: {e}",
                dylib.display()
            )
        })?;
        let env = builder
            .build()
            .map_err(|e| format!("Failed to initialize ONNX Runtime environment: {e}"))?;
        Ok(OrtRuntimeState {
            env,
            dylib_path: dylib,
        })
    });
    res.clone()
}

/// Register `CUDAExecutionProvider` via the ONNX Runtime C API (`OrtCUDAProviderOptionsV2`)
/// with `device_id` and `use_tf32`, matching `ort::ep::CUDA::default().with_device_id(0).with_tf32(true)`
/// without requiring compile-time CUDA linkage or extra Cargo features.
fn append_cuda_ep(
    builder: &mut SessionBuilder,
    device_id: i32,
    use_tf32: bool,
) -> Result<(), String> {
    struct CudaOptsGuard(*mut ort::sys::OrtCUDAProviderOptionsV2);
    impl Drop for CudaOptsGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    (ort::api().ReleaseCUDAProviderOptions)(self.0);
                }
            }
        }
    }

    let api = ort::api();
    let mut raw_opts: *mut ort::sys::OrtCUDAProviderOptionsV2 = std::ptr::null_mut();
    unsafe {
        ort::Error::result_from_status((api.CreateCUDAProviderOptions)(&mut raw_opts))
            .map_err(|e| format!("CreateCUDAProviderOptions failed: {e}"))?;
    }
    if raw_opts.is_null() {
        return Err("CreateCUDAProviderOptions returned null options pointer".to_string());
    }
    let guard = CudaOptsGuard(raw_opts);

    let k_dev = CString::new("device_id").expect("static key has no NUL");
    let v_dev = CString::new(device_id.to_string()).expect("device_id has no NUL");
    let k_tf32 = CString::new("use_tf32").expect("static key has no NUL");
    let v_tf32 = CString::new(if use_tf32 { "1" } else { "0" }).expect("static val has no NUL");
    let keys = [k_dev.as_ptr(), k_tf32.as_ptr()];
    let vals = [v_dev.as_ptr(), v_tf32.as_ptr()];

    unsafe {
        ort::Error::result_from_status((api.UpdateCUDAProviderOptions)(
            guard.0,
            keys.as_ptr(),
            vals.as_ptr(),
            keys.len(),
        ))
        .map_err(|e| format!("UpdateCUDAProviderOptions failed: {e}"))?;

        ort::Error::result_from_status((api.SessionOptionsAppendExecutionProvider_CUDA_V2)(
            builder.ptr_mut(),
            guard.0,
        ))
        .map_err(|e| format!("SessionOptionsAppendExecutionProvider_CUDA_V2 failed: {e}"))?;
    }
    Ok(())
}

fn build_session(env: &Environment, bytes: &[u8]) -> Result<Session, String> {
    let mut builder = Session::builder(env)
        .map_err(|e| format!("Failed to create ORT SessionBuilder: {e}"))?;
    builder = builder
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("Failed to set ORT optimization level: {e}"))?;
    builder = builder
        .with_intra_threads(1)
        .map_err(|e| format!("Failed to set ORT intra_threads: {e}"))?;
    builder = builder
        .with_inter_threads(1)
        .map_err(|e| format!("Failed to set ORT inter_threads: {e}"))?;
    builder
        .commit_from_memory(bytes)
        .map_err(|e| format!("Failed to commit ONNX model from memory: {e}"))
}

fn build_session_cuda(env: &Environment, bytes: &[u8]) -> Result<Session, String> {
    let mut builder = Session::builder(env)
        .map_err(|e| format!("Failed to create ORT SessionBuilder: {e}"))?;
    builder = builder
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("Failed to set ORT optimization level: {e}"))?;
    builder = builder
        .with_intra_threads(1)
        .map_err(|e| format!("Failed to set ORT intra_threads: {e}"))?;
    builder = builder
        .with_inter_threads(1)
        .map_err(|e| format!("Failed to set ORT inter_threads: {e}"))?;
    append_cuda_ep(&mut builder, 0, true)?;
    builder = builder
        .with_execution_providers([ort::ep::CPU::default().with_arena_allocator(true).build()])
        .map_err(|e| format!("Failed to configure CPU fallback EP: {e}"))?;
    builder
        .commit_from_memory(bytes)
        .map_err(|e| format!("Failed to commit CUDA ONNX model from memory: {e}"))
}

fn build_session_pair_cpu(
    env: &Environment,
    encoder_bytes: &[u8],
    pointer_bytes: &[u8],
) -> Result<SessionPair, String> {
    let encoder = build_session(env, encoder_bytes)?;
    let pointer = build_session(env, pointer_bytes)?;
    Ok(SessionPair { encoder, pointer })
}

fn build_session_pair_cuda(
    env: &Environment,
    encoder_bytes: &[u8],
    pointer_bytes: &[u8],
) -> Result<SessionPair, String> {
    let encoder = build_session_cuda(env, encoder_bytes)?;
    let pointer = build_session_cuda(env, pointer_bytes)?;
    Ok(SessionPair { encoder, pointer })
}

fn spawn_batch_worker(
    mut pair: SessionPair,
    dims: ModelDims,
    queue: Arc<(Mutex<BatchQueueState>, Condvar)>,
    max_batch_size: usize,
    batch_wait_us: u64,
    model_name: String,
) -> Result<JoinHandle<()>, String> {
    let max_bs = max_batch_size.max(1);
    thread::Builder::new()
        .name(format!("ort-batch-{model_name}"))
        .spawn(move || {
            let mut batch: Vec<EvalRequest> = Vec::with_capacity(max_bs);
            let wait_dur = Duration::from_micros(batch_wait_us);

            loop {
                batch.clear();
                {
                    let mut guard = match queue.0.lock() {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    while guard.queue.is_empty() && !guard.shutdown {
                        guard = match queue.1.wait(guard) {
                            Ok(g) => g,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                    }
                    if guard.queue.is_empty() && guard.shutdown {
                        break;
                    }

                    // Dynamic batch coalescing window: wait up to `batch_wait_us` for additional
                    // concurrent worker requests until `queue.len() >= max_bs` or shutdown.
                    if max_bs > 1
                        && batch_wait_us > 0
                        && guard.queue.len() < max_bs
                        && !guard.shutdown
                    {
                        let deadline = Instant::now() + wait_dur;
                        while guard.queue.len() < max_bs && !guard.shutdown {
                            let rem = deadline.saturating_duration_since(Instant::now());
                            if rem.is_zero() {
                                break;
                            }
                            let (next_guard, timeout_res) = match queue.1.wait_timeout(guard, rem) {
                                Ok(res) => res,
                                Err(poisoned) => poisoned.into_inner(),
                            };
                            guard = next_guard;
                            if timeout_res.timed_out() {
                                break;
                            }
                        }
                    }

                    let take_n = guard.queue.len().min(max_bs);
                    for _ in 0..take_n {
                        if let Some(req) = guard.queue.pop_front() {
                            batch.push(req);
                        }
                    }
                } // Release queue lock before running ONNX inference.

                if batch.is_empty() {
                    continue;
                }

                let refs: Vec<(&EncodedState, &EncodedActions)> =
                    batch.iter().map(|r| (&r.state, &r.actions)).collect();
                let results = dims.run_sessions_batch(&mut pair, &refs);
                for (req, res) in batch.drain(..).zip(results) {
                    let _ = req.reply.send(res);
                }
            }
        })
        .map_err(|e| format!("Failed to spawn ORT dynamic-batch worker thread: {e}"))
}

impl OnnxV9Evaluator {
    /// Load a V9/V11 (or V5/V8) dual-graph ONNX bundle from its manifest JSON using environment
    /// defaults (`PHASE_AZ_ORT_DEVICE` / `ORT_DEVICE`, `PHASE_AZ_ORT_BATCH_SIZE`, `PHASE_AZ_ORT_WAIT_US`).
    pub fn load(manifest_json: &Path, ort_dylib: Option<&Path>) -> Result<Self, String> {
        Self::load_with_options(
            manifest_json,
            ort_dylib,
            env_ort_device(),
            env_ort_batch_size(),
        )
    }

    /// Load a V9/V11 (or V5/V8) dual-graph ONNX bundle with explicit execution provider preference
    /// and maximum dynamic batch size.
    pub fn load_with_options(
        manifest_json: &Path,
        ort_dylib: Option<&Path>,
        device: OrtDevice,
        max_batch_size: usize,
    ) -> Result<Self, String> {
        Self::load_with_full_options(
            manifest_json,
            ort_dylib,
            device,
            max_batch_size,
            env_ort_wait_us(),
            env_force_batch(),
        )
    }

    fn load_with_full_options(
        manifest_json: &Path,
        ort_dylib: Option<&Path>,
        device: OrtDevice,
        max_batch_size: usize,
        batch_wait_us: u64,
        force_batch: bool,
    ) -> Result<Self, String> {
        let raw = fs::read_to_string(manifest_json).map_err(|e| {
            format!(
                "Failed to read ONNX manifest {}: {e}",
                manifest_json.display()
            )
        })?;
        let manifest: OnnxManifest = serde_json::from_str(&raw).map_err(|e| {
            format!(
                "Failed to parse ONNX manifest {}: {e}",
                manifest_json.display()
            )
        })?;

        if !manifest.format.is_empty() && manifest.format != "alphazero_v5_onnx" {
            return Err(format!(
                "Unsupported ONNX manifest format '{}' (expected 'alphazero_v5_onnx')",
                manifest.format
            ));
        }

        let parent = manifest_json.parent().unwrap_or_else(|| Path::new("."));
        let enc_path = parent.join(&manifest.encoder_onnx);
        let ptr_path = parent.join(&manifest.pointer_onnx);

        let encoder_bytes = Arc::new(
            fs::read(&enc_path)
                .map_err(|e| format!("Failed to read encoder ONNX {}: {e}", enc_path.display()))?,
        );
        let pointer_bytes = Arc::new(
            fs::read(&ptr_path)
                .map_err(|e| format!("Failed to read pointer ONNX {}: {e}", ptr_path.display()))?,
        );

        let runtime = get_or_init_ort_runtime(ort_dylib)?;
        let env = runtime.env;

        let try_cuda = match device {
            OrtDevice::Cuda => true,
            OrtDevice::Auto => has_cuda_provider_lib(&runtime.dylib_path),
            OrtDevice::Cpu => false,
        };

        let (pair, active_ep) = if try_cuda {
            match build_session_pair_cuda(&env, &encoder_bytes, &pointer_bytes) {
                Ok(p) => (p, ActiveEp::Cuda),
                Err(err) => {
                    eprintln!(
                        "[phase-az] CUDA EP unavailable ({err}); falling back to CPUExecutionProvider"
                    );
                    (
                        build_session_pair_cpu(&env, &encoder_bytes, &pointer_bytes)?,
                        ActiveEp::Cpu,
                    )
                }
            }
        } else {
            (
                build_session_pair_cpu(&env, &encoder_bytes, &pointer_bytes)?,
                ActiveEp::Cpu,
            )
        };

        let use_self_deck = pair
            .encoder
            .inputs()
            .iter()
            .any(|inp| inp.name() == "self_deck");
        let use_history = pair
            .encoder
            .inputs()
            .iter()
            .any(|inp| inp.name() == "history");
        let has_opp_belief_probs = pair
            .encoder
            .outputs()
            .iter()
            .any(|out| out.name() == "opp_belief_probs");
        let has_opp_hand_sem = pair
            .encoder
            .outputs()
            .iter()
            .any(|out| out.name() == "opp_hand_sem");
        let has_val_std = pair
            .encoder
            .outputs()
            .iter()
            .any(|out| out.name() == "val_std");
        let history_dim = if manifest.history_dim > 0 {
            manifest.history_dim
        } else {
            HISTORY_DIM
        };
        let history_len = if manifest.history_len > 0 {
            manifest.history_len
        } else {
            HISTORY_LEN
        };
        let model_name = manifest_json
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("onnx_v9")
            .to_string();

        let dims = ModelDims {
            global_dim: manifest.global_dim.min(GLOBAL_DIM),
            opp_slots: manifest.opp_slots.min(OPP_SLOTS),
            opp_dim: manifest.opp_dim.min(OPP_DIM),
            entity_dim: manifest.entity_dim.min(ENTITY_DIM),
            action_dim: manifest.action_dim.min(ACTION_DIM),
            deck_dim: manifest.deck_dim.min(DECK_DIM),
            history_dim,
            history_len,
            use_self_deck,
            use_history,
            has_opp_belief_probs,
            has_opp_hand_sem,
            has_val_std,
        };

        let eff_max_batch = max_batch_size.max(1);
        let use_dynamic_batch =
            active_ep == ActiveEp::Cuda || (force_batch && eff_max_batch > 1);

        let backend = if use_dynamic_batch {
            let queue = Arc::new((
                Mutex::new(BatchQueueState {
                    queue: VecDeque::with_capacity(eff_max_batch * 2),
                    shutdown: false,
                }),
                Condvar::new(),
            ));
            let worker = spawn_batch_worker(
                pair,
                dims,
                Arc::clone(&queue),
                eff_max_batch,
                batch_wait_us,
                model_name.clone(),
            )?;
            InferenceBackend::BatchedWorker {
                queue,
                worker: Some(worker),
                max_batch_size: eff_max_batch,
            }
        } else {
            InferenceBackend::CpuPool {
                env,
                encoder_bytes,
                pointer_bytes,
                pool: Mutex::new(vec![pair]),
            }
        };

        let _manifest_meta = (
            manifest.has_belief_outputs,
            manifest.has_val_std_output,
            manifest.value_bins,
            manifest.moe_token_level,
        );
        println!(
            "[phase-az] loaded ONNX model '{}' | ep={} | dynamic_batch={} (max_bs={}, wait_us={}) | hist_len={} | belief_out={} | val_std_out={}",
            model_name,
            active_ep.as_str(),
            if use_dynamic_batch { "on" } else { "off" },
            if use_dynamic_batch { eff_max_batch } else { 1 },
            batch_wait_us,
            dims.history_len,
            dims.has_opp_belief_probs,
            dims.has_val_std,
        );

        Ok(Self {
            model_name,
            active_ep,
            max_batch_size: if use_dynamic_batch { eff_max_batch } else { 1 },
            batch_wait_us,
            backend,
            global_dim: dims.global_dim,
            opp_slots: dims.opp_slots,
            opp_dim: dims.opp_dim,
            entity_dim: dims.entity_dim,
            action_dim: dims.action_dim,
            deck_dim: dims.deck_dim,
            history_dim: dims.history_dim,
            history_len: dims.history_len,
            use_self_deck: dims.use_self_deck,
            use_history: dims.use_history,
            has_opp_belief_probs: dims.has_opp_belief_probs,
            has_opp_hand_sem: dims.has_opp_hand_sem,
            has_val_std: dims.has_val_std,
        })
    }

    pub fn active_ep_name(&self) -> &'static str {
        self.active_ep.as_str()
    }

    pub fn is_dynamic_batch(&self) -> bool {
        matches!(self.backend, InferenceBackend::BatchedWorker { .. })
    }

    pub fn max_batch_size(&self) -> usize {
        self.max_batch_size
    }

    pub fn history_len(&self) -> usize {
        self.history_len
    }

    pub fn has_belief_outputs(&self) -> bool {
        self.has_opp_belief_probs
    }

    pub fn has_hand_sem_outputs(&self) -> bool {
        self.has_opp_hand_sem
    }

    pub fn has_val_std_output(&self) -> bool {
        self.has_val_std
    }

    #[inline]
    fn dims(&self) -> ModelDims {
        ModelDims {
            global_dim: self.global_dim,
            opp_slots: self.opp_slots,
            opp_dim: self.opp_dim,
            entity_dim: self.entity_dim,
            action_dim: self.action_dim,
            deck_dim: self.deck_dim,
            history_dim: self.history_dim,
            history_len: self.history_len,
            use_self_deck: self.use_self_deck,
            use_history: self.use_history,
            has_opp_belief_probs: self.has_opp_belief_probs,
            has_opp_hand_sem: self.has_opp_hand_sem,
            has_val_std: self.has_val_std,
        }
    }

    fn evaluate_inner(&self, state: &EncodedState, actions: &EncodedActions) -> Result<EvalOutput, String> {
        match &self.backend {
            InferenceBackend::CpuPool {
                env,
                encoder_bytes,
                pointer_bytes,
                pool,
            } => {
                let mut pair = {
                    let existing = pool.lock().ok().and_then(|mut g| g.pop());
                    match existing {
                        Some(p) => p,
                        None => build_session_pair_cpu(env, encoder_bytes, pointer_bytes)?,
                    }
                };
                let res = self.dims().run_sessions(&mut pair, state, actions);
                if let Ok(mut guard) = pool.lock() {
                    guard.push(pair);
                }
                res
            }
            InferenceBackend::BatchedWorker {
                queue,
                max_batch_size,
                ..
            } => {
                let (tx, rx) = mpsc::sync_channel(1);
                {
                    let mut guard = queue
                        .0
                        .lock()
                        .map_err(|_| "ORT batch queue mutex poisoned".to_string())?;
                    if guard.shutdown {
                        return Err("OnnxV9Evaluator worker is shutting down".to_string());
                    }
                    guard.queue.push_back(EvalRequest {
                        state: state.clone(),
                        actions: actions.clone(),
                        reply: tx,
                    });
                    let qlen = guard.queue.len();
                    if qlen == 1 || qlen >= *max_batch_size {
                        queue.1.notify_one();
                    }
                }
                rx.recv()
                    .map_err(|_| "OnnxV9Evaluator batch worker exited unexpectedly".to_string())?
            }
        }
    }

    fn evaluate_batch_inner(
        &self,
        items: &[(&EncodedState, &EncodedActions)],
    ) -> Vec<Result<EvalOutput, String>> {
        if items.is_empty() {
            return Vec::new();
        }
        if items.len() == 1 {
            return vec![self.evaluate_inner(items[0].0, items[0].1)];
        }
        match &self.backend {
            InferenceBackend::CpuPool {
                env,
                encoder_bytes,
                pointer_bytes,
                pool,
            } => {
                let mut pair = match pool.lock().ok().and_then(|mut g| g.pop()) {
                    Some(p) => p,
                    None => match build_session_pair_cpu(env, encoder_bytes, pointer_bytes) {
                        Ok(p) => p,
                        Err(err) => return (0..items.len()).map(|_| Err(err.clone())).collect(),
                    },
                };
                let dims = self.dims();
                let mut out = Vec::with_capacity(items.len());
                for chunk in items.chunks(32) {
                    out.extend(dims.run_sessions_batch(&mut pair, chunk));
                }
                if let Ok(mut guard) = pool.lock() {
                    guard.push(pair);
                }
                out
            }
            InferenceBackend::BatchedWorker {
                queue,
                max_batch_size,
                ..
            } => {
                let mut receivers = Vec::with_capacity(items.len());
                {
                    let mut guard = match queue.0.lock() {
                        Ok(g) => g,
                        Err(_) => {
                            return (0..items.len())
                                .map(|_| Err("ORT batch queue mutex poisoned".to_string()))
                                .collect();
                        }
                    };
                    if guard.shutdown {
                        return (0..items.len())
                            .map(|_| Err("OnnxV9Evaluator worker is shutting down".to_string()))
                            .collect();
                    }
                    let was_empty = guard.queue.is_empty();
                    for &(state, actions) in items {
                        let (tx, rx) = mpsc::sync_channel(1);
                        guard.queue.push_back(EvalRequest {
                            state: state.clone(),
                            actions: actions.clone(),
                            reply: tx,
                        });
                        receivers.push(rx);
                    }
                    let qlen = guard.queue.len();
                    if was_empty || qlen >= *max_batch_size {
                        queue.1.notify_one();
                    }
                }
                receivers
                    .into_iter()
                    .map(|rx| {
                        rx.recv().unwrap_or_else(|_| {
                            Err("OnnxV9Evaluator batch worker exited unexpectedly".to_string())
                        })
                    })
                    .collect()
            }
        }
    }

    #[cfg(test)]
    fn run_sessions_batch(
        &self,
        pair: &mut SessionPair,
        reqs: &[(&EncodedState, &EncodedActions)],
    ) -> Vec<Result<EvalOutput, String>> {
        self.dims().run_sessions_batch(pair, reqs)
    }

    #[cfg(test)]
    fn run_sessions(
        &self,
        pair: &mut SessionPair,
        state: &EncodedState,
        actions: &EncodedActions,
    ) -> Result<EvalOutput, String> {
        self.dims().run_sessions(pair, state, actions)
    }
}

impl ModelDims {
    fn run_sessions(
        &self,
        pair: &mut SessionPair,
        state: &EncodedState,
        actions: &EncodedActions,
    ) -> Result<EvalOutput, String> {
        // --- Prepare Graph 1 (Encoder) inputs ---
        let global_arr = Array2::from_shape_vec(
            (1, self.global_dim),
            state.global[..self.global_dim].to_vec(),
        )
        .map_err(|e| format!("global_state shape error: {e}"))?;

        let mut opp_flat = Vec::with_capacity(self.opp_slots * self.opp_dim);
        for slot in 0..self.opp_slots {
            opp_flat.extend_from_slice(&state.opponents[slot][..self.opp_dim]);
        }
        let opp_arr = Array3::from_shape_vec((1, self.opp_slots, self.opp_dim), opp_flat)
            .map_err(|e| format!("opponents shape error: {e}"))?;

        let alive_arr = Array2::from_shape_vec((1, 4), state.seat_alive.to_vec())
            .map_err(|e| format!("seat_alive shape error: {e}"))?;

        let n_ent = state.entities.len().max(1);
        let mut ent_flat = Vec::with_capacity(n_ent * self.entity_dim);
        let mut emask_flat = Vec::with_capacity(n_ent);
        if state.entities.is_empty() {
            ent_flat.resize(self.entity_dim, 0.0);
            emask_flat.push(0.0);
        } else {
            for (i, row) in state.entities.iter().enumerate() {
                ent_flat.extend_from_slice(&row[..self.entity_dim]);
                emask_flat.push(state.entity_mask.get(i).copied().unwrap_or(1.0));
            }
        }
        let ent_arr = Array3::from_shape_vec((1, n_ent, self.entity_dim), ent_flat)
            .map_err(|e| format!("entities shape error: {e}"))?;
        let emask_arr = Array2::from_shape_vec((1, n_ent), emask_flat)
            .map_err(|e| format!("entity_mask shape error: {e}"))?;

        let deck_arr_opt = if self.use_self_deck {
            let d_dim = if self.deck_dim > 0 {
                self.deck_dim
            } else {
                DECK_DIM
            };
            Some(
                Array2::from_shape_vec((1, d_dim), state.self_deck[..d_dim].to_vec())
                    .map_err(|e| format!("self_deck shape error: {e}"))?,
            )
        } else {
            None
        };

        let hist_arrs_opt = if self.use_history {
            Some(build_history_tensors(
                state,
                self.history_dim,
                self.history_len,
            )?)
        } else {
            None
        };

        let mut enc_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::with_capacity(8);
        enc_inputs.push((
            Cow::Borrowed("global_state"),
            TensorRef::from_array_view(&global_arr)
                .map_err(|e| format!("global_state tensor: {e}"))?
                .into(),
        ));
        enc_inputs.push((
            Cow::Borrowed("opponents"),
            TensorRef::from_array_view(&opp_arr)
                .map_err(|e| format!("opponents tensor: {e}"))?
                .into(),
        ));
        enc_inputs.push((
            Cow::Borrowed("seat_alive"),
            TensorRef::from_array_view(&alive_arr)
                .map_err(|e| format!("seat_alive tensor: {e}"))?
                .into(),
        ));
        if let Some(ref deck_arr) = deck_arr_opt {
            enc_inputs.push((
                Cow::Borrowed("self_deck"),
                TensorRef::from_array_view(deck_arr)
                    .map_err(|e| format!("self_deck tensor: {e}"))?
                    .into(),
            ));
        }
        enc_inputs.push((
            Cow::Borrowed("entities"),
            TensorRef::from_array_view(&ent_arr)
                .map_err(|e| format!("entities tensor: {e}"))?
                .into(),
        ));
        enc_inputs.push((
            Cow::Borrowed("entity_mask"),
            TensorRef::from_array_view(&emask_arr)
                .map_err(|e| format!("entity_mask tensor: {e}"))?
                .into(),
        ));
        if let Some((ref hist_arr, ref hmask_arr)) = hist_arrs_opt {
            enc_inputs.push((
                Cow::Borrowed("history"),
                TensorRef::from_array_view(hist_arr)
                    .map_err(|e| format!("history tensor: {e}"))?
                    .into(),
            ));
            enc_inputs.push((
                Cow::Borrowed("history_mask"),
                TensorRef::from_array_view(hmask_arr)
                    .map_err(|e| format!("history_mask tensor: {e}"))?
                    .into(),
            ));
        }

        let enc_out = pair
            .encoder
            .run(enc_inputs)
            .map_err(|e| format!("Encoder ONNX inference failed: {e}"))?;

        // Extract value & 4-seat win probabilities
        let mut seat_win_probs = [0.0f32; 4];
        {
            let (_, swp_slice) = enc_out["seat_win_probs"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Extract seat_win_probs failed: {e}"))?;
            for i in 0..4.min(swp_slice.len()) {
                seat_win_probs[i] = swp_slice[i];
            }
        }
        let value = {
            let (_, val_slice) = enc_out["values"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Extract values failed: {e}"))?;
            val_slice.first().copied().unwrap_or(0.0)
        };

        // Optional V12 trailing encoder outputs: `opp_belief_probs` [1, 3, 10] & `opp_hand_sem` [1, 3, 32]
        let opp_belief_probs = if self.has_opp_belief_probs {
            if let Some(val) = enc_out.get("opp_belief_probs") {
                let (_, slice) = val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("Extract opp_belief_probs failed: {e}"))?;
                let slots = self.opp_slots.min(OPP_SLOTS);
                if slice.len() >= slots * BELIEF_DIM {
                    let mut arr = [[0.0f32; BELIEF_DIM]; OPP_SLOTS];
                    for slot in 0..slots {
                        let off = slot * BELIEF_DIM;
                        for k in 0..BELIEF_DIM {
                            let v = slice[off + k];
                            arr[slot][k] = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.5 };
                        }
                    }
                    Some(arr)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let opp_hand_sem = if self.has_opp_hand_sem {
            if let Some(val) = enc_out.get("opp_hand_sem") {
                let (_, slice) = val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("Extract opp_hand_sem failed: {e}"))?;
                let slots = self.opp_slots.min(OPP_SLOTS);
                if slice.len() >= slots * HAND_SEM_DIM {
                    let mut arr = [[0.0f32; HAND_SEM_DIM]; OPP_SLOTS];
                    for slot in 0..slots {
                        let off = slot * HAND_SEM_DIM;
                        for k in 0..HAND_SEM_DIM {
                            let v = slice[off + k];
                            arr[slot][k] = if v.is_finite() { v } else { 0.0 };
                        }
                    }
                    Some(arr)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // Optional V13 trailing encoder output: `val_std` [1, 4] (HL-Gauss distributional value std)
        let val_std = if self.has_val_std {
            if let Some(val) = enc_out.get("val_std") {
                let (_, slice) = val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("Extract val_std failed: {e}"))?;
                if slice.len() >= 4 {
                    let mut arr = [0.0f32; 4];
                    for i in 0..4 {
                        let v = slice[i];
                        arr[i] = if v.is_finite() { v.max(0.0) } else { 0.0 };
                    }
                    Some(arr)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let n_act = actions.actions.len();
        if n_act == 0 {
            return Ok(EvalOutput {
                logits: Vec::new(),
                probs: Vec::new(),
                value,
                seat_win_probs,
                opp_belief_probs,
                opp_hand_sem,
                val_std,
            });
        }

        // --- Prepare Graph 2 (Pointer) inputs (zero-copy borrow of Graph 1 hidden tensors!) ---
        let mut act_flat = Vec::with_capacity(n_act * self.action_dim);
        for row in &actions.actions {
            act_flat.extend_from_slice(&row[..self.action_dim]);
        }
        let act_arr = Array3::from_shape_vec((1, n_act, self.action_dim), act_flat)
            .map_err(|e| format!("actions shape error: {e}"))?;

        let offs_vec = if actions.offsets.len() == n_act {
            actions.offsets.clone()
        } else {
            vec![0.0f32; n_act]
        };
        let offs_arr = Array2::from_shape_vec((1, n_act), offs_vec)
            .map_err(|e| format!("offsets shape error: {e}"))?;

        let ts_vec = if actions.target_seats.len() == n_act {
            actions.target_seats.clone()
        } else {
            vec![-1i64; n_act]
        };
        let ts_arr = Array2::from_shape_vec((1, n_act), ts_vec)
            .map_err(|e| format!("target_seats shape error: {e}"))?;

        let te_vec = if actions.target_entities.len() == n_act {
            actions.target_entities.clone()
        } else {
            vec![-1i64; n_act]
        };
        let te_arr = Array2::from_shape_vec((1, n_act), te_vec)
            .map_err(|e| format!("target_entities shape error: {e}"))?;

        let amask_arr = Array2::from_shape_vec((1, n_act), vec![1.0f32; n_act])
            .map_err(|e| format!("action_mask shape error: {e}"))?;

        let ptr_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = vec![
            (Cow::Borrowed("seats"), (&enc_out["seats"]).into()),
            (Cow::Borrowed("table_ctx"), (&enc_out["table_ctx"]).into()),
            (Cow::Borrowed("ent_h"), (&enc_out["ent_h"]).into()),
            (Cow::Borrowed("ent_mean"), (&enc_out["ent_mean"]).into()),
            (
                Cow::Borrowed("entity_mask"),
                TensorRef::from_array_view(&emask_arr)
                    .map_err(|e| format!("ptr entity_mask tensor: {e}"))?
                    .into(),
            ),
            (Cow::Borrowed("ar_ctx"), (&enc_out["init_ar_ctx"]).into()),
            (
                Cow::Borrowed("actions"),
                TensorRef::from_array_view(&act_arr)
                    .map_err(|e| format!("actions tensor: {e}"))?
                    .into(),
            ),
            (
                Cow::Borrowed("offsets"),
                TensorRef::from_array_view(&offs_arr)
                    .map_err(|e| format!("offsets tensor: {e}"))?
                    .into(),
            ),
            (
                Cow::Borrowed("target_seats"),
                TensorRef::from_array_view(&ts_arr)
                    .map_err(|e| format!("target_seats tensor: {e}"))?
                    .into(),
            ),
            (
                Cow::Borrowed("target_entities"),
                TensorRef::from_array_view(&te_arr)
                    .map_err(|e| format!("target_entities tensor: {e}"))?
                    .into(),
            ),
            (
                Cow::Borrowed("action_mask"),
                TensorRef::from_array_view(&amask_arr)
                    .map_err(|e| format!("action_mask tensor: {e}"))?
                    .into(),
            ),
        ];

        let ptr_out = pair
            .pointer
            .run(ptr_inputs)
            .map_err(|e| format!("Pointer ONNX inference failed: {e}"))?;

        let (_, logits_slice) = ptr_out["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Extract logits failed: {e}"))?;
        let logits: Vec<f32> = logits_slice[..n_act.min(logits_slice.len())].to_vec();
        let probs = softmax_with_temp(&logits, 1.0);

        Ok(EvalOutput {
            logits,
            probs,
            value,
            seat_win_probs,
            opp_belief_probs,
            opp_hand_sem,
            val_std,
        })
    }

    /// Run a dynamically-padded batched forward pass (`B = reqs.len()`) through both the encoder
    /// and pointer ONNX graphs ONCE, producing outputs numerically identical to `B` single-item
    /// `run_sessions` calls (including mixed batches with variable `n_ent`, `n_act == 0` vs `> 0`,
    /// and variable `history` lengths).
    fn run_sessions_batch(
        &self,
        pair: &mut SessionPair,
        reqs: &[(&EncodedState, &EncodedActions)],
    ) -> Vec<Result<EvalOutput, String>> {
        if reqs.is_empty() {
            return Vec::new();
        }
        if reqs.len() == 1 {
            return vec![self.run_sessions(pair, reqs[0].0, reqs[0].1)];
        }
        match self.run_sessions_batch_inner(pair, reqs) {
            Ok(outputs) => outputs.into_iter().map(Ok).collect(),
            Err(err) => (0..reqs.len()).map(|_| Err(err.clone())).collect(),
        }
    }

    fn run_sessions_batch_inner(
        &self,
        pair: &mut SessionPair,
        reqs: &[(&EncodedState, &EncodedActions)],
    ) -> Result<Vec<EvalOutput>, String> {
        let bsz = reqs.len();

        // --- 1. Prepare batched Graph 1 (Encoder) inputs ---
        let mut global_flat = Vec::with_capacity(bsz * self.global_dim);
        let mut opp_flat = Vec::with_capacity(bsz * self.opp_slots * self.opp_dim);
        let mut alive_flat = Vec::with_capacity(bsz * 4);
        for &(state, _) in reqs {
            global_flat.extend_from_slice(&state.global[..self.global_dim]);
            for slot in 0..self.opp_slots {
                opp_flat.extend_from_slice(&state.opponents[slot][..self.opp_dim]);
            }
            alive_flat.extend_from_slice(&state.seat_alive);
        }

        let global_arr = Array2::from_shape_vec((bsz, self.global_dim), global_flat)
            .map_err(|e| format!("batched global_state shape error: {e}"))?;
        let opp_arr = Array3::from_shape_vec((bsz, self.opp_slots, self.opp_dim), opp_flat)
            .map_err(|e| format!("batched opponents shape error: {e}"))?;
        let alive_arr = Array2::from_shape_vec((bsz, 4), alive_flat)
            .map_err(|e| format!("batched seat_alive shape error: {e}"))?;

        let max_e = reqs
            .iter()
            .map(|(s, _)| s.entities.len())
            .max()
            .unwrap_or(0)
            .max(1);
        let mut ent_flat = vec![0.0f32; bsz * max_e * self.entity_dim];
        let mut emask_flat = vec![0.0f32; bsz * max_e];
        for (b, &(state, _)) in reqs.iter().enumerate() {
            let base_m = b * max_e;
            for (i, row) in state.entities.iter().enumerate() {
                let dst = (base_m + i) * self.entity_dim;
                ent_flat[dst..dst + self.entity_dim].copy_from_slice(&row[..self.entity_dim]);
                emask_flat[base_m + i] = state.entity_mask.get(i).copied().unwrap_or(1.0);
            }
        }
        let ent_arr = Array3::from_shape_vec((bsz, max_e, self.entity_dim), ent_flat)
            .map_err(|e| format!("batched entities shape error: {e}"))?;
        let emask_arr = Array2::from_shape_vec((bsz, max_e), emask_flat)
            .map_err(|e| format!("batched entity_mask shape error: {e}"))?;

        let deck_arr_opt = if self.use_self_deck {
            let d_dim = if self.deck_dim > 0 {
                self.deck_dim
            } else {
                DECK_DIM
            };
            let mut deck_flat = Vec::with_capacity(bsz * d_dim);
            for &(state, _) in reqs {
                deck_flat.extend_from_slice(&state.self_deck[..d_dim]);
            }
            Some(
                Array2::from_shape_vec((bsz, d_dim), deck_flat)
                    .map_err(|e| format!("batched self_deck shape error: {e}"))?,
            )
        } else {
            None
        };

        let hist_arrs_opt = if self.use_history {
            Some(build_history_tensors_batch(
                reqs,
                self.history_dim,
                self.history_len,
            )?)
        } else {
            None
        };

        let mut enc_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::with_capacity(8);
        enc_inputs.push((
            Cow::Borrowed("global_state"),
            TensorRef::from_array_view(&global_arr)
                .map_err(|e| format!("batched global_state tensor: {e}"))?
                .into(),
        ));
        enc_inputs.push((
            Cow::Borrowed("opponents"),
            TensorRef::from_array_view(&opp_arr)
                .map_err(|e| format!("batched opponents tensor: {e}"))?
                .into(),
        ));
        enc_inputs.push((
            Cow::Borrowed("seat_alive"),
            TensorRef::from_array_view(&alive_arr)
                .map_err(|e| format!("batched seat_alive tensor: {e}"))?
                .into(),
        ));
        if let Some(ref deck_arr) = deck_arr_opt {
            enc_inputs.push((
                Cow::Borrowed("self_deck"),
                TensorRef::from_array_view(deck_arr)
                    .map_err(|e| format!("batched self_deck tensor: {e}"))?
                    .into(),
            ));
        }
        enc_inputs.push((
            Cow::Borrowed("entities"),
            TensorRef::from_array_view(&ent_arr)
                .map_err(|e| format!("batched entities tensor: {e}"))?
                .into(),
        ));
        enc_inputs.push((
            Cow::Borrowed("entity_mask"),
            TensorRef::from_array_view(&emask_arr)
                .map_err(|e| format!("batched entity_mask tensor: {e}"))?
                .into(),
        ));
        if let Some((ref hist_arr, ref hmask_arr)) = hist_arrs_opt {
            enc_inputs.push((
                Cow::Borrowed("history"),
                TensorRef::from_array_view(hist_arr)
                    .map_err(|e| format!("batched history tensor: {e}"))?
                    .into(),
            ));
            enc_inputs.push((
                Cow::Borrowed("history_mask"),
                TensorRef::from_array_view(hmask_arr)
                    .map_err(|e| format!("batched history_mask tensor: {e}"))?
                    .into(),
            ));
        }

        let enc_out = pair
            .encoder
            .run(enc_inputs)
            .map_err(|e| format!("Batched Encoder ONNX inference failed: {e}"))?;

        let mut all_swp: Vec<[f32; 4]> = Vec::with_capacity(bsz);
        {
            let (_, swp_slice) = enc_out["seat_win_probs"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Extract batched seat_win_probs failed: {e}"))?;
            if swp_slice.len() < bsz * 4 {
                return Err(format!(
                    "batched seat_win_probs length {} < expected {}",
                    swp_slice.len(),
                    bsz * 4
                ));
            }
            for b in 0..bsz {
                let off = b * 4;
                all_swp.push([
                    swp_slice[off],
                    swp_slice[off + 1],
                    swp_slice[off + 2],
                    swp_slice[off + 3],
                ]);
            }
        }
        let all_vals: Vec<f32> = {
            let (_, val_slice) = enc_out["values"]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("Extract batched values failed: {e}"))?;
            if val_slice.len() < bsz {
                return Err(format!(
                    "batched values length {} < expected {}",
                    val_slice.len(),
                    bsz
                ));
            }
            val_slice[..bsz].to_vec()
        };

        // Optional V12 batched trailing encoder outputs: `opp_belief_probs` [B, 3, 10] & `opp_hand_sem` [B, 3, 32]
        let all_opp_belief: Option<Vec<[[f32; BELIEF_DIM]; OPP_SLOTS]>> = if self.has_opp_belief_probs {
            if let Some(val) = enc_out.get("opp_belief_probs") {
                let (_, slice) = val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("Extract batched opp_belief_probs failed: {e}"))?;
                let slots = self.opp_slots.min(OPP_SLOTS);
                let per_item = slots * BELIEF_DIM;
                if slice.len() >= bsz * per_item {
                    let mut out_vec = Vec::with_capacity(bsz);
                    for b in 0..bsz {
                        let mut arr = [[0.0f32; BELIEF_DIM]; OPP_SLOTS];
                        let base = b * per_item;
                        for slot in 0..slots {
                            let off = base + slot * BELIEF_DIM;
                            for k in 0..BELIEF_DIM {
                                let v = slice[off + k];
                                arr[slot][k] = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.5 };
                            }
                        }
                        out_vec.push(arr);
                    }
                    Some(out_vec)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let all_opp_hand_sem: Option<Vec<[[f32; HAND_SEM_DIM]; OPP_SLOTS]>> = if self.has_opp_hand_sem {
            if let Some(val) = enc_out.get("opp_hand_sem") {
                let (_, slice) = val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("Extract batched opp_hand_sem failed: {e}"))?;
                let slots = self.opp_slots.min(OPP_SLOTS);
                let per_item = slots * HAND_SEM_DIM;
                if slice.len() >= bsz * per_item {
                    let mut out_vec = Vec::with_capacity(bsz);
                    for b in 0..bsz {
                        let mut arr = [[0.0f32; HAND_SEM_DIM]; OPP_SLOTS];
                        let base = b * per_item;
                        for slot in 0..slots {
                            let off = base + slot * HAND_SEM_DIM;
                            for k in 0..HAND_SEM_DIM {
                                let v = slice[off + k];
                                arr[slot][k] = if v.is_finite() { v } else { 0.0 };
                            }
                        }
                        out_vec.push(arr);
                    }
                    Some(out_vec)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        // Optional V13 batched trailing encoder output: `val_std` [B, 4]
        let all_val_std: Option<Vec<[f32; 4]>> = if self.has_val_std {
            if let Some(val) = enc_out.get("val_std") {
                let (_, slice) = val
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("Extract batched val_std failed: {e}"))?;
                if slice.len() >= bsz * 4 {
                    let mut out_vec = Vec::with_capacity(bsz);
                    for b in 0..bsz {
                        let off = b * 4;
                        let mut arr = [0.0f32; 4];
                        for i in 0..4 {
                            let v = slice[off + i];
                            arr[i] = if v.is_finite() { v.max(0.0) } else { 0.0 };
                        }
                        out_vec.push(arr);
                    }
                    Some(out_vec)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let max_a = reqs
            .iter()
            .map(|(_, a)| a.actions.len())
            .max()
            .unwrap_or(0);
        if max_a == 0 {
            return Ok((0..bsz)
                .map(|b| EvalOutput {
                    logits: Vec::new(),
                    probs: Vec::new(),
                    value: all_vals[b],
                    seat_win_probs: all_swp[b],
                    opp_belief_probs: all_opp_belief.as_ref().map(|v| v[b]),
                    opp_hand_sem: all_opp_hand_sem.as_ref().map(|v| v[b]),
                    val_std: all_val_std.as_ref().map(|v| v[b]),
                })
                .collect());
        }

        // --- 2. Prepare batched Graph 2 (Pointer) inputs ---
        let mut act_flat = vec![0.0f32; bsz * max_a * self.action_dim];
        let mut offs_flat = vec![0.0f32; bsz * max_a];
        let mut ts_flat = vec![-1i64; bsz * max_a];
        let mut te_flat = vec![-1i64; bsz * max_a];
        let mut amask_flat = vec![0.0f32; bsz * max_a];

        for (b, &(_, actions)) in reqs.iter().enumerate() {
            let n_act = actions.actions.len();
            if n_act == 0 {
                continue;
            }
            let base_a = b * max_a;
            let has_offs = actions.offsets.len() == n_act;
            let has_ts = actions.target_seats.len() == n_act;
            let has_te = actions.target_entities.len() == n_act;
            for (i, row) in actions.actions.iter().enumerate() {
                let dst = (base_a + i) * self.action_dim;
                act_flat[dst..dst + self.action_dim].copy_from_slice(&row[..self.action_dim]);
                if has_offs {
                    offs_flat[base_a + i] = actions.offsets[i];
                }
                if has_ts {
                    ts_flat[base_a + i] = actions.target_seats[i];
                }
                if has_te {
                    te_flat[base_a + i] = actions.target_entities[i];
                }
                amask_flat[base_a + i] = 1.0;
            }
        }

        let act_arr = Array3::from_shape_vec((bsz, max_a, self.action_dim), act_flat)
            .map_err(|e| format!("batched actions shape error: {e}"))?;
        let offs_arr = Array2::from_shape_vec((bsz, max_a), offs_flat)
            .map_err(|e| format!("batched offsets shape error: {e}"))?;
        let ts_arr = Array2::from_shape_vec((bsz, max_a), ts_flat)
            .map_err(|e| format!("batched target_seats shape error: {e}"))?;
        let te_arr = Array2::from_shape_vec((bsz, max_a), te_flat)
            .map_err(|e| format!("batched target_entities shape error: {e}"))?;
        let amask_arr = Array2::from_shape_vec((bsz, max_a), amask_flat)
            .map_err(|e| format!("batched action_mask shape error: {e}"))?;

        let ptr_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = vec![
            (Cow::Borrowed("seats"), (&enc_out["seats"]).into()),
            (Cow::Borrowed("table_ctx"), (&enc_out["table_ctx"]).into()),
            (Cow::Borrowed("ent_h"), (&enc_out["ent_h"]).into()),
            (Cow::Borrowed("ent_mean"), (&enc_out["ent_mean"]).into()),
            (
                Cow::Borrowed("entity_mask"),
                TensorRef::from_array_view(&emask_arr)
                    .map_err(|e| format!("batched ptr entity_mask tensor: {e}"))?
                    .into(),
            ),
            (Cow::Borrowed("ar_ctx"), (&enc_out["init_ar_ctx"]).into()),
            (
                Cow::Borrowed("actions"),
                TensorRef::from_array_view(&act_arr)
                    .map_err(|e| format!("batched actions tensor: {e}"))?
                    .into(),
            ),
            (
                Cow::Borrowed("offsets"),
                TensorRef::from_array_view(&offs_arr)
                    .map_err(|e| format!("batched offsets tensor: {e}"))?
                    .into(),
            ),
            (
                Cow::Borrowed("target_seats"),
                TensorRef::from_array_view(&ts_arr)
                    .map_err(|e| format!("batched target_seats tensor: {e}"))?
                    .into(),
            ),
            (
                Cow::Borrowed("target_entities"),
                TensorRef::from_array_view(&te_arr)
                    .map_err(|e| format!("batched target_entities tensor: {e}"))?
                    .into(),
            ),
            (
                Cow::Borrowed("action_mask"),
                TensorRef::from_array_view(&amask_arr)
                    .map_err(|e| format!("batched action_mask tensor: {e}"))?
                    .into(),
            ),
        ];

        let ptr_out = pair
            .pointer
            .run(ptr_inputs)
            .map_err(|e| format!("Batched Pointer ONNX inference failed: {e}"))?;

        let (_, logits_slice) = ptr_out["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Extract batched logits failed: {e}"))?;
        if logits_slice.len() < bsz * max_a {
            return Err(format!(
                "batched logits length {} < expected {}",
                logits_slice.len(),
                bsz * max_a
            ));
        }

        let mut outputs = Vec::with_capacity(bsz);
        for (b, &(_, actions)) in reqs.iter().enumerate() {
            let n_act = actions.actions.len();
            let (logits, probs) = if n_act == 0 {
                (Vec::new(), Vec::new())
            } else {
                let row_start = b * max_a;
                let row_logits = logits_slice[row_start..row_start + n_act].to_vec();
                let row_probs = softmax_with_temp(&row_logits, 1.0);
                (row_logits, row_probs)
            };
            outputs.push(EvalOutput {
                logits,
                probs,
                value: all_vals[b],
                seat_win_probs: all_swp[b],
                opp_belief_probs: all_opp_belief.as_ref().map(|v| v[b]),
                opp_hand_sem: all_opp_hand_sem.as_ref().map(|v| v[b]),
                val_std: all_val_std.as_ref().map(|v| v[b]),
            });
        }
        Ok(outputs)
    }
}

/// Build V11 ONNX encoder `history` `[1, H, history_dim]` and `history_mask` `[1, H]` tensors
/// from `EncodedState`, clamping/zero-padding each row to `history_dim` and ensuring `H >= 1`.
fn build_history_tensors(
    state: &EncodedState,
    history_dim: usize,
    history_len: usize,
) -> Result<(Array3<f32>, Array2<f32>), String> {
    let h_dim = history_dim.max(1);
    let h_cap = if history_len > 0 {
        history_len
    } else {
        HISTORY_LEN
    };
    let n_hist = state.history.len().min(h_cap).max(1);
    let mut hist_flat = Vec::with_capacity(n_hist * h_dim);
    let mut hmask_flat = Vec::with_capacity(n_hist);
    if state.history.is_empty() {
        hist_flat.resize(h_dim, 0.0);
        hmask_flat.push(0.0);
    } else {
        let copy_len = HISTORY_DIM.min(h_dim);
        for (i, row) in state.history.iter().take(n_hist).enumerate() {
            hist_flat.extend_from_slice(&row[..copy_len]);
            if h_dim > copy_len {
                hist_flat.resize(hist_flat.len() + (h_dim - copy_len), 0.0);
            }
            hmask_flat.push(state.history_mask.get(i).copied().unwrap_or(1.0));
        }
    }
    let hist_arr = Array3::from_shape_vec((1, n_hist, h_dim), hist_flat)
        .map_err(|e| format!("history shape error: {e}"))?;
    let hmask_arr = Array2::from_shape_vec((1, n_hist), hmask_flat)
        .map_err(|e| format!("history_mask shape error: {e}"))?;
    Ok((hist_arr, hmask_arr))
}

/// Build dynamically-padded batched V11 `history` `[B, max_H, history_dim]` and `history_mask` `[B, max_H]` tensors.
fn build_history_tensors_batch(
    reqs: &[(&EncodedState, &EncodedActions)],
    history_dim: usize,
    history_len: usize,
) -> Result<(Array3<f32>, Array2<f32>), String> {
    let bsz = reqs.len();
    let h_dim = history_dim.max(1);
    let h_cap = if history_len > 0 {
        history_len
    } else {
        HISTORY_LEN
    };
    let max_h = reqs
        .iter()
        .map(|(s, _)| s.history.len().min(h_cap))
        .max()
        .unwrap_or(0)
        .max(1);
    let mut hist_flat = vec![0.0f32; bsz * max_h * h_dim];
    let mut hmask_flat = vec![0.0f32; bsz * max_h];
    let copy_len = HISTORY_DIM.min(h_dim);

    for (b, &(state, _)) in reqs.iter().enumerate() {
        let base_m = b * max_h;
        for (i, row) in state.history.iter().take(h_cap).enumerate() {
            let dst = (base_m + i) * h_dim;
            hist_flat[dst..dst + copy_len].copy_from_slice(&row[..copy_len]);
            hmask_flat[base_m + i] = state.history_mask.get(i).copied().unwrap_or(1.0);
        }
    }

    let hist_arr = Array3::from_shape_vec((bsz, max_h, h_dim), hist_flat)
        .map_err(|e| format!("batched history shape error: {e}"))?;
    let hmask_arr = Array2::from_shape_vec((bsz, max_h), hmask_flat)
        .map_err(|e| format!("batched history_mask shape error: {e}"))?;
    Ok((hist_arr, hmask_arr))
}

impl PolicyEvaluator for OnnxV9Evaluator {
    fn evaluate(&self, state: &EncodedState, actions: &EncodedActions) -> EvalOutput {
        match self.evaluate_inner(state, actions) {
            Ok(out) => out,
            Err(err) => {
                eprintln!("[phase-az::OnnxV9Evaluator] inference error: {err}");
                UniformEvaluator::new().evaluate(state, actions)
            }
        }
    }

    fn evaluate_batch(&self, items: &[(&EncodedState, &EncodedActions)]) -> Vec<EvalOutput> {
        let results = self.evaluate_batch_inner(items);
        results
            .into_iter()
            .zip(items.iter())
            .map(|(res, &(state, actions))| match res {
                Ok(out) => out,
                Err(err) => {
                    eprintln!("[phase-az::OnnxV9Evaluator] batched inference error: {err}");
                    UniformEvaluator::new().evaluate(state, actions)
                }
            })
            .collect()
    }

    fn history_len(&self) -> usize {
        self.history_len
    }

    fn name(&self) -> &str {
        &self.model_name
    }
}

/// Stateless uniform baseline evaluator (0.0 logits, uniform probabilities, 1/N win probs).
#[derive(Debug, Clone, Default)]
pub struct UniformEvaluator;

impl UniformEvaluator {
    pub fn new() -> Self {
        Self
    }
}

impl PolicyEvaluator for UniformEvaluator {
    fn evaluate(&self, state: &EncodedState, actions: &EncodedActions) -> EvalOutput {
        let n = actions.actions.len();
        let logits = vec![0.0f32; n];
        let probs = if n > 0 {
            vec![1.0f32 / (n as f32); n]
        } else {
            Vec::new()
        };

        let alive_cnt: f32 = state.seat_alive.iter().filter(|&&a| a > 0.5).count() as f32;
        let mut seat_win_probs = [0.0f32; 4];
        if alive_cnt > 0.0 {
            for i in 0..4 {
                if state.seat_alive[i] > 0.5 {
                    seat_win_probs[i] = 1.0 / alive_cnt;
                }
            }
        } else {
            seat_win_probs[0] = 1.0;
        }
        let value = 2.0 * seat_win_probs[0] - 1.0;

        EvalOutput {
            logits,
            probs,
            value,
            seat_win_probs,
            opp_belief_probs: None,
            opp_hand_sem: None,
            val_std: None,
        }
    }

    fn name(&self) -> &str {
        "uniform"
    }
}

/// Numerically stable temperature-scaled softmax over `logits`.
///
/// - For `temp <= 1e-6`, places probability mass on the argmax entry (greedy limit).
/// - For empty `logits`, returns an empty vector.
/// - Guards against non-finite logits by falling back to a uniform distribution.
pub fn softmax_with_temp(logits: &[f32], temp: f32) -> Vec<f32> {
    let n = logits.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![1.0];
    }

    if temp <= 1e-6 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        let mut out = vec![0.0f32; n];
        out[best_idx] = 1.0;
        return out;
    }

    let inv_t = 1.0f64 / (temp as f64);
    let mut max_v = f64::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() {
            let scaled = (v as f64) * inv_t;
            if scaled > max_v {
                max_v = scaled;
            }
        }
    }
    if !max_v.is_finite() {
        return vec![1.0 / (n as f32); n];
    }

    let mut exps = Vec::with_capacity(n);
    let mut sum = 0.0f64;
    for &v in logits {
        let e = if v.is_finite() {
            (((v as f64) * inv_t) - max_v).exp()
        } else {
            0.0
        };
        exps.push(e);
        sum += e;
    }

    if sum <= 0.0 || !sum.is_finite() {
        return vec![1.0 / (n as f32); n];
    }

    exps.into_iter().map(|e| (e / sum) as f32).collect()
}

/// V10 entropy-adaptive exploration temperature:
/// `temp_min + (temp_max - temp_min) * (H(p) / ln 2)` where `H(p)` is binary Shannon entropy
/// of `seat0_win_prob`.
///
/// Peaks at `temp_max` when `p = 0.5` (uncertain position) and decays smoothly toward `temp_min`
/// as `p -> 0` or `p -> 1` (decided position).
pub fn entropy_adaptive_temp(seat0_win_prob: f32, temp_min: f32, temp_max: f32) -> f32 {
    if !seat0_win_prob.is_finite() {
        return temp_max;
    }
    let p = (seat0_win_prob as f64).clamp(1e-7, 1.0 - 1e-7);
    let h = -(p * p.ln() + (1.0 - p) * (1.0 - p).ln());
    let norm_h = (h / std::f64::consts::LN_2).clamp(0.0, 1.0) as f32;
    temp_min + (temp_max - temp_min) * norm_h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decks::{build_match_state, load_dck_file};
    use crate::features::{
        compute_state_snapshot, encode_actions, encode_privileged_labels, encode_state,
        evaluate_mulligan_t3_health, OracleTextTable,
    };
    use engine::ai_support::candidate_actions;
    use engine::database::CardDatabase;
    use engine::types::game_state::WaitingFor;
    use engine::types::player::PlayerId;
    use rayon::prelude::*;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("rust/")
            .parent()
            .expect("repo root")
            .to_path_buf()
    }

    fn load_shared_db() -> &'static CardDatabase {
        static DB: OnceLock<CardDatabase> = OnceLock::new();
        DB.get_or_init(|| {
            let path = repo_root().join(".runtime/phase/client/public/card-data.json");
            CardDatabase::from_export(&path).expect("load card-data.json")
        })
    }

    fn load_shared_oracle() -> &'static OracleTextTable {
        static ORACLE: OnceLock<OracleTextTable> = OnceLock::new();
        ORACLE.get_or_init(|| {
            let path = repo_root().join("checkpoints/oracle_text_dense32_int8.bin");
            OracleTextTable::load(&path).expect("load oracle_text_dense32_int8.bin")
        })
    }

    #[test]
    fn test_all_16_pioneer_decks_load_and_init_match() {
        let db = load_shared_db();
        let oracle = load_shared_oracle();
        assert!(oracle.len() > 30_000, "expected >30k dense oracle rows");

        let pioneer_dir = repo_root().join("decks/pioneer");
        let mut dck_paths: Vec<PathBuf> = fs::read_dir(&pioneer_dir)
            .expect("read decks/pioneer")
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("dck"))
            .collect();
        dck_paths.sort();
        assert_eq!(dck_paths.len(), 16, "expected exactly 16 Pioneer decks");

        let mut loaded = Vec::with_capacity(16);
        for path in &dck_paths {
            let deck = load_dck_file(path, db, Some(oracle))
                .unwrap_or_else(|e| panic!("Failed to load {}: {e}", path.display()));
            let total_cards: u32 = deck.mainboard.iter().map(|(_, c)| *c).sum();
            assert_eq!(
                total_cards, 60,
                "Pioneer deck {} expected 60 cards, got {total_cards}",
                deck.name
            );
            assert!(
                deck.deck_profile[1] > 0.25 && deck.deck_profile[1] < 0.55,
                "Unexpected land ratio {} in {}",
                deck.deck_profile[1],
                deck.name
            );
            let sem_norm: f32 = deck.deck_profile[24..56]
                .iter()
                .map(|x| x * x)
                .sum::<f32>()
                .sqrt();
            assert!(
                (sem_norm - 1.0).abs() < 1e-4,
                "Expected L2-normalized semantic deck tail for {}, got norm={sem_norm}",
                deck.name
            );
            loaded.push(deck);
        }

        // Initialize a real deterministic phase.rs Pioneer match across decks
        let state = build_match_state(db, &[&loaded[0], &loaded[1]], 20261211, false)
            .expect("build_match_state");
        assert_eq!(state.players.len(), 2);
        assert_eq!(state.players[0].hand.len(), 7);
        assert_eq!(state.players[1].hand.len(), 7);
        assert_eq!(state.players[0].library.len(), 53);
        assert_eq!(state.players[1].library.len(), 53);
        assert!(
            matches!(state.waiting_for, WaitingFor::MulliganDecision { .. }),
            "expected MulliganDecision right after start, got {:?}",
            state.waiting_for
        );

        let cands = candidate_actions(&state);
        assert!(
            !cands.is_empty(),
            "expected legal mulligan candidates after match start"
        );

        let enc_state = encode_state(&state, PlayerId(0), &loaded[0].deck_profile, Some(oracle));
        assert_eq!(enc_state.global.len(), GLOBAL_DIM);
        assert_eq!(enc_state.opponents.len(), OPP_SLOTS);
        assert_eq!(enc_state.seat_alive, [1.0, 1.0, 0.0, 0.0]);
        assert!(!enc_state.entities.is_empty());

        let enc_actions = encode_actions(&state, PlayerId(0), &enc_state, &cands);
        assert_eq!(enc_actions.surface, "mulligan");
        assert_eq!(enc_actions.actions.len(), cands.len());

        let snap = compute_state_snapshot(&state, PlayerId(0));
        assert!((snap[0] - 1.0).abs() < 1e-6); // 20 / 20
        assert!((snap[1] - 1.0).abs() < 1e-6); // 20 / 20
        assert!((snap[4] - 1.0).abs() < 1e-6); // 7 / 7 hand

        let health = evaluate_mulligan_t3_health(&state, PlayerId(0));
        assert!(health == 0.0 || health == 1.0);
    }

    #[test]
    fn test_zero_hidden_information_leakage() {
        let db = load_shared_db();
        let oracle = load_shared_oracle();
        let d0 = load_dck_file(&repo_root().join("decks/pioneer/AzoriusControl.dck"), db, Some(oracle))
            .expect("load AzoriusControl");
        let d1 = load_dck_file(&repo_root().join("decks/pioneer/RedDeckWins.dck"), db, Some(oracle))
            .expect("load RedDeckWins");

        let state = build_match_state(db, &[&d0, &d1], 424242, false).expect("build match");
        let base = encode_state(&state, PlayerId(0), &d0.deck_profile, Some(oracle));
        let base_priv = encode_privileged_labels(
            &state,
            PlayerId(0),
            &[d0.deck_profile, d1.deck_profile],
            Some(oracle),
        );

        // Mutate opponent's HIDDEN hand (swap all 7 cards with completely different cards from opp's library)
        // AND reverse both libraries' order!
        let mut mutated = state.clone();
        assert_eq!(mutated.players[1].hand.len(), 7);
        let old_opp_hand: Vec<_> = mutated.players[1].hand.iter().copied().collect();
        let new_opp_hand: Vec<_> = mutated.players[1].library.iter().rev().take(7).copied().collect();
        let lib_len = mutated.players[1].library.len();
        mutated.players[1].hand = new_opp_hand.iter().copied().collect();
        let mut new_opp_lib: Vec<_> = mutated.players[1].library.iter().take(lib_len - 7).copied().collect();
        new_opp_lib.extend(old_opp_hand);
        new_opp_lib.reverse();
        mutated.players[1].library = new_opp_lib.into_iter().collect();

        // Also reverse own library order!
        let mut own_lib: Vec<_> = mutated.players[0].library.iter().copied().collect();
        own_lib.reverse();
        mutated.players[0].library = own_lib.into_iter().collect();

        let after = encode_state(&mutated, PlayerId(0), &d0.deck_profile, Some(oracle));
        let after_priv = encode_privileged_labels(
            &mutated,
            PlayerId(0),
            &[d0.deck_profile, d1.deck_profile],
            Some(oracle),
        );

        // Bit-for-bit identity of every single player-visible tensor!
        assert_eq!(
            base.global.map(f32::to_bits),
            after.global.map(f32::to_bits),
            "HIDDEN INFO LEAKAGE detected in global features!"
        );
        for slot in 0..OPP_SLOTS {
            assert_eq!(
                base.opponents[slot].map(f32::to_bits),
                after.opponents[slot].map(f32::to_bits),
                "HIDDEN INFO LEAKAGE detected in opponents[{slot}]!"
            );
        }
        assert_eq!(
            base.seat_alive.map(f32::to_bits),
            after.seat_alive.map(f32::to_bits)
        );
        assert_eq!(
            base.self_deck.map(f32::to_bits),
            after.self_deck.map(f32::to_bits),
            "HIDDEN INFO LEAKAGE detected in self_deck!"
        );
        assert_eq!(base.entity_object_ids, after.entity_object_ids);
        assert_eq!(
            base.entity_mask.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            after.entity_mask.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        for (i, (e0, e1)) in base.entities.iter().zip(after.entities.iter()).enumerate() {
            assert_eq!(
                e0.map(f32::to_bits),
                e1.map(f32::to_bits),
                "HIDDEN INFO LEAKAGE detected in entities[{i}]!"
            );
        }

        // Confirm the hidden-hand mutation actually changed the offline privileged labels!
        assert_ne!(
            base_priv.opp_oracle_priv[0].map(f32::to_bits),
            after_priv.opp_oracle_priv[0].map(f32::to_bits),
            "Expected privileged offline labels to differ when opponent hidden hand changes"
        );
    }

    #[test]
    fn test_softmax_and_entropy_adaptive_temp_math() {
        // Entropy-adaptive temperature bounds & exact midpoint
        let t_mid = entropy_adaptive_temp(0.5, 0.2, 1.2);
        assert!((t_mid - 1.2).abs() < 1e-5, "p=0.5 should hit temp_max, got {t_mid}");
        let t_zero = entropy_adaptive_temp(0.0, 0.2, 1.2);
        assert!((t_zero - 0.2).abs() < 1e-4, "p=0.0 should hit temp_min, got {t_zero}");
        let t_one = entropy_adaptive_temp(1.0, 0.2, 1.2);
        assert!((t_one - 0.2).abs() < 1e-4, "p=1.0 should hit temp_min, got {t_one}");
        let t_75 = entropy_adaptive_temp(0.75, 0.2, 1.2);
        let t_25 = entropy_adaptive_temp(0.25, 0.2, 1.2);
        assert!((t_75 - t_25).abs() < 1e-6, "symmetric entropy around 0.5");
        assert!(t_75 > 0.2 && t_75 < 1.2);

        // Softmax normalization & temperature sharpening
        let logits = [1.0f32, 2.0, 0.5];
        let p1 = softmax_with_temp(&logits, 1.0);
        let sum1: f32 = p1.iter().sum();
        assert!((sum1 - 1.0).abs() < 1e-6);
        assert!(p1[1] > p1[0] && p1[0] > p1[2]);

        let p_sharp = softmax_with_temp(&logits, 0.25);
        assert!(p_sharp[1] > p1[1]);

        let p_greedy = softmax_with_temp(&logits, 0.0);
        assert_eq!(p_greedy, vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn test_onnx_v9_pytorch_parity_and_rayon_concurrency() {
        // Export a tiny deterministic V9 AlphaZeroV5TransformerNet via Python + PyTorch
        // and verify Rust ONNX Runtime outputs match PyTorch within < 1e-4!
        let tmp_dir = std::env::temp_dir().join(format!(
            "phase_az_onnx_parity_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("mkdir tmp");
        let manifest_path = tmp_dir.join("tiny_v9.json");
        let ref_path = tmp_dir.join("ref_io.json");

        let py_script = format!(
            r#"
import json, torch
from pathlib import Path
from mtg_alphazero.model import build_model

torch.manual_seed(12345)
model = build_model({{
    "arch": "v9",
    "hidden_dim": 32,
    "num_layers": 1,
    "num_heads": 4,
    "ffn_dim": 64,
    "dropout": 0.0,
    "value_dropout": 0.0,
}}).eval()
manifest = Path({manifest:?})
model.export_onnx_v5(manifest)

g = torch.randn(1, 52)
opp = torch.randn(1, 3, 30)
alive = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
deck = torch.randn(1, 56)
ent = torch.randn(1, 5, 82)
emask = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]])
acts = torch.randn(1, 4, 62)
offs = torch.tensor([[0.0, 0.1, -0.2, 0.0]])
ts = torch.tensor([[-1, 0, 1, -1]], dtype=torch.long)
te = torch.tensor([[-1, 0, 2, 3]], dtype=torch.long)
amask = torch.ones(1, 4)

with torch.no_grad():
    out = model.forward_v5(
        global_state=g, opponents=opp, seat_alive=alive, self_deck=deck,
        entities=ent, entity_mask=emask, actions=acts, offsets=offs,
        target_seats=ts, target_entities=te, action_mask=amask,
    )

Path({ref_out:?}).write_text(json.dumps({{
    "global": g[0].tolist(),
    "opponents": opp[0].tolist(),
    "seat_alive": alive[0].tolist(),
    "self_deck": deck[0].tolist(),
    "entities": ent[0].tolist(),
    "entity_mask": emask[0].tolist(),
    "actions": acts[0].tolist(),
    "offsets": offs[0].tolist(),
    "target_seats": ts[0].tolist(),
    "target_entities": te[0].tolist(),
    "logits": out["logits"][0].tolist(),
    "value": float(out["values"][0].item()),
    "seat_win_probs": out["seat_win_probs"][0].tolist(),
}}))
"#,
            manifest = manifest_path.to_str().unwrap(),
            ref_out = ref_path.to_str().unwrap(),
        );

        let status = Command::new("python3")
            .arg("-c")
            .arg(&py_script)
            .current_dir(repo_root())
            .env("PYTHONPATH", repo_root().join("src"))
            .output()
            .expect("spawn python3 for ONNX parity export");
        assert!(
            status.status.success(),
            "Python ONNX export failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );

        #[derive(Deserialize)]
        struct RefIo {
            global: Vec<f32>,
            opponents: Vec<Vec<f32>>,
            seat_alive: Vec<f32>,
            self_deck: Vec<f32>,
            entities: Vec<Vec<f32>>,
            entity_mask: Vec<f32>,
            actions: Vec<Vec<f32>>,
            offsets: Vec<f32>,
            target_seats: Vec<i64>,
            target_entities: Vec<i64>,
            logits: Vec<f32>,
            value: f32,
            seat_win_probs: Vec<f32>,
        }
        let ref_io: RefIo =
            serde_json::from_str(&fs::read_to_string(&ref_path).expect("read ref_io.json"))
                .expect("parse ref_io.json");

        let mut global = [0.0f32; GLOBAL_DIM];
        global.copy_from_slice(&ref_io.global);
        let mut opponents = [[0.0f32; OPP_DIM]; OPP_SLOTS];
        for s in 0..OPP_SLOTS {
            opponents[s].copy_from_slice(&ref_io.opponents[s]);
        }
        let mut seat_alive = [0.0f32; 4];
        seat_alive.copy_from_slice(&ref_io.seat_alive);
        let mut self_deck = [0.0f32; DECK_DIM];
        self_deck.copy_from_slice(&ref_io.self_deck);
        let entities: Vec<[f32; ENTITY_DIM]> = ref_io
            .entities
            .iter()
            .map(|r| {
                let mut a = [0.0f32; ENTITY_DIM];
                a.copy_from_slice(r);
                a
            })
            .collect();
        let actions: Vec<[f32; ACTION_DIM]> = ref_io
            .actions
            .iter()
            .map(|r| {
                let mut a = [0.0f32; ACTION_DIM];
                a.copy_from_slice(r);
                a
            })
            .collect();

        let enc_state = EncodedState {
            global,
            opponents,
            seat_alive,
            self_deck,
            entities,
            entity_mask: ref_io.entity_mask,
            entity_object_ids: vec![10, 20, 30, 40, 50],
            history: vec![[0.0; HISTORY_DIM]],
            history_mask: vec![0.0],
        };
        let enc_actions = EncodedActions {
            actions,
            offsets: ref_io.offsets,
            target_seats: ref_io.target_seats,
            target_entities: ref_io.target_entities,
            group_ids: vec![0, 1, 2, 3],
            surface: "priority",
        };

        let evaluator = OnnxV9Evaluator::load(&manifest_path, None).expect("load OnnxV9Evaluator");
        assert!(!evaluator.use_history, "V9 ONNX bundle must keep use_history=false");
        let out = evaluator.evaluate(&enc_state, &enc_actions);

        assert_eq!(out.logits.len(), ref_io.logits.len());
        let max_logit_diff = out
            .logits
            .iter()
            .zip(ref_io.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_logit_diff < 1e-4,
            "PyTorch <-> Rust ONNX logit parity failed: max_diff={max_logit_diff} (rust={:?}, pt={:?})",
            out.logits,
            ref_io.logits
        );

        let val_diff = (out.value - ref_io.value).abs();
        assert!(
            val_diff < 1e-4,
            "PyTorch <-> Rust ONNX value parity failed: diff={val_diff}"
        );

        let max_swp_diff = out
            .seat_win_probs
            .iter()
            .zip(ref_io.seat_win_probs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_swp_diff < 1e-4,
            "PyTorch <-> Rust ONNX seat_win_probs parity failed: diff={max_swp_diff}"
        );

        // Verify thread-safe parallel Rayon inference produces bit-identical results across 8 concurrent evaluations
        let par_outputs: Vec<EvalOutput> = (0..8)
            .into_par_iter()
            .map(|_| evaluator.evaluate(&enc_state, &enc_actions))
            .collect();
        for po in &par_outputs {
            let d = po
                .logits
                .iter()
                .zip(out.logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(d < 1e-6, "Concurrent Rayon evaluation drifted by {d}");
        }

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_build_history_tensors_clamp_pad_and_empty() {
        let mut st = EncodedState {
            global: [0.0; GLOBAL_DIM],
            opponents: [[0.0; OPP_DIM]; OPP_SLOTS],
            seat_alive: [1.0, 1.0, 0.0, 0.0],
            self_deck: [0.0; DECK_DIM],
            entities: vec![[0.0; ENTITY_DIM]],
            entity_mask: vec![0.0],
            entity_object_ids: vec![0],
            history: Vec::new(),
            history_mask: Vec::new(),
        };
        // Empty history produces [1, 1, D] zeros with mask [1, 1] = 0.0
        let (h_empty, m_empty) = build_history_tensors(&st, HISTORY_DIM, HISTORY_LEN).unwrap();
        assert_eq!(h_empty.shape(), &[1, 1, HISTORY_DIM]);
        assert_eq!(m_empty.shape(), &[1, 1]);
        assert_eq!(m_empty[[0, 0]], 0.0);

        // Populated history clamps to history_len and clamps/pads history_dim cleanly
        let mut row0 = [0.0f32; HISTORY_DIM];
        row0[0] = 1.0;
        row0[15] = 0.75;
        let mut row1 = [0.0f32; HISTORY_DIM];
        row1[5] = 1.0;
        st.history = vec![row0, row1, [0.25; HISTORY_DIM]];
        st.history_mask = vec![1.0, 1.0, 1.0];

        let (h_trunc, m_trunc) = build_history_tensors(&st, 8, 2).unwrap();
        assert_eq!(h_trunc.shape(), &[1, 2, 8]);
        assert_eq!(m_trunc.shape(), &[1, 2]);
        assert_eq!(h_trunc[[0, 0, 0]], 1.0);
        assert_eq!(h_trunc[[0, 1, 5]], 1.0);

        let (h_pad, m_pad) = build_history_tensors(&st, 20, HISTORY_LEN).unwrap();
        assert_eq!(h_pad.shape(), &[1, 3, 20]);
        assert_eq!(m_pad.shape(), &[1, 3]);
        assert_eq!(h_pad[[0, 0, 15]], 0.75);
        assert_eq!(h_pad[[0, 0, 19]], 0.0);

        // V12 extended history_len=32 vs legacy V11 history_len=8 dynamic capping (single + batched)
        let mut st20 = st.clone();
        st20.history = (0..20)
            .map(|i| {
                let mut r = [0.0f32; HISTORY_DIM];
                r[0] = (i as f32) / 20.0;
                r
            })
            .collect();
        st20.history_mask = vec![1.0; 20];
        let (h32, m32) = build_history_tensors(&st20, HISTORY_DIM, 32).unwrap();
        assert_eq!(h32.shape(), &[1, 20, HISTORY_DIM]);
        assert_eq!(m32.shape(), &[1, 20]);
        assert!((h32[[0, 19, 0]] - 19.0 / 20.0).abs() < 1e-6);

        let (h8, m8) = build_history_tensors(&st20, HISTORY_DIM, 8).unwrap();
        assert_eq!(h8.shape(), &[1, 8, HISTORY_DIM]);
        assert_eq!(m8.shape(), &[1, 8]);
        assert!((h8[[0, 7, 0]] - 7.0 / 20.0).abs() < 1e-6);

        let dummy_act = EncodedActions {
            actions: vec![[0.0; ACTION_DIM]],
            offsets: vec![0.0],
            target_seats: vec![-1],
            target_entities: vec![-1],
            group_ids: vec![0],
            surface: "priority",
        };
        let reqs = vec![(&st20, &dummy_act), (&st, &dummy_act)];
        let (bh32, bm32) = build_history_tensors_batch(&reqs, HISTORY_DIM, 32).unwrap();
        assert_eq!(bh32.shape(), &[2, 20, HISTORY_DIM]);
        assert_eq!(bm32.shape(), &[2, 20]);
        assert_eq!(bm32[[0, 19]], 1.0);
        assert_eq!(bm32[[1, 2]], 1.0);
        assert_eq!(bm32[[1, 3]], 0.0);

        let (bh8, bm8) = build_history_tensors_batch(&reqs, HISTORY_DIM, 8).unwrap();
        assert_eq!(bh8.shape(), &[2, 8, HISTORY_DIM]);
        assert_eq!(bm8.shape(), &[2, 8]);
    }

    #[test]
    fn test_onnx_v11_history_and_moe_pytorch_parity() {
        // Export a tiny deterministic V11 (history=8x16 + MoE) AlphaZeroV5TransformerNet via PyTorch
        // and verify Rust OnnxV9Evaluator detects `use_history=true` and matches PyTorch < 1e-4
        // for BOTH populated history (H=4) and empty dummy history (H=1, mask=0)!
        let tmp_dir = std::env::temp_dir().join(format!(
            "phase_az_onnx_v11_parity_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("mkdir tmp");
        let manifest_path = tmp_dir.join("tiny_v11.json");
        let ref_path = tmp_dir.join("ref_v11_io.json");

        let py_script = format!(
            r#"
import json, torch
from pathlib import Path
from mtg_alphazero.model import build_model

torch.manual_seed(54321)
model = build_model({{
    "arch": "v11",
    "hidden_dim": 32,
    "num_layers": 1,
    "num_heads": 4,
    "ffn_dim": 64,
    "history_dim": 16,
    "history_len": 8,
    "moe_num_experts": 4,
    "moe_top_k": 2,
    "moe_shared_ffn": 32,
    "moe_expert_ffn": 32,
    "dropout": 0.0,
    "value_dropout": 0.0,
}}).eval()
manifest = Path({manifest:?})
model.export_onnx_v5(manifest)

g = torch.randn(1, 52)
opp = torch.randn(1, 3, 30)
alive = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
deck = torch.randn(1, 56)
ent = torch.randn(1, 5, 82)
emask = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]])
hist = torch.randn(1, 4, 16)
hmask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
hist_empty = torch.zeros(1, 1, 16)
hmask_empty = torch.zeros(1, 1)
acts = torch.randn(1, 4, 62)
offs = torch.tensor([[0.0, 0.1, -0.2, 0.0]])
ts = torch.tensor([[-1, 0, 1, -1]], dtype=torch.long)
te = torch.tensor([[-1, 0, 2, 3]], dtype=torch.long)
amask = torch.ones(1, 4)

with torch.no_grad():
    out = model.forward_v5(
        global_state=g, opponents=opp, seat_alive=alive, self_deck=deck,
        entities=ent, entity_mask=emask, history=hist, history_mask=hmask,
        actions=acts, offsets=offs, target_seats=ts, target_entities=te, action_mask=amask,
    )
    out_empty = model.forward_v5(
        global_state=g, opponents=opp, seat_alive=alive, self_deck=deck,
        entities=ent, entity_mask=emask, history=hist_empty, history_mask=hmask_empty,
        actions=acts, offsets=offs, target_seats=ts, target_entities=te, action_mask=amask,
    )

Path({ref_out:?}).write_text(json.dumps({{
    "global": g[0].tolist(),
    "opponents": opp[0].tolist(),
    "seat_alive": alive[0].tolist(),
    "self_deck": deck[0].tolist(),
    "entities": ent[0].tolist(),
    "entity_mask": emask[0].tolist(),
    "history": hist[0].tolist(),
    "history_mask": hmask[0].tolist(),
    "actions": acts[0].tolist(),
    "offsets": offs[0].tolist(),
    "target_seats": ts[0].tolist(),
    "target_entities": te[0].tolist(),
    "logits": out["logits"][0].tolist(),
    "value": float(out["values"][0].item()),
    "seat_win_probs": out["seat_win_probs"][0].tolist(),
    "empty_logits": out_empty["logits"][0].tolist(),
    "empty_value": float(out_empty["values"][0].item()),
}}))
"#,
            manifest = manifest_path.to_str().unwrap(),
            ref_out = ref_path.to_str().unwrap(),
        );

        let status = Command::new("python3")
            .arg("-c")
            .arg(&py_script)
            .current_dir(repo_root())
            .env("PYTHONPATH", repo_root().join("src"))
            .output()
            .expect("spawn python3 for V11 ONNX parity export");
        assert!(
            status.status.success(),
            "Python V11 ONNX export failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );

        #[derive(Deserialize)]
        struct RefV11Io {
            global: Vec<f32>,
            opponents: Vec<Vec<f32>>,
            seat_alive: Vec<f32>,
            self_deck: Vec<f32>,
            entities: Vec<Vec<f32>>,
            entity_mask: Vec<f32>,
            history: Vec<Vec<f32>>,
            history_mask: Vec<f32>,
            actions: Vec<Vec<f32>>,
            offsets: Vec<f32>,
            target_seats: Vec<i64>,
            target_entities: Vec<i64>,
            logits: Vec<f32>,
            value: f32,
            seat_win_probs: Vec<f32>,
            empty_logits: Vec<f32>,
            empty_value: f32,
        }
        let ref_io: RefV11Io =
            serde_json::from_str(&fs::read_to_string(&ref_path).expect("read ref_v11_io.json"))
                .expect("parse ref_v11_io.json");

        let mut global = [0.0f32; GLOBAL_DIM];
        global.copy_from_slice(&ref_io.global);
        let mut opponents = [[0.0f32; OPP_DIM]; OPP_SLOTS];
        for s in 0..OPP_SLOTS {
            opponents[s].copy_from_slice(&ref_io.opponents[s]);
        }
        let mut seat_alive = [0.0f32; 4];
        seat_alive.copy_from_slice(&ref_io.seat_alive);
        let mut self_deck = [0.0f32; DECK_DIM];
        self_deck.copy_from_slice(&ref_io.self_deck);
        let entities: Vec<[f32; ENTITY_DIM]> = ref_io
            .entities
            .iter()
            .map(|r| {
                let mut a = [0.0f32; ENTITY_DIM];
                a.copy_from_slice(r);
                a
            })
            .collect();
        let history: Vec<[f32; HISTORY_DIM]> = ref_io
            .history
            .iter()
            .map(|r| {
                let mut a = [0.0f32; HISTORY_DIM];
                a.copy_from_slice(r);
                a
            })
            .collect();
        let actions: Vec<[f32; ACTION_DIM]> = ref_io
            .actions
            .iter()
            .map(|r| {
                let mut a = [0.0f32; ACTION_DIM];
                a.copy_from_slice(r);
                a
            })
            .collect();

        let enc_state = EncodedState {
            global,
            opponents,
            seat_alive,
            self_deck,
            entities,
            entity_mask: ref_io.entity_mask,
            entity_object_ids: vec![10, 20, 30, 40, 50],
            history,
            history_mask: ref_io.history_mask,
        };
        let enc_actions = EncodedActions {
            actions,
            offsets: ref_io.offsets,
            target_seats: ref_io.target_seats,
            target_entities: ref_io.target_entities,
            group_ids: vec![0, 1, 2, 3],
            surface: "priority",
        };

        let evaluator = OnnxV9Evaluator::load(&manifest_path, None).expect("load V11 OnnxV9Evaluator");
        assert!(evaluator.use_history, "V11 ONNX bundle must set use_history=true");
        assert_eq!(evaluator.history_dim, HISTORY_DIM);
        assert_eq!(evaluator.history_len, HISTORY_LEN);

        // 1. Populated history (H=4) parity
        let out = evaluator.evaluate(&enc_state, &enc_actions);
        let max_logit_diff = out
            .logits
            .iter()
            .zip(ref_io.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_logit_diff < 1e-4,
            "V11 PyTorch <-> Rust ONNX logit parity failed: max_diff={max_logit_diff} (rust={:?}, pt={:?})",
            out.logits,
            ref_io.logits
        );
        assert!(
            (out.value - ref_io.value).abs() < 1e-4,
            "V11 value parity failed: rust={} vs pt={}",
            out.value,
            ref_io.value
        );
        let max_swp_diff = out
            .seat_win_probs
            .iter()
            .zip(ref_io.seat_win_probs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_swp_diff < 1e-4, "V11 seat_win_probs parity failed: {max_swp_diff}");

        // 2. Empty dummy history (H=1, mask=0) parity
        let mut enc_empty = enc_state.clone();
        enc_empty.history = vec![[0.0; HISTORY_DIM]];
        enc_empty.history_mask = vec![0.0];
        let out_empty = evaluator.evaluate(&enc_empty, &enc_actions);
        let max_empty_diff = out_empty
            .logits
            .iter()
            .zip(ref_io.empty_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_empty_diff < 1e-4,
            "V11 empty-history logit parity failed: max_diff={max_empty_diff}"
        );
        assert!((out_empty.value - ref_io.empty_value).abs() < 1e-4);

        // 3. Parallel Rayon concurrency bit-identical check
        let par_outputs: Vec<EvalOutput> = (0..8)
            .into_par_iter()
            .map(|_| evaluator.evaluate(&enc_state, &enc_actions))
            .collect();
        for po in &par_outputs {
            let d = po
                .logits
                .iter()
                .zip(out.logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(d < 1e-6, "V11 concurrent Rayon evaluation drifted by {d}");
        }

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    fn make_deterministic_eval_case(
        seed: u64,
        n_ent: usize,
        n_act: usize,
        n_hist: usize,
        alive_seats: [f32; 4],
    ) -> (EncodedState, EncodedActions) {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_f32 = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0) - 1.0
        };

        let mut global = [0.0f32; GLOBAL_DIM];
        for v in &mut global {
            *v = next_f32();
        }
        let mut opponents = [[0.0f32; OPP_DIM]; OPP_SLOTS];
        for slot in &mut opponents {
            for v in slot.iter_mut() {
                *v = next_f32();
            }
        }
        let mut self_deck = [0.0f32; DECK_DIM];
        for v in &mut self_deck {
            *v = next_f32();
        }

        let mut entities = Vec::with_capacity(n_ent);
        let mut entity_mask = Vec::with_capacity(n_ent);
        let mut entity_object_ids = Vec::with_capacity(n_ent);
        for i in 0..n_ent {
            let mut row = [0.0f32; ENTITY_DIM];
            for v in &mut row {
                *v = next_f32();
            }
            entities.push(row);
            // Include a masked entity slot when n_ent >= 3 to test mixed entity_mask parity.
            let m = if n_ent >= 3 && i == n_ent - 1 { 0.0 } else { 1.0 };
            entity_mask.push(m);
            entity_object_ids.push((i as u64) + 1);
        }

        let mut history = Vec::with_capacity(n_hist);
        let mut history_mask = Vec::with_capacity(n_hist);
        for _ in 0..n_hist {
            let mut row = [0.0f32; HISTORY_DIM];
            for v in &mut row {
                *v = next_f32();
            }
            history.push(row);
            history_mask.push(1.0);
        }

        let mut actions = Vec::with_capacity(n_act);
        let mut offsets = Vec::with_capacity(n_act);
        let mut target_seats = Vec::with_capacity(n_act);
        let mut target_entities = Vec::with_capacity(n_act);
        let mut group_ids = Vec::with_capacity(n_act);
        for i in 0..n_act {
            let mut row = [0.0f32; ACTION_DIM];
            for v in &mut row {
                *v = next_f32();
            }
            actions.push(row);
            offsets.push(next_f32() * 0.25);
            let ts = match i % 4 {
                0 => -1,
                1 => 0,
                2 => 1,
                _ => 2,
            };
            let te = if n_ent > 0 && i % 2 == 1 {
                (i % n_ent) as i64
            } else {
                -1
            };
            target_seats.push(ts);
            target_entities.push(te);
            group_ids.push(i as i64);
        }

        (
            EncodedState {
                global,
                opponents,
                seat_alive: alive_seats,
                self_deck,
                entities,
                entity_mask,
                entity_object_ids,
                history,
                history_mask,
            },
            EncodedActions {
                actions,
                offsets,
                target_seats,
                target_entities,
                group_ids,
                surface: "priority",
            },
        )
    }

    fn export_tiny_v11_test_bundle(tmp_dir: &Path) -> PathBuf {
        let _ = fs::remove_dir_all(tmp_dir);
        fs::create_dir_all(tmp_dir).expect("mkdir tmp");
        let manifest_path = tmp_dir.join("tiny_v11_batch.json");
        let py_script = format!(
            r#"
import torch
from pathlib import Path
from mtg_alphazero.model import build_model

torch.manual_seed(98765)
model = build_model({{
    "arch": "v11",
    "hidden_dim": 32,
    "num_layers": 1,
    "num_heads": 4,
    "ffn_dim": 64,
    "history_dim": 16,
    "history_len": 8,
    "moe_num_experts": 4,
    "moe_top_k": 2,
    "moe_shared_ffn": 32,
    "moe_expert_ffn": 32,
    "dropout": 0.0,
    "value_dropout": 0.0,
}}).eval()
model.export_onnx_v5(Path({manifest:?}))
"#,
            manifest = manifest_path.to_str().unwrap(),
        );

        let status = Command::new("python3")
            .arg("-c")
            .arg(&py_script)
            .current_dir(repo_root())
            .env("PYTHONPATH", repo_root().join("src"))
            .output()
            .expect("spawn python3 for tiny V11 batch export");
        assert!(
            status.status.success(),
            "Python tiny V11 export failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );
        manifest_path
    }

    fn assert_eval_outputs_close(actual: &EvalOutput, expected: &EvalOutput, tol: f32, ctx: &str) {
        assert_eq!(
            actual.logits.len(),
            expected.logits.len(),
            "{ctx}: logits length mismatch"
        );
        assert_eq!(
            actual.probs.len(),
            expected.probs.len(),
            "{ctx}: probs length mismatch"
        );
        let val_diff = (actual.value - expected.value).abs();
        assert!(
            val_diff < tol,
            "{ctx}: value diff {val_diff} >= {tol} (actual={}, expected={})",
            actual.value,
            expected.value
        );
        let swp_diff = actual
            .seat_win_probs
            .iter()
            .zip(expected.seat_win_probs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            swp_diff < tol,
            "{ctx}: seat_win_probs max diff {swp_diff} >= {tol} (actual={:?}, expected={:?})",
            actual.seat_win_probs,
            expected.seat_win_probs
        );
        let logit_diff = actual
            .logits
            .iter()
            .zip(expected.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            logit_diff < tol,
            "{ctx}: logits max diff {logit_diff} >= {tol} (actual={:?}, expected={:?})",
            actual.logits,
            expected.logits
        );
        let prob_diff = actual
            .probs
            .iter()
            .zip(expected.probs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            prob_diff < tol,
            "{ctx}: probs max diff {prob_diff} >= {tol} (actual={:?}, expected={:?})",
            actual.probs,
            expected.probs
        );
        assert_eq!(
            actual.opp_belief_probs.is_some(),
            expected.opp_belief_probs.is_some(),
            "{ctx}: opp_belief_probs presence mismatch"
        );
        if let (Some(ab), Some(eb)) = (actual.opp_belief_probs, expected.opp_belief_probs) {
            let mut max_d = 0.0f32;
            for s in 0..OPP_SLOTS {
                for k in 0..BELIEF_DIM {
                    max_d = max_d.max((ab[s][k] - eb[s][k]).abs());
                }
            }
            assert!(max_d < tol, "{ctx}: opp_belief_probs max diff {max_d} >= {tol}");
        }
        assert_eq!(
            actual.opp_hand_sem.is_some(),
            expected.opp_hand_sem.is_some(),
            "{ctx}: opp_hand_sem presence mismatch"
        );
        if let (Some(as_), Some(es)) = (actual.opp_hand_sem, expected.opp_hand_sem) {
            let mut max_d = 0.0f32;
            for s in 0..OPP_SLOTS {
                for k in 0..HAND_SEM_DIM {
                    max_d = max_d.max((as_[s][k] - es[s][k]).abs());
                }
            }
            assert!(max_d < tol, "{ctx}: opp_hand_sem max diff {max_d} >= {tol}");
        }
        assert_eq!(
            actual.val_std.is_some(),
            expected.val_std.is_some(),
            "{ctx}: val_std presence mismatch"
        );
        if let (Some(av), Some(ev)) = (actual.val_std, expected.val_std) {
            let max_d = av
                .iter()
                .zip(ev.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_d < tol, "{ctx}: val_std max diff {max_d} >= {tol}");
        }
    }

    #[test]
    fn test_ort_device_parsing_and_cuda_provider_detection() {
        assert_eq!(OrtDevice::default(), OrtDevice::Auto);
        assert_eq!(OrtDevice::from_str("auto").unwrap(), OrtDevice::Auto);
        assert_eq!(OrtDevice::from_str("CPU").unwrap(), OrtDevice::Cpu);
        assert_eq!(OrtDevice::from_str("cuda").unwrap(), OrtDevice::Cuda);
        assert_eq!(OrtDevice::from_str("GPU").unwrap(), OrtDevice::Cuda);
        assert!(OrtDevice::from_str("tpu").is_err());

        let tmp_dir = std::env::temp_dir().join(format!(
            "phase_az_cuda_probe_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("mkdir probe dir");
        let fake_ort = tmp_dir.join("libonnxruntime.so.1.32.0");
        fs::write(&fake_ort, b"").expect("write fake ort");
        assert!(!has_cuda_provider_lib(&fake_ort));

        let fake_cuda = tmp_dir.join("libonnxruntime_providers_cuda.so");
        fs::write(&fake_cuda, b"").expect("write fake cuda provider");
        assert!(has_cuda_provider_lib(&fake_ort));

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_onnx_v11_batched_parity_mixed_shapes_and_cuda_fallback() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "phase_az_onnx_batch_parity_{}",
            std::process::id()
        ));
        let manifest_path = export_tiny_v11_test_bundle(&tmp_dir);

        let evaluator = OnnxV9Evaluator::load_with_full_options(
            &manifest_path,
            None,
            OrtDevice::Cpu,
            32,
            400,
            false,
        )
        .expect("load CPU evaluator");
        assert_eq!(evaluator.active_ep_name(), "CPU");
        assert!(!evaluator.is_dynamic_batch());

        // Mixed B=4 batch: variable n_ent = [0, 3, 7, 12], variable n_act = [0, 1, 5, 9],
        // variable history lengths = [0, 1, 3, 6], mixed 2-player & 4-player seat_alive.
        let cases = vec![
            make_deterministic_eval_case(101, 0, 0, 0, [1.0, 1.0, 0.0, 0.0]),
            make_deterministic_eval_case(202, 3, 1, 1, [1.0, 1.0, 1.0, 0.0]),
            make_deterministic_eval_case(303, 7, 5, 3, [1.0, 1.0, 1.0, 1.0]),
            make_deterministic_eval_case(404, 12, 9, 6, [1.0, 1.0, 0.0, 0.0]),
        ];

        // Checkout a single SessionPair and compare batched B=4 vs 4 individual bs=1 calls.
        let runtime = get_or_init_ort_runtime(None).expect("ort runtime");
        let parent = manifest_path.parent().unwrap();
        let enc_bytes = fs::read(parent.join("tiny_v11_batch_encoder.onnx")).unwrap();
        let ptr_bytes = fs::read(parent.join("tiny_v11_batch_pointer.onnx")).unwrap();
        let mut pair = build_session_pair_cpu(&runtime.env, &enc_bytes, &ptr_bytes).unwrap();

        let single_outs: Vec<EvalOutput> = cases
            .iter()
            .map(|(st, act)| evaluator.run_sessions(&mut pair, st, act).expect("bs=1 eval"))
            .collect();

        let batch_refs: Vec<(&EncodedState, &EncodedActions)> =
            cases.iter().map(|(st, act)| (st, act)).collect();
        let batch_outs: Vec<EvalOutput> = evaluator
            .run_sessions_batch(&mut pair, &batch_refs)
            .into_iter()
            .map(|r| r.expect("batched eval"))
            .collect();

        assert_eq!(batch_outs.len(), 4);
        for (i, (b_out, s_out)) in batch_outs.iter().zip(single_outs.iter()).enumerate() {
            assert_eval_outputs_close(
                b_out,
                s_out,
                1e-5,
                &format!("mixed B=4 item[{i}]"),
            );
        }

        // Also test an all-zero-actions batch (max_a == 0)
        let zero_cases = vec![
            make_deterministic_eval_case(505, 0, 0, 0, [1.0, 1.0, 0.0, 0.0]),
            make_deterministic_eval_case(606, 4, 0, 2, [1.0, 1.0, 1.0, 1.0]),
        ];
        let z_single: Vec<EvalOutput> = zero_cases
            .iter()
            .map(|(st, act)| evaluator.run_sessions(&mut pair, st, act).unwrap())
            .collect();
        let z_refs: Vec<(&EncodedState, &EncodedActions)> =
            zero_cases.iter().map(|(st, act)| (st, act)).collect();
        let z_batch: Vec<EvalOutput> = evaluator
            .run_sessions_batch(&mut pair, &z_refs)
            .into_iter()
            .map(|r| r.unwrap())
            .collect();
        for (i, (b_out, s_out)) in z_batch.iter().zip(z_single.iter()).enumerate() {
            assert!(b_out.logits.is_empty() && b_out.probs.is_empty());
            assert_eval_outputs_close(b_out, s_out, 1e-5, &format!("zero-act B=2 item[{i}]"));
        }

        // Verify OrtDevice::Cuda gracefully falls back to CPU on CPU-only hosts without panicking
        let cuda_or_fb =
            OnnxV9Evaluator::load_with_options(&manifest_path, None, OrtDevice::Cuda, 8)
                .expect("OrtDevice::Cuda must never crash (falls back to CPU when unavailable)");
        let fb_out = cuda_or_fb.evaluate(&cases[2].0, &cases[2].1);
        assert_eval_outputs_close(&fb_out, &single_outs[2], 1e-4, "OrtDevice::Cuda/fallback");

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_dynamic_batch_worker_multithreaded_stress_and_clean_drop() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "phase_az_onnx_batch_stress_{}",
            std::process::id()
        ));
        let manifest_path = export_tiny_v11_test_bundle(&tmp_dir);

        // Reference bs=1 CPU evaluator
        let ref_eval = OnnxV9Evaluator::load_with_full_options(
            &manifest_path,
            None,
            OrtDevice::Cpu,
            1,
            0,
            false,
        )
        .expect("load ref evaluator");

        // Dynamic-batch worker evaluator (forced on CPU for deterministic testing)
        let batched_eval = Arc::new(
            OnnxV9Evaluator::load_with_full_options(
                &manifest_path,
                None,
                OrtDevice::Cpu,
                16,
                400,
                true,
            )
            .expect("load dynamic-batch evaluator"),
        );
        assert!(
            batched_eval.is_dynamic_batch(),
            "forced dynamic batch evaluator must activate BatchedWorker"
        );
        assert_eq!(batched_eval.max_batch_size(), 16);

        let cases = Arc::new(vec![
            make_deterministic_eval_case(11, 0, 0, 0, [1.0, 1.0, 0.0, 0.0]),
            make_deterministic_eval_case(22, 3, 1, 1, [1.0, 1.0, 1.0, 0.0]),
            make_deterministic_eval_case(33, 7, 5, 3, [1.0, 1.0, 1.0, 1.0]),
            make_deterministic_eval_case(44, 12, 9, 6, [1.0, 1.0, 0.0, 0.0]),
        ]);
        let ref_outs: Arc<Vec<EvalOutput>> = Arc::new(
            cases
                .iter()
                .map(|(st, act)| ref_eval.evaluate(st, act))
                .collect(),
        );

        // 8 threads x 8 concurrent calls = 64 concurrent evaluations through the single batch worker
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut handles = Vec::with_capacity(8);
        for tid in 0..8usize {
            let ev = Arc::clone(&batched_eval);
            let cs = Arc::clone(&cases);
            let ro = Arc::clone(&ref_outs);
            let bar = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                bar.wait();
                for iter in 0..8usize {
                    let idx = (tid + iter) % cs.len();
                    let out = ev.evaluate(&cs[idx].0, &cs[idx].1);
                    assert_eval_outputs_close(
                        &out,
                        &ro[idx],
                        1e-5,
                        &format!("stress thread={tid} iter={iter} case={idx}"),
                    );
                }
            }));
        }
        for h in handles {
            h.join().expect("stress worker thread panicked");
        }

        // Verify clean Drop shutdown & worker thread join (no leak / no hang)
        let owned = Arc::try_unwrap(batched_eval).expect("all worker refs dropped");
        drop(owned);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_onnx_v12_history32_belief_outputs_and_evaluate_batch_parity() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "phase_az_v12_onnx_parity_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("mkdir v12 tmp");
        let manifest_path = tmp_dir.join("tiny_v12.json");
        let ref_path = tmp_dir.join("ref_v12.json");

        let py_script = format!(
            r#"
import json, torch
from pathlib import Path
from mtg_alphazero.model import build_model

torch.manual_seed(202612)
model = build_model({{
    "arch": "v11",
    "hidden_dim": 32,
    "num_layers": 1,
    "num_heads": 4,
    "ffn_dim": 64,
    "history_dim": 16,
    "history_len": 32,
    "value_bins": 21,
    "hl_gauss_sigma_ratio": 0.75,
    "moe_token_level": True,
    "moe_num_experts": 4,
    "moe_top_k": 2,
    "moe_shared_ffn": 32,
    "moe_expert_ffn": 32,
    "dropout": 0.0,
    "value_dropout": 0.0,
}}).eval()
manifest_path = Path({manifest:?})
model.export_onnx_v5(manifest_path)

g = torch.randn(1, 52)
opp = torch.randn(1, 3, 30)
alive = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
deck = torch.randn(1, 56)
ent = torch.randn(1, 4, 82)
emask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
hist = torch.randn(1, 20, 16)
hmask = torch.ones(1, 20)
act = torch.randn(1, 3, 62)
offs = torch.zeros(1, 3)
ts = torch.tensor([[-1, 1, 2]], dtype=torch.long)
te = torch.tensor([[-1, 0, 1]], dtype=torch.long)
amask = torch.ones(1, 3)

with torch.no_grad():
    out = model.forward_v5(
        global_state=g,
        opponents=opp,
        seat_alive=alive,
        self_deck=deck,
        entities=ent,
        entity_mask=emask,
        history=hist,
        history_mask=hmask,
        actions=act,
        offsets=offs,
        target_seats=ts,
        target_entities=te,
        action_mask=amask,
    )

payload = {{
    "global": g[0].tolist(),
    "opponents": opp[0].tolist(),
    "seat_alive": alive[0].tolist(),
    "self_deck": deck[0].tolist(),
    "entities": ent[0].tolist(),
    "entity_mask": emask[0].tolist(),
    "history": hist[0].tolist(),
    "history_mask": hmask[0].tolist(),
    "actions": act[0].tolist(),
    "offsets": offs[0].tolist(),
    "target_seats": ts[0].tolist(),
    "target_entities": te[0].tolist(),
    "logits": out["logits"][0].tolist(),
    "value": float(out["values"][0].item()),
    "seat_win_probs": out["seat_win_probs"][0].tolist(),
    "opp_belief_probs": out["opp_belief_probs"][0].tolist() if "opp_belief_probs" in out else None,
    "opp_hand_sem": out["opp_hand_sem"][0].tolist() if "opp_hand_sem" in out else None,
}}
Path({ref_path:?}).write_text(json.dumps(payload))
"#,
            manifest = manifest_path.to_str().unwrap(),
            ref_path = ref_path.to_str().unwrap(),
        );

        let status = Command::new("python3")
            .arg("-c")
            .arg(&py_script)
            .current_dir(repo_root())
            .env("PYTHONPATH", repo_root().join("src"))
            .output()
            .expect("spawn python3 for V12 history32 export");
        assert!(
            status.status.success(),
            "Python V12 export failed:
stdout: {}
stderr: {}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );

        let ref_val: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&ref_path).unwrap()).unwrap();
        let mut global = [0.0f32; GLOBAL_DIM];
        for (i, v) in ref_val["global"].as_array().unwrap().iter().enumerate() {
            global[i] = v.as_f64().unwrap() as f32;
        }
        let mut opponents = [[0.0f32; OPP_DIM]; OPP_SLOTS];
        for (s, row) in ref_val["opponents"].as_array().unwrap().iter().enumerate() {
            for (k, v) in row.as_array().unwrap().iter().enumerate() {
                opponents[s][k] = v.as_f64().unwrap() as f32;
            }
        }
        let mut seat_alive = [0.0f32; 4];
        for (i, v) in ref_val["seat_alive"].as_array().unwrap().iter().enumerate() {
            seat_alive[i] = v.as_f64().unwrap() as f32;
        }
        let mut self_deck = [0.0f32; DECK_DIM];
        for (i, v) in ref_val["self_deck"].as_array().unwrap().iter().enumerate() {
            self_deck[i] = v.as_f64().unwrap() as f32;
        }
        let entities: Vec<[f32; ENTITY_DIM]> = ref_val["entities"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let mut a = [0.0f32; ENTITY_DIM];
                for (i, v) in r.as_array().unwrap().iter().enumerate() {
                    a[i] = v.as_f64().unwrap() as f32;
                }
                a
            })
            .collect();
        let entity_mask: Vec<f32> = ref_val["entity_mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let history: Vec<[f32; HISTORY_DIM]> = ref_val["history"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let mut a = [0.0f32; HISTORY_DIM];
                for (i, v) in r.as_array().unwrap().iter().enumerate() {
                    a[i] = v.as_f64().unwrap() as f32;
                }
                a
            })
            .collect();
        let history_mask: Vec<f32> = ref_val["history_mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let actions: Vec<[f32; ACTION_DIM]> = ref_val["actions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let mut a = [0.0f32; ACTION_DIM];
                for (i, v) in r.as_array().unwrap().iter().enumerate() {
                    a[i] = v.as_f64().unwrap() as f32;
                }
                a
            })
            .collect();

        let enc_state = EncodedState {
            global,
            opponents,
            seat_alive,
            self_deck,
            entities,
            entity_mask,
            entity_object_ids: vec![1, 2, 3, 0],
            history,
            history_mask,
        };
        let enc_actions = EncodedActions {
            actions,
            offsets: vec![0.0; 3],
            target_seats: vec![-1, 1, 2],
            target_entities: vec![-1, 0, 1],
            group_ids: vec![0, 1, 2],
            surface: "priority",
        };

        let cpu_eval = OnnxV9Evaluator::load_with_full_options(
            &manifest_path,
            None,
            OrtDevice::Cpu,
            1,
            0,
            false,
        )
        .expect("load CPU V12 evaluator");
        let batch_eval = OnnxV9Evaluator::load_with_full_options(
            &manifest_path,
            None,
            OrtDevice::Cpu,
            8,
            200,
            true,
        )
        .expect("load BatchedWorker V12 evaluator");

        assert_eq!(cpu_eval.history_len(), 32);
        assert_eq!(batch_eval.history_len(), 32);
        assert!(cpu_eval.has_belief_outputs(), "V12 encoder must expose opp_belief_probs");
        assert!(cpu_eval.has_hand_sem_outputs(), "V12 encoder must expose opp_hand_sem");

        let single_out = cpu_eval.evaluate(&enc_state, &enc_actions);
        let ref_logits: Vec<f32> = ref_val["logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let max_logit_d = single_out
            .logits
            .iter()
            .zip(ref_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_logit_d < 1e-4, "V12 H=20/32 logit diff {max_logit_d}");

        let pt_bel = ref_val["opp_belief_probs"].as_array().unwrap();
        let rs_bel = single_out
            .opp_belief_probs
            .expect("Rust single EvalOutput must populate opp_belief_probs");
        let mut max_bel_d = 0.0f32;
        for s in 0..OPP_SLOTS {
            for k in 0..BELIEF_DIM {
                let pv = pt_bel[s][k].as_f64().unwrap() as f32;
                max_bel_d = max_bel_d.max((rs_bel[s][k] - pv).abs());
            }
        }
        assert!(max_bel_d < 1e-4, "opp_belief_probs parity failed: {max_bel_d}");

        let pt_sem = ref_val["opp_hand_sem"].as_array().unwrap();
        let rs_sem = single_out
            .opp_hand_sem
            .expect("Rust single EvalOutput must populate opp_hand_sem");
        let mut max_sem_d = 0.0f32;
        for s in 0..OPP_SLOTS {
            for k in 0..HAND_SEM_DIM {
                let pv = pt_sem[s][k].as_f64().unwrap() as f32;
                max_sem_d = max_sem_d.max((rs_sem[s][k] - pv).abs());
            }
        }
        assert!(max_sem_d < 1e-4, "opp_hand_sem parity failed: {max_sem_d}");

        // Verify `evaluate_batch` across BOTH CpuPool and BatchedWorker matches single output < 1e-5!
        let (st2, act2) = make_deterministic_eval_case(55, 5, 2, 12, [1.0, 1.0, 0.0, 0.0]);
        let single_out2 = cpu_eval.evaluate(&st2, &act2);
        let items = vec![(&enc_state, &enc_actions), (&st2, &act2)];

        let cpu_batch = cpu_eval.evaluate_batch(&items);
        let worker_batch = batch_eval.evaluate_batch(&items);
        assert_eq!(cpu_batch.len(), 2);
        assert_eq!(worker_batch.len(), 2);
        assert_eval_outputs_close(&cpu_batch[0], &single_out, 1e-5, "v12 cpu_batch[0]");
        assert_eval_outputs_close(&cpu_batch[1], &single_out2, 1e-5, "v12 cpu_batch[1]");
        assert_eval_outputs_close(&worker_batch[0], &single_out, 1e-5, "v12 worker_batch[0]");
        assert_eval_outputs_close(&worker_batch[1], &single_out2, 1e-5, "v12 worker_batch[1]");

        drop(batch_eval);
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_v13_val_std_self_helper_and_legacy_fallback() {
        let with_std = EvalOutput {
            logits: vec![0.0, 0.0],
            probs: vec![0.5, 0.5],
            value: 0.6,
            seat_win_probs: [0.8, 0.2, 0.0, 0.0],
            opp_belief_probs: None,
            opp_hand_sem: None,
            val_std: Some([0.37, 0.37, 0.0, 0.0]),
        };
        assert!((with_std.val_std_self() - 0.37).abs() < 1e-6);

        // Legacy None -> analytic sqrt(max(0, 1 - v^2)) = sqrt(1 - 0.36) = 0.8
        let legacy = EvalOutput {
            val_std: None,
            ..with_std.clone()
        };
        assert!((legacy.val_std_self() - 0.8).abs() < 1e-5);

        // Extreme values and NaN are safely clamped
        let extreme = EvalOutput {
            value: 1.0,
            val_std: None,
            ..with_std.clone()
        };
        assert!(extreme.val_std_self().abs() < 1e-6);
        let nan_out = EvalOutput {
            value: f32::NAN,
            val_std: Some([f32::NAN, 0.0, 0.0, 0.0]),
            ..with_std
        };
        assert!((nan_out.val_std_self() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_onnx_v13_val_std_output_single_and_batched_parity() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "phase_az_onnx_v13_val_std_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).expect("mkdir v13 onnx temp dir");
        let manifest_path = tmp_dir.join("v13_tiny.json");
        let ref_path = tmp_dir.join("v13_ref.json");

        let py_script = format!(
            r#"
import json
from pathlib import Path
import torch
from mtg_alphazero.model import build_model

torch.manual_seed(1313)
model = build_model({{
    "arch": "v11",
    "hidden_dim": 32,
    "num_layers": 1,
    "num_heads": 4,
    "ffn_dim": 64,
    "history_dim": 16,
    "history_len": 32,
    "value_bins": 21,
    "hl_gauss_sigma_ratio": 0.75,
    "oracle_hand_token_dim": 36,
    "oracle_hand_max_tokens": 7,
    "world_model_enabled": True,
    "dropout": 0.0,
    "value_dropout": 0.0,
}}).eval()
manifest_path = Path({manifest:?})
model.export_onnx_v5(manifest_path)
manifest = json.loads(manifest_path.read_text())
assert manifest.get("has_val_std_output") is True, f"expected has_val_std_output=True, got {{manifest}}"

g = torch.randn(1, 52)
opp = torch.randn(1, 3, 30)
alive = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
deck = torch.randn(1, 56)
ent = torch.randn(1, 4, 82)
emask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
hist = torch.randn(1, 32, 16)
hmask = torch.cat([torch.ones(1, 8), torch.zeros(1, 24)], dim=1)
act = torch.randn(1, 3, 62)
offs = torch.tensor([[0.0, 0.1, -0.1]])
ts = torch.tensor([[-1, 0, 1]], dtype=torch.long)
te = torch.tensor([[-1, 0, 2]], dtype=torch.long)
amask = torch.ones(1, 3)

with torch.no_grad():
    out = model.forward_v5(
        global_state=g,
        opponents=opp,
        seat_alive=alive,
        self_deck=deck,
        entities=ent,
        entity_mask=emask,
        history=hist,
        history_mask=hmask,
        actions=act,
        offsets=offs,
        target_seats=ts,
        target_entities=te,
        action_mask=amask,
    )

payload = {{
    "global": g[0].tolist(),
    "opponents": opp[0].tolist(),
    "seat_alive": alive[0].tolist(),
    "self_deck": deck[0].tolist(),
    "entities": ent[0].tolist(),
    "entity_mask": emask[0].tolist(),
    "history": hist[0].tolist(),
    "history_mask": hmask[0].tolist(),
    "actions": act[0].tolist(),
    "offsets": offs[0].tolist(),
    "target_seats": ts[0].tolist(),
    "target_entities": te[0].tolist(),
    "logits": out["logits"][0].tolist(),
    "value": float(out["values"][0].item()),
    "seat_win_probs": out["seat_win_probs"][0].tolist(),
    "val_std": out["val_std"][0].tolist(),
}}
Path({ref_path:?}).write_text(json.dumps(payload))
"#,
            manifest = manifest_path.to_str().unwrap(),
            ref_path = ref_path.to_str().unwrap(),
        );

        let py_bin_owned = std::env::var("PYTHON").unwrap_or_else(|_| "python3".to_string());
        let py_bin = py_bin_owned.as_str();
        let status = Command::new(py_bin)
            .arg("-c")
            .arg(&py_script)
            .current_dir(repo_root())
            .env("PYTHONPATH", repo_root().join("src"))
            .output()
            .expect("spawn python for V13 val_std export");
        assert!(
            status.status.success(),
            "Python V13 val_std export failed:
stdout: {}
stderr: {}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        );

        let ref_val: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&ref_path).unwrap()).unwrap();
        let mut global = [0.0f32; GLOBAL_DIM];
        for (i, v) in ref_val["global"].as_array().unwrap().iter().enumerate() {
            global[i] = v.as_f64().unwrap() as f32;
        }
        let mut opponents = [[0.0f32; OPP_DIM]; OPP_SLOTS];
        for (s, row) in ref_val["opponents"].as_array().unwrap().iter().enumerate() {
            for (k, v) in row.as_array().unwrap().iter().enumerate() {
                opponents[s][k] = v.as_f64().unwrap() as f32;
            }
        }
        let mut seat_alive = [0.0f32; 4];
        for (i, v) in ref_val["seat_alive"].as_array().unwrap().iter().enumerate() {
            seat_alive[i] = v.as_f64().unwrap() as f32;
        }
        let mut self_deck = [0.0f32; DECK_DIM];
        for (i, v) in ref_val["self_deck"].as_array().unwrap().iter().enumerate() {
            self_deck[i] = v.as_f64().unwrap() as f32;
        }
        let entities: Vec<[f32; ENTITY_DIM]> = ref_val["entities"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let mut a = [0.0f32; ENTITY_DIM];
                for (i, v) in r.as_array().unwrap().iter().enumerate() {
                    a[i] = v.as_f64().unwrap() as f32;
                }
                a
            })
            .collect();
        let entity_mask: Vec<f32> = ref_val["entity_mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let history: Vec<[f32; HISTORY_DIM]> = ref_val["history"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let mut a = [0.0f32; HISTORY_DIM];
                for (i, v) in r.as_array().unwrap().iter().enumerate() {
                    a[i] = v.as_f64().unwrap() as f32;
                }
                a
            })
            .collect();
        let history_mask: Vec<f32> = ref_val["history_mask"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let actions: Vec<[f32; ACTION_DIM]> = ref_val["actions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let mut a = [0.0f32; ACTION_DIM];
                for (i, v) in r.as_array().unwrap().iter().enumerate() {
                    a[i] = v.as_f64().unwrap() as f32;
                }
                a
            })
            .collect();
        let offsets: Vec<f32> = ref_val["offsets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        let target_seats: Vec<i64> = ref_val["target_seats"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        let target_entities: Vec<i64> = ref_val["target_entities"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();

        let state = EncodedState {
            global,
            opponents,
            seat_alive,
            self_deck,
            entities,
            entity_mask,
            entity_object_ids: vec![1, 2, 3, 4],
            history,
            history_mask,
        };
        let enc_actions = EncodedActions {
            actions,
            offsets,
            target_seats,
            target_entities,
            group_ids: vec![0, 1, 2],
            surface: "priority",
        };
        let mut expected_val_std = [0.0f32; 4];
        for (i, v) in ref_val["val_std"].as_array().unwrap().iter().enumerate() {
            expected_val_std[i] = v.as_f64().unwrap() as f32;
        }

        // 1. CPU session pool single + batched
        let cpu_eval = OnnxV9Evaluator::load_with_full_options(
            &manifest_path,
            None,
            OrtDevice::Cpu,
            1,
            0,
            false,
        )
        .expect("load V13 CPU evaluator");
        assert!(cpu_eval.has_val_std_output(), "V13 encoder must expose val_std");
        assert!(cpu_eval.has_belief_outputs(), "V13 encoder must expose opp_belief_probs");

        let single_out = cpu_eval.evaluate(&state, &enc_actions);
        let got_std = single_out.val_std.expect("single EvalOutput must populate val_std");
        for i in 0..4 {
            assert!(
                (got_std[i] - expected_val_std[i]).abs() < 1e-4,
                "val_std[{i}] mismatch: got={}, expected={}",
                got_std[i],
                expected_val_std[i]
            );
        }
        assert!(got_std[0] > 0.0, "alive seat 0 HL-Gauss val_std must be > 0");
        assert!(got_std[2].abs() < 1e-6 && got_std[3].abs() < 1e-6, "dead seats must have 0 val_std");

        // 2. Dynamic BatchedWorker path (forced batching)
        let batch_eval = OnnxV9Evaluator::load_with_full_options(
            &manifest_path,
            None,
            OrtDevice::Cpu,
            8,
            200,
            true,
        )
        .expect("load V13 BatchedWorker evaluator");
        assert!(batch_eval.is_dynamic_batch());
        assert!(batch_eval.has_val_std_output());

        let (state2, act2) = make_deterministic_eval_case(77, 4, 2, 12, [1.0, 1.0, 0.0, 0.0]);
        let single_out2 = cpu_eval.evaluate(&state2, &act2);
        let items = [(&state, &enc_actions), (&state2, &act2)];
        let cpu_batch = cpu_eval.evaluate_batch(&items);
        let worker_batch = batch_eval.evaluate_batch(&items);
        assert_eval_outputs_close(&cpu_batch[0], &single_out, 1e-5, "v13 cpu_batch[0]");
        assert_eval_outputs_close(&cpu_batch[1], &single_out2, 1e-5, "v13 cpu_batch[1]");
        assert_eval_outputs_close(&worker_batch[0], &single_out, 1e-5, "v13 worker_batch[0]");
        assert_eval_outputs_close(&worker_batch[1], &single_out2, 1e-5, "v13 worker_batch[1]");

        drop(batch_eval);
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
