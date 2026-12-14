use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result};
use ort::environment::Environment;
use ort::logging::LogLevel;
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::session::{InMemorySession, Session};
use ort::value::Tensor;

fn environment() -> Result<&'static Environment> {
  static ENVIRONMENT: OnceLock<Environment> = OnceLock::new();
  if ENVIRONMENT.get().is_none() {
    // Microsoft's builds of ONNX Runtime send usage telemetry by default; rclip opts out.
    let environment =
      ort::init().with_name("rclip").with_telemetry(false).build().context("cannot initialize ONNX Runtime")?;
    let _ = ENVIRONMENT.set(environment);
  }
  Ok(ENVIRONMENT.get().expect("the environment was just initialized"))
}

/// Identifies the build of ONNX Runtime, whose own model format and optimizations may change between builds.
pub fn runtime_build_id() -> u64 {
  let mut hasher = DefaultHasher::new();
  ort::info().hash(&mut hasher);
  hasher.finish()
}

pub struct OnnxModel {
  // `Session::run` needs exclusive access.
  session: Mutex<AnySession>,
}

enum AnySession {
  File(Session),
  Mapped(MappedSession),
}

struct MappedSession {
  // Declared first, so it is dropped before the bytes it runs on.
  session: InMemorySession<'static>,
  _bytes: memmap2::Mmap,
}

fn builder() -> ort::Result<SessionBuilder> {
  let threads = std::thread::available_parallelism().map_or(1, usize::from);
  Ok(
    Session::builder(environment().map_err(|error| ort::Error::new(error.to_string()))?)?
      .with_log_level(LogLevel::Error)?
      .with_intra_threads(threads)?,
  )
}

impl OnnxModel {
  pub fn load(path: &Path) -> Result<Self> {
    let session = builder().and_then(|mut builder| builder.commit_from_file(path));
    let session = session.with_context(|| format!("cannot load the model at {}", path.display()))?;
    Ok(OnnxModel { session: Mutex::new(AnySession::File(session)) })
  }

  /// Writes `model` to `cache` in ONNX Runtime's own format, optimized only in ways that suit every CPU, so a
  /// data directory shared by several machines stays correct.
  pub fn write_cache(model: &Path, cache: &Path) -> Result<()> {
    builder()
      .and_then(|builder| {
        builder
          .with_optimization_level(GraphOptimizationLevel::Level2)?
          .with_prepacking(false)?
          .with_config_entry("session.save_model_format", "ORT")?
          .with_optimized_model_path(cache)?
          .commit_from_file(model)
      })
      .with_context(|| format!("cannot write {}", cache.display()))?;
    Ok(())
  }

  /// Loads a model from the `cache` written by [`OnnxModel::write_cache`], memory-mapped and used in place, which
  /// starts several times faster than loading `model` and copying its weights. Without `prepacking`, the model
  /// loads faster but runs slower, which pays off only when it runs once.
  pub fn load_cached(model: &Path, cache: &Path, prepacking: bool) -> Result<Self> {
    let mapped = || -> Result<MappedSession> {
      let file = std::fs::File::open(cache)?;
      // SAFETY: caches are written whole and renamed into place, never changed in place.
      let bytes = unsafe { memmap2::Mmap::map(&file) }?;
      // SAFETY: the mapping stays at the same address while `bytes` lives, and the session that borrows it is
      // dropped first.
      let borrowed: &'static [u8] = unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
      let session = builder().and_then(|builder| {
        builder
          .with_prepacking(prepacking)?
          .with_config_entry("session.use_ort_model_bytes_for_initializers", "1")?
          .commit_from_memory_directly(borrowed)
      })?;
      Ok(MappedSession { session, _bytes: bytes })
    };
    if cache.is_file() {
      match mapped() {
        Ok(session) => return Ok(OnnxModel { session: Mutex::new(AnySession::Mapped(session)) }),
        // The next run writes it again.
        Err(_) => _ = std::fs::remove_file(cache),
      }
    }
    let session = builder().and_then(|builder| builder.with_prepacking(prepacking)?.commit_from_file(model));
    let session = session.with_context(|| format!("cannot load the model at {}", model.display()))?;
    Ok(OnnxModel { session: Mutex::new(AnySession::File(session)) })
  }

  /// Runs the model on a row-major input of the given shape and returns the flat output.
  pub fn run<T>(&self, shape: &[usize], input: Vec<T>) -> Result<Vec<f32>>
  where
    T: ort::value::PrimitiveTensorElementType + std::fmt::Debug + Clone + 'static,
  {
    let shape: Vec<i64> = shape.iter().map(|&dim| dim as i64).collect();
    let tensor = Tensor::from_array((shape, input)).context("cannot create the model input")?;
    let mut session = self.session.lock().expect("the session lock is never poisoned");
    let outputs = match &mut *session {
      AnySession::File(session) => session.run(ort::inputs!["input" => tensor]),
      AnySession::Mapped(mapped) => mapped.session.run(ort::inputs!["input" => tensor]),
    }
    .context("model inference failed")?;
    let (_, features) = outputs["output"].try_extract_tensor::<f32>().context("unexpected model output")?;
    Ok(features.to_vec())
  }
}
