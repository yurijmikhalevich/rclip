use std::path::Path;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result};
use ort::environment::Environment;
use ort::ep::ExecutionProviderDispatch;
use ort::logging::LogLevel;
use ort::session::Session;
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

/// Checked before trying WebGPU: Dawn, which it runs on, would also take a CPU that emulates a GPU, such as Mesa's
/// lavapipe, which runs the model about 15 times slower than ONNX Runtime's CPU kernels, and it prints warnings when
/// it finds no GPU.
#[cfg(feature = "webgpu")]
fn has_vulkan_gpu() -> bool {
  use ash::vk;
  // SAFETY: plain Vulkan calls with valid arguments; the instance is destroyed after its last use.
  unsafe {
    let Ok(entry) = ash::Entry::load() else { return false };
    let Ok(instance) = entry.create_instance(&vk::InstanceCreateInfo::default(), None) else { return false };
    let devices = instance.enumerate_physical_devices().unwrap_or_default();
    let gpu = devices
      .into_iter()
      .any(|device| instance.get_physical_device_properties(device).device_type != vk::PhysicalDeviceType::CPU);
    instance.destroy_instance(None);
    gpu
  }
}

pub struct OnnxModel {
  // `Session::run` needs exclusive access.
  session: Mutex<Session>,
}

impl OnnxModel {
  pub fn load(path: &Path) -> Result<Self> {
    Self::load_with(path, &[])
  }

  /// Loads the model onto the GPU when rclip is built with WebGPU and Vulkan reports a GPU, and onto the CPU
  /// otherwise, or when WebGPU fails to load it, as when the GPU is out of memory.
  pub fn load_for_indexing(path: &Path) -> Result<Self> {
    #[cfg(feature = "webgpu")]
    if has_vulkan_gpu() {
      if let Ok(model) = Self::load_with(path, &[ort::ep::WebGPU::default().build()]) {
        return Ok(model);
      }
    }
    Self::load(path)
  }

  fn load_with(path: &Path, execution_providers: &[ExecutionProviderDispatch]) -> Result<Self> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let load = || -> ort::Result<Session> {
      Session::builder(environment().map_err(|error| ort::Error::new(error.to_string()))?)?
        .with_log_level(LogLevel::Error)?
        .with_intra_threads(threads)?
        .with_execution_providers(execution_providers)?
        .commit_from_file(path)
    };
    let session = load().with_context(|| format!("cannot load the model at {}", path.display()))?;
    Ok(OnnxModel { session: Mutex::new(session) })
  }

  /// Runs the model on a row-major input of the given shape and returns the flat output.
  pub fn run<T>(&self, shape: &[usize], input: Vec<T>) -> Result<Vec<f32>>
  where
    T: ort::value::PrimitiveTensorElementType + std::fmt::Debug + Clone + 'static,
  {
    let shape: Vec<i64> = shape.iter().map(|&dim| dim as i64).collect();
    let tensor = Tensor::from_array((shape, input)).context("cannot create the model input")?;
    let mut session = self.session.lock().expect("the session lock is never poisoned");
    let outputs = session.run(ort::inputs!["input" => tensor]).context("model inference failed")?;
    let (_, features) = outputs["output"].try_extract_tensor::<f32>().context("unexpected model output")?;
    Ok(features.to_vec())
  }
}
