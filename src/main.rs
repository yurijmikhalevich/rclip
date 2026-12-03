//! Times rclip's visual model on the CPU and on the GPU providers picked at build time, on the same inputs.
//! The configurations take turns in rounds, so that warming up, throttling, or background load affects them alike.
//! Usage: gpu-bench <path to visual.onnx>
use std::time::{Duration, Instant};

use ort::ep::ExecutionProviderDispatch;
use ort::session::Session;
use ort::value::Tensor;

const IMAGE: usize = 3 * 256 * 256;
const MODEL_URL: &str =
  "https://huggingface.co/yurijmikhalevich/rclip-models/resolve/main/ViT-B-32-256-datacomp_s34b_b86k/visual.onnx";
const ROUNDS: usize = 3;
/// Each configuration runs for at least this long, and at least `MIN_BATCHES` batches, in each round, so that a slow
/// CPU's rate rests on more than a batch or two.
const ROUND: Duration = Duration::from_secs(10);
const MIN_BATCHES: usize = 3;

struct Config {
  name: String,
  session: usize,
  batch: usize,
  rates: Vec<f64>,
}

fn main() {
  let Some(model) = std::env::args().nth(1) else {
    eprintln!("usage: gpu-bench <path to visual.onnx>\ndownload the model from {MODEL_URL}");
    std::process::exit(2);
  };
  print_system();

  let env = ort::init().with_name("gpu-bench").with_telemetry(false).build().expect("ONNX Runtime initializes");
  let mut state = 1u64;
  let input: Vec<f32> = (0..32 * IMAGE)
    .map(|_| {
      state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
      ((state >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
    })
    .collect();
  let threads = std::thread::available_parallelism().map_or(1, usize::from);

  // Loads each provider and runs its first batches, which compile its kernels; the CPU's output is the reference.
  let mut sessions = Vec::new();
  let mut configs = Vec::new();
  let mut reference: Option<Vec<f32>> = None;
  let mut providers = vec![("CPU (ONNX Runtime)", None, &[8][..])];
  providers.extend(gpu_providers().into_iter().map(|(name, provider, batches)| (name, Some(provider), batches)));
  for (name, provider, batches) in providers {
    let started = Instant::now();
    let load = || -> ort::Result<Session> {
      Session::builder(&env)?
        .with_intra_threads(threads)?
        .with_execution_providers(provider.into_iter().collect::<Vec<_>>())?
        .commit_from_file(&model)
    };
    let mut session = match load() {
      Ok(session) => session,
      Err(error) => {
        println!("{name}: unavailable: {error}");
        continue;
      }
    };
    let load = started.elapsed();
    let mut usable = Vec::new();
    for &batch in batches {
      let started = Instant::now();
      match run(&mut session, &input, batch) {
        Ok(output) => {
          let first = started.elapsed();
          let agreement = match &reference {
            Some(reference) => format!(", min cosine to CPU {:.5}", cosine(&output[..8 * 512], reference)),
            None => {
              reference = Some(output[..8 * 512].to_vec());
              String::new()
            }
          };
          println!("{name}, batch {batch}: loaded in {:.1} s, first batch {:.1} s{agreement}", load.as_secs_f64(), first.as_secs_f64());
          usable.push(batch);
        }
        Err(error) => println!("{name}, batch {batch}: failed: {error}"),
      }
    }
    if !usable.is_empty() {
      configs.extend(usable.into_iter().map(|batch| Config { name: format!("{name}, batch {batch}"), session: sessions.len(), batch, rates: Vec::new() }));
      sessions.push(session);
    }
  }

  for round in 1..=ROUNDS {
    eprintln!("round {round} of {ROUNDS}");
    for config in &mut configs {
      let session = &mut sessions[config.session];
      let started = Instant::now();
      let mut images = 0;
      while started.elapsed() < ROUND || images < MIN_BATCHES * config.batch {
        run(session, &input, config.batch).expect("a batch that ran once runs again");
        images += config.batch;
      }
      config.rates.push(images as f64 / started.elapsed().as_secs_f64());
    }
  }
  println!("images/s, median of {ROUNDS} rounds of {} s (min–max):", ROUND.as_secs());
  for mut config in configs {
    config.rates.sort_by(f64::total_cmp);
    let (min, max) = (config.rates[0], config.rates[config.rates.len() - 1]);
    println!("  {}: {:.1} ({min:.1}–{max:.1})", config.name, config.rates[config.rates.len() / 2]);
  }
}

fn gpu_providers() -> Vec<(&'static str, ExecutionProviderDispatch, &'static [usize])> {
  #[allow(unused_mut)]
  let mut providers: Vec<(&'static str, ExecutionProviderDispatch, &'static [usize])> = Vec::new();
  #[cfg(feature = "webgpu")]
  providers.push(("WebGPU (Dawn)", ort::ep::WebGPU::default().build().error_on_failure(), &[8, 32]));
  #[cfg(feature = "openvino")]
  {
    providers.push(("OpenVINO GPU", ort::ep::OpenVINO::default().with_device_type("GPU").build().error_on_failure(), &[8, 32]));
    providers.push(("OpenVINO CPU", ort::ep::OpenVINO::default().with_device_type("CPU").build().error_on_failure(), &[8]));
  }
  #[cfg(feature = "cuda")]
  providers.push(("CUDA", ort::ep::CUDA::default().build().error_on_failure(), &[8, 32]));
  providers
}

fn run(session: &mut Session, input: &[f32], batch: usize) -> ort::Result<Vec<f32>> {
  let tensor = Tensor::from_array(([batch as i64, 3, 256, 256], input[..batch * IMAGE].to_vec()))?;
  let outputs = session.run(ort::inputs![tensor])?;
  Ok(outputs[0].try_extract_tensor::<f32>()?.1.to_vec())
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
  a.chunks(512)
    .zip(b.chunks(512))
    .map(|(x, y)| {
      let dot: f64 = x.iter().zip(y).map(|(p, q)| f64::from(*p) * f64::from(*q)).sum();
      let norm = |v: &[f32]| v.iter().map(|p| f64::from(*p).powi(2)).sum::<f64>().sqrt();
      dot / norm(x) / norm(y)
    })
    .fold(1.0, f64::min)
}

fn print_system() {
  let system = sysinfo::System::new_with_specifics(
    sysinfo::RefreshKind::nothing().with_cpu(sysinfo::CpuRefreshKind::nothing()).with_memory(sysinfo::MemoryRefreshKind::nothing().with_ram()),
  );
  let cpu = system.cpus().first().map_or("unknown".into(), |cpu| cpu.brand().trim().to_string());
  println!("gpu-bench {}", env!("CARGO_PKG_VERSION"));
  println!(
    "OS: {} {}",
    sysinfo::System::name().unwrap_or_default(),
    sysinfo::System::os_version().unwrap_or_default()
  );
  println!("CPU: {cpu}, {} threads, {:.0} GB RAM", system.cpus().len(), system.total_memory() as f64 / 1e9);
  for gpu in vulkan_gpus() {
    println!("GPU: {gpu}");
  }
}

fn vulkan_gpus() -> Vec<String> {
  use ash::vk;
  // SAFETY: plain Vulkan calls with valid arguments; the instance is destroyed after its last use.
  unsafe {
    let entry = match ash::Entry::load() {
      Ok(entry) => entry,
      Err(_) => return vec!["none found: no Vulkan loader".into()],
    };
    let instance = match entry.create_instance(&vk::InstanceCreateInfo::default(), None) {
      Ok(instance) => instance,
      Err(error) => return vec![format!("none found: Vulkan has no driver ({error})")],
    };
    let gpus = instance
      .enumerate_physical_devices()
      .unwrap_or_default()
      .into_iter()
      .map(|device| {
        let properties = instance.get_physical_device_properties(device);
        let name = properties.device_name_as_c_str().map_or("?".into(), |name| name.to_string_lossy().into_owned());
        let version = properties.api_version;
        format!(
          "{name} ({:?}, Vulkan {}.{}, driver version {:#x})",
          properties.device_type,
          vk::api_version_major(version),
          vk::api_version_minor(version),
          properties.driver_version
        )
      })
      .collect();
    instance.destroy_instance(None);
    gpus
  }
}

