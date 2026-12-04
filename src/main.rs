//! Times rclip's visual model on the CPU and on the GPU providers picked at build time, on the same inputs.
//! The configurations take turns in rounds, so that warming up, throttling, or background load affects them alike.
//! Usage: gpu-bench <path to visual.onnx>
//! A WebGPU build reruns itself with `low-power` as the second argument when Dawn picks another GPU for low power,
//! since ONNX Runtime picks one GPU per process.
#[cfg(feature = "webgpu")]
mod dawn;

use std::io::Read;
use std::time::{Duration, Instant};

use ort::ep::ExecutionProviderDispatch;
use ort::session::Session;
use ort::value::Tensor;
use sha2::{Digest, Sha256};

const IMAGE: usize = 3 * 256 * 256;
const MODEL_URL: &str = "https://huggingface.co/yurijmikhalevich/rclip-models/resolve/17b9d07433aad73f70d338d8a1c7a4cef83887e0/ViT-B-32-256-datacomp_s34b_b86k/visual.onnx";
const MODEL_SHA256: &str = "3f7e6f94e5a34bc7ee8aba84aec0f963f56974ab405fbcd334c8e1c3f832bd2c";
const GPU_BATCHES: &[usize] = &[8, 32, 64, 128, 256, 512];
const ROUNDS: usize = 3;
/// Each configuration runs batches for this long in each round, at least one.
const ROUND: Duration = Duration::from_secs(10);
/// A GPU skips the batch sizes it would take longer than this to run. Windows resets a GPU that spends over 2 s on one
/// task, and a batch is dozens of tasks, the largest about a 36th of it, so each stays well under the limit.
const MAX_BATCH: Duration = Duration::from_secs(4);
/// Outputs less similar to the CPU's than this are flagged.
const MIN_COSINE: f64 = 0.99;

/// GPUs past the first that a provider tries by number.
#[cfg(any(feature = "openvino", feature = "cuda"))]
const MORE_GPUS: usize = 3;
/// The errors of a GPU that doesn't exist, from CUDA and from OpenVINO, which says why only in its log.
const MISSING_GPU: [&str; 2] = ["invalid device ordinal", "Failed to load provider OpenVINO"];

struct Provider {
  name: String,
  provider: Option<ExecutionProviderDispatch>,
  batches: &'static [usize],
  /// Whether it runs on a software renderer, such as Windows' WARP or Mesa's llvmpipe, which is timed once only
  /// because it would take many minutes.
  software: bool,
  /// A GPU past the first, tried only when the previous one loaded; one that doesn't exist fails silently.
  extra: bool,
}

struct Config {
  name: String,
  session: usize,
  batch: usize,
  rates: Vec<f64>,
  error: Option<String>,
  matches_cpu: bool,
}

fn main() {
  let Some(model) = std::env::args().nth(1) else {
    eprintln!("usage: gpu-bench <path to visual.onnx>\ndownload the model from {MODEL_URL}");
    std::process::exit(2);
  };
  let low_power = std::env::args().nth(2).is_some_and(|argument| argument == "low-power");
  print_system();
  if let Err(error) = check_model(&model) {
    println!("{}", private(&error));
    std::process::exit(1);
  }
  let (providers, another_low_power_gpu) = gpu_providers(low_power);
  bench(&model, providers);
  if another_low_power_gpu {
    println!("== webgpu, low-power");
    let status = std::process::Command::new(std::env::current_exe().expect("gpu-bench knows its path"))
      .args([&model, "low-power"])
      .status();
    if !status.as_ref().is_ok_and(|status| status.success()) {
      println!("the low-power run failed: {status:?}");
    }
  }
}

fn bench(model: &str, gpu_providers: Vec<Provider>) {
  let env = ort::init().with_name("gpu-bench").with_telemetry(false).build().expect("ONNX Runtime initializes");
  let mut state = 1u64;
  let mut random = move || {
    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (state >> 40) as f32 / (1u64 << 24) as f32
  };
  // 8 images, repeated to fill the largest batch, so that every output can be checked against the CPU's 8
  let images: Vec<f32> = (0..8 * IMAGE).map(|_| random() * 4.0 - 2.0).collect();
  let input = images.repeat(GPU_BATCHES[GPU_BATCHES.len() - 1] / 8);
  let threads = std::thread::available_parallelism().map_or(1, usize::from);

  // Loads each provider and runs two batches per batch size: the first compiles the provider's kernels, the second
  // estimates its rate. The CPU's output is the reference.
  let mut sessions = Vec::new();
  let mut configs = Vec::new();
  let mut reference: Option<Vec<f32>> = None;
  let cpu =
    Provider { name: "CPU (ONNX Runtime)".into(), provider: None, batches: &[8], software: false, extra: false };
  let mut previous_failed = false;
  for Provider { name, provider, batches, software, extra } in std::iter::once(cpu).chain(gpu_providers) {
    if extra && previous_failed {
      continue;
    }
    let started = Instant::now();
    let load_session = || -> ort::Result<Session> {
      Session::builder(&env)?
        .with_intra_threads(threads)?
        .with_execution_providers(provider.clone().into_iter().collect::<Vec<_>>())?
        .commit_from_file(model)
    };
    let session = load_session();
    let load = started.elapsed();
    let mut session = match session {
      Ok(session) => session,
      Err(error) => {
        previous_failed = true;
        let error = private(&error.to_string());
        if !(extra && MISSING_GPU.iter().any(|missing| error.contains(missing))) {
          println!("{name}: unavailable: {error}");
        }
        continue;
      }
    };
    previous_failed = false;
    if let Some(provider) = &provider {
      println!("{name}: {}", placement(&env, model, provider));
    }
    let mut usable = Vec::new();
    let mut rate = None;
    let mut matches_cpu = true;
    for &batch in batches {
      if rate.is_some_and(|rate: f64| batch as f64 / rate > MAX_BATCH.as_secs_f64()) {
        println!(
          "{name}: batches of {batch} or more would take over {} s each, so they're skipped",
          MAX_BATCH.as_secs()
        );
        break;
      }
      let started = Instant::now();
      let output = run(&mut session, &input, batch);
      let first = started.elapsed();
      let started = Instant::now();
      let output = match output.and_then(|output| run(&mut session, &input, batch).map(|_| output)) {
        Ok(output) => output,
        Err(error) => {
          println!("{name}, batch {batch}: failed: {}", private(&error.to_string()));
          break;
        }
      };
      rate = Some(batch as f64 / started.elapsed().as_secs_f64());
      let mut summary = format!(
        "{name}, batch {batch}: loaded in {:.1} s, first batch {:.1} s",
        load.as_secs_f64(),
        first.as_secs_f64()
      );
      match &reference {
        None => reference = Some(output),
        Some(reference) => {
          let cosine = cosine(&output, reference);
          summary += &format!(", min cosine to CPU {cosine:.5}");
          if cosine.is_nan() || cosine < MIN_COSINE {
            matches_cpu = false;
            summary += " (doesn't match the CPU's output)";
          }
        }
      }
      println!("{summary}");
      if software {
        println!(
          "{name}, batch {batch}: {:.2} images/s on a software renderer, as there is no hardware GPU, so not timed further",
          rate.unwrap_or_default()
        );
        break;
      }
      usable.push(batch);
    }
    if !usable.is_empty() {
      configs.extend(usable.into_iter().map(|batch| Config {
        name: format!("{name}, batch {batch}"),
        session: sessions.len(),
        batch,
        rates: Vec::new(),
        error: None,
        matches_cpu,
      }));
      sessions.push(session);
    }
  }

  // Shuffles the order every round, so that no configuration always runs in the coolest or hottest spot.
  for round in 1..=ROUNDS {
    println!("round {round} of {ROUNDS}");
    let mut order: Vec<usize> = (0..configs.len()).collect();
    for index in (1..order.len()).rev() {
      order.swap(index, (random() * (index + 1) as f32) as usize % (index + 1));
    }
    for index in order {
      let config = &mut configs[index];
      if config.error.is_some() {
        continue;
      }
      let session = &mut sessions[config.session];
      // untimed, since a session that ran another batch size may reallocate its buffers first
      if let Err(error) = run(session, &input, config.batch) {
        config.error = Some(format!("failed in round {round}: {}", private(&error.to_string())));
        println!("  {}: {}", config.name, config.error.as_deref().unwrap_or_default());
        continue;
      }
      let started = Instant::now();
      let mut images = 0;
      loop {
        if let Err(error) = run(session, &input, config.batch) {
          config.error = Some(format!("failed in round {round}: {}", private(&error.to_string())));
          break;
        }
        images += config.batch;
        if started.elapsed() >= ROUND {
          break;
        }
      }
      match &config.error {
        Some(error) => println!("  {}: {error}", config.name),
        None => {
          config.rates.push(images as f64 / started.elapsed().as_secs_f64());
          println!("  {}: {:.1} images/s", config.name, config.rates[config.rates.len() - 1]);
        }
      }
    }
  }
  println!("images/s, median of {ROUNDS} rounds of {} s (min-max):", ROUND.as_secs());
  for mut config in configs {
    if let Some(error) = config.error {
      println!("  {}: {error}", config.name);
      continue;
    }
    config.rates.sort_by(f64::total_cmp);
    let (min, max) = (config.rates[0], config.rates[config.rates.len() - 1]);
    let mismatch = if config.matches_cpu { "" } else { ", doesn't match the CPU's output" };
    println!("  {}: {:.1} ({min:.1}-{max:.1}){mismatch}", config.name, config.rates[config.rates.len() / 2]);
  }
}

/// The GPU providers, and whether WebGPU should also run with the low-power GPU, which Dawn picks differently.
fn gpu_providers(low_power: bool) -> (Vec<Provider>, bool) {
  let gpu = |name: String, provider: ExecutionProviderDispatch, software: bool, extra: bool| Provider {
    name,
    provider: Some(provider.error_on_failure()),
    batches: GPU_BATCHES,
    software,
    extra,
  };
  #[allow(unused_mut)]
  let mut providers = Vec::new();
  #[cfg(not(feature = "webgpu"))]
  let another_low_power_gpu = false;
  #[cfg(feature = "webgpu")]
  let another_low_power_gpu = {
    use ort::ep::ArbitrarilyConfigurableExecutionProvider;
    let power = if low_power { "low-power" } else { "high-performance" };
    // what rclip would pay to find out that Dawn has only a software renderer before falling back to the CPU
    let started = Instant::now();
    let Some(dawn) = dawn::Dawn::new(true) else {
      println!("Dawn: no instance");
      return (providers, false);
    };
    let instance = started.elapsed();
    let started = Instant::now();
    let high = dawn.adapter(false, false);
    let adapter = started.elapsed();
    println!(
      "Dawn check: instance in {:.1} ms, high-performance adapter and its info in {:.1} ms",
      instance.as_secs_f64() * 1000.0,
      adapter.as_secs_f64() * 1000.0
    );
    let low = dawn.adapter(true, false);
    let fallback = dawn.adapter(false, true);
    for (preference, adapter) in [("high-performance", &high), ("low-power", &low), ("fallback", &fallback)] {
      println!("Dawn adapter, {preference}: {}", adapter.as_ref().map_or("none", |adapter| &adapter.description));
    }
    let another_low_power_gpu =
      !low_power && low.as_ref().zip(high.as_ref()).is_some_and(|(low, high)| low.id != high.id);
    let adapter = if low_power { low } else { high };
    let software = adapter.as_ref().is_some_and(|adapter| adapter.software);
    let webgpu = ort::ep::WebGPU::default().with_arbitrary_config("powerPreference", power).build();
    providers.push(gpu(format!("WebGPU (Dawn), {power}"), webgpu, software, false));
    // ONNX Runtime takes a device it didn't create by address, under a context ID other than its own, 0
    match adapter.as_ref().and_then(|adapter| dawn.device(adapter)) {
      Some((instance, device)) => {
        let webgpu = ort::ep::WebGPU::default()
          .with_device_id(1)
          .with_arbitrary_config("webgpuInstance", instance)
          .with_arbitrary_config("webgpuDevice", device)
          .build();
        let mut provider = gpu(format!("WebGPU (Dawn), {power}, own device"), webgpu, software, false);
        provider.batches = &[8, 32, 128];
        providers.push(provider);
      }
      None => println!("WebGPU (Dawn), {power}, own device: Dawn created no device"),
    }
    // Dawn compiles shaders with DXC, which rclip would have to ship next to it, or with Windows' own FXC
    #[cfg(windows)]
    {
      let adapter = dawn::Dawn::new(false).and_then(|fxc| Some((fxc.adapter(low_power, false)?, fxc)));
      match adapter.and_then(|(adapter, fxc)| fxc.device(&adapter)) {
        Some((instance, device)) => {
          let webgpu = ort::ep::WebGPU::default()
            .with_device_id(2)
            .with_arbitrary_config("webgpuInstance", instance)
            .with_arbitrary_config("webgpuDevice", device)
            .build();
          let mut provider = gpu(format!("WebGPU (Dawn), {power}, own device, FXC"), webgpu, software, false);
          provider.batches = &[8, 32, 128];
          providers.push(provider);
        }
        None => println!("WebGPU (Dawn), {power}, own device, FXC: Dawn created no device"),
      }
    }
    another_low_power_gpu
  };
  #[cfg(feature = "openvino")]
  {
    let openvino = |device: &str| ort::ep::OpenVINO::default().with_device_type(device).build();
    providers.extend(
      (0..=MORE_GPUS)
        .map(|index| gpu(format!("OpenVINO GPU.{index} (FP16)"), openvino(&format!("GPU.{index}")), false, index > 0)),
    );
    let cpu = Some(openvino("CPU").error_on_failure());
    providers.push(Provider {
      name: "OpenVINO CPU".into(),
      provider: cpu,
      batches: &[8],
      software: false,
      extra: false,
    });
  }
  #[cfg(feature = "cuda")]
  providers.extend((0..=MORE_GPUS).map(|index| {
    gpu(
      format!("CUDA, GPU {index} (TF32 on RTX 30 and newer)"),
      ort::ep::CUDA::default().with_device_id(index as i32).build(),
      false,
      index > 0,
    )
  }));
  let _ = low_power;
  (providers, another_low_power_gpu)
}

/// Where ONNX Runtime places the model's operators with `provider`, from its verbose log while loading it in a session
/// of its own, so that the log stays out of the timed sessions. Operators the provider lacks run on the CPU, which
/// would make its results partly the CPU's; the types of those show whether they matter.
fn placement(env: &ort::environment::Environment, model: &str, provider: &ExecutionProviderDispatch) -> String {
  let messages = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
  let log = messages.clone();
  let logger: ort::logging::LoggerFunction =
    std::sync::Arc::new(move |_: ort::logging::LogLevel, _: &str, _: &str, _: &str, message: &str| {
      log.lock().unwrap().push(message.to_string());
    });
  let load = || -> ort::Result<Session> {
    Session::builder(env)?
      .with_log_level(ort::logging::LogLevel::Verbose)?
      .with_log_verbosity(1)?
      .with_logger(logger)?
      .with_execution_providers([provider.clone()])?
      .commit_from_file(model)
  };
  drop(load());
  // the log lists each provider as " Node(s) placed on [<provider>]. Number of nodes: <n>", then its operators as
  // "  <type> (<name>)"
  let mut counts = Vec::new();
  let mut cpu_types: Vec<(String, usize)> = Vec::new();
  let mut on_cpu = false;
  for message in messages.lock().unwrap().iter() {
    if let Some(rest) = message.trim().strip_prefix("Node(s) placed on [") {
      let (placed_on, count) = rest.split_once("]. Number of nodes: ").unwrap_or((rest, "?"));
      on_cpu = placed_on == "CPUExecutionProvider";
      counts.push(format!("{count} on {placed_on}"));
    } else if on_cpu && let Some((kind, _)) = message.trim().split_once(" (") {
      match cpu_types.iter_mut().find(|(known, _)| known == kind) {
        Some((_, count)) => *count += 1,
        None => cpu_types.push((kind.to_string(), 1)),
      }
    }
  }
  if counts.is_empty() {
    return "operator placement unknown, as ONNX Runtime logged none".into();
  }
  cpu_types.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
  let cpu_types: Vec<String> = cpu_types.iter().map(|(kind, count)| format!("{kind} {count}")).collect();
  let cpu_types = if cpu_types.is_empty() { String::new() } else { format!("; on the CPU: {}", cpu_types.join(", ")) };
  format!("operators placed {}{cpu_types}", counts.join(", "))
}

fn run(session: &mut Session, input: &[f32], batch: usize) -> ort::Result<Vec<f32>> {
  let tensor = Tensor::from_array(([batch as i64, 3, 256, 256], input[..batch * IMAGE].to_vec()))?;
  let outputs = session.run(ort::inputs![tensor])?;
  Ok(outputs[0].try_extract_tensor::<f32>()?.1.to_vec())
}

fn check_model(path: &str) -> Result<(), String> {
  let mut file = std::fs::File::open(path).map_err(|error| format!("cannot open {path}: {error}"))?;
  let mut hasher = Sha256::new();
  let mut buffer = vec![0; 1 << 20];
  loop {
    let read = file.read(&mut buffer).map_err(|error| format!("cannot read {path}: {error}"))?;
    if read == 0 {
      break;
    }
    hasher.update(&buffer[..read]);
  }
  let digest: String = hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect();
  if digest == MODEL_SHA256 {
    Ok(())
  } else {
    Err(format!(
      "{path} is not the expected model (SHA-256 {digest}); delete it and download it again from {MODEL_URL}"
    ))
  }
}

/// Replaces the folders that may contain the user's name, so that the results can be shared as they are.
fn private(text: &str) -> String {
  let mut text = text.to_string();
  let bundle = std::env::current_exe().ok().and_then(|exe| Some(exe.parent()?.parent()?.to_path_buf()));
  let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).map(std::path::PathBuf::from);
  for (folder, replacement) in [(bundle, "."), (home, "~")] {
    if let Some(folder) = folder.filter(|folder| folder.as_os_str().len() > 1) {
      text = text.replace(&*folder.to_string_lossy(), replacement);
    }
  }
  text
}

/// The lowest cosine similarity between each embedding in `output` and the matching one in `reference`, which repeats.
fn cosine(output: &[f32], reference: &[f32]) -> f64 {
  output
    .chunks(512)
    .zip(reference.chunks(512).cycle())
    .map(|(x, y)| {
      let dot: f64 = x.iter().zip(y).map(|(p, q)| f64::from(*p) * f64::from(*q)).sum();
      let norm = |v: &[f32]| v.iter().map(|p| f64::from(*p).powi(2)).sum::<f64>().sqrt();
      dot / norm(x) / norm(y)
    })
    // f64::min would skip NaN
    .fold(1.0, |min, cosine| if cosine.is_nan() || cosine < min { cosine } else { min })
}

fn print_system() {
  let system = sysinfo::System::new_with_specifics(
    sysinfo::RefreshKind::nothing()
      .with_cpu(sysinfo::CpuRefreshKind::nothing())
      .with_memory(sysinfo::MemoryRefreshKind::nothing().with_ram()),
  );
  let cpu = system.cpus().first().map_or("unknown".into(), |cpu| cpu.brand().trim().to_string());
  println!("gpu-bench {}", env!("CARGO_PKG_VERSION"));
  println!("OS: {} {}", sysinfo::System::name().unwrap_or_default(), sysinfo::System::os_version().unwrap_or_default());
  println!("CPU: {cpu}, {} threads, {:.0} GB RAM", system.cpus().len(), system.total_memory() as f64 / 1e9);
  // timed, as rclip could list GPUs this way to decide whether to start Dawn
  let started = Instant::now();
  let gpus = vulkan_gpus();
  println!("GPU list (Vulkan): {:.1} ms", started.elapsed().as_secs_f64() * 1000.0);
  for gpu in gpus {
    println!("GPU (Vulkan): {gpu}");
  }
  #[cfg(windows)]
  {
    let started = Instant::now();
    let adapters = dxgi_adapters();
    println!("GPU list (DXGI): {:.1} ms", started.elapsed().as_secs_f64() * 1000.0);
    for adapter in adapters {
      println!("GPU (DXGI): {adapter}");
    }
    for adapter in d3d12_architectures() {
      println!("GPU (Direct3D 12): {adapter}");
    }
  }
}

/// Whether each adapter's memory is the system's, which is how Dawn tells integrated GPUs from discrete ones on
/// Windows, and how long creating the Direct3D 12 device to ask takes.
#[cfg(windows)]
fn d3d12_architectures() -> Vec<String> {
  use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
  use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_DATA_ARCHITECTURE, D3D12CreateDevice, ID3D12Device,
  };
  use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
  // SAFETY: plain DXGI and Direct3D 12 calls with valid arguments; each object is released when dropped.
  unsafe {
    let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else { return vec!["none: DXGI is unavailable".into()] };
    (0..)
      .map_while(|index| factory.EnumAdapters1(index).ok())
      .map(|adapter| {
        let name = adapter.GetDesc1().map_or("?".into(), |desc| {
          let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
          String::from_utf16_lossy(&desc.Description[..end])
        });
        let started = Instant::now();
        let mut device: Option<ID3D12Device> = None;
        let architecture = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).and_then(|()| {
          let device = device.expect("D3D12CreateDevice returns a device on success");
          let mut data = D3D12_FEATURE_DATA_ARCHITECTURE::default();
          device
            .CheckFeatureSupport(
              D3D12_FEATURE_ARCHITECTURE,
              (&raw mut data).cast(),
              size_of::<D3D12_FEATURE_DATA_ARCHITECTURE>() as u32,
            )
            .map(|()| if data.UMA.as_bool() { "shared memory (integrated)" } else { "own memory (discrete)" })
        });
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        match architecture {
          Ok(architecture) => format!("{name}: {architecture}, device and check in {elapsed:.1} ms"),
          Err(error) => format!("{name}: no Direct3D 12 device ({error}), in {elapsed:.1} ms"),
        }
      })
      .collect()
  }
}

/// The adapters Direct3D, which Dawn uses on Windows, can run on, including Windows' WARP software renderer.
#[cfg(windows)]
fn dxgi_adapters() -> Vec<String> {
  use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};
  // SAFETY: plain DXGI calls; each adapter is released when dropped.
  unsafe {
    let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
      return vec!["none found: DXGI is unavailable".into()];
    };
    (0..)
      .map_while(|index| factory.EnumAdapters1(index).ok())
      .filter_map(|adapter| adapter.GetDesc1().ok())
      .map(|desc| {
        let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..end]);
        let software = if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 { ", software" } else { "" };
        format!(
          "{name} ({} MB dedicated memory, {} MB shared{software}, vendor {:#06x})",
          desc.DedicatedVideoMemory / (1 << 20),
          desc.SharedSystemMemory / (1 << 20),
          desc.VendorId
        )
      })
      .collect()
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
      .map(|device| instance.get_physical_device_properties(device))
      .map(|properties| {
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
