//! Asks Dawn, the WebGPU implementation bundled with ONNX Runtime, which adapter it picks, so that results name the GPU
//! and software renderers are told apart by Dawn's own adapter type; and creates a Dawn device for ONNX Runtime, as rclip
//! could, to check that ONNX Runtime runs on a device it didn't create.
//! The declarations follow webgpu.h of this Dawn, which matches the webgpu-headers of 2025.
use std::ffi::{c_char, c_void};
use std::ptr::null;

#[repr(C)]
struct ChainedStruct {
  next: *const ChainedStruct,
  s_type: u32,
}

#[repr(C)]
struct TogglesDescriptor {
  chain: ChainedStruct,
  enabled_count: usize,
  enabled: *const *const c_char,
  disabled_count: usize,
  disabled: *const *const c_char,
}

impl TogglesDescriptor {
  fn new(enabled: &[*const c_char], disabled: &[*const c_char]) -> Self {
    Self {
      chain: ChainedStruct { next: null(), s_type: DAWN_TOGGLES_DESCRIPTOR },
      enabled_count: enabled.len(),
      enabled: enabled.as_ptr(),
      disabled_count: disabled.len(),
      disabled: disabled.as_ptr(),
    }
  }
}

#[repr(C)]
struct FutureWaitInfo {
  future: u64,
  completed: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct StringView {
  data: *const c_char,
  length: usize,
}

/// Dawn's C++ `DawnInstanceDescriptor`, whose search paths are a span of string views, laid out like `StringView`.
#[repr(C)]
struct DawnInstanceDescriptor {
  chain: ChainedStruct,
  search_paths: *const StringView,
  search_path_count: usize,
  platform: *const c_void,
  backend_validation_level: u32,
  begin_capture_on_startup: bool,
  logging_callback_info: [usize; 4],
}

#[repr(C)]
struct InstanceDescriptor {
  next: *const TogglesDescriptor,
  feature_count: usize,
  features: *const u32,
  limits: *const c_void,
}

#[repr(C)]
struct RequestAdapterOptions {
  next: *const TogglesDescriptor,
  feature_level: u32,
  power_preference: u32,
  force_fallback_adapter: u32,
  backend_type: u32,
  compatible_surface: *const c_void,
}

type RequestAdapterCallback = extern "C" fn(u32, *mut c_void, StringView, *mut c_void, *mut c_void);

#[repr(C)]
struct RequestAdapterCallbackInfo {
  next: *const c_void,
  mode: u32,
  callback: RequestAdapterCallback,
  userdata1: *mut c_void,
  userdata2: *mut c_void,
}

#[repr(C)]
struct AdapterInfo {
  next: *const c_void,
  vendor: StringView,
  architecture: StringView,
  device: StringView,
  description: StringView,
  backend_type: u32,
  adapter_type: u32,
  vendor_id: u32,
  device_id: u32,
  /// Room for fields newer Dawns add, which it fills in.
  rest: [u64; 16],
}

#[repr(C)]
struct SupportedFeatures {
  count: usize,
  features: *const u32,
}

#[repr(C)]
struct DeviceDescriptor {
  next: *const TogglesDescriptor,
  label: StringView,
  feature_count: usize,
  features: *const u32,
  limits: *const c_void,
  /// The default queue's descriptor, the device-lost callback, and the uncaptured-error callback, all unset.
  callbacks: [usize; 3 + 5 + 4],
}

unsafe extern "C" {
  fn wgpuCreateInstance(descriptor: *const InstanceDescriptor) -> *mut c_void;
  fn wgpuInstanceRequestAdapter(
    instance: *mut c_void,
    options: *const RequestAdapterOptions,
    callback: RequestAdapterCallbackInfo,
  ) -> u64;
  fn wgpuInstanceWaitAny(instance: *mut c_void, count: usize, futures: *mut FutureWaitInfo, timeout_ns: u64) -> u32;
  fn wgpuAdapterGetInfo(adapter: *mut c_void, info: *mut AdapterInfo) -> u32;
  fn wgpuAdapterInfoFreeMembers(info: AdapterInfo);
  fn wgpuAdapterGetFeatures(adapter: *mut c_void, features: *mut SupportedFeatures);
  fn wgpuAdapterGetLimits(adapter: *mut c_void, limits: *mut c_void) -> u32;
  fn wgpuAdapterCreateDevice(adapter: *mut c_void, descriptor: *const DeviceDescriptor) -> *mut c_void;
}

const STRLEN: usize = usize::MAX;
const SUCCESS: u32 = 1;
const WAIT_ANY_ONLY: u32 = 1;
const DAWN_INSTANCE_DESCRIPTOR: u32 = 0x0005_0006;
const DAWN_TOGGLES_DESCRIPTOR: u32 = 0x0005_000A;
const BACKEND_VALIDATION_DISABLED: u32 = 2;
const FEATURE_LEVEL_CORE: u32 = 2;
const TIMED_WAIT_ANY: u32 = 1;
const MICROSOFT: u32 = 0x1414;
const DAWN_FEATURES: u32 = 0x0005_0000;
/// Dawn's features for sharing textures, fences, and buffers with other graphics APIs, by their offset from
/// `DAWN_FEATURES`
const SHARED_MEMORY_FEATURES: [u32; 21] =
  [29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 53, 56, 57, 66, 67, 68];
// The toggles ONNX Runtime 1.31 sets on its adapter and device, in its library's order, so that a device gpu-bench
// creates runs like ONNX Runtime's own. It also names decompose_uniform_buffers, which is left out, as whether it
// enables or disables it is unknown.
const USE_DXC: &std::ffi::CStr = c"use_dxc";
const ALLOW_UNSAFE_APIS: &std::ffi::CStr = c"allow_unsafe_apis";
const DEVICE_TOGGLES: [&std::ffi::CStr; 3] =
  [c"skip_validation", c"d3d_disable_ieee_strictness", c"disable_robustness"];
const DISABLED_DEVICE_TOGGLES: [&std::ffi::CStr; 2] = [c"lazy_clear_resource_on_first_use", c"timestamp_quantization"];
/// The backend ONNX Runtime asks Dawn for on each system.
const BACKEND: u32 = if cfg!(windows) {
  4 // D3D12
} else if cfg!(target_os = "macos") {
  5 // Metal
} else {
  6 // Vulkan
};

pub struct Adapter {
  pub description: String,
  /// Whether it's a software renderer: Dawn reports llvmpipe and SwiftShader as CPUs, but Windows' WARP as an
  /// integrated GPU, so Microsoft's adapters, which no hardware GPU has, count too.
  pub software: bool,
  /// The vendor and device IDs, which tell adapters apart.
  pub id: (u32, u32),
  adapter: *mut c_void,
}

/// A Dawn instance, which also gives ONNX Runtime its devices, and whether its D3D12 adapters compile shaders with DXC
/// rather than Windows' own FXC. Neither is ever released, since ONNX Runtime sessions use them until the process ends.
pub struct Dawn {
  instance: *mut c_void,
  dxc: bool,
}

impl Dawn {
  pub fn new(dxc: bool) -> Option<Self> {
    let (enabled, disabled) = adapter_toggles(dxc);
    let mut toggles = TogglesDescriptor::new(&enabled, &disabled);
    // Dawn looks for FXC's d3dcompiler_47.dll only next to itself and the executable, unless told where Windows keeps it
    let system = std::env::var("SystemRoot").map(|root| format!("{root}\\System32\\")).unwrap_or_default();
    let search_path = StringView { data: system.as_ptr().cast(), length: system.len() };
    let search = DawnInstanceDescriptor {
      chain: ChainedStruct { next: null(), s_type: DAWN_INSTANCE_DESCRIPTOR },
      search_paths: &search_path,
      search_path_count: 1,
      platform: null(),
      backend_validation_level: BACKEND_VALIDATION_DISABLED,
      begin_capture_on_startup: false,
      logging_callback_info: [0; 4],
    };
    if !dxc && !system.is_empty() {
      toggles.chain.next = &search.chain;
    }
    // ONNX Runtime waits on its GPU work with timeouts, which an instance allows only with this feature
    let descriptor = InstanceDescriptor { next: &toggles, feature_count: 1, features: &TIMED_WAIT_ANY, limits: null() };
    // SAFETY: a valid descriptor that outlives the call
    let instance = unsafe { wgpuCreateInstance(&descriptor) };
    (!instance.is_null()).then_some(Self { instance, dxc })
  }

  /// The adapter Dawn picks for a power preference, or the fallback (software) adapter.
  pub fn adapter(&self, low_power: bool, fallback: bool) -> Option<Adapter> {
    extern "C" fn found(status: u32, adapter: *mut c_void, _: StringView, found: *mut c_void, _: *mut c_void) {
      // SAFETY: `found` points at the boxed `Option` below, which is freed only after the request completes
      unsafe {
        *found.cast::<Option<*mut c_void>>() = Some(if status == SUCCESS { adapter } else { std::ptr::null_mut() })
      };
    }
    let (enabled, disabled) = adapter_toggles(self.dxc);
    let toggles = TogglesDescriptor::new(&enabled, &disabled);
    let options = RequestAdapterOptions {
      next: &toggles,
      feature_level: FEATURE_LEVEL_CORE,
      power_preference: if low_power { 1 } else { 2 },
      force_fallback_adapter: u32::from(fallback),
      backend_type: BACKEND,
      compatible_surface: null(),
    };
    let result = Box::into_raw(Box::new(None::<*mut c_void>));
    let callback = RequestAdapterCallbackInfo {
      next: null(),
      mode: WAIT_ANY_ONLY,
      callback: found,
      userdata1: result.cast(),
      userdata2: std::ptr::null_mut(),
    };
    // SAFETY: valid arguments; the callback runs within WaitAny. If the wait times out, the result stays allocated, as
    // Dawn may still write it.
    let adapter = unsafe {
      let mut wait =
        FutureWaitInfo { future: wgpuInstanceRequestAdapter(self.instance, &options, callback), completed: 0 };
      wgpuInstanceWaitAny(self.instance, 1, &mut wait, 30_000_000_000);
      if wait.completed == 0 {
        return None;
      }
      Box::from_raw(result).filter(|adapter| !adapter.is_null())?
    };
    // SAFETY: a valid adapter, and an info struct with room for the fields this Dawn fills in
    unsafe {
      let mut info: AdapterInfo = std::mem::zeroed();
      if wgpuAdapterGetInfo(adapter, &mut info) != SUCCESS {
        return None;
      }
      let text = |view: StringView| {
        if view.data.is_null() {
          return String::new();
        }
        if view.length == STRLEN {
          return std::ffi::CStr::from_ptr(view.data).to_string_lossy().into_owned();
        }
        String::from_utf8_lossy(std::slice::from_raw_parts(view.data.cast(), view.length)).into_owned()
      };
      let name =
        [info.device, info.description].into_iter().map(text).find(|name| !name.is_empty()).unwrap_or_default();
      let kind = match info.adapter_type {
        1 => "discrete GPU",
        2 => "integrated GPU",
        3 => "CPU",
        _ => "unknown type",
      };
      let backend = match info.backend_type {
        3 => "D3D11",
        4 => "D3D12",
        5 => "Metal",
        6 => "Vulkan",
        7 => "OpenGL",
        8 => "OpenGL ES",
        _ => "unknown backend",
      };
      let description = format!(
        "{name} ({kind}, {backend}, vendor {:#06x}, device {:#06x}, driver {})",
        info.vendor_id,
        info.device_id,
        text(info.description)
      );
      let adapter = Adapter {
        description,
        software: info.adapter_type == 3 || info.vendor_id == MICROSOFT,
        id: (info.vendor_id, info.device_id),
        adapter,
      };
      wgpuAdapterInfoFreeMembers(info);
      Some(adapter)
    }
  }

  /// A device on `adapter` with all its features but the ones for sharing memory with other APIs, which Dawn partly
  /// refuses together, and its limits and ONNX Runtime's toggles, and this instance, as the
  /// addresses ONNX Runtime takes them by.
  pub fn device(&self, adapter: &Adapter) -> Option<(usize, usize)> {
    // SAFETY: a valid adapter; the limits buffer is larger than this Dawn's limits struct, and starts with an unset
    // extension pointer, as Dawn requires
    unsafe {
      let mut features = SupportedFeatures { count: 0, features: null() };
      wgpuAdapterGetFeatures(adapter.adapter, &mut features);
      let mut limits = [0u64; 64];
      if wgpuAdapterGetLimits(adapter.adapter, limits.as_mut_ptr().cast()) != SUCCESS {
        return None;
      }
      let features: Vec<u32> = std::slice::from_raw_parts(features.features, features.count)
        .iter()
        .copied()
        .filter(|feature| {
          !feature.checked_sub(DAWN_FEATURES).is_some_and(|feature| SHARED_MEMORY_FEATURES.contains(&feature))
        })
        .collect();
      let enabled = DEVICE_TOGGLES.map(|toggle| toggle.as_ptr());
      let disabled = DISABLED_DEVICE_TOGGLES.map(|toggle| toggle.as_ptr());
      let toggles = TogglesDescriptor::new(&enabled, &disabled);
      let descriptor = DeviceDescriptor {
        next: &toggles,
        label: StringView { data: null(), length: 0 },
        feature_count: features.len(),
        features: features.as_ptr(),
        limits: limits.as_ptr().cast(),
        callbacks: [0; 12],
      };
      let device = wgpuAdapterCreateDevice(adapter.adapter, &descriptor);
      (!device.is_null()).then_some((self.instance as usize, device as usize))
    }
  }
}

/// The toggles ONNX Runtime sets on its adapters, enabled and disabled, with DXC turned off instead if not `dxc`.
fn adapter_toggles(dxc: bool) -> (Vec<*const c_char>, Vec<*const c_char>) {
  let (enabled, disabled) =
    if dxc { (vec![USE_DXC, ALLOW_UNSAFE_APIS], vec![]) } else { (vec![ALLOW_UNSAFE_APIS], vec![USE_DXC]) };
  let pointers = |toggles: Vec<&'static std::ffi::CStr>| toggles.into_iter().map(std::ffi::CStr::as_ptr).collect();
  (pointers(enabled), pointers(disabled))
}
