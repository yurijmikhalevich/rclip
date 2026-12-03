//! Asks Dawn, the WebGPU implementation bundled with ONNX Runtime, which adapter it picks, so that results name the GPU
//! and software renderers are told apart by Dawn's own adapter type; and creates a Dawn device for ONNX Runtime, as rclip
//! could, to check that ONNX Runtime runs on a device it didn't create.
//! The declarations follow webgpu.h of this Dawn, which matches the webgpu-headers of 2025.
use std::ffi::{c_char, c_void};
use std::ptr::null;

#[repr(C)]
#[derive(Clone, Copy)]
struct StringView {
  data: *const c_char,
  length: usize,
}

#[repr(C)]
struct InstanceDescriptor {
  next: *const c_void,
  feature_count: usize,
  features: *const u32,
  limits: *const c_void,
}

#[repr(C)]
struct RequestAdapterOptions {
  next: *const c_void,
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
  next: *const c_void,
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
  fn wgpuInstanceProcessEvents(instance: *mut c_void);
  fn wgpuAdapterGetInfo(adapter: *mut c_void, info: *mut AdapterInfo) -> u32;
  fn wgpuAdapterInfoFreeMembers(info: AdapterInfo);
  fn wgpuAdapterGetFeatures(adapter: *mut c_void, features: *mut SupportedFeatures);
  fn wgpuAdapterGetLimits(adapter: *mut c_void, limits: *mut c_void) -> u32;
  fn wgpuAdapterCreateDevice(adapter: *mut c_void, descriptor: *const DeviceDescriptor) -> *mut c_void;
}

const STRLEN: usize = usize::MAX;
const SUCCESS: u32 = 1;
const ALLOW_PROCESS_EVENTS: u32 = 2;
const FEATURE_LEVEL_CORE: u32 = 2;
const TIMED_WAIT_ANY: u32 = 1;
const MICROSOFT: u32 = 0x1414;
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

/// A Dawn instance, which also gives ONNX Runtime its devices. Neither is ever released, since ONNX Runtime sessions
/// use them until the process ends.
pub struct Dawn(*mut c_void);

impl Dawn {
  pub fn new() -> Option<Self> {
    // ONNX Runtime waits on its GPU work with timeouts, which an instance allows only with this feature
    let descriptor =
      InstanceDescriptor { next: null(), feature_count: 1, features: &TIMED_WAIT_ANY, limits: null() };
    // SAFETY: a valid descriptor that outlives the call
    let instance = unsafe { wgpuCreateInstance(&descriptor) };
    (!instance.is_null()).then_some(Self(instance))
  }

  /// The adapter Dawn picks for a power preference, or the fallback (software) adapter.
  pub fn adapter(&self, low_power: bool, fallback: bool) -> Option<Adapter> {
    extern "C" fn found(status: u32, adapter: *mut c_void, _: StringView, found: *mut c_void, _: *mut c_void) {
      // SAFETY: `found` points at the `Option` below, which outlives the request
      unsafe { *found.cast::<Option<*mut c_void>>() = Some(if status == SUCCESS { adapter } else { std::ptr::null_mut() }) };
    }
    let options = RequestAdapterOptions {
      next: null(),
      feature_level: FEATURE_LEVEL_CORE,
      power_preference: if low_power { 1 } else { 2 },
      force_fallback_adapter: u32::from(fallback),
      backend_type: BACKEND,
      compatible_surface: null(),
    };
    let mut result: Option<*mut c_void> = None;
    let callback = RequestAdapterCallbackInfo {
      next: null(),
      mode: ALLOW_PROCESS_EVENTS,
      callback: found,
      userdata1: (&raw mut result).cast(),
      userdata2: std::ptr::null_mut(),
    };
    // SAFETY: valid arguments; the callback runs within ProcessEvents, while `result` lives
    unsafe {
      wgpuInstanceRequestAdapter(self.0, &options, callback);
      for _ in 0..1000 {
        if result.is_some() {
          break;
        }
        wgpuInstanceProcessEvents(self.0);
        std::thread::sleep(std::time::Duration::from_millis(1));
      }
    }
    let adapter = result.filter(|adapter| !adapter.is_null())?;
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
      let name = [info.device, info.description].into_iter().map(text).find(|name| !name.is_empty()).unwrap_or_default();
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
      let adapter = Adapter { description, software: info.adapter_type == 3 || info.vendor_id == MICROSOFT, id: (info.vendor_id, info.device_id), adapter };
      wgpuAdapterInfoFreeMembers(info);
      Some(adapter)
    }
  }

  /// A device on `adapter` with all its features and limits, as ONNX Runtime creates its own, and this instance, as
  /// the addresses ONNX Runtime takes them by.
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
      let descriptor = DeviceDescriptor {
        next: null(),
        label: StringView { data: null(), length: 0 },
        feature_count: features.count,
        features: features.features,
        limits: limits.as_ptr().cast(),
        callbacks: [0; 12],
      };
      let device = wgpuAdapterCreateDevice(adapter.adapter, &descriptor);
      (!device.is_null()).then_some((self.0 as usize, device as usize))
    }
  }
}
