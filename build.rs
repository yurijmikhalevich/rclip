use std::process::Command;

fn main() {
  println!("cargo:rerun-if-changed=build.rs");
  println!("cargo:rerun-if-changed=src/imaging/raw_params.cpp");
  #[cfg(feature = "system-libs")]
  link_system_libraw();
  #[cfg(not(feature = "system-libs"))]
  {
    // cc doesn't tell Cargo about the files it compiles, so moving the submodule wouldn't rebuild LibRaw
    println!("cargo:rerun-if-changed=vendor/libraw");
    build_libraw();
  }
  if cfg!(feature = "download-onnxruntime") && std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
    link_compiler_runtime();
  }
  if std::env::var_os("CARGO_FEATURE_WEBGPU").is_some() {
    link_dawn_utils();
  }
}

/// ort links the Dawn libraries of an ONNX Runtime built with WebGPU except its utilities, which the others need,
/// and, in a Visual Studio build, Tint's, which compiles the shaders. Link arguments come after all the libraries, so
/// the linker finds what those need in them.
fn link_dawn_utils() {
  println!("cargo:rerun-if-env-changed=ORT_LIB_LOCATION");
  let onnxruntime = std::env::var("ORT_LIB_LOCATION").expect("the webgpu feature needs ORT_LIB_LOCATION");
  let msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
  let (prefix, extension) = if msvc { ("", ".lib") } else { ("lib", ".a") };
  let mut libraries = Vec::new();
  files(&Path::new(&onnxruntime).join("_deps/dawn-build/src"), &mut libraries);
  let mut linked = 0;
  for library in libraries {
    let name = library.file_name().and_then(|name| name.to_str()).unwrap_or_default();
    let Some(stem) = name.strip_prefix(prefix).and_then(|name| name.strip_suffix(extension)) else { continue };
    if ["dawn_shared_utils", "dawn_system_utils"].contains(&stem) || (msvc && stem.starts_with("tint_")) {
      println!("cargo:rustc-link-arg={}", library.display());
      linked += 1;
    }
  }
  assert!(linked >= 2, "Dawn's libraries are not in {onnxruntime}; build it with scripts/build_onnxruntime.sh");
  if msvc {
    // the GUIDs Dawn's Direct3D 12 backend names its objects with
    println!("cargo:rustc-link-lib=dxguid");
    // Dawn loads DXC from next to rclip.exe, so the builds Cargo runs, such as the tests', need it there too. OUT_DIR
    // is target/<profile>/build/<package>-<hash>/out.
    let dll = Path::new(&onnxruntime).join("dxcompiler.dll");
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("Cargo sets OUT_DIR"));
    let profile = out.ancestors().nth(3).expect("OUT_DIR is inside the target directory");
    std::fs::copy(&dll, profile.join("dxcompiler.dll"))
      .unwrap_or_else(|error| panic!("cannot copy {}: {error}", dll.display()));
  }
}

/// Links the system's thread-safe LibRaw and builds rclip's shim against its headers.
#[cfg(feature = "system-libs")]
fn link_system_libraw() {
  let libraw = pkg_config::Config::new()
    .cargo_metadata(false)
    .probe("libraw_r")
    .expect("LibRaw and its pkg-config file must be installed");
  for path in &libraw.link_paths {
    println!("cargo:rustc-link-search=native={}", path.display());
  }
  // only LibRaw itself: its shared library loads its own dependencies, and linking those too, as its pkg-config file
  // asks, makes Homebrew's linkage check fail; cc links the C++ runtime for each platform
  println!("cargo:rustc-link-lib=raw_r");
  if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
    // GNU ld exports the bundled libjpeg-turbo's functions, and LibRaw then calls them instead of its own libjpeg's,
    // whose API version may differ, and fails to read the embedded previews
    println!("cargo:rustc-link-arg=-Wl,--exclude-libs,ALL");
  }
  cc::Build::new().cpp(true).includes(&libraw.include_paths).file("src/imaging/raw_params.cpp").compile("raw_params");
}

fn files(directory: &Path, found: &mut Vec<std::path::PathBuf>) {
  for entry in std::fs::read_dir(directory).into_iter().flatten().flatten() {
    let path = entry.path();
    if path.is_dir() { files(&path, found) } else { found.push(path) }
  }
}

/// Builds LibRaw with lossy (JPEG) and deflate DNG support.
#[cfg(not(feature = "system-libs"))]
fn build_libraw() {
  let root = std::path::Path::new("vendor/libraw");
  let mut build = cc::Build::new();
  build.cpp(true).include(root).warnings(false).extra_warnings(false).define("LIBRAW_NODLL", None);
  build.define("USE_JPEG", None).define("USE_JPEG8", None).define("USE_ZLIB", None);
  for variable in ["DEP_TURBOJPEG_INCLUDE", "DEP_Z_INCLUDE"] {
    for include in std::env::var(variable).unwrap_or_default().split(',').filter(|path| !path.is_empty()) {
      build.include(include);
    }
  }
  if build.get_compiler().is_like_msvc() {
    build.define("WIN32", None).define("_CRT_SECURE_NO_WARNINGS", None);
  } else {
    build.flag_if_supported("-pthread");
  }
  let mut sources = vec![root.join("src/libraw_c_api.cpp"), root.join("src/libraw_datastream.cpp")];
  let missing = "vendor/libraw is empty; run `git submodule update --init`";
  for entry in std::fs::read_dir(root.join("src")).expect(missing) {
    let directory = entry.expect("the LibRaw sources are readable").path();
    if directory.is_dir() {
      let mut files: Vec<_> = std::fs::read_dir(&directory)
        .expect("the LibRaw sources are readable")
        .map(|entry| entry.expect("the LibRaw sources are readable").path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "cpp"))
        // the `*_ph.cpp` files are placeholders for builds without the code they stand in for
        .filter(|path| !path.to_string_lossy().ends_with("_ph.cpp"))
        .collect();
      files.sort();
      sources.extend(files);
    }
  }
  sources.push("src/imaging/raw_params.cpp".into());
  build.files(&sources).compile("raw");
}

/// The prebuilt ONNX Runtime library checks the OS version with `@available`, which compiles to
/// calls into clang's compiler runtime. Rust links with `-nodefaultlibs`, so link it explicitly.
fn link_compiler_runtime() {
  let output = Command::new("clang").arg("--print-resource-dir").output().expect("clang must be installed");
  let resource_dir = String::from_utf8(output.stdout).expect("the clang resource dir is UTF-8");
  println!("cargo:rustc-link-search=native={}/lib/darwin", resource_dir.trim());
  println!("cargo:rustc-link-lib=static=clang_rt.osx");
}
