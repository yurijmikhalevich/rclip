from pathlib import Path
from typing import NamedTuple
import json
import os
import subprocess
import sys
import tempfile

import pytest


class SearchResult(NamedTuple):
  filepath: str
  score: float


@pytest.fixture
def test_images_dir():
  return Path(__file__).parent / "images"


@pytest.fixture
def test_empty_dir():
  return Path(__file__).parent / "empty_directory"


@pytest.fixture
def test_dir_with_nested_directories():
  return Path(__file__).parent / "images nested directories"


@pytest.fixture
def test_dir_with_raw_images():
  return Path(__file__).parent / "images raw"


@pytest.fixture
def test_dir_with_unicode_filenames():
  return Path(__file__).parent / "images unicode"


@pytest.fixture(scope="session")
def shared_datadir():
  with tempfile.TemporaryDirectory() as tmpdirname:
    yield tmpdirname


@pytest.fixture(scope="session")
def shared_model_cache_dir():
  with tempfile.TemporaryDirectory() as tmpdirname:
    yield tmpdirname


@pytest.fixture(autouse=True)
def use_shared_datadir(monkeypatch: pytest.MonkeyPatch, shared_datadir: str):
  Path(shared_datadir, "db.sqlite3").unlink(missing_ok=True)
  monkeypatch.setenv("RCLIP_DATADIR", shared_datadir)


def _assert_output_snapshot(
  images_dir: Path,
  request: pytest.FixtureRequest,
  capfd: pytest.CaptureFixture[str],
):
  out, _ = capfd.readouterr()
  # The Rust version resizes images differently, which moves a few scores by thousandths, so the
  # Python version keeps its own snapshots of the outputs that differ.
  snapshot_path = Path(__file__).parent / "python_output_snapshots" / f"{request.node.name}.txt"
  if not snapshot_path.exists():
    snapshot_path = Path(__file__).parent / "output_snapshots" / f"{request.node.name}.txt"
  snapshot = (
    out.replace(str(images_dir) + os.path.sep, "<test_images_dir>")
    .replace("./", "<test_images_dir>")
    .replace("." + os.path.sep, "<test_images_dir>")
    .replace(os.path.sep, "/")
    .replace("\r\n", "\n")
  )
  if not snapshot_path.exists():
    snapshot_path.write_text(snapshot, encoding="utf-8")
  assert snapshot == snapshot_path.read_text(encoding="utf-8")


@pytest.fixture
def assert_output_snapshot(test_images_dir: Path, request: pytest.FixtureRequest, capfd: pytest.CaptureFixture[str]):
  yield
  _assert_output_snapshot(test_images_dir, request, capfd)


@pytest.fixture
def assert_output_snapshot_nested_directories(
  test_dir_with_nested_directories: Path,
  request: pytest.FixtureRequest,
  capfd: pytest.CaptureFixture[str],
):
  yield
  _assert_output_snapshot(test_dir_with_nested_directories, request, capfd)


@pytest.fixture
def assert_output_snapshot_raw_images(
  test_dir_with_raw_images: Path,
  request: pytest.FixtureRequest,
  capfd: pytest.CaptureFixture[str],
):
  yield
  _assert_output_snapshot(test_dir_with_raw_images, request, capfd)


@pytest.fixture
def assert_output_snapshot_unicode_filepaths(
  test_dir_with_unicode_filenames: Path, request: pytest.FixtureRequest, capfd: pytest.CaptureFixture[str]
):
  yield
  _assert_output_snapshot(test_dir_with_unicode_filenames, request, capfd)


def execute_query(
  test_images_dir: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str, *args: str
) -> list[SearchResult]:
  """Run the real rclip CLI as a subprocess and return its parsed results.

  Running rclip as a separate process is the truest end-to-end test: it exercises rclip's actual
  stdout encoding (including the UTF-8 it applies on Windows) and keeps every test isolated --
  the child owns its own stdout and SQLite connection, both released when it exits. We forward the
  child's stdout/stderr bytes verbatim so the snapshot fixtures observe rclip's genuine output
  without the parent's console re-encoding it."""
  monkeypatch.setenv("RCLIP_MODEL_CACHE_DIR", shared_model_cache_dir)

  # RCLIP_TEST_RUN_SYSTEM_RCLIP runs the installed console script; otherwise run the package under
  # the current interpreter so the test doesn't depend on rclip being on PATH.
  command = ["rclip"] if os.getenv("RCLIP_TEST_RUN_SYSTEM_RCLIP") else [sys.executable, "-m", "rclip"]
  completed_run = subprocess.run([*command, *args], cwd=test_images_dir, capture_output=True)

  sys.stdout.buffer.write(completed_run.stdout)
  sys.stdout.buffer.flush()
  sys.stderr.buffer.write(completed_run.stderr)
  sys.stderr.buffer.flush()
  if completed_run.returncode != 0:
    raise SystemExit(completed_run.returncode)

  results: list[SearchResult] = []
  for line in completed_run.stdout.decode("utf-8").splitlines():
    # Drop the header and blanks.
    line = line.strip()
    if not line or line.startswith("score\t"):
      continue
    parts = line.split("\t")
    if len(parts) >= 2:
      results.append(SearchResult(filepath=parts[1].strip('"'), score=float(parts[0])))

  return sorted(results, key=lambda r: (-r.score, r.filepath))


@pytest.mark.usefixtures("assert_output_snapshot")
def test_search(test_images_dir: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str):
  execute_query(test_images_dir, monkeypatch, shared_model_cache_dir, "kitty")


def test_null_terminated_output(
  test_images_dir: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
  capfd: pytest.CaptureFixture[str],
):
  results = execute_query(test_images_dir, monkeypatch, shared_model_cache_dir, "kitty")
  capfd.readouterr()
  execute_query(test_images_dir, monkeypatch, shared_model_cache_dir, "-n", "-0", "kitty")
  out, _ = capfd.readouterr()
  filepaths = out.split("\0")
  assert filepaths.pop() == ""
  assert sorted(filepaths) == sorted(result.filepath for result in results)


def test_json_output(
  test_images_dir: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
  capfd: pytest.CaptureFixture[str],
):
  results = execute_query(test_images_dir, monkeypatch, shared_model_cache_dir, "kitty")
  capfd.readouterr()
  execute_query(test_images_dir, monkeypatch, shared_model_cache_dir, "-n", "--json", "kitty")
  out, _ = capfd.readouterr()
  json_results = [SearchResult(**result) for result in json.loads(out)]
  assert sorted(json_results, key=lambda r: (-r.score, r.filepath)) == results


def test_interactive_starts_and_exits_cleanly(
  test_empty_dir: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str
) -> None:
  monkeypatch.setenv("RCLIP_MODEL_CACHE_DIR", shared_model_cache_dir)
  monkeypatch.setenv("TEXTUAL_PRESS", "ctrl+c")
  command = ["rclip"] if os.getenv("RCLIP_TEST_RUN_SYSTEM_RCLIP") else [sys.executable, "-m", "rclip"]

  completed_run = subprocess.run(
    [*command, "--force-interactive"], cwd=test_empty_dir, capture_output=True, timeout=300
  )

  assert completed_run.returncode == 0, completed_run.stderr.decode(errors="replace")


def test_interactive_rejects_unsupported_terminal_in_non_tty(
  test_empty_dir: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str
) -> None:
  monkeypatch.setenv("RCLIP_MODEL_CACHE_DIR", shared_model_cache_dir)
  command = ["rclip"] if os.getenv("RCLIP_TEST_RUN_SYSTEM_RCLIP") else [sys.executable, "-m", "rclip"]

  completed_run = subprocess.run([*command, "--interactive"], cwd=test_empty_dir, capture_output=True, timeout=300)

  assert completed_run.returncode == 1
  assert "rclip:" in completed_run.stderr.decode(errors="replace")


@pytest.mark.usefixtures("assert_output_snapshot")
@pytest.mark.parametrize(
  "query,expected_ext",
  [
    ("tree", "webp"),
    ("boats on a lake", "png"),
    ("chess knight", "tiff"),
    ("chess pawns", "bmp"),
    ("chess queen", "gif"),
    ("duck", "jp2"),
    ("kookaburras", "pnm"),
    ("magpie", "pbm"),
    ("parrot and flowers", "pgm"),
    ("parrot looks into the camera", "ppm"),
  ],
  ids=["webp", "png", "tiff", "bmp", "gif", "jp2", "pnm", "pbm", "pgm", "ppm"],
)
def test_search_format(
  test_images_dir: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
  query: str,
  expected_ext: str,
):
  results = execute_query(test_images_dir, monkeypatch, shared_model_cache_dir, query)
  assert any(expected_ext in result.filepath for result in results)


class TestHeic:
  @pytest.fixture
  def test_images_dir(self):
    from rclip.utils.native_heif import NativeHeifError, decode_path

    images_dir = Path(__file__).parent / "images heic"
    try:
      decode_path(images_dir / "bee.heic", None)
    except NativeHeifError as error:
      pytest.skip(f"the operating system HEIC codec is unavailable: {error}")
    return images_dir

  @pytest.mark.skipif(sys.platform not in ("darwin", "win32"), reason="HEIC requires a native macOS or Windows codec")
  def test_search_format_heic(
    self,
    test_images_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    shared_model_cache_dir: str,
  ):
    results = execute_query(test_images_dir, monkeypatch, shared_model_cache_dir, "bee")
    assert [Path(result.filepath).name for result in results] == ["bee.heic", "bee.jpg"]
    assert [result.score for result in results] == pytest.approx([0.286, 0.274], abs=0.002)


@pytest.mark.usefixtures("assert_output_snapshot")
def test_search_animated_gif(test_images_dir: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str):
  results = execute_query(test_images_dir, monkeypatch, shared_model_cache_dir, "bee animated", "--top", "15")
  assert any("bee_animated.gif" in result.filepath for result in results)


@pytest.mark.usefixtures("assert_output_snapshot")
def test_search_by_image(test_images_dir: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str):
  execute_query(test_images_dir, monkeypatch, shared_model_cache_dir, str(test_images_dir / "cat.jpg"))


@pytest.mark.usefixtures("assert_output_snapshot")
def test_search_by_image_from_url(test_images_dir: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str):
  execute_query(
    test_images_dir,
    monkeypatch,
    shared_model_cache_dir,
    "https://raw.githubusercontent.com/yurijmikhalevich/rclip/5630d6279ee94f0cad823777433d7fbeb921d19e/tests/e2e/images/cat.jpg",  # noqa
  )


def test_search_by_non_existing_file(
  test_images_dir: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
  capfd: pytest.CaptureFixture[str],
):
  with pytest.raises(SystemExit):
    execute_query(test_images_dir, monkeypatch, shared_model_cache_dir, "--json", "./non-existing-file.jpg")
  out, err = capfd.readouterr()
  assert out == ""
  assert 'non-existing-file.jpg" not found.' in err


def test_search_by_not_an_image(
  test_images_dir: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
  capfd: pytest.CaptureFixture[str],
):
  with pytest.raises(SystemExit):
    execute_query(
      test_images_dir, monkeypatch, shared_model_cache_dir, "--json", str(test_images_dir / "not-an-image.txt")
    )
  out, err = capfd.readouterr()
  assert out == ""
  assert 'not-an-image.txt" is not an image.' in err


@pytest.mark.usefixtures("assert_output_snapshot")
def test_add_queries(test_images_dir: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str):
  execute_query(
    test_images_dir, monkeypatch, shared_model_cache_dir, "kitty", "--add", "puppy", "-a", "roof", "+", "fence"
  )


@pytest.mark.usefixtures("assert_output_snapshot")
def test_subtract_queries(test_images_dir: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str):
  execute_query(
    test_images_dir, monkeypatch, shared_model_cache_dir, "kitty", "--subtract", "puppy", "-s", "roof", "-", "fence"
  )


@pytest.mark.usefixtures("assert_output_snapshot")
def test_add_and_subtract_queries(test_images_dir: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str):
  execute_query(test_images_dir, monkeypatch, shared_model_cache_dir, "kitty", "+", "roof", "-", "fence")


@pytest.mark.usefixtures("assert_output_snapshot")
def test_query_multipliers(test_images_dir: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str):
  execute_query(test_images_dir, monkeypatch, shared_model_cache_dir, "kitty", "+", "2:night", "-", "0.5:fence")


@pytest.mark.usefixtures("assert_output_snapshot")
def test_combine_text_query_with_image_query(
  test_images_dir: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str
):
  execute_query(
    test_images_dir, monkeypatch, shared_model_cache_dir, str(test_images_dir / "cat.jpg"), "-", "3:cat", "+", "2:bee"
  )


@pytest.mark.usefixtures("assert_output_snapshot")
def test_combine_image_query_with_text_query(
  test_images_dir: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str
):
  execute_query(
    test_images_dir, monkeypatch, shared_model_cache_dir, "kitty", "-", str(test_images_dir / "cat.jpg"), "+", "1.5:bee"
  )


@pytest.mark.usefixtures("assert_output_snapshot")
def test_search_empty_dir(test_empty_dir: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str):
  execute_query(test_empty_dir, monkeypatch, shared_model_cache_dir, "kitty")


@pytest.mark.usefixtures("assert_output_snapshot_nested_directories")
def test_search_dir_with_multiple_nested_directories(
  test_dir_with_nested_directories: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
):
  execute_query(test_dir_with_nested_directories, monkeypatch, shared_model_cache_dir, "kitty")


@pytest.mark.usefixtures("assert_output_snapshot_nested_directories")
def test_search_dir_with_deeply_nested_directories(
  test_dir_with_nested_directories: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
):
  # output should contain a nested path to the bee image
  execute_query(test_dir_with_nested_directories, monkeypatch, shared_model_cache_dir, "bee")


@pytest.mark.usefixtures("assert_output_snapshot_nested_directories")
def test_handles_addition_and_deletion_of_images(
  test_dir_with_nested_directories: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
):
  execute_query(test_dir_with_nested_directories, monkeypatch, shared_model_cache_dir, "bee")

  bee_image_path = test_dir_with_nested_directories / "misc" / "bees" / "bee.jpg"
  assert bee_image_path.exists()

  bee_image_path_copy = bee_image_path.with_name("bee_copy.jpg")
  try:
    # copy bee image
    bee_image_path_copy.write_bytes(bee_image_path.read_bytes())

    # should include bee image copy in the output snapshot
    execute_query(test_dir_with_nested_directories, monkeypatch, shared_model_cache_dir, "bee")

    # delete bee image copy
    bee_image_path_copy.unlink()

    # should not include bee image copy in the output snapshot
    execute_query(test_dir_with_nested_directories, monkeypatch, shared_model_cache_dir, "bee")

  finally:
    bee_image_path_copy.unlink(missing_ok=True)


@pytest.mark.usefixtures("assert_output_snapshot_raw_images")
def test_ignores_raw_files_if_raw_support_is_disabled(
  test_dir_with_raw_images: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
):
  # output should not contain any raw images
  execute_query(test_dir_with_raw_images, monkeypatch, shared_model_cache_dir, "boat on a lake")


@pytest.mark.usefixtures("assert_output_snapshot_raw_images")
def test_ignores_raw_if_there_is_a_png_named_the_same_way_in_the_same_dir(
  test_dir_with_raw_images: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
):
  # output should not contain "boat on a lake.ARW" image
  execute_query(
    test_dir_with_raw_images, monkeypatch, shared_model_cache_dir, "--experimental-raw-support", "boat on a lake"
  )


@pytest.mark.usefixtures("assert_output_snapshot_raw_images")
def test_can_read_arw_images(
  test_dir_with_raw_images: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
):
  results = execute_query(
    test_dir_with_raw_images, monkeypatch, shared_model_cache_dir, "--experimental-raw-support", "green ears of rye"
  )
  assert results[0].filepath.endswith("DSC08882.ARW")


@pytest.mark.usefixtures("assert_output_snapshot_raw_images")
def test_can_read_cr2_images(
  test_dir_with_raw_images: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
):
  results = execute_query(
    test_dir_with_raw_images, monkeypatch, shared_model_cache_dir, "--experimental-raw-support", "dragon in a cave"
  )
  assert results[0].filepath.endswith("RAW_CANON_400D_ARGB.CR2")


@pytest.mark.usefixtures("assert_output_snapshot_raw_images")
def test_can_read_dng_images(
  test_dir_with_raw_images: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
):
  results = execute_query(
    test_dir_with_raw_images,
    monkeypatch,
    shared_model_cache_dir,
    "--experimental-raw-support",
    "two parrots on a tree branch",
  )
  assert results[0].filepath.endswith("DSC03671.dng")


@pytest.mark.usefixtures("assert_output_snapshot_raw_images")
def test_can_read_cr3_images(
  test_dir_with_raw_images: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
):
  results = execute_query(
    test_dir_with_raw_images,
    monkeypatch,
    shared_model_cache_dir,
    "--experimental-raw-support",
    "a bowl of tomatoes, potatoes, and a lemon",
  )
  assert results[0].filepath.endswith("RAW_CANON_EOS_R5.CR3")


@pytest.mark.usefixtures("assert_output_snapshot_raw_images")
def test_can_read_nef_images(
  test_dir_with_raw_images: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
):
  results = execute_query(
    test_dir_with_raw_images,
    monkeypatch,
    shared_model_cache_dir,
    "--experimental-raw-support",
    "a lake in a mountain valley",
  )
  assert results[0].filepath.endswith("RAW_NIKON_D1X.NEF")


@pytest.mark.usefixtures("assert_output_snapshot_raw_images")
def test_can_read_orf_images(
  test_dir_with_raw_images: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
):
  results = execute_query(
    test_dir_with_raw_images, monkeypatch, shared_model_cache_dir, "--experimental-raw-support", "green leaves"
  )
  assert results[0].filepath.endswith("RAW_OLYMPUS_E-10.ORF")


@pytest.mark.usefixtures("assert_output_snapshot_raw_images")
def test_can_read_raf_images(
  test_dir_with_raw_images: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
):
  results = execute_query(
    test_dir_with_raw_images, monkeypatch, shared_model_cache_dir, "--experimental-raw-support", "a red wooden house"
  )
  assert results[0].filepath.endswith("RAW_FUJIFILM_FINEPIX_S5000.RAF")


@pytest.mark.usefixtures("assert_output_snapshot_raw_images")
def test_can_read_rw2_images(
  test_dir_with_raw_images: Path,
  monkeypatch: pytest.MonkeyPatch,
  shared_model_cache_dir: str,
):
  results = execute_query(
    test_dir_with_raw_images, monkeypatch, shared_model_cache_dir, "--experimental-raw-support", "yellow autumn bushes"
  )
  assert results[0].filepath.endswith("RAW_PANASONIC_DMC-LX7.RW2")


@pytest.mark.usefixtures("assert_output_snapshot_unicode_filepaths")
def test_unicode_filepaths(
  test_dir_with_unicode_filenames: Path, monkeypatch: pytest.MonkeyPatch, shared_model_cache_dir: str
):
  execute_query(test_dir_with_unicode_filenames, monkeypatch, shared_model_cache_dir, "鳥")
