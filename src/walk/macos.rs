//! Lists a directory with `getattrlistbulk`, which returns each file's modification time and size with the listing.
//! The macOS SMB client otherwise makes a network round trip for every file whose metadata is read separately when
//! the share has Samba's `vfs_fruit` module enabled, as NAS systems commonly do for Macs.

use std::ffi::OsStr;
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;

use super::{Kind, Listed, timestamp};

const BUFFER_SIZE: usize = 64 * 1024;
// From <sys/attr.h> and <sys/vnode.h>, which the libc crate doesn't cover.
const ATTR_CMN_ERROR: u32 = 0x2000_0000;
const VREG: u32 = 1;
const VDIR: u32 = 2;
const VLNK: u32 = 5;

pub(super) fn list_dir(dir: &str) -> io::Result<impl Iterator<Item = io::Result<Listed>> + use<>> {
  Ok(Listing { dir: File::open(dir)?, buffer: vec![0; BUFFER_SIZE], offset: 0, remaining: 0, done: false })
}

struct Listing {
  dir: File,
  buffer: Vec<u8>,
  offset: usize,
  remaining: usize,
  done: bool,
}

impl Iterator for Listing {
  type Item = io::Result<Listed>;

  fn next(&mut self) -> Option<Self::Item> {
    if self.remaining == 0 && !self.done {
      let mut attributes = libc::attrlist {
        bitmapcount: libc::ATTR_BIT_MAP_COUNT,
        reserved: 0,
        commonattr: libc::ATTR_CMN_RETURNED_ATTRS
          | libc::ATTR_CMN_NAME
          | libc::ATTR_CMN_OBJTYPE
          | libc::ATTR_CMN_MODTIME
          | ATTR_CMN_ERROR,
        volattr: 0,
        dirattr: 0,
        fileattr: libc::ATTR_FILE_DATALENGTH,
        forkattr: 0,
      };
      // SAFETY: the buffer is valid for its length, and the kernel writes at most that many bytes to it.
      let count = unsafe {
        libc::getattrlistbulk(
          self.dir.as_raw_fd(),
          (&raw mut attributes).cast(),
          self.buffer.as_mut_ptr().cast(),
          self.buffer.len(),
          u64::from(libc::FSOPT_PACK_INVAL_ATTRS),
        )
      };
      self.offset = 0;
      match usize::try_from(count) {
        Ok(count) => {
          self.remaining = count;
          self.done = count == 0;
        }
        Err(_) => {
          self.done = true;
          return Some(Err(io::Error::last_os_error()));
        }
      }
    }
    if self.remaining == 0 {
      return None;
    }
    self.remaining -= 1;
    let mut record = Record { buffer: &self.buffer[self.offset..], position: 0 };
    self.offset += record.length();
    Some(Ok(record.parse()))
  }
}

/// One entry of the buffer. With `FSOPT_PACK_INVAL_ATTRS`, every requested attribute is present, in a fixed order:
/// the returned attribute set and the error first, then the other common attributes and the file attributes in the
/// order of their bits, each aligned to 4 bytes.
struct Record<'a> {
  buffer: &'a [u8],
  position: usize,
}

impl Record<'_> {
  fn bytes<const N: usize>(&mut self) -> [u8; N] {
    let bytes = self.buffer[self.position..self.position + N].try_into().expect("the slice has N bytes");
    self.position += N;
    bytes
  }

  fn u32(&mut self) -> u32 {
    u32::from_ne_bytes(self.bytes())
  }

  fn i64(&mut self) -> i64 {
    i64::from_ne_bytes(self.bytes())
  }

  fn length(&mut self) -> usize {
    usize::try_from(self.u32()).expect("lengths fit in usize")
  }

  fn parse(mut self) -> Listed {
    let common = self.u32();
    let [_volume, _dir, file, _fork] = [self.u32(), self.u32(), self.u32(), self.u32()];
    let error = i32::from_ne_bytes(self.bytes());
    // The name's offset is relative to the reference itself, and its length includes the terminating NUL.
    let reference = self.position;
    let name_offset = isize::try_from(i32::from_ne_bytes(self.bytes())).expect("offsets fit in isize");
    let name_length = self.length();
    let name_start = reference.checked_add_signed(name_offset).expect("names lie inside the record");
    let name = OsStr::from_bytes(&self.buffer[name_start..name_start + name_length - 1]).to_os_string();
    let kind = self.u32();
    let (seconds, nanoseconds) = (self.i64(), self.i64());
    let size = self.i64();
    let kind = match (error, kind) {
      (0, VDIR) => Ok(Kind::Dir),
      (0, VLNK) => Ok(Kind::Symlink),
      (0, VREG) => Ok(Kind::File),
      (0, _) => Ok(Kind::Other),
      (error, _) => Err(io::Error::from_raw_os_error(error)),
    };
    let complete = common & libc::ATTR_CMN_MODTIME != 0 && file & libc::ATTR_FILE_DATALENGTH != 0;
    let stamp = (matches!(kind, Ok(Kind::File)) && complete).then(|| (timestamp(seconds, nanoseconds), size));
    Listed { name, kind, stamp }
  }
}

#[cfg(test)]
mod tests {
  use std::time::{Duration, UNIX_EPOCH};

  use super::*;
  use crate::walk::modified_at;

  #[test]
  fn lists_kinds_and_the_modification_times_and_sizes_of_files() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("a.jpg");
    std::fs::write(&file, b"12345").unwrap();
    let modified = UNIX_EPOCH + Duration::new(1_700_000_000, 123_456_789);
    File::options().write(true).open(&file).unwrap().set_modified(modified).unwrap();
    std::fs::create_dir(dir.path().join("sub")).unwrap();
    std::os::unix::fs::symlink("a.jpg", dir.path().join("link.jpg")).unwrap();
    // more entries than one call to getattrlistbulk returns
    for i in 0..2000 {
      std::fs::write(dir.path().join(format!("{i}.png")), vec![0; i]).unwrap();
    }

    let listed: Vec<Listed> = list_dir(dir.path().to_str().unwrap()).unwrap().collect::<io::Result<_>>().unwrap();

    assert_eq!(listed.len(), 2003);
    for entry in listed {
      let path = dir.path().join(&entry.name);
      let metadata = std::fs::symlink_metadata(&path).unwrap();
      match entry.kind.unwrap() {
        Kind::File => {
          let size = i64::try_from(metadata.len()).unwrap();
          assert_eq!(entry.stamp, Some((modified_at(&metadata), size)), "{path:?}");
        }
        Kind::Dir => assert!(metadata.is_dir() && entry.stamp.is_none()),
        Kind::Symlink => assert!(metadata.is_symlink() && entry.stamp.is_none()),
        Kind::Other => panic!("{path:?} is listed as neither a file, a directory nor a symlink"),
      }
    }
    assert_eq!(modified_at(&std::fs::metadata(&file).unwrap()), 1_700_000_000.123_456_8);
  }
}
