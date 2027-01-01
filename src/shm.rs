//! Shared-memory pool mapping and slot state (inference-protocol §3.5).

use crate::err::{CErr, CResult, Code};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::collections::BTreeMap;

#[cfg(windows)]
mod imp {
    use super::ReadError;

    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Memory::{
        MapViewOfFile, OpenFileMappingW, UnmapViewOfFile, VirtualQuery, FILE_MAP_READ, MEM_COMMIT,
        MEMORY_BASIC_INFORMATION,
    };

    pub struct MappedPool {
        handle: isize,
        base: *const u8,
        len: usize,
    }
    unsafe impl Send for MappedPool {}
    unsafe impl Sync for MappedPool {}

    fn region_total(base: *const u8, want: u64) -> usize {
        let mut total = 0usize;
        let mut addr = base;
        let mut first_allocation_base: *mut core::ffi::c_void = std::ptr::null_mut();
        loop {
            let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let q = unsafe {
                VirtualQuery(
                    addr as *const _,
                    &mut mbi,
                    std::mem::size_of::<MEMORY_BASIC_INFORMATION>() as usize,
                )
            };
            if q == 0 || mbi.State != MEM_COMMIT || mbi.RegionSize == 0 {
                break;
            }
            if first_allocation_base.is_null() {
                let base_addr = base as usize;
                let region_start = mbi.BaseAddress as usize;
                let region_end = region_start.saturating_add(mbi.RegionSize);
                if base_addr < region_start || base_addr >= region_end {
                    break;
                }
                first_allocation_base = mbi.AllocationBase;
                // Only count the part of the first region that lies at/after the view base.
                total = region_end.saturating_sub(base_addr);
                if total as u64 >= want {
                    break;
                }
                addr = region_end as *const u8;
                continue;
            } else if mbi.AllocationBase != first_allocation_base {
                // Do not walk past the mapped section into unrelated adjacent allocations.
                break;
            }
            total = total.saturating_add(mbi.RegionSize);
            if total as u64 >= want {
                break;
            }
            addr = addr.wrapping_add(mbi.RegionSize);
        }
        total
    }

    pub fn open_pool(name: &str, need_bytes: u64) -> Result<MappedPool, (bool, String)> {
        if name.contains('\0') {
            return Err((false, "invalid pool name".into()));
        }
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        let handle = unsafe { OpenFileMappingW(FILE_MAP_READ, 0, wide.as_ptr()) };
        if handle.is_null() {
            return Err((false, format!("OpenFileMappingW failed for `{name}`")));
        }
        let view = unsafe { MapViewOfFile(handle, FILE_MAP_READ, 0, 0, 0) };
        if view.Value.is_null() {
            let err = std::io::Error::last_os_error();
            unsafe { CloseHandle(handle) };
            // Access/permission or bad-parameter failures are caller errors; other failures
            // (e.g. out of memory / mapping quota) are transient resource shortages.
            const ERROR_ACCESS_DENIED: i32 = 5;
            const ERROR_INVALID_PARAMETER: i32 = 87;
            let transient = !matches!(err.raw_os_error(), Some(ERROR_ACCESS_DENIED | ERROR_INVALID_PARAMETER));
            return Err((transient, format!("MapViewOfFile failed: {err}")));
        }
        let base = view.Value as *const u8;
        let len = region_total(base, need_bytes);
        if (len as u64) < need_bytes {
            unsafe {
                UnmapViewOfFile(view);
                CloseHandle(handle);
            }
            return Err((false, "shared memory object smaller than requested size".into()));
        }
        Ok(MappedPool { handle: handle as isize, base, len })
    }

    impl Drop for MappedPool {
        fn drop(&mut self) {
            unsafe {
                let view = windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: self.base as *mut core::ffi::c_void,
                };
                UnmapViewOfFile(view);
                CloseHandle(self.handle as *mut core::ffi::c_void);
            }
        }
    }

    impl MappedPool {
        pub fn read_into(&self, start: usize, len: usize, out: &mut Vec<u8>) -> Option<()> {
            self.read_into_detailed(start, len, out).ok()
        }

        pub fn read_into_detailed(&self, start: usize, len: usize, out: &mut Vec<u8>) -> Result<(), ReadError> {
            let end = start.checked_add(len).ok_or(ReadError::OutOfRange)?;
            if end > self.len {
                return Err(ReadError::OutOfRange);
            }
            out.clear();
            out.try_reserve_exact(len).map_err(|_| ReadError::OutOfMemory)?;
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(self.base.add(start), len) });
            Ok(())
        }
    }
}

#[cfg(unix)]
mod imp {
    use super::ReadError;
    use std::ffi::CString;

    pub struct MappedPool {
        fd: i32,
        len: usize,
    }
    unsafe impl Send for MappedPool {}
    unsafe impl Sync for MappedPool {}

    pub fn open_pool(name: &str, need_bytes: u64) -> Result<MappedPool, (bool, String)> {
        let c = CString::new(name).map_err(|_| (false, "invalid pool name".to_string()))?;
        unsafe {
            let fd = libc::shm_open(c.as_ptr(), libc::O_RDONLY, 0);
            if fd < 0 {
                return Err((false, format!("shm_open failed for `{name}`")));
            }
            // Do not leak the descriptor into child processes.
            libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
            let mut st: libc::stat = std::mem::zeroed();
            if libc::fstat(fd, &mut st) != 0 {
                libc::close(fd);
                return Err((false, "fstat failed".into()));
            }
            if st.st_mode & libc::S_IFMT != libc::S_IFREG {
                libc::close(fd);
                return Err((false, "shared memory object is not a regular file".into()));
            }
            if st.st_size < 0 || (st.st_size as u64) < need_bytes {
                libc::close(fd);
                return Err((false, "shared memory object smaller than requested size".into()));
            }
            Ok(MappedPool { fd, len: st.st_size as usize })
        }
    }

    impl Drop for MappedPool {
        fn drop(&mut self) {
            unsafe {
                libc::close(self.fd);
            }
        }
    }

    impl MappedPool {
        /// Read a slot via `pread` so a truncated/removed shm object returns an error instead
        /// of raising SIGBUS from a stale mapping.
        pub fn read_into(&self, start: usize, len: usize, out: &mut Vec<u8>) -> Option<()> {
            self.read_into_detailed(start, len, out).ok()
        }

        pub fn read_into_detailed(&self, start: usize, len: usize, out: &mut Vec<u8>) -> Result<(), ReadError> {
            let end = start.checked_add(len).ok_or(ReadError::OutOfRange)?;
            if end > self.len {
                return Err(ReadError::OutOfRange);
            }
            out.clear();
            out.try_reserve_exact(len).map_err(|_| ReadError::OutOfMemory)?;
            let mut done = 0usize;
            while done < len {
                // `try_reserve_exact` guarantees capacity for `len` bytes. `pread` fills the
                // uninitialized spare capacity directly, so the payload is not zero-filled and
                // written twice; only the written prefix is exposed via `set_len`.
                let dst = unsafe { out.as_mut_ptr().add(done) };
                let n = unsafe {
                    libc::pread(
                        self.fd,
                        dst.cast::<libc::c_void>(),
                        len - done,
                        (start + done) as libc::off_t,
                    )
                };
                if n < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.kind() == std::io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(ReadError::Io);
                }
                if n == 0 {
                    // Object shrank below the registered size.
                    return Err(ReadError::OutOfRange);
                }
                done += n as usize;
            }
            // SAFETY: every byte in `0..len` was written by successful `pread` calls above.
            unsafe { out.set_len(len) };
            Ok(())
        }
    }
}

/// Why a mapped-pool slot read failed: out-of-range/IO failures are caller input errors,
/// while an allocation failure is a transient engine resource shortage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadError {
    OutOfRange,
    Io,
    OutOfMemory,
}

pub use imp::MappedPool;

pub struct RegisteredPool {
    pub pool_name: String,
    pub slot_count: u32,
    pub slot_size: u64,
    pub mapped: Arc<MappedPool>,
    /// per-slot committed seq (initial 0) and occupied flag
    pub committed: Vec<u64>,
    pub occupied: Vec<bool>,
}

pub struct ShmSession {
    pub session_id: String,
    pub pools: BTreeMap<String, RegisteredPool>,
    pub idle_since: std::time::Instant,
    pub in_use: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

pub struct ShmRegistry {
    pub sessions: BTreeMap<String, ShmSession>,
    pub session_timeout: std::time::Duration,
}

/// Maximum live (unexpired) shm sessions; each session pins a mapped region.
pub const MAX_SHM_SESSIONS: usize = 64;

impl Default for ShmRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ShmRegistry {
    pub fn new() -> Self {
        Self { sessions: BTreeMap::new(), session_timeout: std::time::Duration::from_secs(600) }
    }

    pub fn new_session_id() -> String {
        use rand::RngCore;
        let mut b = [0u8; 16];
        rand::rng().fill_bytes(&mut b);
        hex::encode(b)
    }

    /// Expire idle sessions without in-flight requests.
    pub fn expire(&mut self) {
        let now = std::time::Instant::now();
        let timeout = self.session_timeout;
        // Acquire pairs with the SeqCst release in ShmLease::drop so a slot released just
        // before expiry is observed before deciding the session is idle.
        self.sessions.retain(|_, s| {
            s.in_use.load(Ordering::Acquire) > 0
                || now.saturating_duration_since(s.idle_since) < timeout
        });
    }
}

pub fn register_pool(
    reg: &mut ShmRegistry,
    pool_name: &str,
    slot_count: u32,
    slot_size: u64,
    same_machine: bool,
) -> CResult<String> {
    if !same_machine {
        return Err(CErr::bad("shm requires a same-machine connection"));
    }
    if pool_name.is_empty() || pool_name.len() > 256 {
        return Err(CErr::bad("pool_name must be non-empty and at most 256 bytes"));
    }
    if slot_count == 0 || slot_count > 64 {
        return Err(CErr::bad("slot_count must be in 1..64"));
    }
    if slot_size == 0 || slot_size > 134_217_728 {
        return Err(CErr::bad("slot_size must be in 1..128 MB"));
    }
    let total = (slot_count as u64)
        .checked_mul(slot_size)
        .ok_or_else(|| CErr::bad("slot_count * slot_size overflows"))?;
    reg.expire();
    if reg.sessions.len() >= MAX_SHM_SESSIONS {
        // Protocol §3.5: exceeding an implementation capacity limit is BAD_INPUT.
        return Err(CErr::bad("shm session capacity reached"));
    }
    let mapped = match imp::open_pool(pool_name, total) {
        Ok(m) => m,
        Err((true, msg)) => return Err(CErr::new(Code::EngineUnavailable, msg)),
        Err((false, msg)) => return Err(CErr::bad(msg)),
    };
    let session_id = ShmRegistry::new_session_id();
    let pool = RegisteredPool {
        pool_name: pool_name.to_string(),
        slot_count,
        slot_size,
        mapped: Arc::new(mapped),
        committed: vec![0; slot_count as usize],
        occupied: vec![false; slot_count as usize],
    };
    let mut pools = BTreeMap::new();
    pools.insert(pool_name.to_string(), pool);
    reg.sessions.insert(
        session_id.clone(),
        ShmSession {
            session_id: session_id.clone(),
            pools,
            idle_since: std::time::Instant::now(),
            in_use: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        },
    );
    Ok(session_id)
}
