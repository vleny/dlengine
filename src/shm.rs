//! Shared-memory pool mapping and slot state (inference-protocol §3.5).

use crate::err::{CErr, CResult, Code};
use std::collections::BTreeMap;

#[cfg(windows)]
mod imp {

    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Memory::{
        MapViewOfFile, OpenFileMappingW, UnmapViewOfFile, VirtualQuery, FILE_MAP_READ,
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
        loop {
            let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let q = unsafe {
                VirtualQuery(
                    addr as *const _,
                    &mut mbi,
                    std::mem::size_of::<MEMORY_BASIC_INFORMATION>() as usize,
                )
            };
            if q == 0 || mbi.State == 0 || mbi.RegionSize == 0 {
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
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        let handle = unsafe { OpenFileMappingW(FILE_MAP_READ, 0, wide.as_ptr()) };
        if handle.is_null() {
            return Err((false, format!("OpenFileMappingW failed for `{name}`")));
        }
        let view = unsafe { MapViewOfFile(handle, FILE_MAP_READ, 0, 0, 0) };
        if view.Value.is_null() {
            let err = std::io::Error::last_os_error();
            unsafe { CloseHandle(handle) };
            return Err((true, format!("MapViewOfFile failed: {err}")));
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
        pub fn slice(&self, start: usize, len: usize) -> Option<&[u8]> {
            if start.checked_add(len)? > self.len {
                return None;
            }
            unsafe { Some(std::slice::from_raw_parts(self.base.add(start), len)) }
        }
    }
}

#[cfg(unix)]
mod imp {
    use crate::err::{CErr, CResult, Code};
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    pub struct MappedPool {
        base: *const u8,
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
            let mut st: libc::stat = std::mem::zeroed();
            if libc::fstat(fd, &mut st) != 0 {
                libc::close(fd);
                return Err((false, "fstat failed".into()));
            }
            if (st.st_size as u64) < need_bytes {
                libc::close(fd);
                return Err((false, "shared memory object smaller than requested size".into()));
            }
            let ptr = libc::mmap(std::ptr::null_mut(), st.st_size as usize, libc::PROT_READ, libc::MAP_SHARED, fd, 0);
            libc::close(fd);
            if ptr == libc::MAP_FAILED {
                return Err((true, "mmap failed".into()));
            }
            Ok(MappedPool { base: ptr as *const u8, len: st.st_size as usize })
        }
    }

    impl Drop for MappedPool {
        fn drop(&mut self) {
            unsafe {
                libc::munmap(self.base as *mut libc::c_void, self.len);
            }
        }
    }

    impl MappedPool {
        pub fn slice(&self, start: usize, len: usize) -> Option<&[u8]> {
            if start.checked_add(len)? > self.len {
                return None;
            }
            unsafe { Some(std::slice::from_raw_parts(self.base.add(start), len)) }
        }
    }
}

pub use imp::MappedPool;

pub struct RegisteredPool {
    pub pool_name: String,
    pub slot_count: u32,
    pub slot_size: u64,
    pub mapped: MappedPool,
    /// per-slot committed seq (initial 0) and occupied flag
    pub committed: Vec<u64>,
    pub occupied: Vec<bool>,
}

impl RegisteredPool {
    pub fn read_slot(&self, idx: u32, data_size: u64) -> CResult<&[u8]> {
        let start = (idx as u64).checked_mul(self.slot_size).ok_or_else(|| CErr::input_item(0, "slot offset overflow"))? as usize;
        self.mapped
            .slice(start, data_size as usize)
            .ok_or_else(|| CErr::new(Code::InputMismatch, "slot data out of mapped range"))
    }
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
        self.sessions.retain(|_, s| {
            s.in_use.load(std::sync::atomic::Ordering::Relaxed) > 0
                || now.duration_since(s.idle_since) < timeout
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
        mapped,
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
