//! Matched CSR metadata and a private server address space, without host IPC.
use super::{DataSection, LookupError, Namespace, SelectedSection, invalid};
use crate::user::mm::{AddressSpace, SharedObject, SpaceConfig};
use crate::user::windows::arch::WinArch;
use crate::user::windows::memory::{Mem, VirtualMemory, VmError, mem, prot};
use crate::user::windows::objects::{LpcPort, Object, Objects};
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

pub(crate) mod activation;
pub(crate) mod client_data;
pub(crate) mod pid_export;

/// Measured native BASE per-user NLS reply size.
pub(crate) const BASE_NLS_BYTES: usize = 1660;
pub(crate) const ARM64_PLAIN_STARTUP_KERNEL: (u32, u32, u32) = (10, 0, 26200);

/// A measured BASE query failure is distinct from ALPC transport failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BaseNlsReply {
    Information(Arc<[u8; BASE_NLS_BYTES]>),
    Unsuccessful,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UserClientProfile {
    pub(crate) arch: WinArch,
    pub(crate) kernel: (u32, u32, u32),
    pub(crate) information_bytes: usize,
}

#[cfg(test)]
#[path = "csr/kernel_profile_tests.rs"]
mod kernel_profile_tests;

/// Measured CSR build sets. Callers also bind captured architecture/session
/// and exact selected section, peer, packet and readonly view identities. O(1).
pub(crate) fn supports_kernel(major: u32, minor: u32, build: u32) -> bool {
    major == 10 && minor == 0 && matches!(build, 29683 | 29695 | 29698 | 29704 | 29708)
}

/// The observed plain connection belongs to native ARM64 build 26200,
/// session 2. The broader secure/USER/BASE gates are independent.
pub(crate) fn supports_arm64_plain_startup(kernel: (u32, u32, u32), session: u32) -> bool {
    kernel == ARM64_PLAIN_STARTUP_KERNEL && session == 2
}

/// Complete CsrGetProcessId bodies observed on Windows ARM64 26200.
/// Both image-relative loads changed together in runner 20261213.244.1
/// (Actions job 154319150578). Never mix operands from different images.
pub(crate) fn matches_arm64_pid_getter(code: &[u8; 28]) -> bool {
    const ORIGINAL: [u8; 28] = [
        0x48, 0x15, 0x00, 0x90, 0x08, 0x01, 0x48, 0x39, 0x1F, 0x01, 0x00, 0x71, 0x68, 0x15, 0x00,
        0xB0, 0x08, 0x29, 0x40, 0xF9, 0xE0, 0x13, 0x88, 0x9A, 0xC0, 0x03, 0x5F, 0xD6,
    ];
    let mut updated = ORIGINAL;
    updated[5] = 0x81;
    updated[17] = 0x19;
    *code == ORIGINAL || *code == updated
}

pub(crate) fn supports_profile(arch: WinArch, major: u32, minor: u32, build: u32) -> bool {
    match arch {
        WinArch::Arm64 => supports_kernel(major, minor, build),
        WinArch::X64 => major == 10 && minor == 0 && matches!(build, 20348 | 26100),
        WinArch::X86 => false,
    }
}

/// Native server pointers remain protocol address values; the selected
/// readonly section supplies their bytes independently at a guest-owned base.
#[derive(Debug, Clone)]
pub(crate) struct CsrMetadata {
    pub(crate) arch: WinArch,
    /// Independently captured native kernel; guest PEB version edits cannot
    /// admit a different bridge layout or server protocol.
    pub(crate) kernel: (u32, u32, u32),
    pub(crate) session: u32,
    pub(crate) server_base: u64,
    pub(crate) statics_offset: u64,
    pub(crate) server_pid: u32,
}

impl CsrMetadata {
    fn supported(&self) -> bool {
        supports_profile(self.arch, self.kernel.0, self.kernel.1, self.kernel.2)
            || self.arch == WinArch::Arm64
                && supports_arm64_plain_startup(self.kernel, self.session)
    }

    pub(crate) fn supports_base_nls(&self) -> bool {
        match self.arch {
            WinArch::Arm64 => {
                supports_arm64_plain_startup(self.kernel, self.session)
                    || matches!(
                        (self.kernel, self.session),
                        ((10, 0, 29698), _) | ((10, 0, 29708), 1)
                    )
            }
            WinArch::X64 => self.session == 2 && self.supported(),
            WinArch::X86 => false,
        }
    }

    /// In addition to the existing ARM64 profiles, these native builds
    /// completed the same fixed USER request in session 2.
    pub(crate) fn additional_user_client(&self) -> Option<UserClientProfile> {
        if self.session != 2 {
            return None;
        }
        let information_bytes = match (self.arch, self.kernel) {
            (WinArch::Arm64, ARM64_PLAIN_STARTUP_KERNEL) | (WinArch::X64, (10, 0, 26100)) => {
                client_data::INFORMATION_BYTES
            }
            (WinArch::X64, (10, 0, 20348)) => client_data::SERVER_2022_INFORMATION_BYTES,
            _ => return None,
        };
        Some(UserClientProfile {
            arch: self.arch,
            kernel: self.kernel,
            information_bytes,
        })
    }

    fn child_start_profile(&self) -> Option<(WinArch, (u32, u32, u32))> {
        matches!(
            (self.arch, self.kernel, self.session),
            (WinArch::Arm64, (10, 0, 29708), 0 | 1)
                | (WinArch::Arm64, ARM64_PLAIN_STARTUP_KERNEL, 2)
                | (WinArch::X64, (10, 0, 20348 | 26100), 2)
        )
        .then_some((self.arch, self.kernel))
    }

    fn namespace_session(&self) -> Option<u32> {
        (self.session != 0).then_some(self.session)
    }

    pub(crate) fn directory_path(&self) -> Vec<u16> {
        match self.namespace_session() {
            Some(session) => format!("\\Sessions\\{session}\\Windows")
                .encode_utf16()
                .collect(),
            None => "\\Windows".encode_utf16().collect(),
        }
    }

    fn port_path(&self) -> Vec<u16> {
        let mut path = self.directory_path();
        path.extend("\\ApiPort".encode_utf16());
        path
    }
}

#[derive(Debug)]
pub(crate) struct CsrServer {
    pub(crate) metadata: CsrMetadata,
    section: Arc<DataSection>,
    connections: Arc<AtomicU32>,
    pub(crate) client_data: Option<Arc<client_data::CsrClientData>>,
    pub(crate) base_nls: Option<BaseNlsReply>,
}

impl CsrServer {
    pub(crate) fn section(&self) -> Arc<DataSection> {
        self.section.clone()
    }

    pub(crate) fn selected(
        section: Arc<DataSection>,
        metadata: CsrMetadata,
    ) -> io::Result<Arc<Self>> {
        Self::selected_with_client_data(section, metadata, None)
    }

    pub(crate) fn selected_with_client_data(
        section: Arc<DataSection>,
        metadata: CsrMetadata,
        client_data: Option<Arc<client_data::CsrClientData>>,
    ) -> io::Result<Arc<Self>> {
        Self::selected_with_data(section, metadata, client_data, None)
    }

    pub(crate) fn selected_with_data(
        section: Arc<DataSection>,
        metadata: CsrMetadata,
        client_data: Option<Arc<client_data::CsrClientData>>,
        base_nls: Option<BaseNlsReply>,
    ) -> io::Result<Arc<Self>> {
        let prefix = section
            .regions
            .first()
            .and_then(|region| region.bytes.as_ref())
            .ok_or_else(|| invalid("CSR metadata has no committed prefix"))?;
        let server_end = metadata.server_base.checked_add(section.size);
        let statics = metadata.statics_offset.checked_add(8);
        if !metadata.supported()
            || base_nls.is_some() && !metadata.supports_base_nls()
            || matches!(base_nls, Some(BaseNlsReply::Unsuccessful))
                && metadata.kernel != (10, 0, 29698)
            || section.size != 1 << 20
            || section.regions.len() != 2
            || section.regions[0].size != 5 * 4096
            || section.regions[1].bytes.is_some()
            || metadata.server_pid == 0
            || metadata.server_pid % 4 != 0
            || metadata.server_base == 0
            || metadata.server_base % 65536 != 0
            || server_end.is_none_or(|end| end > 1 << 47)
            || metadata.statics_offset != 0x750
            || statics.is_none_or(|end| end > prefix.len() as u64)
            || prefix.get(40..48) != Some(metadata.server_base.to_le_bytes().as_slice())
            || prefix.get(48..56) != Some(metadata.server_base.to_le_bytes().as_slice())
        {
            return Err(invalid(
                "CSR metadata differs from selected native section profile",
            ));
        }
        Ok(Arc::new(Self {
            metadata,
            section,
            connections: Arc::new(AtomicU32::new(0)),
            client_data,
            base_nls,
        }))
    }

    /// A separate modeled server maps the real pagefile backing and selected
    /// readonly section. No address in the host's CSR process is dereferenced.
    /// The server mapping owns a typed peer endpoint until this connection ends.
    pub(crate) fn peer(&self, backing: Arc<SharedObject>, size: u64) -> Result<CsrPeer, VmError> {
        self.connections
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                if count < 32 { Some(count + 1) } else { None }
            })
            .map_err(|_| VmError::NoMemory)?;
        let lease = ConnectionLease(self.connections.clone());
        let space = AddressSpace::new(SpaceConfig {
            va_limit: 1 << 47,
            arena_bytes: 1 << 20,
            reserved_phys: vec![],
        })
        .map_err(|_| VmError::NoMemory)?;
        let mut vm = VirtualMemory::new(space, 65536, 1 << 47);
        vm.map_data_section(
            self.section.clone(),
            self.metadata.server_base,
            0,
            self.section.size,
            prot::READONLY,
        )?;
        let view = vm.map_shared_view(backing, Some(0x1_0000_0000), 0, size)?;
        let base = view.base;
        let mut objects = Objects::default();
        let id = objects
            .try_create(Object::LpcPort(LpcPort::new(Some(view))))
            .ok_or(VmError::NoMemory)?;
        let handle = objects
            .open_access(id, false, 0x001F_0001)
            .ok_or(VmError::NoMemory)?;
        // These are modeled server identities, not handles to host processes.
        // The private server owns the records for the lifetime of this peer.
        objects
            .try_create(Object::Process {
                pid: self.metadata.server_pid,
                exit_code: None,
            })
            .ok_or(VmError::NoMemory)?;
        let server_thread = 4;
        objects
            .try_create(Object::Thread {
                tid: server_thread,
                exit_code: None,
            })
            .ok_or(VmError::NoMemory)?;
        Ok(CsrPeer {
            vm,
            objects,
            handle,
            base,
            client_data: self.client_data.clone(),
            base_nls: self.base_nls.clone(),
            base_nls_kernel: self
                .metadata
                .supports_base_nls()
                .then_some(self.metadata.kernel),
            additional_user_client: self.metadata.additional_user_client(),
            child_start_profile: self.metadata.child_start_profile(),
            arm64_29708_session_one: self.metadata.arch == WinArch::Arm64
                && self.metadata.kernel == (10, 0, 29708)
                && self.metadata.session == 1,
            server_pid: self.metadata.server_pid,
            server_thread,
            next_message: 1,
            capture_storage: None,
            _lease: lease,
        })
    }
}

/// The server side of one connection, isolated from the caller address space.
/// Dropping the connection releases its entire private server VM/object table.
pub(crate) struct CsrPeer {
    pub(crate) vm: VirtualMemory,
    objects: Objects,
    handle: u32,
    pub(crate) base: u64,
    pub(crate) client_data: Option<Arc<client_data::CsrClientData>>,
    pub(crate) base_nls: Option<BaseNlsReply>,
    /// The selected native kernel when BASE is admitted for this peer's session.
    pub(crate) base_nls_kernel: Option<(u32, u32, u32)>,
    pub(crate) additional_user_client: Option<UserClientProfile>,
    pub(crate) child_start_profile: Option<(WinArch, (u32, u32, u32))>,
    pub(crate) arm64_29708_session_one: bool,
    pub(crate) server_pid: u32,
    pub(crate) server_thread: u32,
    next_message: u32,
    capture_storage: Option<u64>,
    _lease: ConnectionLease,
}

impl CsrPeer {
    pub(crate) fn take_message_id(&mut self) -> Result<u32, VmError> {
        let id = self.next_message;
        self.next_message = id.checked_add(1).ok_or(VmError::NoMemory)?;
        Ok(id)
    }

    /// Bounded private server storage for one synchronous CSR capture. Each
    /// peer reuses one page and one increasing message identifier; neither
    /// address nor identity is acquired from a host server process.
    pub(crate) fn prepare_capture(
        &mut self,
        header: &[u8; 40],
        information: &[u8],
    ) -> Result<(u64, u32), VmError> {
        if !matches!(
            information.len(),
            client_data::INFORMATION_BYTES
                | client_data::SERVER_2022_INFORMATION_BYTES
                | BASE_NLS_BYTES
        ) {
            return Err(VmError::NoMemory);
        }
        let mut bytes = vec![0; 40 + information.len() + 4];
        bytes[..40].copy_from_slice(header);
        bytes[40..40 + information.len()].copy_from_slice(information);
        self.prepare_capture_buffer(&mut bytes)
    }

    pub(crate) fn prepare_capture_buffer(
        &mut self,
        bytes: &mut [u8],
    ) -> Result<(u64, u32), VmError> {
        if !(40..=4096).contains(&bytes.len()) {
            return Err(VmError::InvalidParameter);
        }
        let next = self.next_message.checked_add(1).ok_or(VmError::NoMemory)?;
        let (base, newly_allocated) = match self.capture_storage {
            Some(base) => (base, false),
            None => (
                self.vm
                    .allocate(
                        Some(0x2_0000_0000),
                        4096,
                        mem::RESERVE | mem::COMMIT,
                        prot::READWRITE,
                    )?
                    .0,
                true,
            ),
        };
        bytes[8..16].fill(0);
        if self.vm.space().wr(base, bytes).is_err() {
            if newly_allocated {
                self.vm.release(base)?;
            }
            return Err(VmError::NoMemory);
        }
        self.capture_storage = Some(base);
        let message = self.next_message;
        self.next_message = next;
        Ok((base, message))
    }
}
struct ConnectionLease(Arc<AtomicU32>);
impl Drop for ConnectionLease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}
impl std::fmt::Debug for CsrPeer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CsrPeer")
            .field("base", &self.base)
            .field("handle", &self.handle)
            .field("handles", &self.objects.handle_count())
            .field("committed-bytes", &self.vm.committed_bytes())
            .finish()
    }
}

impl Namespace {
    pub(crate) fn select_csr_server(&mut self, server: Arc<CsrServer>) -> io::Result<()> {
        if self.csr_server.is_some() {
            return Err(invalid("CSR server selection is immutable"));
        }
        let name = server.metadata.port_path();
        self.lookup_port(&name)
            .map_err(|_| invalid("selected CSR port entry is absent"))?;
        let name = DataSection::path_for_session(server.metadata.namespace_session());
        match self.lookup_installed_section(None, &name, 0, false) {
            Ok(SelectedSection::Data(section)) if Arc::ptr_eq(&section, &server.section) => {}
            _ => {
                return Err(invalid(
                    "CSR server and namespace section identities differ",
                ));
            }
        }
        self.csr_server = Some(server);
        Ok(())
    }

    /// Resolve the immutable captured owner through its selected port entry.
    /// No caller path or host operation participates in this lookup.
    pub(crate) fn selected_csr_server(&self) -> Result<Arc<CsrServer>, LookupError> {
        let server = self.csr_server.as_ref().ok_or(LookupError::Unselected)?;
        self.csr_server(&server.metadata.port_path())
    }

    pub(crate) fn csr_server(&self, name: &[u16]) -> Result<Arc<CsrServer>, LookupError> {
        self.lookup_port(name)?;
        let server = self.csr_server.clone().ok_or(LookupError::Unselected)?;
        if name != server.metadata.port_path() {
            return Err(LookupError::Unselected);
        }
        Ok(server)
    }
}
