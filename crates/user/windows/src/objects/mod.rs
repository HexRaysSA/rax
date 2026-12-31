//! Kernel objects and the process handle table.
//!
//! Objects are reference-counted by the handles that name them (and by
//! internal references such as a thread's own object). Handle values are
//! multiples of 4 allocated lowest-first from 4, and the low two bits of a
//! handle are ignored on lookup (they are tag bits on Windows). The
//! pseudo-handles `GetCurrentProcess()` (-1) and `GetCurrentThread()` (-2)
//! are not table entries; callers resolve them.
//!
//! Named objects share a process-local model of session/global namespaces.
//! Names are case-sensitive; Local aliases the default session namespace,
//! while Global is distinct. Private namespaces use the guest process's object table.

use super::object_namespace::MemoryNotification;
use rax_core::time::Instant;
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

mod desktop;
pub use desktop::Desktop;
mod window_station;
pub use window_station::WindowStation;
mod directory;
mod etw;
mod file_name;
mod file_state;
pub(crate) use file_state::{FileState, finish_file_write};
mod file_directory;
pub(crate) use file_directory::{DirectoryEntry, DirectoryScan};
mod lpc;
mod named;
pub use lpc::LpcPort;
pub(crate) use lpc::{LsarpcInterface, LsarpcPolicies, LsarpcPolicyContext};
mod pipe;
pub use pipe::PipeEnd;
pub(crate) use pipe::PipeInformation;
mod primary_token;
mod registry_notify;
pub(crate) use registry_notify::RegistryCompletion;
mod scheduler;
pub use scheduler::SchedulerData;
mod timers;
pub use timers::Timer2Schedule;
mod wait_packets;
mod wnf;
pub use wait_packets::CompletionPacket;

/// An object identifier.
pub type ObjId = u32;

/// `GetCurrentProcess()`.
pub const CURRENT_PROCESS: u64 = u64::MAX;
/// `GetCurrentThread()`.
pub const CURRENT_THREAD: u64 = u64::MAX - 1;

/// Which host standard stream a console handle uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StdStream {
    /// Standard input.
    In,
    /// Standard output.
    Out,
    /// Standard error.
    Err,
}

/// An open file.
#[derive(Debug)]
pub struct FileObj {
    /// Retained host file or directory; legacy metadata-only objects may omit it.
    pub host: Option<std::fs::File>,
    /// Host path.
    pub host_path: PathBuf,
    /// Windows path.
    pub path: String,
    /// Granted `GENERIC_*`/`FILE_*` access mask.
    pub access: u32,
    /// Granted file sharing mask.
    pub share: u32,
    /// Shared file identity and deferred-deletion lifetime.
    pub lifetime: std::sync::Arc<crate::filesystem::FileLifetime>,
    /// A CreateFile handle to the NUL device.
    pub null: bool,
    /// Opened with `FILE_APPEND_DATA` only: writes go to the end.
    pub append: bool,
    /// `FILE_FLAG_DELETE_ON_CLOSE`.
    pub delete_on_close: bool,
    /// A directory handle.
    pub directory: bool,
    /// `FILE_FLAG_OVERLAPPED`.
    pub overlapped: bool,
}

/// A kernel object.
#[derive(Debug)]
pub enum Object {
    /// A file or directory.
    File(FileObj),
    /// A selected, guest-owned kernel security-device file; never a host HANDLE.
    SecurityFile(super::object_namespace::security_device::SecurityDevice),
    /// A guest-owned file on the portable GameOS virtual console device.
    GameOsXvcFile,
    /// The offline profile's guest-only storage adapter.
    GameOsScsiAdapter,
    /// An offline GameOS message queue with a process-owned registration.
    GameOsXvcQueue {
        registered: bool,
        bound: bool,
        pending: Option<(u64, u64)>,
    },
    /// A console standard stream (the host's stdin, stdout, or stderr).
    Console(StdStream),
    /// The `NUL` device.
    Null,
    /// An event.
    Event {
        /// Manual-reset.
        manual: bool,
        /// Native signal state (LONG): zero is nonsignaled. NtCreateEvent
        /// retains the low BOOLEAN byte, including noncanonical 2..=255.
        signaled: i32,
    },
    /// A mutex (mutant).
    Mutex {
        /// Owning thread.
        owner: Option<u32>,
        /// Recursion count.
        count: u32,
        /// The owner ended without releasing it.
        abandoned: bool,
    },
    /// A semaphore.
    Semaphore {
        /// Current count.
        count: i32,
        /// Maximum count.
        max: i32,
    },
    /// A thread.
    Thread {
        /// Thread id.
        tid: u32,
        /// Exit code once it has ended.
        exit_code: Option<u32>,
    },
    /// A process.
    Process {
        /// Process id.
        pid: u32,
        /// Exit code once it has ended.
        exit_code: Option<u32>,
    },
    /// A waitable timer.
    Timer {
        /// Manual-reset (notification) timer.
        manual: bool,
        /// Signaled.
        signaled: bool,
        /// When it next fires.
        due: Option<Instant>,
        /// Period in milliseconds (0 = one-shot).
        period_ms: u32,
    },
    /// An extended NT timer, distinct from the legacy Timer object.
    IrTimer {
        /// Raw validated TIMER2 attributes, including notification/resolution.
        attributes: u32,
        /// Captured IR timer role, present only with TIMER2_ATTRIBUTE_IR_TIMER.
        timer_id: Option<u32>,
        /// Constructor starts unsignaled; successful arming resets the signal.
        signaled: bool,
        /// Pending expiration, removed by cancellation or one-shot expiry.
        schedule: Option<Timer2Schedule>,
    },
    /// A memory partition in the portable GameOS namespace.
    MemoryPartition {
        /// Guest-only partition identifier.
        partition_id: u32,
    },
    /// A portable GameOS user-physical section associated with a guest partition.
    GameOsPhysicalSection(std::sync::Arc<super::memory::GameOsPhysicalSection>),
    /// An active scope for the portable GameOS lock-memory privilege.
    GameOsLockMemoryScope,
    /// A user-mode thread-pool timer.
    ThreadpoolTimer {
        /// Guest callback address.
        callback: u64,
        /// Guest-supplied callback context.
        context: u64,
        /// Pending expiration, with relative and absolute clock semantics.
        schedule: Option<Timer2Schedule>,
    },
    /// A user-mode thread-pool work registration.
    ThreadpoolWork {
        /// Guest callback address.
        callback: u64,
        /// Guest-supplied callback context.
        context: u64,
        /// Submitted callbacks that have yet to return or be canceled.
        pending: u32,
    },
    /// An event wait that queues one callback per arm.
    ThreadpoolWait {
        callback: u64,
        context: u64,
        armed: Option<(u64, ObjId)>,
        pending: u32,
    },
    /// Registered completion callback on an offline GameOS queue.
    ThreadpoolIo {
        file: ObjId,
        callback: u64,
        context: u64,
        armed: u32,
    },
    /// A file mapping (section).
    Mapping {
        /// Backing file, if any.
        file: Option<ObjId>,
        /// Maximum size in bytes.
        size: u64,
        /// Page protection.
        protect: u32,
        /// Native SEC_* allocation attributes of this section.
        attributes: u32,
        /// Contents of a pagefile-backed mapping, shared by its views.
        shared: Option<std::sync::Arc<rax_user_core::mm::SharedObject>>,
    },
    /// The local NPFS directory used to create an anonymous pipe.
    PipeDirectory,
    /// An anonymous pipe end.
    Pipe {
        /// The guest-owned endpoint. Metadata fixtures can omit its data plane.
        end: Option<PipeEnd>,
        /// The write end.
        write: bool,
    },
    /// An I/O completion port.
    CompletionPort {
        /// Native-width completion payloads, in delivery order.
        queue: std::collections::VecDeque<CompletionPacket>,
        /// Effective runnable-thread limit; zero requests the guest CPU count.
        /// Construction records it; completion dequeue must enforce it.
        concurrency: u32,
    },
    /// An emulated LPC communication endpoint with an owned local section view.
    LpcPort(LpcPort),
    /// An NT wait packet. A new packet is notification-signaled: object waits
    /// do not consume its state. Association services own later transitions.
    WaitCompletionPacket {
        /// Packet signal state, shared by every duplicate guest handle.
        signaled: bool,
    },
    /// A dormant NT thread-pool worker factory. Activation/packet scheduling
    /// belongs to the worker-factory services, not to construction.
    WorkerFactory {
        /// Owned completion-port reference, independent of its caller handle.
        port: ObjId,
        /// Owned explicit process-object reference, if a real handle was used.
        process: Option<ObjId>,
        /// Target guest process identity; pseudo handles refer to this process.
        pid: u32,
        /// Worker entry address, not dereferenced by the constructor.
        start: u64,
        /// Worker entry parameter.
        parameter: u64,
        /// Unsigned maximum; zero is retained, not expanded to the CPU count.
        maximum: u32,
        /// Last successfully captured class14 soft-limit request. None means
        /// no request has been recorded; the native constructor default is
        /// unknown. This does not imply an effective active-worker limit.
        soft_maximum: Option<u32>,
        /// Last accepted class13 ULONG request; no effective flag policy is inferred.
        /// None records no guest request, not a native constructor default.
        flags_request: Option<u32>,
        /// Last successful class2 relative timeout, normalized in signed 100 ns
        /// ticks. None means no recorded request; no native default is inferred.
        /// Active worker scheduling is independent of this dormant state.
        idle_timeout: Option<i64>,
        /// Measured class7 BindingCount, initially zero. Class3 zero requests
        /// set all bits; nonzero requests add a signed delta with saturation.
        binding_count: u32,
        /// Requested/default stack reserve in bytes, without creation rounding.
        reserve: u64,
        /// Requested/default stack commit in bytes.
        commit: u64,
    },
    /// A dormant process-local ETW provider registration. The private160 B
    /// request is captured verbatim; later guest writes do not change it.
    EtwRegistration {
        /// Opaque measured kernel header, including GUID and user context.
        request: Box<[u8; 160]>,
        /// Once-captured provider traits; caller writes cannot alter this blob.
        traits: Option<Box<[u8]>>,
        /// Last accepted binary-tracking information class (0 or 4).
        binary_tracking_class: Option<u8>,
        /// Last explicit choice to interpret the event descriptor type byte.
        descriptor_type: Option<bool>,
    },
    /// A process-local scheduler-data owner, distinct from a mapped Section.
    /// Slot/data binding is a separate service; constructor handles own this
    /// identity until their final close or process object-table drain.
    SchedulerSharedData {
        /// The guest process owning the scheduler-data identity.
        pid: u32,
        /// Lazy mapped view and fixed slot occupancy.
        data: SchedulerData,
    },
    /// A private immutable runtime registry key shared by opened handles.
    Key(std::sync::Arc<super::registry::Key>),
    /// A selected immutable NT object-manager directory, independent of files.
    Directory(std::sync::Arc<super::object_namespace::Directory>),
    /// Selected installed image-section metadata, independent of native HANDLEs.
    ImageSection(std::sync::Arc<super::object_namespace::ImageSection>),
    /// Selected immutable data-section bytes and native grant metadata.
    DataSection(std::sync::Arc<super::object_namespace::DataSection>),
    /// A created non-image section over a retained, live file resource.
    FileSection(std::sync::Arc<super::object_namespace::FileSection>),
    /// A selected immutable NT symbolic link, shared across guest handles.
    SymbolicLink(std::sync::Arc<super::object_namespace::SymbolicLink>),
    /// This process's immutable captured primary-token subject; no host HANDLE.
    PrimaryToken,
    /// An immutable captured impersonation subject, never a host token HANDLE.
    ImpersonationToken(std::sync::Arc<super::security::Subject>),
    /// A guest-created token duplicating the immutable local primary subject.
    GuestImpersonationToken {
        subject: std::sync::Arc<super::security::Subject>,
        level: u32,
    },
    /// The selected desktop, independent of its intrinsically attached handle.
    Desktop(std::sync::Arc<Desktop>),
    WindowStation(std::sync::Arc<WindowStation>),
    /// An object this implementation only needs to name (e.g. registry keys).
    Opaque(&'static str),
}

impl Object {
    /// The object type name `NtQueryObject` reports.
    pub fn type_name(&self) -> &'static str {
        match self {
            Object::File(_)
            | Object::SecurityFile(_)
            | Object::GameOsXvcFile
            | Object::GameOsScsiAdapter
            | Object::GameOsXvcQueue { .. }
            | Object::Console(_)
            | Object::Null => "File",
            Object::Event { .. } => "Event",
            Object::Mutex { .. } => "Mutant",
            Object::Semaphore { .. } => "Semaphore",
            Object::Thread { .. } => "Thread",
            Object::Process { .. } => "Process",
            Object::Timer { .. } => "Timer",
            Object::IrTimer { .. } => "IRTimer",
            Object::Mapping { .. }
            | Object::ImageSection(_)
            | Object::DataSection(_)
            | Object::FileSection(_)
            | Object::GameOsPhysicalSection(_) => "Section",
            Object::PipeDirectory | Object::Pipe { .. } => "File",
            Object::CompletionPort { .. } => "IoCompletion",
            Object::LpcPort(_) => "ALPC Port",
            Object::WaitCompletionPacket { .. } => "WaitCompletionPacket",
            Object::WorkerFactory { .. } => "TpWorkerFactory",
            Object::EtwRegistration { .. } => "EtwRegistration",
            Object::SchedulerSharedData { .. } => "SchedulerSharedData",
            Object::Key(_) => "Key",
            Object::Directory(_) => "Directory",
            Object::SymbolicLink(_) => "SymbolicLink",
            Object::PrimaryToken
            | Object::ImpersonationToken(_)
            | Object::GuestImpersonationToken { .. } => "Token",
            Object::Desktop(_) => "Desktop",
            Object::WindowStation(_) => "WindowStation",
            Object::MemoryPartition { .. } => "Partition",
            Object::GameOsLockMemoryScope => "GameOsLockMemoryScope",
            Object::ThreadpoolTimer { .. } => "ThreadpoolTimer",
            Object::ThreadpoolWork { .. } => "ThreadpoolWork",
            Object::ThreadpoolWait { .. } => "ThreadpoolWait",
            Object::ThreadpoolIo { .. } => "ThreadpoolIo",
            Object::Opaque(t) => t,
        }
    }
}

#[derive(Debug)]
struct Entry {
    obj: Object,
    event_security: Option<Box<super::security::event::EventSecurity>>,
    section_security: Option<Box<super::security::section::Access>>,
    /// Registry key-body tags survive duplicated handles, independently of
    /// immutable snapshot identity and the caller's low handle bits.
    registry_tags: Option<u32>,
    registry_views: Option<std::sync::Arc<super::registry::RegistryViews>>,
    /// Read-only installed-library authority, retained independently of a catalog.
    runtime_library: bool,
    /// Per-open NT mode, shared by duplicate handles, separate from file identity.
    file_state: FileState,
    /// Naming belongs to this open, including its original mapped volume.
    file_name_origin: Option<Result<super::filesystem::FileNameOrigin, String>>,
    directory_scan: Option<Box<DirectoryScan>>,
    refs: u32,
    name: Option<String>,
    native_name: Option<super::object_namespace::NativeName>,
    /// Guest Win32 start address, retained until the last thread-object reference.
    thread_start: Option<u64>,
    /// Kernel creation state outlives the guest thread's TEB and scheduler entry.
    thread_creation_flags: u32,
    /// UTF-16 bytes of the thread's description.
    thread_name: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
struct HandleEntry {
    obj: ObjId,
    access: u32,
    inherit: bool,
    protect_from_close: bool,
}

/// Objects and handles.
#[derive(Debug, Default)]
pub struct Objects {
    objs: HashMap<ObjId, Entry>,
    next: ObjId,
    handles: BTreeMap<u32, HandleEntry>,
    names: HashMap<String, ObjId>,
    private_namespaces:
        HashMap<std::sync::Arc<super::object_namespace::private_boundary::Boundary>, ObjId>,
    packets: wait_packets::PacketAssociations,
    /// One process-owned notification Event, independent of caller handles.
    wnf_event: Option<ObjId>,
    /// ETW process notification registration is independent of WNF.
    etw_event: Option<ObjId>,
    /// A selected manual-reset event retained across the last caller close.
    lsa_authentication_event: Option<ObjId>,
    /// Selected notifications and the last virtual memory-pressure state.
    memory_notifications: [Option<(ObjId, bool)>; 2],
    /// The process owns its primary token independently of caller handles.
    primary_token: Option<ObjId>,
    primary_token_adjusted: Option<std::sync::Arc<super::security::Subject>>,
    token_modified_id: u32,
    desktop: Option<(ObjId, u32)>,
    window_station: Option<(ObjId, u32)>,
    wnf_subscriptions: wnf::Subscriptions,
    scheduler_bindings: BTreeMap<u32, (ObjId, u32)>,
    retired_scheduler_views: Vec<super::memory::SchedulerView>,
    retired_lpc_views: Vec<super::memory::SharedViewOwner>,
    registry_notifications: registry_notify::Notifications,
}

fn name_key(name: &str) -> String {
    if let Some(n) = name.strip_prefix("Global\\") {
        format!("Global\\{n}")
    } else {
        format!("Local\\{}", name.strip_prefix("Local\\").unwrap_or(name))
    }
}

impl Objects {
    /// Creates an object with no references yet.
    pub fn create(&mut self, obj: Object) -> ObjId {
        self.try_create(obj)
            .expect("internal object capacity exhausted")
    }

    pub(crate) fn try_create_pipe_reader(&mut self, pid: u32, quota: u32) -> Option<ObjId> {
        // Object identifiers are local to the creating process. The channel
        // retains the combined identity across duplicated and inherited ends.
        let index = (u64::from(pid) << 32) | u64::from(self.next.checked_add(1)?);
        self.try_create(Object::Pipe {
            end: Some(PipeEnd::reader(quota, index)),
            write: false,
        })
    }

    /// Creates an unreferenced object, rejecting identifier exhaustion.
    pub fn try_create(&mut self, obj: Object) -> Option<ObjId> {
        let next = self.next.checked_add(1)?;
        if let Object::WorkerFactory { port, process, .. } = &obj {
            if !matches!(self.obj(*port), Some(Object::CompletionPort { .. }))
                || process.is_some_and(|id| !matches!(self.obj(id), Some(Object::Process { .. })))
            {
                return None;
            }
            // At most two references: validate every count before changing
            // either. Publication rollback and final close release them below.
            let ids = [*port, process.unwrap_or(*port)];
            self.retain_many(&ids[..if process.is_some() { 2 } else { 1 }])
                .ok()?;
        }
        let registry_tags = match &obj {
            Object::Key(key) if key.redirected_view.is_some() => None,
            _ => Some(0),
        };
        let file_mode = match &obj {
            Object::File(file) => {
                if file.overlapped {
                    0
                } else {
                    0x20
                }
            }
            Object::Console(_) | Object::Null | Object::PipeDirectory | Object::Pipe { .. } => 0x20,
            _ => 0,
        };
        self.objs.insert(
            next,
            Entry {
                obj,
                event_security: None,
                section_security: None,
                registry_tags,
                registry_views: None,
                runtime_library: false,
                file_state: FileState::new(file_mode),
                file_name_origin: None,
                directory_scan: None,
                refs: 0,
                name: None,
                native_name: None,
                thread_start: None,
                thread_creation_flags: 0,
                thread_name: Vec::new(),
            },
        );
        self.next = next;
        Some(next)
    }

    pub(crate) fn private_namespace(
        &self,
        boundary: &super::object_namespace::private_boundary::Boundary,
    ) -> Option<ObjId> {
        self.private_namespaces.get(boundary).copied()
    }

    pub(crate) fn create_private_namespace(
        &mut self,
        directory: std::sync::Arc<super::object_namespace::Directory>,
    ) -> Option<ObjId> {
        const MAX_NAMESPACES: usize = 1024;
        if self.private_namespaces.len() >= MAX_NAMESPACES {
            return None;
        }
        let boundary = directory.private.as_ref()?.boundary.clone();
        debug_assert!(!self.private_namespaces.contains_key(&boundary));
        let id = self.try_create(Object::Directory(directory))?;
        self.private_namespaces.insert(boundary, id);
        Some(id)
    }

    pub(crate) fn unlink_private_namespace(&mut self, id: ObjId) -> bool {
        let Some(Object::Directory(directory)) = self.obj(id) else {
            return false;
        };
        let Some(private) = &directory.private else {
            return false;
        };
        let boundary = private.boundary.clone();
        if self.private_namespace(&boundary) != Some(id) {
            return false;
        }
        self.private_namespaces.remove(&boundary).is_some()
    }

    pub(crate) fn set_event_security(
        &mut self,
        id: ObjId,
        security: super::security::event::EventSecurity,
    ) {
        let entry = self.objs.get_mut(&id).expect("new event object");
        assert!(matches!(entry.obj, Object::Event { .. }));
        entry.event_security = Some(Box::new(security));
    }

    pub(crate) fn event_security(
        &self,
        handle: u64,
    ) -> Option<&super::security::event::EventSecurity> {
        self.objs.get(&self.id(handle)?)?.event_security.as_deref()
    }

    pub(crate) fn event_open_access(
        &self,
        id: ObjId,
        desired: u32,
    ) -> Option<Result<u32, super::security::AccessError>> {
        let security = self.objs.get(&id)?.event_security.as_deref()?;
        Some(
            self.primary_token_subject()
                .ok_or(super::security::AccessError::Unavailable(
                    "named event access requires the selected guest security subject",
                ))
                .and_then(|subject| {
                    let policy =
                        self.primary_token_scalar(super::security::event::TOKEN_MANDATORY_POLICY);
                    security.open_grant(&subject, policy, desired)
                }),
        )
    }

    pub(crate) fn set_section_security(
        &mut self,
        id: ObjId,
        security: super::security::section::Access,
    ) {
        let entry = self.objs.get_mut(&id).expect("new named pagefile section");
        assert!(matches!(entry.obj, Object::Mapping { .. }));
        entry.section_security = Some(Box::new(security));
    }

    pub(crate) fn section_open_access(
        &self,
        id: ObjId,
        desired: u32,
    ) -> Option<Result<u32, super::security::section::AccessError>> {
        use super::security::section::AccessError;
        let security = self.objs.get(&id)?.section_security.as_deref()?;
        Some(
            self.primary_token_subject()
                .ok_or(AccessError::Unavailable(
                    "named section access requires the selected guest security subject",
                ))
                .and_then(|subject| security.grant(&subject, desired)),
        )
    }

    pub(crate) fn set_thread_start(&mut self, id: ObjId, start: u64, flags: u32) {
        let entry = self.objs.get_mut(&id).expect("new thread object");
        assert!(matches!(entry.obj, Object::Thread { .. }));
        entry.thread_start = Some(start);
        entry.thread_creation_flags = flags;
    }

    pub(crate) fn thread_start(&self, id: ObjId) -> Option<u64> {
        self.objs.get(&id)?.thread_start
    }

    pub(crate) fn thread_creation_flags(&self, id: ObjId) -> Option<u32> {
        let entry = self.objs.get(&id)?;
        // Foreign/synthetic thread objects do not acquire invented kernel state.
        entry.thread_start.map(|_| entry.thread_creation_flags)
    }

    /// ThreadHideFromDebugger, which cannot be cleared again. `false` if the
    /// thread belongs to no guest process.
    pub(crate) fn hide_thread(&mut self, id: ObjId) -> bool {
        match self.objs.get_mut(&id) {
            Some(entry) if entry.thread_start.is_some() => {
                entry.thread_creation_flags |= 4;
                true
            }
            _ => false,
        }
    }

    /// The description of a guest thread, empty until it is set.
    pub(crate) fn thread_name(&self, id: ObjId) -> Option<&[u8]> {
        let entry = self.objs.get(&id)?;
        entry.thread_start.map(|_| &entry.thread_name[..])
    }

    /// `false` if the thread belongs to no guest process.
    pub(crate) fn set_thread_name(&mut self, id: ObjId, name: Vec<u8>) -> bool {
        match self.objs.get_mut(&id) {
            Some(entry) if entry.thread_start.is_some() => {
                entry.thread_name = name;
                true
            }
            _ => false,
        }
    }

    pub(crate) fn create_registry_key(
        &mut self,
        key: std::sync::Arc<super::registry::Key>,
        tags: u32,
    ) -> Option<ObjId> {
        self.create_registry_key_metadata(key, Some(tags))
    }

    pub(crate) fn create_registry_key_metadata(
        &mut self,
        key: std::sync::Arc<super::registry::Key>,
        tags: Option<u32>,
    ) -> Option<ObjId> {
        let id = self.try_create(Object::Key(key))?;
        self.objs.get_mut(&id)?.registry_tags = tags;
        Some(id)
    }

    pub(crate) fn registry_tags(&self, handle: u64) -> Option<u32> {
        let entry = self.objs.get(&self.id(handle)?)?;
        matches!(entry.obj, Object::Key(_))
            .then_some(entry.registry_tags)
            .flatten()
    }

    /// Replace the key body's captured-width tag field, including unknown
    /// initial metadata. Duplicates retain the same object entry.
    pub(crate) fn set_registry_tags(&mut self, handle: u64, tags: u16) -> bool {
        let Some(id) = self.id(handle) else {
            return false;
        };
        let Some(entry) = self.objs.get_mut(&id) else {
            return false;
        };
        if !matches!(entry.obj, Object::Key(_)) {
            return false;
        }
        entry.registry_tags = Some(u32::from(tags));
        true
    }

    pub(crate) fn set_registry_views(
        &mut self,
        id: ObjId,
        views: std::sync::Arc<super::registry::RegistryViews>,
    ) {
        self.objs
            .get_mut(&id)
            .expect("new registry object")
            .registry_views = Some(views);
    }
    pub(crate) fn registry_views(
        &self,
        handle: u64,
    ) -> Option<std::sync::Arc<super::registry::RegistryViews>> {
        self.objs.get(&self.id(handle)?)?.registry_views.clone()
    }

    /// Creates a named object, or finds the existing object of that name:
    /// `(id, existed)`.
    pub fn create_named(&mut self, name: &str, obj: Object) -> (ObjId, bool) {
        self.try_create_named(name, obj)
            .expect("internal object capacity exhausted")
    }

    /// Fallible named creation. The caller must independently check the
    /// existing object's type and the requested access grant.
    pub fn try_create_named(&mut self, name: &str, obj: Object) -> Option<(ObjId, bool)> {
        let key = name_key(name);
        if let Some(&id) = self.names.get(&key) {
            return Some((id, true));
        }
        let id = self.try_create(obj)?;
        self.objs.get_mut(&id).unwrap().name = Some(key.clone());
        self.names.insert(key, id);
        Some((id, false))
    }

    /// The object named `name`.
    pub fn by_name(&self, name: &str) -> Option<ObjId> {
        self.names.get(&name_key(name)).copied()
    }

    /// Adds an internal reference.
    pub fn retain(&mut self, id: ObjId) {
        if let Some(e) = self.objs.get_mut(&id) {
            e.refs += 1;
        }
    }

    /// Pins a complete wait set transactionally. Multiplicities are counted
    /// before publishing references: O(N) expected time and O(U) space for N
    /// identifiers and U distinct objects.
    pub fn retain_many(&mut self, ids: &[ObjId]) -> Result<(), &'static str> {
        let mut counts = HashMap::<ObjId, u32>::new();
        for &id in ids {
            let n = counts.entry(id).or_default();
            *n = n
                .checked_add(1)
                .ok_or("wait reference multiplicity overflow")?;
        }
        for (&id, &count) in &counts {
            self.objs
                .get(&id)
                .ok_or("wait object disappeared")?
                .refs
                .checked_add(count)
                .ok_or("wait object reference overflow")?;
        }
        for (id, count) in counts {
            self.objs.get_mut(&id).expect("validated wait object").refs += count;
        }
        Ok(())
    }

    /// Drops a reference; the object is destroyed at zero. Returns the
    /// destroyed object.
    pub fn release(&mut self, id: ObjId) -> Option<Object> {
        let e = self.objs.get_mut(&id)?;
        e.refs = e.refs.saturating_sub(1);
        if e.refs > 0 {
            return None;
        }
        self.unlink_private_namespace(id);
        let mut e = self.objs.remove(&id)?;
        if let Some(n) = &e.name {
            self.names.remove(n);
        }
        if let Object::WorkerFactory { port, process, .. } = &e.obj {
            // These dependencies are a CompletionPort and a Process, so this
            // recursion has depth one and cannot form an object cycle.
            self.release(*port);
            if let Some(id) = process {
                self.release(*id);
            }
        }
        if let Object::ThreadpoolIo { file, .. } = &e.obj {
            self.release(*file);
        }
        if let Object::ThreadpoolWait {
            armed: Some((_, event)),
            ..
        } = &e.obj
        {
            self.release(*event);
        }
        if let Some(event) = e.file_state.security_provider_event {
            self.release(event);
        }
        if matches!(e.obj, Object::WaitCompletionPacket { .. }) {
            self.forget_wait_packet(id);
        }
        self.retire_scheduler_object(&e.obj);
        self.retire_lpc_object(&mut e.obj);
        Some(e.obj)
    }

    pub(crate) fn mark_runtime_library(&mut self, id: ObjId) {
        let entry = self.objs.get_mut(&id).expect("new file object");
        assert!(matches!(entry.obj, Object::File(_)));
        entry.runtime_library = true;
    }

    pub(crate) fn set_file_mode(&mut self, id: ObjId, options: u32) {
        let entry = self.objs.get_mut(&id).expect("new file object");
        assert!(matches!(
            entry.obj,
            Object::File(_) | Object::SecurityFile(_)
        ));
        entry.file_state.mode = options & 0x3e;
    }

    pub(crate) fn file_mode(&self, handle: u64) -> Option<u32> {
        self.objs
            .get(&self.id(handle)?)
            .map(|entry| entry.file_state.mode)
    }

    pub(crate) fn runtime_library(&self, handle: u64) -> bool {
        Self::key(handle)
            .and_then(|h| self.handles.get(&h))
            .and_then(|h| self.objs.get(&h.obj))
            .is_some_and(|e| e.runtime_library)
    }

    /// Opens a handle to `id`.
    pub fn open(&mut self, id: ObjId, inherit: bool) -> u32 {
        self.open_access(id, inherit, u32::MAX)
            .expect("internal object handle capacity exhausted")
    }

    /// Opens a handle with an explicit grant. Invalid objects, reference
    /// overflow and handle exhaustion leave the table unchanged. O(H) time
    /// and O(1) extra space for H open handles.
    pub fn open_access(&mut self, id: ObjId, inherit: bool, access: u32) -> Option<u32> {
        if self.is_lsa_authentication_event(id) && access != 0x0010_0000 {
            return None;
        }
        let refs = self.objs.get(&id)?.refs.checked_add(1)?;
        let mut h = 4u32;
        for &k in self.handles.keys() {
            if k != h {
                break;
            }
            h = h.checked_add(4)?;
        }
        self.objs.get_mut(&id)?.refs = refs;
        self.handles.insert(
            h,
            HandleEntry {
                obj: id,
                access,
                inherit,
                protect_from_close: false,
            },
        );
        Some(h)
    }

    pub(crate) fn open_lsa_authentication_event(&mut self, inherit: bool) -> Option<u32> {
        const SYNCHRONIZE: u32 = 0x0010_0000;
        if let Some(id) = self.lsa_authentication_event {
            return self.open_access(id, inherit, SYNCHRONIZE);
        }
        let id = self.try_create(Object::Event {
            manual: true,
            signaled: 1,
        })?;
        if let Some(handle) = self.open_access(id, inherit, SYNCHRONIZE) {
            self.retain(id);
            self.lsa_authentication_event = Some(id);
            Some(handle)
        } else {
            self.release(id);
            None
        }
    }

    pub(crate) fn open_memory_notification(
        &mut self,
        condition: MemoryNotification,
        available: u64,
        limit: u64,
        inherit: bool,
        access: u32,
    ) -> Option<u32> {
        let slot = condition as usize;
        if let Some((id, _)) = self.memory_notifications[slot] {
            return self.open_access(id, inherit, access);
        }
        let signaled = condition.is_signaled(available, limit);
        let id = self.try_create(Object::Event {
            manual: true,
            signaled: i32::from(signaled),
        })?;
        let Some(handle) = self.open_access(id, inherit, access) else {
            self.release(id);
            return None;
        };
        self.retain(id);
        self.memory_notifications[slot] = Some((id, signaled));
        Some(handle)
    }

    pub(crate) fn refresh_memory_notifications(&mut self, available: u64, limit: u64) {
        for condition in MemoryNotification::ALL {
            let slot = condition as usize;
            let Some((id, last)) = self.memory_notifications[slot] else {
                continue;
            };
            let current = condition.is_signaled(available, limit);
            if current != last {
                if let Some(Object::Event { signaled, .. }) = self.obj_mut(id) {
                    *signaled = i32::from(current);
                }
                self.memory_notifications[slot] = Some((id, current));
            }
        }
    }

    pub(crate) fn is_lsa_authentication_event(&self, id: ObjId) -> bool {
        self.lsa_authentication_event == Some(id)
    }

    /// Creates an object and opens a handle to it.
    pub fn insert(&mut self, obj: Object) -> u32 {
        let id = self.create(obj);
        self.open(id, false)
    }

    fn key(handle: u64) -> Option<u32> {
        u32::try_from(handle & !3).ok().filter(|&h| h != 0)
    }

    /// The object a handle names.
    pub fn id(&self, handle: u64) -> Option<ObjId> {
        self.handles.get(&Self::key(handle)?).map(|e| e.obj)
    }

    pub(crate) fn handle_for(&self, id: ObjId) -> Option<u64> {
        self.handles
            .iter()
            .find_map(|(&handle, entry)| (entry.obj == id).then_some(handle.into()))
    }

    /// Counts references to a guest-owned object in this process.
    pub(crate) fn object_basic_counts(&self, id: ObjId) -> Option<(u32, u32)> {
        let entry = self.objs.get(&id)?;
        // Handle keys are nonzero u32 multiples of four, so the count fits u32.
        let handles = self
            .handles
            .values()
            .filter(|handle| handle.obj == id)
            .count() as u32;
        Some((handles, entry.refs))
    }

    /// The access mask granted to this particular handle.
    pub fn access(&self, handle: u64) -> Option<u32> {
        self.handles.get(&Self::key(handle)?).map(|e| e.access)
    }

    /// The object behind a handle.
    pub fn get(&self, handle: u64) -> Option<&Object> {
        let id = self.id(handle)?;
        self.objs.get(&id).map(|e| &e.obj)
    }

    /// Mutable access to the object behind a handle.
    pub fn get_mut(&mut self, handle: u64) -> Option<&mut Object> {
        let id = self.id(handle)?;
        self.objs.get_mut(&id).map(|e| &mut e.obj)
    }

    /// An object by id.
    pub fn obj(&self, id: ObjId) -> Option<&Object> {
        self.objs.get(&id).map(|e| &e.obj)
    }

    /// Mutable access to an object by id.
    pub fn obj_mut(&mut self, id: ObjId) -> Option<&mut Object> {
        self.objs.get_mut(&id).map(|e| &mut e.obj)
    }

    /// Closes a handle. `Err(())` for an invalid or protected handle.
    /// Returns the object if this was its last reference.
    pub fn close(&mut self, handle: u64) -> Result<Option<Object>, ()> {
        let key = Self::key(handle).ok_or(())?;
        let e = *self.handles.get(&key).ok_or(())?;
        if e.protect_from_close || self.attached_user_handle(handle) {
            return Err(());
        }
        self.handles.remove(&key);
        if !self.handles.values().any(|handle| handle.obj == e.obj) {
            self.retire_registry_key(e.obj);
            self.retire_lpc_handle(e.obj);
            match self.obj(e.obj) {
                // An independent object wait can still pin the packet.
                Some(Object::WaitCompletionPacket { .. }) => self.forget_wait_packet(e.obj),
                // Closing the final port handle discards existing completions,
                // but pending associations can deliver to the retained port.
                Some(Object::CompletionPort { .. }) => self.discard_completion_queue(e.obj),
                _ => {}
            }
        }
        Ok(self.release(e.obj))
    }

    /// Duplicates a handle within the process.
    pub fn duplicate(&mut self, handle: u64, inherit: bool) -> Option<u32> {
        let id = self.id(handle)?;
        self.open_access(id, inherit, self.access(handle)?)
    }

    /// `HANDLE_FLAG_INHERIT` and `HANDLE_FLAG_PROTECT_FROM_CLOSE` of a
    /// handle.
    pub fn flags(&self, handle: u64) -> Option<u32> {
        let e = self.handles.get(&Self::key(handle)?)?;
        Some(u32::from(e.inherit) | u32::from(e.protect_from_close) << 1)
    }

    /// Changes a handle's flags under `mask`.
    pub fn set_flags(&mut self, handle: u64, mask: u32, flags: u32) -> bool {
        let Some(key) = Self::key(handle) else {
            return false;
        };
        let Some(e) = self.handles.get_mut(&key) else {
            return false;
        };
        if mask & 1 != 0 {
            e.inherit = flags & 1 != 0;
        }
        if mask & 2 != 0 {
            e.protect_from_close = flags & 2 != 0;
        }
        true
    }

    /// Number of open handles (`GetProcessHandleCount`).
    pub fn handle_count(&self) -> usize {
        self.handles.len()
    }

    pub(crate) fn has_inheritable_handles(&self) -> bool {
        self.handles.values().any(|entry| entry.inherit)
    }

    /// Copies the admitted handle table into a new process. Handles retain
    /// their values and grants. Duplicates retain the same guest endpoint.
    pub(crate) fn inherit_pipe_and_console_handles(&self) -> Option<Self> {
        let mut child = Self::default();
        let mut copied = HashMap::<ObjId, ObjId>::new();
        for (&number, entry) in self.handles.iter().filter(|(_, entry)| entry.inherit) {
            let id = if let Some(&id) = copied.get(&entry.obj) {
                id
            } else {
                let object = match self.obj(entry.obj)? {
                    Object::Pipe {
                        end: Some(end),
                        write,
                    } => Object::Pipe {
                        end: Some(end.clone()),
                        write: *write,
                    },
                    Object::Console(stream) => Object::Console(*stream),
                    _ => return None,
                };
                let id = child.try_create(object)?;
                copied.insert(entry.obj, id);
                id
            };
            child.retain(id);
            child
                .handles
                .insert(number, HandleEntry { obj: id, ..*entry });
        }
        Some(child)
    }

    /// Every live object, including internally pinned objects with no handle.
    pub fn iter(&self) -> impl Iterator<Item = (ObjId, &Object)> {
        self.objs.iter().map(|(&k, e)| (k, &e.obj))
    }

    /// Process termination destroys the entire local table, including protected
    /// handles and internally referenced objects. Returned objects let the
    /// caller report final file cleanup failures rather than hiding them.
    pub fn drain(&mut self) -> impl Iterator<Item = Object> + '_ {
        self.handles.clear();
        self.names.clear();
        self.packets = Default::default();
        self.wnf_event = None;
        self.etw_event = None;
        self.lsa_authentication_event = None;
        self.memory_notifications = [None; 2];
        self.primary_token = None;
        self.primary_token_adjusted = None;
        self.token_modified_id = 0;
        self.desktop = None;
        self.window_station = None;
        self.wnf_subscriptions.records.clear();
        self.scheduler_bindings.clear();
        self.registry_notifications = Default::default();
        // Queue all views eagerly: dropping a partially consumed Drain also
        // removes its remaining objects, without running iterator map closures.
        for entry in self.objs.values_mut() {
            if let Object::LpcPort(port) = &mut entry.obj {
                port.retire_cache_peer();
                if let Some(view) = port.take_view() {
                    self.retired_lpc_views.push(view);
                }
            }
            if let Object::SchedulerSharedData { data, .. } = &entry.obj
                && let Some(view) = &data.view
            {
                self.retired_scheduler_views.push(view.clone());
            }
        }
        self.objs.drain().map(|(_, entry)| entry.obj)
    }

    /// Every object id with its object (for the scheduler's timers).
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (ObjId, &mut Object)> {
        self.objs.iter_mut().map(|(&k, e)| (k, &mut e.obj))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_are_lowest_free_multiples_of_four_and_ignore_tag_bits() {
        let mut o = Objects::default();
        let a = o.insert(Object::Null);
        let b = o.insert(Object::Null);
        assert_eq!((a, b), (4, 8));
        assert!(o.get(u64::from(a) | 3).is_some(), "tag bits ignored");
        o.close(u64::from(a)).unwrap();
        assert_eq!(o.insert(Object::Null), 4, "lowest free value reused");
        assert!(o.close(0x1000).is_err());
        assert!(o.get(0).is_none());
    }

    #[test]
    fn objects_live_until_their_last_handle_closes() {
        let mut o = Objects::default();
        let h = o.insert(Object::Event {
            manual: true,
            signaled: 0,
        });
        let d = o.duplicate(u64::from(h), false).unwrap();
        assert!(o.close(u64::from(h)).unwrap().is_none());
        assert!(matches!(o.get(u64::from(d)), Some(Object::Event { .. })));
        assert!(o.close(u64::from(d)).unwrap().is_some());
    }

    #[test]
    fn names_are_exact_case_and_global_namespace_is_distinct() {
        let mut o = Objects::default();
        let (a, existed) = o.create_named("Local\\MyEvent", Object::Null);
        assert!(!existed);
        let (b, existed) = o.create_named("MyEvent", Object::Null);
        assert!(existed);
        assert_eq!(a, b);
        assert_eq!(o.by_name("myevent"), None);
        let (global, existed) = o.create_named("Global\\MyEvent", Object::Null);
        assert!(!existed);
        assert_ne!(global, a);
        assert_eq!(o.by_name("Global\\MyEvent"), Some(global));
        let h = o.open(a, false);
        o.close(u64::from(h)).unwrap();
        assert_eq!(o.by_name("MyEvent"), None, "the name goes with the object");
        assert_eq!(o.by_name("Global\\MyEvent"), Some(global));
    }

    #[test]
    fn explicit_handle_grants_are_preserved_without_escalation() {
        let mut o = Objects::default();
        assert_eq!(o.open_access(42, false, 0), None);
        let id = o.create(Object::Null);
        let a = o.open_access(id, false, 0x0010_0000).unwrap();
        let b = o.duplicate(u64::from(a), true).unwrap();
        assert_eq!(o.access(u64::from(a) | 3), Some(0x0010_0000));
        assert_eq!(o.access(u64::from(b)), Some(0x0010_0000));
        assert_eq!(o.flags(u64::from(b)), Some(1));
        let c = o.open_access(id, false, 2).unwrap();
        assert_eq!(o.access(u64::from(c)), Some(2));
        assert_eq!(o.access(u64::from(a)), Some(0x0010_0000));
        o.objs.get_mut(&id).unwrap().refs = u32::MAX;
        let before = o.handle_count();
        assert_eq!(o.open_access(id, false, 0), None);
        assert_eq!(o.handle_count(), before);
    }

    #[test]
    fn wait_pins_validate_all_objects_and_multiplicities_before_commit() {
        let mut o = Objects::default();
        let a = o.create(Object::Null);
        let b = o.create(Object::Null);
        o.retain_many(&[a, b, a]).unwrap();
        assert_eq!(o.objs[&a].refs, 2);
        assert_eq!(o.objs[&b].refs, 1);
        assert!(o.retain_many(&[a, 99]).is_err());
        assert_eq!(o.objs[&a].refs, 2);
        o.objs.get_mut(&b).unwrap().refs = u32::MAX;
        assert!(o.retain_many(&[a, b]).is_err());
        assert_eq!(o.objs[&a].refs, 2);
        o.next = u32::MAX;
        assert_eq!(o.try_create(Object::Null), None);
        assert_eq!(o.try_create_named("capacity", Object::Null), None);
        assert_eq!(o.by_name("capacity"), None);
    }

    #[test]
    fn protected_handles_cannot_be_closed() {
        let mut o = Objects::default();
        let h = o.insert(Object::Null);
        assert!(o.set_flags(u64::from(h), 2, 2));
        assert!(o.close(u64::from(h)).is_err());
        assert_eq!(o.flags(u64::from(h)), Some(2));
    }

    #[test]
    fn worker_factory_dependency_pins_are_transactional_on_capacity_and_type_failure() {
        let mut o = Objects::default();
        let port = o.create(Object::CompletionPort {
            queue: Default::default(),
            concurrency: 4,
        });
        let process = o.create(Object::Process {
            pid: 1,
            exit_code: None,
        });
        let factory = |port, process| Object::WorkerFactory {
            port,
            process: Some(process),
            pid: 1,
            start: 0,
            parameter: 0,
            maximum: 0,
            soft_maximum: None,
            flags_request: None,
            idle_timeout: None,
            binding_count: 0,
            reserve: 65536,
            commit: 4096,
        };
        let next = o.next;
        o.objs.get_mut(&process).unwrap().refs = u32::MAX;
        assert_eq!(o.try_create(factory(port, process)), None);
        assert_eq!(o.objs[&port].refs, 0);
        assert_eq!(o.objs[&process].refs, u32::MAX);
        assert_eq!(o.next, next);
        o.objs.get_mut(&process).unwrap().refs = 0;
        assert_eq!(o.try_create(factory(process, port)), None);
        assert_eq!(o.objs[&port].refs, 0);
        assert_eq!(o.objs[&process].refs, 0);
        o.next = u32::MAX;
        assert_eq!(o.try_create(factory(port, process)), None);
        assert_eq!(o.objs[&port].refs, 0);
        assert_eq!(o.objs[&process].refs, 0);
        o.next = next;
        let id = o.try_create(factory(port, process)).unwrap();
        assert_eq!(o.objs[&port].refs, 1);
        assert_eq!(o.objs[&process].refs, 1);
        assert!(matches!(o.release(id), Some(Object::WorkerFactory { .. })));
        assert_eq!(o.iter().count(), 0);
    }

    #[test]
    fn process_table_drain_removes_protected_handles_names_and_internal_refs() {
        let mut o = Objects::default();
        let (id, _) = o.create_named("drain", Object::Null);
        let handle = o.open(id, false);
        o.retain(id);
        o.set_flags(u64::from(handle), 2, 2);
        assert_eq!(o.drain().count(), 1);
        assert_eq!(o.handle_count(), 0);
        assert!(o.by_name("drain").is_none());
        assert!(o.obj(id).is_none());
    }
}
