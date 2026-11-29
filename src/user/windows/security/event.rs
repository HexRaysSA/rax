//! Immutable security for guest events.
use super::token::pointer_records::Class;
use super::{AccessError, Descriptor, Mapping, Subject, evaluate};

pub(crate) const DESCRIPTOR_HEADER_SIZE: usize = 20;
pub(crate) const DACL_PRESENT: u16 = 0x0004;
pub(crate) const DACL_DEFAULTED: u16 = 0x0008;
pub(crate) const DACL_AUTO_INHERIT_REQ: u16 = 0x0100;
pub(crate) const DACL_AUTO_INHERITED: u16 = 0x0400;
pub(crate) const DACL_PROTECTED: u16 = 0x1000;
pub(crate) const SELF_RELATIVE: u16 = 0x8000;

pub(crate) const EVENT_ALL_ACCESS: u32 = 0x001f_0003;
pub(crate) const EVENT_ACCESS_MAPPING: Mapping =
    Mapping([0x0002_0001, 0x0002_0002, 0x0012_0000, EVENT_ALL_ACCESS]);

pub(crate) struct EventSecurity {
    owner: Box<[u8]>,
    group: Box<[u8]>,
    /// An explicit NULL DACL is present with a zero pointer. An empty
    /// ACL instead has its own header and a nonzero pointer.
    dacl: Option<Box<[u8]>>,
    protected: bool,
}

impl std::fmt::Debug for EventSecurity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EventSecurity").finish_non_exhaustive()
    }
}

impl EventSecurity {
    pub(crate) fn from_default(subject: &Subject) -> Option<Self> {
        let acl = subject.token_pointer_records.get(Class::DefaultDacl)?;
        Self::capture(subject, (!acl.is_empty()).then_some(acl), false)
    }

    pub(crate) fn capture(subject: &Subject, acl: Option<&[u8]>, protected: bool) -> Option<Self> {
        if subject.app_container || !subject.restricted.is_empty() {
            return None;
        }
        let dacl = match acl {
            Some(acl) => Some(assign_acl(acl)?),
            None => None,
        };
        let default_sid = |class| {
            let bytes = subject.token_pointer_records.get(class)?;
            (super::sid(bytes)?.len() == bytes.len()).then(|| Box::from(bytes))
        };
        Some(Self {
            owner: default_sid(Class::Owner)?,
            group: default_sid(Class::PrimaryGroup)?,
            dacl,
            protected,
        })
    }

    pub(crate) fn descriptor(&self, mask: u32) -> Option<Vec<u8>> {
        // LABEL is accepted. This event profile has no explicit label or SACL.
        if mask & !0x17 != 0 {
            return None;
        }
        let mut descriptor = vec![0; DESCRIPTOR_HEADER_SIZE];
        let mut control = SELF_RELATIVE;
        if mask & 4 != 0 {
            control |= DACL_PRESENT;
            if self.protected {
                control |= DACL_PROTECTED;
            }
        }
        descriptor[0] = 1;
        descriptor[2..4].copy_from_slice(&control.to_le_bytes());

        let fields = [
            (1, 4, Some(&*self.owner)),
            (2, 8, Some(&*self.group)),
            (4, 16, self.dacl.as_deref()),
        ];
        for (bit, field, bytes) in fields {
            if mask & bit != 0
                && let Some(bytes) = bytes
            {
                let offset = descriptor.len() as u32;
                descriptor[field..field + 4].copy_from_slice(&offset.to_le_bytes());
                descriptor.extend_from_slice(bytes);
            }
        }
        Some(descriptor)
    }

    pub(crate) fn open_grant(&self, subject: &Subject, access: u32) -> Result<u32, AccessError> {
        let result = evaluate(
            subject,
            Descriptor {
                owner: &self.owner,
                dacl: self.dacl.as_deref(),
            },
            EVENT_ACCESS_MAPPING,
            EVENT_ACCESS_MAPPING.apply(access),
        )
        .map_err(AccessError::Unavailable)?;
        if result.status == 0 {
            Ok(result.granted & EVENT_ALL_ACCESS)
        } else {
            Err(AccessError::Status(result.status))
        }
    }
}

fn assign_acl(source: &[u8]) -> Option<Box<[u8]>> {
    let entries = super::aces(source)?;
    let span = 8 + entries.iter().map(|ace| ace.bytes.len()).sum::<usize>();
    let mut assigned = Vec::with_capacity(span);
    assigned.extend_from_slice(&source[..8]);
    assigned[2..4].copy_from_slice(&(span as u16).to_le_bytes());
    for ace in entries {
        let start = assigned.len();
        assigned.extend_from_slice(ace.bytes);
        if !ace.inherit_only {
            let mask = EVENT_ACCESS_MAPPING.apply(ace.mask) & EVENT_ALL_ACCESS;
            assigned[start + 4..start + 8].copy_from_slice(&mask.to_le_bytes());
        }
    }
    Some(assigned.into_boxed_slice())
}
