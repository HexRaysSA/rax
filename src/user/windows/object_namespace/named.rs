//! Names for private guest synchronization objects in selected directories.
use super::*;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[repr(usize)]
pub(crate) enum MemoryNotification {
    Low,
    High,
}

impl MemoryNotification {
    pub(crate) const ALL: [Self; 2] = [Self::Low, Self::High];

    pub(crate) fn leaf(self) -> &'static str {
        match self {
            Self::Low => "LowMemoryCondition",
            Self::High => "HighMemoryCondition",
        }
    }

    pub(crate) fn is_signaled(self, available: u64, limit: u64) -> bool {
        // The closed process reserves no paging capacity outside its backing
        // budget. Keep a gap in which neither notification is asserted.
        match self {
            Self::Low => available <= limit / 10,
            Self::High => available >= limit.div_ceil(5),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Name {
    directory: Arc<Directory>,
    leaf: Vec<u16>,
    insensitive: bool,
}

impl Name {
    pub(crate) fn memory_notification(&self) -> Option<MemoryNotification> {
        if !is(&self.directory.path, KERNEL_OBJECTS_PATH) {
            return None;
        }
        MemoryNotification::ALL
            .into_iter()
            .find(|condition| is(&self.leaf, condition.leaf()))
    }

    pub(crate) fn is_global(&self) -> bool {
        self.directory
            .path
            .iter()
            .copied()
            .eq(r"\BaseNamedObjects".encode_utf16())
    }

    pub(crate) fn is_private(&self) -> bool {
        self.directory.private.is_some()
    }

    pub(crate) fn matches(&self, stored: &Self) -> bool {
        Arc::ptr_eq(&self.directory, &stored.directory)
            && self.leaf.len() == stored.leaf.len()
            && self.leaf.iter().zip(&stored.leaf).all(|(&a, &b)| {
                if self.insensitive {
                    self.directory.upcase[usize::from(a)] == self.directory.upcase[usize::from(b)]
                } else {
                    a == b
                }
            })
    }
}

impl Namespace {
    pub(crate) fn is_selected(&self) -> bool {
        self.root.is_some()
    }

    /// Recognize the one recorded readiness event without selecting its directory.
    pub(crate) fn lsa_authentication_name(
        &self,
        name: &[u16],
        flags: u32,
    ) -> Option<Result<(), u32>> {
        if !self.lsa_authentication_initialized || name.len() != LSA_AUTHENTICATION_EVENT.len() {
            return None;
        }
        let upcase = &self.root.as_ref()?.upcase;
        if !name
            .iter()
            .copied()
            .zip(LSA_AUTHENTICATION_EVENT.encode_utf16())
            .all(|(actual, expected)| upcase[usize::from(actual)] == upcase[usize::from(expected)])
        {
            return None;
        }
        if flags & 0x40 != 0 || is(name, LSA_AUTHENTICATION_EVENT) {
            return Some(Ok(()));
        }
        let directory = r"\Security";
        Some(Err(if is(&name[..directory.len()], directory) {
            STATUS_OBJECT_NAME_NOT_FOUND
        } else {
            STATUS_OBJECT_PATH_NOT_FOUND
        }))
    }

    #[cfg(windows)]
    pub(crate) fn capture_lsa_authentication_event(&mut self) {
        self.lsa_authentication_initialized = installed::event::capture_lsa_authentication();
    }

    /// Resolve the parent through captured directory/link identities. At run
    /// time the leaf belongs to the guest's independent object table, including
    /// the two conditions selected at launch.
    pub(crate) fn named(
        &self,
        root: Option<Arc<Directory>>,
        name: &[u16],
        flags: u32,
    ) -> Result<Name, LookupError> {
        self.resolve_name(root, name, flags, false)
    }

    pub(crate) fn named_event(
        &self,
        root: Option<Arc<Directory>>,
        name: &[u16],
        flags: u32,
    ) -> Result<Name, LookupError> {
        self.resolve_name(root, name, flags, true)
    }

    fn resolve_name(
        &self,
        root: Option<Arc<Directory>>,
        name: &[u16],
        flags: u32,
        admit_memory_notification: bool,
    ) -> Result<Name, LookupError> {
        if name.len() > MAX_UNITS {
            return Err(LookupError::Status(STATUS_OBJECT_NAME_INVALID));
        }
        if root.is_some() && name.first() == Some(&92) {
            return Err(LookupError::Status(STATUS_OBJECT_PATH_SYNTAX_BAD));
        }
        let separator = name.iter().rposition(|&unit| unit == 92);
        let (directory, leaf) = match separator {
            Some(index) => {
                let parent = if index == 0 {
                    &name[..1]
                } else {
                    &name[..index]
                };
                let directory = self
                    .lookup(root, parent, flags)
                    .map_err(|error| match error {
                        LookupError::Status(STATUS_OBJECT_NAME_NOT_FOUND) => {
                            LookupError::Status(STATUS_OBJECT_PATH_NOT_FOUND)
                        }
                        error => error,
                    })?;
                (directory, &name[index + 1..])
            }
            None => (
                root.ok_or(LookupError::Status(STATUS_OBJECT_PATH_SYNTAX_BAD))?,
                name,
            ),
        };
        if leaf.is_empty() {
            return Err(LookupError::Status(STATUS_OBJECT_NAME_INVALID));
        }
        let insensitive = directory.force_case_insensitive || flags & 0x40 != 0;
        if admit_memory_notification && is(&directory.path, KERNEL_OBJECTS_PATH) {
            let entry = directory
                .entries
                .get(&fold(&directory.upcase, leaf))
                .filter(|entry| is(&entry.captured.kind, "Event"))
                .filter(|entry| {
                    MemoryNotification::ALL
                        .into_iter()
                        .any(|condition| is(&entry.captured.name, condition.leaf()))
                })
                .ok_or(LookupError::Unselected)?;
            let canonical = entry.captured.name.clone();
            if !insensitive && canonical != leaf {
                return Err(LookupError::Status(STATUS_OBJECT_NAME_NOT_FOUND));
            }
            return Ok(Name {
                directory,
                leaf: canonical,
                insensitive,
            });
        }
        // Fixed selection admits only public and primary-token session roots.
        // Other captured directories retain their own immutable contracts.
        if directory.private.is_none()
            && !directory
                .path
                .ends_with(&"\\BaseNamedObjects".encode_utf16().collect::<Vec<_>>())
        {
            return Err(LookupError::Unselected);
        }
        if let Some(entry) = directory
            .entries
            .get(&fold(&directory.upcase, leaf))
            .filter(|entry| insensitive || entry.captured.name == leaf)
        {
            if is(&entry.captured.kind, "Directory") {
                return Err(LookupError::Status(STATUS_OBJECT_TYPE_MISMATCH));
            }
            if is(&entry.captured.kind, "SymbolicLink") {
                self.lookup(Some(directory.clone()), leaf, flags)?;
                return Err(LookupError::Status(STATUS_OBJECT_TYPE_MISMATCH));
            }
        }
        Ok(Name {
            directory,
            leaf: leaf.to_vec(),
            insensitive,
        })
    }

    /// Win32 callers use the selected session root. The installed NT links own
    /// Local/Global routing; embedded profiles keep Objects' legacy name keys.
    pub(crate) fn named_win32(&self, session: u32, name: &[u16]) -> Result<Name, LookupError> {
        let base = if session == 0 {
            "\\BaseNamedObjects".to_owned()
        } else {
            format!("\\Sessions\\{session}\\BaseNamedObjects")
        };
        let root = self.lookup(None, &base.encode_utf16().collect::<Vec<_>>(), 0x40)?;
        self.named(Some(root), name, 0)
    }
}

#[cfg(test)]
#[path = "named_tests.rs"]
mod tests;
