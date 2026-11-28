//! Access checks for immutable classic ACLs on guest-owned named sections.
use super::{Descriptor, Mapping, Subject, aces, evaluate, sid};
use crate::user::windows::nt::status::STATUS_SUCCESS;

pub(crate) const RIGHTS: u32 = 0x001F_001F;
pub(crate) const ALL_ACCESS: u32 = 0x000F_001F;
pub(crate) const MAXIMUM_ALLOWED: u32 = 0x0200_0000;
const GENERIC_MAPPING: Mapping = Mapping([0x0002_0005, 0x0002_0002, 0x0002_0008, ALL_ACCESS]);

pub(crate) fn map_open_access(access: u32) -> u32 {
    GENERIC_MAPPING.apply(access) & (RIGHTS | MAXIMUM_ALLOWED)
}

#[derive(Debug)]
pub(crate) enum AccessError {
    Status(u32),
    Unavailable(&'static str),
}

pub(crate) struct Access {
    owner: Vec<u8>,
    dacl: Vec<u8>,
}

impl std::fmt::Debug for Access {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SectionAccess").finish_non_exhaustive()
    }
}

impl Access {
    pub(crate) fn new(owner: Vec<u8>, dacl: Vec<u8>) -> Option<Self> {
        if sid(&owner)?.len() != owner.len() {
            return None;
        }
        aces(&dacl)?;
        Some(Self { owner, dacl })
    }

    pub(crate) fn grant(&self, subject: &Subject, desired: u32) -> Result<u32, AccessError> {
        if desired == 0 {
            return Ok(0);
        }
        let evaluation = evaluate(
            subject,
            Descriptor {
                owner: &self.owner,
                dacl: Some(&self.dacl),
            },
            GENERIC_MAPPING,
            desired,
        )
        .map_err(AccessError::Unavailable)?;
        if evaluation.status == STATUS_SUCCESS {
            Ok(evaluation.granted & RIGHTS)
        } else {
            Err(AccessError::Status(evaluation.status))
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::token::pointer_records::{Class, Records};
    use super::super::{Group, Subject};

    const WORLD: [u8; 12] = [1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];
    const OWNER: [u8; 12] = [1, 1, 0, 0, 0, 0, 0, 5, 18, 0, 0, 0];

    pub(crate) fn subject() -> Subject {
        let mut token_pointer_records = Records::default();
        token_pointer_records.insert(Class::Owner, Box::new(OWNER));
        Subject {
            statistics: None,
            user_attributes: 0,
            token_pointer_records,
            empty_claims: Default::default(),
            user: OWNER.to_vec(),
            groups: vec![Group {
                sid: WORLD.to_vec(),
                attributes: 4,
            }],
            restricted: Vec::new(),
            app_container: false,
            privileges: Vec::new(),
            attributes: None,
        }
    }

    pub(crate) fn dacl(mask: u32) -> [u8; 28] {
        let mut acl = [0; 28];
        acl[..12].copy_from_slice(&[2, 0, 28, 0, 1, 0, 0, 0, 0, 0, 20, 0]);
        acl[12..16].copy_from_slice(&mask.to_le_bytes());
        acl[16..].copy_from_slice(&WORLD);
        acl
    }
}
