//! Captured boundary identities and admission for guest private namespaces.
use crate::user::windows::security::{Subject, sid};

pub(crate) const HEADER_BYTES: usize = 16;
pub(crate) const MAX_BYTES: usize = 0x7fff;
const ADD_APPCONTAINER_SID: u32 = 1;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum CaptureError {
    Invalid,
    Unmodeled,
}

#[derive(PartialEq, Eq, Hash)]
pub(crate) struct Boundary {
    name: Vec<u16>,
    members: Vec<Vec<u8>>,
    minimum_integrity: Option<u32>,
}

impl std::fmt::Debug for Boundary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrivateNamespaceBoundary")
            .field("name_units", &self.name.len())
            .field("member_count", &self.members.len())
            .field("minimum_integrity", &self.minimum_integrity)
            .finish()
    }
}

fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes.try_into().expect("checked boundary word"))
}

pub(crate) fn extent(header: &[u8; HEADER_BYTES]) -> Result<usize, CaptureError> {
    let size = word(&header[8..12]) as usize;
    if word(&header[..4]) != 1 || !(HEADER_BYTES..=MAX_BYTES).contains(&size) {
        return Err(CaptureError::Invalid);
    }
    // Admission separately rejects AppContainer subjects. This option does
    // not add a SID for an ordinary subject.
    if word(&header[12..]) & !ADD_APPCONTAINER_SID != 0 {
        return Err(CaptureError::Unmodeled);
    }
    Ok(size)
}

impl Boundary {
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, CaptureError> {
        let invalid = CaptureError::Invalid;
        let header = bytes
            .first_chunk::<HEADER_BYTES>()
            .ok_or(CaptureError::Invalid)?;
        if extent(header)? != bytes.len() {
            return Err(invalid);
        }
        let count = word(&header[4..8]) as usize;
        if count > (bytes.len() - HEADER_BYTES) / 8 {
            return Err(invalid);
        }
        let mut offset = HEADER_BYTES;
        let mut name = None;
        let mut members = Vec::new();
        let mut minimum_integrity = None;
        for _ in 0..count {
            let entry = bytes.get(offset..offset + 8).ok_or(CaptureError::Invalid)?;
            let size = word(&entry[4..8]) as usize;
            if size < 8 || size > bytes.len() - offset {
                return Err(invalid);
            }
            let value = &bytes[offset + 8..offset + size];
            match word(&entry[..4]) {
                1 if name.is_none() && !value.is_empty() && value.len() % 2 == 0 => {
                    name = Some(
                        value
                            .chunks_exact(2)
                            .map(|unit| u16::from_le_bytes([unit[0], unit[1]]))
                            .collect(),
                    );
                }
                2 => {
                    let member = inline_sid(value).ok_or(CaptureError::Invalid)?;
                    members.push(member.to_vec());
                }
                3 if minimum_integrity.is_none() => {
                    let label = inline_sid(value).ok_or(CaptureError::Invalid)?;
                    minimum_integrity = Some(integrity_level(label).ok_or(CaptureError::Invalid)?);
                }
                _ => return Err(invalid),
            }
            offset = (offset + size + 7) & !7;
        }
        if offset != bytes.len() {
            return Err(invalid);
        }
        members.sort_unstable();
        if members.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(invalid);
        }
        Ok(Self {
            name: name.unwrap_or_default(),
            members,
            minimum_integrity,
        })
    }

    pub(crate) fn admits(&self, subject: &Subject) -> Option<bool> {
        if subject.app_container || !subject.restricted.is_empty() {
            return None;
        }
        if self
            .members
            .iter()
            .any(|member| !subject.matches(member, false))
        {
            return Some(false);
        }
        let Some(required) = self.minimum_integrity else {
            return Some(true);
        };
        let mut labels = subject
            .groups
            .iter()
            .filter(|group| group.attributes & 0x20 != 0);
        let actual = integrity_level(&labels.next()?.sid)?;
        if labels.next().is_some() {
            return None;
        }
        Some(actual >= required)
    }
}

fn inline_sid(value: &[u8]) -> Option<&[u8]> {
    let identifier = sid(value)?;
    let size = identifier.len();
    (value.len() == size || value.len() == (size + 7) & !7).then_some(identifier)
}

fn integrity_level(label: &[u8]) -> Option<u32> {
    let (signature, rid) = label.split_at_checked(8)?;
    (signature == [1, 1, 0, 0, 0, 0, 0, 16] && rid.len() == 4).then(|| word(rid))
}

#[derive(Debug)]
pub(crate) struct Registration {
    pub(crate) boundary: std::sync::Arc<Boundary>,
    pub(super) security: Option<crate::user::windows::security::ClassicDacl>,
}
