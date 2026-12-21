//! Read-only launch-time selection of named notifications.

use super::{
    Attributes, CapturedEntry, Handle, LSA_AUTHENTICATION_EVENT, MemoryNotification, Owned,
    Unicode, null_mut,
};
use std::ffi::c_void;

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtOpenEvent(out: *mut Handle, access: u32, attributes: *mut Attributes) -> i32;
    fn NtQueryEvent(
        handle: Handle,
        class: u32,
        buffer: *mut c_void,
        length: u32,
        returned: *mut u32,
    ) -> i32;
}

pub(in super::super) fn capture_lsa_authentication() -> bool {
    query(LSA_AUTHENTICATION_EVENT, null_mut(), 0x40) == Some([0, 1])
}

pub(super) fn capture_memory_notifications(directory: &Owned) -> Vec<CapturedEntry> {
    MemoryNotification::ALL
        .into_iter()
        .filter_map(|condition| {
            let leaf = condition.leaf();
            // The installed type is manual-reset. The guest calculates its own signal state.
            matches!(query(leaf, directory.0, 0), Some([0, 0 | 1])).then(|| CapturedEntry {
                name: leaf.encode_utf16().collect(),
                kind: "Event".encode_utf16().collect(),
                target: None,
                link_access: None,
                section: None,
            })
        })
        .collect()
}

fn query(text: &str, root: Handle, flags: u32) -> Option<[i32; 2]> {
    let mut text: Vec<u16> = text.encode_utf16().collect();
    let length = (text.len() * 2) as u16;
    let mut name = Unicode {
        length,
        maximum: length,
        buffer: text.as_mut_ptr(),
    };
    let mut attributes = Attributes {
        length: std::mem::size_of::<Attributes>() as u32,
        root,
        name: &mut name,
        flags,
        security: null_mut(),
        qos: null_mut(),
    };
    let mut event = Owned(null_mut());
    // SAFETY: fixed counted name and live native attributes, with a sole output handle.
    let status = unsafe { NtOpenEvent(&mut event.0, 0x0010_0001, &mut attributes) };
    if status != 0 || event.0.is_null() {
        return None;
    }
    let mut information = [-1i32; 2];
    let mut returned = 0;
    // SAFETY: class 0 writes the event type and signal state as two LONGs.
    let status = unsafe {
        NtQueryEvent(
            event.0,
            0,
            information.as_mut_ptr().cast(),
            8,
            &mut returned,
        )
    };
    (status == 0 && returned == 8).then_some(information)
}
