//! Self-relative descriptors captured for the fixed RPC Control directory.

pub(crate) const LABEL_SECURITY_INFORMATION: u32 = 0x10;
pub(crate) const CAPTURED_SECURITY_INFORMATION: u32 = 0x07 | LABEL_SECURITY_INFORMATION;
pub(crate) const SE_SELF_RELATIVE: u16 = 0x8000;
pub(crate) const READ_CONTROL: u32 = 0x0002_0000;
pub(crate) const SACL_SECURITY_INFORMATION: u32 = 0x08;
pub(crate) const ACCESS_SYSTEM_SECURITY: u32 = 0x0100_0000;
const UNPROTECTED_DACL_SECURITY_INFORMATION: u32 = 0x2000_0000;

#[derive(Debug)]
pub(crate) struct RpcSecurity {
    pub(crate) descriptors: [Option<Box<[u8]>>; 16],
}

impl RpcSecurity {
    pub(super) fn gameos_analysis() -> Self {
        const LOCAL_SYSTEM: [u8; 12] = [1, 1, 0, 0, 0, 0, 0, 5, 18, 0, 0, 0];
        const WORLD: [u8; 12] = [1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];
        const ACL_BYTES: u8 = 28;
        const ACE_BYTES: u8 = 20;
        // This is the guest directory policy: world-readable, with no
        // inheritable ACEs or host ownership information.
        let mut dacl = vec![2, 0, ACL_BYTES, 0, 1, 0, 0, 0, 0, 0, ACE_BYTES, 0];
        dacl.extend_from_slice(&(READ_CONTROL | 3).to_le_bytes());
        dacl.extend_from_slice(&WORLD);
        let descriptors = std::array::from_fn(|index| {
            let mut bytes = vec![0; 20];
            bytes[0] = 1;
            let control = SE_SELF_RELATIVE | if index & 4 != 0 { 4 } else { 0 };
            bytes[2..4].copy_from_slice(&control.to_le_bytes());
            for (bit, offset, component) in [
                (1, 4, LOCAL_SYSTEM.as_slice()),
                (2, 8, LOCAL_SYSTEM.as_slice()),
                (4, 16, dacl.as_slice()),
            ] {
                if index & bit != 0 {
                    let position = bytes.len() as u32;
                    bytes[offset..offset + 4].copy_from_slice(&position.to_le_bytes());
                    bytes.extend_from_slice(component);
                }
            }
            Some(bytes.into_boxed_slice())
        });
        Self { descriptors }
    }

    pub(crate) fn descriptor(&self, mask: u32) -> Option<&[u8]> {
        let mask = match mask {
            UNPROTECTED_DACL_SECURITY_INFORMATION => 0,
            mask if mask & !CAPTURED_SECURITY_INFORMATION == 0 => mask,
            _ => return None,
        };
        let index = (mask & 7) | ((mask & LABEL_SECURITY_INFORMATION) >> 1);
        self.descriptors[index as usize].as_deref()
    }
}
