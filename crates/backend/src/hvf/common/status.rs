//! Return codes and memory flags with the same values in the Intel and Arm64 SDKs.

#![allow(non_camel_case_types)]

/// Return type for Hypervisor.framework functions
pub type hv_return_t = i32;

/// Guest physical address
pub type hv_gpaddr_t = u64;

/// Memory flags for mapping
pub type hv_memory_flags_t = u64;

// HV return codes
pub const HV_SUCCESS: hv_return_t = 0;
pub const HV_ERROR: hv_return_t = -85377023; // 0xfae94001
pub const HV_BUSY: hv_return_t = -85377022;
pub const HV_BAD_ARGUMENT: hv_return_t = -85377021;
pub const HV_NO_RESOURCES: hv_return_t = 0xfae9_4005u32 as i32;
pub const HV_NO_DEVICE: hv_return_t = 0xfae9_4006u32 as i32;
pub const HV_DENIED: hv_return_t = 0xfae9_4007u32 as i32;
pub const HV_UNSUPPORTED: hv_return_t = 0xfae9_400fu32 as i32;

// Memory mapping flags
pub const HV_MEMORY_READ: hv_memory_flags_t = 1 << 0;
pub const HV_MEMORY_WRITE: hv_memory_flags_t = 1 << 1;
pub const HV_MEMORY_EXEC: hv_memory_flags_t = 1 << 2;

/// Convert HV return code to human-readable string.
pub fn hv_error_string(ret: hv_return_t) -> &'static str {
    match ret {
        HV_SUCCESS => "Success",
        HV_ERROR => "Error",
        HV_BUSY => "Busy",
        HV_BAD_ARGUMENT => "Bad argument",
        HV_NO_RESOURCES => "No resources",
        HV_NO_DEVICE => "No device",
        HV_DENIED => "Permission denied (check entitlements)",
        HV_UNSUPPORTED => "Unsupported operation",
        _ => "Unknown error",
    }
}
