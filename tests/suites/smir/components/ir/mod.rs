//! IR state adapters and instruction boundaries.

#[cfg(feature = "guest-arm")]
mod aarch64_state;
#[cfg(feature = "guest-x86_64")]
mod x86_retirement;
