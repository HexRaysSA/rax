//! Descriptors, guards, vectored transfers, pipes and FIFOs.

use super::harness;

mod closed_pipe;
mod descriptors;
#[cfg(unix)]
mod fifo;
mod guarded_fd;
#[cfg(unix)]
mod pipe_drain;
