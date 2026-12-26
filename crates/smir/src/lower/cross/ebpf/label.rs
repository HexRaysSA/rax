//! Branch labels shared by the host assemblers.

/// A code position, bound or still to be bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Label(pub(super) u32);
