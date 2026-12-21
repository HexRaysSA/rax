//! Source-bound immutable media prepared while a software CPU is stopped.

use crate::resources::CheckpointResource;
use rax_core::Result;
use std::sync::Arc;

/// Opaque preparation token. It is not a serialized record or a publication
/// permit. The producing backend verifies owner and source state again before
/// binding its resources into the scoped CPU record.
pub struct PreparedCheckpointCapture {
    owner: Arc<()>,
    witness: Vec<u8>,
    resources: Vec<CheckpointResource>,
}

impl PreparedCheckpointCapture {
    pub fn new(owner: Arc<()>, witness: Vec<u8>, resources: Vec<CheckpointResource>) -> Self {
        Self {
            owner,
            witness,
            resources,
        }
    }

    /// Check ownership before sampling the source. A foreign token must never
    /// trigger a witness read from an unrelated device.
    pub fn resources_for(
        &self,
        owner: &Arc<()>,
        sample: impl FnOnce() -> Result<Vec<u8>>,
    ) -> Result<Option<&[CheckpointResource]>> {
        if !Arc::ptr_eq(&self.owner, owner) || self.witness != sample()? {
            return Ok(None);
        }

        Ok(Some(&self.resources))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreign_capture_does_not_sample_the_source() {
        let owner = Arc::new(());
        let capture = PreparedCheckpointCapture::new(owner.clone(), vec![1], Vec::new());

        let foreign = capture
            .resources_for(&Arc::new(()), || panic!("foreign witness read"))
            .unwrap();
        assert!(foreign.is_none());

        let stale = capture.resources_for(&owner, || Ok(vec![2])).unwrap();
        assert!(stale.is_none());

        let current = capture.resources_for(&owner, || Ok(vec![1])).unwrap();
        assert!(current.is_some());
    }
}
