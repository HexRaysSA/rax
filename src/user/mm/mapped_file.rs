//! Shared and private mappings must agree on host file identity.

pub use rax_user_core::mm::{Keep, MappedFile, set_retire};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::user::mm::{HostFileSource, PageSource, SharedObject, anonymous_file};

    #[test]
    fn duplicate_handles_share_identity_across_private_and_shared_sources() {
        let file = anonymous_file().unwrap();
        file.set_len(4096).unwrap();
        let source = HostFileSource::new(file.try_clone().unwrap()).unwrap();
        let shared = SharedObject::file(file.try_clone().unwrap(), true).unwrap();
        let mapped = MappedFile::new(file);
        assert_eq!(source.identity(), shared.identity());
        assert_eq!(mapped.identity().unwrap(), shared.identity());
        assert_eq!(mapped.identity().unwrap(), mapped.identity().unwrap());

        let other = SharedObject::anonymous(4096).unwrap();
        assert_ne!(shared.identity(), other.identity());
        // Dropping one source must not retire the identity of the others.
        drop(source);
        let another = HostFileSource::new(mapped.try_clone().unwrap()).unwrap();
        assert_eq!(another.identity(), shared.identity());
    }
}
