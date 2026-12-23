//! Export the actual physical storage selected by an owner translation.
//! The receiver gets no allocator, VMA or page-table state of its own.

use std::fs::File;

use super::wire::{Translation, ViewFailure, ViewOperation, ViewValue};
use rax_user_core::mm::AddressSpace;
use rax_user_core::mm::physical::PhysicalBacking;

pub(super) struct Export {
    pub(super) value: ViewValue,
    pub(super) file: Option<File>,
}

pub(super) fn export(
    space: &AddressSpace,
    operation: ViewOperation,
) -> Result<Export, ViewFailure> {
    match operation {
        ViewOperation::Arena => {
            let (file, bytes) = space.process_arena().map_err(preparation)?;

            Ok(Export {
                value: ViewValue::Arena { bytes },
                file: Some(file),
            })
        }
        ViewOperation::Translate {
            address,
            access,
            raw,
        } => {
            let address = if raw {
                space.translate_raw(address, access)
            } else {
                space.translate(address, access)
            }
            .map_err(|error| ViewFailure::Memory {
                error: error.into(),
            })?;
            let backing = space.physical_backing(address).map_err(preparation)?;
            let (translation, file) = match backing {
                PhysicalBacking::Private => (Translation::Private { address }, None),
                PhysicalBacking::HostMemory => return Err(ViewFailure::HostMemory),
                PhysicalBacking::File {
                    file,
                    base,
                    len,
                    offset,
                    writable,
                    identity,
                } => (
                    Translation::File {
                        address,
                        base,
                        len,
                        offset,
                        writable,
                        identity,
                    },
                    Some(file),
                ),
            };

            Ok(Export {
                value: ViewValue::Translation { translation },
                file,
            })
        }
    }
}

fn preparation(error: std::io::Error) -> ViewFailure {
    ViewFailure::Preparation {
        error: error.into(),
    }
}
