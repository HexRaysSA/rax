//! Compiled code that the harts of this process share.
//!
//! The code of a region depends on the guest PC, the instruction bytes and the
//! hart configuration, but on no hart and no memory. A hart therefore uses the
//! code that another hart, thread or process compiled, once it has found the
//! same bytes at the same addresses in its own memory.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use rax_smir::hash::FastHashSet;

use super::region::{Code, Variant};
use super::source::CodeReader;

/// Different programs at one address that are kept.
const MAX_PER_ADDRESS: usize = 8;
/// The store forgets all code above these limits. Harts keep what they use.
const MAX_REGIONS: usize = 16384;
const MAX_BYTES: usize = 64 << 20;

#[derive(Default)]
struct Store {
    /// Code by its entry PC, the latest last.
    regions: HashMap<u64, Vec<Arc<Code>>>,
    count: usize,
    bytes: usize,
}

impl Store {
    fn insert(&mut self, code: Arc<Code>) {
        if self.count == MAX_REGIONS || self.bytes + code.size() > MAX_BYTES {
            *self = Self::default();
        }
        let known = self.regions.entry(code.entry_pc).or_default();
        let is_known = known.iter().any(|known| {
            known.variant == code.variant
                && known.compared_pages == code.compared_pages
                && known.source == code.source
        });
        if is_known {
            return;
        }
        if known.len() == MAX_PER_ADDRESS {
            let oldest = known.remove(0);
            self.count -= 1;
            self.bytes -= oldest.size();
        }
        self.count += 1;
        self.bytes += code.size();
        known.push(code);
    }
}

fn store() -> MutexGuard<'static, Store> {
    static STORE: OnceLock<Mutex<Store>> = OnceLock::new();
    STORE
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// Code for `variant` at `pc` whose instructions are the ones in memory. None of the
/// accesses in `scattered` looks at its last page first.
pub(super) fn find(
    variant: &Variant,
    scattered: &FastHashSet<u64>,
    reader: &mut CodeReader<'_>,
    pc: u64,
) -> Option<Arc<Code>> {
    let candidates: Vec<_> = store()
        .regions
        .get(&pc)?
        .iter()
        .rev()
        .filter(|code| code.variant.covers(variant) && !code.compared_pages.has_any(scattered))
        .cloned()
        .collect();
    // Reading guest memory can take other locks.
    candidates
        .into_iter()
        .find(|code| code.source.matches(reader))
}

/// Offer `code` to other harts.
pub(super) fn publish(code: &Arc<Code>) {
    store().insert(code.clone());
}
