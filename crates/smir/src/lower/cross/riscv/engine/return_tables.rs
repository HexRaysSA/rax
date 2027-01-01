//! The tables of [`Masm::return_to`](super::masm::Masm::return_to), which both hosts
//! place behind their code.

use super::masm::Label;
use crate::lower::return_table::TableIndex;

/// The place behind each call that a return can reach, by the guest address.
type Places = Vec<(u64, Label)>;

struct ReturnTable {
    label: Label,
    index: TableIndex,
    places: Places,
}

/// The tables of one region.
#[derive(Default)]
pub(in crate::lower::cross::riscv) struct ReturnTables(Vec<ReturnTable>);

impl ReturnTables {
    /// Label and index of the table for `places`. Returns with the same places share
    /// one. There is none if no index distinguishes the addresses.
    pub fn table_for(
        &mut self,
        places: &[(u64, Label)],
        new_label: impl FnOnce() -> Label,
    ) -> Option<(Label, TableIndex)> {
        if let Some(table) = self.0.iter().find(|table| table.places == places) {
            return Some((table.label, table.index));
        }
        let addresses: Vec<u64> = places.iter().map(|&(address, _)| address).collect();
        let index = TableIndex::of(&addresses)?;
        let label = new_label();
        self.0.push(ReturnTable {
            label,
            index,
            places: places.to_vec(),
        });
        Some((label, index))
    }

    /// The tables with their labels and entries, the first at the code offset `start`
    /// and each behind the one before. `offset_of` has the offsets of the bound labels.
    /// A place whose label is not bound gets no entry.
    pub fn take_entries(
        &mut self,
        mut start: usize,
        offset_of: impl Fn(Label) -> Option<usize>,
    ) -> Vec<(Label, Vec<[u64; 2]>)> {
        let tables = std::mem::take(&mut self.0).into_iter().map(|table| {
            let places = table.places.iter();
            let places = places.filter_map(|&(address, label)| Some((address, offset_of(label)?)));
            let entries = table.index.entries(start, places);
            start += size_of_val(&entries[..]);
            (table.label, entries)
        });
        tables.collect()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
