//! Registry inputs for the vendor Winsock DLL in the offline GameOS profile.

use std::{io, sync::Arc};

use super::{
    KeyTree, Lookup, Registry, Value,
    game_config::{portable_case_table, reg_sz, strip_component},
    process_config::winsock_catalog::{Catalog, ENTRY_LISTS},
    tree,
};

const PARAMETERS: &str = r"System\CurrentControlSet\Services\WinSock2\Parameters";
const PROTOCOLS: &str = "Protocol_Catalog9";
const NAMESPACES: &str = "NameSpace_Catalog5";

impl Registry {
    pub(crate) fn mount_gameos_offline_network(&mut self) -> io::Result<()> {
        let path = format!("{}\\{PARAMETERS}", super::MACHINE_HIVE_KEY);
        let parameters = KeyTree {
            values: vec![
                reg_sz("WinSock_Registry_Version", "2.0"),
                reg_sz("Current_Protocol_Catalog", PROTOCOLS),
                reg_sz("Current_NameSpace_Catalog", NAMESPACES),
            ],
            children: vec![
                (
                    PROTOCOLS.encode_utf16().collect(),
                    empty_catalog(Catalog::Protocol),
                ),
                (
                    NAMESPACES.encode_utf16().collect(),
                    empty_catalog(Catalog::Namespace),
                ),
            ],
        };
        let mut root = tree::build(
            portable_case_table(),
            path.encode_utf16().collect(),
            parameters,
            0,
            &mut Default::default(),
            &mut Default::default(),
            None,
        )?;
        select_empty_entry_lists(&mut root)?;
        self.gameos_network = Some(root);
        Ok(())
    }

    pub(super) fn is_gameos_network_subkey(&self, path: &[u16]) -> bool {
        self.gameos_network.is_some() && strip_component(path, PARAMETERS).is_some()
    }

    pub(super) fn gameos_network_lookup(&self, path: &[u16]) -> Lookup {
        let Some(root) = &self.gameos_network else {
            return Lookup::Unselected;
        };
        let relative = strip_component(path, super::MACHINE_HIVE_KEY)
            .and_then(|path| strip_component(path, PARAMETERS));
        match relative {
            Some(relative) => root.relative(relative),
            None => Lookup::Unselected,
        }
    }
}

fn select_empty_entry_lists(key: &mut Arc<super::Key>) -> io::Result<()> {
    let key = Arc::get_mut(key).ok_or_else(|| super::invalid("shared unpublished Winsock key"))?;
    if key.children == 0 {
        // The synthetic entry list is complete and RegEnumKeyEx can report
        // ERROR_NO_MORE_ITEMS for the first index.
        key.enumeration = Some(Arc::from([]));
    }
    if let Some(children) = &mut key.subkeys {
        for child in children.values_mut() {
            select_empty_entry_lists(child)?;
        }
    }
    Ok(())
}

fn empty_catalog(catalog: Catalog) -> KeyTree {
    KeyTree {
        values: catalog
            .header_values()
            .iter()
            .map(|&name| {
                let data = match name {
                    "Serial_Access_Num" => 1,
                    "Next_Catalog_Entry_ID" => 1001,
                    _ => 0,
                };
                Value {
                    name: name.encode_utf16().collect(),
                    kind: 4,
                    data: u32::to_le_bytes(data).to_vec(),
                }
            })
            .collect(),
        children: ENTRY_LISTS
            .iter()
            .map(|name| (name.encode_utf16().collect(), KeyTree::default()))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_winsock_catalogs_are_readable_and_contain_no_providers() {
        let mut registry = Registry::default();
        let root = format!("{}\\{PARAMETERS}", super::super::MACHINE_HIVE_KEY);
        let path = |text: &str| text.encode_utf16().collect::<Vec<_>>();
        assert!(registry.key(&path(&root)).is_none());
        registry.mount_gameos_offline_network().unwrap();
        for name in [PROTOCOLS, NAMESPACES] {
            let catalog_path = format!("{root}\\{name}");
            let key = registry.key(&path(&catalog_path.to_lowercase())).unwrap();
            assert_eq!(
                key.value(&path("Num_Catalog_Entries64")).unwrap().data,
                [0; 4]
            );
            let entries = registry
                .key(&path(&format!("{catalog_path}\\Catalog_Entries64")))
                .unwrap();
            assert_eq!(entries.child_metadata().unwrap().len(), 0);
        }
        assert!(registry.key(&path(&format!("{root}X"))).is_none());
    }
}
