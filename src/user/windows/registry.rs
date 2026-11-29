//! Immutable, explicitly selected runtime registry metadata. Guest key handles
//! reference these records; they never contain or forward a host HKEY.
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::sync::Arc;

pub(crate) const NLS_KEY: &str =
    "\\Registry\\Machine\\System\\CurrentControlSet\\Control\\Nls\\CodePage";
pub(crate) const SESSION_MANAGER_KEY: &str =
    "\\Registry\\Machine\\System\\CurrentControlSet\\Control\\Session Manager";
pub(crate) const WNF_KEY: &str =
    "\\Registry\\Machine\\System\\CurrentControlSet\\Control\\Notifications";
pub(crate) const SYSTEM_SETUP_KEY: &str = "\\Registry\\Machine\\System\\Setup";
pub(crate) const SYSTEM_SETUP_IN_PROGRESS: &str = "SystemSetupInProgress";
pub(crate) const MAX_VALUES: usize = 4096;
pub(crate) const MAX_NAME_UNITS: usize = 16_383;
pub(crate) const MAX_VALUE_BYTES: usize = 1 << 20;
const MAX_TOTAL_BYTES: usize = 16 << 20;

#[path = "registry/budget.rs"]
mod budget;
use budget::ValueBudget;

#[path = "registry/game_config.rs"]
mod game_config;
#[path = "registry/gameos_network.rs"]
mod gameos_network;
#[path = "registry/tree.rs"]
mod tree;
#[cfg(test)]
pub(crate) use tree::KeyTree as IfeoTree;
#[cfg(test)]
pub(crate) use tree::SRP_DLL_KEY;
pub(crate) use tree::{
    COMMON_GLOB_USER_SETTINGS_KEY, DISPLAY_POLICY_KEY, ERROR_MESSAGE_INSTRUMENT_KEY,
    FILESYSTEM_KEY, GRE_INITIALIZE_KEY, IFEO_KEY, KeyTree, LANGUAGE_OVERLAY_PACKAGES_KEY, Lookup,
    MUI_SETTINGS_KEY, MUI_SYSTEM_KEY, NLS_SORTING_VERSIONS_KEY, REDIRECTION_KEYS_KEY,
    SAFEBOOT_OPTION_KEY, SAFER_CODE_IDENTIFIERS_KEY, TreeRoot,
};
#[path = "registry/user_policy.rs"]
mod user_policy;
pub(crate) use user_policy::{UserPolicyRoot, user_policy_path};
#[path = "registry/primary_hive.rs"]
mod primary_hive;
#[cfg(test)]
pub(crate) use primary_hive::HiveHeader;
use primary_hive::PrimaryHive;
#[cfg(test)]
pub(crate) use primary_hive::creator_compat_layer_fixture;
#[path = "registry/appmodel.rs"]
mod appmodel;
pub(crate) use appmodel::AppModelRoot;
#[path = "registry/redirected.rs"]
mod redirected;
pub(crate) use redirected::{RegistryView, RegistryViews, ViewRoot};
#[path = "registry/command_processor.rs"]
mod command_processor;
pub(crate) use command_processor::{
    COMMAND_PROCESSOR_KEY, CommandHeader, CommandRoot, CommandTree,
};
#[path = "registry/process_config.rs"]
mod process_config;
use process_config::ProcessConfigKey;
#[path = "registry/snapshot_root.rs"]
mod snapshot_root;
pub(crate) use snapshot_root::{OLE_KEY, SnapshotRoot};
#[path = "registry/current_version.rs"]
mod current_version;
#[cfg(test)]
pub(crate) use current_version::CURRENT_VERSION_WOW_KEY;
#[cfg(test)]
pub(crate) use current_version::tests::{
    header as current_version_header_fixture, parent_header as current_version_parent_fixture,
    registry as current_version_registry_fixture,
};
pub(crate) use current_version::{CURRENT_VERSION_KEY, CurrentVersionHeader, WINDOWS_NT_KEY};
#[path = "registry/fixed.rs"]
mod fixed;
#[path = "registry/local_settings.rs"]
mod local_settings;
#[path = "registry/shell_folders.rs"]
mod shell_folders;
#[path = "registry/wow64_amd64.rs"]
mod wow64_amd64;
#[cfg(any(windows, test))]
pub(crate) use fixed::APPCERT_DLLS_KEY;
pub(crate) use fixed::SEGMENT_HEAP_KEY;
pub(crate) use wow64_amd64::WOW64_AMD64_KEY;
#[path = "registry/processor0.rs"]
mod processor0;
pub(crate) use processor0::PROCESSOR0_KEY;
#[path = "registry/machine_hive.rs"]
mod machine_hive;
use machine_hive::MachineKey;
pub(crate) use machine_hive::{MACHINE_HIVE_KEY, MachineHeader};
#[path = "registry/captured_tree.rs"]
mod captured_tree;
#[path = "registry/key_enumeration.rs"]
mod key_enumeration;
pub(crate) use captured_tree::{CapturedTree, CapturedTreeNode};
pub(crate) use key_enumeration::BasicChild;
#[path = "registry/access.rs"]
mod access;
pub(crate) use access::KeyAccess;

#[path = "registry/key_information.rs"]
mod key_information;
#[cfg(test)]
pub(crate) use key_information::tests::nls_tree_fixture;
pub(crate) use key_information::{
    InformationTree, KeyInformation, NLS_CUSTOM_LOCALE_KEY, NameTail,
};
#[path = "registry/nls.rs"]
mod nls;
pub(crate) use nls::NLS_ROOT_KEY;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Value {
    pub(crate) name: Vec<u16>,
    pub(crate) kind: u32,
    pub(crate) data: Vec<u8>,
}

#[derive(Debug)]
struct Values {
    entries: Vec<Value>,
    by_name: BTreeMap<Vec<u16>, usize>,
    native_order: bool,
}

impl Values {
    fn len(&self) -> usize {
        self.entries.len()
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn values(&self) -> impl Iterator<Item = &Value> {
        self.by_name.values().map(|&index| &self.entries[index])
    }

    fn same_lookup(&self, other: &Self) -> bool {
        self.by_name.len() == other.by_name.len()
            && self.by_name.iter().zip(&other.by_name).all(
                |((name, &index), (other_name, &other_index))| {
                    name == other_name && self.entries[index] == other.entries[other_index]
                },
            )
    }
}

pub(crate) struct SelectedKey {
    pub(crate) path: &'static str,
    pub(crate) children: u32,
    pub(crate) values: Vec<Value>,
}

/// A guest-owned immutable registry key, shared by reference-counted handles.
/// No native handle or host-operation callback is stored in this object.
#[derive(Debug)]
pub struct Key {
    information: Option<Arc<KeyInformation>>,
    enumeration: Option<Arc<[BasicChild]>>,
    pub(crate) path: Vec<u16>,
    pub(crate) redirected_view: Option<RegistryView>,
    pub(crate) children: u32,
    upcase: Arc<[u16]>,
    values: Arc<Values>,
    subkeys: Option<BTreeMap<Vec<u16>, Arc<Key>>>,
    selected_child: Option<(Vec<u16>, Option<Arc<Key>>)>,
    selected_paths: BTreeMap<Vec<u16>, Lookup>,
    command_access: Option<KeyAccess>,
    open_denial: Option<u32>,
    logical_path: Option<Arc<[u16]>>,
    root_views: Option<Arc<RegistryViews>>,
    machine: Option<MachineKey>,
}
impl Key {
    #[cfg(test)]
    pub(crate) fn captured_children(&self) -> Option<impl Iterator<Item = &Arc<Key>>> {
        self.subkeys.as_ref().map(|children| children.values())
    }
    pub(crate) fn fold(&self, units: &[u16]) -> Vec<u16> {
        units.iter().map(|&u| self.upcase[usize::from(u)]).collect()
    }
    pub(crate) fn value(&self, name: &[u16]) -> Option<&Value> {
        let index = *self.values.by_name.get(&self.fold(name))?;
        self.values.entries.get(index)
    }
    pub(crate) fn covers_value(&self, name: &[u16]) -> bool {
        let path = self.logical_path.as_deref().unwrap_or(&self.path);
        // A complete empty selection proves every name absent regardless of
        // the fixed projection. Framework also admits complete nonempty views.
        if self.ordered_values().is_some_and(|values| {
            values.is_empty()
                || path
                    .iter()
                    .copied()
                    .eq(ProcessConfigKey::DotNetFramework.path().encode_utf16())
        }) {
            return true;
        }
        process_config::covered_values(path)
            .is_none_or(|names| process_config::covers_name(names, &self.upcase, name))
    }
    pub(crate) fn ordered_values(&self) -> Option<&[Value]> {
        self.values.native_order.then_some(&self.values.entries)
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Registry {
    keys: BTreeMap<Vec<u16>, Arc<Key>>,
    upcase: Arc<[u16]>,
    selected_trees: BTreeSet<TreeRoot>,
    user_policies: BTreeMap<UserPolicyRoot, Arc<[u16]>>,
    primary_hive: Option<PrimaryHive>,
    machine_hive: Option<Arc<Key>>,
    game_config: Option<Arc<Key>>,
    gameos_launch_info: Option<Arc<Key>>,
    gameos_network: Option<Arc<Key>>,
    pub(crate) views: Arc<RegistryViews>,
}
impl Registry {
    /// Machine paths probed for the optional policy in the portable profile.
    pub(crate) fn gameos_missing_key(name: &[u16]) -> bool {
        const POLICY_PATHS: [&[u8]; 3] = [
            br"\Registry\Machine\System\CurrentControlSet\Control\Lsa",
            br"\Registry\Machine\System\CurrentControlSet\Control\Lsa\FipsAlgorithmPolicy",
            br"\Registry\Machine\System\CurrentControlSet\Policies\Microsoft\Cryptography\Configuration",
        ];
        POLICY_PATHS.iter().any(|path| {
            name.len() == path.len()
                && name.iter().zip(*path).all(|(&unit, &byte)| {
                    u8::try_from(unit).is_ok_and(|character| character.eq_ignore_ascii_case(&byte))
                })
        })
    }

    #[cfg(test)]
    pub(crate) fn nls(upcase: Vec<u16>, values: Vec<Value>, children: u32) -> io::Result<Self> {
        Self::selected(
            upcase,
            vec![SelectedKey {
                path: NLS_KEY,
                children,
                values,
            }],
        )
    }
    pub(crate) fn selected(upcase: Vec<u16>, selected: Vec<SelectedKey>) -> io::Result<Self> {
        if upcase.len() != 65_536 || selected.len() > 3 {
            return Err(invalid("runtime registry table exceeds bounds"));
        }
        let mut result = Self {
            keys: BTreeMap::new(),
            upcase: upcase.into(),
            selected_trees: BTreeSet::new(),
            user_policies: BTreeMap::new(),
            primary_hive: None,
            machine_hive: None,
            game_config: None,
            gameos_launch_info: None,
            gameos_network: None,
            views: Arc::default(),
        };
        let mut budget = ValueBudget::default();
        for selected in selected {
            if !matches!(
                selected.path,
                NLS_KEY | SESSION_MANAGER_KEY | SYSTEM_SETUP_KEY
            ) {
                return Err(invalid("registry key outside fixed runtime selection"));
            }
            let key = Key {
                information: None,
                enumeration: None,
                path: selected.path.encode_utf16().collect(),
                redirected_view: None,
                children: selected.children,
                upcase: result.upcase.clone(),
                values: Arc::new(bounded_values(
                    &result.upcase,
                    selected.values,
                    &mut budget,
                )?),
                subkeys: None,
                selected_child: None,
                selected_paths: BTreeMap::new(),
                command_access: None,
                open_denial: None,
                logical_path: None,
                root_views: None,
                machine: None,
            };
            if result
                .keys
                .insert(key.fold(&key.path), Arc::new(key))
                .is_some()
            {
                return Err(invalid("duplicate selected runtime registry key"));
            }
        }
        Ok(result)
    }
    pub(crate) fn upcase_table(&self) -> Arc<[u16]> {
        self.upcase.clone()
    }
    pub(crate) fn codepages(&self) -> std::collections::BTreeSet<u32> {
        // Session Manager numeric names are not codepage declarations.
        let key = self.key(&NLS_KEY.encode_utf16().collect::<Vec<_>>());
        key.as_ref()
            .into_iter()
            .flat_map(|key| key.values.values())
            .filter_map(|value| {
                if value.name.is_empty() {
                    return None;
                }
                value.name.iter().try_fold(0u32, |n, &u| {
                    if !(48..=57).contains(&u) {
                        return None;
                    }
                    n.checked_mul(10)?.checked_add(u32::from(u - 48))
                })
            })
            .collect()
    }
    pub(crate) fn key(&self, name: &[u16]) -> Option<Arc<Key>> {
        match self.lookup(name) {
            Lookup::Present(key) => Some(key),
            _ => None,
        }
    }
    pub(crate) fn lookup(&self, name: &[u16]) -> Lookup {
        self.lookup_view(name, RegistryView::Native64)
    }
    pub(crate) fn lookup_view(&self, name: &[u16], view: RegistryView) -> Lookup {
        if let Some(key) = self.gameos_launch_key(name) {
            return Lookup::Present(key);
        }
        match self.gameos_network_lookup(name) {
            Lookup::Unselected => {}
            selected => return selected,
        }
        if self.game_config.is_some() {
            match self.game_config_lookup(name) {
                Lookup::Unselected => {}
                selected => return selected,
            }
        }
        match self.views.lookup(name, view) {
            Lookup::Unselected => {}
            selected => return selected,
        }
        if self.keys.is_empty()
            && self.selected_trees.is_empty()
            && self.user_policies.is_empty()
            && self.primary_hive.is_none()
            && self.machine_hive.is_none()
        {
            return Lookup::Unselected;
        }
        let folded: Vec<_> = name.iter().map(|&u| self.upcase[usize::from(u)]).collect();
        if let Some(key) = self.keys.get(&folded) {
            return Lookup::Present(key.clone());
        }
        match self.machine_hive_lookup(&folded, name, view) {
            Lookup::Unselected => {}
            selected => return selected,
        }
        match self.tree_lookup(&folded, name) {
            Lookup::Unselected => match self.primary_hive_lookup(&folded, name, view) {
                Lookup::Unselected => self.session_manager_lookup(&folded, name),
                selected => selected,
            },
            selected => selected,
        }
    }
}

fn bounded_values(
    upcase: &[u16],
    values: Vec<Value>,
    budget: &mut ValueBudget,
) -> io::Result<Values> {
    let mut by_name = BTreeMap::new();
    for (index, value) in values.iter().enumerate() {
        budget.charge(value)?;
        let name: Vec<_> = value.name.iter().map(|&u| upcase[usize::from(u)]).collect();
        if by_name.insert(name, index).is_some() {
            return Err(invalid("duplicate runtime registry values"));
        }
    }
    Ok(Values {
        entries: values,
        by_name,
        native_order: false,
    })
}
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(windows)]
#[path = "registry/installed.rs"]
mod installed;
#[cfg(all(windows, test))]
pub(crate) use installed::nls_custom_locale_subject;
#[cfg(all(windows, test))]
pub(crate) use installed::nls_subject;
#[cfg(windows)]
pub(crate) use installed::wnf_values;
#[cfg(windows)]
pub(crate) use installed::{capture_primary_user, snapshot};
#[cfg(not(windows))]
pub(crate) fn snapshot() -> io::Result<Registry> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "installed runtime registry metadata requires Windows",
    ))
}

#[cfg(not(windows))]
pub(crate) fn capture_primary_user(_: Registry, _: &[u8]) -> io::Result<Registry> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "installed primary-user registry metadata requires Windows",
    ))
}

#[cfg(test)]
#[path = "registry/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "registry/safeboot_tests.rs"]
mod safeboot_tests;

#[cfg(test)]
#[path = "registry/srp_tests.rs"]
mod srp_tests;

#[cfg(test)]
#[path = "registry/safer_tests.rs"]
mod safer_tests;

#[cfg(test)]
#[path = "registry/user_policy_tests.rs"]
mod user_policy_tests;

#[cfg(test)]
#[path = "registry/filesystem_tests.rs"]
mod filesystem_tests;

#[cfg(test)]
#[path = "registry/nls_sorting_tests.rs"]
mod nls_sorting_tests;

#[cfg(test)]
#[path = "registry/error_message_instrument_tests.rs"]
mod error_message_instrument_tests;

#[cfg(test)]
#[path = "registry/display_policy_tests.rs"]
mod display_policy_tests;

#[cfg(test)]
#[path = "registry/gre_initialize_tests.rs"]
pub(crate) mod gre_initialize_tests;

#[cfg(test)]
#[path = "registry/common_glob_user_settings_tests.rs"]
mod common_glob_user_settings_tests;

#[cfg(test)]
#[path = "registry/mui_settings_tests.rs"]
mod mui_settings_tests;

#[cfg(test)]
#[path = "registry/mui_system_tests.rs"]
mod mui_system_tests;

#[cfg(test)]
#[path = "registry/language_overlay_packages_tests.rs"]
mod language_overlay_packages_tests;

#[cfg(test)]
#[path = "registry/nls_tests.rs"]
pub(crate) mod nls_tests;
