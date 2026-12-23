//! Jazelle memory and thread state of the user-mode AArch32 CPU.

use rax_isa_arm::aarch32::cpu::{ArmMemory, MemoryError};
use rax_isa_arm::aarch32::execute::jazelle::{JMCR_JE, JOSCR_CV};
use rax_isa_arm::aarch32::profile::Aarch32CoreProfile;
use rax_user_core::mm::{AddressSpace, Mapping, Perms, SpaceConfig};

use super::{A32UserCpu, UserA32Memory};

#[test]
fn jazelle_user_store_checks_the_second_page_before_commit() {
    let space = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 32,
        arena_bytes: 0x10000,
        reserved_phys: vec![],
    })
    .unwrap();
    space
        .map(0x1000, 4096, Mapping::anonymous(Perms::READ | Perms::WRITE))
        .unwrap();
    space
        .map(0x2000, 4096, Mapping::anonymous(Perms::READ))
        .unwrap();
    let mut mem = UserA32Memory::new(space);
    mem.write_word(0x1ffc, 7).unwrap();
    let error = mem
        .write_jazelle_words(&[(0x1ffc, 42), (0x2000, 99)])
        .unwrap_err();
    assert_eq!(error, (0x2000, MemoryError::PermissionDenied(0x2000)));
    assert_eq!(mem.read_word(0x1ffc).unwrap(), 7);
}

#[test]
fn cloned_arm926_user_thread_keeps_the_selected_vfp_and_jazelle_configuration() {
    let space = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 32,
        arena_bytes: 0x10000,
        reserved_phys: vec![],
    })
    .unwrap();
    for has_vfp in [false, true] {
        let mut parent = A32UserCpu::new(&space);
        let profile = Aarch32CoreProfile::arm926ejs(has_vfp);
        parent.configure_core_profile(profile);
        parent.core_mut().jazelle.jmcr = JMCR_JE;
        parent.core_mut().jazelle.joscr = JOSCR_CV;
        let child = parent.clone_thread();
        assert_eq!(child.core().core_profile(), profile);
        assert_eq!(child.core().jazelle, parent.core().jazelle);
    }
}
