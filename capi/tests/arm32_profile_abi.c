/* ABI 1.19: additive 32-bit ARM core/board configuration and Jazelle/XScale/iwMMXt register IDs. */
#include <stddef.h>
#include "rax.h"

_Static_assert(RAX_API_MAJOR == 1u && RAX_API_MINOR >= 19u, "ARM32 profile API version");
_Static_assert(sizeof(rax_arm32_config) == 32, "ARM32 profile prefix size");
_Static_assert(_Alignof(rax_arm32_config) == 4, "ARM32 profile alignment");
_Static_assert(offsetof(rax_arm32_config, size) == 0, "size offset");
_Static_assert(offsetof(rax_arm32_config, profile) == 4, "profile offset");
_Static_assert(offsetof(rax_arm32_config, features) == 8, "features offset");
_Static_assert(offsetof(rax_arm32_config, board) == 12, "board offset");
_Static_assert(offsetof(rax_arm32_config, reserved) == 16, "reserved offset");
_Static_assert(RAX_ARM32_PROFILE_DEFAULT == 0u && RAX_ARM32_PROFILE_V5TEJ == 5u, "ARM926 profile id");
_Static_assert(RAX_ARM32_PROFILE_XSCALE == 6u && RAX_ARM32_PROFILE_IWMMXT2 == 8u, "XScale/iwMMXt2 profile ids");
_Static_assert(RAX_ARM32_FEATURE_VFP9_S == 1u && RAX_ARM32_FEATURES_SUPPORTED == 1u, "VFP9-S feature flag");
_Static_assert(RAX_ARM32_BOARD_VERSATILEPB == 1u && RAX_ARM32_BOARD_INTEGRATORCP == 2u, "board selectors");
_Static_assert(RAX_ARM_REG_JIDR == 0x1100 && RAX_ARM_REG_JOSCR == 0x1101 && RAX_ARM_REG_JMCR == 0x1102, "Jazelle CP14 ids");
_Static_assert(RAX_ARM_REG_XSCALE_CPAR == 0x1200 && RAX_ARM_REG_XSCALE_ACC0_HI == 0x1202, "XScale ids");
_Static_assert(RAX_ARM_WR(0) == 0x1300 && RAX_ARM_WR(15) == 0x130F, "iwMMXt wR0..wR15 ids");
_Static_assert(RAX_ARM_REG_WCID == 0x1400 && RAX_ARM_WCGR(3) == 0x1407, "iwMMXt control ids");

rax_status (*rax_arm32_set_signature)(rax_engine *, const rax_arm32_config *) = rax_arm32_configure;
rax_status (*rax_arm32_get_signature)(const rax_engine *, rax_arm32_config *) = rax_arm32_get_config;
