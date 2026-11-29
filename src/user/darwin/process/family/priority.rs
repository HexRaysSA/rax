//! BSD nice values for the processes in a closed Darwin session.

use super::{Member, Proc, ProcessEntry, ROOT_PID, Registry};
use crate::user::darwin::abi::Errno;

const PRIO_MIN: i32 = -20;
const PRIO_MAX: i32 = 20;

#[derive(Clone, Copy)]
enum Target {
    Process(i32),
    Group(i32),
    User(u32),
}

impl Target {
    fn resolve(registry: &Registry, caller: &Proc, which: i32, who: u32) -> Result<Self, Errno> {
        let id = i32::try_from(who).map_err(|_| Errno::EINVAL)?;
        match which {
            0 => Ok(Self::Process(if id == 0 { caller.pid } else { id })),
            1 => Ok(Self::Group(if id == 0 {
                registry.identity(caller.pid)?.group
            } else {
                id
            })),
            2 => Ok(Self::User(if who == 0 { caller.creds.1 } else { who })),
            // The Darwin-specific selectors manage thread and task policies.
            3..=9 => Err(Errno::EPERM),
            _ => Err(Errno::EINVAL),
        }
    }

    fn matches(self, caller: &Proc, pid: i32, entry: &ProcessEntry) -> bool {
        match self {
            Self::Process(target) => target == pid,
            Self::Group(target) => target == entry.identity.group,
            Self::User(target) => target == effective_uid(caller, pid, entry),
        }
    }

    fn order(self, pid: i32, entry: &ProcessEntry) -> u64 {
        match self {
            Self::Group(_) => entry.group_joined,
            _ => pid as u64,
        }
    }
}

fn effective_uid(caller: &Proc, pid: i32, entry: &ProcessEntry) -> u32 {
    if pid == caller.pid {
        caller.creds.1
    } else {
        entry.image.creds.1
    }
}

impl Member {
    pub(crate) fn current_nice(&self) -> i32 {
        let registry = self.registry.lock().unwrap();
        if self.pid == ROOT_PID {
            registry.root.nice
        } else {
            registry
                .live_child(self.pid)
                .expect("current guest task")
                .nice
        }
    }

    pub(crate) fn nice(&self, caller: &Proc, which: i32, who: u32) -> Result<i32, Errno> {
        let registry = self.registry.lock().unwrap();
        let target = Target::resolve(&registry, caller, which, who)?;
        let entries = registry
            .children
            .iter()
            .map(|(&pid, entry)| (pid, entry))
            .chain(std::iter::once((ROOT_PID, &registry.root)));
        entries
            .filter(|(pid, entry)| {
                // XNU scans group membership even for unreaped zombies.
                (matches!(target, Target::Group(_)) || entry.report.is_none())
                    && target.matches(caller, *pid, entry)
            })
            .map(|(_, entry)| entry.nice)
            .min()
            .ok_or(Errno::ESRCH)
    }

    pub(crate) fn set_nice(
        &self,
        caller: &Proc,
        which: i32,
        who: u32,
        nice: i32,
    ) -> Result<(), Errno> {
        let mut registry = self.registry.lock().unwrap();
        let target = Target::resolve(&registry, caller, which, who)?;
        let nice = nice.clamp(PRIO_MIN, PRIO_MAX);
        let Registry { root, children, .. } = &mut *registry;
        let entries = children
            .iter_mut()
            .map(|(&pid, entry)| (pid, entry))
            .chain(std::iter::once((ROOT_PID, root)));
        let mut last = None;
        for (pid, entry) in entries {
            if entry.report.is_some() || !target.matches(caller, pid, entry) {
                continue;
            }
            let order = target.order(pid, entry);
            let result = entry.set_nice(caller, pid, nice);
            // XNU visits all members newest-first and returns the last result.
            if last.is_none_or(|(previous, _)| order < previous) {
                last = Some((order, result));
            }
        }
        last.map_or(Err(Errno::ESRCH), |(_, result)| result)
    }
}

impl ProcessEntry {
    fn set_nice(&mut self, caller: &Proc, pid: i32, nice: i32) -> Result<(), Errno> {
        let (real, effective, _, _) = caller.creds;
        let owner = effective_uid(caller, pid, self);
        if effective != 0 {
            if real != 0 && owner != real && owner != effective {
                return Err(Errno::EPERM);
            }
            if nice < self.nice {
                return Err(Errno::EACCES);
            }
        }
        self.nice = nice;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::user::darwin::{abi::DarwinAbi, process::bounded_tests::process_with_profile};

    #[test]
    fn closed_bootstrap_service_starts_at_default_nice() {
        for abi in [DarwinAbi::Arm64, DarwinAbi::X86_64] {
            let root = process_with_profile(abi, true);
            let member = root.proc.family.as_ref().unwrap();
            member.set_nice(&root.proc, 0, 0, 6).unwrap();
            let (pid, service_member) = member.prepare_child(1, 3, None, true).unwrap();
            let mut service = process_with_profile(abi, true);
            service.proc.pid = pid;
            service.proc.ppid = 1;
            service_member.publish(&service.proc);
            assert_eq!(service_member.current_nice(), 0);
            assert_eq!(member.current_nice(), 6);
        }
    }

    #[test]
    fn closed_nice_user_selection_and_mutation_use_guest_credentials() {
        for abi in [DarwinAbi::Arm64, DarwinAbi::X86_64] {
            let mut parent = process_with_profile(abi, true);
            parent.proc.creds = (501, 501, 20, 20);
            let member = parent.proc.family.as_ref().unwrap();
            let (pid, child_member) = member.prepare_child(1, 3, None, false).unwrap();
            let mut child = process_with_profile(abi, true);
            child.proc.pid = pid;
            child.proc.ppid = parent.proc.pid;
            child.proc.creds = (502, 502, 20, 20);
            child_member.publish(&child.proc);

            assert_eq!(member.set_nice(&parent.proc, 2, 0, 6), Ok(()));
            assert_eq!(member.nice(&parent.proc, 2, 501), Ok(6));
            assert_eq!(member.nice(&parent.proc, 2, 502), Ok(0));
            assert_eq!(member.set_nice(&parent.proc, 2, 502, 4), Err(Errno::EPERM));
            assert_eq!(
                member.set_nice(&parent.proc, 0, pid as u32, 4),
                Err(Errno::EPERM)
            );
            assert_eq!(member.set_nice(&parent.proc, 2, 503, 4), Err(Errno::ESRCH));
            assert_eq!(
                member.set_nice(&parent.proc, 0, 0, i32::MIN),
                Err(Errno::EACCES)
            );
            assert_eq!(member.nice(&parent.proc, 2, 502), Ok(0));
            assert_eq!(member.nice(&parent.proc, 0, 0), Ok(6));

            parent.proc.creds.1 = 0;
            assert_eq!(member.set_nice(&parent.proc, 2, 502, i32::MIN), Ok(()));
            assert_eq!(member.nice(&parent.proc, 0, pid as u32), Ok(PRIO_MIN));
        }
    }
}
