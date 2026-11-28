//! Native multi-object wait capture, atomic acquisition, and parked return.
use super::super::event_tests::{call, status};
use super::*;

const SERVICE: &str = "NtWaitForMultipleObjects";
const LAST_ERROR: u32 = 0x6a31_7845;

fn handles(p: &mut Proc, at: u64, values: &[u64]) {
    let width = p.arch.ptr_size();
    for (index, &value) in values.iter().enumerate() {
        p.space
            .wptr(at + index as u64 * width, width, value)
            .unwrap();
    }
}

fn guard(p: &mut Proc, address: u64) {
    p.vm.protect(address, PAGE_SIZE, prot::READWRITE | prot::GUARD)
        .unwrap();
}

fn is_guarded(p: &Proc, address: u64) -> bool {
    p.vm.query(address).unwrap().protect & prot::GUARD != 0
}

#[test]
fn native_multiple_wait_capture_keeps_fault_order_and_last_error() {
    for arch in WinArch::ALL {
        let (mut process, mut t, data) = setup(arch);
        let p = process.state_mut();
        let timeout = data + PAGE_SIZE;
        let (a, _) = event(p, 0);
        let (b, _) = event(p, 0);
        handles(p, data, &[a, b]);
        p.space.w64(timeout, 0).unwrap();
        let last_error = t.teb + crate::user::windows::layout::offsets(arch).teb_last_error;

        for (count, mode, want, array_guard, timeout_guard) in [
            (0, 2, STATUS_INVALID_PARAMETER_1, true, true),
            (65, 2, STATUS_INVALID_PARAMETER_1, true, true),
            (2, 2, STATUS_INVALID_PARAMETER_3, true, true),
            (2, 1, STATUS_GUARD_PAGE_VIOLATION, true, false),
        ] {
            guard(p, data);
            guard(p, timeout);
            p.space.w32(last_error, LAST_ERROR).unwrap();
            assert_eq!(
                status(p, &mut t, SERVICE, &[count, data, mode, 0, timeout]),
                want,
                "{arch:?}"
            );
            assert_eq!(p.space.u32(last_error).unwrap(), LAST_ERROR, "{arch:?}");
            assert_eq!(is_guarded(p, data), array_guard, "{arch:?}");
            assert_eq!(is_guarded(p, timeout), timeout_guard, "{arch:?}");
        }

        assert_eq!(
            status(p, &mut t, SERVICE, &[2, data, 1, 0, timeout]),
            STATUS_GUARD_PAGE_VIOLATION
        );
        assert!(!is_guarded(p, data));
        assert_eq!(
            status(p, &mut t, SERVICE, &[2, 1, 1, 0, timeout]),
            STATUS_ACCESS_VIOLATION
        );
        assert_eq!(
            status(p, &mut t, SERVICE, &[2, data, 1, 0, 1]),
            STATUS_ACCESS_VIOLATION
        );
        assert_eq!(
            status(p, &mut t, SERVICE, &[2, data, 1, 0, timeout]),
            STATUS_TIMEOUT
        );
    }
}

#[test]
fn native_multiple_wait_validates_handles_before_consuming_any_signal() {
    for arch in WinArch::ALL {
        let (mut process, mut t, data) = setup(arch);
        let p = process.state_mut();
        let timeout = data + PAGE_SIZE;
        let (a, id) = event(p, 1);
        let (b, other) = event(p, 0);
        let alias = u64::from(p.objects.open_access(id, false, 0x0010_0000).unwrap());
        let denied = u64::from(p.objects.open_access(id, false, 0).unwrap());
        p.space.w64(timeout, 0).unwrap();
        for (values, mode, want) in [
            ([a, 0], 1, STATUS_INVALID_HANDLE),
            ([a, arch.ptr(u64::MAX)], 1, STATUS_INVALID_HANDLE),
            ([a, arch.ptr(u64::MAX - 1)], 1, STATUS_INVALID_HANDLE),
            ([a, denied], 1, STATUS_ACCESS_DENIED),
            ([a, alias], 0, STATUS_INVALID_PARAMETER_MIX),
            ([a, a | 3], 0, STATUS_INVALID_PARAMETER_MIX),
            ([a, b], 0, STATUS_TIMEOUT),
        ] {
            handles(p, data + 1, &values);
            assert_eq!(
                status(p, &mut t, SERVICE, &[2, data + 1, mode, 0, timeout]),
                want,
                "{arch:?}"
            );
            assert!(matches!(
                p.objects.obj(id),
                Some(Object::Event { signaled: 1, .. })
            ));
        }
        handles(p, data, &[b, a, alias]);
        assert_eq!(status(p, &mut t, SERVICE, &[3, data, 1, 0, timeout]), 1);
        assert!(matches!(
            p.objects.obj(id),
            Some(Object::Event { signaled: 0, .. })
        ));

        for object in [id, other] {
            let Some(Object::Event { signaled, .. }) = p.objects.obj_mut(object) else {
                unreachable!()
            };
            *signaled = 1;
        }
        assert_eq!(
            status(p, &mut t, SERVICE, &[2, data, 0, 0, 0]),
            STATUS_SUCCESS
        );
        for object in [id, other] {
            assert!(matches!(
                p.objects.obj(object),
                Some(Object::Event { signaled: 0, .. })
            ));
        }
        handles(p, data, &[a; 64]);
        assert_eq!(
            status(p, &mut t, SERVICE, &[64, data, 1, 0, timeout]),
            STATUS_TIMEOUT
        );
    }
}

#[test]
fn native_multiple_wait_pins_every_object_and_uses_the_captured_list() {
    for arch in WinArch::ALL {
        let (mut process, mut t, data) = setup(arch);
        let p = process.state_mut();
        let sp = t.cpu.sp();
        let baseline = p.objects.iter().count();
        let (a, first) = event(p, 0);
        let (b, second) = event(p, 0);
        handles(p, data, &[a, b]);
        assert_eq!(call(p, &mut t, SERVICE, &[2, data, 0, 0, 0]), Outcome::Park);

        let wait = waiting(&t);
        handles(p, data, &[0, 0]);
        p.objects.close(a).unwrap();
        p.objects.close(b).unwrap();
        for id in [first, second] {
            let Some(Object::Event { signaled, .. }) = p.objects.obj_mut(id) else {
                panic!("the wait did not retain object {id}");
            };
            *signaled = 1;
        }
        assert_eq!(
            sync::poll(p, t.tid, &wait, Instant::now(), false).unwrap(),
            Some(0)
        );
        sync::on_cancel(p, t.tid, &wait).unwrap();
        t.state = ThreadState::Ready;
        assert_eq!(dispatch::wait_complete(p, &mut t, 0), Outcome::Continue);
        returned(&t, arch, sp, 0);
        assert_eq!(p.objects.iter().count(), baseline);
    }
}
