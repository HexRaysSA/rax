use super::*;

#[derive(Default)]
struct Host {
    value: Option<u32>,
    causes: u64,
    retired: Option<u64>,
    faults: u32,
    fail_fault: bool,
}

impl mmio::CompletionAccess for Host {
    type Error = &'static str;

    fn write_gpr(&mut self, _: usize, _: u64) -> Result<(), Self::Error> {
        panic!("MXCSR cannot alter a GPR")
    }

    fn write_rflags(&mut self, _: u64) -> Result<(), Self::Error> {
        panic!("MXCSR cannot alter arithmetic flags")
    }

    fn finish_instruction(&mut self, length: u64) -> Result<(), Self::Error> {
        assert!(self.value.is_some());
        assert!(self.retired.replace(length).is_none());
        Ok(())
    }

    fn write_mxcsr(&mut self, value: u32) -> Result<(), String> {
        assert!(self.value.replace(value).is_none());
        Ok(())
    }

    fn publish_data_breakpoints(&mut self, causes: u64) -> Result<(), String> {
        assert!(self.retired.is_none());
        assert!(self.value.is_some());
        self.causes = causes;
        Ok(())
    }

    fn inject_general_protection(&mut self) -> Result<(), String> {
        self.faults += 1;
        if self.fail_fault {
            return Err("entry slot is occupied".into());
        }
        Ok(())
    }
}

#[test]
fn load_retires_only_valid_replies_with_the_captured_mask_and_debug_causes() {
    for (vex, length) in [(false, 3), (true, 4)] {
        for mask in [0xffbf, 0xffff] {
            let mut pending = mmio::InputState::default();
            pending.begin_mxcsr(length, vex, mask, 0x1002).unwrap();
            let record = rax::codec::serialize(&pending).unwrap();
            for value in [0x3f80u32, 0x3fc0, 0x8000_1f80] {
                for restore in [false, true] {
                    let mut input = if restore {
                        rax::codec::deserialize_strict(&record).unwrap()
                    } else {
                        pending.clone()
                    };
                    assert_eq!(input.descriptor(), Some((4, None)));
                    assert_eq!(input.captured_mxcsr(), Some((vex, mask)));
                    input.validate_checkpoint().unwrap();
                    let mut host = Host::default();
                    input.complete(&mut host, &value.to_le_bytes());
                    input.ready().unwrap();
                    assert!(input.descriptor().is_none());
                    let admitted = value & !mask == 0;
                    assert_eq!(host.value, admitted.then_some(value));
                    assert_eq!(host.retired, admitted.then_some(length));
                    assert_eq!(host.faults, u32::from(!admitted));
                    assert_eq!(host.causes, if admitted { 0x1002 } else { 0 });
                }
            }
        }
    }
}

#[test]
fn failed_fault_delivery_fences_completion_and_restore_without_redispatch() {
    let mut input = mmio::InputState::default();
    assert!(input.begin_mxcsr(3, true, 0xffbf, 0).is_err());
    assert!(input.begin_mxcsr(3, false, 0, 0).is_err());
    assert!(input.begin_mxcsr(3, false, 0xffbf, 1).is_err());
    input.begin_mxcsr(3, false, 0xffbf, 0x1001).unwrap();
    let data = 0x8000_1f80u32.to_le_bytes();
    let mut blocked = Host {
        fail_fault: true,
        ..Host::default()
    };
    input.complete(&mut blocked, &data);
    assert_eq!(blocked.faults, 1);
    assert!(input.ready().unwrap_err().contains("entry slot"));
    assert_eq!(input.descriptor(), Some((4, None)));
    input.validate_checkpoint().unwrap();
    let record = rax::codec::serialize(&input).unwrap();
    let mut restored: mmio::InputState = rax::codec::deserialize_strict(&record).unwrap();
    let mut host = Host::default();
    restored.complete(&mut host, &data);
    assert!(restored.ready().is_err());
    assert_eq!(host.faults, 0);
    assert_eq!(host.value, None);
    assert_eq!(host.retired, None);
    assert_eq!(host.causes, 0);
}
