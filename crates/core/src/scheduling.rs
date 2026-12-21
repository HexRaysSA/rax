/// Idle observation after the coordinator has synchronized pending interrupts.
pub enum ClockIdle {
    Runnable,
    Waiting { timer_delay_quanta: Option<u128> },
}

/// Native host scheduling interval; this does not describe guest retirement.
pub const DEFAULT_HOST_SLICE: std::time::Duration = std::time::Duration::from_millis(10);
