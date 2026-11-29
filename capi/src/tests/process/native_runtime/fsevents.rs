use super::{
    INSTALLED_POSIX_DEFAULT_TURNS, compare_installed_workspace_fixture,
    compare_installed_workspace_fixture_with_wait,
};

#[test]
#[ignore = "run with a locally built closed_fsevents.c fixture linked to CoreServices"]
fn installed_darwin_fsevents_matches_native_through_closed_c_abi() {
    let binary = std::env::var("RAX_DARWIN_INSTALLED_FSEVENTS_CONTROL")
        .expect("absolute path to the dynamically linked closed_fsevents fixture");
    compare_installed_workspace_fixture_with_wait(
        &binary,
        "closed_fsevents",
        Some(b"FSEvents file and directory creation delivered\n"),
        INSTALLED_POSIX_DEFAULT_TURNS,
        Some(std::time::Duration::from_secs(7)),
    );
}

#[test]
#[ignore = "run with a locally built closed_fsevents_watch_root.c fixture linked to CoreServices"]
fn installed_darwin_fsevents_watch_root_matches_native_through_closed_c_abi() {
    let binary = std::env::var("RAX_DARWIN_INSTALLED_FSEVENTS_WATCH_ROOT_CONTROL")
        .expect("absolute path to the dynamically linked closed_fsevents_watch_root fixture");
    compare_installed_workspace_fixture(
        &binary,
        "closed_fsevents_watch_root",
        Some(b"FSEvents watch root reported directory renames and removal\n"),
    );
}

#[test]
#[ignore = "run with a locally built closed_fsevents_history.c fixture linked to CoreServices"]
fn installed_darwin_fsevents_history_matches_native_through_closed_c_abi() {
    let binary = std::env::var("RAX_DARWIN_INSTALLED_FSEVENTS_HISTORY_CONTROL")
        .expect("absolute path to the dynamically linked closed_fsevents_history fixture");
    compare_installed_workspace_fixture_with_wait(
        &binary,
        "closed_fsevents_history",
        Some(b"FSEvents replay, history completion, and live delivery matched\n"),
        INSTALLED_POSIX_DEFAULT_TURNS,
        Some(std::time::Duration::from_secs(8)),
    );
}

#[test]
#[ignore = "run with a locally built closed_fsevents_flush.c fixture linked to CoreServices"]
fn installed_darwin_fsevents_flush_matches_native_through_closed_c_abi() {
    let binary = std::env::var("RAX_DARWIN_INSTALLED_FSEVENTS_FLUSH_CONTROL")
        .expect("absolute path to the dynamically linked closed_fsevents_flush fixture");
    compare_installed_workspace_fixture_with_wait(
        &binary,
        "closed_fsevents_flush",
        Some(b"FSEvents flush returned the stream cursor and delivered pending callbacks\n"),
        INSTALLED_POSIX_DEFAULT_TURNS,
        Some(std::time::Duration::from_secs(8)),
    );
}
