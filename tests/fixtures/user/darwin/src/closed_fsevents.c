#include <CoreServices/CoreServices.h>
#include <assert.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

struct expected_event {
    const char *path;
    FSEventStreamEventFlags flags;
    dispatch_semaphore_t delivered;
};

struct subscription {
    struct expected_event *events;
    size_t count;
};

static void on_events(ConstFSEventStreamRef stream, void *opaque, size_t count,
                      void *paths, const FSEventStreamEventFlags flags[],
                      const FSEventStreamEventId ids[]) {
    (void)stream;
    (void)ids;
    const struct subscription *state = opaque;
    const char data_root[] = "/System/Volumes/Data";
    char **names = paths;
    for (size_t index = 0; index < count; ++index) {
        const char *name = names[index];
        if (!strncmp(name, data_root, sizeof(data_root) - 1) &&
            name[sizeof(data_root) - 1] == '/') {
            name += sizeof(data_root) - 1;
        }
        for (size_t event = 0; event < state->count; ++event) {
            const struct expected_event *expected = &state->events[event];
            const size_t path_length = strlen(expected->path);
            bool matches = expected->flags
                ? !strcmp(name, expected->path) && (flags[index] & expected->flags) == expected->flags
                : !strncmp(name, expected->path, path_length) &&
                    (!name[path_length] || !strcmp(name + path_length, "/")) && flags[index] == 0;
            if (matches) {
                dispatch_semaphore_signal(expected->delivered);
            }
        }
    }
}

static void finish_callbacks(void *unused) {
    (void)unused;
}

static void expect_event(const struct expected_event *event) {
    if (dispatch_semaphore_wait(event->delivered,
                                dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC))) {
        fprintf(stderr, "missing FSEvents flags %#x on %s\n", event->flags, event->path);
        exit(EXIT_FAILURE);
    }
}

static void join(char path[PATH_MAX], const char *directory, const char *leaf) {
    int length = snprintf(path, PATH_MAX, "%s/%s", directory, leaf);
    assert(length > 0 && length < PATH_MAX);
}

static void check_changes(const char *prefix, bool file_events) {
    char directory_template[PATH_MAX];
    int length = snprintf(directory_template, sizeof(directory_template), "%s.XXXXXX", prefix);
    assert(length > 0 && (size_t)length < sizeof(directory_template));
    assert(mkdtemp(directory_template));
    char directory[PATH_MAX];
    assert(realpath(directory_template, directory));
    char path[PATH_MAX];
    char renamed[PATH_MAX];
    char child[PATH_MAX];
    char link[PATH_MAX];
    join(path, directory, "created");
    join(renamed, directory, "renamed");
    join(child, directory, "child");
    join(link, directory, "link");

    const FSEventStreamEventFlags file_flag = kFSEventStreamEventFlagItemIsFile;
    const FSEventStreamEventFlags dir_flag = kFSEventStreamEventFlagItemIsDir;
    const FSEventStreamEventFlags symlink_flag = kFSEventStreamEventFlagItemIsSymlink;
    const FSEventStreamEventFlags created_flag = kFSEventStreamEventFlagItemCreated;
    const FSEventStreamEventFlags renamed_flag = kFSEventStreamEventFlagItemRenamed;
    const FSEventStreamEventFlags removed_flag = kFSEventStreamEventFlagItemRemoved;
    enum {
        CREATED, CHILD_CREATED, OLD_NAME, NEW_NAME, REMOVED, CHILD_REMOVED,
        LINK_CREATED, LINK_REMOVED, EXCHANGED_FILE, EXCHANGED_DIRECTORY, EVENT_COUNT
    };
    struct expected_event events[] = {
        [CREATED] = { path, file_flag | created_flag, NULL },
        [CHILD_CREATED] = { child, dir_flag | created_flag, NULL },
        [OLD_NAME] = { path, file_flag | renamed_flag, NULL },
        [NEW_NAME] = { renamed, file_flag | renamed_flag, NULL },
        [REMOVED] = { renamed, file_flag | removed_flag, NULL },
        [CHILD_REMOVED] = { child, dir_flag | removed_flag, NULL },
        [LINK_CREATED] = { link, symlink_flag | created_flag, NULL },
        [LINK_REMOVED] = { link, symlink_flag | removed_flag, NULL },
        [EXCHANGED_FILE] = { child, file_flag | renamed_flag, NULL },
        [EXCHANGED_DIRECTORY] = { renamed, dir_flag | renamed_flag, NULL },
    };
    if (!file_events) {
        events[CREATED].path = directory;
        events[CREATED].flags = 0;
    }
    struct subscription state = { events, file_events ? EVENT_COUNT : 1 };
    for (size_t index = 0; index < state.count; ++index) {
        events[index].delivered = dispatch_semaphore_create(0);
        assert(events[index].delivered);
    }
    FSEventStreamContext context = { .info = &state };
    CFStringRef name = CFStringCreateWithCString(NULL, directory, kCFStringEncodingUTF8);
    assert(name);
    const void *value = name;
    CFArrayRef paths = CFArrayCreate(NULL, &value, 1, &kCFTypeArrayCallBacks);
    assert(paths);
    FSEventStreamCreateFlags flags = kFSEventStreamCreateFlagNoDefer;
    if (file_events) {
        flags |= kFSEventStreamCreateFlagFileEvents;
    }
    FSEventStreamRef stream = FSEventStreamCreate(
        NULL, on_events, &context, paths, kFSEventStreamEventIdSinceNow, 0.05, flags);
    CFRelease(paths);
    CFRelease(name);
    assert(stream);
    dispatch_queue_t queue = dispatch_queue_create("rax.fsevents.control", DISPATCH_QUEUE_SERIAL);
    assert(queue);
    FSEventStreamSetDispatchQueue(stream, queue);
    assert(FSEventStreamStart(stream));

    int file = open(path, O_CREAT | O_EXCL | O_WRONLY, 0600);
    assert(file >= 0 && close(file) == 0);
    expect_event(&events[CREATED]);
    if (file_events) {
        int base = open(directory, O_RDONLY | O_DIRECTORY);
        assert(base >= 0);
        assert(mkdirat(base, "./child", 0700) == 0);
        expect_event(&events[CHILD_CREATED]);
        assert(renameat(base, "./created", base, "./renamed") == 0);
        expect_event(&events[OLD_NAME]);
        expect_event(&events[NEW_NAME]);
        assert(renameatx_np(base, "renamed", base, "child", RENAME_SWAP) == 0);
        expect_event(&events[EXCHANGED_FILE]);
        expect_event(&events[EXCHANGED_DIRECTORY]);
        assert(renameatx_np(base, "renamed", base, "child", RENAME_SWAP) == 0);
        assert(unlinkat(base, "renamed", 0) == 0);
        expect_event(&events[REMOVED]);
        assert(unlinkat(base, "child", AT_REMOVEDIR) == 0);
        expect_event(&events[CHILD_REMOVED]);
        assert(symlinkat("absent", base, "link") == 0);
        expect_event(&events[LINK_CREATED]);
        assert(unlinkat(base, "link", 0) == 0);
        expect_event(&events[LINK_REMOVED]);
        assert(close(base) == 0);
    }

    FSEventStreamStop(stream);
    FSEventStreamInvalidate(stream);
    FSEventStreamRelease(stream);
    dispatch_sync_f(queue, NULL, finish_callbacks);
    dispatch_release(queue);
    for (size_t index = 0; index < state.count; ++index) {
        dispatch_release(events[index].delivered);
    }
    if (!file_events) {
        assert(unlink(path) == 0);
    }
    assert(rmdir(directory) == 0);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    check_changes(argv[1], true);
    check_changes(argv[1], false);
    puts("FSEvents file and directory creation delivered");
    return 0;
}
