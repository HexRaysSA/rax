#include <CoreServices/CoreServices.h>
#include <assert.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <sys/wait.h>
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

enum content_operation {
    DESCRIPTOR_WRITE,
    RENAMED_WRITE,
    LINKED_WRITE,
    TRUNCATE_DESCRIPTOR,
    TRUNCATE_PATH,
    TRUNCATE_OPEN,
    PROCESS_EXIT,
    UNLINKED_WRITE,
    CONTENT_OPERATION_COUNT,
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

static void expect_quiet(const struct expected_event *event) {
    if (!dispatch_semaphore_wait(event->delivered,
                                 dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC / 5))) {
        fprintf(stderr, "premature FSEvents flags %#x on %s\n", event->flags, event->path);
        exit(EXIT_FAILURE);
    }
}

static int create_open(const char *path) {
    int file = open(path, O_CREAT | O_EXCL | O_RDWR, 0600);
    assert(file >= 0);
    return file;
}

static void join(char path[PATH_MAX], const char *directory, const char *leaf) {
    int length = snprintf(path, PATH_MAX, "%s/%s", directory, leaf);
    assert(length > 0 && length < PATH_MAX);
}

static void check_file_contents(const char *directory, struct expected_event *events) {
    // The open description is shared by dup(), and a failed or zero-byte
    // write does not mark it as written.
    const char *ordinary = events[DESCRIPTOR_WRITE].path;
    int file = create_open(ordinary);
    int duplicate = dup(file);
    assert(duplicate >= 0);
    int readonly = open(ordinary, O_RDONLY);
    assert(readonly >= 0);
    assert(pwrite(readonly, "a", 1, 0) == -1 && errno == EBADF && close(readonly) == 0);
    assert(pwrite(file, "", 0, 0) == 0);
    expect_quiet(&events[DESCRIPTOR_WRITE]);
    assert(pwrite(file, "a", 1, 0) == 1 && close(file) == 0);
    expect_quiet(&events[DESCRIPTOR_WRITE]);
    assert(close(duplicate) == 0);
    expect_event(&events[DESCRIPTOR_WRITE]);

    // A close after rename reports the current namespace entry and every
    // live alias, even though the open file was reached by its former name.
    char old_path[PATH_MAX];
    join(old_path, directory, "write-before-move");
    file = create_open(old_path);
    const char *name = events[RENAMED_WRITE].path;
    const char *alias = events[LINKED_WRITE].path;
    assert(link(old_path, alias) == 0);
    assert(writev(file, (struct iovec[]){{ "b", 1 }, { "c", 1 }}, 2) == 2);
    assert(rename(old_path, name) == 0 && close(file) == 0);
    expect_event(&events[RENAMED_WRITE]);
    expect_event(&events[LINKED_WRITE]);

    const char *by_descriptor = events[TRUNCATE_DESCRIPTOR].path;
    file = open(by_descriptor, O_RDWR);
    assert(file >= 0 && ftruncate(file, 32) == 0);
    expect_event(&events[TRUNCATE_DESCRIPTOR]);
    struct stat info;
    assert(fstat(file, &info) == 0 && info.st_size == 32 && close(file) == 0);

    const char *by_path = events[TRUNCATE_PATH].path;
    assert(truncate(by_path, 48) == 0);
    expect_event(&events[TRUNCATE_PATH]);
    assert(stat(by_path, &info) == 0 && info.st_size == 48);

    const char *open_target = events[TRUNCATE_OPEN].path;
    file = open(open_target, O_WRONLY | O_TRUNC);
    assert(file >= 0);
    expect_event(&events[TRUNCATE_OPEN]);
    assert(fstat(file, &info) == 0 && info.st_size == 0 && close(file) == 0);

    const char *on_exit = events[PROCESS_EXIT].path;
    pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
        file = create_open(on_exit);
        _exit(write(file, "d", 1) != 1);
    }
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    expect_event(&events[PROCESS_EXIT]);

    const char *unlinked = events[UNLINKED_WRITE].path;
    file = create_open(unlinked);
    assert(unlink(unlinked) == 0);
    int replacement = create_open(unlinked);
    assert(write(file, "e", 1) == 1 && close(file) == 0);
    expect_event(&events[UNLINKED_WRITE]);
    assert(fstat(replacement, &info) == 0 && info.st_size == 0 && close(replacement) == 0);
    assert(unlink(unlinked) == 0);

    assert(unlink(ordinary) == 0 && unlink(name) == 0 && unlink(alias) == 0);
    assert(unlink(by_descriptor) == 0 && unlink(by_path) == 0 && unlink(open_target) == 0);
    assert(unlink(on_exit) == 0);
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
    const FSEventStreamEventFlags content = file_flag | kFSEventStreamEventFlagItemModified;
    const FSEventStreamEventFlags hardlink = content | kFSEventStreamEventFlagItemIsHardlink;
    const FSEventStreamEventFlags truncated = file_flag | kFSEventStreamEventFlagItemInodeMetaMod;
    const char *const content_names[CONTENT_OPERATION_COUNT] = {
        [DESCRIPTOR_WRITE] = "written",
        [RENAMED_WRITE] = "write-after-move",
        [LINKED_WRITE] = "alias",
        [TRUNCATE_DESCRIPTOR] = "ftruncate",
        [TRUNCATE_PATH] = "truncate",
        [TRUNCATE_OPEN] = "open-trunc",
        [PROCESS_EXIT] = "exit-close",
        [UNLINKED_WRITE] = "written-after-unlink",
    };
    char content_paths[CONTENT_OPERATION_COUNT][PATH_MAX];
    for (size_t index = 0; index < CONTENT_OPERATION_COUNT; ++index) {
        join(content_paths[index], directory, content_names[index]);
    }
    enum {
        CREATED, CHILD_CREATED, OLD_NAME, NEW_NAME, REMOVED, CHILD_REMOVED,
        LINK_CREATED, LINK_REMOVED, EXCHANGED_FILE, EXCHANGED_DIRECTORY, CONTENT_BEGIN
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
        [CONTENT_BEGIN + DESCRIPTOR_WRITE] = { content_paths[DESCRIPTOR_WRITE], content, NULL },
        [CONTENT_BEGIN + RENAMED_WRITE] = { content_paths[RENAMED_WRITE], hardlink, NULL },
        [CONTENT_BEGIN + LINKED_WRITE] = { content_paths[LINKED_WRITE], hardlink, NULL },
        [CONTENT_BEGIN + TRUNCATE_DESCRIPTOR] = { content_paths[TRUNCATE_DESCRIPTOR], truncated, NULL },
        [CONTENT_BEGIN + TRUNCATE_PATH] = { content_paths[TRUNCATE_PATH], truncated, NULL },
        [CONTENT_BEGIN + TRUNCATE_OPEN] = { content_paths[TRUNCATE_OPEN], truncated, NULL },
        [CONTENT_BEGIN + PROCESS_EXIT] = { content_paths[PROCESS_EXIT], content, NULL },
        [CONTENT_BEGIN + UNLINKED_WRITE] = { content_paths[UNLINKED_WRITE], content | removed_flag, NULL },
    };
    if (file_events) {
        for (size_t index = TRUNCATE_DESCRIPTOR; index <= TRUNCATE_OPEN; ++index) {
            int file = create_open(content_paths[index]);
            assert(write(file, "data", 4) == 4 && close(file) == 0);
        }
        // Allow the daemon to consume the creation records before asking for
        // new events. Each truncate must modify a previously existing item.
        usleep(400000);
    }
    if (!file_events) {
        events[CREATED].path = directory;
        events[CREATED].flags = 0;
    }
    struct subscription state = { events, file_events ? sizeof(events) / sizeof(events[0]) : 1 };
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
        check_file_contents(directory, &events[CONTENT_BEGIN]);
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
