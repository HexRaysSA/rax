#include <CoreServices/CoreServices.h>
#include <assert.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static dispatch_queue_t queue;
static dispatch_semaphore_t ready;
static FSEventStreamEventId cursor;
static unsigned phase;
static unsigned progress;

static void on_events(ConstFSEventStreamRef stream, void *context, size_t count,
                      void *names, const FSEventStreamEventFlags flags[],
                      const FSEventStreamEventId ids[]) {
    (void)stream;
    (void)context;
    char **paths = names;
    for (size_t i = 0; i < count; ++i) {
        const char *name = strrchr(paths[i], '/');
        name = name ? name + 1 : paths[i];
        if (phase == 1 && !strcmp(name, "anchor")) {
            assert(ids[i] != 0 && ids[i] != kFSEventStreamEventIdSinceNow);
            cursor = ids[i];
            dispatch_semaphore_signal(ready);
        }
        if (phase == 2 && !strcmp(name, "outside-watch")) {
            dispatch_semaphore_signal(ready);
        }
        if (phase == 3 && !strcmp(name, "replayed")) {
            assert(ids[i] > cursor && progress == 0);
            assert(flags[i] & kFSEventStreamEventFlagItemCreated);
            progress = 1;
        }
        if (phase == 3 && flags[i] & kFSEventStreamEventFlagHistoryDone) {
            assert(progress == 1);
            progress = 2;
            dispatch_semaphore_signal(ready);
        }
        if (phase == 3 && !strcmp(name, "live")) {
            assert(ids[i] > cursor && progress == 2);
            assert(flags[i] & kFSEventStreamEventFlagItemCreated);
            progress = 3;
            dispatch_semaphore_signal(ready);
        }
        if (phase == 3 && (!strcmp(name, "outside-watch") || !strcmp(name, "anchor")))
            abort();
    }
}

static FSEventStreamRef start(const char *dir, FSEventStreamEventId since) {
    CFStringRef path = CFStringCreateWithCString(NULL, dir, kCFStringEncodingUTF8);
    const void *entry = path;
    CFArrayRef paths = CFArrayCreate(NULL, &entry, 1, &kCFTypeArrayCallBacks);
    FSEventStreamRef stream = FSEventStreamCreate(
        NULL, on_events, NULL, paths, since, 0.05,
        kFSEventStreamCreateFlagFileEvents | kFSEventStreamCreateFlagNoDefer);
    assert(stream);
    CFRelease(paths);
    CFRelease(path);
    FSEventStreamSetDispatchQueue(stream, queue);
    if (!FSEventStreamStart(stream)) {
        fputs(since == kFSEventStreamEventIdSinceNow ? "live stream registration failed\n"
                                                   : "historical stream registration failed\n",
              stderr);
        exit(1);
    }
    return stream;
}

static void stop(FSEventStreamRef stream) {
    FSEventStreamStop(stream);
    FSEventStreamInvalidate(stream);
    FSEventStreamRelease(stream);
    dispatch_sync(queue, ^{});
}

static void wait_for_event(void) {
    assert(dispatch_semaphore_wait(ready, dispatch_time(DISPATCH_TIME_NOW, 6000000000)) == 0);
}

static void join(char output[PATH_MAX], const char *base, const char *name) {
    assert(snprintf(output, PATH_MAX, "%s/%s", base, name) < PATH_MAX);
}

static void create(const char *path) {
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
    assert(fd >= 0 && close(fd) == 0);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    setvbuf(stdout, NULL, _IONBF, 0);
    char directory_template[PATH_MAX];
    char base[PATH_MAX], watched[PATH_MAX], outside[PATH_MAX];
    char anchor[PATH_MAX], replay[PATH_MAX], outside_event[PATH_MAX], live[PATH_MAX];
    int length = snprintf(directory_template, sizeof(directory_template), "%s.XXXXXX", argv[1]);
    assert(length > 0 && length < (int)sizeof(directory_template));
    assert(mkdtemp(directory_template) && realpath(directory_template, base));
    join(watched, base, "watched");
    join(outside, base, "watched-other");
    assert(mkdir(watched, 0700) == 0 && mkdir(outside, 0700) == 0);
    join(anchor, watched, "anchor");
    join(replay, watched, "replayed");
    join(outside_event, outside, "outside-watch");
    join(live, watched, "live");
    queue = dispatch_queue_create("rax.history.probe", DISPATCH_QUEUE_SERIAL);
    ready = dispatch_semaphore_create(0);

    phase = 1;
    FSEventStreamRef initial = start(watched, kFSEventStreamEventIdSinceNow);
    create(anchor);
    wait_for_event();
    stop(initial);

    phase = 2;
    create(replay);
    FSEventStreamRef control = start(outside, kFSEventStreamEventIdSinceNow);
    create(outside_event);
    wait_for_event();
    stop(control);
    usleep(250000);

    phase = 3;
    FSEventStreamRef resumed = start(watched, cursor);
    wait_for_event();
    create(live);
    wait_for_event();
    stop(resumed);

    dispatch_release(ready);
    dispatch_release(queue);
    assert(unlink(anchor) == 0 && unlink(replay) == 0 && unlink(live) == 0);
    assert(unlink(outside_event) == 0);
    assert(rmdir(watched) == 0 && rmdir(outside) == 0 && rmdir(base) == 0);
    puts("FSEvents replay, history completion, and live delivery matched");
    return 0;
}
