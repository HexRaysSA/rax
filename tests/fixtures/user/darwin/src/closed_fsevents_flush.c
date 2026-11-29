#include <CoreServices/CoreServices.h>
#include <assert.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

struct observed_events {
    FSEventStreamEventId first;
    FSEventStreamEventId second;
};

static void on_events(ConstFSEventStreamRef stream, void *opaque, size_t count,
                      void *raw_paths, const FSEventStreamEventFlags flags[],
                      const FSEventStreamEventId ids[]) {
    (void)stream;
    (void)flags;
    struct observed_events *events = opaque;
    const char *const *paths = raw_paths;
    for (size_t i = 0; i < count; ++i) {
        const char *name = strrchr(paths[i], '/');
        if (name && !strcmp(name + 1, "first"))
            events->first = ids[i];
        else if (name && !strcmp(name + 1, "second"))
            events->second = ids[i];
    }
}

static FSEventStreamRef start(const char *directory, struct observed_events *events) {
    CFStringRef path = CFStringCreateWithCString(NULL, directory, kCFStringEncodingUTF8);
    const void *entry = path;
    CFArrayRef paths = CFArrayCreate(NULL, &entry, 1, &kCFTypeArrayCallBacks);
    FSEventStreamContext context = {.info = events};
    FSEventStreamRef stream = FSEventStreamCreate(
        NULL, on_events, &context, paths, kFSEventStreamEventIdSinceNow, 0.05,
        kFSEventStreamCreateFlagFileEvents | kFSEventStreamCreateFlagNoDefer);
    CFRelease(paths);
    CFRelease(path);
    assert(stream);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    FSEventStreamScheduleWithRunLoop(stream, CFRunLoopGetCurrent(), kCFRunLoopDefaultMode);
#pragma clang diagnostic pop
    assert(FSEventStreamStart(stream));
    return stream;
}

static void stop(FSEventStreamRef stream) {
    FSEventStreamStop(stream);
    FSEventStreamInvalidate(stream);
    FSEventStreamRelease(stream);
}

static void join(char dst[PATH_MAX], const char *parent, const char *name) {
    int length = snprintf(dst, PATH_MAX, "%s/%s", parent, name);
    assert(length > 0 && length < PATH_MAX);
}

static void create(const char *path) {
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
    assert(fd >= 0 && close(fd) == 0);
}

int main(int argc, char **argv) {
    assert(argc == 2);
    char directory_template[PATH_MAX], base[PATH_MAX], watched[PATH_MAX], other[PATH_MAX];
    char first[PATH_MAX], second[PATH_MAX];
    int length = snprintf(directory_template, PATH_MAX, "%s.XXXXXX", argv[1]);
    assert(length > 0 && length < PATH_MAX);
    assert(mkdtemp(directory_template) && realpath(directory_template, base));
    join(watched, base, "watched");
    join(other, base, "other");
    assert(mkdir(watched, 0700) == 0 && mkdir(other, 0700) == 0);
    join(first, watched, "first");
    join(second, watched, "second");

    struct observed_events events = {0}, unrelated = {0};
    FSEventStreamRef stream = start(watched, &events);
    FSEventStreamRef empty = start(other, &unrelated);
    assert(FSEventStreamFlushAsync(stream) == 0);
    FSEventStreamFlushSync(stream);
    create(first);
    usleep(500000);
    FSEventStreamEventId token = FSEventStreamFlushAsync(stream);
    if (!token || events.first) {
        fputs("async flush did not return the pending event ID before the callback\n", stderr);
        return 1;
    }
    FSEventStreamFlushSync(stream);
    if (events.first != token) {
        fputs("sync flush returned before the first callback\n", stderr);
        return 1;
    }
    create(second);
    usleep(500000);
    FSEventStreamFlushSync(stream);
    if (events.second <= events.first) {
        fputs("sync flush returned before the second callback\n", stderr);
        return 1;
    }
    FSEventStreamFlushSync(empty);
    assert(!unrelated.first && !unrelated.second);
    stop(empty);
    stop(stream);

    assert(unlink(first) == 0 && unlink(second) == 0);
    assert(rmdir(watched) == 0 && rmdir(other) == 0 && rmdir(base) == 0);
    puts("FSEvents flush returned the stream cursor and delivered pending callbacks");
    return 0;
}
