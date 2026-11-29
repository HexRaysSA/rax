#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(condition)                                                         \
    do {                                                                         \
        if (!(condition)) {                                                      \
            fprintf(stderr, "line %d: %s (errno=%d)\n", __LINE__, #condition, errno); \
            exit(1);                                                             \
        }                                                                        \
    } while (0)

static void put(int dir, const char *path, char value) {
    int fd = openat(dir, path, O_CREAT | O_WRONLY | O_EXCL, 0600);
    CHECK(fd >= 0);
    CHECK(write(fd, &value, 1) == 1);
    CHECK(close(fd) == 0);
}

static void read_beneath(int dir, const char *path, char value) {
    int fd = openat(dir, path, O_RDONLY | O_RESOLVE_BENEATH);
    CHECK(fd >= 0);
    CHECK((fcntl(fd, F_GETFL) & O_RESOLVE_BENEATH) == 0);
    char byte;
    CHECK(read(fd, &byte, 1) == 1 && byte == value);
    CHECK(close(fd) == 0);
}

static void reject(int dir, const char *path, int flags, int expected) {
    int fd = openat(dir, path, flags | O_RESOLVE_BENEATH, 0600);
    CHECK(fd == -1);
    CHECK(errno == expected);
}

int main(int argc, char **argv) {
    if (argc == 1) {
        int file = open("true", O_RDONLY | O_RESOLVE_BENEATH);
        struct stat state;
        CHECK(file >= 0 && fstat(file, &state) == 0 && S_ISREG(state.st_mode));
        CHECK(close(file) == 0);
        CHECK(open("..", O_RESOLVE_BENEATH) == -1 && errno == ENOTCAPABLE);
        puts("Darwin open beneath from installed cwd passed");
        return 0;
    }
    CHECK(argc == 2 && mkdir(argv[1], 0700) == 0 && chdir(argv[1]) == 0);
    CHECK(mkdir("anchor", 0700) == 0 && mkdir("anchor/subdir", 0700) == 0);
    put(AT_FDCWD, "outside", 'o');
    put(AT_FDCWD, "anchor/data", 'i');
    CHECK(symlink("subdir/../data", "anchor/relative") == 0);
    CHECK(symlink("../outside", "anchor/outside") == 0);
    CHECK(symlink("../anchor/data", "anchor/reentry") == 0);
    CHECK(symlink("/etc", "anchor/absolute") == 0);
    CHECK(symlink("subdir/new", "anchor/new") == 0);
    CHECK(symlink("../forbidden", "anchor/forbidden") == 0);
    CHECK(symlink("cycle", "anchor/cycle") == 0);
    int dir = open("anchor", O_SEARCH);
    CHECK(dir >= 0);
    read_beneath(dir, "data", 'i');
    read_beneath(dir, "./subdir/../data", 'i');
    read_beneath(dir, "relative", 'i');
    reject(dir, "data/../data", O_RDONLY, ENOTDIR);
    reject(dir, "../outside", O_RDONLY, ENOTCAPABLE);
    reject(dir, "../anchor/data", O_RDONLY, ENOTCAPABLE);
    reject(dir, "reentry", O_RDONLY, ENOTCAPABLE);
    reject(dir, "outside", O_RDONLY, ENOTCAPABLE);
    reject(dir, "absolute", O_RDONLY, ENOTCAPABLE);
    reject(dir, "/etc", O_RDONLY, ENOTCAPABLE);
    reject(dir, "cycle", O_RDONLY, ELOOP);
    reject(dir, "outside", O_NOFOLLOW, ELOOP);
    reject(dir, "relative", O_NOFOLLOW_ANY, ELOOP);
    reject(dir, "missing", O_RDONLY, ENOENT);
    reject(dir, "", O_RDONLY, ENOENT);
    reject(dir, "forbidden", O_CREAT | O_WRONLY, ENOTCAPABLE);
    reject(dir, "outside", O_TRUNC | O_WRONLY, ENOTCAPABLE);
    CHECK(access("forbidden", F_OK) == -1 && errno == ENOENT);
    int outside = open("outside", O_RDONLY);
    char byte;
    CHECK(outside >= 0 && read(outside, &byte, 1) == 1 && byte == 'o');
    CHECK(close(outside) == 0);

    int created = openat(dir, "new", O_RESOLVE_BENEATH | O_CREAT | O_WRONLY, 0600);
    CHECK(created >= 0 && write(created, "c", 1) == 1 && close(created) == 0);
    read_beneath(dir, "subdir/new", 'c');
    reject(dir, "new", O_CREAT | O_EXCL | O_WRONLY, EEXIST);

    CHECK(rename("anchor", "renamed") == 0);
    CHECK(mkdir("anchor", 0700) == 0);
    put(AT_FDCWD, "anchor/data", 'r');
    read_beneath(dir, "subdir/../data", 'i');
    reject(dir, "../anchor/data", O_RDONLY, ENOTCAPABLE);
    CHECK(fchdir(dir) == 0);
    read_beneath(AT_FDCWD, "relative", 'i');
    CHECK(open("..", O_RESOLVE_BENEATH) == -1 && errno == ENOTCAPABLE);
    CHECK(close(dir) == 0);

    puts("Darwin open beneath passed");
    return 0;
}
