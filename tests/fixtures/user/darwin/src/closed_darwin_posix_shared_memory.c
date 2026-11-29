#include <errno.h>
#include <fcntl.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

static char owner_name[32];
static int owner_linked;

static void cleanup(void) {
    if (owner_linked)
        shm_unlink(owner_name);
}

static void require(int condition, const char *operation) {
    if (!condition) {
        fprintf(stderr, "%s: errno=%d\n", operation, errno);
        exit(1);
    }
}

static void wait_ok(pid_t child) {
    int status;
    require(child > 0 && waitpid(child, &status, 0) == child &&
            WIFEXITED(status) && WEXITSTATUS(status) == 0, "waitpid");
}

static void reopen_and_write(const char *name, char before, char after) {
    int fd = shm_open(name, O_RDWR, 0);
    require(fd >= 0, "child shm_open");
    char *map = mmap(NULL, 1, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    require(map != MAP_FAILED && map[0] == before, "child mmap");
    map[0] = after;
    require(munmap(map, 1) == 0 && close(fd) == 0, "child close");
}

int main(int argc, char **argv) {
    if (argc == 4 && strcmp(argv[1], "--child") == 0) {
        int parent_fd = atoi(argv[3]);
        require(fcntl(parent_fd, F_GETFD) == -1 && errno == EBADF,
                "child close on exec");
        reopen_and_write(argv[2], 'B', 'C');
        return 0;
    }

    require(snprintf(owner_name, sizeof(owner_name), "/rax-shm-%ld", (long)getpid()) > 0,
            "object name");
    require(atexit(cleanup) == 0, "atexit");
    require(shm_open("", O_RDONLY, 0) == -1 && errno == EINVAL, "empty name");
    require(shm_open("01234567890123456789012345678901", O_RDONLY, 0) == -1 &&
            errno == ENAMETOOLONG, "long name");
    mode_t old_mask = umask(077);
    int fd = shm_open(owner_name, O_CREAT | O_EXCL | O_RDWR, 0640);
    require(fd >= 0, "shm_open");
    owner_linked = 1;
    umask(old_mask);
    require(fcntl(fd, F_GETFD) == FD_CLOEXEC, "close on exec");
    require(shm_open(owner_name, O_CREAT | O_EXCL | O_RDWR, 0600) == -1 &&
            errno == EEXIST, "exclusive open");

    struct stat st;
    require(fstat(fd, &st) == 0 && st.st_size == 0 && st.st_mode == 0640 &&
            st.st_uid == geteuid() && st.st_gid == getegid() && st.st_ino == 0 &&
            st.st_dev == 0 && st.st_nlink == 0, "initial metadata");
    require(mmap(NULL, 1, PROT_READ, MAP_SHARED, fd, 0) == MAP_FAILED &&
            errno == EINVAL, "map before sizing");
    require(fcntl(fd, F_GETFL) == O_RDWR, "access mode");
    require(fcntl(fd, F_SETFL, O_NONBLOCK) == -1 && errno == ENOTTY &&
            fcntl(fd, F_GETFL) == (O_RDWR | O_NONBLOCK), "status flags");
    char byte = 0;
    struct iovec vector = {&byte, 1};
    require(read(fd, &byte, 1) == -1 && errno == ENXIO, "read");
    require(write(fd, &byte, 1) == -1 && errno == ENXIO, "write");
    require(pread(fd, &byte, 1, 0) == -1 && errno == ESPIPE, "pread");
    require(pwrite(fd, &byte, 1, 0) == -1 && errno == ESPIPE, "pwrite");
    require(readv(fd, &vector, 1) == -1 && errno == ENXIO, "readv");
    require(writev(fd, &vector, 1) == -1 && errno == ENXIO, "writev");
    require(lseek(fd, 0, SEEK_SET) == -1 && errno == ESPIPE, "seek");
    require(fsync(fd) == -1 && errno == EINVAL, "sync");
    int ro = shm_open(owner_name, O_RDONLY, 0);
    require(ro >= 0 && ftruncate(ro, 1) == 0, "first truncate via readonly");
    long page = sysconf(_SC_PAGESIZE);
    require(fstat(fd, &st) == 0 && st.st_size == page, "rounded size");
    require(ftruncate(fd, 2) == -1 && errno == EINVAL, "second truncate");
    require(shm_open(owner_name, O_RDWR | O_TRUNC, 0) == -1 && errno == EINVAL,
            "truncate on reopen");
    require(mmap(NULL, 1, PROT_READ | PROT_WRITE, MAP_SHARED, ro, 0) == MAP_FAILED &&
            errno == EPERM, "readonly descriptor");
    require(mmap(NULL, 1, PROT_READ, MAP_PRIVATE, fd, 0) == MAP_FAILED &&
            errno == EINVAL, "private map");
    require(mmap(NULL, 1, PROT_READ, MAP_SHARED, fd, page) == MAP_FAILED &&
            errno == EINVAL, "map beyond object");

    char *map = mmap(NULL, 1, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    const char *observe = mmap(NULL, 1, PROT_READ, MAP_SHARED, ro, 0);
    require(map != MAP_FAILED && observe != MAP_FAILED && map[0] == 0 && observe[0] == 0,
            "zeroed shared map");
    require(mprotect((void *)observe, 1, PROT_READ | PROT_WRITE) == -1,
            "readonly maximum protection");
    map[0] = 'A';
    pid_t child = fork();
    require(child >= 0, "fork");
    if (child == 0) {
        owner_linked = 0;
        reopen_and_write(owner_name, 'A', 'B');
        require(map[0] == 'B', "fork inherited mapping");
        _exit(0);
    }
    wait_ok(child);
    require(observe[0] == 'B', "parent shared view");

    int high_fd = fcntl(fd, F_DUPFD_CLOEXEC, 64);
    require(high_fd >= 64, "dup close on exec");
    char fd_text[24];
    require(snprintf(fd_text, sizeof(fd_text), "%d", high_fd) > 0, "format fd");
    char *child_argv[] = {argv[0], "--child", owner_name, fd_text, NULL};
    char *child_env[] = {NULL};
    require(posix_spawn(&child, argv[0], NULL, NULL, child_argv, child_env) == 0,
            "posix_spawn");
    wait_ok(child);
    require(observe[0] == 'C', "spawned child shared view");
    require(close(high_fd) == 0 && close(ro) == 0 && close(fd) == 0, "close old descriptors");
    require(shm_unlink(owner_name) == 0, "unlink");
    owner_linked = 0;
    require(shm_open(owner_name, O_RDONLY, 0) == -1 && errno == ENOENT, "removed name");

    int new_fd = shm_open(owner_name, O_CREAT | O_EXCL | O_RDWR, 0600);
    require(new_fd >= 0, "recreate");
    owner_linked = 1;
    require(ftruncate(new_fd, 1) == 0, "size replacement");
    char *replacement = mmap(NULL, 1, PROT_READ | PROT_WRITE, MAP_SHARED, new_fd, 0);
    require(replacement != MAP_FAILED && replacement[0] == 0 && observe[0] == 'C',
            "old mapping survives name reuse");
    replacement[0] = 'N';
    require(map[0] == 'C', "replacement isolation");
    require(munmap(map, 1) == 0 && munmap((void *)observe, 1) == 0 &&
            munmap(replacement, 1) == 0 && close(new_fd) == 0, "release mappings");
    require(shm_unlink(owner_name) == 0, "unlink replacement");
    owner_linked = 0;
    puts("Darwin POSIX shared memory passed");
    return 0;
}
