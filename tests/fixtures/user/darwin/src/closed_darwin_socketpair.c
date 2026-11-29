#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(condition)                                                        \
    do {                                                                        \
        if (!(condition)) {                                                     \
            fprintf(stderr, "line %d: %s (errno=%d)\n", __LINE__, #condition, errno); \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

static void expect_events(int fd, short events, short expected, int timeout) {
    struct pollfd request = { .fd = fd, .events = events };
    CHECK(poll(&request, 1, timeout) == (expected != 0));
    CHECK(request.revents == expected);
}

static void descriptor_errors(void) {
    int pair[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    int first = pair[0];
    int second = pair[1];
    CHECK(close(first) == 0 && close(second) == 0);
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 1, pair) == -1 && errno == EPROTONOSUPPORT);
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, (int *)(uintptr_t)1) == -1 && errno == EFAULT);

    struct rlimit original;
    CHECK(getrlimit(RLIMIT_NOFILE, &original) == 0);
    struct rlimit limited = { .rlim_cur = (rlim_t)second, .rlim_max = original.rlim_max };
    CHECK(setrlimit(RLIMIT_NOFILE, &limited) == 0);
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == -1 && errno == EMFILE);
    CHECK(setrlimit(RLIMIT_NOFILE, &original) == 0);

    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    CHECK(pair[0] == first && pair[1] == second);
    CHECK(shutdown(first, 3) == -1 && errno == EINVAL);
    CHECK(close(first) == 0 && close(second) == 0);
    CHECK(shutdown(first, SHUT_WR) == -1 && errno == EBADF);
}

static void buffer_and_shutdown(void) {
    int pair[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    int duplicate = dup(pair[0]);
    CHECK(duplicate >= 0);
    CHECK(fcntl(duplicate, F_SETFL, O_NONBLOCK) == 0);
    CHECK((fcntl(pair[0], F_GETFL) & (O_NONBLOCK | O_ACCMODE)) == (O_NONBLOCK | O_RDWR));
    CHECK(close(duplicate) == 0);

    char data[16384] = {0};
    expect_events(pair[0], POLLIN | POLLOUT, POLLOUT, 0);
    CHECK(read(pair[0], data, 1) == -1 && errno == EAGAIN);
    CHECK(write(pair[0], data, sizeof(data)) == 8192);
    CHECK(write(pair[0], data, 1) == -1 && errno == EAGAIN);

    struct stat state;
    CHECK(fstat(pair[1], &state) == 0);
    CHECK(S_ISSOCK(state.st_mode) && state.st_size == 8192 && state.st_blocks == 0);
    int available;
    CHECK(ioctl(pair[1], FIONREAD, &available) == 0 && available == 8192);
    CHECK(read(pair[1], data, 2047) == 2047);
    expect_events(pair[0], POLLOUT, 0, 0);
    CHECK(read(pair[1], data, 1) == 1);
    expect_events(pair[0], POLLOUT, POLLOUT, 0);

    CHECK(shutdown(pair[0], SHUT_WR) == 0);
    expect_events(pair[1], POLLIN, POLLIN | POLLHUP, 0);
    CHECK(read(pair[1], data, sizeof(data)) == 6144);
    CHECK(read(pair[1], data, sizeof(data)) == 0);
    CHECK(write(pair[1], "a", 1) == 1 && read(pair[0], data, 1) == 1 && data[0] == 'a');
    CHECK(shutdown(pair[0], SHUT_RD) == 0);
    CHECK(fcntl(pair[1], F_SETFL, O_NONBLOCK) == 0);
    CHECK(write(pair[1], data, sizeof(data)) == sizeof(data));
    expect_events(pair[1], POLLOUT, 0, 0);
    CHECK(read(pair[0], data, 1) == 0);
    CHECK(close(pair[0]) == 0);
    expect_events(pair[1], POLLOUT, POLLHUP, 0);
    CHECK(signal(SIGPIPE, SIG_IGN) != SIG_ERR);
    CHECK(write(pair[1], data, 1) == -1 && errno == EPIPE);
    CHECK(close(pair[1]) == 0);
}

static void fork_exchange(void) {
    int pair[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        CHECK(close(pair[0]) == 0);
        char left[2], right[3];
        struct iovec read_vectors[2] = {
            { .iov_base = left, .iov_len = sizeof(left) },
            { .iov_base = right, .iov_len = sizeof(right) },
        };
        CHECK(readv(pair[1], read_vectors, 2) == 5);
        CHECK(memcmp(left, "he", 2) == 0 && memcmp(right, "llo", 3) == 0);
        CHECK(write(pair[1], "ok", 2) == 2);
        char acknowledgement;
        CHECK(read(pair[1], &acknowledgement, 1) == 1 && acknowledgement == '!');
        _exit(0);
    }
    CHECK(close(pair[1]) == 0);
    char left[] = "he", right[] = "llo", reply[2];
    struct iovec write_vectors[2] = {
        { .iov_base = left, .iov_len = sizeof(left) - 1 },
        { .iov_base = right, .iov_len = sizeof(right) - 1 },
    };
    CHECK(writev(pair[0], write_vectors, 2) == 5);
    expect_events(pair[0], POLLIN, POLLIN, 10000);
    CHECK(read(pair[0], reply, sizeof(reply)) == sizeof(reply) && memcmp(reply, "ok", 2) == 0);
    CHECK(write(pair[0], "!", 1) == 1);
    int status;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(read(pair[0], reply, sizeof(reply)) == 0);
    CHECK(close(pair[0]) == 0);
}

int main(void) {
    descriptor_errors();
    buffer_and_shutdown();
    fork_exchange();
    puts("Darwin Unix stream socketpair passed");
    return 0;
}
