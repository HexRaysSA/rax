/* Compare guest Unix descriptor passing with the installed Linux kernel. */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(condition) do {                                                    \
    if (!(condition)) {                                                          \
        fprintf(stderr, "line %d: %s\n", __LINE__, #condition);                    \
        exit(1);                                                                 \
    }                                                                            \
} while (0)

union control {
    struct cmsghdr align;
    unsigned char data[CMSG_SPACE(sizeof(struct ucred)) + CMSG_SPACE(2 * sizeof(int))];
};

static void send_rights(int fd, const char *bytes, size_t count, int first, int second)
{
    union control control = {0};
    struct iovec payload = { (void *)bytes, count };
    unsigned len = (second < 0 ? 1 : 2) * sizeof(int);
    struct msghdr msg = {
        .msg_iov = &payload, .msg_iovlen = 1,
        .msg_control = control.data, .msg_controllen = CMSG_SPACE(len),
    };
    struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(len);
    int descriptors[] = {first, second};
    memcpy(CMSG_DATA(cmsg), descriptors, len);
    CHECK(sendmsg(fd, &msg, 0) == (ssize_t)count);
}

static int get_fd(struct cmsghdr *cmsg)
{
    CHECK(cmsg && cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS);
    CHECK(cmsg->cmsg_len == CMSG_LEN(sizeof(int)));
    int fd;
    memcpy(&fd, CMSG_DATA(cmsg), sizeof(fd));
    return fd;
}

static void stream(void)
{
    int endpoints[2], pipe_fds[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, endpoints) == 0);
    CHECK(pipe2(pipe_fds, O_CLOEXEC) == 0);
    CHECK(write(endpoints[0], "a", 1) == 1);
    send_rights(endpoints[0], "BC", 2, pipe_fds[1], -1);
    CHECK(close(pipe_fds[1]) == 0);
    CHECK(write(endpoints[0], "d", 1) == 1);

    union control control;
    char bytes[8];
    struct iovec payload = {bytes, sizeof(bytes)};
    struct msghdr msg = {
        .msg_iov = &payload, .msg_iovlen = 1,
        .msg_control = control.data, .msg_controllen = sizeof(control.data),
    };
    CHECK(recvmsg(endpoints[1], &msg, MSG_PEEK | MSG_CMSG_CLOEXEC) == 3);
    CHECK(memcmp(bytes, "aBC", 3) == 0);
    int peek = get_fd(CMSG_FIRSTHDR(&msg));
    CHECK(fcntl(peek, F_GETFD) == FD_CLOEXEC);

    payload.iov_len = 2;
    msg.msg_controllen = sizeof(control.data);
    CHECK(recvmsg(endpoints[1], &msg, MSG_WAITALL) == 2);
    CHECK(memcmp(bytes, "aB", 2) == 0);
    int received = get_fd(CMSG_FIRSTHDR(&msg));
    CHECK(received != peek && fcntl(received, F_GETFD) == 0);
    CHECK(fcntl(peek, F_SETFL, O_NONBLOCK) == 0);
    CHECK((fcntl(received, F_GETFL) & O_NONBLOCK) != 0);
    CHECK(write(received, "y", 1) == 1);
    CHECK(close(received) == 0);
    CHECK(write(peek, "z", 1) == 1);
    CHECK(close(peek) == 0);
    CHECK(read(pipe_fds[0], bytes, sizeof(bytes)) == 2 && memcmp(bytes, "yz", 2) == 0);
    CHECK(read(pipe_fds[0], bytes, sizeof(bytes)) == 0);

    payload.iov_len = sizeof(bytes);
    msg.msg_controllen = sizeof(control.data);
    CHECK(recvmsg(endpoints[1], &msg, MSG_DONTWAIT) == 2);
    CHECK(memcmp(bytes, "Cd", 2) == 0 && msg.msg_controllen == 0);
    close(pipe_fds[0]);
    close(endpoints[0]);
    close(endpoints[1]);
}

static void packet(int kind)
{
    int endpoints[2], pipe_fds[2], extra_pipe[2], enabled = 1;
    CHECK(socketpair(AF_UNIX, kind, 0, endpoints) == 0);
    CHECK(setsockopt(endpoints[1], SOL_SOCKET, SO_PASSCRED, &enabled, sizeof(enabled)) == 0);
    CHECK(pipe(pipe_fds) == 0 && pipe(extra_pipe) == 0);
    pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        close(endpoints[1]);
        close(pipe_fds[0]);
        close(extra_pipe[0]);
        send_rights(endpoints[0], "", 0, pipe_fds[1], extra_pipe[1]);
        _exit(0);
    }
    close(endpoints[0]);
    close(pipe_fds[1]);
    close(extra_pipe[1]);
    int status;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);

    union control control;
    // An unpadded rights header fits exactly one descriptor on both ABIs.
    struct msghdr msg = {
        .msg_control = control.data,
        .msg_controllen = CMSG_SPACE(sizeof(struct ucred)) + CMSG_LEN(sizeof(int)),
    };
    CHECK(recvmsg(endpoints[1], &msg, MSG_DONTWAIT) == 0);
    CHECK((msg.msg_flags & MSG_CTRUNC) != 0);
    struct cmsghdr *credentials = CMSG_FIRSTHDR(&msg);
    CHECK(credentials && credentials->cmsg_type == SCM_CREDENTIALS);
    struct ucred identity;
    memcpy(&identity, CMSG_DATA(credentials), sizeof(identity));
    CHECK(identity.pid == child && identity.uid == getuid() && identity.gid == getgid());
    CHECK(msg.msg_controllen == CMSG_SPACE(sizeof(struct ucred)) + CMSG_LEN(sizeof(int)));
    // The last rights header deliberately has no alignment padding.
    int received = get_fd((struct cmsghdr *)(control.data + CMSG_SPACE(sizeof(struct ucred))));
    CHECK(write(received, "w", 1) == 1);
    close(received);
    char byte;
    CHECK(read(pipe_fds[0], &byte, 1) == 1 && byte == 'w');
    CHECK(read(pipe_fds[0], &byte, 1) == 0);
    CHECK(read(extra_pipe[0], &byte, 1) == 0);
    close(endpoints[1]);
    close(pipe_fds[0]);
    close(extra_pipe[0]);
}

int main(void)
{
    stream();
    packet(SOCK_DGRAM);
    packet(SOCK_SEQPACKET);
    puts("closed Unix descriptor passing");
    return 0;
}
