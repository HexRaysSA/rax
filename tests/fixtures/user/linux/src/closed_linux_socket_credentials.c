#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <sched.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

static void passcred(int fd, int enable)
{
    assert(setsockopt(fd, SOL_SOCKET, SO_PASSCRED, &enable, sizeof(enable)) == 0);
    int value = -1;
    socklen_t length = sizeof(value);
    assert(getsockopt(fd, SOL_SOCKET, SO_PASSCRED, &value, &length) == 0);
    assert(length == sizeof(value) && value == enable);
}

static ssize_t send_cred(int fd, char data, struct ucred credentials)
{
    union {
        struct cmsghdr alignment;
        char bytes[CMSG_SPACE(sizeof(struct ucred))];
    } control = {0};
    struct iovec iov = {&data, 1};
    struct msghdr message = {
        .msg_iov = &iov,
        .msg_iovlen = 1,
        .msg_control = control.bytes,
        .msg_controllen = sizeof(control.bytes),
    };
    struct cmsghdr *header = CMSG_FIRSTHDR(&message);
    header->cmsg_level = SOL_SOCKET;
    header->cmsg_type = SCM_CREDENTIALS;
    header->cmsg_len = CMSG_LEN(sizeof(credentials));
    memcpy(CMSG_DATA(header), &credentials, sizeof(credentials));
    return sendmsg(fd, &message, 0);
}

static void receive(int fd, const char *expected, size_t requested, int flags,
                    const struct ucred *credentials, size_t control_size)
{
    union {
        struct cmsghdr alignment;
        unsigned char bytes[CMSG_SPACE(sizeof(struct ucred))];
    } control;
    memset(control.bytes, 0x71, sizeof(control.bytes));
    char data[8] = {0};
    assert(requested <= sizeof(data));
    struct iovec iov = {data, requested};
    struct msghdr message = {
        .msg_iov = &iov,
        .msg_iovlen = 1,
        .msg_control = control_size ? control.bytes : NULL,
        .msg_controllen = control_size,
    };
    assert(recvmsg(fd, &message, flags) == (ssize_t) strlen(expected));
    assert(memcmp(data, expected, strlen(expected)) == 0);
    if (!credentials) {
        assert(message.msg_flags == 0 && message.msg_controllen == 0);
        return;
    }
    const size_t length = CMSG_LEN(sizeof(*credentials));
    if (control_size == 0) {
        assert(message.msg_flags == MSG_CTRUNC && message.msg_controllen == 0);
        return;
    }
    assert(message.msg_flags == (control_size < length ? MSG_CTRUNC : 0));
    assert(message.msg_controllen == control_size);
    const struct cmsghdr *header = CMSG_FIRSTHDR(&message);
    assert(header && header->cmsg_level == SOL_SOCKET && header->cmsg_type == SCM_CREDENTIALS);
    assert(header->cmsg_len == (control_size < length ? control_size : length));
    assert(memcmp(CMSG_DATA(header), credentials, header->cmsg_len - CMSG_LEN(0)) == 0);
    for (size_t padding = length; padding < sizeof(control.bytes); ++padding)
        assert(control.bytes[padding] == 0x71);
}

static void kind_round_trip(int kind)
{
    int sockets[2];
    assert(socketpair(AF_UNIX, kind, 0, sockets) == 0);
    int tx = sockets[0], rx = sockets[1];
    struct ucred self = {.pid = getpid(), .uid = getuid(), .gid = getgid()};
    const struct ucred unknown = {.pid = 0, .uid = 65534, .gid = 65534};
    const struct ucred eof = {0};
    const size_t space = CMSG_SPACE(sizeof(self));
    struct ucred peer;
    socklen_t peer_length = sizeof(peer);
    assert(getsockopt(rx, SOL_SOCKET, SO_PEERCRED, &peer, &peer_length) == 0);
    assert(peer_length == sizeof(peer) && peer.pid == self.pid);
    assert(peer.uid == geteuid() && peer.gid == getegid());

    assert(write(tx, "a", 1) == 1);
    passcred(rx, 1);
    receive(rx, "a", 1, 0, &unknown, space);
    assert(write(tx, "b", 1) == 1);
    if (kind == SOCK_STREAM)
        receive(rx, "", 0, 0, &self, space);
    receive(rx, "b", 1, MSG_PEEK, &self, space);
    receive(rx, "b", 1, 0, &self, space);

    passcred(rx, 0);
    passcred(tx, 1);
    assert(write(tx, "c", 1) == 1);
    passcred(rx, 1);
    receive(rx, "c", 1, 0, &self, space);
    passcred(tx, 0);

    assert(write(tx, "d", 1) == 1);
    receive(rx, "d", 1, 0, &self, CMSG_LEN(sizeof(self.pid)));
    assert(write(tx, "e", 1) == 1);
    receive(rx, "e", 1, 0, &self, 0);

    passcred(rx, 0);
    assert(send_cred(tx, 'f', self) == 1);
    passcred(rx, 1);
    receive(rx, "f", 1, 0, &self, space);
    passcred(rx, 0);
    assert(send_cred(tx, 'g', self) == 1);
    receive(rx, "g", 1, 0, NULL, space);
    passcred(rx, 1);

    struct ucred invalid = self;
    invalid.uid = (uid_t) -1;
    assert(send_cred(tx, 'x', invalid) == -1 && errno == EINVAL);

    struct iovec parts[] = {{.iov_base = "hi", .iov_len = 2}, {.iov_base = "-", .iov_len = 1}};
    assert(writev(tx, parts, 2) == 3);
    pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
        assert(write(tx, "child", 5) == 5);
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    struct ucred child_cred = self;
    child_cred.pid = child;
    // MSG_WAITALL on a stream stops at the first change in credentials.
    receive(rx, "hi-", 8, MSG_WAITALL, &self, space);
    receive(rx, "child", 5, MSG_WAITALL, &child_cred, space);

    if (kind != SOCK_STREAM) {
        assert(send(tx, "", 0, 0) == 0);
        receive(rx, "", 0, 0, &self, space);
    }
    if (kind != SOCK_DGRAM) {
        assert(shutdown(tx, SHUT_WR) == 0);
        receive(rx, "", 1, 0, kind == SOCK_STREAM ? &eof : NULL, space);
    }
    assert(close(tx) == 0);
    assert(close(rx) == 0);
}

static void check_autobind(int kind)
{
    int sockets[2];
    assert(socketpair(AF_UNIX, kind, 0, sockets) == 0);
    int tx = sockets[0], rx = sockets[1];
    struct sockaddr_un name;
    socklen_t length = sizeof(name);
    assert(getsockname(tx, (struct sockaddr *)&name, &length) == 0);
    assert(length == sizeof(name.sun_family) && name.sun_family == AF_UNIX);
    passcred(tx, 1);
    assert(write(tx, "a", 1) == 1);

    length = sizeof(name);
    assert(getsockname(tx, (struct sockaddr *)&name, &length) == 0);
    if (kind == SOCK_STREAM) {
        assert(length == sizeof(name.sun_family));
    } else {
        assert(length == sizeof(name.sun_family) + 6);
        assert(name.sun_family == AF_UNIX && name.sun_path[0] == 0);
        for (size_t i = 1; i <= 5; ++i)
            assert(strchr("0123456789abcdef", name.sun_path[i]) && name.sun_path[i] != 0);
    }

    struct sockaddr_un peer;
    socklen_t peer_length = sizeof(peer);
    assert(getpeername(rx, (struct sockaddr *)&peer, &peer_length) == 0);
    assert(peer_length == length && memcmp(&peer, &name, length) == 0);

    char data;
    struct iovec iov = {&data, 1};
    struct msghdr message = {
        .msg_name = &peer,
        .msg_namelen = sizeof(peer),
        .msg_iov = &iov,
        .msg_iovlen = 1,
    };
    assert(recvmsg(rx, &message, MSG_PEEK) == 1 && data == 'a');
    if (kind == SOCK_STREAM) {
        assert(message.msg_namelen == 0);
    } else {
        assert(message.msg_namelen == length && memcmp(&peer, &name, length) == 0);
    }
    peer_length = sizeof(peer.sun_family);
    assert(recvfrom(rx, &data, 1, 0, (struct sockaddr *)&peer, &peer_length) == 1 && data == 'a');
    assert(peer_length == (kind == SOCK_STREAM ? 0 : length));
    assert(close(tx) == 0 && close(rx) == 0);
}

static void waitall_sender_change(int passcred_before, int passcred_after)
{
    int sockets[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    int tx = sockets[0], rx = sockets[1];
    passcred(rx, passcred_before);
    struct ucred sender = {.pid = getpid(), .uid = getuid(), .gid = getgid()};
    assert(write(tx, "a", 1) == 1);
    pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
        int available = -1;
        for (int attempt = 0; attempt < 4096; ++attempt) {
            assert(ioctl(rx, FIONREAD, &available) == 0);
            if (available == 0)
                break;
            assert(sched_yield() == 0);
        }
        assert(available == 0);
        passcred(rx, passcred_after);
        assert(write(tx, "b", 1) == 1);
        _exit(0);
    }
    const size_t space = CMSG_SPACE(sizeof(sender));
    if (passcred_before) {
        receive(rx, "a", 2, MSG_WAITALL, passcred_after ? &sender : NULL, space);
        sender.pid = child;
        receive(rx, "b", 1, MSG_WAITALL, passcred_after ? &sender : NULL, space);
    } else {
        sender.pid = child;
        receive(rx, "ab", 2, MSG_WAITALL, &sender, space);
    }
    int status;
    assert(waitpid(child, &status, 0) == child);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    assert(close(tx) == 0 && close(rx) == 0);
}

int main(void)
{
    kind_round_trip(SOCK_STREAM);
    kind_round_trip(SOCK_DGRAM);
    kind_round_trip(SOCK_SEQPACKET);
    check_autobind(SOCK_STREAM);
    check_autobind(SOCK_DGRAM);
    check_autobind(SOCK_SEQPACKET);
    waitall_sender_change(1, 1);
    waitall_sender_change(1, 0);
    waitall_sender_change(0, 1);
    puts("Linux private Unix credentials passed");
    return 0;
}
