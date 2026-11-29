#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

static void require(int condition, const char *operation) {
    if (!condition) {
        fprintf(stderr, "%s (errno %d)\n", operation, errno);
        exit(1);
    }
}

int main(void) {
    int sv[2];
    require(socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) == 0, "socketpair");
    require((fcntl(sv[0], F_GETFD) & FD_CLOEXEC) != 0 &&
            (fcntl(sv[1], F_GETFD) & FD_CLOEXEC) != 0, "close-on-exec descriptors");

    struct stat st;
    require(fstat(sv[0], &st) == 0 && S_ISSOCK(st.st_mode), "socket inode");
    struct sockaddr_un addr;
    socklen_t len = sizeof(addr);
    require(getsockname(sv[0], (struct sockaddr *)&addr, &len) == 0 &&
            len == sizeof(addr.sun_family) && addr.sun_family == AF_UNIX, "unnamed local address");
    len = sizeof(addr);
    require(getpeername(sv[0], (struct sockaddr *)&addr, &len) == 0 &&
            len == sizeof(addr.sun_family) && addr.sun_family == AF_UNIX, "unnamed peer address");

    struct ucred credentials;
    len = sizeof(credentials);
    require(getsockopt(sv[1], SOL_SOCKET, SO_PEERCRED, &credentials, &len) == 0 &&
            len == sizeof(credentials) && credentials.pid == getpid() &&
            credentials.uid == geteuid() && credentials.gid == getegid(), "guest peer credentials");

    char bytes[6] = {0};
    require(recv(sv[0], bytes, sizeof(bytes), MSG_DONTWAIT) == -1 && errno == EAGAIN,
            "empty stream returns EAGAIN without changing file status");
    require((fcntl(sv[0], F_GETFL) & O_NONBLOCK) == 0, "per-call MSG_DONTWAIT");

    pid_t child = fork();
    require(child >= 0, "fork");
    if (child == 0) {
        require(close(sv[0]) == 0, "close parent's endpoint in child");
        len = sizeof(addr);
        require(recvfrom(sv[1], bytes, 2, MSG_PEEK, (struct sockaddr *)&addr, &len) == 2 &&
                memcmp(bytes, "he", 2) == 0 && len == 0, "peek waits without consuming");
        int queued;
        require(ioctl(sv[1], FIONREAD, &queued) == 0 && queued == 5, "FIONREAD after peek");
        struct iovec inputs[2] = {{bytes, 2}, {bytes + 2, 3}};
        require(readv(sv[1], inputs, 2) == 5 && memcmp(bytes, "hello", 5) == 0,
                "readv sees parent's bytes");
        struct pollfd pfd = {sv[1], POLLIN | POLLRDHUP, 0};
        require(poll(&pfd, 1, -1) == 1 && (pfd.revents & (POLLIN | POLLRDHUP)) ==
                (POLLIN | POLLRDHUP), "peer write shutdown wakes reader");
        require(read(sv[1], bytes, 1) == 0, "EOF after half-close");
        struct iovec outputs[2] = {{bytes, 2}, {bytes + 2, 3}};
        require(writev(sv[1], outputs, 2) == 5, "reverse direction stays open");
        require(close(sv[1]) == 0, "close child's endpoint");
        _exit(0);
    }

    require(close(sv[1]) == 0, "close child's endpoint in parent");
    int epfd = epoll_create1(EPOLL_CLOEXEC);
    require(epfd >= 0, "epoll_create1");
    struct epoll_event event = {.events = EPOLLIN, .data.u64 = 42};
    require(epoll_ctl(epfd, EPOLL_CTL_ADD, sv[0], &event) == 0, "watch parent socket");
    require(send(sv[0], "hello", 5, MSG_NOSIGNAL) == 5, "send to child");
    require(shutdown(sv[0], SHUT_WR) == 0, "half-close parent writes");
    require(send(sv[0], "!", 1, MSG_NOSIGNAL) == -1 && errno == EPIPE, "write shutdown gives EPIPE");
    require(epoll_wait(epfd, &event, 1, -1) == 1 &&
            (event.events & EPOLLIN) != 0 && event.data.u64 == 42, "epoll wakes for child reply");
    require(recv(sv[0], bytes, 5, 0) == 5 && memcmp(bytes, "hello", 5) == 0,
            "read child's reply");
    require(read(sv[0], bytes, 1) == 0, "EOF after child closes");
    require(close(sv[0]) == 0 && close(epfd) == 0, "close parent descriptors");
    int status;
    require(waitpid(child, &status, 0) == child && WIFEXITED(status) &&
            WEXITSTATUS(status) == 0, "wait for child");

    require(socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0, sv) == 0, "nonblocking socketpair");
    require((fcntl(sv[0], F_GETFL) & O_NONBLOCK) != 0, "socket status flags");
    require(write(sv[0], "!", 1) == 1 && close(sv[1]) == 0, "close peer with unread data");
    int error;
    len = sizeof(error);
    require(getsockopt(sv[0], SOL_SOCKET, SO_ERROR, &error, &len) == 0 &&
            error == ECONNRESET, "peer reset from unread data");
    len = sizeof(error);
    require(getsockopt(sv[0], SOL_SOCKET, SO_ERROR, &error, &len) == 0 && error == 0,
            "SO_ERROR consumes pending reset");
    require(close(sv[0]) == 0, "close reset socket");
    require(socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0, sv) == 0, "bounded stream pair");
    char block[4096] = {0};
    size_t sent = 0, received = 0;
    for (;;) {
        ssize_t n = write(sv[0], block, sizeof(block));
        if (n == -1) {
            require(errno == EAGAIN && sent > 0, "full socket returns EAGAIN");
            break;
        }
        require(n > 0 && sent < 4 * 1024 * 1024, "socket send queue is bounded");
        sent += (size_t)n;
    }
    struct pollfd writer = {sv[0], POLLOUT, 0};
    require(poll(&writer, 1, 0) == 0, "full socket reports no room");
    while (received < sent) {
        ssize_t n = read(sv[1], block, sizeof(block));
        require(n > 0, "drain send queue");
        received += (size_t)n;
    }
    require(received == sent && poll(&writer, 1, 0) == 1 &&
            (writer.revents & POLLOUT) != 0, "draining restores writer readiness");
    require(close(sv[0]) == 0 && close(sv[1]) == 0, "close bounded pair");
    puts("Linux private Unix stream pairs passed");
    return 0;
}
