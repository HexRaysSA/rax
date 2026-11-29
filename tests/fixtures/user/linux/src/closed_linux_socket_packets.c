#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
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

static volatile sig_atomic_t sigpipes;

static void caught_sigpipe(int signal_number) {
    (void)signal_number;
    sigpipes++;
}

static void records(int kind) {
    int sv[2];
    require(socketpair(AF_UNIX, kind | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, sv) == 0,
            "create packet pair");
    int type;
    socklen_t len = sizeof(type);
    int expected_type = kind == SOCK_RAW ? SOCK_DGRAM : kind;
    require(getsockopt(sv[0], SOL_SOCKET, SO_TYPE, &type, &len) == 0 &&
            len == sizeof(type) && type == expected_type, "packet SO_TYPE");

    char bytes[8] = {0};
    const struct iovec output[2] = {{(void *)"ab", 2}, {(void *)"cde", 3}};
    require(writev(sv[0], output, 2) == 5, "gather a single outgoing record");
    require(send(sv[0], "xyz", 3, MSG_EOR) == 3, "send second record");
    int queued;
    require(ioctl(sv[1], FIONREAD, &queued) == 0 &&
            queued == (type == SOCK_SEQPACKET ? 8 : 5), "packet FIONREAD");
    struct sockaddr_un peer;
    len = sizeof(peer);
    require(recvfrom(sv[1], bytes, 2, MSG_PEEK | MSG_TRUNC,
                    (struct sockaddr *)&peer, &len) == 5 &&
            memcmp(bytes, "ab", 2) == 0 && len == 0, "peek reports original length, no sender address");
    struct iovec input[2] = {{bytes, 1}, {bytes + 1, 2}};
    require(readv(sv[1], input, 2) == 3 && memcmp(bytes, "abc", 3) == 0,
            "short readv scatters only the first record");
    require(ioctl(sv[1], FIONREAD, &queued) == 0 && queued == 3,
            "short read discards the first record's tail");
    require(recv(sv[1], NULL, 0, MSG_TRUNC) == 3, "zero-size recv consumes second record");
    require(recv(sv[1], bytes, sizeof(bytes), 0) == -1 && errno == EAGAIN, "empty queue");

    const struct iovec empty = {NULL, 0};
    require(writev(sv[0], &empty, 1) == 0, "empty writev succeeds");
    require(recv(sv[1], bytes, 1, 0) == -1 && errno == EAGAIN, "empty writev sends nothing");

    int epfd = epoll_create1(EPOLL_CLOEXEC);
    require(epfd >= 0, "create packet epoll");
    struct epoll_event event = {.events = EPOLLIN | EPOLLET, .data.u64 = 42};
    require(epoll_ctl(epfd, EPOLL_CTL_ADD, sv[1], &event) == 0, "watch packet endpoint");
    require(write(sv[0], "", 0) == 0, "write a zero-length record");
    require(ioctl(sv[1], FIONREAD, &queued) == 0 && queued == 0, "zero-length record FIONREAD");
    require(epoll_wait(epfd, &event, 1, 0) == 1 &&
            (event.events & EPOLLIN) != 0 && event.data.u64 == 42, "empty record wakes epoll");
    require(read(sv[1], bytes, 0) == 0, "zero-size read succeeds");
    require(read(sv[1], bytes, 1) == 0, "nonzero-size read consumes empty record");
    require(recv(sv[1], bytes, 1, 0) == -1 && errno == EAGAIN, "empty record was consumed");
    require(close(epfd) == 0, "close packet epoll");

    char *invalid = mmap(NULL, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    require(invalid != MAP_FAILED, "map inaccessible iovec");
    const struct iovec fault[2] = {{(void *)"ab", 2}, {invalid, 1}};
    require(writev(sv[0], fault, 2) == -1 && errno == EFAULT, "faulted gather sends nothing");
    require(recv(sv[1], bytes, 1, 0) == -1 && errno == EAGAIN, "faulted gather queue is empty");
    require(send(sv[0], "abc", 3, 0) == 3, "send record for inaccessible receive");
    require(recv(sv[1], invalid, 1, 0) == -1 && errno == EFAULT, "faulted receive reports EFAULT");
    require(recv(sv[1], bytes, 1, 0) == -1 && errno == EAGAIN, "faulted receive consumed record");
    require(munmap(invalid, 4096) == 0, "unmap inaccessible iovec");

    int sndbuf;
    len = sizeof(sndbuf);
    require(getsockopt(sv[0], SOL_SOCKET, SO_SNDBUF, &sndbuf, &len) == 0 && sndbuf > 32,
            "packet send buffer");
    char *large = calloc(1, (size_t)sndbuf);
    require(large != NULL, "allocate oversize packet");
    require(send(sv[0], large, (size_t)sndbuf, 0) == -1 && errno == EMSGSIZE,
            "oversize packet fails atomically");
    free(large);

    require(shutdown(sv[0], SHUT_WR) == 0, "packet write shutdown");
    require(write(sv[0], "!", 1) == -1 && errno == EPIPE && sigpipes == 0,
            "packet EPIPE raises no SIGPIPE");
    struct pollfd poll_read = {sv[1], POLLIN | POLLRDHUP, 0};
    if (type == SOCK_SEQPACKET) {
        require(poll(&poll_read, 1, 0) == 1 &&
                (poll_read.revents & (POLLIN | POLLRDHUP)) == (POLLIN | POLLRDHUP),
                "sequenced packet half-close makes peer readable");
        require(recv(sv[1], bytes, 1, 0) == 0, "sequenced packet EOF");
    } else {
        require(poll(&poll_read, 1, 0) == 0, "datagram write shutdown stays local");
        require(recv(sv[1], bytes, 1, 0) == -1 && errno == EAGAIN,
                "datagram peer still receives normally");
        require(shutdown(sv[1], SHUT_RD) == 0, "datagram read shutdown");
        require(poll(&poll_read, 1, 0) == 1 && (poll_read.revents & POLLRDHUP) != 0,
                "datagram read shutdown is locally visible");
        require(recv(sv[1], bytes, 1, 0) == -1 && errno == EAGAIN,
                "nonblocking datagram recv after read shutdown");
    }
    require(close(sv[0]) == 0 && close(sv[1]) == 0, "close packet pair");

    require(socketpair(AF_UNIX, kind | SOCK_NONBLOCK, 0, sv) == 0, "bounded packet pair");
    char block[4096] = {0};
    int count = 0;
    for (;;) {
        ssize_t n = send(sv[0], block, sizeof(block), 0);
        if (n == -1) {
            require(errno == EAGAIN && count > 0, "bounded packet queue returns EAGAIN");
            break;
        }
        require(n == sizeof(block) && ++count <= 1024, "backpressure never writes a partial record");
    }
    while (count-- > 0) {
        require(recv(sv[1], block, sizeof(block), 0) == sizeof(block), "drain one whole record");
    }
    require(recv(sv[1], block, sizeof(block), 0) == -1 && errno == EAGAIN, "no partial record queued");
    require(send(sv[0], block, sizeof(block), 0) == sizeof(block), "draining restores send capacity");
    require(close(sv[0]) == 0 && close(sv[1]) == 0, "close bounded packet pair");
}

static void datagram_peer_close(void) {
    int sv[2];
    require(socketpair(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK, AF_UNIX, sv) == 0, "datagram protocol");
    require(close(sv[1]) == 0, "close datagram peer");
    char byte;
    require(recv(sv[0], &byte, 1, 0) == -1 && errno == EAGAIN, "datagram close does not signal EOF");
    require(send(sv[0], "!", 1, 0) == -1 && errno == ECONNREFUSED, "first send after peer close");
    require(send(sv[0], "!", 1, 0) == -1 && errno == ENOTCONN, "later send after peer close");
    struct sockaddr_un peer;
    socklen_t len = sizeof(peer);
    require(getpeername(sv[0], (struct sockaddr *)&peer, &len) == -1 && errno == ENOTCONN,
            "dead datagram peer is detached");
    require(close(sv[0]) == 0, "close detached datagram endpoint");
}

static void fork_exchange(void) {
    int sv[2];
    require(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sv) == 0, "blocking packet pair");
    pid_t child = fork();
    require(child >= 0, "fork packet reader");
    if (child == 0) {
        require(close(sv[0]) == 0, "close parent's endpoint in packet reader");
        char bytes[5];
        require(recv(sv[1], bytes, sizeof(bytes), 0) == 5 && memcmp(bytes, "child", 5) == 0,
                "blocking recv wakes for parent's record");
        require(send(sv[1], "parent", 6, 0) == 6, "reply from child");
        _exit(0);
    }
    require(close(sv[1]) == 0, "close child's endpoint in packet writer");
    require(send(sv[0], "child", 5, 0) == 5, "send a packet across fork");
    char bytes[6];
    require(recv(sv[0], bytes, sizeof(bytes), 0) == 6 && memcmp(bytes, "parent", 6) == 0,
            "receive child's packet");
    int status;
    require(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "reap packet reader");
    require(close(sv[0]) == 0, "close blocking packet endpoint");
}

int main(void) {
    require(signal(SIGPIPE, caught_sigpipe) != SIG_ERR, "record SIGPIPE");
    records(SOCK_DGRAM);
    records(SOCK_SEQPACKET);
    records(SOCK_RAW);
    datagram_peer_close();
    fork_exchange();
    puts("Linux private Unix packet pairs passed");
    return 0;
}
