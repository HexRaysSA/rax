#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

static void packet_headers(int kind) {
    int sv[2];
    require(socketpair(AF_UNIX, kind, 0, sv) == 0, "create a packet pair");
    struct iovec outgoing[] = {{(void *)"ab", 2}, {NULL, 0}, {(void *)"cdef", 4}};
    struct msghdr send_header = {.msg_iov = outgoing, .msg_iovlen = 3, .msg_flags = ~0U};
    require(sendmsg(sv[0], &send_header, MSG_NOSIGNAL) == 6, "send one gathered packet");

    char data[4] = {0};
    struct iovec incoming[] = {{data, 1}, {data + 1, 2}};
    struct sockaddr_un name;
    memset(&name, 0x19, sizeof(name));
    unsigned char control[64];
    memset(control, 0x4b, sizeof(control));
    struct msghdr receive_header = {
        .msg_name = &name, .msg_namelen = sizeof(name),
        .msg_iov = incoming, .msg_iovlen = 2,
        .msg_control = control, .msg_controllen = sizeof(control), .msg_flags = ~0U,
    };
    require(recvmsg(sv[1], &receive_header, MSG_PEEK | MSG_TRUNC | MSG_CMSG_CLOEXEC) == 6,
            "peek and report complete packet length");
    require(memcmp(data, "abc", 3) == 0 && receive_header.msg_flags == (MSG_TRUNC | MSG_CMSG_CLOEXEC),
            "scatter the prefix and return output flags");
    require(receive_header.msg_namelen == 0 && receive_header.msg_controllen == 0 &&
            ((const unsigned char *)&name)[0] == 0x19 && control[0] == 0x4b,
            "return empty sender and control lengths without touching their buffers");

    receive_header.msg_name = NULL;
    receive_header.msg_namelen = 41;
    require(recvmsg(sv[1], &receive_header, 0) == 3 &&
            receive_header.msg_flags == MSG_TRUNC && receive_header.msg_namelen == 41,
            "short receive consumes the packet and writes MSG_TRUNC");
    require(recvmsg(sv[1], &receive_header, MSG_DONTWAIT) == -1 && errno == EAGAIN,
            "per-call nonblocking receive after discarding the tail");
    require(receive_header.msg_flags == MSG_TRUNC, "failed receive leaves output fields untouched");

    send_header.msg_iov = NULL;
    send_header.msg_iovlen = 0;
    receive_header.msg_iov = NULL;
    receive_header.msg_iovlen = 0;
    require(sendmsg(sv[0], &send_header, 0) == 0, "send a zero-length packet");
    require(recvmsg(sv[1], &receive_header, 0) == 0 && receive_header.msg_flags == 0,
            "receive a zero-length packet");
    require(recvmsg(sv[1], &receive_header, MSG_DONTWAIT) == -1 && errno == EAGAIN,
            "empty packet was dequeued");
    require(close(sv[0]) == 0 && close(sv[1]) == 0, "close packet pair");
}

static void stream_headers(void) {
    int sv[2];
    require(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "create a stream pair");
    struct iovec outgoing[] = {{(void *)"abc", 3}, {(void *)"d", 1}};
    struct msghdr send_header = {.msg_iov = outgoing, .msg_iovlen = 2};
    require(sendmsg(sv[0], &send_header, 0) == 4, "gather bytes into the stream");
    char data[5];
    struct iovec incoming[] = {{data, 2}, {data + 2, 3}};
    struct msghdr receive_header = {.msg_iov = incoming, .msg_iovlen = 2};
    require(recvmsg(sv[1], &receive_header, MSG_WAITALL | MSG_PEEK | MSG_TRUNC) == 4 &&
            receive_header.msg_flags == 0 && memcmp(data, "abcd", 4) == 0,
            "stream peek uses currently queued bytes");
    require(recvmsg(sv[1], &receive_header, MSG_WAITALL | MSG_DONTWAIT) == 4 &&
            memcmp(data, "abcd", 4) == 0, "per-call nonblocking wait-all returns available bytes");

    enum { first = 139000, second = 161000, length = first + second };
    char *sent = malloc(length);
    char *received = malloc(length);
    require(sent != NULL && received != NULL, "allocate stream vectors");
    memset(sent, 'x', first);
    memset(sent + first, 'y', second);

    pid_t child = fork();
    require(child >= 0, "fork stream receiver");
    if (child == 0) {
        require(close(sv[0]) == 0, "close writer in receiver");
        struct iovec fields[] = {{received, 7}, {received + 7, length - 7}};
        struct msghdr msg = {.msg_iov = fields, .msg_iovlen = 2};
        require(recvmsg(sv[1], &msg, MSG_WAITALL) == length &&
                memcmp(sent, received, length) == 0, "wait-all spans private stream backpressure");
        require(recvmsg(sv[1], &msg, MSG_WAITALL) == 0, "stream EOF terminates wait-all");
        _exit(0);
    }
    require(close(sv[1]) == 0, "close reader in sender");
    struct iovec fields[] = {{sent, first}, {sent + first, second}};
    struct msghdr msg = {.msg_iov = fields, .msg_iovlen = 2};
    require(sendmsg(sv[0], &msg, MSG_NOSIGNAL) == length, "resume a send beyond socket capacity");
    require(shutdown(sv[0], SHUT_WR) == 0 && close(sv[0]) == 0, "signal EOF to receiver");
    int status;
    require(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "reap stream receiver");
    free(received);
    free(sent);
}

int main(void) {
    packet_headers(SOCK_DGRAM);
    packet_headers(SOCK_SEQPACKET);
    stream_headers();
    puts("Linux private Unix message I/O passed");
    return 0;
}
