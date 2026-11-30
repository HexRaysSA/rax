#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(condition)                                                         \
    do {                                                                          \
        if (!(condition)) {                                                       \
            fprintf(stderr, "abstract datagram line %d, errno %d\n", __LINE__, errno); \
            _exit(1);                                                             \
        }                                                                         \
    } while (0)

static const struct sockaddr_un server = {AF_UNIX, "\0rax-installed\0server"};
static const struct sockaddr_un client = {AF_UNIX, "\0rax-installed\0client"};
enum { name_len = offsetof(struct sockaddr_un, sun_path) + sizeof("\0rax-installed\0server") - 1 };

static void send_descriptor(int socket)
{
    int pipe_fds[2];
    CHECK(pipe(pipe_fds) == 0);
    CHECK(write(pipe_fds[1], "R", 1) == 1);
    struct iovec vector = { .iov_base = (void *)"F", .iov_len = 1 };
    union { struct cmsghdr align; char bytes[CMSG_SPACE(sizeof(int))]; } control = {0};
    struct msghdr message = {
        .msg_name = (void *)&server, .msg_namelen = name_len,
        .msg_iov = &vector, .msg_iovlen = 1,
        .msg_control = control.bytes, .msg_controllen = sizeof(control.bytes),
    };
    struct cmsghdr *header = CMSG_FIRSTHDR(&message);
    header->cmsg_level = SOL_SOCKET;
    header->cmsg_type = SCM_RIGHTS;
    header->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(header), pipe_fds, sizeof(int));
    CHECK(sendmsg(socket, &message, 0) == 1);
    CHECK(close(pipe_fds[0]) == 0);
    CHECK(close(pipe_fds[1]) == 0);
}

static void receive_descriptor(int socket)
{
    char value = 0;
    struct iovec vector = { .iov_base = &value, .iov_len = 1 };
    union { struct cmsghdr align; char bytes[CMSG_SPACE(sizeof(int))]; } control = {0};
    struct msghdr message = {
        .msg_iov = &vector, .msg_iovlen = 1,
        .msg_control = control.bytes, .msg_controllen = sizeof(control.bytes),
    };
    CHECK(recvmsg(socket, &message, MSG_CMSG_CLOEXEC) == 1 && value == 'F');
    struct cmsghdr *header = CMSG_FIRSTHDR(&message);
    CHECK(header && header->cmsg_level == SOL_SOCKET && header->cmsg_type == SCM_RIGHTS);
    CHECK(header->cmsg_len == CMSG_LEN(sizeof(int)));
    int fd;
    memcpy(&fd, CMSG_DATA(header), sizeof(fd));
    CHECK(fcntl(fd, F_GETFD) == FD_CLOEXEC);
    CHECK(read(fd, &value, 1) == 1 && value == 'R');
    CHECK(close(fd) == 0);
}

int main(void)
{
    int receiver = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    CHECK(receiver >= 0);
    CHECK(bind(receiver, (const struct sockaddr *)&server, name_len) == 0);
    int other = socket(AF_UNIX, SOCK_DGRAM, 0);
    CHECK(other >= 0);
    CHECK(bind(other, (const struct sockaddr *)&server, name_len) == -1 && errno == EADDRINUSE);
    CHECK(bind(other, (const struct sockaddr *)&server, name_len - 1) == 0);
    CHECK(close(other) == 0);

    other = socket(AF_UNIX, SOCK_DGRAM, 0);
    CHECK(other >= 0);
    const int passcred = 1;
    CHECK(setsockopt(other, SOL_SOCKET, SO_PASSCRED, &passcred, sizeof(passcred)) == 0);
    CHECK(connect(other, (const struct sockaddr *)&server, name_len) == 0);
    struct sockaddr_un autobound = {0};
    socklen_t auto_size = sizeof(autobound);
    CHECK(getsockname(other, (struct sockaddr *)&autobound, &auto_size) == 0);
    CHECK(auto_size == offsetof(struct sockaddr_un, sun_path) + 6);
    CHECK(autobound.sun_family == AF_UNIX && autobound.sun_path[0] == '\0');
    CHECK(close(other) == 0);

    other = socket(AF_UNIX, SOCK_DGRAM, 0);
    CHECK(other >= 0);
    CHECK(sendto(other, "D", 1, 0, (const struct sockaddr *)&server, name_len) == 1);
    CHECK(bind(other, (const struct sockaddr *)&client, name_len) == 0);
    CHECK(close(other) == 0);
    struct sockaddr_un sender = {0};
    socklen_t size = sizeof(sender);
    char value = 0;
    CHECK(recvfrom(receiver, &value, 1, 0, (struct sockaddr *)&sender, &size) == 1);
    CHECK(value == 'D' && size == name_len && memcmp(&sender, &client, size) == 0);

    pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        CHECK(close(receiver) == 0);
        int sender = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK, 0);
        CHECK(sender >= 0);
        CHECK(bind(sender, (const struct sockaddr *)&client, name_len) == 0);
        struct iovec vector = { .iov_base = (void *)"Q", .iov_len = 1 };
        struct msghdr message = {
            .msg_name = (void *)&server, .msg_namelen = name_len,
            .msg_iov = &vector, .msg_iovlen = 1,
        };
        CHECK(sendmsg(sender, &message, 0) == 1);
        struct pollfd response = { .fd = sender, .events = POLLIN };
        CHECK(poll(&response, 1, -1) == 1 && response.revents == POLLIN);
        char value = 0;
        CHECK(read(sender, &value, 1) == 1 && value == 'A');
        send_descriptor(sender);
        CHECK(close(sender) == 0);
        _exit(0);
    }

    size = sizeof(sender);
    CHECK(recvfrom(receiver, &value, 1, 0, (struct sockaddr *)&sender, &size) == 1);
    CHECK(value == 'Q' && size == name_len && memcmp(&sender, &client, size) == 0);
    CHECK(connect(receiver, (struct sockaddr *)&sender, size) == 0);
    size = sizeof(sender);
    CHECK(getpeername(receiver, (struct sockaddr *)&sender, &size) == 0);
    CHECK(size == name_len && memcmp(&sender, &client, size) == 0);
    CHECK(write(receiver, "A", 1) == 1);
    receive_descriptor(receiver);
    int status;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(write(receiver, "A", 1) == -1 && errno == ECONNREFUSED);
    CHECK(getpeername(receiver, (struct sockaddr *)&sender, &size) == -1 && errno == ENOTCONN);

    other = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK, 0);
    CHECK(other >= 0);
    CHECK(bind(other, (const struct sockaddr *)&client, name_len) == 0);
    CHECK(connect(other, (const struct sockaddr *)&server, name_len) == 0);
    // The native receive queue limit can vary with the host's sysctl.
    int queued = 0;
    ssize_t written;
    do {
        written = write(other, "B", 1);
        if (written == 1)
            queued++;
    } while (written == 1 && queued < 65536);
    CHECK(queued > 0 && written == -1 && errno == EAGAIN);
    struct pollfd pressure = { .fd = other, .events = POLLOUT };
    CHECK(poll(&pressure, 1, 0) == 0);
    int epoll = epoll_create1(EPOLL_CLOEXEC);
    CHECK(epoll >= 0);
    struct epoll_event event = { .events = EPOLLOUT | EPOLLET, .data.u64 = 17 };
    CHECK(epoll_ctl(epoll, EPOLL_CTL_ADD, other, &event) == 0);
    CHECK(epoll_wait(epoll, &event, 1, 0) == 0);
    struct iovec vector = { .iov_base = &value, .iov_len = 1 };
    struct msghdr message = { .msg_name = &sender, .msg_namelen = sizeof(sender),
                              .msg_iov = &vector, .msg_iovlen = 1 };
    int ready;
    do {
        CHECK(queued-- > 0);
        message.msg_namelen = sizeof(sender);
        CHECK(recvmsg(receiver, &message, 0) == 1 && value == 'B');
        CHECK(message.msg_namelen == name_len && memcmp(&sender, &client, name_len) == 0);
        ready = poll(&pressure, 1, 0);
    } while (ready == 0);
    CHECK(ready == 1 && pressure.revents == POLLOUT);
    CHECK(epoll_wait(epoll, &event, 1, 0) == 1 && event.events == EPOLLOUT && event.data.u64 == 17);
    CHECK(epoll_wait(epoll, &event, 1, 0) == 0);
    CHECK(close(epoll) == 0);
    CHECK(write(other, "B", 1) == 1);

    const struct sockaddr unspecified = { .sa_family = AF_UNSPEC };
    CHECK(connect(other, &unspecified, sizeof(unspecified.sa_family)) == 0);
    CHECK(write(other, "B", 1) == -1 && errno == ENOTCONN);
    CHECK(close(other) == 0);
    CHECK(close(receiver) == 0);
    puts("closed Unix abstract datagrams");
    return 0;
}
