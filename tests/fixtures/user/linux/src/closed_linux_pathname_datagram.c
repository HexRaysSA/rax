#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHECK(condition)                                                         \
    do {                                                                          \
        if (!(condition)) {                                                       \
            fprintf(stderr, "pathname datagram line %d, errno %d\n", __LINE__, errno); \
            _exit(1);                                                             \
        }                                                                         \
    } while (0)

struct address {
    struct sockaddr_un addr;
    socklen_t len;
};

static struct address pathname(const char *name)
{
    struct address result = {.addr.sun_family = AF_UNIX};
    size_t length = strlen(name);
    CHECK(length < sizeof(result.addr.sun_path));
    memcpy(result.addr.sun_path, name, length + 1);
    result.len = offsetof(struct sockaddr_un, sun_path) + length + 1;
    return result;
}

static int bind_path(int fd, const char *name)
{
    struct address address = pathname(name);
    return bind(fd, (const struct sockaddr *)&address.addr, address.len);
}

static int connect_path(int fd, const char *name)
{
    struct address address = pathname(name);
    return connect(fd, (const struct sockaddr *)&address.addr, address.len);
}

static ssize_t send_path(int fd, const char *name, const char *byte)
{
    struct address address = pathname(name);
    return sendto(fd, byte, 1, 0, (const struct sockaddr *)&address.addr, address.len);
}

static void check_name(int fd, const char *path, int peer)
{
    struct address expected = pathname(path);
    struct sockaddr_un addr = {0};
    socklen_t size = sizeof(addr);
    CHECK((peer ? getpeername(fd, (struct sockaddr *)&addr, &size)
                : getsockname(fd, (struct sockaddr *)&addr, &size)) == 0);
    CHECK(size == expected.len && memcmp(&addr, &expected.addr, size) == 0);
}

static void check_directory_type(const char *name)
{
    DIR *dir = opendir(".");
    CHECK(dir != NULL);
    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL && strcmp(name, entry->d_name) != 0) {}
    CHECK(entry && entry->d_type == DT_SOCK);
    CHECK(closedir(dir) == 0);
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    CHECK(mkdir(argv[1], 0700) == 0);
    CHECK(chdir(argv[1]) == 0);
    umask(0027);
    int server = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK, 0);
    int sender = socket(AF_UNIX, SOCK_DGRAM, 0);
    CHECK(server >= 0 && sender >= 0);

    struct address original = pathname("./server.sock");
    CHECK(bind(server, (const struct sockaddr *)&original.addr, original.len - 1) == 0);
    check_name(server, "./server.sock", 0);
    CHECK(bind_path(sender, "./server.sock") == -1 && errno == EADDRINUSE);
    CHECK(bind_path(server, "./uncreated.sock") == -1 && errno == EINVAL);
    struct stat statbuf;
    CHECK(lstat("./uncreated.sock", &statbuf) == -1 && errno == ENOENT);
    CHECK(stat("server.sock", &statbuf) == 0);
    CHECK(S_ISSOCK(statbuf.st_mode) && (statbuf.st_mode & 0777) == 0750);
    CHECK(statbuf.st_size == 0 && statbuf.st_nlink == 1);
    check_directory_type("server.sock");
    CHECK(open("server.sock", O_RDONLY) == -1 && errno == ENXIO);
    int keep = open("server.sock", O_PATH | O_CLOEXEC);
    CHECK(keep >= 0);
    ino_t inode = statbuf.st_ino;
    CHECK(link("server.sock", "alias.sock") == 0);
    CHECK(rename("server.sock", "renamed.sock") == 0);
    CHECK(symlink("renamed.sock", "via-symlink.sock") == 0);
    CHECK(stat("via-symlink.sock", &statbuf) == 0);
    CHECK(statbuf.st_ino == inode && statbuf.st_nlink == 2);
    CHECK(connect_path(sender, "alias.sock") == 0);
    check_name(sender, "./server.sock", 1);

    pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        CHECK(close(server) == 0);
        CHECK(close(sender) == 0);
        int client = socket(AF_UNIX, SOCK_DGRAM, 0);
        CHECK(client >= 0);
        CHECK(bind_path(client, "./client.sock") == 0);
        CHECK(send_path(client, "via-symlink.sock", "X") == 1);
        CHECK(close(client) == 0);
        _exit(0);
    }
    int status;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);

    struct sockaddr_un from = {0};
    socklen_t length = sizeof(from);
    char data = 0;
    CHECK(recvfrom(server, &data, 1, 0, (struct sockaddr *)&from, &length) == 1);
    struct address client = pathname("./client.sock");
    CHECK(data == 'X' && length == client.len && memcmp(&from, &client.addr, length) == 0);
    CHECK(send_path(sender, "./client.sock", "X") == -1 && errno == ECONNREFUSED);
    CHECK(unlink("client.sock") == 0);

    CHECK(unlink("renamed.sock") == 0);
    CHECK(unlink("alias.sock") == 0);
    CHECK(fstat(keep, &statbuf) == 0 && statbuf.st_ino == inode && statbuf.st_nlink == 0);
    CHECK(send_path(sender, "via-symlink.sock", "N") == -1 && errno == ENOENT);
    int replacement = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK, 0);
    CHECK(replacement >= 0 && bind_path(replacement, "alias.sock") == 0);
    CHECK(lstat("alias.sock", &statbuf) == 0 && statbuf.st_ino != inode);
    CHECK(write(sender, "A", 1) == 1);
    CHECK(send_path(sender, "alias.sock", "B") == 1);
    CHECK(read(server, &data, 1) == 1 && data == 'A');
    CHECK(read(replacement, &data, 1) == 1 && data == 'B');
    CHECK(close(server) == 0);
    CHECK(write(sender, "A", 1) == -1 && errno == ECONNREFUSED);
    CHECK(close(replacement) == 0);
    CHECK(stat("alias.sock", &statbuf) == 0 && S_ISSOCK(statbuf.st_mode));
    CHECK(connect_path(sender, "alias.sock") == -1 && errno == ECONNREFUSED);
    CHECK(unlink("alias.sock") == 0);
    CHECK(connect_path(sender, "alias.sock") == -1 && errno == ENOENT);
    CHECK(unlink("via-symlink.sock") == 0);
    CHECK(close(keep) == 0 && close(sender) == 0);

    int maximum = socket(AF_UNIX, SOCK_DGRAM, 0);
    CHECK(maximum >= 0);
    struct sockaddr_un full = {.sun_family = AF_UNIX};
    memset(full.sun_path, 's', sizeof(full.sun_path));
    CHECK(bind(maximum, (const struct sockaddr *)&full, sizeof(full)) == 0);
    struct sockaddr_storage storage = {0};
    socklen_t full_size = sizeof(storage);
    CHECK(getsockname(maximum, (struct sockaddr *)&storage, &full_size) == 0);
    CHECK(full_size == sizeof(full) + 1 && memcmp(&storage, &full, sizeof(full)) == 0);
    CHECK(((const unsigned char *)&storage)[sizeof(full)] == 0);
    char final_name[sizeof(full.sun_path) + 1] = {0};
    memcpy(final_name, full.sun_path, sizeof(full.sun_path));
    CHECK(close(maximum) == 0 && unlink(final_name) == 0);

    puts("closed Unix pathname datagrams");
    return 0;
}
