#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static const char proc_exe[] = "/proc/self/exe";

static void require(int ok, const char *operation) {
    if (!ok) {
        fprintf(stderr, "%s (errno %d)\n", operation, errno);
        exit(1);
    }
}

static void path(char *output, const char *root, const char *name) {
    int size = snprintf(output, PATH_MAX, "%s/%s", root, name);
    require(size > 0 && size < PATH_MAX, "build fixture path");
}

static void check_link(const char *expected) {
    char buffer[PATH_MAX + 16];
    memset(buffer, 0xa5, sizeof(buffer));
    ssize_t length = readlink(proc_exe, buffer, sizeof(buffer));
    require(length == (ssize_t)strlen(expected) &&
            !memcmp(buffer, expected, (size_t)length) && (unsigned char)buffer[length] == 0xa5,
            "proc executable link and write extent");
    length = readlink("/proc/thread-self/exe", buffer, 7);
    require(length == 7 && !memcmp(buffer, expected, 7), "read truncated thread executable link");
}

static struct stat check_inode(const char *alias, nlink_t links) {
    struct stat real, proc, link, opened;
    require(stat(proc_exe, &proc) == 0 && S_ISREG(proc.st_mode) && proc.st_nlink == links,
            "stat retains executable inode");
    require(lstat(proc_exe, &link) == 0 && S_ISLNK(link.st_mode) && link.st_size == 0,
            "lstat describes the magic link");
    if (alias != NULL) {
        require(stat(alias, &real) == 0 && real.st_dev == proc.st_dev && real.st_ino == proc.st_ino,
                "proc executable is the same inode as a surviving alias");
    }
    int fd = open(proc_exe, O_RDONLY | O_CLOEXEC);
    require(fd >= 0 && fstat(fd, &opened) == 0 &&
            opened.st_dev == proc.st_dev && opened.st_ino == proc.st_ino,
            "open follows retained executable inode");
    char signature[4];
    require(read(fd, signature, sizeof(signature)) == sizeof(signature) &&
            !memcmp(signature, "\177ELF", sizeof(signature)) && close(fd) == 0,
            "read executable bytes through proc");
    errno = 0;
    require(open(proc_exe, O_WRONLY) == -1 && errno == ETXTBSY, "executing image rejects writes");
    errno = 0;
    require(open(proc_exe, O_RDONLY | O_NOFOLLOW) == -1 && errno == ELOOP,
            "nofollow rejects the magic link");
    return proc;
}

static void copy_executable(const char *output) {
    int from = open(proc_exe, O_RDONLY | O_CLOEXEC);
    int to = open(output, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0700);
    require(from >= 0 && to >= 0, "open executable and its workspace copy");
    char buffer[4096];
    ssize_t length;
    while ((length = read(from, buffer, sizeof(buffer))) > 0) {
        ssize_t done = 0;
        while (done < length) {
            ssize_t written = write(to, buffer + done, (size_t)(length - done));
            require(written > 0, "copy image bytes");
            done += written;
        }
    }
    require(length == 0 && close(from) == 0 && close(to) == 0, "close executable copy");
}

int main(int argc, char **argv) {
    if (argc == 1) {
        const char *workspace = getenv("RAX_LINUX_PROC_EXE_WORKSPACE");
        char root[PATH_MAX], image[PATH_MAX], launch[PATH_MAX], hard[PATH_MAX];
        require(workspace != NULL, "fixture workspace");
        path(root, workspace, "proc-exe.XXXXXX");
        require(mkdtemp(root) != NULL, "create fixture directory");
        path(image, root, "image");
        path(launch, root, "launch");
        path(hard, root, "hard");
        copy_executable(image);
        require(symlink("image", launch) == 0 && link(image, hard) == 0, "create executable aliases");
        execl(launch, launch, "mutable", root, (char *)NULL);
        require(0, "launch mutable executable");
    }

    require(argc == 3, "fixture arguments");
    char hard[PATH_MAX], moved[PATH_MAX], deleted[PATH_MAX + 16];
    path(hard, argv[2], "hard");
    path(moved, argv[2], "moved");
    int count = snprintf(deleted, sizeof(deleted), "%s (deleted)", moved);
    require(count > 0 && (size_t)count < sizeof(deleted), "build deleted path");
    if (!strcmp(argv[1], "reexec")) {
        check_link(deleted);
        check_inode(hard, 1);
        return 42;
    }

    char image[PATH_MAX], launch[PATH_MAX];
    path(image, argv[2], "image");
    path(launch, argv[2], "launch");
    check_link(image);
    check_inode(hard, 2);
    require(rename(image, moved) == 0, "rename executing image");
    check_link(moved);
    check_inode(hard, 2);
    require(unlink(moved) == 0, "unlink the loaded alias");
    int replacement = open(moved, O_WRONLY | O_CREAT | O_EXCL, 0600);
    require(replacement >= 0 && close(replacement) == 0, "replace the old pathname");
    check_link(deleted);
    struct stat old = check_inode(hard, 1), other;
    require(stat(moved, &other) == 0 && old.st_ino != other.st_ino, "replacement is a different inode");

    pid_t child = fork();
    require(child >= 0, "fork with the renamed executable");
    if (child == 0) {
        check_link(deleted);
        check_inode(hard, 1);
        execl(proc_exe, proc_exe, "reexec", argv[2], (char *)NULL);
        require(0, "exec retained inode");
    }
    int status;
    require(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 42,
            "fork and re-exec preserve identity");
    require(unlink(hard) == 0, "remove the last link");
    check_link(deleted);
    check_inode(NULL, 0);
    require(unlink(launch) == 0 && unlink(moved) == 0 && rmdir(argv[2]) == 0, "remove fixture directory");
    puts("proc executable retains its inode across rename, unlink, fork and exec");
    return 0;
}
