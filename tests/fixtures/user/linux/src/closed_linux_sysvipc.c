#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/msg.h>
#include <sys/sem.h>
#include <sys/shm.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

#define REQUIRE(condition)                                                       \
    do {                                                                         \
        if (!(condition)) {                                                      \
            fprintf(stderr, "line %d: %s failed (errno %d)\n", __LINE__,          \
                    #condition, errno);                                          \
            _exit(1);                                                            \
        }                                                                        \
    } while (0)

static const char *const names[] = {"msg", "sem", "shm"};
static const char *const headers[] = {
    "       key      msqid perms      cbytes       qnum lspid lrpid"
    "   uid   gid  cuid  cgid      stime      rtime      ctime\n",
    "       key      semid perms      nsems"
    "   uid   gid  cuid  cgid      otime      ctime\n",
    "       key      shmid perms                  size  cpid  lpid nattch"
    "   uid   gid  cuid  cgid      atime      dtime      ctime"
    "                   rss                  swap\n",
};

static void check_entries(void)
{
    DIR *proc = opendir("/proc");
    REQUIRE(proc);
    ino_t directory_inode = 0;
    for (struct dirent *entry; (entry = readdir(proc));) {
        if (strcmp(entry->d_name, "sysvipc") == 0) {
            REQUIRE(entry->d_type == DT_DIR);
            directory_inode = entry->d_ino;
        }
    }
    REQUIRE(directory_inode);
    REQUIRE(closedir(proc) == 0);

    DIR *directory = opendir("/proc/sysvipc");
    REQUIRE(directory);
    struct stat status;
    REQUIRE(fstat(dirfd(directory), &status) == 0);
    REQUIRE(status.st_ino == directory_inode && status.st_uid == 0 && status.st_gid == 0);
    ino_t file_inodes[3] = {0};
    unsigned mask = 0;
    for (struct dirent *entry; (entry = readdir(directory));) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, ".."))
            continue;
        for (unsigned i = 0; i < 3; ++i) {
            if (strcmp(entry->d_name, names[i]) == 0) {
                REQUIRE(entry->d_type == DT_REG);
                REQUIRE(fstatat(dirfd(directory), names[i], &status, 0) == 0);
                REQUIRE(status.st_ino == entry->d_ino && status.st_ino != directory_inode);
                REQUIRE(status.st_uid == 0 && status.st_gid == 0);
                file_inodes[i] = status.st_ino;
                mask |= 1u << i;
                break;
            }
        }
    }
    REQUIRE(mask == 7);
    REQUIRE(file_inodes[0] != file_inodes[1] && file_inodes[0] != file_inodes[2]);
    REQUIRE(file_inodes[1] != file_inodes[2]);
    REQUIRE(closedir(directory) == 0);
}

static void read_sequence(int fd, unsigned kind, int has_row, char *row, size_t size)
{
    char text[512];
    size_t used = 0;
    if (!has_row)
        REQUIRE(lseek(fd, 0, SEEK_SET) == 0);
    for (;;) {
        ssize_t count = read(fd, text + used, 7);
        REQUIRE(count >= 0);
        if (count == 0)
            break;
        used += count;
        REQUIRE(used + 7 < sizeof(text));
    }
    text[used] = 0;
    size_t header_len = strlen(headers[kind]);
    REQUIRE(strncmp(text, headers[kind], header_len) == 0);
    if (!has_row) {
        REQUIRE(used == header_len);
        return;
    }
    const char *record = text + header_len;
    const char *end = strchr(record, '\n');
    REQUIRE(used > header_len && end && end[1] == 0);
    REQUIRE(strlen(record) < size);
    strcpy(row, record);
}

static void check_message(const char *row, int id, int key)
{
    int local_key, local_id, sender, receiver;
    unsigned mode, uid, gid, cuid, cgid;
    unsigned long bytes, count;
    long long sent, received, changed;
    REQUIRE(sscanf(row, "%d %d %o %lu %lu %d %d %u %u %u %u %lld %lld %lld",
                   &local_key, &local_id, &mode, &bytes, &count, &sender, &receiver,
                   &uid, &gid, &cuid, &cgid, &sent, &received, &changed) == 14);
    REQUIRE(local_key == key && local_id == id && mode == 0600);
    REQUIRE(bytes == 4 && count == 1 && sender == getpid() && receiver == 0);
    REQUIRE(uid == geteuid() && cuid == uid && gid == getegid() && cgid == gid);
    REQUIRE(sent > 0 && received == 0 && changed > 0);
}

static void check_semaphore(const char *row, int id, int key)
{
    int local_key, local_id;
    unsigned mode, count, uid, gid, cuid, cgid;
    long long operated, changed;
    REQUIRE(sscanf(row, "%d %d %o %u %u %u %u %u %lld %lld",
                   &local_key, &local_id, &mode, &count, &uid, &gid, &cuid, &cgid,
                   &operated, &changed) == 10);
    REQUIRE(local_key == key && local_id == id && mode == 0600 && count == 2);
    REQUIRE(uid == geteuid() && cuid == uid && gid == getegid() && cgid == gid);
    REQUIRE(operated > 0 && changed > 0);
}

static void check_shared_memory(const char *row, int id, int key, unsigned mode)
{
    int local_key, local_id, creator, last;
    unsigned recorded_mode, uid, gid, cuid, cgid;
    unsigned long long bytes, count, resident, swapped;
    long long attached, detached, changed;
    REQUIRE(sscanf(row, "%d %d %o %llu %d %d %llu %u %u %u %u %lld %lld %lld %llu %llu",
                   &local_key, &local_id, &recorded_mode, &bytes, &creator, &last,
                   &count, &uid, &gid, &cuid, &cgid, &attached, &detached, &changed,
                   &resident, &swapped) == 16);
    REQUIRE(local_key == key && local_id == id && recorded_mode == mode);
    REQUIRE(bytes == 4096 && creator == getpid() && last == getpid() && count == 1);
    REQUIRE(uid == geteuid() && cuid == uid && gid == getegid() && cgid == gid);
    REQUIRE(attached > 0 && detached == 0 && changed > 0);
    REQUIRE(resident >= 4096 && swapped == 0);
}

int main(void)
{
    check_entries();
    int directory = open("/proc/sysvipc", O_RDONLY | O_DIRECTORY);
    REQUIRE(directory >= 0);
    int fds[3];
    for (unsigned i = 0; i < 3; ++i) {
        fds[i] = openat(directory, names[i], O_RDONLY);
        REQUIRE(fds[i] >= 0);
        struct stat status;
        REQUIRE(fstat(fds[i], &status) == 0);
        REQUIRE(S_ISREG(status.st_mode) && (status.st_mode & 0777) == 0444 && status.st_size == 0);
        struct statfs fs;
        REQUIRE(fstatfs(fds[i], &fs) == 0 && fs.f_type == 0x9fa0);
        errno = 0;
        REQUIRE(lseek(fds[i], 0, SEEK_END) == -1 && errno == EINVAL);
    }

    /* All three files were opened before any IPC objects existed. */
    const int key = 0x2f524158;
    int queue = msgget(key, IPC_CREAT | IPC_EXCL | 0600);
    int sem = semget(key, 2, IPC_CREAT | IPC_EXCL | 0600);
    int shm = shmget(key, 4096, IPC_CREAT | IPC_EXCL | 0600);
    REQUIRE(queue >= 0 && sem >= 0 && shm >= 0);
    struct { long type; char data[4]; } message = {1, "data"};
    REQUIRE(msgsnd(queue, &message, sizeof(message.data), 0) == 0);
    struct sembuf operation = {1, 1, 0};
    REQUIRE(semop(sem, &operation, 1) == 0);
    volatile char *address = shmat(shm, NULL, 0);
    REQUIRE(address != (void *)-1);
    address[0] = 'a';

    char prefix[4], row[256];
    REQUIRE(pread(fds[0], prefix, sizeof(prefix), 4) == sizeof(prefix));
    REQUIRE(memcmp(prefix, headers[0] + 4, sizeof(prefix)) == 0);
    REQUIRE(lseek(fds[0], 0, SEEK_CUR) == 0);
    read_sequence(fds[0], 0, 1, row, sizeof(row));
    check_message(row, queue, key);
    read_sequence(fds[1], 1, 1, row, sizeof(row));
    check_semaphore(row, sem, key);
    read_sequence(fds[2], 2, 1, row, sizeof(row));
    check_shared_memory(row, shm, key, 0600);
    puts("procfs described live queues, semaphore sets and resident shared memory");

    REQUIRE(msgctl(queue, IPC_RMID, NULL) == 0);
    REQUIRE(semctl(sem, 0, IPC_RMID) == 0);
    REQUIRE(shmctl(shm, IPC_RMID, NULL) == 0);
    REQUIRE(lseek(fds[2], 0, SEEK_SET) == 0);
    read_sequence(fds[2], 2, 1, row, sizeof(row));
    check_shared_memory(row, shm, IPC_PRIVATE, 01600);
    REQUIRE(shmdt((const void *)address) == 0);

    for (unsigned i = 0; i < 3; ++i) {
        read_sequence(fds[i], i, 0, NULL, 0);
        REQUIRE(close(fds[i]) == 0);
    }
    REQUIRE(close(directory) == 0);
    puts("rewind saw removal and retained shared memory only until last detach");
    return 0;
}
