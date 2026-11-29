#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/msg.h>
#include <sys/sem.h>
#include <sys/shm.h>
#include <sys/sysctl.h>
#include <unistd.h>

/* XNU's sys/ipcs.h is a private SDK header. */
struct command {
    int version, operation, cursor, length;
    void *data;
};
_Static_assert(sizeof(struct command) == 24, "LP64 IPCS command");
_Static_assert(sizeof(struct msqid_ds) == 116, "LP64 queue record");
_Static_assert(sizeof(struct semid_ds) == 72, "LP64 semaphore record");
_Static_assert(sizeof(struct shmid_ds) == 76, "LP64 segment record");

static const char msg_name[] = "kern.sysv.ipcs.msg";
static const char sem_name[] = "kern.sysv.ipcs.sem";
static const char shm_name[] = "kern.sysv.ipcs.shm";
static int queue = -1, semaphores = -1, segment = -1;
static void *attachment = (void *)-1;

static void cleanup(void) {
    if (queue >= 0)
        msgctl(queue, IPC_RMID, NULL);
    if (semaphores >= 0)
        semctl(semaphores, 0, IPC_RMID);
    if (segment >= 0)
        shmctl(segment, IPC_RMID, NULL);
    if (attachment != (void *)-1)
        shmdt(attachment);
}

static void require(int condition, const char *what) {
    if (!condition) {
        fprintf(stderr, "%s: errno=%d\n", what, errno);
        exit(1);
    }
}

static void configuration(const char *name, int operation, void *data, int length) {
    struct command cmd = {1, operation, 0, length, data};
    size_t returned = sizeof(cmd);
    require(sysctlbyname(name, &cmd, &returned, &cmd, sizeof(cmd)) == 0 &&
                returned == 0,
            name);
    cmd.version = 0;
    require(sysctlbyname(name, NULL, NULL, &cmd, sizeof(cmd)) == -1 && errno == EINVAL,
            "unsupported version");
    cmd.version = 1;
    --cmd.length;
    require(sysctlbyname(name, NULL, NULL, &cmd, sizeof(cmd)) == -1 && errno == ERANGE,
            "invalid configuration length");
}

static void metadata(const char *name, const char *format, int *oid, size_t *count) {
    require(sysctlnametomib(name, oid + 2, count) == 0 && *count >= 2,
            "find numeric IPCS OID");
    oid[0] = 0;
    oid[1] = 1;
    char buffer[128];
    size_t length = sizeof(buffer);
    require(sysctl(oid, (unsigned)*count + 2, buffer, &length, NULL, 0) == 0 &&
                length == strlen(name) + 1 && strcmp(buffer, name) == 0,
            "IPCS name metadata");
    oid[1] = 4;
    length = sizeof(buffer);
    require(sysctl(oid, (unsigned)*count + 2, buffer, &length, NULL, 0) == 0 &&
                length == sizeof(uint32_t) + strlen(format) + 1 &&
                strcmp(buffer + sizeof(uint32_t), format) == 0,
            "IPCS format metadata");
}

static void enumerate(const char *name, const char *format, int operation, int id,
                      void *record, int record_length) {
    int oid[CTL_MAXNAME + 2];
    size_t count = CTL_MAXNAME;
    metadata(name, format, oid, &count);

    int slot = id & 0xffff;
    struct command cmd = {1, operation, slot, record_length, record};
    struct command result;
    size_t length = sizeof(result) - 1;
    require(sysctl(oid + 2, (unsigned)count, &result, &length, &cmd, sizeof(cmd)) == -1 &&
                errno == ENOMEM && length == 0,
            "short command output");

    length = sizeof(result);
    require(sysctl(oid + 2, (unsigned)count, &result, &length, &cmd, sizeof(cmd)) == 0 &&
                length == sizeof(result) && result.version == 1 &&
                result.operation == operation && result.cursor == slot + 1 &&
                result.length == record_length && result.data == record,
            "iterate at occupied slot");
    cmd.data = NULL;
    require(sysctlbyname(name, NULL, NULL, &cmd, sizeof(cmd)) == -1 && errno == EFAULT,
            "invalid record address");
    cmd.cursor = -1;
    require(sysctlbyname(name, NULL, NULL, &cmd, sizeof(cmd)) == -1 && errno == ERANGE,
            "cursor before first slot");
}

static void permissions(const struct ipc_perm *perm, key_t key, int id) {
    require(perm->_seq == ((unsigned)id >> 16) && perm->_key == key &&
                perm->uid == geteuid() && perm->gid == getegid() &&
                (perm->mode & 0777) == 0600,
            "owned object metadata");
}

static void assert_empty(void) {
    union {
        struct msqid_ds msg;
        struct semid_ds sem;
        struct shmid_ds shm;
    } record;
    struct command cmd = {1, 0x200, 0, sizeof(record.msg), &record};
    require(sysctlbyname(msg_name, NULL, NULL, &cmd, sizeof(cmd)) == -1 && errno == ENOENT,
            "private empty message namespace");
    cmd.operation = 0x020;
    cmd.length = sizeof(record.sem);
    require(sysctlbyname(sem_name, NULL, NULL, &cmd, sizeof(cmd)) == -1 && errno == ENOENT,
            "private empty semaphore namespace");
    cmd.operation = 0x002;
    cmd.length = sizeof(record.shm);
    require(sysctlbyname(shm_name, NULL, NULL, &cmd, sizeof(cmd)) == -1 && errno == ENOENT,
            "private empty shared memory namespace");
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--empty") == 0) {
        assert_empty();
        return 0;
    }
    require(atexit(cleanup) == 0, "atexit");
    int32_t message_limits[6], semaphore_info[10];
    uint64_t shared_limits[5];
    configuration(msg_name, 0x100, message_limits, sizeof(message_limits));
    configuration(sem_name, 0x010, semaphore_info, sizeof(semaphore_info));
    configuration(shm_name, 0x001, shared_limits, sizeof(shared_limits));
    require(message_limits[1] > 0 && message_limits[2] >= 2 &&
                semaphore_info[1] > 0 && semaphore_info[2] >= 2 &&
                shared_limits[0] >= 1024 && shared_limits[1] == 1,
            "resource limits");

    key_t key = (key_t)(0x31e00000u | ((unsigned)getpid() & 0xffff));
    queue = msgget(key, IPC_CREAT | IPC_EXCL | 0600);
    semaphores = semget(key, 2, IPC_CREAT | IPC_EXCL | 0600);
    segment = shmget(key, 1024, IPC_CREAT | IPC_EXCL | 0600);
    require(queue >= 0 && semaphores >= 0 && segment >= 0, "create three IPC objects");

    struct { long type; char bytes[2]; } packet = {1, {'i', 'p'}};
    require(msgsnd(queue, &packet, sizeof(packet.bytes), 0) == 0, "send message");
    struct msqid_ds msg;
    enumerate(msg_name, "S,IPCS_msg_command", 0x200, queue, &msg, sizeof(msg));
    permissions(&msg.msg_perm, key, queue);
    require(msg.msg_qnum == 1 && msg.msg_cbytes == sizeof(packet.bytes) &&
                msg.msg_qbytes == (unsigned)message_limits[2] && msg.msg_lspid == getpid(),
            "message record fields");

    struct semid_ds sem;
    enumerate(sem_name, "S,IPCS_sem_command", 0x020, semaphores, &sem, sizeof(sem));
    permissions(&sem.sem_perm, key, semaphores);
    require(sem.sem_nsems == 2 && sem.sem_ctime > 0, "semaphore record fields");

    attachment = shmat(segment, NULL, 0);
    require(attachment != (void *)-1, "attach segment");
    struct shmid_ds shm;
    enumerate(shm_name, "S,IPCS_shm_command", 0x002, segment, &shm, sizeof(shm));
    permissions(&shm.shm_perm, key, segment);
    require(shm.shm_segsz == 1024 && shm.shm_nattch == 1 &&
                shm.shm_cpid == getpid(),
            "shared memory record fields");
    require(shmctl(segment, IPC_RMID, NULL) == 0, "remove attached segment");
    int removed = segment;
    segment = -1;
    enumerate(shm_name, "S,IPCS_shm_command", 0x002, removed, &shm, sizeof(shm));
    require(shm.shm_perm._key == IPC_PRIVATE && (shm.shm_perm.mode & 0x0400) != 0 &&
                shm.shm_nattch == 1,
            "record of an attached removed segment");

    puts("Darwin System V IPC inspection passed");
    return 0;
}
