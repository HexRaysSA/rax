#define _GNU_SOURCE
#include <errno.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/mman.h>
#include <sys/msg.h>
#include <sys/sem.h>
#include <sys/shm.h>
#include <sys/wait.h>
#include <unistd.h>

static void check(int condition, const char *operation)
{
    if (!condition) {
        fprintf(stderr, "%s failed (errno %d)\n", operation, errno);
        _exit(1);
    }
}

#define REQUIRE(condition) check((condition), #condition)

struct ipc_objects {
    int queue;
    int sem;
    int shm;
    char *memory;
};

struct message {
    long type;
    char text[5];
};

static unsigned long attachments(int segment)
{
    struct shmid_ds status;
    REQUIRE(shmctl(segment, IPC_STAT, &status) == 0);
    return status.shm_nattch;
}

static void wait_child(pid_t child)
{
    int status = 0;
    REQUIRE(child > 0);
    REQUIRE(waitpid(child, &status, 0) == child);
    REQUIRE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static int shared_child(void *opaque)
{
    struct ipc_objects *objects = opaque;
    REQUIRE(attachments(objects->shm) == 2);
    REQUIRE(objects->memory[0] == 'c');
    struct sembuf op = {0, -1, SEM_UNDO};
    REQUIRE(semop(objects->sem, &op, 1) == 0);
    return 0;
}

int main(void)
{
    struct ipc_objects objects;
    objects.queue = msgget(IPC_PRIVATE, 0600);
    REQUIRE(objects.queue >= 0);
    objects.sem = semget(IPC_PRIVATE, 1, 0600);
    REQUIRE(objects.sem >= 0);
    objects.shm = shmget(IPC_PRIVATE, 4096, 0600);
    REQUIRE(objects.shm >= 0);
    objects.memory = shmat(objects.shm, NULL, 0);
    REQUIRE(objects.memory != (void *)-1);
    REQUIRE(objects.memory[0] == 0);
    objects.memory[0] = 'p';
    REQUIRE(attachments(objects.shm) == 1);
    REQUIRE(semctl(objects.sem, 0, SETVAL, 3) == 0);

    pid_t child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        REQUIRE(attachments(objects.shm) == 2);
        REQUIRE(objects.memory[0] == 'p');
        char *read_only = shmat(objects.shm, NULL, SHM_RDONLY);
        REQUIRE(read_only != (void *)-1);
        REQUIRE(read_only[0] == 'p');
        REQUIRE(attachments(objects.shm) == 3);
        errno = 0;
        REQUIRE(mprotect(read_only, 4096, PROT_READ | PROT_WRITE) == -1 && errno == EACCES);
        REQUIRE(shmdt(read_only) == 0);
        struct sembuf op = {0, -1, SEM_UNDO};
        REQUIRE(semop(objects.sem, &op, 1) == 0);
        REQUIRE(semctl(objects.sem, 0, GETVAL) == 2);
        objects.memory[0] = 'c';
        const struct message sent = {7, "child"};
        REQUIRE(msgsnd(objects.queue, &sent, sizeof(sent.text), 0) == 0);
        _exit(0);
    }
    wait_child(child);
    struct message received = {0};
    REQUIRE(msgrcv(objects.queue, &received, sizeof(received.text), 7, IPC_NOWAIT) ==
            sizeof(received.text));
    REQUIRE(received.type == 7 && memcmp(received.text, "child", sizeof(received.text)) == 0);
    REQUIRE(semctl(objects.sem, 0, GETVAL) == 3);
    REQUIRE(objects.memory[0] == 'c');
    REQUIRE(attachments(objects.shm) == 1);
    puts("fork shared messages and memory, then applied child semaphore undo");

    child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        void *stack = mmap(NULL, 65536, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        REQUIRE(stack != MAP_FAILED);
        pid_t sharing = clone(
            shared_child, (char *)stack + 65536, CLONE_VM | CLONE_SYSVSEM | SIGCHLD, &objects);
        wait_child(sharing);
        REQUIRE(attachments(objects.shm) == 2);
        REQUIRE(semctl(objects.sem, 0, GETVAL) == 2);
        REQUIRE(munmap(stack, 65536) == 0);
        _exit(0);
    }
    wait_child(child);
    REQUIRE(attachments(objects.shm) == 1);
    REQUIRE(semctl(objects.sem, 0, GETVAL) == 3);
    puts("clone shared the address space and deferred undo to the last holder");

    REQUIRE(msgctl(objects.queue, IPC_RMID, NULL) == 0);
    REQUIRE(semctl(objects.sem, 0, IPC_RMID) == 0);
    REQUIRE(shmctl(objects.shm, IPC_RMID, NULL) == 0);
    REQUIRE(attachments(objects.shm) == 1);
    REQUIRE(objects.memory[0] == 'c');
    REQUIRE(shmdt(objects.memory) == 0);
    struct shmid_ds removed;
    errno = 0;
    REQUIRE(shmctl(objects.shm, IPC_STAT, &removed) == -1 && errno == EINVAL);
    puts("removed all three System V IPC objects");
    return 0;
}
