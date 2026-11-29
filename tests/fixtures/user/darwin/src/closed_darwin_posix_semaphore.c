#include <errno.h>
#include <fcntl.h>
#include <semaphore.h>
#include <signal.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

static void require(int condition, const char *operation) {
    if (!condition) {
        fprintf(stderr, "%s: errno=%d\n", operation, errno);
        exit(1);
    }
}

static volatile sig_atomic_t interrupted;

static void interrupt_wait(int signal_number) {
    interrupted = signal_number;
}

static void wait_child(pid_t child) {
    int status = 0;
    require(waitpid(child, &status, 0) == child, "waitpid");
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "child status");
}

int main(int argc, char **argv) {
    if (argc == 4 && strcmp(argv[1], "spawned") == 0) {
        sem_t *inherited = (sem_t *)(uintptr_t)strtol(argv[2], NULL, 10);
        sem_t *opened = sem_open(argv[3], 0);
        require(opened != SEM_FAILED, "spawn reopen");
        require(sem_wait(opened) == 0, "spawn wait");
        require(sem_post(inherited) == 0, "spawn post inherited descriptor");
        require(sem_close(opened) == 0, "spawn close");
        return 0;
    }
    require(argc == 1 || argc == 2, "arguments");
    char main_name[31], done_name[31], long_name[32];
    snprintf(main_name, sizeof(main_name), "/rax-sem-%ld", (long)getpid());
    snprintf(done_name, sizeof(done_name), "/rax-sem-done-%ld", (long)getpid());
    memset(long_name, 'x', sizeof(long_name) - 1);
    long_name[sizeof(long_name) - 1] = 0;

    require(sem_open(long_name, 0) == SEM_FAILED && errno == ENAMETOOLONG, "name length");
    require(sem_open(main_name, 0) == SEM_FAILED && errno == ENOENT, "missing name");
    require(sem_open(main_name, O_CREAT, 0600, SEM_VALUE_MAX + 1u) == SEM_FAILED &&
            errno == EINVAL, "initial value limit");
    sem_t *main_sem = sem_open(main_name, O_CREAT | O_EXCL, 0600, 0);
    require(main_sem != SEM_FAILED, "create");
    require(sem_open(main_name, O_CREAT | O_EXCL, 0600, 0u) == SEM_FAILED &&
            errno == EEXIST, "exclusive create");
    require(sem_open(main_name, O_CREAT, 0600, SEM_VALUE_MAX + 1u) == SEM_FAILED &&
            errno == EINVAL, "existing name with invalid initial value");
    sem_t *opened = sem_open(main_name, 0);
    require(opened != SEM_FAILED && opened != main_sem, "reopen");
    int fd = (int)(uintptr_t)main_sem;
    require(fcntl(fd, F_GETFD) == 0, "descriptor inheritance");
    require(fcntl(fd, F_GETFL) == O_RDONLY, "descriptor status flags");
    struct stat status = {0};
    char byte = 0;
    require(fstat(fd, &status) == -1 && errno == EBADF, "semaphore fstat");
    require(ftruncate(fd, 1) == -1 && errno == EINVAL, "semaphore ftruncate");
    require(lseek(fd, 0, SEEK_SET) == -1 && errno == ESPIPE, "semaphore lseek");
    require(read(fd, &byte, 1) == -1 && errno == ENXIO, "semaphore read");
    require(write(fd, &byte, 1) == -1 && errno == EBADF, "semaphore write");
    require(fsync(fd) == -1 && errno == EINVAL, "semaphore fsync");
    require(sem_trywait(main_sem) == -1 && errno == EAGAIN, "empty semaphore");
    require(sem_post(opened) == 0 && sem_wait(main_sem) == 0, "shared count");
    require(sem_close(opened) == 0, "close reopened handle");
    require(sem_trywait(opened) == -1 && errno == EBADF, "closed handle");

    sem_t *done = sem_open(done_name, O_CREAT | O_EXCL, 0600, 0);
    require(done != SEM_FAILED, "create acknowledgment semaphore");
    pid_t child = fork();
    require(child >= 0, "fork");
    if (child == 0) {
        require(sem_post(main_sem) == 0, "fork post inherited semaphore");
        require(sem_wait(done) == 0, "fork wait");
        _exit(0);
    }
    require(sem_wait(main_sem) == 0, "parent waits for forked child");
    require(sem_post(done) == 0, "parent posts to forked child");
    wait_child(child);

    char inherited_fd[32];
    snprintf(inherited_fd, sizeof(inherited_fd), "%lu", (unsigned long)(uintptr_t)done);
    char *child_argv[] = {argv[0], "spawned", inherited_fd, main_name, NULL};
    require(posix_spawn(&child, argv[0], NULL, NULL, child_argv, environ) == 0, "posix_spawn");
    require(sem_post(main_sem) == 0 && sem_wait(done) == 0, "spawn synchronization");
    wait_child(child);

    struct sigaction action = {0};
    action.sa_handler = interrupt_wait;
    action.sa_flags = SA_RESTART;
    require(sigemptyset(&action.sa_mask) == 0, "signal mask");
    require(sigaction(SIGALRM, &action, NULL) == 0, "sigaction");
    struct itimerval periodic = {{0, 100000}, {0, 100000}};
    require(setitimer(ITIMER_REAL, &periodic, NULL) == 0, "arm interval timer");
    require(sem_wait(main_sem) == -1 && errno == EINTR && interrupted == SIGALRM,
            "waiting signal interruption");
    struct itimerval disabled = {0};
    require(setitimer(ITIMER_REAL, &disabled, NULL) == 0, "disarm interval timer");

    require(sem_unlink(main_name) == 0, "unlink");
    require(sem_open(main_name, 0) == SEM_FAILED && errno == ENOENT, "name removed");
    sem_t *replacement = sem_open(main_name, O_CREAT | O_EXCL, 0600, SEM_VALUE_MAX);
    require(replacement != SEM_FAILED, "recreate name");
    require(sem_post(replacement) == 0, "post at maximum initial count");
    require(sem_trywait(replacement) == 0, "replacement count");
    require(sem_trywait(main_sem) == -1 && errno == EAGAIN, "old object independent");
    require(sem_post(main_sem) == 0 && sem_wait(main_sem) == 0, "unlinked object usable");
    require(sem_unlink(main_name) == 0 && sem_unlink(done_name) == 0, "unlink remaining names");
    require(sem_close(main_sem) == 0 && sem_close(replacement) == 0 && sem_close(done) == 0,
            "close remaining handles");
    puts("Darwin POSIX semaphores passed");
    return 0;
}
