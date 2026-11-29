#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/magic.h>
#include <semaphore.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <sys/wait.h>
#include <unistd.h>

static char shm_name[64];
static char sem_name[64];
static int own_shm;
static int own_sem;

static void cleanup(void) {
    if (own_sem)
        sem_unlink(sem_name);
    if (own_shm)
        shm_unlink(shm_name);
}

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s failed (errno %d)\n", #condition, errno); \
        exit(1); \
    } \
} while (0)

int main(int argc, char **argv) {
    CHECK(argc == 2);
    unsigned long pid = (unsigned long)getpid();
    snprintf(shm_name, sizeof(shm_name), "/rax-shared-memory-%lu", pid);
    snprintf(sem_name, sizeof(sem_name), "/rax-named-semaphore-%lu", pid);
    CHECK(atexit(cleanup) == 0);

    int file = shm_open(shm_name, O_RDWR | O_CREAT | O_EXCL, 0600);
    CHECK(file >= 0);
    own_shm = 1;
    sem_t *semaphore = sem_open(sem_name, O_CREAT | O_EXCL, 0600, 0);
    CHECK(semaphore != SEM_FAILED);
    own_sem = 1;

    struct stat root, object, scratch;
    struct statfs fs;
    CHECK(stat("/dev/shm", &root) == 0);
    CHECK(stat("/tmp", &scratch) == 0);
    CHECK(fstat(file, &object) == 0 && object.st_dev == root.st_dev);
    CHECK(root.st_dev != scratch.st_dev && (root.st_mode & 07777) == 01777);
    CHECK(fstatfs(file, &fs) == 0 && fs.f_type == TMPFS_MAGIC);
    char object_path[80];
    snprintf(object_path, sizeof(object_path), "/dev/shm%s", shm_name);
    CHECK(link(object_path, argv[1]) == -1 && errno == EXDEV);
    CHECK(rename(object_path, argv[1]) == -1 && errno == EXDEV);

    CHECK(ftruncate(file, sizeof(uint32_t)) == 0);
    uint32_t *shared = mmap(NULL, sizeof(*shared), PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
    CHECK(shared != MAP_FAILED);
    *shared = 9;
    pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        int existing = shm_open(shm_name, O_RDWR, 0);
        if (existing < 0)
            _exit(10);
        uint32_t *mapping = mmap(NULL, sizeof(*mapping), PROT_READ | PROT_WRITE, MAP_SHARED, existing, 0);
        if (mapping == MAP_FAILED)
            _exit(11);
        sem_t *signal = sem_open(sem_name, 0);
        if (signal == SEM_FAILED)
            _exit(12);
        *mapping *= 7;
        _exit(sem_post(signal) == 0 ? 0 : 13);
    }
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(sem_trywait(semaphore) == 0);

    CHECK(shm_unlink(shm_name) == 0);
    own_shm = 0;
    CHECK(shm_open(shm_name, O_RDWR, 0) == -1 && errno == ENOENT);
    CHECK(sem_unlink(sem_name) == 0);
    own_sem = 0;
    CHECK(sem_open(sem_name, 0) == SEM_FAILED && errno == ENOENT);
    CHECK(*shared == 63 && sem_close(semaphore) == 0);
    CHECK(munmap(shared, sizeof(*shared)) == 0 && close(file) == 0);
    puts("shared memory and named semaphore passed");
    return 0;
}
