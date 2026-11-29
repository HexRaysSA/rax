#include <errno.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/mman.h>
#include <sys/shm.h>
#include <sys/wait.h>
#include <unistd.h>

_Static_assert(sizeof(struct shmid_ds) == 76, "LP64 shmid_ds size");
_Static_assert(offsetof(struct shmid_ds, shm_segsz) == 24, "shm_segsz");
_Static_assert(offsetof(struct shmid_ds, shm_nattch) == 40, "shm_nattch");
_Static_assert(offsetof(struct shmid_ds, shm_atime) == 44, "shm_atime");
_Static_assert(offsetof(struct shmid_ds, shm_internal) == 68, "shm_internal");

static int owned = -1;
static int replacement = -1;

static void cleanup(void)
{
    if (replacement >= 0)
        shmctl(replacement, IPC_RMID, NULL);
    if (owned >= 0)
        shmctl(owned, IPC_RMID, NULL);
}

static void require(int condition, const char *stage)
{
    if (!condition) {
        fprintf(stderr, "%s: errno=%d\n", stage, errno);
        exit(1);
    }
}

static struct shmid_ds metadata(int id)
{
    struct shmid_ds result;
    memset(&result, 0xa5, sizeof(result));
    require(shmctl(id, IPC_STAT, &result) == 0, "IPC_STAT");
    return result;
}

static void wait_for(pid_t child)
{
    int status = -1;
    require(waitpid(child, &status, 0) == child && WIFEXITED(status) &&
                WEXITSTATUS(status) == 0,
            "child status");
}

int main(int argc, char **argv)
{
    if (argc == 3 && strcmp(argv[1], "exec") == 0) {
        struct shmid_ds state = metadata(atoi(argv[2]));
        require(state.shm_nattch == 1 && state.shm_dtime > 0, "exec detached inherited view");
        return 0;
    }

    require(atexit(cleanup) == 0, "cleanup registration");
    const size_t page = (size_t)getpagesize();
    const size_t bytes = page + 5;
    const key_t key = (key_t)(0x31c00000u | ((unsigned)getpid() & 0xffff));
    errno = 0;
    require(shmget(key, 0, 0) < 0 && errno == ENOENT, "missing key");
    errno = 0;
    require(shmget(IPC_PRIVATE, 0, 0600) < 0 && errno == EINVAL, "zero size");
    owned = shmget(key, bytes, IPC_CREAT | IPC_EXCL | 0600);
    require(owned >= 0, "create shared segment");

    struct shmid_ds state = metadata(owned);
    require(state.shm_segsz == bytes && state.shm_cpid == getpid() &&
                state.shm_nattch == 0 && state.shm_lpid == 0 &&
                state.shm_atime == 0 && state.shm_dtime == 0 && state.shm_ctime > 0,
            "initial metadata");
    errno = 0;
    require(shmget(key, bytes + 1, IPC_CREAT | IPC_EXCL) < 0 && errno == EINVAL,
            "size check precedes exclusivity");
    errno = 0;
    require(shmget(key, 0, IPC_CREAT | IPC_EXCL) < 0 && errno == EEXIST,
            "exclusive key");
    errno = 0;
    require(shmget(key, 0, 0040) < 0 && errno == EACCES, "requested group bits");
    require(shmget(key, 0, 0600) == owned, "key lookup");

    volatile unsigned char *memory = shmat(owned, NULL, 0);
    require(memory != (void *)-1 && memory[0] == 0 && memory[bytes - 1] == 0,
            "attach zero-filled segment");
    memory[0] = 11;
    memory[bytes - 1] = 22;
    state = metadata(owned);
    require(state.shm_nattch == 1 && state.shm_lpid == getpid() && state.shm_atime > 0,
            "attachment metadata");
    errno = 0;
    require(shmat(owned, (const void *)memory, 0) == (void *)-1 && errno == ENOMEM &&
                memory[0] == 11,
            "fixed attach preserves mapped memory");
    errno = 0;
    require(shmat(owned, (const void *)(memory + 1), 0) == (void *)-1 && errno == EINVAL,
            "unaligned attach");
    errno = 0;
    require(shmdt((const void *)(memory + 1)) != 0 && errno == EINVAL, "detach exact address");

    void *site = mmap(NULL, page * 2, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    require(site != MAP_FAILED && munmap(site, page * 2) == 0, "planned attach range");
    volatile unsigned char *alias = shmat(owned, (char *)site + 1, SHM_RND | SHM_RDONLY);
    require(alias == site && alias[0] == 11 && alias[bytes - 1] == 22, "rounded readonly alias");
    require(shmdt(site) == 0, "detach alias");

    pid_t child = fork();
    require(child >= 0, "fork");
    if (child == 0) {
        if (memory[bytes - 1] != 22 || metadata(owned).shm_nattch != 2)
            _exit(2);
        memory[0] = 33;
        _exit(0);
    }
    wait_for(child);
    require(memory[0] == 33 && metadata(owned).shm_nattch == 1, "fork shares and exit detaches");

    char id[24];
    snprintf(id, sizeof(id), "%d", owned);
    child = fork();
    require(child >= 0, "fork for exec");
    if (child == 0) {
        execl(argv[0], argv[0], "exec", id, (char *)NULL);
        _exit(3);
    }
    wait_for(child);

    state = metadata(owned);
    state.shm_perm.mode = 0400;
    require(shmctl(owned, IPC_SET, &state) == 0 && (metadata(owned).shm_perm.mode & 0777) == 0400,
            "IPC_SET mode");
    errno = 0;
    require(shmat(owned, NULL, 0) == (void *)-1 && errno == EACCES, "deny new writable view");
    memory[0] = 44;

    void *views[7];
    for (size_t i = 0; i < sizeof(views) / sizeof(views[0]); i++) {
        views[i] = shmat(owned, NULL, SHM_RDONLY);
        require(views[i] != (void *)-1, "readonly attachment limit");
    }
    errno = 0;
    require(shmat(owned, NULL, SHM_RDONLY) == (void *)-1 && errno == EMFILE,
            "exhausted attachment limit");
    for (size_t i = 0; i < sizeof(views) / sizeof(views[0]); i++)
        require(shmdt(views[i]) == 0, "detach readonly view");

    require(shmctl(owned, IPC_RMID, NULL) == 0, "remove attached segment");
    int removed = owned;
    owned = -1;
    require(memory[0] == 44, "removed segment remains mapped");
    errno = 0;
    require(shmat(removed, NULL, SHM_RDONLY) == (void *)-1 && errno == EINVAL,
            "removed id rejects attachment");
    errno = 0;
    require(shmctl(removed, IPC_STAT, &state) != 0 && errno == EINVAL,
            "removed id rejects metadata");
    replacement = shmget(key, bytes, IPC_CREAT | IPC_EXCL | 0600);
    require(replacement >= 0 && replacement != removed, "replacement key");
    alias = shmat(replacement, NULL, SHM_RDONLY);
    require(alias != (void *)-1 && alias[0] == 0 && memory[0] == 44, "independent replacement");
    require(shmdt((const void *)alias) == 0 && shmdt((const void *)memory) == 0,
            "last detach after removal");
    require(shmctl(replacement, IPC_RMID, NULL) == 0, "remove replacement");
    replacement = -1;

    puts("Darwin System V shared memory passed");
    return 0;
}
