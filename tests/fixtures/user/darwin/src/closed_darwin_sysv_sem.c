#include <errno.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sem.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

_Static_assert(sizeof(struct sembuf) == 6, "Darwin sembuf");
_Static_assert(sizeof(struct semid_ds) == 72, "Darwin LP64 semid_ds");
_Static_assert(offsetof(struct semid_ds, sem_nsems) == 28, "Darwin sem_nsems");
_Static_assert(offsetof(struct semid_ds, sem_otime) == 32, "Darwin sem_otime");
_Static_assert(offsetof(struct semid_ds, sem_ctime) == 44, "Darwin sem_ctime");

static int semid = -1;
static pid_t owner;
static volatile sig_atomic_t interrupted;

static void cleanup(void) {
  if (semid >= 0 && getpid() == owner)
    semctl(semid, 0, IPC_RMID);
}

static void require(int condition, const char *label) {
  if (!condition) {
    fprintf(stderr, "%s: errno=%d\n", label, errno);
    exit(1);
  }
}

static void set_value(unsigned short index, int value) {
  require(semctl(semid, index, SETVAL, (union semun){.val = value}) == 0,
          "SETVAL");
}

static int value(unsigned short index) { return semctl(semid, index, GETVAL); }

static int operate(unsigned short index, short delta, short flags) {
  struct sembuf operation = {index, delta, flags};
  return semop(semid, &operation, 1);
}

static void wait_ok(pid_t child) {
  int status = -1;
  require(waitpid(child, &status, 0) == child && WIFEXITED(status) &&
              WEXITSTATUS(status) == 0,
          "waitpid");
}

static void wait_for_counter(int command) {
  for (int i = 0; i < 500; ++i) {
    int count = semctl(semid, 0, command);
    require(count == 0 || count == 1, "waiter count");
    if (count == 1)
      return;
    usleep(2000);
  }
  require(0, "waiter never parked");
}

static void alarm_handler(int signo) {
  (void)signo;
  interrupted = 1;
}

int main(int argc, char **argv) {
  if (argc == 3 && strcmp(argv[1], "undo-after-exec") == 0) {
    semid = (int)strtol(argv[2], NULL, 10);
    require(value(0) == 1, "exec applies the old image undo");
    return 0;
  }

  owner = getpid();
  key_t key = (key_t)(0x31b00000u | ((unsigned)owner & 0xffff));
  require(atexit(cleanup) == 0, "atexit");
  require(semget(key, 0, 0) == -1 && errno == ENOENT, "missing semaphore set");
  require(semget(IPC_PRIVATE, 0, 0600) == -1 && errno == EINVAL,
          "zero size set");
  semid = semget(key, 2, IPC_CREAT | IPC_EXCL | 0600);
  require(semid >= 0, "create semaphore set");
  require(semget(key, 0, 0600) == semid, "open existing key");
  require(semget(key, 3, 0) == -1 && errno == EINVAL,
          "lookup too many semaphores");
  require(semget(key, 2, IPC_CREAT | IPC_EXCL | 0600) == -1 && errno == EEXIST,
          "exclusive creation");

  struct semid_ds metadata = {0};
  union semun stat_argument = {.buf = &metadata};
  require(semctl(semid, 0, IPC_STAT, stat_argument) == 0, "stat new set");
  require(metadata.sem_perm.uid == geteuid() &&
              metadata.sem_perm.gid == getegid() &&
              metadata.sem_perm.cuid == geteuid() &&
              metadata.sem_perm.cgid == getegid() &&
              (metadata.sem_perm.mode & 0777) == 0600 &&
              metadata.sem_perm._key == key &&
              metadata.sem_perm._seq == ((unsigned)semid >> 16) &&
              metadata.sem_nsems == 2 && metadata.sem_otime == 0 &&
              metadata.sem_ctime > 0,
          "new set metadata");
  require(value(0) == 0 && value(1) == 0 && semctl(semid, 0, GETPID) == 0,
          "initial values");
  require(semctl(semid, 0, SETVAL, (union semun){.val = 32768}) == -1 &&
              errno == ERANGE,
          "SETVAL range");

  unsigned short array[] = {3, 7};
  require(semctl(semid, 0, SETALL, (union semun){.array = array}) == 0,
          "SETALL");
  array[0] = array[1] = 0;
  require(semctl(semid, 0, GETALL, (union semun){.array = array}) == 0 &&
              array[0] == 3 && array[1] == 7 &&
              semctl(semid, 1, GETPID) == owner,
          "GETALL and last operator");

  if (geteuid() != 0) {
    metadata.sem_perm.mode = 0400;
    require(semctl(semid, 0, IPC_SET, stat_argument) == 0, "set read-only");
    require(operate(0, -1, IPC_NOWAIT) == -1 && errno == EACCES,
            "permission check");
    metadata.sem_perm.mode = 0600;
    require(semctl(semid, 0, IPC_SET, stat_argument) == 0, "restore mode");
  }

  struct sembuf batch[] = {{0, -2, 0}, {0, -2, IPC_NOWAIT}, {1, 1, 0}};
  require(semop(semid, batch, 3) == -1 && errno == EAGAIN && value(0) == 3 &&
              value(1) == 7,
          "atomic rollback on blocked operation");
  batch[1].sem_op = -1;
  require(semop(semid, batch, 3) == 0 && value(0) == 0 && value(1) == 8,
          "ordered batch");
  require(semctl(semid, 0, IPC_STAT, stat_argument) == 0 &&
              metadata.sem_otime >= metadata.sem_ctime,
          "operation time");
  require(operate(2, 1, 0) == -1 && errno == EFBIG, "invalid semaphore number");
  struct sembuf too_many[6] = {0};
  require(semop(semid, too_many, 6) == -1 && errno == E2BIG, "operation limit");

  require(operate(0, 1, SEM_UNDO) == 0, "parent SEM_UNDO");
  pid_t child = fork();
  require(child >= 0, "fork without inherited undo");
  if (child == 0) {
    require(value(0) == 1, "fork sees semaphore state");
    _exit(0);
  }
  wait_ok(child);
  require(value(0) == 1, "fork did not inherit undo");
  child = fork();
  require(child >= 0, "fork undo child");
  if (child == 0) {
    require(operate(0, 2, SEM_UNDO) == 0, "child SEM_UNDO");
    char id[32];
    snprintf(id, sizeof(id), "%d", semid);
    execl(argv[0], argv[0], "undo-after-exec", id, (char *)NULL);
    require(0, "exec undo child");
  }
  wait_ok(child);
  require(value(0) == 1, "exec restores value");
  child = fork();
  require(child >= 0, "fork exit undo child");
  if (child == 0) {
    require(operate(0, 2, SEM_UNDO) == 0 && value(0) == 3,
            "adjust before exit");
    _exit(0);
  }
  wait_ok(child);
  require(value(0) == 1, "exit restores value");

  child = fork();
  require(child >= 0, "fork clear undo child");
  if (child == 0) {
    require(operate(0, 2, SEM_UNDO) == 0, "adjust before SETVAL");
    set_value(0, 5);
    _exit(0);
  }
  wait_ok(child);
  require(value(0) == 5, "SETVAL cleared pending undo");

  set_value(0, 0);
  child = fork();
  require(child >= 0, "fork decrement waiter");
  if (child == 0) {
    require(operate(0, -1, 0) == 0, "decrement wake");
    _exit(0);
  }
  wait_for_counter(GETNCNT);
  set_value(0, 2);
  wait_ok(child);
  require(value(0) == 1 && semctl(semid, 0, GETPID) == child &&
              semctl(semid, 0, GETNCNT) == 0,
          "decrement waiter completion");

  child = fork();
  require(child >= 0, "fork zero waiter");
  if (child == 0) {
    require(operate(0, 0, 0) == 0, "zero wake");
    _exit(0);
  }
  wait_for_counter(GETZCNT);
  require(operate(0, -1, 0) == 0, "release zero waiter by operation");
  wait_ok(child);
  require(value(0) == 0 && semctl(semid, 0, GETZCNT) == 0,
          "zero waiter completion");

  struct sigaction action = {.sa_handler = alarm_handler,
                             .sa_flags = SA_RESTART};
  require(sigemptyset(&action.sa_mask) == 0 &&
              sigaction(SIGALRM, &action, NULL) == 0,
          "install alarm handler");
  struct itimerval timer = {.it_value.tv_usec = 75000};
  require(setitimer(ITIMER_REAL, &timer, NULL) == 0, "start timer");
  require(operate(0, -1, 0) == -1 && errno == EINTR && interrupted,
          "interrupted waiter");
  require(semctl(semid, 0, GETNCNT) == 0, "interrupted waiter deregistered");

  child = fork();
  require(child >= 0, "fork removal waiter");
  if (child == 0) {
    require(operate(0, -1, 0) == -1 && errno == EIDRM, "removed blocked set");
    _exit(0);
  }
  wait_for_counter(GETNCNT);
  require(semctl(semid, 0, IPC_RMID) == 0, "remove semaphore set");
  int old_id = semid;
  semid = -1;
  require(semget(key, 0, 0) == -1 && errno == ENOENT, "removed key");
  semid = semget(key, 2, IPC_CREAT | IPC_EXCL | 0600);
  require(semid >= 0 && semid != old_id, "reuse key with new identifier");
  wait_ok(child);
  require(semctl(old_id, 0, GETVAL) == -1 && errno == EINVAL,
          "stale identifier");
  require(value(0) == 0, "replacement independent from old waiters");

  puts("Darwin System V semaphores passed");
  return 0;
}
