#include <errno.h>
#include <signal.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/msg.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

static int queue = -1;
static volatile sig_atomic_t interrupted;
struct message {
    long type;
    char text[32];
};

static void cleanup(void) {
    if (queue >= 0)
        msgctl(queue, IPC_RMID, NULL);
}

static void require(int condition, const char *label) {
    if (!condition) {
        fprintf(stderr, "%s: errno=%d\n", label, errno);
        exit(1);
    }
}

static void send(int id, long type, const char *text, int flags) {
    struct message msg = { .type = type };
    size_t length = strlen(text);
    require(length <= sizeof(msg.text), "invalid fixture message length");
    memcpy(msg.text, text, length);
    require(msgsnd(id, &msg, length, flags) == 0, "msgsnd");
}

static void receive(int id, long selector, long type, const char *text) {
    struct message msg = {0};
    size_t length = strlen(text);
    require(msgrcv(id, &msg, sizeof(msg.text), selector, 0) == (ssize_t)length &&
                msg.type == type && memcmp(msg.text, text, length) == 0,
            "msgrcv data");
}

static void wait_ok(pid_t child) {
    int status = -1;
    require(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "waitpid");
}

static void alarm_handler(int signal_number) {
    (void)signal_number;
    interrupted = 1;
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "child") == 0) {
        int id = msgget((key_t)strtol(argv[2], NULL, 10), 0600);
        require(id >= 0, "spawn msgget");
        receive(id, 9, 9, "spawn request");
        send(id, 10, "spawn response", 0);
        return 0;
    }
    require(argc == 1 || argc == 2, "arguments");
    require(atexit(cleanup) == 0, "atexit");
    key_t key = (key_t)(0x31d00000u | ((unsigned)getpid() & 0xffff));
    queue = msgget(key, IPC_CREAT | IPC_EXCL | 0600);
    require(queue >= 0, "create message queue");
    require(msgget(key, 0600) == queue, "open by key");
    require(msgget(key, IPC_CREAT | IPC_EXCL | 0600) == -1 && errno == EEXIST,
            "exclusive create");
    struct msqid_ds state = {0};
    require(msgctl(queue, IPC_STAT, &state) == 0, "stat fresh queue");
    require(state.msg_perm.uid == geteuid() && state.msg_perm.gid == getegid() &&
                state.msg_perm.cuid == geteuid() && state.msg_perm.cgid == getegid() &&
                state.msg_perm.mode == 0600 && state.msg_perm._key == key &&
                state.msg_perm._seq == ((unsigned)queue >> 16) &&
                state.msg_qnum == 0 && state.msg_cbytes == 0 && state.msg_qbytes == 2048 &&
                state.msg_stime == 0 && state.msg_rtime == 0 && state.msg_ctime > 0,
            "fresh queue metadata");

    struct message msg = {0};
    require(msgrcv(queue, &msg, sizeof(msg.text), 0, IPC_NOWAIT) == -1 && errno == ENOMSG,
            "empty receive");
    require(msgsnd(queue, &msg, 0, IPC_NOWAIT) == -1 && errno == EINVAL, "invalid message type");
    struct { long type; char bytes[2049]; } oversize = { .type = 1 };
    require(msgsnd(queue, &oversize, sizeof(oversize.bytes), IPC_NOWAIT) == -1 && errno == EINVAL,
            "oversize send");
    send(queue, 7, "seven", 0);
    send(queue, 2, "two", 0);
    send(queue, 0x100000005L, "large type", 0);
    require(msgctl(queue, IPC_STAT, &state) == 0 &&
                state.msg_qnum == 3 && state.msg_cbytes == 18 &&
                state.msg_lspid == getpid() && state.msg_stime >= state.msg_ctime,
            "sender metadata");
    require(msgrcv(queue, &msg, 1, -8, IPC_NOWAIT) == -1 && errno == E2BIG,
            "receive without truncation");
    require(msgrcv(queue, &msg, 2, -8, IPC_NOWAIT | MSG_NOERROR) == 2 &&
                msg.type == 7 && memcmp(msg.text, "se", 2) == 0,
            "negative selection and truncation");
    receive(queue, 0x100000005L, 0x100000005L, "large type");
    receive(queue, 0, 2, "two");
    require(msgctl(queue, IPC_STAT, &state) == 0 &&
                state.msg_qnum == 0 && state.msg_cbytes == 0 &&
                state.msg_lrpid == getpid() && state.msg_rtime >= state.msg_ctime,
            "receiver metadata");

    if (geteuid() != 0) {
        state.msg_perm.mode = 0400;
        require(msgctl(queue, IPC_SET, &state) == 0, "remove write permission");
        msg.type = 1;
        require(msgsnd(queue, &msg, 0, IPC_NOWAIT) == -1 && errno == EACCES,
                "write permission enforced");
        state.msg_perm.mode = 0600;
        require(msgctl(queue, IPC_SET, &state) == 0, "restore write permission");
    }
    int private_id = msgget(IPC_PRIVATE, 0600);
    require(private_id >= 0 && private_id != queue, "create private queue");
    require(msgctl(private_id, IPC_RMID, NULL) == 0, "remove private queue");
    state.msg_qbytes = 0;
    require(msgctl(queue, IPC_SET, &state) == -1 && errno == EINVAL, "zero capacity");
    state.msg_qbytes = 16;
    require(msgctl(queue, IPC_SET, &state) == 0, "reduce capacity");
    if (geteuid() != 0) {
        state.msg_qbytes = 17;
        require(msgctl(queue, IPC_SET, &state) == -1 && errno == EPERM, "increase capacity");
    }
    send(queue, 1, "0123456789abcdef", 0);
    msg.type = 1;
    require(msgsnd(queue, &msg, 1, IPC_NOWAIT) == -1 && errno == EAGAIN,
            "full queue");
    pid_t child = fork();
    require(child >= 0, "fork receiver");
    if (child == 0) {
        int id = msgget(key, 0600);
        require(id == queue, "fork msgget");
        receive(id, 1, 1, "0123456789abcdef");
        receive(id, 3, 3, "after drain");
        send(id, 4, "fork response", 0);
        _exit(0);
    }
    send(queue, 3, "after drain", 0);
    receive(queue, 4, 4, "fork response");
    wait_ok(child);

    char decimal_key[32];
    snprintf(decimal_key, sizeof(decimal_key), "%d", key);
    char *const arguments[] = {argv[0], "child", decimal_key, NULL};
    require(posix_spawn(&child, argv[0], NULL, NULL, arguments, environ) == 0, "spawn");
    send(queue, 9, "spawn request", 0);
    receive(queue, 10, 10, "spawn response");
    wait_ok(child);

    struct sigaction action = { .sa_handler = alarm_handler, .sa_flags = SA_RESTART };
    require(sigemptyset(&action.sa_mask) == 0 && sigaction(SIGALRM, &action, NULL) == 0,
            "install timer handler");
    struct itimerval timer = { .it_value.tv_usec = 75000 };
    require(setitimer(ITIMER_REAL, &timer, NULL) == 0, "arm timer");
    require(msgrcv(queue, &msg, sizeof(msg.text), 0, 0) == -1 && errno == EINTR && interrupted,
            "signal interrupts receive");

    child = fork();
    require(child >= 0, "fork remover");
    if (child == 0) {
        usleep(100000);
        _exit(msgctl(queue, IPC_RMID, NULL) == 0 ? 0 : 1);
    }
    int original = queue;
    require(msgrcv(queue, &msg, sizeof(msg.text), 0, 0) == -1 && errno == EIDRM,
            "removed queue wakes receiver");
    wait_ok(child);
    queue = -1;
    require(msgctl(original, IPC_STAT, &state) == -1 && errno == EINVAL, "stale queue ID");
    require(msgget(key, 0) == -1 && errno == ENOENT, "removed key");
    queue = msgget(key, IPC_CREAT | IPC_EXCL | 0600);
    require(queue >= 0 && queue != original, "reuse key with new ID");
    puts("Darwin System V message queues passed");
    return 0;
}
