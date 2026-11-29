#include <errno.h>
#include <limits.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

static void require(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "%s (errno %d)\n", what, errno);
        exit(1);
    }
}

static int priority(int which, id_t who) {
    errno = 0;
    int value = getpriority(which, who);
    require(errno == 0, "getpriority");
    return value;
}

static void reap_ok(pid_t pid) {
    int status = 0;
    require(waitpid(pid, &status, 0) == pid, "waitpid");
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "child exit status");
}

static void check_family(const char *self) {
    require(setsid() == getpid(), "isolated session");
    int initial = priority(PRIO_PROCESS, 0);
    require(priority(PRIO_PROCESS, getpid()) == initial, "explicit self PID");
    require(priority(PRIO_PGRP, 0) == initial, "implicit group");
    require(priority(PRIO_USER, 0) <= initial, "implicit effective UID");
    require(priority(PRIO_USER, geteuid()) <= initial, "explicit effective UID");
    require(getpriority(PRIO_PROCESS, (id_t)-1) == -1 && errno == EINVAL,
            "invalid PID argument");
    require(getpriority(INT_MAX, 0) == -1 && errno == EINVAL, "invalid selector");

    int ready[2], proceed[2];
    require(pipe(ready) == 0 && pipe(proceed) == 0, "create pipes");
    pid_t child = fork();
    require(child >= 0, "fork family child");
    if (child == 0) {
        close(ready[0]);
        close(proceed[1]);
        require(priority(PRIO_PROCESS, 0) == initial, "fork inheritance");
        require(setpriority(PRIO_PROCESS, 0, INT_MAX) == 0, "clamp high nice");
        require(priority(PRIO_PROCESS, 0) == PRIO_MAX, "clamped nice");
        require(write(ready[1], "r", 1) == 1, "signal readiness");
        close(ready[1]);
        char byte;
        require(read(proceed[0], &byte, 1) == 1, "wait for parent");
        close(proceed[0]);
        require(priority(PRIO_PGRP, getpgrp()) == PRIO_MAX, "group update");
        if (geteuid() != 0) {
            require(setpriority(PRIO_PROCESS, 0, PRIO_MIN) == -1 && errno == EACCES,
                    "unprivileged priority increase");
        }
        require(setpgid(0, 0) == 0, "move child into its own group");
        execl(self, self, "exec", "20", (char *)NULL);
        require(0, "exec priority check");
    }
    close(ready[1]);
    close(proceed[0]);
    char byte;
    require(read(ready[0], &byte, 1) == 1, "wait for child ready");
    close(ready[0]);
    require(priority(PRIO_PROCESS, child) == PRIO_MAX, "query other PID");
    require(priority(PRIO_PGRP, 0) == initial, "highest group priority");
    if (initial < PRIO_MAX && geteuid() != 0) {
        require(setpriority(PRIO_PGRP, 0, PRIO_MAX - 1) == 0, "group returns last result");
        require(priority(PRIO_PROCESS, child) == PRIO_MAX, "group preserves refused change");
        require(priority(PRIO_PROCESS, 0) == PRIO_MAX - 1, "group applies allowed change");
    }
    require(setpriority(PRIO_PGRP, getpgrp(), PRIO_MAX) == 0, "set group priority");
    require(priority(PRIO_PROCESS, 0) == PRIO_MAX, "group updated self");
    require(write(proceed[1], "g", 1) == 1, "release child");
    close(proceed[1]);

    siginfo_t report = {0};
    require(waitid(P_PID, (id_t)child, &report, WEXITED | WNOWAIT) == 0 &&
                report.si_pid == child && report.si_code == CLD_EXITED &&
                report.si_status == 0,
            "exec inherited nice");
    require(getpriority(PRIO_PROCESS, child) == -1 && errno == ESRCH,
            "zombie unavailable by PID");
    require(priority(PRIO_PGRP, child) == PRIO_MAX, "zombie group priority");
    require(setpriority(PRIO_PGRP, child, PRIO_MAX) == -1 && errno == ESRCH,
            "zombie group cannot be updated");
    reap_ok(child);
    require(getpriority(PRIO_PGRP, child) == -1 && errno == ESRCH, "reaped group");

    char *const args[] = {(char *)self, "exec", "20", NULL};
    char *const env[] = {NULL};
    pid_t spawned = 0;
    require(posix_spawn(&spawned, self, NULL, NULL, args, env) == 0, "posix_spawn");
    reap_ok(spawned);
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "exec") == 0) {
        require(priority(PRIO_PROCESS, 0) == atoi(argv[2]), "inherited image priority");
        return 0;
    }
    pid_t worker = fork();
    require(worker >= 0, "fork session worker");
    if (worker == 0) {
        check_family(argv[0]);
        return 0;
    }
    reap_ok(worker);
    puts("Darwin process priorities passed");
    return 0;
}
