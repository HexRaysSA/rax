#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

static void require(int condition, const char *message) {
    if (!condition) {
        fprintf(stderr, "%s (errno %d)\n", message, errno);
        exit(1);
    }
}

static int priority(int which, id_t who) {
    errno = 0;
    int nice = getpriority(which, who);
    require(errno == 0, "getpriority");
    return nice;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "exec-child") == 0) {
        require(priority(PRIO_PROCESS, 0) == 8, "exec keeps child nice");
        require(priority(PRIO_PROCESS, getppid()) == 4, "query parent from child");
        return 0;
    }

    require(setpriority(PRIO_PROCESS, 0, 4) == 0, "set parent nice");
    int ready[2], resume[2];
    require(pipe(ready) == 0 && pipe(resume) == 0, "create synchronization pipes");
    pid_t child = fork();
    require(child >= 0, "fork");
    if (child == 0) {
        close(ready[0]);
        close(resume[1]);
        require(priority(PRIO_PROCESS, 0) == 4, "fork inherits nice");
        require(setpgid(0, 0) == 0, "create child process group");
        require(write(ready[1], "r", 1) == 1, "child ready");
        close(ready[1]);
        char byte;
        require(read(resume[0], &byte, 1) == 1, "wait for parent priority update");
        close(resume[0]);
        require(priority(PRIO_PROCESS, 0) == 8, "see parent priority update");
        execl("/proc/self/exe", argv[0], "exec-child", (char *)NULL);
        require(0, "exec child");
    }

    close(ready[1]);
    close(resume[0]);
    char byte;
    require(read(ready[0], &byte, 1) == 1, "wait for child");
    close(ready[0]);
    require(priority(PRIO_PROCESS, child) == 4, "parent sees child nice");
    require(priority(PRIO_PGRP, child) == 4, "parent sees child group nice");
    require(setpriority(PRIO_PGRP, child, 8) == 0, "set child group nice");
    require(priority(PRIO_PROCESS, child) == 8, "group update reaches child");
    require(priority(PRIO_PROCESS, 0) == 4, "parent group keeps its nice");
    require(write(resume[1], "r", 1) == 1, "resume child");
    close(resume[1]);

    siginfo_t status = {0};
    require(waitid(P_PID, child, &status, WEXITED | WNOWAIT) == 0 &&
            status.si_code == CLD_EXITED && status.si_status == 0, "wait for child exit");
    require(priority(PRIO_PROCESS, child) == 8, "zombie keeps its nice until reap");
    require(waitpid(child, NULL, 0) == child, "reap child");
    errno = 0;
    require(getpriority(PRIO_PROCESS, child) == -1 && errno == ESRCH, "reaped task disappears");
    puts("Linux process family priorities passed");
    return 0;
}
