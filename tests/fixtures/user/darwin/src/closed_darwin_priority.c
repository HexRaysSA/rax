#include <errno.h>
#include <libproc.h>
#include <limits.h>
#include <mach/mach.h>
#include <mach/policy.h>
#include <pthread.h>
#include <spawn.h>
#include <stdbool.h>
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

static void check_thread_list(int flavor, uint64_t key) {
    uint64_t keys[16] = {0};
    int bytes = proc_pidinfo(getpid(), flavor, 0, keys, sizeof keys);
    require(bytes > 0 && bytes <= (int)sizeof keys && bytes % (int)sizeof keys[0] == 0,
            "list task threads");
    for (size_t index = 0; index < (size_t)bytes / sizeof keys[0]; ++index) {
        if (keys[index] == key) return;
    }
    require(0, "self thread in list");
}

static void check_scheduling_info(int nice, bool forked) {
    policy_timeshare_base_data_t task = {0};
    mach_msg_type_number_t count = POLICY_TIMESHARE_BASE_COUNT;
    require(task_info(mach_task_self(), TASK_SCHED_TIMESHARE_INFO, (task_info_t)&task,
                      &count) == KERN_SUCCESS && count == POLICY_TIMESHARE_BASE_COUNT,
            "task timeshare info");
    policy_fifo_base_data_t fifo = {0};
    count = POLICY_FIFO_BASE_COUNT;
    require(task_info(mach_task_self(), TASK_SCHED_FIFO_INFO, (task_info_t)&fifo,
                      &count) == KERN_INVALID_POLICY,
            "FIFO query on timeshare task");

    mach_port_t thread = mach_thread_self();
    thread_extended_info_data_t ext = {0};
    count = THREAD_EXTENDED_INFO_COUNT;
    require(thread_info(thread, THREAD_EXTENDED_INFO, (thread_info_t)&ext,
                        &count) == KERN_SUCCESS && count == THREAD_EXTENDED_INFO_COUNT,
            "thread extended info");
    int expected = 31 - nice;
    if (expected > ext.pth_maxpriority) expected = ext.pth_maxpriority;
    require(task.base_priority == expected, "task base reflects nice");
    int thread_base = ext.pth_maxpriority < 31 ? ext.pth_maxpriority : 31;
    if (ext.pth_priority != (forked ? expected : thread_base)) {
        fprintf(stderr, "nice=%d forked=%d task=%d thread=%d ceiling=%d main=%d\n",
                nice, forked, task.base_priority, ext.pth_priority,
                ext.pth_maxpriority, pthread_main_np());
    }
    require(ext.pth_priority == (forked ? expected : thread_base),
            "thread base follows fork or exec policy");
    policy_timeshare_info_data_t timeshare = {0};
    count = POLICY_TIMESHARE_INFO_COUNT;
    require(thread_info(thread, THREAD_SCHED_TIMESHARE_INFO, (thread_info_t)&timeshare,
                        &count) == KERN_SUCCESS && count == POLICY_TIMESHARE_INFO_COUNT &&
                timeshare.base_priority == ext.pth_priority,
            "thread timeshare priority");

    thread_identifier_info_data_t id = {0};
    count = THREAD_IDENTIFIER_INFO_COUNT;
    require(thread_info(thread, THREAD_IDENTIFIER_INFO, (thread_info_t)&id,
                        &count) == KERN_SUCCESS,
            "thread identifiers");
    require(mach_port_deallocate(mach_task_self(), thread) == KERN_SUCCESS,
            "release thread port");

    struct proc_taskinfo task_info = {0};
    require(proc_pidinfo(getpid(), PROC_PIDTASKINFO, 0, &task_info, sizeof task_info) ==
                sizeof task_info && task_info.pti_priority == task.base_priority,
            "libproc task priority");
    struct proc_threadinfo thread_info = {0};
    require(proc_pidinfo(getpid(), PROC_PIDTHREADID64INFO, id.thread_id, &thread_info,
                        sizeof thread_info) == sizeof thread_info &&
                thread_info.pth_priority == ext.pth_priority,
            "libproc thread priority by ID");
    require(proc_pidinfo(getpid(), PROC_PIDTHREADINFO, id.thread_handle, &thread_info,
                        sizeof thread_info) == sizeof thread_info &&
                thread_info.pth_priority == ext.pth_priority,
            "libproc thread priority by handle");
    check_thread_list(PROC_PIDLISTTHREADS, id.thread_handle);
    check_thread_list(28, id.thread_id); // PROC_PIDLISTTHREADIDS
}

static void *check_pthread_priority(void *opaque) {
    check_scheduling_info(*(const int *)opaque, false);
    return NULL;
}

static void reap_ok(pid_t pid) {
    int status = 0;
    require(waitpid(pid, &status, 0) == pid, "waitpid");
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "child exit status");
}

static void check_family(const char *self) {
    require(setsid() == getpid(), "isolated session");
    int initial = priority(PRIO_PROCESS, 0);
    check_scheduling_info(initial, true);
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
    check_scheduling_info(PRIO_MAX, true);
    pthread_t worker;
    int worker_nice = PRIO_MAX;
    require(pthread_create(&worker, NULL, check_pthread_priority, &worker_nice) == 0,
            "start thread with default QoS");
    require(pthread_join(worker, NULL) == 0, "join default-priority thread");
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
        int expected = atoi(argv[2]);
        require(priority(PRIO_PROCESS, 0) == expected, "inherited image priority");
        check_scheduling_info(expected, false);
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
