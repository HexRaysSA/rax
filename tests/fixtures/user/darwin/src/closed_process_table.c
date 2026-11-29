// Compare the Darwin process-table ABI using libSystem's sysctl and libproc.
#include <errno.h>
#include <libproc.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;
static pid_t child_to_reap;

static void require(int ok, const char *operation) {
    if (!ok) {
        fprintf(stderr, "%s: errno=%d\n", operation, errno);
        if (child_to_reap > 0) {
            kill(child_to_reap, SIGKILL);
            waitpid(child_to_reap, NULL, 0);
        }
        _exit(1);
    }
}

static int query(int selector, int value, void *output, size_t *length) {
    int oid[] = {CTL_KERN, KERN_PROC, selector, value};
    return sysctl(oid, 4, output, length, NULL, 0);
}

static struct kinfo_proc record_for_pid(pid_t pid) {
    struct kinfo_proc record;
    size_t length = sizeof(record);
    int result = query(KERN_PROC_PID, pid, &record, &length);
    require(result == 0 && length == sizeof(record) && record.kp_proc.p_pid == pid,
            "KERN_PROC_PID");
    return record;
}

static void check_lists(pid_t child) {
    // The native kernel includes unrelated processes. Check membership of
    // these two, and let the C API test check the complete closed listing.
    const int selectors[] = {KERN_PROC_ALL, KERN_PROC_UID, KERN_PROC_RUID};
    const int values[] = {0, (int)geteuid(), (int)getuid()};
    size_t length = 0;
    require(query(KERN_PROC_ALL, 0, NULL, &length) == 0 &&
            length >= 7 * sizeof(struct kinfo_proc), "process table size");
    size_t capacity = length + 64 * sizeof(struct kinfo_proc);
    struct kinfo_proc *records = malloc(capacity);
    require(records != NULL, "allocate process records");
    for (size_t selector = 0; selector < sizeof(selectors) / sizeof(*selectors); ++selector) {
        length = capacity;
        int result = selector == 0
            ? sysctlbyname("kern.proc.all", records, &length, NULL, 0)
            : query(selectors[selector], values[selector], records, &length);
        require(result == 0 && length % sizeof(*records) == 0, "filled process table");
        int self_found = 0;
        int child_found = 0;
        for (size_t i = 0; i < length / sizeof(*records); ++i) {
            self_found += records[i].kp_proc.p_pid == getpid();
            child_found += records[i].kp_proc.p_pid == child;
        }
        require(self_found == 1 && child_found == 1, "process table membership");
    }
    free(records);

    struct kinfo_proc short_output;
    memset(&short_output, 0xa5, sizeof(short_output));
    length = sizeof(short_output);
    require(query(KERN_PROC_ALL, 0, &short_output, &length) == -1 &&
            errno == ENOMEM && length == 0 && short_output.kp_proc.p_stat != (char)0xa5,
            "short process table copies one record and reports zero");

    struct kinfo_proc group;
    length = sizeof(group);
    require(query(KERN_PROC_PGRP, child, &group, &length) == 0 &&
            length == sizeof(group) && group.kp_proc.p_pid == child, "KERN_PROC_PGRP");
}

static void check_child_list(pid_t child) {
    pid_t pids[2] = {-1, -1};
    require(proc_listpids(PROC_PPID_ONLY, getpid(), pids, sizeof(*pids) + 1) == sizeof(*pids) &&
            pids[0] == child && pids[1] == -1, "libproc child PID and short buffer");
    pids[0] = -1;
    require(proc_listpids(PROC_PGRP_ONLY, child, pids, sizeof(pids)) == sizeof(*pids) &&
            pids[0] == child && pids[1] == -1, "libproc process-group filter");
    errno = 0;
    require(proc_listpids(PROC_ALL_PIDS, 0, pids, sizeof(*pids) - 1) == 0 && errno == ENOMEM,
            "libproc requires room for one PID");
}

int main(void) {
    struct kinfo_proc self = record_for_pid(getpid());
    require(self.kp_eproc.e_ppid == getppid() && self.kp_eproc.e_pgid == getpgrp() &&
            self.kp_eproc.e_pcred.p_ruid == getuid() && self.kp_eproc.e_ucred.cr_uid == geteuid(),
            "caller identity and credentials");

    int release[2], ready[2];
    require(pipe(release) == 0 && pipe(ready) == 0, "child pipes");
    pid_t child = fork();
    require(child >= 0, "fork");
    char byte;
    if (child == 0) {
        close(release[1]);
        close(ready[0]);
        require(setpgid(0, 0) == 0, "child private group");
        require(write(ready[1], "r", 1) == 1, "child ready");
        close(ready[1]);
        require(read(release[0], &byte, 1) == 1, "child release");
        close(release[0]);
        char *const args[] = {"true", NULL};
        execve("/usr/bin/true", args, environ);
        require(0, "exec installed true");
    }
    child_to_reap = child;
    close(release[0]);
    close(ready[1]);
    require(read(ready[0], &byte, 1) == 1 && byte == 'r', "parent receives readiness");
    close(ready[0]);

    struct kinfo_proc live = record_for_pid(child);
    require(live.kp_eproc.e_ppid == getpid() && live.kp_eproc.e_pgid == child &&
            strcmp(live.kp_proc.p_comm, self.kp_proc.p_comm) == 0 &&
            (live.kp_proc.p_flag & P_EXEC) == 0, "fork image and identity");
    check_lists(child);
    check_child_list(child);

    int status;
    require(kill(child, SIGSTOP) == 0, "stop child");
    require(waitpid(child, &status, WUNTRACED) == child && WIFSTOPPED(status), "wait for stop");
    require(record_for_pid(child).kp_proc.p_stat == SSTOP, "stopped record");
    require(kill(child, SIGCONT) == 0, "resume child");
    require(write(release[1], "r", 1) == 1, "parent releases child");
    close(release[1]);

    siginfo_t exited = {0};
    require(waitid(P_PID, child, &exited, WEXITED | WNOWAIT) == 0 &&
            exited.si_pid == child && exited.si_code == CLD_EXITED && exited.si_status == 0,
            "child exec and exit");
    struct kinfo_proc zombie = record_for_pid(child);
    require(zombie.kp_proc.p_stat == SZOMB && zombie.kp_proc.p_xstat == 0 &&
            (zombie.kp_proc.p_flag & P_EXEC) != 0 &&
            strcmp(zombie.kp_proc.p_comm, "true") == 0, "zombie retains exec image");
    check_child_list(child);
    pid_t waited = waitpid(child, &status, 0);
    if (waited == child) {
        child_to_reap = 0;
    }
    require(waited == child && WIFEXITED(status), "reap child");
    size_t length = sizeof(zombie);
    require(query(KERN_PROC_PID, child, &zombie, &length) == 0 && length == 0,
            "reaped PID disappears");
    require(proc_listpids(PROC_PPID_ONLY, getpid(), &child, sizeof(child)) == 0,
            "reaped child disappears from libproc");
    puts("process table covers fork, stop, exec, exit, and reap");
}
