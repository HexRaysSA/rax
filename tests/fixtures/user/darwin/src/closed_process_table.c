// Compare the Darwin process-table ABI using libSystem's sysctl and libproc.
#include <errno.h>
#include <fcntl.h>
#include <libproc.h>
#include <limits.h>
#include <mach/mach.h>
#include <signal.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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

static int procargs(int flavor, pid_t pid, void *output, size_t *length) {
    int oid[] = {CTL_KERN, flavor, pid};
    return sysctl(oid, 3, output, length, NULL, 0);
}

static int check_arguments(int flavor, pid_t pid, const char *argument) {
    char bytes[32768];
    const char environment[] = "RAX_PROCARGS_ENV=visible-in-fork";
    size_t need = 0, length = sizeof(bytes);
    require(procargs(flavor, pid, NULL, &need) == 0 && need > 0, "argument size query");
    require(procargs(flavor, pid, bytes, &length) == 0 && length <= need, "argument copy");
    if (flavor == KERN_PROCARGS2) {
        int count = 0;
        memcpy(&count, bytes, sizeof(count));
        require(count == 2 && need - length < sizeof(count), "argument count and alignment");
        char short_copy[8] = {0};
        size_t short_size = sizeof(short_copy);
        require(procargs(flavor, pid, short_copy, &short_size) == 0 &&
                short_size == sizeof(short_copy) && memcmp(short_copy, bytes, sizeof(count)) == 0 &&
                memcmp(short_copy + sizeof(count), "\0\0\0\0", 4) == 0,
                "argument short copy");
    }
    require(memmem(bytes, length, argument, strlen(argument)) != NULL, "current argument bytes");
    return memmem(bytes, length, environment, sizeof(environment) - 1) != NULL;
}

static void check_missing_arguments(pid_t pid) {
    size_t length = 0;
    errno = 0;
    require(procargs(KERN_PROCARGS2, pid, NULL, &length) == -1 && errno == EINVAL,
            "missing or exited process arguments");
}

static void check_path(pid_t pid, const char *path) {
    size_t length = strlen(path);
    char actual[PROC_PIDPATHINFO_MAXSIZE + 1];
    char expected[PROC_PIDPATHINFO_MAXSIZE];
    for (size_t size = PROC_PIDPATHINFO_SIZE; size <= sizeof(expected); size *= 4) {
        memset(actual, 0xa5, sizeof(actual));
        memset(expected, 0, size);
        memcpy(expected + size - length - 1, path, length);
        memmove(expected, expected + size - length - 1, length + 1);
        errno = 0;
        require(proc_pidinfo(pid, PROC_PIDPATHINFO, 0, actual, (int)size) == 0 &&
                errno == 0 && memcmp(actual, expected, size) == 0 &&
                (unsigned char)actual[size] == 0xa5, "executable path copy-out");
    }
    require(proc_pidpath(pid, actual, sizeof(expected)) == (int)length &&
            strcmp(actual, path) == 0, "libproc executable path");
}

static void check_path_error(pid_t pid, int size, int error) {
    unsigned char buffer[PROC_PIDPATHINFO_MAXSIZE + 1];
    memset(buffer, 0xa5, sizeof(buffer));
    errno = 0;
    require(proc_pidinfo(pid, PROC_PIDPATHINFO, 0, buffer, size) == 0 && errno == error,
            "executable path error");
    for (size_t i = 0; i < sizeof(buffer); ++i) {
        require(buffer[i] == 0xa5, "executable path error preserves buffer");
    }
}

static void check_path_audittoken(const char *path) {
    audit_token_t token = {0};
    mach_msg_type_number_t count = TASK_AUDIT_TOKEN_COUNT;
    char buffer[PROC_PIDPATHINFO_SIZE];
    require(task_info(mach_task_self(), TASK_AUDIT_TOKEN, (task_info_t)&token, &count) == KERN_SUCCESS &&
            count == TASK_AUDIT_TOKEN_COUNT, "executable process version");
    require(proc_pidpath_audittoken(&token, buffer, sizeof(buffer)) == (int)strlen(path) &&
            strcmp(buffer, path) == 0, "libproc executable path with generation");
    token.val[7] ^= 1;
    errno = 0;
    require(proc_pidpath_audittoken(&token, buffer, sizeof(buffer)) == 0 && errno == ESRCH,
            "executable path rejects stale generation");
}

static int check_installed_arguments(void) {
    char *const args[] = {"/bin/sleep", "60", NULL};
    char *const env[] = {"RAX_PROCARGS_ENV=visible-in-fork", NULL};
    pid_t child;
    require(posix_spawn(&child, args[0], NULL, NULL, args, env) == 0, "spawn installed sleep");
    child_to_reap = child;
    check_path(child, "/bin/sleep");
    int visible = check_arguments(KERN_PROCARGS2, child, "60");
    require(check_arguments(KERN_PROCARGS, child, "60") == visible,
            "installed environment visibility agrees across sysctl flavors");
    int status;
    require(kill(child, SIGTERM) == 0, "terminate installed sleep");
    pid_t waited = waitpid(child, &status, 0);
    if (waited == child) {
        child_to_reap = 0;
    }
    require(waited == child && WIFSIGNALED(status) && WTERMSIG(status) == SIGTERM,
            "reap installed sleep");
    return visible;
}

static void workspace_path(char *output, const char *root, const char *name) {
    int length = snprintf(output, PATH_MAX, "%s/%s", root, name);
    require(length > 0 && length < PATH_MAX, "workspace path capacity");
}

static void copy_executable(const char *source, const char *destination) {
    int input = open(source, O_RDONLY);
    int output = open(destination, O_WRONLY | O_CREAT | O_EXCL, 0700);
    require(input >= 0 && output >= 0, "open executable for copy");
    char bytes[4096];
    ssize_t available;
    while ((available = read(input, bytes, sizeof(bytes))) > 0) {
        ssize_t offset = 0;
        while (offset < available) {
            ssize_t written = write(output, bytes + offset, (size_t)(available - offset));
            require(written > 0, "copy executable bytes");
            offset += written;
        }
    }
    require(available == 0 && close(input) == 0 && close(output) == 0, "close executable copy");
}

static void check_workspace_executable(const char *self) {
    const char *workspace = getenv("RAX_PROCARGS_WORKSPACE");
    require(workspace != NULL, "executable workspace");
    char scratch[PATH_MAX], root[PATH_MAX];
    workspace_path(scratch, workspace, "pidpath.XXXXXX");
    require(mkdtemp(scratch) != NULL && realpath(scratch, root) != NULL, "executable workspace directory");
    char image[PATH_MAX], moved[PATH_MAX], first[PATH_MAX], second[PATH_MAX], launch[PATH_MAX];
    workspace_path(image, root, "image");
    workspace_path(moved, root, "moved");
    workspace_path(first, root, "z-first");
    workspace_path(second, root, "a-second");
    workspace_path(launch, root, "launch");
    copy_executable(self, image);
    require(link(image, first) == 0 && link(image, second) == 0 && symlink("image", launch) == 0,
            "executable link aliases");

    int ready[2], request[2];
    posix_spawn_file_actions_t actions;
    require(pipe(ready) == 0 && pipe(request) == 0 && posix_spawn_file_actions_init(&actions) == 0 &&
            posix_spawn_file_actions_adddup2(&actions, request[0], STDIN_FILENO) == 0 &&
            posix_spawn_file_actions_adddup2(&actions, ready[1], STDOUT_FILENO) == 0 &&
            posix_spawn_file_actions_addclose(&actions, ready[0]) == 0 &&
            posix_spawn_file_actions_addclose(&actions, ready[1]) == 0 &&
            posix_spawn_file_actions_addclose(&actions, request[0]) == 0 &&
            posix_spawn_file_actions_addclose(&actions, request[1]) == 0, "executable control pipes");
    char *const args[] = {launch, "rax-pidpath-child", moved, NULL};
    pid_t child;
    require(posix_spawn(&child, launch, &actions, NULL, args, environ) == 0, "launch linked workspace executable");
    child_to_reap = child;
    require(posix_spawn_file_actions_destroy(&actions) == 0 &&
            close(ready[1]) == 0 && close(request[0]) == 0, "close unused parent descriptors");
    char marker;
    require(read(ready[0], &marker, 1) == 1 && marker == 'R', "workspace executable is running");
    check_path(child, image);
    struct stat stat_result;
    require(stat(second, &stat_result) == 0, "select alternate executable name");
    check_path(child, second);
    require(rename(image, moved) == 0, "rename live executable");
    check_path(child, moved);
    // An unrelated lookup of either hard link can change the name reported
    // by libproc during the pipe round trip. Keep a single name across fork,
    // then restore the link order for the selected-name removal check.
    require(unlink(first) == 0 && unlink(second) == 0, "isolate renamed executable");
    require(write(request[1], "F", 1) == 1 && close(request[1]) == 0 &&
            read(ready[0], &marker, 1) == 1 && marker == 'F' && close(ready[0]) == 0,
            "fork inherits renamed executable");
    require(link(moved, first) == 0 && link(moved, second) == 0 &&
            stat(moved, &stat_result) == 0, "restore executable aliases");
    require(unlink(moved) == 0, "remove executable's selected name");
    check_path(child, first);
    require(unlink(first) == 0 && unlink(second) == 0, "remove remaining executable links");
    check_path_error(child, PROC_PIDPATHINFO_SIZE, ENOENT);
    copy_executable(self, moved);
    check_path_error(child, PROC_PIDPATHINFO_SIZE, ENOENT);
    require(kill(child, SIGKILL) == 0, "terminate workspace executable");
    int status;
    pid_t waited = waitpid(child, &status, 0);
    if (waited == child) {
        child_to_reap = 0;
    }
    require(waited == child && WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL,
            "reap workspace executable");
    require(unlink(launch) == 0 && unlink(moved) == 0 && rmdir(root) == 0, "remove executable workspace");
}

int main(int argc, char **argv) {
    if (argc == 3 && strcmp(argv[1], "rax-pidpath-child") == 0) {
        require(write(STDOUT_FILENO, "R", 1) == 1, "notify executable parent");
        char command;
        require(read(STDIN_FILENO, &command, 1) == 1 && command == 'F', "receive fork request");
        pid_t child = fork();
        require(child >= 0, "fork renamed executable");
        if (child == 0) {
            check_path(getpid(), argv[2]);
            _exit(0);
        }
        child_to_reap = child;
        int status;
        pid_t waited = waitpid(child, &status, 0);
        if (waited == child) {
            child_to_reap = 0;
        }
        require(waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0,
                "reap fork of renamed executable");
        require(write(STDOUT_FILENO, "F", 1) == 1, "report inherited executable path");
        for (;;) {
            pause();
        }
    }
    require(argc == 2 && strcmp(argv[1], "rax-original") == 0, "argument fixture inputs");
    char image_path[PATH_MAX];
    require(realpath(argv[0], image_path) != NULL, "resolve fixture executable");
    check_path(getpid(), image_path);
    check_path_audittoken(image_path);
    check_path_error(getpid(), PROC_PIDPATHINFO_SIZE - 1, ENOMEM);
    check_path_error(getpid(), PROC_PIDPATHINFO_MAXSIZE + 1, EOVERFLOW);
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
        memcpy(argv[1], "rax-modified", sizeof("rax-modified"));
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
    check_path(child, image_path);
    require(check_arguments(KERN_PROCARGS2, child, "rax-modified"),
            "KERN_PROCARGS2 includes the forked fixture's environment");
    require(check_arguments(KERN_PROCARGS, child, "rax-modified"),
            "KERN_PROCARGS includes the forked fixture's environment");
    require(strcmp(argv[1], "rax-original") == 0, "fork argument memory is private");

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
    check_path_error(child, PROC_PIDPATHINFO_SIZE, ESRCH);
    check_missing_arguments(child);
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
    check_missing_arguments(waited);
    check_path_error(waited, PROC_PIDPATHINFO_SIZE, ESRCH);
    int visible = check_installed_arguments();
    check_workspace_executable(image_path);
    puts("process table and live arguments cover fork, stop, exec, exit, and reap");
    printf("installed sleep environment visible: %d\n", visible);
}
