#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/times.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define REQUIRE(value)                                                         \
    do {                                                                       \
        if (!(value)) {                                                        \
            fprintf(stderr, "line %d: %s failed (errno %d)\n", __LINE__,       \
                    #value, errno);                                            \
            _exit(1);                                                          \
        }                                                                      \
    } while (0)

static long long micros(struct rusage usage)
{
    return (long long)(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) * 1000000
        + usage.ru_utime.tv_usec + usage.ru_stime.tv_usec;
}

static long long clock_ns(clockid_t clock)
{
    struct timespec ts;
    REQUIRE(clock_gettime(clock, &ts) == 0);
    return (long long)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static struct rusage usage(int who)
{
    struct rusage result;
    memset(&result, 0xff, sizeof(result));
    REQUIRE(getrusage(who, &result) == 0);
    REQUIRE(result.ru_utime.tv_usec >= 0 && result.ru_utime.tv_usec < 1000000);
    REQUIRE(result.ru_stime.tv_usec >= 0 && result.ru_stime.tv_usec < 1000000);
    return result;
}

static void burn_cpu(void)
{
    volatile unsigned value = 17;
    const long long start = clock_ns(CLOCK_THREAD_CPUTIME_ID);
    do {
        for (unsigned i = 0; i < 4096; i++)
            value = 31u * value + i;
    } while (clock_ns(CLOCK_THREAD_CPUTIME_ID) - start < 45000000);
}

static void *worker(void *unused)
{
    (void)unused;
    const long long start = micros(usage(RUSAGE_THREAD));
    burn_cpu();
    REQUIRE(micros(usage(RUSAGE_THREAD)) > start + 30000);
    return NULL;
}

static void touch_memory(void)
{
    const size_t size = 16u * 1024 * 1024;
    volatile char *memory = mmap(NULL, size, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    REQUIRE(memory != MAP_FAILED);
    for (size_t offset = 0; offset < size; offset += 4096)
        memory[offset] = 1;
    const long peak = usage(RUSAGE_SELF).ru_maxrss;
    REQUIRE(peak >= 14 * 1024);
    REQUIRE(munmap((void *)memory, size) == 0);
    REQUIRE(usage(RUSAGE_SELF).ru_maxrss >= peak);
}

struct stat_ticks {
    long long self;
    long long children;
};

static struct stat_ticks read_stat(const char *path)
{
    char line[1024];
    FILE *file = fopen(path, "r");
    REQUIRE(file && fgets(line, sizeof(line), file) == line);
    REQUIRE(fclose(file) == 0);
    char *end_of_name = strrchr(line, ')');
    REQUIRE(end_of_name);
    struct stat_ticks ticks = {0, 0};
    char *next;
    char *field = strtok_r(end_of_name + 1, " ", &next);
    for (unsigned index = 3; index <= 17; index++) {
        REQUIRE(field);
        if (index >= 14 && index <= 15)
            ticks.self += strtoll(field, NULL, 10);
        else if (index >= 16)
            ticks.children += strtoll(field, NULL, 10);
        field = strtok_r(NULL, " ", &next);
    }
    return ticks;
}

static void check_children(void)
{
    const struct rusage initial = usage(RUSAGE_CHILDREN);
    pid_t child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        pid_t grandchild = fork();
        REQUIRE(grandchild >= 0);
        if (grandchild == 0) {
            burn_cpu();
            touch_memory();
            _exit(13);
        }
        int status;
        REQUIRE(waitpid(grandchild, &status, 0) == grandchild);
        REQUIRE(WIFEXITED(status) && WEXITSTATUS(status) == 13);
        REQUIRE(micros(usage(RUSAGE_CHILDREN)) >= 30000);
        burn_cpu();
        _exit(7);
    }

    siginfo_t info;
    struct rusage preview, waited;
    REQUIRE(syscall(SYS_waitid, P_PID, child, &info, WEXITED | WNOWAIT, &preview) == 0);
    REQUIRE(info.si_pid == child && info.si_code == CLD_EXITED && info.si_status == 7);
    REQUIRE(micros(preview) >= 60000 && preview.ru_maxrss >= 14 * 1024);
    const struct rusage pending = usage(RUSAGE_CHILDREN);
    REQUIRE(micros(pending) == micros(initial) && pending.ru_maxrss == initial.ru_maxrss);
    int status;
    REQUIRE(wait4(child, &status, 0, &waited) == child);
    REQUIRE(WIFEXITED(status) && WEXITSTATUS(status) == 7);
    REQUIRE(micros(waited) == micros(preview) && waited.ru_maxrss == preview.ru_maxrss);
    const struct rusage reaped = usage(RUSAGE_CHILDREN);
    const long long cpu_sum = micros(initial) + micros(waited);
    REQUIRE(micros(reaped) >= cpu_sum && micros(reaped) <= cpu_sum + 2);
    const long peak = initial.ru_maxrss > waited.ru_maxrss ? initial.ru_maxrss : waited.ru_maxrss;
    REQUIRE(reaped.ru_maxrss == peak);
    struct tms ticks;
    REQUIRE(times(&ticks) != (clock_t)-1);
    REQUIRE(ticks.tms_utime + ticks.tms_stime > 0);
    REQUIRE(ticks.tms_cutime + ticks.tms_cstime > 0);
    REQUIRE(read_stat("/proc/self/stat").children == ticks.tms_cutime + ticks.tms_cstime);

    struct sigaction ignored = {.sa_handler = SIG_IGN}, previous;
    REQUIRE(sigemptyset(&ignored.sa_mask) == 0);
    REQUIRE(sigaction(SIGCHLD, &ignored, &previous) == 0);
    child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        burn_cpu();
        _exit(0);
    }
    errno = 0;
    REQUIRE(waitpid(child, &status, 0) == -1 && errno == ECHILD);
    const struct rusage ignored_usage = usage(RUSAGE_CHILDREN);
    REQUIRE(micros(ignored_usage) == micros(reaped) && ignored_usage.ru_maxrss == reaped.ru_maxrss);
    REQUIRE(sigaction(SIGCHLD, &previous, NULL) == 0);
}

static void check_exec(void)
{
    char path[4096], peak[32], used[32], reaped[32];
    const ssize_t length = readlink("/proc/self/exe", path, sizeof(path) - 1);
    REQUIRE(length > 0 && (size_t)length < sizeof(path) - 1);
    path[length] = 0;
    const struct rusage own = usage(RUSAGE_SELF);
    REQUIRE(snprintf(peak, sizeof(peak), "%ld", own.ru_maxrss) > 0);
    REQUIRE(snprintf(used, sizeof(used), "%lld", micros(own)) > 0);
    REQUIRE(snprintf(reaped, sizeof(reaped), "%lld", micros(usage(RUSAGE_CHILDREN))) > 0);
    REQUIRE(fflush(stdout) == 0);
    execl(path, path, "--after-exec", peak, used, reaped, (char *)NULL);
    REQUIRE(0 && "exec");
}

int main(int argc, char **argv)
{
    if (argc == 5 && strcmp(argv[1], "--after-exec") == 0) {
        const struct rusage own = usage(RUSAGE_SELF);
        REQUIRE(own.ru_maxrss >= strtol(argv[2], NULL, 10));
        REQUIRE(micros(own) >= strtoll(argv[3], NULL, 10));
        REQUIRE(micros(usage(RUSAGE_CHILDREN)) == strtoll(argv[4], NULL, 10));
        return 0;
    }
    struct rusage invalid;
    errno = 0;
    REQUIRE(getrusage(77, &invalid) == -1 && errno == EINVAL);
    clockid_t dynamic;
    struct timespec resolution;
    REQUIRE(pthread_getcpuclockid(pthread_self(), &dynamic) == 0);
    REQUIRE(clock_getres(dynamic, &resolution) == 0);
    REQUIRE(resolution.tv_nsec > 0);
    const long long base_clock = clock_ns(dynamic);
    burn_cpu();
    REQUIRE(clock_ns(dynamic) > base_clock + 30000000);

    const long long self = micros(usage(RUSAGE_SELF));
    const long long thread = micros(usage(RUSAGE_THREAD));
    const long long cpu = clock_ns(CLOCK_PROCESS_CPUTIME_ID);
    pthread_t other;
    REQUIRE(pthread_create(&other, NULL, worker, NULL) == 0);
    REQUIRE(pthread_join(other, NULL) == 0);
    REQUIRE(micros(usage(RUSAGE_SELF)) > self + 30000);
    REQUIRE(clock_ns(CLOCK_PROCESS_CPUTIME_ID) > cpu + 30000000);
    REQUIRE(self - thread + 15000
            < micros(usage(RUSAGE_SELF)) - micros(usage(RUSAGE_THREAD)));
    const struct stat_ticks process = read_stat("/proc/self/stat");
    const struct stat_ticks leader = read_stat("/proc/thread-self/stat");
    REQUIRE(process.self > leader.self);
    puts("process accounting includes worker CPU after thread exit");

    touch_memory();
    puts("peak guest RSS survives unmapping");
    check_children();
    puts("wait returns descendant usage and accounts for it once");
    check_exec();
    return 1;
}
