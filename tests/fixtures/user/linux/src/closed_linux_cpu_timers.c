#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define REQUIRE(condition)                                                      \
    do {                                                                        \
        if (!(condition)) {                                                     \
            fprintf(stderr, "line %d: %s failed (errno %d)\n", __LINE__,         \
                    #condition, errno);                                         \
            _exit(1);                                                           \
        }                                                                       \
    } while (0)

static long long ns(struct timespec value)
{
    return (long long)value.tv_sec * 1000000000 + value.tv_nsec;
}

static long long thread_time(void)
{
    struct timespec value;
    REQUIRE(clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) == 0);
    return ns(value);
}

static void burn_cpu(long long nanoseconds)
{
    const long long start = thread_time();
    volatile unsigned value = 17;
    do {
        for (unsigned i = 0; i < 1024; i++)
            value = 31u * value + i;
    } while (thread_time() - start < nanoseconds);
}

static sigset_t signal_set(int signal)
{
    sigset_t result;
    REQUIRE(sigemptyset(&result) == 0);
    REQUIRE(sigaddset(&result, signal) == 0);
    return result;
}

static void expect_signal(int signal, siginfo_t *info)
{
    const sigset_t set = signal_set(signal);
    const struct timespec immediate = {0, 0};
    REQUIRE(sigtimedwait(&set, info, &immediate) == signal);
}

struct peer_timer {
    clockid_t target;
    timer_t timer;
};

static void *observe_parked_thread(void *opaque)
{
    struct peer_timer *peer = opaque;
    struct sigevent event = {
        .sigev_notify = SIGEV_SIGNAL,
        .sigev_signo = SIGUSR1,
        .sigev_value.sival_int = 42,
    };
    const struct itimerspec new = {
        .it_value = {.tv_nsec = 75000000},
        .it_interval = {.tv_nsec = 160000000},
    };
    REQUIRE(timer_create(peer->target, &event, &peer->timer) == 0);
    REQUIRE(timer_settime(peer->timer, 0, &new, NULL) == 0);
    burn_cpu(100000000);

    sigset_t pending;
    REQUIRE(sigpending(&pending) == 0);
    REQUIRE(sigismember(&pending, SIGUSR1) == 0);
    struct itimerspec current;
    REQUIRE(timer_gettime(peer->timer, &current) == 0);
    REQUIRE(ns(current.it_value) > 40000000);
    REQUIRE(ns(current.it_interval) == 160000000);
    return NULL;
}

static void *take_periodic_signal(void *opaque)
{
    const struct peer_timer *peer = opaque;
    siginfo_t info;
    expect_signal(SIGUSR1, &info);
    REQUIRE(info.si_code == SI_TIMER && info.si_value.sival_int == 42 && info.si_overrun == 0);

    burn_cpu(185000000);
    sigset_t pending;
    REQUIRE(sigpending(&pending) == 0);
    REQUIRE(sigismember(&pending, SIGUSR1) == 0);
    struct itimerspec current;
    REQUIRE(timer_gettime(peer->timer, &current) == 0);
    REQUIRE(ns(current.it_value) > 50000000 && ns(current.it_value) <= 160000000);
    return NULL;
}

static void check_parked_thread(void)
{
    struct peer_timer peer;
    pthread_t worker;
    REQUIRE(pthread_getcpuclockid(pthread_self(), &peer.target) == 0);
    REQUIRE(pthread_create(&worker, NULL, observe_parked_thread, &peer) == 0);
    REQUIRE(pthread_join(worker, NULL) == 0);

    burn_cpu(100000000);
    REQUIRE(pthread_create(&worker, NULL, take_periodic_signal, &peer) == 0);
    REQUIRE(pthread_join(worker, NULL) == 0);
    REQUIRE(timer_delete(peer.timer) == 0);
}

static void *park_until_readable(void *opaque)
{
    const int *reader = opaque;
    char byte = 0;
    REQUIRE(read(*reader, &byte, 1) == 1 && byte == 'x');
    return NULL;
}

static void check_exited_thread(void)
{
    int pair[2];
    pthread_t worker;
    clockid_t target;
    timer_t timer;
    struct sigevent event = {.sigev_notify = SIGEV_NONE};
    const struct itimerspec start = {
        .it_value = {.tv_sec = 1},
        .it_interval = {.tv_sec = 1},
    };

    REQUIRE(pipe(pair) == 0);
    REQUIRE(pthread_create(&worker, NULL, park_until_readable, &pair[0]) == 0);
    REQUIRE(pthread_getcpuclockid(worker, &target) == 0);
    REQUIRE(timer_create(target, &event, &timer) == 0);
    REQUIRE(timer_settime(timer, 0, &start, NULL) == 0);
    REQUIRE(write(pair[1], "x", 1) == 1);
    REQUIRE(pthread_join(worker, NULL) == 0);
    REQUIRE(close(pair[0]) == 0 && close(pair[1]) == 0);

    struct itimerspec current;
    REQUIRE(timer_gettime(timer, &current) == 0);
    REQUIRE(ns(current.it_value) == 0 && ns(current.it_interval) == 0);
    errno = 0;
    REQUIRE(timer_settime(timer, 0, &start, NULL) == -1 && errno == ESRCH);
    REQUIRE(timer_delete(timer) == 0);
}

static void *burn_for_process_timer(void *unused)
{
    (void)unused;
    burn_cpu(135000000);
    return NULL;
}

static void check_process_timers(void)
{
    const struct itimerval virt = {.it_value = {.tv_usec = 55000}};
    const struct itimerval prof = {.it_value = {.tv_usec = 80000}};
    pthread_t worker;
    timer_t process_timer;
    struct sigevent event = {
        .sigev_notify = SIGEV_SIGNAL,
        .sigev_signo = SIGUSR2,
        .sigev_value.sival_int = 45,
    };
    struct itimerspec absolute = {0};
    REQUIRE(clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &absolute.it_value) == 0);
    absolute.it_value.tv_nsec += 95000000;
    if (absolute.it_value.tv_nsec >= 1000000000) {
        absolute.it_value.tv_sec++;
        absolute.it_value.tv_nsec -= 1000000000;
    }
    REQUIRE(timer_create(CLOCK_PROCESS_CPUTIME_ID, &event, &process_timer) == 0);
    REQUIRE(timer_settime(process_timer, TIMER_ABSTIME, &absolute, NULL) == 0);
    REQUIRE(setitimer(ITIMER_VIRTUAL, &virt, NULL) == 0);
    REQUIRE(setitimer(ITIMER_PROF, &prof, NULL) == 0);

    pid_t child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        burn_cpu(135000000);
        _exit(0);
    }
    int status;
    REQUIRE(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    sigset_t pending;
    REQUIRE(sigpending(&pending) == 0);
    REQUIRE(sigismember(&pending, SIGUSR2) == 0);
    REQUIRE(sigismember(&pending, SIGVTALRM) == 0);
    REQUIRE(sigismember(&pending, SIGPROF) == 0);

    REQUIRE(pthread_create(&worker, NULL, burn_for_process_timer, NULL) == 0);
    REQUIRE(pthread_join(worker, NULL) == 0);
    siginfo_t info;
    expect_signal(SIGVTALRM, &info);
    expect_signal(SIGPROF, &info);
    expect_signal(SIGUSR2, &info);
    REQUIRE(info.si_code == SI_TIMER && info.si_value.sival_int == 45);
    REQUIRE(timer_delete(process_timer) == 0);

    struct itimerval remaining;
    REQUIRE(getitimer(ITIMER_VIRTUAL, &remaining) == 0);
    REQUIRE(remaining.it_value.tv_sec == 0 && remaining.it_value.tv_usec == 0);
    REQUIRE(getitimer(ITIMER_PROF, &remaining) == 0);
    REQUIRE(remaining.it_value.tv_sec == 0 && remaining.it_value.tv_usec == 0);
}

int main(void)
{
    sigset_t blocked = signal_set(SIGUSR1);
    REQUIRE(sigaddset(&blocked, SIGUSR2) == 0);
    REQUIRE(sigaddset(&blocked, SIGVTALRM) == 0);
    REQUIRE(sigaddset(&blocked, SIGPROF) == 0);
    REQUIRE(pthread_sigmask(SIG_BLOCK, &blocked, NULL) == 0);

    check_parked_thread();
    puts("a parked thread's CPU timer excludes other threads");
    check_exited_thread();
    check_process_timers();
    puts("expired thread clocks and process interval timers match Linux");
    return 0;
}
