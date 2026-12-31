// Dumps a macOS kernel's sysctl subtrees as the sysctl metadata calls
// report them, one node per line, tab-separated: the name ({0,1}), the
// OID, the kind and format ({0,4}), and the description ({0,5}); interior
// nodes first, then every leaf {0,2} visits under the subtree.
//
//   xcrun clang -O1 -o sysctl_dump tools/user/darwin/sysctl_dump.c
//   ./sysctl_dump hw machdep > hw-machdep-arm64.tsv
//
// With -v first, a sixth field holds each leaf's value in hexadecimal ("-"
// for an interior node or a value the kernel refuses). rax-user on a host
// other than macOS reads such a dump from its --sysroot (make_sysroot.sh).
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

static int name2oid(const char *n, int *oid) {
    int q[2] = {0, 3};
    size_t len = CTL_MAXNAME * sizeof(int);
    if (sysctl(q, 2, oid, &len, (void *)n, strlen(n))) return -1;
    return (int)(len / sizeof(int));
}

static void field(const char *s) {
    for (; *s; s++) {
        if (*s == '\t' || *s == '\n' || *s == '\\')
            printf("\\%c", *s == '\t' ? 't' : *s == '\n' ? 'n' : '\\');
        else
            putchar(*s);
    }
}

static int values;

// The value of the leaf `oid`: at most 64 KiB, which leaves out the process
// and file tables.
static void value(const int *oid, int n) {
    size_t len = 0;
    int q[CTL_MAXNAME];
    memcpy(q, oid, n * sizeof(int));
    printf("\t");
    if (sysctl(q, n, 0, &len, 0, 0) || len > 65536) {
        printf("-");
        return;
    }
    len += 64;
    unsigned char *b = calloc(1, len);
    if (b && sysctl(q, n, b, &len, 0, 0) == 0)
        for (size_t i = 0; i < len; i++) printf("%02x", b[i]);
    else
        printf("-");
    free(b);
}

static void show(const int *oid, int n) {
    unsigned type = CTLTYPE_NODE;
    int q[CTL_MAXNAME + 2] = {0, 1};
    char buf[1024];
    size_t len = sizeof buf;
    memcpy(q + 2, oid, n * sizeof(int));
    if (sysctl(q, n + 2, buf, &len, 0, 0)) snprintf(buf, sizeof buf, "?%d", errno);
    field(buf);
    printf("\t");
    for (int i = 0; i < n; i++) printf(i ? ",%d" : "%d", oid[i]);
    q[1] = 4;
    char f[256];
    len = sizeof f;
    if (sysctl(q, n + 2, f, &len, 0, 0) == 0) {
        unsigned kind;
        memcpy(&kind, f, 4);
        type = kind & CTLTYPE;
        printf("\t%#x\t", kind);
        field(f + 4);
    } else {
        printf("\t-\t-");
    }
    q[1] = 5;
    char d[1024];
    len = sizeof d;
    printf("\t");
    if (sysctl(q, n + 2, d, &len, 0, 0) == 0) field(d); else printf("-");
    if (values) {
        if (type == CTLTYPE_NODE) printf("\t-"); else value(oid, n);
    }
    printf("\n");
}

int main(int argc, char **argv) {
    int first = 1;
    if (argc > 1 && strcmp(argv[1], "-v") == 0) {
        values = 1;
        first = 2;
    }
    for (int a = first; a < argc; a++) {
        int oid[CTL_MAXNAME];
        int n = name2oid(argv[a], oid);
        if (n < 0) continue;
        show(oid, n);
        int cur[CTL_MAXNAME], cn = n;
        memcpy(cur, oid, n * sizeof(int));
        for (;;) {
            int q[CTL_MAXNAME + 2] = {0, 2};
            memcpy(q + 2, cur, cn * sizeof(int));
            int nx[CTL_MAXNAME];
            size_t len = sizeof nx;
            if (sysctl(q, cn + 2, nx, &len, 0, 0)) break;
            int nn = (int)(len / sizeof(int));
            if (nn < n || memcmp(nx, oid, n * sizeof(int))) break;
            // The interior nodes on the way to this leaf.
            for (int d = n + 1; d < nn; d++)
                if (d > cn || memcmp(cur, nx, d * sizeof(int))) show(nx, d);
            show(nx, nn);
            memcpy(cur, nx, nn * sizeof(int));
            cn = nn;
        }
    }
    return 0;
}
