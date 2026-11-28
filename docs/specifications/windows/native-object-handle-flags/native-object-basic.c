#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#include <winternl.h>

typedef NTSTATUS (NTAPI *Create)(PHANDLE, ACCESS_MASK, POBJECT_ATTRIBUTES, ULONG, BOOLEAN);

enum { BODY_SIZE = 72, LENGTH_OFFSET = 60 };
static union { ULONG align; BYTE bytes[BODY_SIZE]; } body;
static ULONG fields[4];
static HANDLE event;
static HANDLE alias;
static HANDLE named;

typedef struct {
    unsigned handle;
    ULONG length;
    unsigned output;
    unsigned returned;
} Case;

static const Case cases[] = {
    {0, 0, 0, 0}, {0, 55, 0, 0}, {0, 56, 0, 0}, {0, 57, 0, 0}, {0, 64, 0, 0},
    {0, 56, 0, 1}, {0, 56, 1, 0}, {0, 55, 1, 0}, {0, 56, 2, 0}, {0, 56, 0, 2},
    {0, 56, 0, 3}, {0, 56, 0, 4}, {0, 56, 0, 5}, {0, 56, 0, 6},
    {1, 56, 0, 0}, {1, 55, 0, 0}, {1, 56, 2, 0}, {1, 56, 1, 0}, {1, 56, 0, 6},
    {2, 56, 0, 0}, {3, 56, 0, 0}, {4, 56, 0, 0}, {5, 56, 0, 0},
    {6, 56, 0, 0}, {7, 56, 0, 0}, {8, 56, 0, 0}, {9, 56, 0, 0}, {10, 56, 0, 0},
};

_Static_assert(sizeof(PUBLIC_OBJECT_BASIC_INFORMATION) == 56, "object record size");

static void write_bytes(const void *data, DWORD size)
{
    DWORD written = 0;
    if (!WriteFile(GetStdHandle(STD_OUTPUT_HANDLE), data, size, &written, NULL) || written != size)
        ExitProcess(30);
}

static void inspect(unsigned i, Case c, HANDLE handle)
{
    volatile BYTE *const destination = body.bytes;
    for (unsigned j = 0; j < BODY_SIZE; ++j)
        destination[j] = j < LENGTH_OFFSET ? 0xa5 : 0xbb;
    PVOID output[] = {body.bytes, NULL, body.bytes + 1};
    PULONG returned[] = {
        (PULONG)(body.bytes + LENGTH_OFFSET), NULL, (PULONG)(body.bytes + LENGTH_OFFSET + 1),
        (PULONG)body.bytes, (PULONG)(body.bytes + 4), (PULONG)(body.bytes + 1), (PULONG)(ULONG_PTR)1,
    };
    fields[0] = i;
    fields[1] = c.handle;
    fields[2] = c.length;
    fields[3] = (ULONG)NtQueryObject(handle, ObjectBasicInformation, output[c.output],
                                     c.length, returned[c.returned]);
    write_bytes(fields, sizeof(fields));
    write_bytes(body.bytes, sizeof(body.bytes));
}

void mainCRTStartup(void)
{
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    Create create = (Create)GetProcAddress(ntdll, "NtCreateEvent");
    if (!create || create(&event, 0x001f0003, NULL, 1, FALSE) != 0)
        ExitProcess(31);
    HANDLE process = GetCurrentProcess();
    HANDLE thread = GetCurrentThread();
    if (!DuplicateHandle(process, event, process, &alias, 0, TRUE, 0))
        ExitProcess(32);
    if (!SetHandleInformation(alias, HANDLE_FLAG_PROTECT_FROM_CLOSE, HANDLE_FLAG_PROTECT_FROM_CLOSE))
        ExitProcess(33);
    named = CreateEventW(NULL, FALSE, FALSE, L"Local\\rax-object-basic-7c61bc");
    if (!named || GetLastError() == ERROR_ALREADY_EXISTS)
        ExitProcess(34);
    HANDLE real_process = NULL;
    HANDLE real_thread = NULL;
    if (!DuplicateHandle(process, process, process, &real_process, 0, FALSE, DUPLICATE_SAME_ACCESS)
        || !DuplicateHandle(process, thread, process, &real_thread, 0, FALSE, DUPLICATE_SAME_ACCESS))
        ExitProcess(35);
    HANDLE handles[] = {
        event, (HANDLE)(ULONG_PTR)0x1234, alias, named, process, thread,
        (HANDLE)((ULONG_PTR)event | 1), (HANDLE)((ULONG_PTR)event | 2),
        (HANDLE)((ULONG_PTR)event | 3), real_process, real_thread,
    };
    for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
        inspect(i, cases[i], handles[cases[i].handle]);
    if (!SetHandleInformation(alias, HANDLE_FLAG_PROTECT_FROM_CLOSE, 0) || NtClose(alias) != 0
        || NtClose(named) != 0 || NtClose(real_thread) != 0 || NtClose(real_process) != 0)
        ExitProcess(36);
    inspect(28, (Case){0, 56, 0, 0}, event);
    ExitProcess(NtClose(event) == 0 ? 0 : 37);
}
