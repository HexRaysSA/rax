#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#include <winternl.h>

typedef NTSTATUS (NTAPI *Create)(PHANDLE, ACCESS_MASK, POBJECT_ATTRIBUTES, ULONG, BOOLEAN);

typedef struct {
    ULONG output_mode;
    ULONG length_mode;
    ULONG length;
    BOOL valid;
} Case;

static const Case cases[] = {
    {0, 2, 56, TRUE}, {0, 2, 55, TRUE}, {0, 2, 56, FALSE},
    {0, 3, 56, TRUE}, {0, 3, 55, TRUE}, {0, 3, 56, FALSE},
    {0, 4, 56, TRUE}, {0, 4, 55, TRUE}, {0, 4, 56, FALSE},
    {2, 2, 56, TRUE}, {2, 2, 55, TRUE}, {2, 2, 0, TRUE},
    {2, 2, 56, FALSE}, {3, 2, 56, TRUE}, {4, 2, 56, TRUE},
    {5, 0, 56, TRUE}, {5, 0, 55, TRUE}, {5, 0, 56, FALSE},
    {0, 5, 56, TRUE}, {0, 5, 55, TRUE},
};

static ULONG info[7];
static ULONG alignment;
static BYTE *base;

static BYTE *prepare(ULONG page, ULONG mode, BYTE fill)
{
    BYTE *site = base + page * alignment;
    volatile BYTE *dst = site;
    for (ULONG i = 0; i < 2 * alignment; ++i)
        dst[i] = fill;
    static const ULONG modes[] = {
        PAGE_READWRITE, PAGE_READWRITE, PAGE_READWRITE | PAGE_GUARD,
        PAGE_READONLY | PAGE_GUARD, PAGE_READONLY, PAGE_NOACCESS,
    };
    ULONG old;
    BYTE *protect = mode == 5 ? site + alignment : site;
    if (!VirtualProtect(protect, alignment, modes[mode], &old))
        ExitProcess(41);
    return mode == 5 ? site + alignment - (page == 0 ? 16 : 2) : site;
}

static ULONG protection(BYTE *address)
{
    MEMORY_BASIC_INFORMATION memory;
    if (VirtualQuery(address, &memory, sizeof(memory)) != sizeof(memory))
        ExitProcess(42);
    return memory.Protect;
}

void mainCRTStartup(void)
{
    SYSTEM_INFO system;
    GetSystemInfo(&system);
    alignment = system.dwPageSize;
    base = VirtualAlloc(NULL, 4 * alignment, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    Create create = (Create)GetProcAddress(ntdll, "NtCreateEvent");
    HANDLE event = NULL;
    if (!base || !create || create(&event, 0x001f0003, NULL, 1, FALSE) != 0)
        ExitProcess(43);

    for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const Case *row = &cases[i];
        BYTE *output = prepare(0, row->output_mode, 0xa5);
        BYTE *returned = prepare(2, row->length_mode, 0xbb);
        HANDLE handle = row->valid ? event : (HANDLE)(ULONG_PTR)0x1234;
        info[0] = i;
        info[1] = (ULONG)NtQueryObject(handle, ObjectBasicInformation, output, row->length, (PULONG)returned);
        info[2] = protection(row->output_mode == 5 ? base + alignment : output);
        info[3] = protection(row->length_mode == 5 ? base + 3 * alignment : returned);
        ULONG old;
        if (!VirtualProtect(base, 4 * alignment, PAGE_READWRITE, &old))
            ExitProcess(44);
        info[4] = returned[0] | ((ULONG)returned[1] << 8) | ((ULONG)returned[2] << 16) | ((ULONG)returned[3] << 24);
        info[5] = output[0] | ((ULONG)output[1] << 8) | ((ULONG)output[2] << 16) | ((ULONG)output[3] << 24);
        info[6] = output[4] | ((ULONG)output[5] << 8) | ((ULONG)output[6] << 16) | ((ULONG)output[7] << 24);
        DWORD written = 0;
        if (!WriteFile(GetStdHandle(STD_OUTPUT_HANDLE), info, sizeof(info), &written, NULL)
            || written != sizeof(info))
            ExitProcess(45);
    }
    if (NtClose(event) != 0 || !VirtualFree(base, 0, MEM_RELEASE))
        ExitProcess(46);
    ExitProcess(0);
}
