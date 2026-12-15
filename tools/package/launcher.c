/* PostTerra SketchMapper.exe: starts the Python that ships with the app on the app, with no console window.

   Built by tools/build_package.py (MSVC, static C runtime, so it needs nothing installed):
       cl /nologo /O2 /MT /DUNICODE /D_UNICODE launcher.c launcher.res /link /SUBSYSTEM:WINDOWS shell32.lib user32.lib
   With /DSAFE_GRAPHICS it is "PostTerra SketchMapper (safe graphics).exe", which adds --graphics=low.

   Layout next to the exe:  runtime\python313.dll (+ the standard library, the libraries)  and  app\ (the app).
   runtime\python313._pth fixes the module search path, so a Python installed on the PC (or PYTHONPATH) never mixes in.

   Given Python's own first argument (-m, -c, -I ...) it runs Python as given: the app starts jobs with its own
   sys.executable that way. Anything else (no argument, a file to open, --open, --graphics=low) starts the app.

   Updates. The app stages a new version in app.next\ and writes app.next\READY last. At an app start (never at a
   start with Python's own flags), before Python is loaded:
     1. While another copy of the app is open (it holds the mutex Local\PostTerraSketchMapper.App) nothing is moved.
     2. If app.next\READY exists: app.prev\ is deleted, app\ renamed to app.prev\, app.next\PENDING written as 0 and
        app.next\ renamed to app\ (PENDING moves in with the folder). A closing app (Restart) still holds the mutex
        and its loaded files for a moment, so this is tried every 250 ms for up to 10 s (POSTTERRA_LAUNCHER_WAIT_MS);
        then the old app starts as it is. If app.next\ can't become app\, app.prev\ goes back to app\.
     3. If app\PENDING exists (the app deletes it once it has run for 10 s): below 2 it counts this start; at 2 the
        new version failed to start twice, so its build is added to updates\bad.txt first, then app\ becomes
        app.bad\, app.prev\ becomes app\ again and app.bad\ is deleted. With no app.prev\ to go back to, app\ stays
        and PENDING goes.
   With no app\ at all (a swap or a roll-back cut off half-way), the staged app, else app.prev\ (finishing the
   roll-back), else app.bad\ is put back: before, between and after the steps, at every start until one works.
   From then on the start holds the mutex itself, for as long as it runs (the app opens the same one once its window
   is up): a second start meanwhile, such as an extra double-click while the first copy still loads, counts nothing
   and moves nothing.
   None of this shows a message or stops a start: whatever is in app\ then is started.
   POSTTERRA_LAUNCHER_SWAP_ONLY=1 (tests) does steps 1-3 and exits without loading Python;
   POSTTERRA_LAUNCHER_HOLD_MS=<n> (tests) does them, then holds the mutex for n ms and exits without loading Python;
   POSTTERRA_LAUNCHER_MUTEX (tests) names another mutex to watch, so an app open on the PC doesn't change them. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <shobjidl.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

/* laptops with two graphics chips: draw on the fast one (NVIDIA Optimus, AMD PowerXpress / Enduro) */
__declspec(dllexport) DWORD NvOptimusEnablement = 1;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;

typedef int(__cdecl *PyMainFn)(int, wchar_t **);

#define LONG_PATH 32768
#define APP_MUTEX L"Local\\PostTerraSketchMapper.App"
static wchar_t app_mutex[256] = APP_MUTEX, launcher_mutex[280]; /* <app mutex>.Launcher: two launchers take turns */

static int fail(const wchar_t *what, const wchar_t *path)
{
    static wchar_t msg[LONG_PATH + 512];
    _snwprintf_s(msg, sizeof msg / sizeof *msg, _TRUNCATE,
                 L"PostTerra SketchMapper could not start.\n\n%s\n%s\n\nPlease unpack or install it again.", what, path);
    MessageBoxW(NULL, msg, L"PostTerra SketchMapper", MB_ICONERROR | MB_OK);
    return 1;
}

static int python_flag(const wchar_t *a)
{
    return a[0] == L'-' && a[1] != L'-' && a[1] != 0;
}

/* ---------------------------------------------------------------------- updates: swap in, count starts, go back */
static struct {
    wchar_t app[LONG_PATH], next[LONG_PATH], ready[LONG_PATH], prev[LONG_PATH], bad[LONG_PATH], pending[LONG_PATH],
        next_pending[LONG_PATH], app_build[LONG_PATH], bad_build[LONG_PATH], updates[LONG_PATH], bad_list[LONG_PATH];
} f;
static HANDLE running; /* this start's own hold on the app mutex, kept until the process ends */

static int exists(const wchar_t *path)
{
    return GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES;
}

static int is_folder(const wchar_t *path)
{
    DWORD a = GetFileAttributesW(path);
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
}

static int app_open(void)
{
    HANDLE h = OpenMutexW(SYNCHRONIZE, FALSE, app_mutex);
    if (!h)
        return GetLastError() == ERROR_ACCESS_DENIED; /* there, but not ours to open: it is open all the same */
    CloseHandle(h);
    return 1;
}

/* from here on this start counts as the app running (once per process; never closed: it goes when the process does) */
static void hold_app_mutex(void)
{
    if (!running)
        running = CreateMutexW(NULL, FALSE, app_mutex);
}

/* a read-only file or folder can't be deleted: take away that flag alone, and never on a link (Windows would change
   what the link points at, which may be outside the install) */
static void clear_read_only(const wchar_t *path, DWORD a)
{
    if (!(a & FILE_ATTRIBUTE_READONLY) || (a & FILE_ATTRIBUTE_REPARSE_POINT))
        return;
    a &= FILE_ATTRIBUTE_ARCHIVE | FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM | FILE_ATTRIBUTE_TEMPORARY |
         FILE_ATTRIBUTE_OFFLINE | FILE_ATTRIBUTE_NOT_CONTENT_INDEXED;
    SetFileAttributesW(path, a ? a : FILE_ATTRIBUTE_NORMAL);
}

/* delete what is in the folder path[0..len), then the folder (path: a LONG_PATH buffer, given back unchanged) */
static void remove_in(wchar_t *path, size_t len)
{
    WIN32_FIND_DATAW fd;
    HANDLE h = INVALID_HANDLE_VALUE;
    if (len + 3 <= LONG_PATH) {
        path[len] = L'\\', path[len + 1] = L'*', path[len + 2] = 0;
        h = FindFirstFileW(path, &fd);
        path[len] = 0;
    }
    if (h != INVALID_HANDLE_VALUE) {
        do {
            const wchar_t *name = fd.cFileName;
            size_t n = wcslen(name);
            if ((name[0] == L'.' && (name[1] == 0 || (name[1] == L'.' && name[2] == 0))) || len + n + 2 > LONG_PATH)
                continue;
            path[len] = L'\\';
            wmemcpy(path + len + 1, name, n + 1);
            clear_read_only(path, fd.dwFileAttributes);
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
                DeleteFileW(path);
            else if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)
                RemoveDirectoryW(path); /* a link: only the link goes, never what it points at */
            else
                remove_in(path, len + 1 + n);
            path[len] = 0;
        } while (FindNextFileW(h, &fd));
        FindClose(h);
    }
    RemoveDirectoryW(path);
}

/* delete a folder with all that is in it (or a file); 1 when it is gone */
static int remove_tree(const wchar_t *path)
{
    static wchar_t buf[LONG_PATH];
    DWORD a = GetFileAttributesW(path);
    if (a == INVALID_FILE_ATTRIBUTES)
        return 1;
    clear_read_only(path, a);
    if (!(a & FILE_ATTRIBUTE_DIRECTORY))
        DeleteFileW(path);
    else if (a & FILE_ATTRIBUTE_REPARSE_POINT)
        RemoveDirectoryW(path);
    else {
        size_t n = wcslen(path);
        wmemcpy(buf, path, n + 1);
        remove_in(buf, n);
    }
    return !exists(path);
}

/* putting a folder back where it was: a virus scanner may hold a file in it for a moment, so try for 2 s */
static int move_back(const wchar_t *from, const wchar_t *to)
{
    for (int i = 0; i < 8; ++i) {
        if (MoveFileExW(from, to, 0))
            return 1;
        Sleep(250);
    }
    return MoveFileExW(from, to, 0);
}

/* the start of a small file, as a 0-terminated string (empty when it can't be read) */
static void read_small(const wchar_t *path, char *buf, DWORD size)
{
    DWORD got = 0;
    HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h != INVALID_HANDLE_VALUE) {
        if (!ReadFile(h, buf, size - 1, &got, NULL))
            got = 0;
        CloseHandle(h);
    }
    buf[got] = 0;
}

static void write_small(const wchar_t *path, const char *text)
{
    DWORD done = 0;
    HANDLE h = CreateFileW(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h != INVALID_HANDLE_VALUE) {
        WriteFile(h, text, (DWORD)strlen(text), &done, NULL);
        CloseHandle(h);
    }
}

/* the build named in *build_txt* (a postterra_sketchmapper\BUILD.txt) goes on a line of its own in updates\bad.txt:
   the app never takes that update again (a line twice is fine) */
static void note_bad_build(const wchar_t *build_txt)
{
    static char text[4096];
    char *build = NULL, *line = text;
    read_small(build_txt, text, sizeof text);
    if (strncmp(line, "\xEF\xBB\xBF", 3) == 0)
        line += 3;
    while (line && *line && !build) {
        char *end = strchr(line, '\n');
        if (end)
            *end = 0;
        if (strncmp(line, "build=", 6) == 0)
            build = line + 6;
        line = end ? end + 1 : NULL;
    }
    if (!build)
        return;
    while (*build == ' ' || *build == '\t')
        ++build;
    size_t n = strlen(build);
    while (n && (build[n - 1] == '\r' || build[n - 1] == ' ' || build[n - 1] == '\t'))
        build[--n] = 0;
    if (!n)
        return;
    build[n] = '\n'; /* its terminator becomes the line end: n + 1 bytes are written */

    CreateDirectoryW(f.updates, NULL);
    HANDLE h = CreateFileW(f.bad_list, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, NULL, OPEN_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE)
        return;
    LARGE_INTEGER size, at;
    char last = '\n';
    DWORD got = 0, done = 0;
    if (GetFileSizeEx(h, &size) && size.QuadPart > 0) {
        at.QuadPart = size.QuadPart - 1;
        if (!SetFilePointerEx(h, at, NULL, FILE_BEGIN) || !ReadFile(h, &last, 1, &got, NULL) || got != 1)
            last = '\n';
    }
    at.QuadPart = 0;
    if (SetFilePointerEx(h, at, NULL, FILE_END)) {
        if (last != '\n')
            WriteFile(h, "\n", 1, &done, NULL);
        WriteFile(h, build, (DWORD)n + 1, &done, NULL);
    }
    CloseHandle(h);
}

/* step 2: app.next\ becomes app\, the old app is kept as app.prev\ (with no app\ at all, put_app_back does it) */
static void swap_in(DWORD wait_ms)
{
    if (!is_folder(f.app))
        return;
    ULONGLONG end = GetTickCount64() + wait_ms;
    while (app_open() || !remove_tree(f.prev) || !MoveFileExW(f.app, f.prev, 0)) {
        if (GetTickCount64() >= end)
            return; /* still open, or its files still in use: the old app starts; the swap waits for next time */
        Sleep(250);
    }
    write_small(f.next_pending, "0"); /* first, so it moves in with the folder: no moment with a new app uncounted */
    if (!MoveFileExW(f.next, f.app, 0)) {
        move_back(f.prev, f.app);
        return;
    }
    if (!exists(f.pending)) /* only if it could not be written into app.next */
        write_small(f.pending, "0");
}

/* step 3 at 2: the new version failed to start twice, so the one before it comes back */
static void go_back(void)
{
    if (!is_folder(f.prev)) { /* nothing to go back to: this one stays */
        DeleteFileW(f.pending);
        return;
    }
    note_bad_build(f.app_build); /* first: however far the moves get, the app never takes this build again */
    if (!remove_tree(f.bad) || !MoveFileExW(f.app, f.bad, 0))
        return; /* in use: PENDING stays, and the next start tries again */
    if (!MoveFileExW(f.prev, f.app, 0)) {
        move_back(f.bad, f.app);
        return;
    }
    DeleteFileW(f.pending); /* the app that came back ran before: nothing to count */
    remove_tree(f.bad);
}

/* step 3: count the starts of a new version until the app says it started fine (by deleting PENDING) */
static void count_start(void)
{
    char text[32];
    if (!exists(f.pending))
        return;
    read_small(f.pending, text, sizeof text);
    unsigned long count = strtoul(text, NULL, 10);
    if (count >= 2)
        go_back();
    else
        write_small(f.pending, count ? "2" : "1");
}

/* no app\ (a swap or a roll-back cut off half-way by a crash or a power cut, or a move that failed): put one back,
   the first of these that works. Tried at every start, so a start that can't do it is followed by one that can. */
static void put_app_back(void)
{
    if (is_folder(f.app))
        return;
    if (exists(f.ready)) { /* the staged update: finish the swap (PENDING written first, as in swap_in) */
        write_small(f.next_pending, "0");
        if (MoveFileExW(f.next, f.app, 0)) {
            if (!exists(f.pending))
                write_small(f.pending, "0");
            return;
        }
    }
    if (is_folder(f.prev) && MoveFileExW(f.prev, f.app, 0)) { /* the previous app */
        if (is_folder(f.bad)) {                               /* a roll-back was cut off: finish it */
            DeleteFileW(f.pending);
            note_bad_build(f.bad_build);
            remove_tree(f.bad);
        }
        return;
    }
    if (is_folder(f.bad)) /* only the failing one is left: better than none (it stays, uncounted) */
        MoveFileExW(f.bad, f.app, 0);
}

static void update_folders(const wchar_t *here)
{
    static wchar_t top[LONG_PATH];
    wchar_t val[16];
    DWORD wait_ms = 10000, n = GetEnvironmentVariableW(L"POSTTERRA_LAUNCHER_WAIT_MS", val, 16);
    if (n > 0 && n < 16)
        wait_ms = wcstoul(val, NULL, 10);
    n = GetEnvironmentVariableW(L"POSTTERRA_LAUNCHER_MUTEX", top, 256);
    if (n > 0 && n < 256)
        wmemcpy(app_mutex, top, n + 1);
    _snwprintf_s(launcher_mutex, 280, _TRUNCATE, L"%s.Launcher", app_mutex);

    /* \\?\ paths: a folder deeper than 260 characters can still be moved and deleted */
    if (wcsncmp(here, L"\\\\?\\", 4) == 0)
        _snwprintf_s(top, LONG_PATH, _TRUNCATE, L"%s", here);
    else if (wcsncmp(here, L"\\\\", 2) == 0)
        _snwprintf_s(top, LONG_PATH, _TRUNCATE, L"\\\\?\\UNC\\%s", here + 2);
    else
        _snwprintf_s(top, LONG_PATH, _TRUNCATE, L"\\\\?\\%s", here);
    _snwprintf_s(f.app, LONG_PATH, _TRUNCATE, L"%s\\app", top);
    _snwprintf_s(f.next, LONG_PATH, _TRUNCATE, L"%s\\app.next", top);
    _snwprintf_s(f.ready, LONG_PATH, _TRUNCATE, L"%s\\app.next\\READY", top);
    _snwprintf_s(f.prev, LONG_PATH, _TRUNCATE, L"%s\\app.prev", top);
    _snwprintf_s(f.bad, LONG_PATH, _TRUNCATE, L"%s\\app.bad", top);
    _snwprintf_s(f.pending, LONG_PATH, _TRUNCATE, L"%s\\app\\PENDING", top);
    _snwprintf_s(f.next_pending, LONG_PATH, _TRUNCATE, L"%s\\app.next\\PENDING", top);
    _snwprintf_s(f.app_build, LONG_PATH, _TRUNCATE, L"%s\\app\\postterra_sketchmapper\\BUILD.txt", top);
    _snwprintf_s(f.bad_build, LONG_PATH, _TRUNCATE, L"%s\\app.bad\\postterra_sketchmapper\\BUILD.txt", top);
    _snwprintf_s(f.updates, LONG_PATH, _TRUNCATE, L"%s\\updates", top);
    _snwprintf_s(f.bad_list, LONG_PATH, _TRUNCATE, L"%s\\updates\\bad.txt", top);

    HANDLE lock = CreateMutexW(NULL, FALSE, launcher_mutex);
    if (lock && WaitForSingleObject(lock, wait_ms + 5000) == WAIT_TIMEOUT) {
        CloseHandle(lock); /* the other launcher is still at it: leave the folders to it */
        hold_app_mutex();
        return;
    }
    put_app_back();
    if (exists(f.ready))
        swap_in(wait_ms);
    put_app_back();
    if (!app_open()) /* another copy open: its start was counted already */
        count_start();
    put_app_back();
    hold_app_mutex(); /* before the next launcher gets its turn: it must see this copy as open */
    if (lock) {
        ReleaseMutex(lock);
        CloseHandle(lock);
    }
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE prev, PWSTR cmd, int show)
{
    static wchar_t here[LONG_PATH], runtime[LONG_PATH], dll[LONG_PATH];
    wchar_t flag[4];
    int swap_only = GetEnvironmentVariableW(L"POSTTERRA_LAUNCHER_SWAP_ONLY", flag, 4) == 1 && flag[0] == L'1';
    DWORD n = GetModuleFileNameW(NULL, here, LONG_PATH);
    if (n == 0 || n >= LONG_PATH)
        return swap_only ? 1 : fail(L"The program could not find its own folder.", L"");
    wchar_t *slash = wcsrchr(here, L'\\');
    if (slash)
        *slash = 0;

    int argc = 0;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv)
        return swap_only ? 1 : fail(L"The command line could not be read.", L"");
    int app_start = !(argc > 1 && python_flag(argv[1]));
    if (app_start) {
        SetCurrentProcessExplicitAppUserModelID(L"PostTerra.SketchMapper");
        update_folders(here); /* a staged update goes in, one that keeps failing goes out; never stops the start */
        hold_app_mutex();     /* (done already) the app is running from now on: other starts leave app\ alone */
        wchar_t ms[16];
        DWORD m = GetEnvironmentVariableW(L"POSTTERRA_LAUNCHER_HOLD_MS", ms, 16);
        if (m > 0 && m < 16) { /* tests: a copy that is still loading, without Python */
            Sleep(wcstoul(ms, NULL, 10));
            return 0;
        }
    }
    if (swap_only)
        return 0;

    _snwprintf_s(runtime, LONG_PATH, _TRUNCATE, L"%s\\runtime", here);
    _snwprintf_s(dll, LONG_PATH, _TRUNCATE, L"%s\\python313.dll", runtime);

    /* the C++ runtime and Python's own DLLs sit in runtime\: let every library find them there */
    SetDllDirectoryW(runtime);
    AddDllDirectory(runtime);

    HMODULE py = LoadLibraryExW(dll, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!py)
        return fail(L"Its Python runtime is missing or damaged:", dll);
    PyMainFn py_main = (PyMainFn)GetProcAddress(py, "Py_Main");
    if (!py_main)
        return fail(L"Its Python runtime is damaged:", dll);

    wchar_t **args = (wchar_t **)calloc((size_t)argc + 8, sizeof *args);
    if (!args)
        return fail(L"Out of memory.", L"");
    int k = 0;
    args[k++] = argv[0];
    if (app_start) {
        args[k++] = L"-m";
        args[k++] = L"postterra_sketchmapper";
#ifdef SAFE_GRAPHICS
        args[k++] = L"--graphics=low";
#endif
    }
    for (int i = 1; i < argc; ++i)
        args[k++] = argv[i];
    args[k] = NULL;
    return py_main(k, args);
}
