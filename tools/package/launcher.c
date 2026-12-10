/* PostTerra SketchMapper.exe: starts the Python that ships with the app on the app, with no console window.

   Built by tools/build_package.py (MSVC, static C runtime, so it needs nothing installed):
       cl /nologo /O2 /MT /DUNICODE /D_UNICODE launcher.c launcher.res /link /SUBSYSTEM:WINDOWS shell32.lib user32.lib
   With /DSAFE_GRAPHICS it is "PostTerra SketchMapper (safe graphics).exe", which adds --graphics=low.

   Layout next to the exe:  runtime\python313.dll (+ the standard library, the libraries)  and  app\ (the app).
   runtime\python313._pth fixes the module search path, so a Python installed on the PC (or PYTHONPATH) never mixes in.

   Given Python's own first argument (-m, -c, -I ...) it runs Python as given: the app starts jobs with its own
   sys.executable that way. Anything else (no argument, a file to open, --open, --graphics=low) starts the app. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#include <stdlib.h>
#include <wchar.h>

/* laptops with two graphics chips: draw on the fast one (NVIDIA Optimus, AMD PowerXpress / Enduro) */
__declspec(dllexport) DWORD NvOptimusEnablement = 1;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;

typedef int(__cdecl *PyMainFn)(int, wchar_t **);

#define LONG_PATH 32768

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

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE prev, PWSTR cmd, int show)
{
    static wchar_t here[LONG_PATH], runtime[LONG_PATH], dll[LONG_PATH];
    wchar_t flag[4];
    if (GetEnvironmentVariableW(L"POSTTERRA_LAUNCHER_SWAP_ONLY", flag, 4) == 1 && flag[0] == L'1')
        return 0;
    DWORD n = GetModuleFileNameW(NULL, here, LONG_PATH);
    if (n == 0 || n >= LONG_PATH)
        return fail(L"The program could not find its own folder.", L"");
    wchar_t *slash = wcsrchr(here, L'\\');
    if (slash)
        *slash = 0;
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

    int argc = 0;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv)
        return fail(L"The command line could not be read.", L"");
    wchar_t **args = (wchar_t **)calloc((size_t)argc + 8, sizeof *args);
    if (!args)
        return fail(L"Out of memory.", L"");
    int k = 0;
    args[k++] = argv[0];
    if (!(argc > 1 && python_flag(argv[1]))) {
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
