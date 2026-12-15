; PostTerra SketchMapper setup (Inno Setup 6 or 7). tools/build_package.py builds it:
;   ISCC /DSourceDir=<dist\PostTerra SketchMapper> /DAppVersion=0.1.0 /O<dist> setup.iss
; It installs for the current user only, without admin rights, into their own Programs folder
; (%LOCALAPPDATA%\Programs), so the app can update itself there. Installing a newer version over an older one
; replaces the program files and any staged or kept update, never the user's projects.

#ifndef SourceDir
  #error Pass /DSourceDir= the built folder
#endif
#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#define AppName "PostTerra SketchMapper"
#define AppExe "PostTerra SketchMapper.exe"

[Setup]
AppId={{A6D26846-8AB3-4B74-94A7-65879CF8C258}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=PostTerra
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputBaseFilename=PostTerra-SketchMapper-Setup-{#AppVersion}
SetupIconFile={#SourceDir}\app\postterra_sketchmapper\icons\app.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
Compression=lzma2/normal
SolidCompression=no
WizardStyle=modern
CloseApplications=yes
ChangesAssociations=yes

[Tasks]
Name: "desktopicon"; Description: "Put a shortcut on the desktop"; GroupDescription: "Shortcuts:"
Name: "ptsmfiles"; Description: "Open .ptsm projects with {#AppName} (double-click)"; GroupDescription: "Files:"

[InstallDelete]
; a newer version brings its own runtime and app: nothing of the old one may linger (nor a live update of it)
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\app.next"
Type: filesandordirs; Name: "{app}\app.next.tmp"
Type: filesandordirs; Name: "{app}\app.prev"
Type: filesandordirs; Name: "{app}\app.bad"
Type: filesandordirs; Name: "{app}\updates"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; IconFilename: "{app}\{#AppExe}"; AppUserModelID: "PostTerra.SketchMapper"
Name: "{autoprograms}\{#AppName} (safe graphics)"; Filename: "{app}\{#AppName} (safe graphics).exe"; IconFilename: "{app}\{#AppName} (safe graphics).exe"; AppUserModelID: "PostTerra.SketchMapper"; Comment: "For old or weak graphics, virtual machines and Remote Desktop"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; IconFilename: "{app}\{#AppExe}"; AppUserModelID: "PostTerra.SketchMapper"; Tasks: desktopicon

[Registry]
; .ptsm projects open with a double-click; the uninstaller takes these keys away again
Root: HKA; Subkey: "Software\Classes\.ptsm"; ValueType: string; ValueName: ""; ValueData: "PostTerra.SketchMapper.Project"; Flags: uninsdeletevalue uninsdeletekeyifempty; Tasks: ptsmfiles
Root: HKA; Subkey: "Software\Classes\.ptsm\OpenWithProgids"; ValueType: string; ValueName: "PostTerra.SketchMapper.Project"; ValueData: ""; Flags: uninsdeletevalue uninsdeletekeyifempty; Tasks: ptsmfiles
Root: HKA; Subkey: "Software\Classes\PostTerra.SketchMapper.Project"; ValueType: string; ValueName: ""; ValueData: "PostTerra SketchMapper project"; Flags: uninsdeletekey; Tasks: ptsmfiles
Root: HKA; Subkey: "Software\Classes\PostTerra.SketchMapper.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#AppExe},0"; Tasks: ptsmfiles
Root: HKA; Subkey: "Software\Classes\PostTerra.SketchMapper.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExe}"" ""%1"""; Tasks: ptsmfiles

[Run]
; load the app once, hidden, while the progress bar is up: Windows checks each new program file the first time it is
; loaded, which made the first start after an install take 20 to 40 s (postterra_sketchmapper/warmup.py)
Filename: "{app}\{#AppExe}"; Parameters: "-m postterra_sketchmapper.warmup"; StatusMsg: "Getting {#AppName} ready (Windows checks its new files once; this can take a minute)..."; Flags: runhidden waituntilterminated
Filename: "{app}\{#AppExe}"; Description: "Start {#AppName} now"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\app.next"
Type: filesandordirs; Name: "{app}\app.next.tmp"
Type: filesandordirs; Name: "{app}\app.prev"
Type: filesandordirs; Name: "{app}\app.bad"
Type: filesandordirs; Name: "{app}\updates"

[Code]
// Older setups could install "for all users" (C:\Program Files). Such a copy can't update itself and would
// stay beside this per-user one, so the setup says so once and how to remove it. It never runs that copy's
// uninstaller itself: that needs an administrator, and Windows asks for one in Settings.
const
  OldUninstallKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{A6D26846-8AB3-4B74-94A7-65879CF8C258}_is1';

function OldAllUsersCopy: Boolean;
begin
  Result := RegKeyExists(HKLM64, OldUninstallKey) or RegKeyExists(HKLM32, OldUninstallKey);
end;

function InitializeSetup: Boolean;
begin
  Result := True;
  if OldAllUsersCopy then
    Result := SuppressibleTaskDialogMsgBox('An older copy is installed for all users',
      'An older copy of PostTerra SketchMapper is installed for all users of this PC. It won''t get updates.' + #13#10#13#10 +
      'To remove it, open Settings > Apps > Installed apps, find PostTerra SketchMapper and choose Uninstall. ' +
      'Windows will ask for an administrator.' + #13#10#13#10 +
      'This setup installs a copy for you only, which keeps itself up to date.',
      mbConfirmation, MB_OKCANCEL, ['Continue anyway', 'Cancel'], 0, IDOK) = IDOK;
end;
