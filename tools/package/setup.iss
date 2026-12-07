; PostTerra SketchMapper setup (Inno Setup 6 or 7). tools/build_package.py builds it:
;   ISCC /DSourceDir=<dist\PostTerra SketchMapper> /DAppVersion=0.1.0 /O<dist> setup.iss
; It installs for the current user without admin rights (or for everyone, if the user picks that), into
; Program Files. Installing a newer version over an older one replaces the program files, never the user's projects.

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
PrivilegesRequiredOverridesAllowed=dialog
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

[Tasks]
Name: "desktopicon"; Description: "Put a shortcut on the desktop"; GroupDescription: "Shortcuts:"

[InstallDelete]
; a newer version brings its own runtime and app: nothing of the old one may linger
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\app"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autoprograms}\{#AppName} (safe graphics)"; Filename: "{app}\{#AppName} (safe graphics).exe"; Comment: "For old or weak graphics, virtual machines and Remote Desktop"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "Start {#AppName} now"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\app"
