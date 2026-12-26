#ifndef AppVersion
  #define AppVersion "1.0.44"
#endif
#ifndef NumericVersion
  #define NumericVersion "1.0.44.0"
#endif
#ifndef SourceDistDir
  #define SourceDistDir "build\dist\MicroLive"
#endif
#ifndef OutputDir
  #define OutputDir "dist"
#endif
#ifndef AppPublisher
  #define AppPublisher "MicroLive Authors"
#endif

[Setup]
AppId={{8F2C91E4-3D57-4A6B-9E12-7C4B8D50A3F9}
AppName=MicroLive
AppVersion={#AppVersion}
VersionInfoVersion={#NumericVersion}
AppPublisher={#AppPublisher}
AppPublisherURL=https://github.com/ningzhaoAnschutz/microlive
AppSupportURL=https://github.com/ningzhaoAnschutz/microlive/issues
AppUpdatesURL=https://github.com/ningzhaoAnschutz/microlive/releases
DefaultDirName={autopf}\MicroLive
DefaultGroupName=MicroLive
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
LicenseFile=..\..\LICENSE
SetupIconFile=..\..\microlive\data\icons\icon_aurora_app.ico
UninstallDisplayIcon={app}\MicroLive.exe
OutputDir={#OutputDir}
OutputBaseFilename=MicroLive-{#AppVersion}-Windows-x64-Setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
#ifdef SignToolCmd
SignTool=signtool
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"; Check: HasExistingMicroLiveInstall
Type: files; Name: "{app}\MicroLive.exe"; Check: HasExistingMicroLiveInstall
Type: files; Name: "{app}\LICENSE"; Check: HasExistingMicroLiveInstall

[Files]
Source: "{#SourceDistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\MicroLive"; Filename: "{app}\MicroLive.exe"
Name: "{group}\Uninstall MicroLive"; Filename: "{uninstallexe}"
Name: "{autodesktop}\MicroLive"; Filename: "{app}\MicroLive.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\MicroLive.exe"; Description: "{cm:LaunchProgram,MicroLive}"; Flags: nowait postinstall skipifsilent runasoriginaluser

[UninstallDelete]
; User logs and cached models in %USERPROFILE%\.microlive\ are preserved automatically.

[Code]
function HasExistingMicroLiveInstall: Boolean;
begin
  Result := FileExists(ExpandConstant('{app}\MicroLive.exe'));
end;
