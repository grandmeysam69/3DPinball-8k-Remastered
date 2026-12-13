; NSIS Installer Script for 3D Pinball: Space Cadet - 8K Remastered
Unicode True
SetCompressor /SOLID lzma
SetCompressorDictSize 32

!include "MUI2.nsh"
!include "x64.nsh"

!define APP_NAME "3D Pinball Space Cadet - 8K Remastered"
!define SHORT_NAME "3D Pinball Space Cadet 8K"
!define APP_VERSION "1.0.0"
!define APP_PUBLISHER "grandmeysam69"
!define APP_URL "https://github.com/grandmeysam69/3DPinball-8k-Remastered"
!define APP_EXE "SpaceCadetPinballHD.exe"
!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\SpaceCadetPinball8K"

Name "${APP_NAME}"
OutFile "..\SpaceCadetPinballHD_Setup.exe"
InstallDir "$PROGRAMFILES64\Space Cadet 3D Pinball 8K"
InstallDirRegKey HKLM "${UNINST_KEY}" "InstallLocation"
RequestExecutionLevel admin

VIProductVersion "1.0.0.0"
VIAddVersionKey /LANG=1033 "ProductName" "${APP_NAME}"
VIAddVersionKey /LANG=1033 "CompanyName" "${APP_PUBLISHER}"
VIAddVersionKey /LANG=1033 "FileDescription" "${APP_NAME} Installer"
VIAddVersionKey /LANG=1033 "FileVersion" "${APP_VERSION}"
VIAddVersionKey /LANG=1033 "ProductVersion" "${APP_VERSION}"
VIAddVersionKey /LANG=1033 "LegalCopyright" "Remastered by ${APP_PUBLISHER}"

!define MUI_ICON "..\src\SpaceCadetPinball\Icon_1.ico"
!define MUI_UNICON "..\src\SpaceCadetPinball\Icon_1.ico"
!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TITLE "Welcome to ${APP_NAME} Setup"
!define MUI_WELCOMEPAGE_TEXT "Setup will guide you through installing ${APP_NAME} on your computer.$\r$\n$\r$\nFeatures include crisp 8K OpenGL 3.3 Core table & sprite rendering, Excite FX modes, procedural space backgrounds, and authentic classic pinball physics.$\r$\n$\r$\nClick Next to continue."
!define MUI_FINISHPAGE_RUN "$INSTDIR\${APP_EXE}"
!define MUI_FINISHPAGE_RUN_TEXT "Launch ${SHORT_NAME}"
!define MUI_FINISHPAGE_LINK "Visit GitHub Repository"
!define MUI_FINISHPAGE_LINK_LOCATION "${APP_URL}"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_UNPAGE_FINISH

!insertmacro MUI_LANGUAGE "English"

Section "!Game Files (Required)" SecCore
    SectionIn RO
    SetRegView 64
    SetShellVarContext all

    nsExec::Exec 'taskkill /F /IM ${APP_EXE}'
    Sleep 300

    SetOutPath "$INSTDIR"
    File "..\${APP_EXE}"
    File "..\SDL2.dll"
    File "..\SDL2_mixer.dll"
    File "..\PINBALL.DAT"
    File "..\FONT.DAT"
    File "..\PINBALL.MID"
    File "..\SOUND*.WAV"
    File /oname=app.ico "..\src\SpaceCadetPinball\Icon_1.ico"

    SetOutPath "$INSTDIR\assets\remaster_8k"
    File "..\assets\remaster_8k\sprites_8k_meta.json"
    File "..\assets\remaster_8k\table_visible_12x.png"
    File "..\assets\remaster_8k\background_12x.png"

    SetOutPath "$INSTDIR\assets\remaster_8k\sprites"
    File "..\assets\remaster_8k\sprites\*.png"

    SetOutPath "$INSTDIR"
    WriteUninstaller "$INSTDIR\Uninstall.exe"

    WriteRegStr HKLM "${UNINST_KEY}" "DisplayName" "${APP_NAME}"
    WriteRegStr HKLM "${UNINST_KEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegStr HKLM "${UNINST_KEY}" "QuietUninstallString" '"$INSTDIR\Uninstall.exe" /S'
    WriteRegStr HKLM "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
    WriteRegStr HKLM "${UNINST_KEY}" "DisplayIcon" "$INSTDIR\${APP_EXE}"
    WriteRegStr HKLM "${UNINST_KEY}" "Publisher" "${APP_PUBLISHER}"
    WriteRegStr HKLM "${UNINST_KEY}" "DisplayVersion" "${APP_VERSION}"
    WriteRegStr HKLM "${UNINST_KEY}" "URLInfoAbout" "${APP_URL}"
    WriteRegDWORD HKLM "${UNINST_KEY}" "NoModify" 1
    WriteRegDWORD HKLM "${UNINST_KEY}" "NoRepair" 1
    WriteRegDWORD HKLM "${UNINST_KEY}" "EstimatedSize" 41300
SectionEnd

Section "Start Menu Shortcuts" SecStartMenu
    SetShellVarContext all
    SetOutPath "$INSTDIR"
    CreateDirectory "$SMPROGRAMS\${SHORT_NAME}"
    CreateShortcut "$SMPROGRAMS\${SHORT_NAME}\${SHORT_NAME}.lnk" "$INSTDIR\${APP_EXE}" "" "$INSTDIR\app.ico" 0
    CreateShortcut "$SMPROGRAMS\${SHORT_NAME}\Uninstall ${SHORT_NAME}.lnk" "$INSTDIR\Uninstall.exe" "" "$INSTDIR\app.ico" 0
SectionEnd

Section "Desktop Shortcut" SecDesktop
    SetShellVarContext all
    SetOutPath "$INSTDIR"
    CreateShortcut "$DESKTOP\${SHORT_NAME}.lnk" "$INSTDIR\${APP_EXE}" "" "$INSTDIR\app.ico" 0
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
    !insertmacro MUI_DESCRIPTION_TEXT ${SecCore} "Core game executable, SDL2 libraries, 8K remastered textures, sound effects, and music."
    !insertmacro MUI_DESCRIPTION_TEXT ${SecStartMenu} "Creates a Start Menu folder with shortcuts to launch and uninstall the game."
    !insertmacro MUI_DESCRIPTION_TEXT ${SecDesktop} "Places a quick-launch icon on the Desktop."
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Section "Uninstall"
    SetRegView 64
    SetShellVarContext all

    nsExec::Exec 'taskkill /F /IM ${APP_EXE}'
    Sleep 300

    Delete "$DESKTOP\${SHORT_NAME}.lnk"
    Delete "$SMPROGRAMS\${SHORT_NAME}\${SHORT_NAME}.lnk"
    Delete "$SMPROGRAMS\${SHORT_NAME}\Uninstall ${SHORT_NAME}.lnk"
    RMDir "$SMPROGRAMS\${SHORT_NAME}"

    RMDir /r "$INSTDIR\assets\remaster_8k\sprites"
    Delete "$INSTDIR\assets\remaster_8k\sprites_8k_meta.json"
    Delete "$INSTDIR\assets\remaster_8k\table_visible_12x.png"
    Delete "$INSTDIR\assets\remaster_8k\background_12x.png"
    RMDir "$INSTDIR\assets\remaster_8k"
    RMDir "$INSTDIR\assets"

    Delete "$INSTDIR\${APP_EXE}"
    Delete "$INSTDIR\SDL2.dll"
    Delete "$INSTDIR\SDL2_mixer.dll"
    Delete "$INSTDIR\PINBALL.DAT"
    Delete "$INSTDIR\FONT.DAT"
    Delete "$INSTDIR\PINBALL.MID"
    Delete "$INSTDIR\SOUND*.WAV"
    Delete "$INSTDIR\app.ico"
    Delete "$INSTDIR\Uninstall.exe"
    RMDir "$INSTDIR"

    DeleteRegKey HKLM "${UNINST_KEY}"
SectionEnd
