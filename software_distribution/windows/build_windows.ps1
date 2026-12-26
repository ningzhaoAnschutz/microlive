<#
.SYNOPSIS
Build and audit MicroLive for Windows x64 (CPU PyTorch) using PyInstaller --onedir,
and optionally package an unsigned Inno Setup installer.
For signed production releases, pass -SkipInstaller and then run sign_windows.ps1.
#>
[CmdletBinding()]
param(
    [switch]$SkipInstaller,
    [switch]$SkipAudit,
    [string]$PythonExe = "",
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if ($RepoRoot -match '(?i)\\OneDrive([^\\]*)\\' -or ($env:OneDrive -and $RepoRoot.StartsWith($env:OneDrive, [System.StringComparison]::OrdinalIgnoreCase))) {
    Write-Warning "Checkout path ($RepoRoot) is inside OneDrive; pause OneDrive sync during builds to avoid file locks."
}
if ($RepoRoot.Length -gt 95) {
    Write-Warning "Checkout path length ($($RepoRoot.Length) chars) exceeds 95 chars; consider building from a shorter path."
}

Push-Location $RepoRoot
try {
    if (-not $PythonExe) {
        $Candidate = Join-Path $RepoRoot ".venv\Scripts\python.exe"
        if (Test-Path -LiteralPath $Candidate) {
            $PythonExe = $Candidate
        } else {
            $PythonExe = (Get-Command "python.exe" -ErrorAction Stop).Source
        }
    }
    if (-not (Test-Path -LiteralPath $PythonExe)) {
        throw "Python interpreter not found at $PythonExe"
    }

    $Arch = (& $PythonExe -c "import platform; print(platform.machine())").Trim()
    if ($Arch -notin @("AMD64", "x86_64")) {
        throw "Expected 64-bit x64 Python, found '$Arch'."
    }

    & $PythonExe -c "import PyInstaller" 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller is not installed in $PythonExe. Install software_distribution\shared\desktop-requirements-windows-cpu.txt."
    }

    $Version = (& $PythonExe -c "import ast, pathlib; t = pathlib.Path('microlive/__init__.py').read_text(encoding='utf-8'); print(next(ast.literal_eval(n.value) for n in ast.parse(t).body if isinstance(n, ast.Assign) and any(getattr(tg, 'id', None) == '__version__' for tg in n.targets)))").Trim()
    $NumericVersion = (& $PythonExe -c "import re; v='$Version'; nums=[int(x) for x in re.findall(r'\d+', v)[:4]]; nums+=[0]*(4-len(nums)); print('.'.join(map(str, nums[:4])))").Trim()

    $BuildDir = Join-Path $PSScriptRoot "build"
    $WorkDir = Join-Path $BuildDir "work"
    $PyInstDistDir = Join-Path $BuildDir "dist"
    $DistOutputDir = if ($OutputDir) { $OutputDir } else { Join-Path $PSScriptRoot "dist" }

    if (Test-Path -LiteralPath $BuildDir) {
        Remove-Item -Recurse -Force -LiteralPath $BuildDir
    }
    New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
    New-Item -ItemType Directory -Force -Path $PyInstDistDir | Out-Null
    New-Item -ItemType Directory -Force -Path $DistOutputDir | Out-Null

    Write-Host "Building MicroLive $Version ($NumericVersion) for Windows x64 (CPU) with PyInstaller..."
    & $PythonExe -m PyInstaller `
        --noconfirm `
        --clean `
        --workpath "$WorkDir" `
        --distpath "$PyInstDistDir" `
        (Join-Path $RepoRoot "software_distribution\shared\microlive.spec")
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }

    $AppDistDir = Join-Path $PyInstDistDir "MicroLive"
    if (-not (Test-Path -LiteralPath (Join-Path $AppDistDir "MicroLive.exe"))) {
        throw "Expected MicroLive.exe not found in $AppDistDir"
    }

    Copy-Item -Force (Join-Path $RepoRoot "LICENSE") (Join-Path $AppDistDir "LICENSE")

    if (-not $SkipAudit) {
        $ShotsDir = Join-Path $RepoRoot "artifacts\win-verify-ui-$Version"
        New-Item -ItemType Directory -Force -Path $ShotsDir | Out-Null
        & $PythonExe (Join-Path $RepoRoot "software_distribution\shared\audit_bundle.py") `
            --platform windows-x64 `
            --bundle "$AppDistDir" `
            --screenshots-dir "$ShotsDir"
        if ($LASTEXITCODE -ne 0) { throw "Windows bundle audit failed." }
    }

    if (-not $SkipInstaller) {
        $IsccCmd = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
        $IsccPath = if ($IsccCmd) { $IsccCmd.Source } else { "" }
        if (-not $IsccPath) {
            foreach ($Candidate in @(
                "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
                "${env:ProgramFiles}\Inno Setup 6\ISCC.exe",
                "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
            )) {
                if (Test-Path -LiteralPath $Candidate) {
                    $IsccPath = $Candidate
                    break
                }
            }
        }
        if (-not $IsccPath) {
            throw "Inno Setup ISCC.exe not found. Install Inno Setup 6 or pass -SkipInstaller."
        }

        Write-Host "Packaging unsigned Inno Setup installer (for signed release, pass -SkipInstaller and run sign_windows.ps1)..."
        & $IsccPath `
            "/DAppVersion=$Version" `
            "/DNumericVersion=$NumericVersion" `
            "/DSourceDistDir=$AppDistDir" `
            "/DOutputDir=$DistOutputDir" `
            (Join-Path $PSScriptRoot "MicroLive.iss")
        if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed." }

        $SetupName = "MicroLive-$Version-Windows-x64-Setup.exe"
        $SetupExe = Join-Path $DistOutputDir $SetupName
        if (-not (Test-Path -LiteralPath $SetupExe -PathType Leaf)) {
            throw "Expected installer not found: $SetupExe"
        }
        $Hash = (Get-FileHash -LiteralPath $SetupExe -Algorithm SHA256).Hash.ToLowerInvariant()
        $SumPath = Join-Path $DistOutputDir ($SetupName -replace '\.exe$', '-SHA256SUMS.txt')
        [System.IO.File]::WriteAllText($SumPath, "$Hash  $SetupName" + [char]10, [System.Text.Encoding]::ASCII)
        Write-Host "Wrote checksum receipt: $SumPath"
    }

    Write-Host "Windows build ready in $AppDistDir"
} finally {
    Pop-Location
}
