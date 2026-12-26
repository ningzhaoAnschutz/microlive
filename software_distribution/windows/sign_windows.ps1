<#
.SYNOPSIS
Authenticode-sign MicroLive.exe BEFORE packaging Setup.exe, build & sign Setup.exe
(including unins000.exe via Inno Setup SignTool), verify signatures, and write SHA256SUMS.txt.
#>
[CmdletBinding()]
param(
    [ValidateSet("SignTool", "AzureTrustedSigning")]
    [string]$Mode = "",
    [string]$DistDir = "",
    [string]$OutputDir = "",
    [string]$PythonExe = "",
    [string]$AppPublisher = "",
    [string]$AzureEndpoint = "",
    [string]$AzureCodeSigningAccountName = "",
    [string]$AzureCertificateProfileName = "",
    [string]$CertThumbprint = "",
    [string]$TimestampServer = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$LocalEnvPath = Join-Path $RepoRoot "software_distribution\local_signing.env"

function Get-LocalEnvValue([string]$Key) {
    if (-not (Test-Path -LiteralPath $LocalEnvPath)) { return "" }
    $Match = Get-Content -LiteralPath $LocalEnvPath | Where-Object { $_ -match "^$Key=" } | Select-Object -Last 1
    if (-not $Match) { return "" }
    $Val = ($Match -split "=", 2)[1].Trim()
    return $Val.Trim('"').Trim("'")
}

if (-not $Mode) { $Mode = Get-LocalEnvValue "WIN_SIGN_MODE" }
if (-not $Mode) { $Mode = "SignTool" }
if (-not $CertThumbprint) { $CertThumbprint = Get-LocalEnvValue "WIN_CERT_THUMBPRINT" }
if (-not $TimestampServer) { $TimestampServer = Get-LocalEnvValue "WIN_TIMESTAMP_SERVER" }
if (-not $TimestampServer) { $TimestampServer = "http://timestamp.digicert.com" }
if (-not $AzureEndpoint) { $AzureEndpoint = Get-LocalEnvValue "WIN_AZURE_ENDPOINT" }
if (-not $AzureCodeSigningAccountName) { $AzureCodeSigningAccountName = Get-LocalEnvValue "WIN_AZURE_ACCOUNT" }
if (-not $AzureCertificateProfileName) { $AzureCertificateProfileName = Get-LocalEnvValue "WIN_AZURE_PROFILE" }

if (-not $DistDir) { $DistDir = Join-Path $PSScriptRoot "build\dist\MicroLive" }
if (-not $OutputDir) { $OutputDir = Join-Path $PSScriptRoot "dist" }

$SigntoolCmd = Get-Command "signtool.exe" -ErrorAction SilentlyContinue
$SigntoolPath = if ($SigntoolCmd) { $SigntoolCmd.Source } else { "" }
if (-not $SigntoolPath) {
    $Found = Get-ChildItem -Path "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\signtool.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1
    if ($Found) { $SigntoolPath = $Found.FullName }
}
if (-not $SigntoolPath) {
    throw "signtool.exe not found in PATH or Windows Kits 10 bin directory."
}

if ($CertThumbprint -and ($CertThumbprint -notmatch '^[0-9a-fA-F]{40}$')) {
    throw "Invalid -CertThumbprint '$CertThumbprint' (expected 40-char hex SHA-1 thumbprint)."
}

$AzureMetaDir = $null
$AzureMetaJson = $null
$DlibPath = $null
$InstallerStage = $null

if ($Mode -eq "AzureTrustedSigning") {
    if (-not ($AzureEndpoint -and $AzureCodeSigningAccountName -and $AzureCertificateProfileName)) {
        throw "AzureTrustedSigning mode requires endpoint, account, and certificate profile."
    }
    $DlibPath = "${env:LOCALAPPDATA}\Microsoft\MicrosoftTrustedSigningClient\Azure.CodeSigning.Dlib.dll"
    if (-not (Test-Path -LiteralPath $DlibPath)) {
        throw "Azure.CodeSigning.Dlib.dll not found at $DlibPath."
    }
    $AzureMetaDir = Join-Path ([System.IO.Path]::GetTempPath()) ("microlive-sign-" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $AzureMetaDir | Out-Null
    $AzureMetaJson = Join-Path $AzureMetaDir "metadata.json"
    @{
        Endpoint = $AzureEndpoint
        CodeSigningAccountName = $AzureCodeSigningAccountName
        CertificateProfileName = $AzureCertificateProfileName
    } | ConvertTo-Json | Set-Content -Path $AzureMetaJson -Encoding Ascii
}

function Invoke-SignFile([string]$FilePath) {
    Write-Host "Signing $FilePath ($Mode)..."
    if ($Mode -eq "AzureTrustedSigning") {
        & $SigntoolPath sign /v /fd SHA256 /tr "http://timestamp.acs.microsoft.com" /td SHA256 /dlib $DlibPath /dmdf $AzureMetaJson $FilePath
    } elseif ($CertThumbprint) {
        & $SigntoolPath sign /v /fd SHA256 /sha1 $CertThumbprint /tr $TimestampServer /td SHA256 $FilePath
    } else {
        & $SigntoolPath sign /v /fd SHA256 /a /tr $TimestampServer /td SHA256 $FilePath
    }
    if ($LASTEXITCODE -ne 0) { throw "signtool failed for $FilePath" }

    $Sig = Get-AuthenticodeSignature -FilePath $FilePath
    if ($Sig.Status -ne "Valid") {
        throw "Authenticode verification failed for ${FilePath}: $($Sig.Status) ($($Sig.StatusMessage))"
    }
}

Push-Location $RepoRoot
try {
    $DistDir = (Resolve-Path -LiteralPath $DistDir).Path
    $MainExe = Join-Path $DistDir "MicroLive.exe"
    if (-not (Test-Path -LiteralPath $MainExe)) {
        throw "Missing MicroLive.exe at $MainExe"
    }
    Invoke-SignFile $MainExe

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
        throw "Inno Setup ISCC.exe not found."
    }

    if (-not $PythonExe) {
        $PyCmd = Get-Command "python.exe" -ErrorAction Stop
        $PythonExe = $PyCmd.Source
    }
    $Version = (& $PythonExe -c "import ast, pathlib; t = pathlib.Path('microlive/__init__.py').read_text(encoding='utf-8'); print(next(ast.literal_eval(n.value) for n in ast.parse(t).body if isinstance(n, ast.Assign) and any(getattr(tg, 'id', None) == '__version__' for tg in n.targets)))").Trim()
    $NumericVersion = (& $PythonExe -c "import re; v='$Version'; nums=[int(x) for x in re.findall(r'\d+', v)[:4]]; nums+=[0]*(4-len(nums)); print('.'.join(map(str, nums[:4])))").Trim()

    if ($Mode -eq "AzureTrustedSigning") {
        $SignToolDirective = "`$q$SigntoolPath`$q sign /fd SHA256 /tr `$qhttp://timestamp.acs.microsoft.com`$q /td SHA256 /dlib `$q$DlibPath`$q /dmdf `$q$AzureMetaJson`$q `$f"
    } elseif ($CertThumbprint) {
        $SignToolDirective = "`$q$SigntoolPath`$q sign /fd SHA256 /sha1 $CertThumbprint /tr `$q$TimestampServer`$q /td SHA256 `$f"
    } else {
        $SignToolDirective = "`$q$SigntoolPath`$q sign /fd SHA256 /a /tr `$q$TimestampServer`$q /td SHA256 `$f"
    }

    $OutputDir = (New-Item -ItemType Directory -Force -Path $OutputDir).FullName
    $InstallerStage = Join-Path $OutputDir (".microlive-installer-" + [Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $InstallerStage | Out-Null

    $IsccArgs = @(
        "/DAppVersion=$Version",
        "/DNumericVersion=$NumericVersion",
        "/DSourceDistDir=$DistDir",
        "/DOutputDir=$InstallerStage",
        "/DSignToolCmd=1",
        "/Ssigntool=$SignToolDirective"
    )
    if ($AppPublisher) { $IsccArgs += "/DAppPublisher=$AppPublisher" }
    $IsccArgs += (Join-Path $PSScriptRoot "MicroLive.iss")

    Write-Host "Packaging Setup.exe from signed binaries in $DistDir..."
    & $IsccPath @IsccArgs
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed." }

    $SetupName = "MicroLive-$Version-Windows-x64-Setup.exe"
    $SetupExe = Join-Path $InstallerStage $SetupName
    if (-not (Test-Path -LiteralPath $SetupExe -PathType Leaf)) {
        throw "Expected installer not found: $SetupExe"
    }
    Invoke-SignFile $SetupExe

    $Hash = (Get-FileHash -LiteralPath $SetupExe -Algorithm SHA256).Hash.ToLowerInvariant()
    $SumPath = Join-Path $OutputDir ($SetupName -replace '\.exe$', '-SHA256SUMS.txt')
    Move-Item -LiteralPath $SetupExe -Destination (Join-Path $OutputDir $SetupName) -Force
    [System.IO.File]::WriteAllText($SumPath, "$Hash  $SetupName" + [char]10, [System.Text.Encoding]::ASCII)
    Write-Host "Signed Windows installer ready: $(Join-Path $OutputDir $SetupName)"
    Write-Host "Wrote checksum receipt: $SumPath"
} finally {
    if ($InstallerStage -and (Test-Path -LiteralPath $InstallerStage)) {
        Remove-Item -LiteralPath $InstallerStage -Recurse -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
    if ($AzureMetaDir -and (Test-Path -LiteralPath $AzureMetaDir)) {
        Remove-Item -Recurse -Force -LiteralPath $AzureMetaDir -ErrorAction SilentlyContinue
    }
}
