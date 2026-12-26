# MicroLive for Windows (`x64` CPU) Release Guide

Builds, audits, Authenticode-signs, packages, and verifies `MicroLive-<version>-Windows-x64-Setup.exe` using **PyInstaller `--onedir`** + **Inno Setup 6**.

> **GPU Note:** The standalone Windows installer ships **PyTorch CPU** to stay well below GitHub Releases' 2 GB per-file limit (`~300–450 MB` installer). Users with NVIDIA GPUs should install via `installation/microlive_cuda.yml` or `pip install torch --index-url https://download.pytorch.org/whl/cu124` followed by `pip install microlive`.

## 1. One-Time Prerequisites

- Windows 10/11 x64 host with Python 3.10 x64, [Inno Setup 6](https://jrsoftware.org/isinfo.php), and Windows 11 SDK (`signtool.exe` — auto-discovered by `sign_windows.ps1`).
- Clean build environment:
  ```powershell
  conda create -n microlive_dist python=3.10 pip -y
  conda activate microlive_dist
  pip install -r software_distribution\shared\desktop-requirements-windows-cpu.txt
  pip install --no-deps -e .
  ```
- Optional signing defaults in gitignored `software_distribution\local_signing.env`.

## 2. Build & Audit `build\dist\MicroLive\`

```powershell
# Unsigned test installer:
.\software_distribution\windows\build_windows.ps1 -PythonExe "$env:CONDA_PREFIX\python.exe"

# Signed release (sign inner MicroLive.exe BEFORE Inno Setup):
.\software_distribution\windows\build_windows.ps1 -PythonExe "$env:CONDA_PREFIX\python.exe" -SkipInstaller
```

## 3. Authenticode-Sign & Package `Setup.exe`

```powershell
# Standard signtool.exe (SSL.com eSigner / Certum SimplySign / EV token):
.\software_distribution\windows\sign_windows.ps1 -Mode SignTool

# Or Azure Trusted Signing:
.\software_distribution\windows\sign_windows.ps1 -Mode AzureTrustedSigning `
  -AzureEndpoint "<endpoint>" -AzureCodeSigningAccountName "<acct>" -AzureCertificateProfileName "<profile>"
```

Outputs (gitignored):
- `software_distribution\windows\dist\MicroLive-<version>-Windows-x64-Setup.exe`
- `software_distribution\windows\dist\MicroLive-<version>-Windows-x64-Setup-SHA256SUMS.txt`

## 4. Clean Silent Install, `--verify-ui` & Uninstall Test

```powershell
$Setup = "software_distribution\windows\dist\MicroLive-<version>-Windows-x64-Setup.exe"
$InstallDir = Join-Path $env:TEMP "microlive-install-test"
$ShotsDir = "artifacts\win-installed-ui"
Start-Process -Wait -FilePath $Setup -ArgumentList "/VERYSILENT","/SUPPRESSMSGBOXES","/NORESTART","/DIR=`"$InstallDir`""
& (Join-Path $InstallDir "MicroLive.exe") --version
& (Join-Path $InstallDir "MicroLive.exe") --verify-runtime
& (Join-Path $InstallDir "MicroLive.exe") --verify-ui $ShotsDir (Join-Path $ShotsDir "report.json")
Start-Process -Wait -FilePath (Join-Path $InstallDir "unins000.exe") -ArgumentList "/VERYSILENT","/SUPPRESSMSGBOXES","/NORESTART"
```
