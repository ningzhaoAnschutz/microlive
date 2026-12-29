# MicroLive Software Distribution & Release Guide

This directory owns desktop packaging (`PyInstaller --onedir`), bundle auditing, code signing, notarization, and release verification for **MicroLive** (`1.0.44+`).

- **Shipped desktop platforms:**
  - **macOS Apple Silicon (`arm64`):** `MicroLive-<version>-macOS-arm64.dmg` (includes built-in **MPS** GPU acceleration via PyTorch).
  - **Windows 10/11 (`x64`):** `MicroLive-<version>-Windows-x64-Setup.exe` (**CPU** PyTorch build; NVIDIA GPU workstations should use `installation/microlive_cuda.yml`).
- **Repository & CI model:** Single public personal repository (`ningzhaoAnschutz/microlive`, `GPL-3.0-or-later`). GitHub Actions runs zero-secret CI (`.github/workflows/verify.yml`) and publishes PyPI wheels/sdists via OIDC Trusted Publishing (`.github/workflows/publish-pypi.yml`) when a GitHub Release is published. Desktop installers are built, audited, and signed locally on native Mac/Windows hosts — **zero signing secrets ever enter GitHub**.

---

## 1. Three-Tier File Classification (Shipped vs. Repo-Only vs. Private)

| Tier | Paths | Where It Goes |
| --- | --- | --- |
| **Tier 1 — Distributed Package** | `microlive/` (excluding `security_app.py`), `microlive/data/models/spot_detection_cnn.pth` (508 KB), 5 icons under `microlive/data/icons/`, `LICENSE`, `README.md` | PyPI wheel/sdist & desktop installers (`micro_mac.command` and `micro_windows.bat` are excluded from frozen desktop bundles). |
| **Tier 2 — Public Repo Only** | `notebooks/`, `simulations/`, `modeling/` (includes `FRAP_nuclei_model` fetched on demand by `model_downloader.py`), `docs/`, `tests/`, `installation/`, `.github/workflows/`, `software_distribution/` scripts/specs/runbooks, `CITATION.cff`, `pyproject.toml` | GitHub repository only (excluded from PyPI sdist/wheel and desktop installers). |
| **Tier 3 — Private / Local-Only** | Certificates & keys (`*.p12`, `*.pfx`, `*.pem`, `*.key`, `*.p8`, `*.cer`, `*.crt`, `*.csr`, `*.notary*`), `software_distribution/local_signing.env`, `.env*`, `.pypirc`, `microlive/gui/security_app.py`, `AGENTS.md`, `.agent/`, `.gemini/`, `build/`, `dist/`, `*.dmg`, `*.exe`, `*-SHA256SUMS.txt`, `artifacts/`, `releases/`, `__trash/`, experimental data/CSVs/TIFs | Strictly gitignored — never committed, pushed, or bundled. |

---

## 2. Directory Map (`software_distribution/`)

| File | Role |
| --- | --- |
| `local_signing.env.example` | Tracked template for optional local signing defaults (copy to gitignored `local_signing.env`). |
| `shared/microlive.spec` | Cross-platform PyInstaller `--onedir` spec (bundles CNN weights, 5 icons, `LICENSE`, `bioio` entry-point metadata; excludes notebook/dev bloat). |
| `shared/audit_bundle.py` | Pre-sign bundle auditor (`Info.plist`, arch, `otool -L` host-link check, assets, `--version`, `--verify-runtime`, 12-tab `--verify-ui`). |
| `shared/desktop-requirements-macos.txt` | Pruned Python 3.10 macOS `arm64` desktop build dependencies (includes MPS PyTorch + `truststore`). |
| `shared/desktop-requirements-windows-cpu.txt` | Pruned Python 3.10 Windows `x64` CPU desktop build dependencies (includes CPU PyTorch + `truststore` + `tzdata`). |
| `macos/build_macos.sh` | Native `arm64` PyInstaller build, `LC_ID_DYLIB` normalization, xattr cleanup, and `audit_bundle.py`. |
| `macos/sign_and_notarize_macos.sh` | Deepest-first Mach-O Hardened Runtime signer, `.app` notarization/stapling, `UDZO` `.dmg` packager, DMG notarization/stapling, `spctl`, SHA-256 receipt (plus `--ad-hoc` testing mode). |
| `macos/entitlements.plist` | Hardened Runtime entitlements for Python/PyTorch/PyQt5 dynamic loading. |
| `macos/RELEASE.md` | Step-by-step macOS Apple Silicon build, signing, notarization, and clean-DMG test runbook. |
| `windows/build_windows.ps1` | Windows `x64` CPU PyInstaller build, `audit_bundle.py`, and optional unsigned Inno Setup installer + SHA-256 receipt. |
| `windows/sign_windows.ps1` | Authenticode-signs `MicroLive.exe` first, builds `Setup.exe` (signing `unins000.exe`), signs `Setup.exe`, verifies signatures, writes SHA-256 receipt. |
| `windows/MicroLive.iss` | Inno Setup 6 installer script (`PrivilegesRequired=lowest`, `lzma2/ultra64`, preserves `%USERPROFILE%\.microlive\`). |
| `windows/RELEASE.md` | Step-by-step Windows `x64` CPU build, signing, and silent install/uninstall runbook. |

---

## 3. Four-Gate Release Go/No-Go Checklist

Only bump/tag `vX.Y.Z` and publish a GitHub Release after all four gates pass:

1. **Automated Tests & Version Parity:** `microlive/__init__.py` `__version__` == `CITATION.cff` `version` == tag `vX.Y.Z`; `pytest -q` passes on macOS and Windows; `simulations/tests/run_test.py` passes 9/9; `python -m build && twine check --strict dist/*` passes wheel/sdist manifest checks.
2. **Bundle Audit & Clean Standalone Install:** `audit_bundle.py` passes on both macOS (`arm64`, MPS) and Windows (`x64`, CPU); macOS `.dmg` passes `codesign --verify --deep --strict` + `spctl --assess --type exec`; Windows `Setup.exe` passes silent install, `--verify-runtime`, `--verify-ui` (with Conda off `PATH`), and silent uninstall preserving `%USERPROFILE%\.microlive\`.
3. **Visual 12-Tab GUI Inspection:** Inspect all 12 `--verify-ui` screenshots (`01_*.png` … `12_*.png`) from **both** installed OS builds for clipped controls, missing icons, or blank plots, plus quick manual smoke on real `.lif`/`.tif` data.
4. **GitHub Release → Automated PyPI OIDC Publish:** Push commit + tag `vX.Y.Z`, create a draft GitHub Release (`gh release create vX.Y.Z --draft`), upload signed `.dmg`, `Setup.exe`, and `*-SHA256SUMS.txt`, verify checksums, and publish. Publishing triggers `.github/workflows/publish-pypi.yml` (OIDC Trusted Publishing to PyPI).
