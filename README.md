<img align="right" src="frreact_desktop/assets/FRReact.png" alt="FRReact logo" width="112" height="112">

# FRReact

**FRReact: A multiscale framework for coupled fluid-rock reactive transport**

Software by Jingbo Xu, School of Earth Science and Engineering, Nanjing University.

## Desktop preview · 24 December 2026

| Platform | Download | Requirements |
| --- | --- | --- |
| Ubuntu | [Debian package](https://github.com/FisPrObXu/FRReact/releases/download/v2.5.33-preview.20261224/FRReact-ubuntu-amd64.deb) | Ubuntu 24.04 x86-64 |
| Windows | [Windows installer](https://github.com/FisPrObXu/FRReact/releases/download/v2.5.33-preview.20261224/FRReact-Setup.exe) | Windows x64 with WSL 2, WSLg and Ubuntu 24.04 |
| Source | [Desktop source ZIP](https://github.com/FisPrObXu/FRReact/releases/download/v2.5.33-preview.20261224/FRReact-source.zip) | Python 3.12 and dpkg-deb for packaging |

Check the [SHA-256 sums](https://github.com/FisPrObXu/FRReact/releases/download/v2.5.33-preview.20261224/SHA256SUMS) before installation. See the [release notes](https://github.com/FisPrObXu/FRReact/releases/tag/v2.5.33-preview.20261224), [English guide](docs/FRREACT_USER_MANUAL_EN.md) or [中文手册](docs/FRREACT_USER_MANUAL_CN.md).

FRReact couples fluid transport, aqueous chemistry and mineral reactions. This build contains the Qt research workbench, English and Chinese UI, source for both engine adapters, and synthetic regression tests. All paths launch the same `bin/frreact`. See [software terms](LICENSES.md) and [MIT license](LICENSE).

## Ubuntu 24.04 x86-64

Install with `sudo apt install ./FRReact-ubuntu-amd64.deb`, then run `frreact --install` as your regular user. Open FRReact from Applications or run `frreact desktop`. The package downloads the desktop wheels into a user-owned virtual environment on first use. For offline setup, point `PIP_FIND_LINKS` to a compatible wheelhouse and set `PIP_NO_INDEX=1`. Run `frreact --check` to verify the archive without installing it.

## Windows x64 with WSL 2

Use [WSLg](https://learn.microsoft.com/windows/wsl/tutorials/gui-apps) with Ubuntu 24.04 as the default WSL 2 distribution and a regular Linux user. Install these Ubuntu dependencies first.

```sh
sudo apt update
sudo apt install python3-venv openmpi-bin libgl1 libegl1 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libxcb-xinerama0 libxcb-render-util0 libsm6 libxrender1 libfontconfig1 libdbus-1-3
```

Check the published SHA-256 before opening the unsigned preview. Run `FRReact-Setup.exe`, confirm the installation, then use **FRReact (WSL)** in Start. Keep the same default distribution. The installer embeds the same Linux payload and downloads desktop wheels. The GUI and solver run under Linux. `FRReact-Setup.exe --check` tests unpacking and the entry point without creating a shortcut or installing dependencies.

## Data and scope

Both installers preserve existing projects. The application, virtual environment and user data reside in `~/.local/share/frreact` in Linux. Repeating setup retries an interrupted dependency install. A different existing build blocks replacement. Back up the whole directory including user data before changing versions. Removing the Debian package or Windows shortcut leaves this directory intact.

This preview covers desktop installation. Native PETSc/MPI, PhreeqcRM, GEMS3K, thermodynamic data, registered input packages and production services require separate provisioning and qualification. No research data, registered jobs, credentials or checkpoints are distributed. Do not use the preview as a replacement for a running production installation.

## Build

Run `python3 packaging/build.py` on Ubuntu with dpkg-deb, then `packaging\build-windows.ps1` in Windows PowerShell with the .NET Framework compiler. Outputs go to `dist/desktop-preview`. The source archive uses an explicit file list. After setup, run `QT_QPA_PLATFORM=offscreen bin/frreact python -m unittest discover -s tests/desktop` from the installed directory.
