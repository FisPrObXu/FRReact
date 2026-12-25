<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/frreact-banner-dark.png">
    <img src="docs/assets/brand/frreact-banner-light.png" alt="FRReact — Fluid–Rock Reactive Transport Simulator (流体—岩石反应输运模拟平台)" width="100%">
  </picture>
</p>

<h1 align="center">FRReact 2.5.33</h1>

FRReact simulates how fluids move through rock and how mineral dissolution and precipitation change the pore network. The desktop workbench lets you set up a model from CT data, inspect 3D fields and compare stages of a simulation in English or Chinese.

## Download the desktop preview

**[Ubuntu 24.04 (.deb)](https://github.com/FisPrObXu/FRReact/releases/download/v2.5.33-preview.20261224/FRReact-ubuntu-amd64.deb)** · **[Windows x64 (.exe)](https://github.com/FisPrObXu/FRReact/releases/download/v2.5.33-preview.20261224/FRReact-Setup.exe)** · [Source (.zip)](https://github.com/FisPrObXu/FRReact/releases/download/v2.5.33-preview.20261224/FRReact-source.zip) · [SHA-256 checksums](https://github.com/FisPrObXu/FRReact/releases/download/v2.5.33-preview.20261224/SHA256SUMS) · [Release notes](https://github.com/FisPrObXu/FRReact/releases/tag/v2.5.33-preview.20261224)

The **24 December 2026** preview runs on Ubuntu 24.04 x86-64. The Windows installer requires **WSL 2, WSLg and Ubuntu 24.04**. Verify the checksum before installation.

[English guide](docs/FRREACT_USER_MANUAL_EN.md) · [中文手册](docs/FRREACT_USER_MANUAL_CN.md)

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

The preview includes the Qt workbench, source code for both chemistry engine adapters and synthetic regression tests. All launchers use `bin/frreact`.

Both installers preserve existing projects. The application, virtual environment and user data reside in `~/.local/share/frreact` in Linux. Repeating setup retries an interrupted dependency install. A different existing build blocks replacement. Back up the whole directory including user data before changing versions. Removing the Debian package or Windows shortcut leaves this directory intact.

This preview covers desktop installation. Native PETSc/MPI, PhreeqcRM, GEMS3K, thermodynamic data, registered input packages and production services require separate provisioning and qualification. No research data, registered jobs, credentials or checkpoints are distributed. Do not use the preview as a replacement for a running production installation.

## Build

Building the desktop packages requires Python 3.12 and dpkg-deb.

Run `python3 packaging/build.py` on Ubuntu with dpkg-deb, then `packaging\build-windows.ps1` in Windows PowerShell with the .NET Framework compiler. Outputs go to `dist/desktop-preview`. The source archive uses an explicit file list. After setup, run `QT_QPA_PLATFORM=offscreen bin/frreact python -m unittest discover -s tests/desktop` from the installed directory.

## Author and manuscript

Software by Jingbo Xu, School of Earth Science and Engineering, Nanjing University.

**FRReact: A multiscale framework for coupled fluid-rock reactive transport**

[Software terms](LICENSES.md) · [MIT license](LICENSE)
