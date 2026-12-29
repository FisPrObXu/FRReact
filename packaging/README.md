<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/brand/frreact-banner-dark.png">
    <img src="docs/assets/brand/frreact-banner-light.png" alt="FRReact — Fluid–Rock Reactive Transport Simulator (流体—岩石反应输运模拟平台)" width="100%">
  </picture>
</p>

<h1 align="center">FRReact 1.0</h1>

FRReact models fluid flow through rock and changes in the pore network as minerals dissolve or precipitate. The English and Chinese Qt workbench brings model setup, chemistry, 3D inspection and stage comparison into one application.

**[Windows x64 installer](https://github.com/FisPrObXu/FRReact/releases/download/v1.0/FRReact-Setup.exe)** · **[Ubuntu 24.04 amd64](https://github.com/FisPrObXu/FRReact/releases/download/v1.0/FRReact-ubuntu-amd64.deb)** · [Source](https://github.com/FisPrObXu/FRReact/releases/download/v1.0/FRReact-source.zip) · [SHA-256](https://github.com/FisPrObXu/FRReact/releases/download/v1.0/SHA256SUMS) · [Release notes](https://github.com/FisPrObXu/FRReact/releases/tag/v1.0)

[English guide](docs/FRREACT_USER_MANUAL_EN.md) · [中文手册](docs/FRREACT_USER_MANUAL_CN.md)

## Windows 10 or 11 x64

Check the published SHA-256 before opening the unsigned **FRReact-Setup.exe**. Double-click it and confirm setup. Allow about 250 MiB of downloads and 3 GB of disk space. Setup installs a private Python runtime and dependencies from python.org and PyPI, calculates high-temperature tables, checks the desktop and opens FRReact. Start it again from the Start menu or desktop. It runs directly on Windows with .NET Framework 4.8. No WSL, VM, separate Python installation or administrator account is required.

Windows 用户双击 **FRReact-Setup.exe**，确认后等待下载和校验。安装结束会打开中文或英文工作台。以后可从桌面或开始菜单启动。首次安装需联网，不需要 WSL 或虚拟机。

The per-user installation is in `%LOCALAPPDATA%\FRReact`. Setup caches verified packages in `%LOCALAPPDATA%\FRReactPackages`. Run `FRReact-Setup.exe --check` for a temporary installation test without shortcuts. For a numerical check in PowerShell, use `& "$env:LOCALAPPDATA\FRReact\bin\frreact.exe" verify`.

## Ubuntu 24.04 x86-64

Install with `sudo apt install ./FRReact-ubuntu-amd64.deb`, then run `frreact --install` as your regular user. Open **FRReact** from Applications or run `frreact desktop`. First use downloads wheels into a private virtual environment under `~/.local/share/frreact`. Run `frreact --check` for an archive check or `frreact verify` for two synthetic examples. For offline setup, supply a compatible wheelhouse through `PIP_FIND_LINKS` and set `PIP_NO_INDEX=1`.

## High-temperature queries

Open **Database Manager → PhreeqcRM → PyGCC components** and select **PyGCC_SPEQ23**. On installations with registered databases, use the component search under **Continuous T/P databases**. Inspect aqueous species, gas standards, solids and water between 225 and 340 °C at 17.70–18.68 MPa absolute. The source, reaction and status accompany each result. Blank values mean unavailable. Check phase validity and extrapolation flags before use. These are diagnostic values. Existing calculations keep their registered databases.

```sh
frreact chemistry ht --source PyGCC_SPEQ23 --temperature 300 --pressure-mpa 18.6 --components OH-
```

## Scope and storage

Both platforms use the same Qt application and solver adapters. The desktop includes synthetic examples. A configured research installation is required for registered databases, validated production runs, PETSc/MPI services and GEMS3K. The packaged PhreeqcRM wheel differs from the precision-patched research build. Do not resume research jobs with a desktop installation.

Keep a backup of the entire per-user folder, including projects and logs, before upgrading or removing it. A different existing build blocks replacement. Removing the Debian package or Windows shortcuts leaves the user folder intact.

## Build

From the source root run `python3 packaging/build.py` on Ubuntu with Python 3.12 and dpkg-deb. Then run `packaging\build-windows.ps1` from Windows PowerShell with the .NET Framework compiler on the same files. Outputs go to `dist/FRReact-1.0`. Both packages use the same source manifest. The Windows dependency hashes are in [windows-x64.lock](packaging/windows-x64.lock).

## Author and manuscript

Software by Jingbo Xu, School of Earth Science and Engineering, Nanjing University.

**FRReact: A multiscale framework for coupled fluid-rock reactive transport**

[Software terms](LICENSES.md) · [MIT license](LICENSE)
