# FRReact 1.0

[Windows x64 setup](https://github.com/FisPrObXu/FRReact/releases/download/v1.0/FRReact-Setup.exe) · [Ubuntu 24.04 amd64](https://github.com/FisPrObXu/FRReact/releases/download/v1.0/FRReact-ubuntu-amd64.deb) · [Source](https://github.com/FisPrObXu/FRReact/releases/download/v1.0/FRReact-source.zip) · [SHA-256 checksums](https://github.com/FisPrObXu/FRReact/releases/download/v1.0/SHA256SUMS)

- Double-click **FRReact-Setup.exe** on Windows x64. Setup downloads a private runtime and scientific packages, checks their hashes and starts the Qt workbench. No WSL or VM is required. The installer is unsigned.
- On Ubuntu 24.04, run `sudo apt install ./FRReact-ubuntu-amd64.deb` and then `frreact --install` as a regular user.
- Both platforms build PyGCC SPEQ23 diagnostics locally. Search aqueous species, gas standards and solids, inspect reaction provenance and export results. Missing or conflicting inputs remain explicitly flagged. The diagnostic table does not replace a production database.
- Results refresh reuses table items. The workbench waits for background threads during shutdown and records failures in the local desktop log.
- Run the synthetic hydraulic and exchange examples with `frreact verify`. Validated parallel workflows, GEMS3K and separately registered thermodynamic databases require a configured research environment.

首次安装需联网。Windows 直接运行安装器，Ubuntu 安装后以普通用户完成初始化。两端共用同一桌面和高温组分检索。请先核对 SHA-256，并在升级前备份已有项目。

[Installation and scope](https://github.com/FisPrObXu/FRReact/blob/v1.0/README.md) · [中文手册](https://github.com/FisPrObXu/FRReact/blob/v1.0/docs/FRREACT_USER_MANUAL_CN.md)
