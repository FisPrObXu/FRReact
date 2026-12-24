# FRReact releases

## Desktop 0.3.28 · 24 December 2026

[Windows x64 setup](https://github.com/FisPrObXu/FRReact/releases/download/v2.5.33-preview.20261224/FRReact-Setup.exe) · [Ubuntu 24.04 amd64 package](https://github.com/FisPrObXu/FRReact/releases/download/v2.5.33-preview.20261224/FRReact-ubuntu-amd64.deb) · [Desktop source](https://github.com/FisPrObXu/FRReact/releases/download/v2.5.33-preview.20261224/FRReact-source.zip) · [SHA-256 checksums](https://github.com/FisPrObXu/FRReact/releases/download/v2.5.33-preview.20261224/SHA256SUMS)

- Close a single manager tab after reordering, resize experiment columns and panels, and switch between English and Chinese without changing input values.
- Inspect creation times, reorder queued jobs within one engine, and schedule, export or remove field snapshots.
- The source includes high-temperature PhreeqcRM and GEMS3K adapters, mineral precipitation and finite inventory handling, and pore-volume corrections.
- Both installers launch the same Qt workbench through `bin/frreact`. Windows requires WSL 2, WSLg and a default Ubuntu 24.04 distribution. Follow the [installation steps](https://github.com/FisPrObXu/FRReact/blob/v2.5.33-preview.20261224/README.md) before running the unsigned Windows installer. Desktop dependencies are installed per user.
- Production solver libraries, thermodynamic datasets, registered simulations and research results require separate provisioning. This preview covers the desktop and synthetic checks.

The desktop ZIP contains the installation source. The full GitHub tree also retains the synthetic tutorials, verification tools, previous examples and extended tests.

## Earlier preview · 15 December 2026

Software by Jingbo Xu, Nanjing University, School of Earth Science and Engineering. The selected licence for cleared FRReact code is MIT. Third-party terms are separate.

This build separates the transport runtime from sample-specific drivers. The synthetic hydraulic, two-water, storage, dry-mass and restart checks use no study folder. The Qt workflow exercises an isolated catalog. Upstream source archives and native libraries are acquired separately.

An independent Ubuntu 24.04 WSL2 installation passed all 24 acceptance checks, including the manual Qt workflow and serial and two-rank MPI restart tests on synthetic data. The release adds the copyright notice and documentation corrections to the tested software. The supported target is Linux x86-64 or WSL2, Python 3.12. Native Windows, macOS, multi-node deployment and production CT qualification are outside this installation exercise. The CT importer accepts archives without companion digest files. Checks on the arrays and their coordinates remain active.

This preview covers the source and synthetic exercises. The four-sample geological study is ongoing. The research images, sample data, manuscript, databases, original third-party patches, libraries and executable dependencies are excluded. Obtain the external prerequisites separately as described in LICENSES.md and TUTORIAL_CN.md.
