# FRReact 2.5.33 software preview

Software by Jingbo Xu, Nanjing University, School of Earth Science and Engineering. The selected licence for cleared FRReact code is MIT. Third-party terms are separate.

This build separates the transport runtime from sample-specific drivers. The synthetic hydraulic, two-water, storage, dry-mass and restart checks use no study folder. The Qt workflow exercises an isolated catalog. Upstream source archives and native libraries are acquired separately.

An independent Ubuntu 24.04 WSL2 installation passed all 24 acceptance checks, including the manual Qt workflow and serial and two-rank MPI restart tests on synthetic data. The release adds the copyright notice and documentation corrections to the tested software. The supported target is Linux x86-64 or WSL2, Python 3.12. Native Windows, macOS, multi-node deployment and production CT qualification are outside this installation exercise. The CT importer accepts archives without companion digest files. Checks on the arrays and their coordinates remain active.

This preview covers the source and synthetic exercises. The four-sample geological study is ongoing. The research images, sample data, manuscript, databases, original third-party patches, libraries and executable dependencies are excluded. Obtain the external prerequisites separately as described in LICENSES.md and TUTORIAL_CN.md.
