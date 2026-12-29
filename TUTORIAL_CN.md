# FRReact 独立安装与合成实验

论文题名为 **FRReact: A multiscale framework for coupled fluid-rock reactive transport**。Windows x64 直接运行 FRReact-Setup.exe 即可安装和启动。下文是 Ubuntu 24.04 下的可选源码与并行测试流程。验证 ZIP 只用 Python 标准库，不需要原始电脑。安装需要联网取得依赖或使用自己的离线软件源。请在 Linux 家目录操作，避免 Windows 挂载盘丢失执行位。保留验签后的原目录，复制一份 source 作工作区。在工作区根目录使用 Bash。

## 1 准备环境

使用 Python 3.12 和匹配的头文件。系统软件由本机管理员按需安装。Ubuntu 参考命令如下。

```bash
sudo apt install python3.12-venv python3.12-dev build-essential cmake swig zlib1g-dev \
  libgl1 libegl1 libopengl0 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 \
  libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-util1 libxcb-xkb1 \
  libdbus-1-3 libfontconfig1 fonts-noto-cjk
python3.12 --version
cmake --version
swig -version
```

CMake 至少 3.24，SWIG 使用 4 系列。按 [原生输入表](examples/quickstart/NATIVE_PAIR.md) 从 PyPI 取得 PhreeqcRM 0.0.20 源码归档，从 yaml-cpp 上游取得 0.8.0 标签归档。按表中名称放在工作区外的同一目录，先核对使用条件和 SHA-256。构建器会再次核验这两份归档，不接受同名的其他版本。将下方 deps 改为实际目录。

```bash
deps="$HOME/frreact-deps"
sha256sum "$deps/phreeqcrm-0.0.20.tar.gz" "$deps/0.8.0.tar.gz"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=var/runtime/analysis/venv/bin/python
```

完整自动验收在全新工作区执行 `tools/check_install.sh "$deps"`。脚本创建虚拟环境、安装依赖、构建、运行恢复及桌面测试和离屏 Qt。通过后直接去第 4 节。需要逐项排查时，在另一份新工作区依次执行第 2、3 节。重开 shell 后重新设置上面的变量。请勿覆盖已有的虚拟环境、构建目录或保存点。

## 2 安装并检查水力与物质守恒

```bash
python3.12 -m venv var/runtime/analysis/venv
"$py" -I -m pip install -r requirements-desktop.txt -r requirements-native.txt
"$py" -I -m pip check
bin/frreact verify > var/methods-result.json
bin/frreact test
"$py" -I -B examples/quickstart/hydraulic_partition.py
"$py" -I -B examples/quickstart/shared_capacity.py
"$py" -I -B examples/quickstart/dry_inventory.py
```

对照 expected.json 检查合成面导流与两水域交换。记录 Python 小版本及数值包版本。测试末尾应为 OK。分别比较低、高导流情形的 net_pct（约 8.847185 和 −12.211221），查看共享容量重算次数是否大于零，再核对两步干基 Si 累计变化 −1.75 mmol。输入由脚本构造。任何失败都保留命令、退出码和原始输出，不改 expected.json。

## 3 原生构建与自动恢复测试

```bash
"$py" -I -B tools/build_native_example.py "$deps" var/pair-runtime --jobs 1
"$py" -I -B examples/quickstart/check_native_pair.py \
  --runtime var/pair-runtime --database var/pair-runtime/phreeqc.dat
```

构建在临时源树重建六处双精度输出修改并比对差异摘要，随后离线编译。保留 runtime_manifest.json、precision-changes.json 及本地生成的上游许可与通知。Python.h 未找到时检查系统头文件与解释器是否匹配，必要时传入 --python-include。数据库来自接收端取得的已核验归档，仅供当地实验。不要从其他项目替换数据库或混用扩展模块。预期 clock_s 为 [0, 86400, 172800]，损坏的末代和重复续算均应被拒绝。可选双进程环境见 [PETSc 步骤](examples/quickstart/NATIVE_PAIR.md#optional-petsc-check)。

## 4 手动保存、退出、恢复

```bash
args=(--runtime var/pair-runtime --database var/pair-runtime/phreeqc.dat --output var/pair-run)
"$py" -I -B examples/quickstart/native_pair.py start "${args[@]}"
cat var/pair-run/HEAD.json
"$py" -I -B examples/quickstart/native_pair.py resume "${args[@]}"
"$py" -I -B examples/quickstart/native_pair.py verify "${args[@]}"
```

每条命令启动一个独立进程。可在第一天后退出终端，再进入同一工作区重设 py 和 args 后继续。0.8 mL 流动水与 0.2 mL 界面水在封闭系统中交换，仅界面水与方解石反应。观察第一天和第二天的界面 pH 约为 9.9183 和 9.9194。检查 HEAD.json 指向当前和上一代，verify 不再推进时间。想重做请换新输出目录。合成结果不能证明真实 CT 或地质历史通过验收。

## 5 真实窗口和人工操作

```bash
QT_QPA_PLATFORM=offscreen "$py" -I -B tools/check_manual.py
QT_QPA_PLATFORM=xcb "$py" -I -B tools/check_qt_workflow.py
QT_QPA_PLATFORM=xcb "$py" -I -B tools/check_qt_workflow.py --prepare
QT_QPA_PLATFORM=xcb "$py" -I -B tools/check_qt_workflow.py --interactive
QT_QPA_PLATFORM=xcb "$py" -I -B tools/check_qt_workflow.py --inspect
```

在有显示的 Linux 会话或 WSLg 中执行。第二条会短暂显示真实窗口，自动键入、点击并打开只读模型，翻阅手册，在计算管理器点击合成沙盒任务，验证两天后生成四组场，再重开临时目录数据库。输出应含 xcb、两个项目、sandbox_s 为 172800、field_sets 为 4。submitted 为 0 表示没有正式提交。若报 xcb 加载失败，检查 DISPLAY、WSLg、上述 XCB 库及 `ldd "$("$py" -c 'import PySide6, pathlib; print(pathlib.Path(PySide6.__file__).parent / "Qt/plugins/platforms/libqxcb.so")')"` 中的缺项。无显示时可用 offscreen 调试，并将真实显示标记为未测。

第三条只运行一次。在新工作副本中把 A 阶段温度从 25 改成 26 °C，核对预览，保存并查看 var/qt-demo/synthetic-input.json。确认 A、B 各 86400 秒，网格为 8。第四条打开主窗口。

1. 准备步骤在 var/qt-demo 中创建 QASand、QAClay 和一条 QA Sandbox 合成草稿。筛选 QASand，点击选中，清空筛选并核对属性。
2. 展开项目，打开模型版本，核对材料和边界页能显示。使用 F1，翻到下一主题并返回。关闭帮助。
3. 打开“计算 → 计算管理器”，在下方列表选中 QA Sandbox 草稿并点击“在沙盒中运行（合成项目）”。等待任务管理器完成，重开计算管理器或刷新，核对状态为 COMPLETED。结果页选合成演示，检查 A、B 两阶段各一组 VTI 和一组面通量。沙盒使用 8³ 网格演示界面，与第 4 节原生反应算例分别计分。不要连接正式队列或导入真实样品。
4. 退出主窗口后运行第五条，核对两个阶段的压力范围（Pa）和孔体积（m³）。孔体积由 VTI 孔隙率乘单元体积后求和。再运行第四、五条，用同一个 var/qt-demo 目录核对项目、版本和结果仍存在，不重复执行已完成的任务。普通桌面另用 bin/frreact desktop --native --no-auto-scan 启动。报告显示后端、窗口缩放、中文字体、交互结果和软件版本。未操作的环节标为未测。人工 GUI、自动控件与命令行原生恢复分别记录。

实际 CT 另需独立的输入审查、求解环境、库和来源指纹。未配备这些材料时应停止该路径，安装验收不要求构造正式计算凭据。

## 6 建立原生教学任务并选择 MPI

第 3 节构建器从用户另行取得的 PhreeqcRM 0.0.20 归档提取 database/phreeqc.dat，原样保存至 var/pair-runtime/phreeqc.dat。ZIP 不附数据库。第 5 节的 --prepare 或 --interactive 会仅在教学目录登记这份库。若上次清理了工作区，请先按第 1 至 3 节恢复构建。普通桌面有独立目录，可在数据库管理器选择“登记数据库文件…”并选择本机合法取得的兼容库。不要用教学库代替正式 CT 所需的 Thermoddem。

在“新建计算请求”中选 QASand 或 QAClay 的 **r0002 · QA Calcite**，确认已选 phreeqc.dat 后预检。可以登记本地合成请求。原始 r0001 示例含 Muscovite，教学库没有该相，预检拒绝属于预期行为。不得为通过校验删改真实模型。

1. 在教学主窗口打开“计算 → 计算管理器 → 新建教学计算 · 串行 / MPI 双进程”。普通“新建计算请求”读取所选项目的类型，QASand 和 QAClay 的合成沙盒固定单进程。双水域教学任务单独使用第 4 节的 25 °C、两格方解石模型，不使用沙盒中修改的参数。
2. 选串行，点“建立教学任务”，再点“运行并验证保存恢复”。检查 172800 秒、界面 pH 约 9.91944、方解石约 1.48258 × 10⁻⁷ mol。重新打开读取结果。任务与验收结果分别写入 var/qt-demo/pair-serial 下的 request.json 和 result.json。临时检查点由验证程序清理，如需保留检查点使用第 4 节。
3. 选 MPI 双进程，可先建立本地草稿。缺少依赖时界面会列出缺项，执行按钮保持禁用。禁止把仅选择 MPI 或保存草稿记为并行运行成功。准备好同一 Python 3.12 环境的 mpi4py、petsc4py 和带 SuperLU_DIST 的 PETSc、匹配的 mpiexec 后重开窗口执行，检查实际为 2 个进程。结果单独存入 var/qt-demo/pair-mpi。仅用于合成教学，不连接正式计算服务。
4. 可选构建参考环境为 Open MPI 4.1.6、PETSc 3.26.1、SuperLU_DIST 9.2.1、mpi4py 4.1.2、petsc4py 3.26.1。仅在接收电脑的独立环境操作。已有匹配安装时直接运行最后一条探测命令。仅有 mpiexec 时，先按各自许可从 PETSc 和 SuperLU_DIST 上游取得工具脚本指定的两份源码包，放入单独目录，准备同一 MPI 的 mpicc、mpicxx、Make、CMake、BLAS/LAPACK 开发库。按需执行以下步骤，编译较耗时。不要混用系统与其他环境的 MPI。

```bash
py="$PWD/var/runtime/analysis/venv/bin/python"
prefix="$PWD/var/runtime/petsc/distributed-3.26.1"
unset PETSC_DIR PETSC_ARCH
bash tools/build_petsc_transport.sh "$deps" "$prefix"
export PETSC_DIR="$prefix"
export LD_LIBRARY_PATH="$PETSC_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$py" -I -m pip install setuptools wheel Cython
MPICC=mpicc "$py" -I -m pip install --no-build-isolation --no-binary=mpi4py,petsc4py --no-deps mpi4py==4.1.2 petsc4py==3.26.1
mpiexec -n 2 "$py" -I -B -c 'from mpi4py import MPI; from petsc4py import PETSc; assert MPI.COMM_WORLD.size == PETSc.COMM_WORLD.getSize() == 2 and PETSc.Sys.hasExternalPackage("superlu_dist"); print(MPI.COMM_WORLD.rank, PETSc.Sys.getVersion())'
```

WSL 若在 MPI 初始化探测图形设备时超时，可仅在教学终端临时设置 `export HWLOC_COMPONENTS=-gl` 后再探测，并从该终端启动教学窗口。接收端使用 -O0 编译的 petsc4py 接口做了功能验证，不能据此推断性能。

缺少配套编译环境时保留串行结果，记录具体障碍，将 optional_mpi 标为 NOT_RUN。公开预览无需在接收端部署三十进程生产环境。
