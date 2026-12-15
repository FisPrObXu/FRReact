"""Run a local, fixed two-cell chemistry exercise outside the production queues."""
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from shutil import which
import sys

from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QComboBox, QDialog, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout

from ..core.databases import DatabaseManager

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / 'var/pair-runtime'
DATABASE = RUNTIME / 'phreeqc.dat'
TEACHING = ROOT / 'var/qt-demo'
EXPECTED = '5b80d45c989cd1db7aab485e198321ba550d5902be8097c8be26d85ba03da278'


def teaching_catalog(catalog):
    return catalog.path.resolve() == (TEACHING / 'catalog.sqlite').resolve()


def register_example(catalog):
    """Index only the pinned, locally extracted file in the teaching catalog."""
    if not teaching_catalog(catalog):
        raise ValueError('仅限独立教学目录')
    if not DATABASE.is_file():
        raise ValueError('缺少 var/pair-runtime/phreeqc.dat。按教程第 3 节从外部归档构建本地运行库。')
    if sha256(DATABASE.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError('phreeqc.dat 与 PhreeqcRM 0.0.20 教学库不符。请检查原始归档。')
    for row in catalog.list_databases():
        if row['sha256'] == EXPECTED and row['source_path'] == str(DATABASE):
            return row['id']
    return DatabaseManager(catalog).register_file(DATABASE).id


def missing_dependencies(parallel):
    missing = [p for p in ('numpy', 'scipy', 'yaml') if find_spec(p) is None]
    if not (RUNTIME / 'runtime_manifest.json').is_file():
        missing.append('PhreeqcRM 运行库')
    if parallel:
        if not which('mpiexec'):
            missing.append('mpiexec')
        missing.extend(p for p in ('mpi4py', 'petsc4py') if find_spec(p) is None)
    return missing


class NativeTask(QDialog):
    def __init__(self, catalog, parent=None):
        super().__init__(parent)
        self.catalog = catalog
        self.setWindowTitle('新建教学计算 · 双水域方解石')
        self.resize(650, 440)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel('独立两格模型 · 25 °C · 两天 · phreeqc.dat\n'
                                '使用本地 PhreeqcRM。原生计算与合成沙盒分开，不提交科研队列。'))
        self.backend = QComboBox()
        self.backend.addItems(['串行 · SciPy', 'MPI · 2 进程 · PETSc + SuperLU_DIST'])
        layout.addWidget(self.backend)
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        layout.addWidget(self.preview)
        self.create = QPushButton('建立教学任务')
        self.run = QPushButton('运行并验证保存恢复')
        layout.addWidget(self.create)
        layout.addWidget(self.run)
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(ROOT))
        self.process.finished.connect(self.finished_task)
        self.process.errorOccurred.connect(self.launch_error)
        self.backend.currentIndexChanged.connect(self.refresh)
        self.create.clicked.connect(self.plan)
        self.run.clicked.connect(self.execute)
        self.refresh()

    def refresh(self):
        self.parallel = self.backend.currentIndex() == 1
        self.output = TEACHING / ('pair-mpi' if self.parallel else 'pair-serial')
        self.create.setEnabled(False)
        self.run.setEnabled(False)
        try:
            db = register_example(self.catalog)
            self.preview.setPlainText(f'已登记 phreeqc.dat · {db}\n时钟 0 → 86400 → 172800 秒')
            self.request = dict(database_sha256=EXPECTED, ranks=2 if self.parallel else 1,
                                methods_sha256=sha256((ROOT / 'METHODS.json').read_bytes()).hexdigest())
            draft = self.output / 'request.json'
            if not draft.exists():
                self.create.setEnabled(True)
            elif json.loads(draft.read_bytes()) != self.request:
                raise ValueError('已有其他版本的任务，保留原目录并使用新副本。')
            elif (self.output / 'result.json').exists():
                self.show_result(json.loads((self.output / 'result.json').read_bytes()))
                return
            else:
                self.preview.appendPlainText('任务已建立 · ' + self.output.name)
            missing = missing_dependencies(self.parallel)
            if missing:
                self.preview.appendPlainText('缺少 ' + '、'.join(missing) + '。可建立草稿，补齐依赖后重开。')
            elif draft.exists():
                self.run.setEnabled(True)
            if self.parallel:
                self.preview.appendPlainText('运行时核验 MPI 通信与 PETSc 的 SuperLU_DIST 支持。')
        except (ValueError, OSError, KeyError, TypeError, IndexError) as e:
            self.preview.setPlainText('预检未通过 · ' + str(e))

    def plan(self):
        try:
            self.output.mkdir(exist_ok=True)
            with (self.output / 'request.json').open('x') as stream:
                json.dump(self.request, stream)
        except OSError as e:
            self.preview.appendPlainText(str(e))
            return
        self.refresh()

    def execute(self):
        self.refresh()
        if not self.run.isEnabled():
            return
        self.backend.setEnabled(False)
        self.run.setEnabled(False)
        args = ['-I', '-B', 'examples/quickstart/check_native_pair.py',
                '--runtime', str(RUNTIME), '--database', str(DATABASE)]
        if self.parallel:
            args.append('--petsc')
        self.preview.appendPlainText('正在运行，临时检查点在验证后清理。')
        self.process.start(sys.executable, args)

    def launch_error(self, error):
        if error == QProcess.FailedToStart:
            self.backend.setEnabled(True)
            self.refresh()
            self.preview.appendPlainText(self.process.errorString())

    def show_result(self, result):
        if (result['model']['ranks'] != self.request['ranks'] or
                result['model']['source_database_sha256'] != EXPECTED or
                result['clock_s'] != [0, 86400, 172800]):
            raise ValueError('结果与所选任务不一致')
        film = result['final_cells'][1]
        self.preview.appendPlainText(f"通过 · {result['model']['ranks']} 进程 · 172800 秒\n"
                                     f"界面 pH {film['pH']:.6f}，方解石 {film['calcite_mol']:.8g} mol\n"
                                     f"结果 var/qt-demo/{self.output.name}/result.json")

    def finished_task(self, code, status):
        self.backend.setEnabled(True)
        raw = bytes(self.process.readAllStandardOutput())
        errors = bytes(self.process.readAllStandardError()).decode(errors='replace')
        try:
            if code or status != QProcess.NormalExit:
                raise ValueError(errors[-2500:] or f'退出码 {code}')
            self.show_result(json.loads(raw))
            with (self.output / 'result.json').open('xb') as stream:
                stream.write(raw)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
            self.refresh()
            self.preview.appendPlainText('未通过 · ' + str(e))

    def reject(self):
        if self.process.state() == QProcess.NotRunning:
            super().reject()
