"""Shared application context and Qt signal bus."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ..core.catalog import Catalog
from ..core.databases import DatabaseManager
from ..core.discovery import DiscoveryService
from ..core.governance import ComputeService, ResourceProbe
from ..core.production_adapter import ProductionAdapter
from ..core.production_consumer import ProductionConsumer
from ..core.project_service import ProjectService


class AppContext(QObject):
    #: emitted for the status bar / task log
    statusMessage = Signal(str)
    #: catalog rows changed (import, run submission, model save…)
    catalogChanged = Signal()
    #: a run was activated in the explorer / results table
    runActivated = Signal(str)
    #: a field set was activated (3D / analysis)
    fieldActivated = Signal(str)
    #: active project changed
    projectChanged = Signal(str)
    #: request opening a workspace tab: (page key, payload)
    openWorkspace = Signal(str, dict)

    def __init__(self, catalog: Catalog):
        super().__init__()
        self.catalog = catalog
        self.project_service = ProjectService(catalog)
        self.database_manager = DatabaseManager(catalog)
        self.probe = ResourceProbe()
        self.compute = ComputeService(catalog, self.probe)
        self.production = ProductionAdapter(catalog)
        self.production_consumer = ProductionConsumer(catalog)
        self.discovery = DiscoveryService(catalog)
        self.current_project_id: str = ""
        self.current_run_id: str = ""
        self.current_field_set_id: str = ""
        self.last_scan_summary: str = ""

    # ------------------------------------------------------------------ helpers
    def notify(self, message: str) -> None:
        self.statusMessage.emit(message)

    def changed(self) -> None:
        self.catalogChanged.emit()

    def set_project(self, project_id: str) -> None:
        if project_id == self.current_project_id:
            return
        self.current_project_id = project_id
        self.projectChanged.emit(project_id)

    def set_run(self, run_id: str) -> None:
        self.current_run_id = run_id
        self.runActivated.emit(run_id)

    def set_field_set(self, field_set_id: str) -> None:
        self.current_field_set_id = field_set_id
        self.fieldActivated.emit(field_set_id)

    def open_tab(self, key: str, payload: dict | None = None) -> None:
        self.openWorkspace.emit(key, payload or {})

    def project_combo_choices(self) -> list[tuple[str, str]]:
        return [(row["id"], row["title"] or row["name"]) for row in self.catalog.list_projects()]
