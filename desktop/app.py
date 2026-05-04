from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

from .backend_runner import (
    AppSettings,
    ImageLimits,
    JobResult,
    QueueItem,
    batch_count_choices,
    collect_images,
    max_batch_count_for_os,
    run_batch,
    sanitize_settings,
    validate_image_paths,
)

try:
    from PySide6.QtCore import QObject, Qt, QThread, Signal
    from PySide6.QtGui import QAction, QPixmap
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QFileDialog,
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QPlainTextEdit,
        QProgressBar,
        QScrollArea,
        QSizePolicy,
        QSplitter,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QTextEdit,
        QToolBar,
        QToolButton,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:  # pragma: no cover - exercised by users without UI dependency.
    raise SystemExit(
        "PySide6 is not installed. Run: .\\venv\\Scripts\\pip.exe install PySide6"
    ) from exc


class TranslationWorker(QObject):
    file_started = Signal(str, int, int)
    progress = Signal(str, str)
    file_finished = Signal(object)
    finished = Signal()

    def __init__(self, image_paths: list[str], settings: AppSettings) -> None:
        super().__init__()
        self._image_paths = image_paths
        self._settings = settings
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        for index, image_path in enumerate(self._image_paths, start=1):
            self.file_started.emit(image_path, index, len(self._image_paths))

            def report(current_image: str, message: str) -> None:
                self.progress.emit(current_image, message)

            result = run_batch(
                [image_path],
                self._settings,
                progress=report,
                should_cancel=lambda: self._cancel_requested,
            )[0]
            self.file_finished.emit(result)
            if result.status == "Cancelled":
                break
        self.finished.emit()


class MangaSyncWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("MangaSync")
        self.resize(1700, 1000)
        self._items: list[QueueItem] = []
        self._active_thread: QThread | None = None
        self._active_worker: TranslationWorker | None = None
        self._os_batch_limit = max_batch_count_for_os()
        self._stop_requested = False

        self._build_ui()
        self._apply_styles()

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        workspace = QSplitter(Qt.Horizontal)
        workspace.addWidget(self._build_settings_panel())
        workspace.addWidget(self._build_queue_panel())
        workspace.addWidget(self._build_preview_panel())
        workspace.setSizes([360, 820, 520])
        workspace.setChildrenCollapsible(False)

        root_layout.addWidget(workspace, 1)
        root_layout.addWidget(self._build_log_panel(), 0)
        self.setCentralWidget(root)

    def _build_settings_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("settingsPanel")
        panel.setMinimumWidth(340)
        panel.setMaximumWidth(390)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 10, 12, 10)
        layout.setSpacing(7)

        title = QLabel("Input & Settings")
        title.setObjectName("panelTitle")
        layout.addWidget(title)

        self.add_images_button = QPushButton("+   Add Images")
        self.add_images_button.clicked.connect(self._choose_images)
        layout.addWidget(self.add_images_button)

        self.add_folder_button = QPushButton("+   Add Folder")
        self.add_folder_button.clicked.connect(self._choose_folder)
        layout.addWidget(self.add_folder_button)

        layout.addWidget(_field_label("Output Folder"))
        output_row = QHBoxLayout()
        self.output_dir_input = QLineEdit(str(Path.cwd() / "translated"))
        self.output_dir_button = QToolButton()
        self.output_dir_button.setText("...")
        self.output_dir_button.clicked.connect(self._choose_output_dir)
        output_row.addWidget(self.output_dir_input, 1)
        output_row.addWidget(self.output_dir_button)
        layout.addLayout(output_row)

        layout.addWidget(_field_label("Context / Summary"))
        self.context_input = QTextEdit()
        self.context_input.setFixedHeight(82)
        self.context_input.setPlaceholderText("Chapter summary, character notes, terminology, tone.")
        layout.addWidget(self.context_input)

        layout.addWidget(_field_label("Target Language"))
        self.language_input = QComboBox()
        self.language_input.setEditable(True)
        self.language_input.addItems(["English", "Spanish", "French", "German", "Portuguese", "Korean", "Chinese"])
        layout.addWidget(self.language_input)

        layout.addWidget(_field_label("Translator Model"))
        self.model_input = QComboBox()
        self.model_input.setEditable(True)
        self.model_input.addItems(["gemini-3.1-pro-preview", "gemini-3-flash-preview", "custom"])
        layout.addWidget(self.model_input)

        layout.addWidget(_field_label("API Key"))
        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.Password)
        self.api_key_input.setPlaceholderText("Uses GEMINI_API_KEY if empty")
        layout.addWidget(self.api_key_input)
        api_hint = QLabel("Local only - not saved by default")
        api_hint.setObjectName("hintText")
        layout.addWidget(api_hint)

        layout.addWidget(_field_label("Output Font"))
        font_row = QHBoxLayout()
        self.font_input = QLineEdit(str(Path("fonts") / "CCWildWords Roman.ttf"))
        self.font_button = QToolButton()
        self.font_button.setText("...")
        self.font_button.clicked.connect(self._choose_font)
        font_row.addWidget(self.font_input, 1)
        font_row.addWidget(self.font_button)
        layout.addLayout(font_row)

        self.save_cleaned_input = QCheckBox("Save cleaned image")
        self.save_cleaned_input.setChecked(True)
        layout.addWidget(self.save_cleaned_input)

        layout.addWidget(_field_label("Max Batch Count"))
        self.max_batch_input = QComboBox()
        for count in batch_count_choices(self._os_batch_limit):
            self.max_batch_input.addItem(str(count), count)
        self.max_batch_input.setCurrentIndex(self.max_batch_input.count() - 1)
        self.max_batch_input.currentIndexChanged.connect(self._enforce_batch_limit)
        layout.addWidget(self.max_batch_input)
        limit_hint = QLabel(f"OS-safe limit: {self._os_batch_limit} image(s)")
        limit_hint.setObjectName("hintText")
        layout.addWidget(limit_hint)

        self.start_button = QPushButton("▶   Start Batch")
        self.start_button.setObjectName("primaryButton")
        self.start_button.clicked.connect(self._start_batch)
        layout.addWidget(self.start_button)

        self.stop_button = QPushButton("■   Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self._request_stop)
        layout.addWidget(self.stop_button)

        layout.addStretch(1)

        scroll_area = QScrollArea()
        scroll_area.setObjectName("settingsScroll")
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)
        scroll_area.setMinimumWidth(340)
        scroll_area.setMaximumWidth(390)
        scroll_area.setWidget(panel)
        return scroll_area

    def _build_queue_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("queuePanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 8, 10, 0)
        layout.setSpacing(6)

        header = QHBoxLayout()
        self.queue_title = QLabel("Batch Queue (0 files)")
        self.queue_title.setObjectName("panelTitle")
        header.addWidget(self.queue_title)
        header.addStretch(1)

        toolbar = QToolBar()
        toolbar.setIconSize(toolbar.iconSize())
        remove_action = QAction("Remove", self)
        remove_action.triggered.connect(self._remove_selected)
        clear_action = QAction("Clear Completed", self)
        clear_action.triggered.connect(self._clear_completed)
        up_action = QAction("Up", self)
        up_action.triggered.connect(lambda: self._move_selected(-1))
        down_action = QAction("Down", self)
        down_action.triggered.connect(lambda: self._move_selected(1))
        toolbar.addAction(remove_action)
        toolbar.addAction(clear_action)
        toolbar.addAction(up_action)
        toolbar.addAction(down_action)
        header.addWidget(toolbar)
        layout.addLayout(header)

        self.queue_table = QTableWidget(0, 5)
        self.queue_table.setHorizontalHeaderLabels(["#", "File name", "Status", "Progress stage", "Output"])
        self.queue_table.verticalHeader().setVisible(False)
        self.queue_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.queue_table.setSelectionMode(QTableWidget.SingleSelection)
        self.queue_table.itemSelectionChanged.connect(self._update_preview_from_selection)
        self.queue_table.verticalHeader().setDefaultSectionSize(28)
        header_view = self.queue_table.horizontalHeader()
        header_view.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header_view.setSectionResizeMode(1, QHeaderView.Stretch)
        header_view.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header_view.setSectionResizeMode(3, QHeaderView.Stretch)
        header_view.setSectionResizeMode(4, QHeaderView.Stretch)
        layout.addWidget(self.queue_table, 1)
        return panel

    def _build_preview_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("previewPanel")
        panel.setMinimumWidth(430)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        self.preview_tabs = QTabWidget()
        self.original_preview = _image_label("Select a file to preview")
        self.cleaned_preview = _image_label("Cleaned output appears after translation")
        self.translated_preview = _image_label("Translated output appears after translation")
        self.preview_tabs.addTab(self.original_preview, "Original")
        self.preview_tabs.addTab(self.cleaned_preview, "Cleaned")
        self.preview_tabs.addTab(self.translated_preview, "Translated")
        self.preview_tabs.setCurrentIndex(2)
        layout.addWidget(self.preview_tabs, 1)

        meta_grid = QGridLayout()
        meta_grid.setHorizontalSpacing(18)
        self.file_meta = QLabel("-")
        self.dimensions_meta = QLabel("-")
        self.bubbles_meta = QLabel("-")
        self.output_meta = QLabel("-")
        self.file_meta.setWordWrap(True)
        self.dimensions_meta.setWordWrap(True)
        self.bubbles_meta.setWordWrap(True)
        self.output_meta.setWordWrap(True)
        meta_grid.addWidget(QLabel("File name:"), 0, 0)
        meta_grid.addWidget(self.file_meta, 0, 1)
        meta_grid.addWidget(QLabel("Dimensions:"), 1, 0)
        meta_grid.addWidget(self.dimensions_meta, 1, 1)
        meta_grid.addWidget(QLabel("Detected bubbles:"), 2, 0)
        meta_grid.addWidget(self.bubbles_meta, 2, 1)
        meta_grid.addWidget(QLabel("Output path:"), 3, 0)
        meta_grid.addWidget(self.output_meta, 3, 1)
        layout.addLayout(meta_grid)

        bottom = QHBoxLayout()
        self.preview_hint = QLabel("Preview updates when you select a file in the queue.")
        self.preview_hint.setObjectName("hintText")
        bottom.addWidget(self.preview_hint, 1)
        open_output = QPushButton("Open Output Folder")
        open_output.clicked.connect(self._open_output_folder)
        bottom.addWidget(open_output)
        layout.addLayout(bottom)
        return panel

    def _build_log_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("logPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 6, 10, 8)
        layout.setSpacing(4)

        header = QHBoxLayout()
        label = QLabel("Progress Log")
        label.setObjectName("panelTitle")
        header.addWidget(label)
        header.addStretch(1)
        clear_button = QPushButton("Clear")
        clear_button.clicked.connect(lambda: self.log_output.clear())
        header.addWidget(clear_button)
        layout.addLayout(header)

        self.log_output = QPlainTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setFixedHeight(104)
        layout.addWidget(self.log_output)
        return panel

    def _choose_images(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Add manga images",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        self._add_paths(files)

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Add folder")
        if folder:
            self._add_paths([folder])

    def _choose_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose output folder", self.output_dir_input.text())
        if folder:
            self.output_dir_input.setText(folder)

    def _choose_font(self) -> None:
        file_name, _ = QFileDialog.getOpenFileName(self, "Choose output font", "", "Fonts (*.ttf *.otf)")
        if file_name:
            self.font_input.setText(file_name)

    def _add_paths(self, paths: list[str]) -> None:
        existing = {item.image_path.lower() for item in self._items}
        candidates = collect_images(paths)
        available_slots = max(0, self._selected_max_batch_count() - len(self._items))
        validation = validate_image_paths(candidates, limits=ImageLimits(max_batch_count=available_slots))
        for image_path in validation.accepted:
            if image_path.lower() in existing:
                continue
            self._items.append(QueueItem(image_path=image_path))
            existing.add(image_path.lower())
        for image_path, problems in validation.rejected.items():
            self._log("WARN", f"Rejected {Path(image_path).name}: {'; '.join(problems)}")
        self._refresh_queue()
        self._log("INFO", f"Loaded queue: {len(self._items)} file(s)")

    def _selected_max_batch_count(self) -> int:
        value = self.max_batch_input.currentData()
        return int(value) if value is not None else self._os_batch_limit

    def _enforce_batch_limit(self) -> None:
        limit = self._selected_max_batch_count()
        if len(self._items) <= limit:
            return
        removed = self._items[limit:]
        self._items = self._items[:limit]
        self._refresh_queue()
        self._log("WARN", f"Removed {len(removed)} queued file(s) above max batch count {limit}")

    def _refresh_queue(self) -> None:
        self.queue_title.setText(f"Batch Queue ({len(self._items)} files)")
        self.queue_table.setRowCount(len(self._items))
        for row, item in enumerate(self._items):
            values = [
                str(row + 1),
                Path(item.image_path).name,
                item.status,
                item.error or item.stage,
                item.output_path or "-",
            ]
            for column, value in enumerate(values):
                table_item = QTableWidgetItem(value)
                if column == 0:
                    table_item.setTextAlignment(Qt.AlignCenter)
                self.queue_table.setItem(row, column, table_item)
        self._color_queue_rows()

    def _color_queue_rows(self) -> None:
        colors = {
            "Complete": Qt.darkGreen,
            "Failed": Qt.red,
            "Cancelled": Qt.gray,
            "Detecting bubbles": Qt.blue,
            "Translating": Qt.blue,
            "Cleaning": Qt.magenta,
            "Rendering": Qt.darkYellow,
        }
        for row, item in enumerate(self._items):
            color = colors.get(item.status)
            if color is None:
                continue
            for column in range(self.queue_table.columnCount()):
                self.queue_table.item(row, column).setForeground(color)

    def _selected_row(self) -> int | None:
        rows = {index.row() for index in self.queue_table.selectedIndexes()}
        return min(rows) if rows else None

    def _remove_selected(self) -> None:
        row = self._selected_row()
        if row is None:
            return
        del self._items[row]
        self._refresh_queue()

    def _clear_completed(self) -> None:
        self._items = [item for item in self._items if item.status != "Complete"]
        self._refresh_queue()

    def _move_selected(self, offset: int) -> None:
        row = self._selected_row()
        if row is None:
            return
        target = row + offset
        if target < 0 or target >= len(self._items):
            return
        self._items[row], self._items[target] = self._items[target], self._items[row]
        self._refresh_queue()
        self.queue_table.selectRow(target)

    def _start_batch(self) -> None:
        queued = [item.image_path for item in self._items if item.status in {"Queued", "Failed"}]
        if not queued:
            QMessageBox.information(self, "MangaSync", "Add images to the queue first.")
            return
        settings = self._settings()
        self._stop_requested = False
        self._set_processing_state(True)
        self._log("INFO", f"Starting batch: {len(queued)} file(s)")

        self._active_thread = QThread()
        self._active_worker = TranslationWorker(queued, settings)
        self._active_worker.moveToThread(self._active_thread)
        self._active_thread.started.connect(self._active_worker.run)
        self._active_worker.file_started.connect(self._on_file_started)
        self._active_worker.progress.connect(self._on_progress)
        self._active_worker.file_finished.connect(self._on_file_finished)
        self._active_worker.finished.connect(self._on_batch_finished)
        self._active_worker.finished.connect(self._active_thread.quit)
        self._active_worker.finished.connect(self._active_worker.deleteLater)
        self._active_thread.finished.connect(self._on_thread_finished)
        self._active_thread.finished.connect(self._active_thread.deleteLater)
        self._active_thread.start()

    def _settings(self) -> AppSettings:
        return sanitize_settings(AppSettings(
            output_dir=self.output_dir_input.text(),
            context=self.context_input.toPlainText(),
            target_language=self.language_input.currentText(),
            translator_model=self.model_input.currentText(),
            api_key=self.api_key_input.text(),
            font_path=self.font_input.text(),
            save_cleaned=self.save_cleaned_input.isChecked(),
            max_batch_count=self._selected_max_batch_count(),
        ))

    def _on_file_started(self, image_path: str, index: int, total: int) -> None:
        self._update_item(image_path, status="Detecting bubbles", stage="Starting")
        self._log("INFO", f"[{index}/{total}] {Path(image_path).name} - Starting")

    def _on_progress(self, image_path: str, message: str) -> None:
        status = _status_from_progress(message)
        self._update_item(image_path, status=status, stage=message)
        self._log("INFO", f"{Path(image_path).name} - {message}")

    def _on_file_finished(self, result: JobResult) -> None:
        self._update_item(
            result.image_path,
            status=result.status,
            stage=result.stage,
            output_path=result.output_path,
            error=result.error,
        )
        level = "ERROR" if result.status == "Failed" else "INFO"
        message = result.error if result.error else f"Saved: {Path(result.output_path).name}"
        self._log(level, f"{Path(result.image_path).name} - {message}")

    def _on_batch_finished(self) -> None:
        if self._stop_requested:
            self._cancel_remaining_items()
        self._set_processing_state(False)
        self._log("INFO", "Batch complete")

    def _on_thread_finished(self) -> None:
        self._active_thread = None
        self._active_worker = None

    def _set_processing_state(self, is_processing: bool) -> None:
        self.start_button.setEnabled(not is_processing)
        self.stop_button.setEnabled(is_processing)
        for widget in [
            self.add_images_button,
            self.add_folder_button,
            self.output_dir_input,
            self.output_dir_button,
            self.context_input,
            self.language_input,
            self.model_input,
            self.api_key_input,
            self.font_input,
            self.font_button,
            self.save_cleaned_input,
            self.max_batch_input,
            self.queue_table,
        ]:
            widget.setEnabled(not is_processing)

    def _request_stop(self) -> None:
        self._stop_requested = True
        if self._active_worker is not None:
            self._active_worker.request_cancel()
        self.stop_button.setEnabled(False)
        self._log("WARN", "Stop requested; current page will finish, remaining queued pages will be cancelled")

    def _cancel_remaining_items(self) -> None:
        cancellable_statuses = {"Queued", "Failed", "Detecting bubbles", "Translating", "Cleaning", "Rendering"}
        self._items = [
            QueueItem(
                image_path=item.image_path,
                status="Cancelled",
                stage="Cancelled",
                output_path=item.output_path,
                error=item.error,
            )
            if item.status in cancellable_statuses
            else item
            for item in self._items
        ]
        self._refresh_queue()

    def _update_item(
        self,
        image_path: str,
        *,
        status: str,
        stage: str,
        output_path: str = "",
        error: str = "",
    ) -> None:
        for index, item in enumerate(self._items):
            if item.image_path == image_path:
                self._items[index] = QueueItem(
                    image_path=item.image_path,
                    status=status,
                    stage=stage,
                    output_path=output_path or item.output_path,
                    error=error,
                )
                break
        self._refresh_queue()

    def _update_preview_from_selection(self) -> None:
        row = self._selected_row()
        if row is None or row >= len(self._items):
            return
        item = self._items[row]
        path = Path(item.image_path)
        self.file_meta.setText(path.name)
        self.output_meta.setText(item.output_path or "-")
        self.bubbles_meta.setText("-")
        self._set_preview_image(self.original_preview, str(path))
        if item.output_path:
            self._set_preview_image(self.translated_preview, item.output_path)
        self.dimensions_meta.setText(_image_dimensions(str(path)))

    def _set_preview_image(self, label: QLabel, path: str) -> None:
        pixmap = QPixmap(path)
        if pixmap.isNull():
            label.setText("Preview unavailable")
            label.setPixmap(QPixmap())
            return
        label.setText("")
        label.setPixmap(pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _open_output_folder(self) -> None:
        path = Path(self.output_dir_input.text())
        if path.exists():
            os.startfile(path)  # type: ignore[attr-defined]

    def _log(self, level: str, message: str) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.log_output.appendPlainText(f"[{timestamp}]  {level:<5}  {message}")

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #f7f8fa;
                color: #15171a;
                font-family: Segoe UI, Arial, sans-serif;
                font-size: 13px;
            }
            QFrame#settingsPanel, QFrame#queuePanel, QFrame#previewPanel, QFrame#logPanel {
                background: #ffffff;
                border: 1px solid #d7dbe0;
            }
            QLabel#panelTitle {
                font-weight: 700;
                font-size: 14px;
            }
            QLabel#fieldLabel {
                font-weight: 600;
                margin-top: 6px;
            }
            QLabel#hintText {
                color: #777d86;
                font-size: 12px;
            }
            QPushButton, QToolButton, QLineEdit, QComboBox, QTextEdit {
                border: 1px solid #cfd4dc;
                border-radius: 5px;
                background: #ffffff;
                padding: 4px 6px;
            }
            QPushButton:hover, QToolButton:hover, QComboBox:hover, QLineEdit:hover, QTextEdit:hover {
                border-color: #7fa7f4;
                background: #f8fbff;
            }
            QPushButton:pressed, QToolButton:pressed {
                background: #e8f0ff;
                border-color: #1458d4;
                padding-top: 5px;
                padding-bottom: 3px;
            }
            QCheckBox:hover {
                color: #1458d4;
            }
            QPushButton {
                min-height: 27px;
                font-weight: 600;
            }
            QLineEdit, QComboBox {
                min-height: 24px;
            }
            QPushButton#primaryButton {
                background: #1458d4;
                color: #ffffff;
                border-color: #1458d4;
                font-size: 15px;
            }
            QPushButton#primaryButton:hover {
                background: #1f66ea;
                border-color: #1f66ea;
            }
            QPushButton#primaryButton:pressed {
                background: #0f49b4;
                border-color: #0f49b4;
            }
            QPushButton#primaryButton:disabled {
                background: #d9e2f3;
                color: #7c8798;
                border-color: #c8d1df;
            }
            QPushButton:disabled {
                color: #a5abb4;
                background: #f3f4f6;
                border-color: #d8dde5;
            }
            QTableWidget {
                background: #ffffff;
                gridline-color: #e1e4e8;
                selection-background-color: #dcecff;
                border: 1px solid #d7dbe0;
            }
            QTableWidget::item:hover {
                background: #eef5ff;
            }
            QHeaderView::section {
                background: #f7f8fa;
                border: 0;
                border-right: 1px solid #d7dbe0;
                border-bottom: 1px solid #d7dbe0;
                padding: 5px;
                font-weight: 600;
            }
            QTabWidget::pane {
                border: 1px solid #d7dbe0;
                background: #ffffff;
            }
            QTabBar::tab {
                padding: 8px 32px;
                background: #ffffff;
                border-bottom: 2px solid transparent;
            }
            QTabBar::tab:selected {
                border-bottom: 2px solid #1458d4;
                font-weight: 700;
            }
            QPlainTextEdit {
                background: #ffffff;
                border: 1px solid #d7dbe0;
                font-family: Consolas, monospace;
                font-size: 12px;
            }
            QScrollArea#settingsScroll {
                background: #ffffff;
                border: 1px solid #d7dbe0;
            }
            """
        )


def _field_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("fieldLabel")
    return label


def _image_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setAlignment(Qt.AlignCenter)
    label.setMinimumSize(320, 360)
    label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    label.setWordWrap(True)
    label.setStyleSheet("background: #fbfbfc; border: 1px solid #d7dbe0; color: #777d86;")
    return label


def _status_from_progress(message: str) -> str:
    lowered = message.lower()
    if "detect" in lowered:
        return "Detecting bubbles"
    if "translat" in lowered:
        return "Translating"
    if "inpaint" in lowered or "clean" in lowered:
        return "Cleaning"
    if "render" in lowered:
        return "Rendering"
    return "Queued"


def _image_dimensions(path: str) -> str:
    pixmap = QPixmap(path)
    if pixmap.isNull():
        return "-"
    return f"{pixmap.width()} x {pixmap.height()}"


def main() -> int:
    app = QApplication(sys.argv)
    window = MangaSyncWindow()
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
