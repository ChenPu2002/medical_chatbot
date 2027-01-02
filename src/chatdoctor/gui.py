"""PyQt5 + QWebEngineView desktop workspace natively powered by ``pi --mode rpc``.

Features:
- Left consultation history sidebar backed by persisted ``.chatdoctor/sessions/*.jsonl``
  trees grouped into ``Today`` and ``Earlier``
- Live streaming Markdown output with real-time collapsible Agent Tool Call timelines
  (``predict_disease``, ``lookup_medicine``, ``search_medical_kb``, ``generate_visit_brief``)
- Inline Pre-Visit Clinical Brief cards with one-click standalone HTML report export
- Branching consultations via ``Fork`` (``pi`` session clone)
- Slash-skill composer bar (``/triage``, ``/meds``, ``/brief``) + instant ``Stop`` (``abort``)
- Multi-provider Settings dialog (DeepSeek / OpenAI / Custom + ``PI_BIN``) with runtime hot-restart
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from PyQt5.QtCore import QEvent, QObject, Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtWebChannel import QWebChannel
from PyQt5.QtWebEngineWidgets import QWebEngineView
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from chatdoctor.gui_template import WORKSPACE_HTML, build_js_call
from chatdoctor.llm import PROVIDER_PRESETS, LLMClient, save_env_settings
from chatdoctor.pi_runtime import PiRpcClient, PiRpcEvent, PiRuntimeConfig, PiRuntimeError
from chatdoctor.pi_sessions import (
    PiSessionSummary,
    derive_session_title,
    extract_transcript,
    list_sessions,
)


class _PiEventBridge(QObject):
    """Thread-safe Qt signal relay from ``PiRpcClient`` stdout reader to UI thread."""

    event_received = pyqtSignal(object)


class _WebBridge(QObject):
    """JS -> Python QWebChannel actions triggered from the QWebEngineView canvas."""

    quick_prompt_requested = pyqtSignal(str)
    export_html_requested = pyqtSignal()

    @pyqtSlot(str)
    def sendQuickPrompt(self, prompt: str) -> None:  # noqa: N802 (Qt JS slot naming)
        self.quick_prompt_requested.emit(prompt)

    @pyqtSlot()
    def requestExportHtml(self) -> None:  # noqa: N802 (Qt JS slot naming)
        self.export_html_requested.emit()


class _CommandWorker(QThread):
    """Run one blocking ``PiRpcClient`` RPC call off the Qt main thread."""

    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn: Callable[[], Any], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            result = self._fn()
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.succeeded.emit(result)


class _ComposerInput(QTextEdit):
    """Multiline prompt box: Enter sends, Shift+Enter inserts a newline."""

    submit_requested = pyqtSignal()

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802
        if (
            event.type() == QEvent.KeyPress
            and event.key() in (Qt.Key_Return, Qt.Key_Enter)
            and not (event.modifiers() & Qt.ShiftModifier)
        ):
            self.submit_requested.emit()
            return
        super().keyPressEvent(event)


class ProviderSettingsDialog(QDialog):
    """Configure LLM provider credentials (DeepSeek / OpenAI / Custom) and ``pi`` path."""

    def __init__(
        self,
        llm_client: LLMClient,
        pi_binary: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("ChatDoctor × pi Settings")
        self.setMinimumWidth(470)
        self._llm_client = llm_client

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        intro = QLabel(
            "Configure the LLM provider used by the sandboxed pi RPC runtime. "
            "Settings are stored locally in your git-ignored .env file."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #486065; font-size: 13px;")
        layout.addWidget(intro)

        form = QFormLayout()
        form.setSpacing(10)

        self.provider_combo = QComboBox()
        for pid, preset in PROVIDER_PRESETS.items():
            self.provider_combo.addItem(preset.label, pid)
        current_idx = self.provider_combo.findData(llm_client.provider_id)
        if current_idx >= 0:
            self.provider_combo.setCurrentIndex(current_idx)

        self.api_key_edit = QLineEdit(llm_client.api_key)
        self.api_key_edit.setEchoMode(QLineEdit.Password)
        self.api_key_edit.setPlaceholderText("sk-...")

        self.base_url_edit = QLineEdit(llm_client.base_url)
        self.base_url_edit.setPlaceholderText("https://api.deepseek.com")

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)

        self.pi_bin_edit = QLineEdit(pi_binary)
        self.pi_bin_edit.setPlaceholderText("Auto-detect from PATH or ~/.local/bin/pi")

        form.addRow("Provider", self.provider_combo)
        form.addRow("API Key", self.api_key_edit)
        form.addRow("Base URL", self.base_url_edit)
        form.addRow("Model", self.model_combo)
        form.addRow("pi Binary", self.pi_bin_edit)
        layout.addLayout(form)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Save & Restart Runtime")
        save_btn.setDefault(True)
        save_btn.setStyleSheet(
            "QPushButton { background: #0E7C7B; color: #fff; border: none; "
            "border-radius: 7px; padding: 7px 14px; font-weight: 600; }"
            "QPushButton:hover { background: #0B6564; }"
        )
        save_btn.clicked.connect(self.accept)
        buttons.addWidget(cancel_btn)
        buttons.addWidget(save_btn)
        layout.addLayout(buttons)

        self._populate_models_for_provider(llm_client.provider_id, llm_client.model)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)

    def _populate_models_for_provider(self, provider_id: str, selected_model: str = "") -> None:
        preset = PROVIDER_PRESETS.get(provider_id, PROVIDER_PRESETS["deepseek"])
        self.model_combo.clear()
        for model in preset.suggested_models:
            self.model_combo.addItem(model)
        target = selected_model or preset.default_model
        self.model_combo.setCurrentText(target)

    def _on_provider_changed(self) -> None:
        pid = str(self.provider_combo.currentData() or "deepseek")
        preset = PROVIDER_PRESETS[pid]
        self.base_url_edit.setText(preset.default_base_url)
        self._populate_models_for_provider(pid, preset.default_model)

    def values(self) -> dict[str, str]:
        return {
            "provider": str(self.provider_combo.currentData() or "deepseek"),
            "api_key": self.api_key_edit.text().strip(),
            "base_url": self.base_url_edit.text().strip(),
            "model": self.model_combo.currentText().strip(),
            "pi_binary": self.pi_bin_edit.text().strip(),
        }


APP_STYLESHEET = """
QMainWindow {
    background: #F6F8F7;
}
QFrame#Sidebar {
    background: #0F1B1D;
    border-right: 1px solid #1C3135;
}
QLabel#BrandLogo {
    background: #0E7C7B;
    color: #FFFFFF;
    border-radius: 9px;
    font-size: 18px;
    font-weight: 700;
}
QLabel#BrandTitle {
    color: #F2F7F6;
    font-size: 15px;
    font-weight: 700;
}
QLabel#BrandBadge {
    background: #173437;
    color: #62D4CE;
    border: 1px solid #224B50;
    border-radius: 9px;
    padding: 1px 7px;
    font-size: 11px;
    font-weight: 600;
}
QLabel#BrandSub {
    color: #7D989D;
    font-size: 11.5px;
}
QPushButton#NewSessionBtn {
    background: #0E7C7B;
    color: #FFFFFF;
    border: none;
    border-radius: 9px;
    font-size: 13px;
    font-weight: 600;
    padding: 0 12px;
    text-align: left;
}
QPushButton#NewSessionBtn:hover {
    background: #119493;
}
QLabel#SectionHeader {
    color: #6D888D;
    font-size: 11px;
    font-weight: 600;
    padding: 6px 6px 2px;
}
QPushButton#SessionRow {
    background: transparent;
    color: #C7D8DB;
    border: none;
    border-left: 3px solid transparent;
    border-radius: 7px;
    padding: 7px 10px;
    text-align: left;
    font-size: 12.5px;
}
QPushButton#SessionRow:hover {
    background: #172A2E;
    color: #FFFFFF;
}
QPushButton#SessionRow[active="true"] {
    background: #1A3136;
    color: #FFFFFF;
    border-left: 3px solid #2AC4BE;
    font-weight: 600;
}
QFrame#RuntimeCard {
    background: #152528;
    border: 1px solid #21373C;
    border-radius: 10px;
}
QLabel#RuntimeTitle {
    color: #E7F2F1;
    font-size: 12px;
    font-weight: 600;
}
QLabel#RuntimeMeta {
    color: #88A5AA;
    font-size: 11px;
}
QFrame#TopBar {
    background: #FFFFFF;
    border-bottom: 1px solid #DCE6E4;
}
QLabel#SessionTitle {
    color: #132226;
    font-size: 15px;
    font-weight: 650;
}
QLabel#ModelPill {
    background: #E6F4F3;
    color: #0B6564;
    border: 1px solid #B8DFDC;
    border-radius: 12px;
    padding: 0 10px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#TopActionBtn {
    background: #FFFFFF;
    color: #2B454B;
    border: 1px solid #D0DFDC;
    border-radius: 8px;
    padding: 0 12px;
    font-size: 12.5px;
    font-weight: 600;
}
QPushButton#TopActionBtn:hover {
    background: #F0F6F5;
    border-color: #0E7C7B;
    color: #0E7C7B;
}
QFrame#ComposerFrame {
    background: #FFFFFF;
    border-top: 1px solid #DCE6E4;
}
QPushButton#SkillChip {
    background: #EFF6F5;
    color: #0E7C7B;
    border: 1px solid #CBE3E0;
    border-radius: 12px;
    padding: 0 11px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#SkillChip:hover {
    background: #DFF1EF;
    border-color: #0E7C7B;
}
QTextEdit#PromptInput {
    background: #F8FAFA;
    color: #132226;
    border: 1px solid #CFDEDC;
    border-radius: 10px;
    padding: 8px 12px;
    font-size: 14px;
}
QTextEdit#PromptInput:focus {
    border: 1.5px solid #0E7C7B;
    background: #FFFFFF;
}
QPushButton#SendBtn {
    background: #0E7C7B;
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    font-size: 13.5px;
    font-weight: 600;
    padding: 0 18px;
}
QPushButton#SendBtn:hover {
    background: #0B6564;
}
QPushButton#SendBtn[streaming="true"] {
    background: #C93B3B;
}
QPushButton#SendBtn[streaming="true"]:hover {
    background: #A92D2D;
}
"""


class ChatWindow(QMainWindow):
    """ChatDoctor × ``pi`` main desktop consultation workspace."""

    def __init__(
        self,
        *,
        llm_client: LLMClient | None = None,
        pi_client: PiRpcClient | None = None,
        auto_start: bool = True,
    ) -> None:
        super().__init__()
        self.setWindowTitle("ChatDoctor × pi — Health Workspace")
        self.resize(1240, 820)
        self.setMinimumSize(940, 640)
        self.setStyleSheet(APP_STYLESHEET)

        self.llm_client = llm_client or LLMClient()
        self._runtime_config = (
            pi_client.config
            if pi_client is not None
            else PiRuntimeConfig.from_llm_client(self.llm_client)
        )
        self.pi_client = pi_client or PiRpcClient(self._runtime_config)

        self._page_ready = False
        self._pending_js: list[str] = []
        self._workers: list[_CommandWorker] = []
        self._streaming = False
        self._turn_started = False
        self._has_text_in_current_turn = False
        self._current_session_path: str = ""
        self._current_session_title: str = "New consultation"
        self._session_named = False
        self._sessions: list[PiSessionSummary] = []

        self._event_bridge = _PiEventBridge(self)
        self._event_bridge.event_received.connect(self._handle_pi_event)
        self.pi_client.add_listener(self._event_bridge.event_received.emit)

        self._build_ui()
        self._refresh_sidebar_sessions()
        self._update_header_badges()

        if auto_start:
            QTimer.singleShot(80, self._start_runtime_async)

    # --- UI construction ---

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        root_layout.addWidget(self._build_sidebar())
        root_layout.addWidget(self._build_main_pane(), 1)

    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(276)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 16, 14, 14)
        layout.setSpacing(12)

        # Brand header
        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        logo = QLabel("+")
        logo.setObjectName("BrandLogo")
        logo.setAlignment(Qt.AlignCenter)
        logo.setFixedSize(34, 34)
        brand_row.addWidget(logo)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        top_line = QHBoxLayout()
        top_line.setSpacing(6)
        brand_title = QLabel("ChatDoctor")
        brand_title.setObjectName("BrandTitle")
        brand_badge = QLabel("× pi")
        brand_badge.setObjectName("BrandBadge")
        brand_badge.setFixedHeight(20)
        top_line.addWidget(brand_title)
        top_line.addWidget(brand_badge)
        top_line.addStretch(1)
        brand_sub = QLabel("Clinical Agent Workspace")
        brand_sub.setObjectName("BrandSub")
        title_col.addLayout(top_line)
        title_col.addWidget(brand_sub)
        brand_row.addLayout(title_col, 1)
        layout.addLayout(brand_row)

        # New consultation CTA
        self.new_session_btn = QPushButton("+  New consultation")
        self.new_session_btn.setObjectName("NewSessionBtn")
        self.new_session_btn.setFixedHeight(38)
        self.new_session_btn.setCursor(Qt.PointingHandCursor)
        self.new_session_btn.clicked.connect(self.start_new_consultation)
        layout.addWidget(self.new_session_btn)

        # Scrollable sessions list
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("background: transparent;")
        self._sessions_container = QWidget()
        self._sessions_container.setStyleSheet("background: transparent;")
        self._sessions_layout = QVBoxLayout(self._sessions_container)
        self._sessions_layout.setContentsMargins(0, 0, 0, 0)
        self._sessions_layout.setSpacing(3)
        self._sessions_layout.addStretch(1)
        scroll.setWidget(self._sessions_container)
        layout.addWidget(scroll, 1)

        # Runtime status card
        runtime_card = QFrame()
        runtime_card.setObjectName("RuntimeCard")
        rc_layout = QVBoxLayout(runtime_card)
        rc_layout.setContentsMargins(11, 10, 11, 10)
        rc_layout.setSpacing(4)

        status_row = QHBoxLayout()
        status_row.setSpacing(7)
        self.runtime_dot = QLabel("●")
        self.runtime_dot.setStyleSheet("color: #EAB308; font-size: 11px;")
        self.runtime_title = QLabel("pi RPC Runtime")
        self.runtime_title.setObjectName("RuntimeTitle")
        status_row.addWidget(self.runtime_dot)
        status_row.addWidget(self.runtime_title)
        status_row.addStretch(1)
        rc_layout.addLayout(status_row)

        self.runtime_meta = QLabel("Starting sandboxed engine…")
        self.runtime_meta.setObjectName("RuntimeMeta")
        self.runtime_meta.setWordWrap(True)
        rc_layout.addWidget(self.runtime_meta)

        self.runtime_tools_label = QLabel("4 medical tools · no shell/fs")
        self.runtime_tools_label.setObjectName("RuntimeMeta")
        rc_layout.addWidget(self.runtime_tools_label)
        layout.addWidget(runtime_card)

        return sidebar

    def _build_main_pane(self) -> QWidget:
        pane = QWidget()
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Top toolbar (strict fixed heights + vertical centering)
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(58)
        tb_layout = QHBoxLayout(top_bar)
        tb_layout.setContentsMargins(20, 0, 20, 0)
        tb_layout.setSpacing(10)

        self.session_title_label = QLabel("New consultation")
        self.session_title_label.setObjectName("SessionTitle")
        self.session_title_label.setFixedHeight(26)
        self.session_title_label.setMaximumWidth(420)

        self.model_pill = QLabel("DeepSeek · deepseek-chat")
        self.model_pill.setObjectName("ModelPill")
        self.model_pill.setFixedHeight(24)

        tb_layout.addWidget(self.session_title_label, 0, Qt.AlignVCenter)
        tb_layout.addWidget(self.model_pill, 0, Qt.AlignVCenter)
        tb_layout.addStretch(1)

        self.fork_btn = QPushButton("Fork")
        self.fork_btn.setObjectName("TopActionBtn")
        self.fork_btn.setFixedHeight(32)
        self.fork_btn.setCursor(Qt.PointingHandCursor)
        self.fork_btn.setToolTip("Clone this consultation into a new branch to compare alternatives")
        self.fork_btn.clicked.connect(self.fork_current_session)

        self.export_btn = QPushButton("Export HTML")
        self.export_btn.setObjectName("TopActionBtn")
        self.export_btn.setFixedHeight(32)
        self.export_btn.setCursor(Qt.PointingHandCursor)
        self.export_btn.setToolTip("Export a standalone HTML report with full tool trace")
        self.export_btn.clicked.connect(self.export_session_html)

        self.settings_btn = QPushButton("Settings")
        self.settings_btn.setObjectName("TopActionBtn")
        self.settings_btn.setFixedHeight(32)
        self.settings_btn.setCursor(Qt.PointingHandCursor)
        self.settings_btn.clicked.connect(self.open_settings_dialog)

        tb_layout.addWidget(self.fork_btn, 0, Qt.AlignVCenter)
        tb_layout.addWidget(self.export_btn, 0, Qt.AlignVCenter)
        tb_layout.addWidget(self.settings_btn, 0, Qt.AlignVCenter)
        layout.addWidget(top_bar)

        # QWebEngineView streaming canvas
        self.web_view = QWebEngineView()
        self.web_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._web_channel = QWebChannel(self.web_view.page())
        self._web_bridge = _WebBridge(self)
        self._web_bridge.quick_prompt_requested.connect(self._on_quick_prompt)
        self._web_bridge.export_html_requested.connect(self.export_session_html)
        self._web_channel.registerObject("pyBridge", self._web_bridge)
        self.web_view.page().setWebChannel(self._web_channel)
        self.web_view.loadFinished.connect(self._on_page_loaded)
        self.web_view.setHtml(WORKSPACE_HTML)
        layout.addWidget(self.web_view, 1)

        # Bottom composer + slash skill bar
        composer = QFrame()
        composer.setObjectName("ComposerFrame")
        comp_layout = QVBoxLayout(composer)
        comp_layout.setContentsMargins(20, 10, 20, 14)
        comp_layout.setSpacing(8)

        skill_row = QHBoxLayout()
        skill_row.setSpacing(8)
        for cmd, tip in (
            ("/triage", "Run structured symptom triage with local ML + KB"),
            ("/meds", "Look up medicine indications & safety checks"),
            ("/brief", "Generate a doctor-ready Pre-Visit Clinical Brief"),
        ):
            chip = QPushButton(cmd)
            chip.setObjectName("SkillChip")
            chip.setFixedHeight(25)
            chip.setCursor(Qt.PointingHandCursor)
            chip.setToolTip(tip)
            chip.clicked.connect(lambda _checked=False, c=cmd: self._apply_skill_chip(c))
            skill_row.addWidget(chip)

        hint = QLabel("Enter to send · Shift+Enter for newline · Educational reference only")
        hint.setStyleSheet("color: #70878C; font-size: 11.5px;")
        skill_row.addStretch(1)
        skill_row.addWidget(hint)
        comp_layout.addLayout(skill_row)

        input_row = QHBoxLayout()
        input_row.setSpacing(10)
        self.prompt_input = _ComposerInput()
        self.prompt_input.setObjectName("PromptInput")
        self.prompt_input.setPlaceholderText(
            "Describe symptoms, ask about a medication, or type /triage, /meds, /brief…"
        )
        self.prompt_input.setFixedHeight(58)
        self.prompt_input.submit_requested.connect(self._on_send_or_stop)

        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("SendBtn")
        self.send_btn.setFixedSize(96, 58)
        self.send_btn.setCursor(Qt.PointingHandCursor)
        self.send_btn.clicked.connect(self._on_send_or_stop)

        input_row.addWidget(self.prompt_input, 1)
        input_row.addWidget(self.send_btn)
        comp_layout.addLayout(input_row)

        layout.addWidget(composer)
        return pane

    # --- JS bridge helpers ---

    def _run_js(self, script: str) -> None:
        if not self._page_ready:
            self._pending_js.append(script)
            return
        self.web_view.page().runJavaScript(script)

    def _on_page_loaded(self, ok: bool) -> None:
        if not ok:
            return
        self._page_ready = True
        queued, self._pending_js = self._pending_js, []
        for script in queued:
            self.web_view.page().runJavaScript(script)

    # --- Background worker helper ---

    def _spawn_worker(
        self,
        fn: Callable[[], Any],
        *,
        on_success: Callable[[Any], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> _CommandWorker:
        worker = _CommandWorker(fn, self)
        self._workers.append(worker)

        def _cleanup() -> None:
            if worker in self._workers:
                self._workers.remove(worker)
            worker.deleteLater()

        if on_success is not None:
            worker.succeeded.connect(on_success)
        if on_error is not None:
            worker.failed.connect(on_error)
        worker.finished.connect(_cleanup)
        worker.start()
        return worker

    # --- Runtime lifecycle ---

    def _start_runtime_async(self) -> None:
        def _boot() -> dict[str, Any]:
            self.pi_client.start()
            return self.pi_client.get_state()

        self._spawn_worker(
            _boot,
            on_success=self._on_runtime_ready,
            on_error=self._on_runtime_start_error,
        )

    def _on_runtime_ready(self, state: dict[str, Any]) -> None:
        self._current_session_path = str(state.get("sessionFile") or "")
        name = str(state.get("sessionName") or "").strip()
        if name:
            self._current_session_title = name
            self._session_named = True
        self._update_header_badges(connected=True)
        self._refresh_sidebar_sessions()

    def _on_runtime_start_error(self, message: str) -> None:
        self._update_header_badges(connected=False, error_text=message)
        self._run_js(build_js_call("addSystemNotice", message, "error"))

    def _update_header_badges(
        self, *, connected: bool | None = None, error_text: str = ""
    ) -> None:
        is_up = self.pi_client.is_running if connected is None else connected
        cfg = self.pi_client.config
        provider_label = PROVIDER_PRESETS.get(cfg.provider, PROVIDER_PRESETS["deepseek"]).label
        self.model_pill.setText(f"{provider_label} · {cfg.model}")
        self.session_title_label.setText(self._current_session_title)

        if is_up:
            ver = f"v{self.pi_client.version}" if self.pi_client.version else "ready"
            self.runtime_dot.setStyleSheet("color: #22C55E; font-size: 11px;")
            self.runtime_title.setText(f"pi RPC Runtime · {ver}")
            self.runtime_meta.setText(f"{cfg.pi_provider_id} / {cfg.model}")
        elif error_text:
            self.runtime_dot.setStyleSheet("color: #EF4444; font-size: 11px;")
            self.runtime_title.setText("pi RPC Offline")
            self.runtime_meta.setText("Open Settings to verify pi path & API key")
        else:
            self.runtime_dot.setStyleSheet("color: #EAB308; font-size: 11px;")
            self.runtime_title.setText("pi RPC Runtime")
            self.runtime_meta.setText("Connecting…")

    def _set_streaming(self, active: bool) -> None:
        self._streaming = active
        self.send_btn.setProperty("streaming", "true" if active else "false")
        self.send_btn.setText("Stop" if active else "Send")
        self.send_btn.style().unpolish(self.send_btn)
        self.send_btn.style().polish(self.send_btn)

    # --- Sidebar session list ---

    def _refresh_sidebar_sessions(self) -> None:
        self._sessions = list_sessions(self.pi_client.config.session_dir)

        while self._sessions_layout.count():
            item = self._sessions_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        if not self._sessions:
            empty_lbl = QLabel("No saved consultations yet.\nStart a chat to save automatically.")
            empty_lbl.setStyleSheet("color: #637E83; font-size: 12px; padding: 8px 6px;")
            empty_lbl.setWordWrap(True)
            self._sessions_layout.addWidget(empty_lbl)
            self._sessions_layout.addStretch(1)
            return

        current_bucket = ""
        for sess in self._sessions:
            if sess.bucket != current_bucket:
                current_bucket = sess.bucket
                hdr = QLabel(current_bucket)
                hdr.setObjectName("SectionHeader")
                self._sessions_layout.addWidget(hdr)

            short_title = sess.title if len(sess.title) <= 27 else sess.title[:26].rstrip() + "…"
            # Escape '&' so Qt QPushButton does not interpret it as an Alt+mnemonic underline.
            safe_title = short_title.replace("&", "&&")
            btn = QPushButton(f"{safe_title}\n{sess.updated_label} · {sess.message_count} msgs")
            btn.setObjectName("SessionRow")
            btn.setToolTip(sess.title)
            btn.setCursor(Qt.PointingHandCursor)
            is_active = bool(self._current_session_path and sess.path == self._current_session_path)
            btn.setProperty("active", "true" if is_active else "false")
            btn.clicked.connect(lambda _c=False, s=sess: self.load_session(s))
            self._sessions_layout.addWidget(btn)

        self._sessions_layout.addStretch(1)

    # --- User actions ---

    def _apply_skill_chip(self, cmd: str) -> None:
        if cmd == "/brief" and self._session_named and not self._streaming:
            self.send_prompt("/brief")
            return
        existing = self.prompt_input.toPlainText().strip()
        if not existing.startswith(cmd):
            self.prompt_input.setPlainText(f"{cmd} {existing}".strip() + " ")
        self.prompt_input.setFocus()

    def _on_quick_prompt(self, prompt: str) -> None:
        if not self._streaming:
            self.send_prompt(prompt)

    def _on_send_or_stop(self) -> None:
        if self._streaming:
            self._spawn_worker(
                self.pi_client.abort,
                on_error=lambda err: self._run_js(build_js_call("addSystemNotice", err, "error")),
            )
            return
        text = self.prompt_input.toPlainText().strip()
        if not text:
            return
        self.prompt_input.clear()
        self.send_prompt(text)

    def send_prompt(self, text: str) -> None:
        """Send a user message to the live ``pi`` RPC session."""
        cleaned = text.strip()
        if not cleaned:
            return

        if not self.pi_client.config.api_key:
            self._run_js(
                build_js_call(
                    "addSystemNotice",
                    "API key is not configured yet. Click Settings in the top bar to add your "
                    "DeepSeek, OpenAI, or custom endpoint key.",
                    "error",
                )
            )
            return

        now_label = datetime.now().strftime("%H:%M")
        self._run_js(build_js_call("addUserMessage", cleaned, now_label))
        self._run_js(build_js_call("beginAssistantTurn", now_label))
        self._set_streaming(True)
        self._turn_started = True
        self._has_text_in_current_turn = False

        should_name = not self._session_named
        auto_title = derive_session_title(cleaned) if should_name else ""
        if should_name:
            self._current_session_title = auto_title
            self._session_named = True
            self.session_title_label.setText(auto_title)

        def _submit() -> dict[str, Any]:
            if should_name and auto_title:
                try:
                    self.pi_client.set_session_name(auto_title)
                except PiRuntimeError:
                    pass
            return self.pi_client.prompt(cleaned)

        def _on_err(msg: str) -> None:
            self._set_streaming(False)
            self._run_js(build_js_call("finishAssistantTurn"))
            self._run_js(build_js_call("addSystemNotice", msg, "error"))

        self._spawn_worker(_submit, on_error=_on_err)

    def start_new_consultation(self) -> None:
        """Start a clean ``pi`` session and reset the conversation canvas."""
        if self._streaming:
            return

        def _create() -> dict[str, Any]:
            self.pi_client.new_session()
            return self.pi_client.get_state()

        def _done(state: dict[str, Any]) -> None:
            self._current_session_path = str(state.get("sessionFile") or "")
            self._current_session_title = "New consultation"
            self._session_named = False
            self.session_title_label.setText(self._current_session_title)
            self._run_js(build_js_call("clearChat"))
            self._refresh_sidebar_sessions()

        self._spawn_worker(
            _create,
            on_success=_done,
            on_error=lambda err: self._run_js(build_js_call("addSystemNotice", err, "error")),
        )

    def load_session(self, summary: PiSessionSummary) -> None:
        """Switch ``pi`` to a persisted consultation file and replay its transcript."""
        if self._streaming:
            return

        def _switch() -> tuple[dict[str, Any], list[dict[str, Any]]]:
            self.pi_client.switch_session(summary.path)
            return self.pi_client.get_state(), self.pi_client.get_messages()

        def _done(payload: tuple[dict[str, Any], list[dict[str, Any]]]) -> None:
            state, raw_messages = payload
            self._current_session_path = str(state.get("sessionFile") or summary.path)
            self._current_session_title = str(state.get("sessionName") or summary.title)
            self._session_named = True
            self.session_title_label.setText(self._current_session_title)
            items = [asdict(item) for item in extract_transcript(raw_messages)]
            self._run_js(build_js_call("renderTranscript", items))
            self._refresh_sidebar_sessions()

        self._spawn_worker(
            _switch,
            on_success=_done,
            on_error=lambda err: self._run_js(build_js_call("addSystemNotice", err, "error")),
        )

    def fork_current_session(self) -> None:
        """Clone the active consultation branch into a new persisted session."""
        if self._streaming:
            return

        def _clone() -> dict[str, Any]:
            self.pi_client.clone_session()
            fork_name = f"{self._current_session_title} (Fork)"
            try:
                self.pi_client.set_session_name(fork_name)
            except PiRuntimeError:
                pass
            return self.pi_client.get_state()

        def _done(state: dict[str, Any]) -> None:
            self._current_session_path = str(state.get("sessionFile") or "")
            self._current_session_title = str(
                state.get("sessionName") or f"{self._current_session_title} (Fork)"
            )
            self._session_named = True
            self.session_title_label.setText(self._current_session_title)
            self._refresh_sidebar_sessions()
            self._run_js(
                build_js_call(
                    "addSystemNotice",
                    "Created a forked consultation branch. You can now explore an alternative "
                    "symptom or treatment path without overwriting the original session.",
                    "info",
                )
            )

        self._spawn_worker(
            _clone,
            on_success=_done,
            on_error=lambda err: self._run_js(build_js_call("addSystemNotice", err, "error")),
        )

    def export_session_html(self) -> None:
        """Export the active ``pi`` consultation (with full tool audit trail) to HTML."""
        default_name = f"chatdoctor-visit-{datetime.now().strftime('%Y%m%d-%H%M')}.html"
        target_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Consultation Report (HTML)",
            str(Path.home() / default_name),
            "HTML Report (*.html)",
        )
        if not target_path:
            return

        self._spawn_worker(
            lambda: self.pi_client.export_html(target_path),
            on_success=lambda exported: self._run_js(
                build_js_call(
                    "addSystemNotice",
                    f"Exported standalone HTML consultation report to: {exported}",
                    "info",
                )
            ),
            on_error=lambda err: self._run_js(build_js_call("addSystemNotice", err, "error")),
        )

    def open_settings_dialog(self) -> None:
        """Open provider & ``pi`` settings and hot-restart the runtime on save."""
        dlg = ProviderSettingsDialog(
            self.llm_client, pi_binary=self.pi_client.config.pi_binary, parent=self
        )
        if dlg.exec_() != QDialog.Accepted:
            return

        vals = dlg.values()
        provider = vals["provider"]
        preset = PROVIDER_PRESETS[provider]
        self.llm_client.configure(
            provider=provider,
            api_key=vals["api_key"],
            base_url=vals["base_url"],
            model=vals["model"],
        )

        env_updates = {
            "LLM_PROVIDER": provider,
            preset.key_env: vals["api_key"],
            preset.base_url_env: vals["base_url"],
            preset.model_env: vals["model"],
        }
        if vals["pi_binary"]:
            env_updates["PI_BIN"] = vals["pi_binary"]
        save_env_settings(env_updates)

        new_config = PiRuntimeConfig.from_llm_client(
            self.llm_client,
            pi_binary=vals["pi_binary"],
            session_dir=self.pi_client.config.session_dir,
            no_session=self.pi_client.config.no_session,
        )

        def _restart() -> dict[str, Any]:
            self.pi_client.restart(new_config)
            return self.pi_client.get_state()

        self._update_header_badges(connected=False)
        self._spawn_worker(
            _restart,
            on_success=lambda st: (
                self._on_runtime_ready(st),
                self._run_js(
                    build_js_call(
                        "addSystemNotice",
                        f"Switched pi runtime to {preset.label} ({new_config.model}).",
                        "info",
                    )
                ),
            ),
            on_error=self._on_runtime_start_error,
        )

    # --- Streaming event handler (Qt main thread) ---

    def _handle_pi_event(self, event: PiRpcEvent) -> None:
        kind = event.kind
        data = event.data

        if kind == "turn_start":
            # Ensure text emitted in a subsequent model turn (after tool calls) is cleanly separated.
            if self._has_text_in_current_turn:
                self._turn_started = True
        elif kind == "text_delta":
            delta = str(data.get("delta", ""))
            if delta:
                separate = self._turn_started and self._has_text_in_current_turn
                self._turn_started = False
                self._has_text_in_current_turn = True
                self._run_js(build_js_call("appendTextDelta", delta, separate))
        elif kind == "thinking_delta":
            delta = str(data.get("delta", ""))
            if delta:
                self._run_js(build_js_call("appendThinkingDelta", delta))
        elif kind == "tool_start":
            self._run_js(
                build_js_call(
                    "upsertToolCall",
                    {
                        "tool_call_id": data.get("tool_call_id", ""),
                        "tool_name": data.get("tool_name", ""),
                        "status": "running",
                        "args": data.get("args", {}),
                        "details": {},
                        "is_error": False,
                    },
                )
            )
        elif kind == "tool_end":
            self._run_js(
                build_js_call(
                    "upsertToolCall",
                    {
                        "tool_call_id": data.get("tool_call_id", ""),
                        "tool_name": data.get("tool_name", ""),
                        "status": "error" if data.get("is_error") else "done",
                        "args": {},
                        "details": data.get("details", {}),
                        "duration_ms": data.get("duration_ms"),
                        "is_error": bool(data.get("is_error", False)),
                    },
                )
            )
        elif kind == "session_info_changed":
            new_name = str(data.get("name", "")).strip()
            if new_name:
                self._current_session_title = new_name
                self.session_title_label.setText(new_name)
                self._refresh_sidebar_sessions()
        elif kind == "error":
            self._run_js(
                build_js_call("addSystemNotice", str(data.get("message", "Runtime error")), "error")
            )
        elif kind == "agent_settled":
            self._set_streaming(False)
            self._turn_started = False
            self._has_text_in_current_turn = False
            self._run_js(build_js_call("finishAssistantTurn"))
            self._refresh_sidebar_sessions()
        elif kind == "process_exit":
            self._set_streaming(False)
            self._update_header_badges(connected=False, error_text="Process exited")
            self._run_js(
                build_js_call(
                    "addSystemNotice",
                    "The pi runtime process exited unexpectedly. Open Settings or restart the app.",
                    "error",
                )
            )

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        self.pi_client.remove_listener(self._event_bridge.event_received.emit)
        self.pi_client.stop()
        super().closeEvent(event)


def launch_app() -> int:
    """Create the ``QApplication`` and show the ChatDoctor × ``pi`` workspace."""
    app = QApplication(sys.argv)
    app.setApplicationName("ChatDoctor")
    window = ChatWindow()
    window.show()
    return int(app.exec_())
