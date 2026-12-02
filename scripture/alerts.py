from __future__ import annotations

from pathlib import Path

from app_support.work_on_this import WorkOnThis
from shared_ui import alert

CHECKOUT = Path(__file__).resolve().parent.parent
ICON_FILE = CHECKOUT / "icon.ico"
WORK_ON_THIS = WorkOnThis("Scripture", CHECKOUT)


def show_error(title: str, message: str) -> bool:
    return alert.show_error(title, message, icon=ICON_FILE, work_on_this=WORK_ON_THIS)


def show_warning(title: str, message: str) -> bool:
    return alert.show_warning(title, message, icon=ICON_FILE)
