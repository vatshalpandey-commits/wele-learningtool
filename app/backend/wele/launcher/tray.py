"""The tray icon and menu (FIRST_RUN_AND_OPERATIONS "Launcher")::

     ● WeLe
     ├─ Open WeLe
     ├─ Status:  Qdrant ●  Ollama ●  Worker ●  API ●
     ├─ Restart WeLe
     ├─ Stop WeLe
     ├─ ☐ Start with Windows
     └─ Quit

The icon's dot is green when everything runs, amber while starting or stopping, red when something stopped or
failed; hovering it lists each service and why it is not running. Menu entries show the same per service.
"""

from __future__ import annotations

import logging
import threading
import webbrowser
from typing import Any

from wele.launcher.services import LABELS, SERVICES, Stack
from wele.launcher.windows import StartWithWindows

log = logging.getLogger("wele.launcher")

COLOURS = {"running": (34, 160, 80), "starting": (230, 160, 20), "stopped": (200, 50, 50), "failed": (200, 50, 50)}
DOTS = {"running": "●", "starting": "◐", "stopped": "○", "failed": "✕"}
REFRESH_S = 5.0


def icon_image(state: str) -> Any:
    from PIL import Image, ImageDraw

    size = 64
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((2, 2, size - 2, size - 2), radius=14, fill=(24, 32, 48, 255))
    draw.text((14, 12), "W", fill=(255, 255, 255, 255), font_size=34)
    colour = COLOURS.get(state, COLOURS["failed"])
    draw.ellipse((size - 26, size - 26, size - 4, size - 4), fill=(*colour, 255), outline=(255, 255, 255, 255), width=2)
    return image


def status_line(stack: Stack, name: str) -> str:
    status = stack.status[name]
    if name == "ollama" and status.state != "running":
        return f"{DOTS['stopped']} Ollama: not running (Start Ollama)"
    text = f"{DOTS.get(status.state, '?')} {LABELS[name]}: {status.state}"
    return text + (f" ({status.detail})" if status.detail and status.state != "running" else "")


def tooltip(stack: Stack) -> str:
    return ("WeLe: " + stack.overall() + "\n" + "\n".join(status_line(stack, n) for n in SERVICES))[:127]


class Tray:
    def __init__(self, stack: Stack, startup: StartWithWindows | None = None) -> None:
        self.stack, self.startup = stack, startup or StartWithWindows()
        self.icon: Any = None
        self._stop = threading.Event()
        stack.on_change = self.update

    # Menu actions -----------------------------------------------------------------------------------------------
    def _background(self, target: Any) -> None:
        threading.Thread(target=target, daemon=True).start()

    def open_wele(self, *_: Any) -> None:
        self._background(lambda: webbrowser.open(self.stack.config.browser_url()))  # asks the API for a sign-in link first

    def restart(self, *_: Any) -> None:
        self._background(self.stack.restart)

    def stop_stack(self, *_: Any) -> None:
        self._background(self.stack.stop)

    def start_ollama(self, *_: Any) -> None:
        if self.icon is not None:  # the launcher never starts Ollama itself: it is the user's app
            self.icon.notify("Start the Ollama app from the Start menu. WeLe uses it for slide descriptions and answers.", "Start Ollama")

    def toggle_startup(self, *_: Any) -> None:
        try:
            self.startup.set(not self.startup.enabled())
        except Exception as error:  # noqa: BLE001
            log.error("Could not change Start with Windows: %s", error)
        self.update()

    def quit(self, *_: Any) -> None:
        def work() -> None:
            self.stack.stop()
            self._stop.set()
            if self.icon is not None:
                self.icon.stop()

        self._background(work)

    # Drawing ----------------------------------------------------------------------------------------------------
    def menu(self) -> Any:
        import pystray

        item = pystray.MenuItem
        status_items = []
        for name in SERVICES:
            if name == "ollama":
                status_items.append(item(lambda _i, n=name: status_line(self.stack, n), self.start_ollama,
                                         enabled=lambda _i: self.stack.status["ollama"].state != "running"))
            else:
                status_items.append(item(lambda _i, n=name: status_line(self.stack, n), None, enabled=False))
        return pystray.Menu(
            item("Open WeLe", self.open_wele, default=True),
            item("Status", pystray.Menu(*status_items)),
            item("Restart WeLe", self.restart),
            item("Stop WeLe", self.stop_stack),
            pystray.Menu.SEPARATOR,
            item("Start with Windows", self.toggle_startup, checked=lambda _i: self.startup.enabled()),
            item("Quit", self.quit),
        )

    def update(self) -> None:
        if self.icon is None:
            return
        try:
            self.icon.icon = icon_image(self.stack.overall())
            self.icon.title = tooltip(self.stack)
            self.icon.update_menu()
        except Exception as error:  # noqa: BLE001  (drawing must never stop the launcher)
            log.debug("Tray update failed: %s", error)

    def _watch(self) -> None:
        while not self._stop.wait(REFRESH_S):
            try:
                self.stack.refresh()
                self.update()
            except Exception:  # noqa: BLE001
                log.exception("Status refresh failed")

    def run(self) -> None:
        import pystray

        self.icon = pystray.Icon("WeLe", icon_image("starting"), "WeLe: starting", self.menu())

        def setup(icon: Any) -> None:
            icon.visible = True
            self._background(lambda: self.stack.start(open_browser=True))
            self._background(self._watch)

        self.icon.run(setup=setup)
