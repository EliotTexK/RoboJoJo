"""Read single keypresses from the terminal (stdin) instead of an OS-global hotkey hook.

Useful on Wayland / headless sessions where pynput receives no events. Keys are read in
cbreak mode (no Enter required) directly from stdin; Ctrl-C still raises SIGINT.

Each typed character becomes a keyboard event identical to the ones KeyboardCtrl emits,
so the existing trigger matching applies. Escape sequences (arrow keys, Home, ...) are
consumed and dropped so they don't look like their final byte (e.g. "[" would match a
trigger mapped to "[").
"""

import atexit
import logging
import os
import select
import sys
import termios
import time
import tty
from queue import Queue
from threading import Thread

from robojudo.controller import Controller, ctrl_registry
from robojudo.controller.ctrl_cfgs import TerminalCtrlCfg
from robojudo.controller.keyboard_ctrl import KeyboardCtrl

logger = logging.getLogger(__name__)


class TerminalThread(Thread):
    def __init__(self, event_queue: Queue):
        super().__init__(name="TerminalThread", daemon=True)
        self.event_queue = event_queue

    def _read_escape_sequence(self, fd: int) -> None:
        """Consume the remainder of an escape sequence (e.g. arrow keys: ESC [ A)."""
        while select.select([fd], [], [], 0.01)[0]:
            ch = os.read(fd, 1)
            if not ch or ch.isalpha() or ch == b"~":
                return

    def run(self):
        if not sys.stdin.isatty():
            logger.error("[TerminalCtrl] stdin is not a TTY — terminal control disabled (pipe/redirect?).")
            return
        fd = sys.stdin.fileno()
        old_attr = termios.tcgetattr(fd)
        atexit.register(termios.tcsetattr, fd, termios.TCSADRAIN, old_attr)  # restore even on crash/KeyboardInterrupt
        try:
            tty.setcbreak(fd)
            logger.info("[TerminalCtrl] reading commands from stdin — keys act immediately, Ctrl-C to quit")
            while True:
                ch = os.read(fd, 1)
                if not ch:
                    return
                if ch == b"\x1b":  # escape sequence: swallow the whole sequence
                    self._read_escape_sequence(fd)
                    continue
                try:
                    name = ch.decode("utf-8")
                except UnicodeDecodeError:
                    continue
                self.event_queue.put(
                    {"type": "keyboard", "name": name, "pressed": False, "timestamp": time.time()}
                )
        except OSError as e:
            logger.error(f"[TerminalCtrl] stdin read failed: {e}")
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attr)


@ctrl_registry.register
class TerminalCtrl(KeyboardCtrl):
    cfg_ctrl: TerminalCtrlCfg

    def __init__(self, cfg_ctrl: TerminalCtrlCfg, env=None, **kwargs):
        Controller.__init__(self, cfg_ctrl=cfg_ctrl, env=env, **kwargs)
        self.event_queue: Queue = Queue(maxsize=100)
        self.terminal_thread = TerminalThread(self.event_queue)
        self.terminal_thread.start()
        self.reset()
        if self.triggers:
            desc = ", ".join(f"{k} -> {v}" for k, v in self.triggers.items())
            logger.info(f"[TerminalCtrl] triggers: {desc}")

    # get_events() inherited from KeyboardCtrl reads from self.event_queue


if __name__ == "__main__":
    ctrl = TerminalCtrl(cfg_ctrl=TerminalCtrlCfg(triggers={"]": "[POLICY_LOCO]", "[": "[POLICY_MIMIC]"}))
    while True:
        data = ctrl.get_data()
        _, commands = ctrl.process_triggers(data)
        if commands:
            print("Commands:", commands)
        time.sleep(0.05)
