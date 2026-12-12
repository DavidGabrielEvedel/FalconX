"""
Live packet capture through TShark (streaming, no PCAP file needed).

    python -m src.packet_capture            # list interfaces

TShark runs as a child process emitting one tab-separated line per packet
(-T fields -l). A reader thread parses lines into Packet objects and pushes them
into a BOUNDED queue; if the analysis side cannot keep up, packets are dropped and
counted instead of exhausting memory. A PCAP can be replayed through the same code
path for debugging (blocking back-pressure instead of dropping).
"""
from __future__ import annotations

import logging
import os
import queue
import re
import shutil
import subprocess
import threading
from collections import deque
from pathlib import Path
from typing import Callable, Iterable, Optional

import config
from src.packet_parser import TSHARK_FIELDS, PacketParser

log = logging.getLogger("falconx.capture")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_IFACE_RE = re.compile(r"^\s*(\d+)\.\s+(.+?)(?:\s+\((.*)\))?\s*$")


def find_tshark() -> Optional[str]:
    if config.TSHARK_PATH and Path(config.TSHARK_PATH).exists():
        return config.TSHARK_PATH
    found = shutil.which("tshark")
    if found:
        return found
    for cand in config.TSHARK_CANDIDATES:
        if Path(cand).exists():
            return cand
    return None


def list_interfaces() -> tuple[list[dict], str]:
    """Return ([{index, device, name}], error_message)."""
    exe = find_tshark()
    if not exe:
        return [], ("TShark not found. Install Wireshark (tick Npcap) or set the FALCONX_TSHARK "
                    "environment variable to the full path of tshark.exe.")
    try:
        r = subprocess.run([exe, "-D"], capture_output=True, text=True, timeout=20, creationflags=_NO_WINDOW)
    except Exception as exc:  # noqa: BLE001
        return [], f"Could not run 'tshark -D': {exc}"
    if r.returncode != 0:
        return [], (r.stderr or r.stdout).strip() or "tshark -D failed"
    out = []
    for line in r.stdout.splitlines():
        m = _IFACE_RE.match(line)
        if m:
            out.append({"index": int(m.group(1)), "device": m.group(2).strip(),
                        "name": (m.group(3) or m.group(2)).strip()})
    if not out:
        return [], "TShark listed no interfaces. Is Npcap installed? Try an Administrator PowerShell."
    return out, ""


class CaptureThread(threading.Thread):
    """Reads packets from TShark (or a PCAP / injected line source) into a bounded queue."""

    def __init__(self, out_queue: "queue.Queue", parser: PacketParser, state, interface: str | None = None,
                 pcap: str | None = None, line_source: Callable[[], Iterable[str]] | None = None) -> None:
        super().__init__(name="falconx-capture", daemon=True)
        self.q, self.parser, self.state = out_queue, parser, state
        self.interface, self.pcap, self.line_source = interface, pcap, line_source
        self.stop_event = threading.Event()
        self.finished = threading.Event()
        self.failed = threading.Event()
        self.error = ""
        self.proc: subprocess.Popen | None = None
        self.stderr_tail: deque = deque(maxlen=40)
        self.tshark_report: dict = {}

    # ------------------------------------------------------------------
    def build_command(self) -> list[str]:
        exe = find_tshark()
        if not exe:
            raise FileNotFoundError("TShark not found (install Wireshark or set FALCONX_TSHARK).")
        cmd = [exe]
        if self.pcap:
            cmd += ["-r", str(self.pcap), "-n"]
        else:
            cmd += ["-i", str(self.interface), "-l", "-n"]
            if not config.CAPTURE_PROMISCUOUS:
                cmd.append("-p")
            if config.CAPTURE_FILTER:
                cmd += ["-f", config.CAPTURE_FILTER]
        cmd += ["-T", "fields", "-E", "separator=/t", "-E", "occurrence=f"]
        for field in TSHARK_FIELDS:
            cmd += ["-e", field]
        return cmd

    def run(self) -> None:
        try:
            if self.line_source is not None:
                self._consume(self.line_source())
            else:
                self._run_tshark()
        except Exception as exc:  # noqa: BLE001
            self._fail(f"Capture error: {exc}")
            log.exception("capture thread crashed")
        finally:
            self.finished.set()

    def _fail(self, message: str) -> None:
        self.error = message
        self.failed.set()
        self.state.set_error(message)
        log.error("%s", message)

    def _run_tshark(self) -> None:
        cmd = self.build_command()
        log.info("Starting TShark: %s", " ".join(cmd))
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                     encoding="utf-8", errors="replace", bufsize=1, creationflags=_NO_WINDOW)
        threading.Thread(target=self._read_stderr, name="falconx-tshark-stderr", daemon=True).start()
        self._consume(self.proc.stdout)
        try:
            rc = self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._kill()
            rc = self.proc.poll()
        if not self.stop_event.is_set():
            if rc not in (0, None):
                tail = " | ".join(list(self.stderr_tail)[-4:]) or "no details"
                self._fail(f"TShark exited with code {rc}: {tail}")
            elif not self.pcap:
                self._fail("TShark stopped unexpectedly. " + " | ".join(list(self.stderr_tail)[-3:]))

    def _consume(self, lines: Iterable[str]) -> None:
        offline = self.pcap is not None or self.line_source is not None
        for line in lines:
            if self.stop_event.is_set():
                break
            pkt = self.parser.parse(line)
            if pkt is None:
                continue
            if offline:      # replay: apply back-pressure instead of dropping
                while not self.stop_event.is_set():
                    try:
                        self.q.put(pkt, timeout=0.2)
                        break
                    except queue.Full:
                        continue
            else:
                try:
                    self.q.put_nowait(pkt)
                except queue.Full:
                    self.state.add_queue_drop()

    def _read_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        for line in self.proc.stderr:
            line = line.strip()
            if not line:
                continue
            self.stderr_tail.append(line)
            m = re.search(r"(\d+)\s+packets?\s+(captured|dropped)", line, re.I)
            if m:
                self.tshark_report[m.group(2).lower()] = int(m.group(1))
                self.state.set_tshark_report(self.tshark_report)

    def _kill(self) -> None:
        p = self.proc
        if p is None or p.poll() is not None:
            return
        try:
            if os.name == "nt":   # also kills the dumpcap child process
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True,
                               timeout=10, creationflags=_NO_WINDOW)
            else:
                p.terminate()
        except Exception:  # noqa: BLE001
            try:
                p.kill()
            except Exception:  # noqa: BLE001
                pass

    def stop(self) -> None:
        self.stop_event.set()
        self._kill()
        self.join(timeout=8)


if __name__ == "__main__":
    ifaces, err = list_interfaces()
    if err:
        print("ERROR:", err)
    for i in ifaces:
        print(f"{i['index']:>3}  {i['name']:<40} {i['device']}")
