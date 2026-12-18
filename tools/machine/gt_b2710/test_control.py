"""Exercise the built runner on a synthetic ARM926 payload without a desktop."""
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import time
import unittest

from display import ppm, receive, request


class Control(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("DISPLAY"), "requires Tk and a display")
    def test_tk_frame_and_key(self):
        import tkinter as tk
        from unittest.mock import patch
        import display

        calls = []

        def fake_request(path, op, **args):
            if op == "status":
                return {"paused": False}
            if op == "frame":
                return dict(format="xrgb8888_le", width=240, height=320, stride=960,
                            sequence=1, bytes=307200, pixels=bytes([1, 2, 3, 0]) * 76800)
            if op == "key":
                calls.append(args)
            return {}

        def check(root):
            try:
                root.update()
                lcd, = root.grid_slaves(row=0, column=0)
                self.assertEqual((lcd.image.width(), lcd.image.height()), (240, 320))
                self.assertEqual(lcd.image.get(239, 319), (3, 2, 1))
                button, = root.grid_slaves(row=2, column=1)
                button.event_generate("<ButtonPress-1>")
                button.event_generate("<ButtonRelease-1>")
                self.assertEqual(calls, [dict(code=28, down=True), dict(code=28, down=False)])
            finally:
                root.destroy()

        with patch("sys.argv", ["display.py", "test"]), patch.object(
                display, "request", fake_request), patch.object(tk.Tk, "mainloop", check):
            display.main()

    def test_padding_and_channels(self):
        frame = dict(format="xrgb8888_le", width=1, height=2, stride=8,
                     pixels=bytes(range(16)))
        self.assertEqual(ppm(frame), b"P6\n1 2\n255\n" + bytes([2, 1, 0, 10, 9, 8]))

    def test_lifecycle(self):
        runner = os.environ.get("RAX_B2710_RUNNER", "target/debug/examples/gt_b2710")
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            sock = str(root / "control")
            # Send 'A' once and spin. Reset must restart the transmitter.
            code = struct.pack("<3I", 0xe3a00041, 0xee010e10, 0xeafffffe)
            (root / "test.img").write_bytes(code)
            (root / "handoff.json").write_text(json.dumps(dict(
                image="test.img", load=256, entry=256, sha256=hashlib.sha256(code).hexdigest())))
            with (root / "factory.raw").open("xb") as file:
                file.truncate(128 << 20)
            command = [runner, "--manifest", root / "handoff.json", "--socket", sock,
                       "--factory", root / "factory.raw", "--overlay", root / "overlay.qcow2",
                       "--checkpoint", root / "saved"]
            with subprocess.Popen(command) as process:
                def wait_for(probe):
                    end = time.monotonic() + 60
                    while time.monotonic() < end:
                        self.assertIsNone(process.poll())
                        if probe():
                            return
                        time.sleep(0.02)
                    self.fail("runner timed out")

                def send(op, **kwargs):
                    self.assertTrue(request(sock, op, **kwargs)["queued"])

                try:
                    wait_for(lambda: Path(sock).exists())
                    # Let the server accept before the client writes its header.
                    with socket.socket(socket.AF_UNIX) as client:
                        client.settimeout(1)
                        client.connect(sock)
                        time.sleep(0.05)
                        status = b'{"v":1,"op":"status"}'
                        client.sendall(struct.pack(">I", len(status)) + status)
                        with client.makefile("rb") as stream:
                            self.assertIn("paused", json.loads(receive(stream)))

                    wait_for(lambda: request(sock, "console")["bytes"] == [65])
                    send("pause")
                    wait_for(lambda: request(sock, "status")["paused"])
                    send("battery", mv=4100)
                    send("accessory", name="usb")
                    send("key", code=28, down=True)
                    send("checkpoint")
                    send("reset")
                    send("resume")
                    wait_for(lambda: request(sock, "console")["bytes"] == [65])
                    send("restore")
                    send("pause")
                    wait_for(lambda: request(sock, "status")["paused"])
                    self.assertTrue((root / "saved/resume-1.qcow2").is_file())
                    self.assertEqual(request(sock, "console")["bytes"], [])
                    send("shutdown")
                    self.assertEqual(process.wait(timeout=10), 0)
                finally:
                    if process.poll() is None:
                        process.terminate()


if __name__ == "__main__":
    unittest.main()
