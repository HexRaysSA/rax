"""Reference Tk frontend for the RAX board socket. Python 3, no image packages."""
import argparse
import socket
import json
import struct


def receive(stream):
    size, = struct.unpack(">I", stream.read(4))
    if size > 64 * 1024 * 1024:
        raise ValueError("oversized board packet")
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("short board packet")
    return data


def request(path, op, **args):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(1)
        sock.connect(path)
        message = json.dumps(dict(v=1, op=op, **args)).encode()
        sock.sendall(struct.pack(">I", len(message)) + message)
        with sock.makefile("rb") as stream:
            reply = json.loads(receive(stream))
            if "error" in reply:
                raise ValueError(reply["error"])
            if op == "frame" and reply["bytes"]:
                reply["pixels"] = receive(stream)
            return reply


def ppm(frame):
    width, height, stride = (frame[k] for k in ("width", "height", "stride"))
    data = frame["pixels"]
    if (frame["format"] != "xrgb8888_le" or not 0 < width <= stride // 4
            or height <= 0 or len(data) != height * stride):
        raise ValueError("invalid frame")
    rgb = bytearray(width * height * 3)
    for row in range(height):
        source = data[row * stride:row * stride + width * 4]
        start = row * width * 3
        for channel in range(3):
            rgb[start + channel:start + width * 3:3] = source[2 - channel::4]
    return f"P6\n{width} {height}\n255\n".encode() + rgb


def main():
    import tkinter as tk
    from tkinter.scrolledtext import ScrolledText

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket")
    path = parser.parse_args().socket
    root = tk.Tk()
    root.title("RAX · GT-B2710")
    display = tk.Label(root, bg="black", fg="white", text="Waiting for LCD scanout")
    display.grid(row=0, column=0, columnspan=3, sticky="nsew")
    root.rowconfigure(0, minsize=320)
    console = ScrolledText(root, width=54, height=28)
    console.grid(row=0, column=3, rowspan=8, sticky="nsew")
    status = tk.StringVar()
    tk.Label(root, textvariable=status).grid(row=9, column=0, columnspan=4)
    sequence = 0

    def send(op, **kwargs):
        try:
            return request(path, op, **kwargs)
        except (OSError, EOFError, ValueError, struct.error) as error:
            status.set(str(error))
            return {}

    def poll():
        nonlocal sequence
        state = send("status")
        if state:
            status.set("Paused" if state["paused"] else "Running")
            frame = send("frame", after=sequence)
            if frame.get("bytes"):
                display.image = tk.PhotoImage(data=ppm(frame), format="PPM")
                display.configure(image=display.image, text="")
                sequence = frame["sequence"]
            output = send("console").get("bytes", [])
            if output:
                console.insert("end", bytes(output).decode("latin-1"))
                console.see("end")
        root.after(40, poll)

    # Linux input key codes at the host boundary.
    keys = [("Left soft", 59), ("↑", 103), ("Right soft", 60),
            ("←", 105), ("OK", 28), ("→", 106),
            ("Call", 169), ("↓", 108), ("End", 107)]
    keys += [(str(i), i + 1) for i in range(1, 10)] + [("*", 522), ("0", 11), ("#", 523)]
    for i, (name, code) in enumerate(keys):
        button = tk.Button(root, text=name, width=9)
        button.grid(row=1 + i // 3, column=i % 3, sticky="ew")
        for event, down in [("<ButtonPress-1>", True), ("<ButtonRelease-1>", False)]:
            if code:
                button.bind(event, lambda _, c=code, d=down: send("key", code=c, down=d))
    bar = tk.Frame(root)
    bar.grid(row=8, column=0, columnspan=4)
    for op in ("pause", "resume", "reset", "checkpoint", "restore", "shutdown"):
        tk.Button(bar, text=op.title(), command=lambda op=op: send(op)).pack(side="left")
    entry = tk.Entry(root)
    entry.grid(row=10, column=0, columnspan=4, sticky="ew")

    def serial(_):
        send("serial", bytes=list((entry.get() + "\r").encode()))
        entry.delete(0, "end")

    entry.bind("<Return>", serial)
    properties = tk.Frame(root)
    properties.grid(row=11, column=0, columnspan=4)
    battery = tk.Spinbox(properties, from_=0, to=65535, width=6)
    accessory = tk.Entry(properties, width=14)

    def apply_properties():
        try:
            mv = int(battery.get())
        except ValueError:
            status.set("Enter battery voltage in millivolts")
            return
        if not 0 <= mv <= 65535:
            status.set("Voltage must fit in 16 bits")
            return
        send("battery", mv=mv)
        if accessory.get():
            send("accessory", name=accessory.get())

    tk.Label(properties, text="Battery (mV)").pack(side="left")
    battery.pack(side="left")
    tk.Label(properties, text="Accessory").pack(side="left")
    accessory.pack(side="left")
    tk.Button(properties, text="Apply", command=apply_properties).pack(side="left")
    poll()
    root.mainloop()


if __name__ == "__main__":
    main()
