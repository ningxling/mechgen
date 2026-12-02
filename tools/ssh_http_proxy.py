# Minimal HTTP CONNECT proxy command for OpenSSH: ProxyCommand=python ssh_http_proxy.py %h %p
import os
import socket
import sys
import threading
if os.name == "nt":
    import msvcrt
    msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)
    msvcrt.setmode(sys.stdout.fileno(), os.O_BINARY)
host, port = sys.argv[1], int(sys.argv[2])
sock = socket.create_connection(("127.0.0.1", 7897), timeout=20)
sock.sendall(f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode("ascii"))
buf = b""
while b"\r\n\r\n" not in buf:
    chunk = sock.recv(4096)
    if not chunk:
        os._exit(2)
    buf += chunk
    if len(buf) > 16384:
        os._exit(3)
if b" 200" not in buf.split(b"\r\n", 1)[0]:
    os.write(2, ("proxy refused: " + repr(buf[:200]) + "\n").encode())
    os._exit(4)
sock.settimeout(None)
fd_in, fd_out = sys.stdin.fileno(), sys.stdout.fileno()

def upstream():
    try:
        while True:
            data = os.read(fd_in, 65536)
            if not data:
                try:
                    sock.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                return
            sock.sendall(data)
    except OSError:
        return

threading.Thread(target=upstream, daemon=True).start()
while True:
    try:
        data = sock.recv(65536)
    except OSError:
        break
    if not data:
        break
    try:
        os.write(fd_out, data)
    except OSError:
        break
sock.close()
os._exit(0)
