"""Runtime network blocker to verify offline, unauthenticated metric calculations."""

from __future__ import annotations

import http.client
import socket
import urllib.request
from contextlib import contextmanager
from typing import Iterator


class NetworkBlockedError(RuntimeError):
    """Raised whenever outbound network access is attempted inside `block_network`."""


@contextmanager
def block_network() -> Iterator[None]:
    """Block socket/HTTP/DNS calls within the managed block and restore on exit."""

    def _deny(*args: object, **kwargs: object) -> None:
        raise NetworkBlockedError(
            f"Outbound network access is blocked during calculation: args={args!r}, kwargs={kwargs!r}"
        )

    orig_socket_connect = socket.socket.connect
    orig_socket_connect_ex = socket.socket.connect_ex
    orig_create_connection = socket.create_connection
    orig_getaddrinfo = socket.getaddrinfo
    orig_urlopen = urllib.request.urlopen
    orig_http_connect = http.client.HTTPConnection.connect
    orig_https_connect = http.client.HTTPSConnection.connect

    socket.socket.connect = _deny  # type: ignore[method-assign]
    socket.socket.connect_ex = _deny  # type: ignore[method-assign]
    socket.create_connection = _deny  # type: ignore[assignment]
    socket.getaddrinfo = _deny  # type: ignore[assignment]
    urllib.request.urlopen = _deny  # type: ignore[assignment]
    http.client.HTTPConnection.connect = _deny  # type: ignore[method-assign]
    http.client.HTTPSConnection.connect = _deny  # type: ignore[method-assign]
    try:
        yield
    finally:
        socket.socket.connect = orig_socket_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = orig_socket_connect_ex  # type: ignore[method-assign]
        socket.create_connection = orig_create_connection  # type: ignore[assignment]
        socket.getaddrinfo = orig_getaddrinfo  # type: ignore[assignment]
        urllib.request.urlopen = orig_urlopen  # type: ignore[assignment]
        http.client.HTTPConnection.connect = orig_http_connect  # type: ignore[method-assign]
        http.client.HTTPSConnection.connect = orig_https_connect  # type: ignore[method-assign]
