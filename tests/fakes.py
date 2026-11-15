"""Tiny fake HTTP session so no test ever touches the network."""
import requests


class FakeResponse:
    def __init__(self, status=200, body=None, bad_json=False):
        self.status_code, self._body, self._bad = status, body, bad_json

    def json(self):
        if self._bad:
            raise ValueError("bad json")
        return self._body


class FakeSession:
    def __init__(self, response=None, exc=None):
        self.response, self.exc, self.calls = response, exc, []

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append((url, params, timeout))
        if self.exc:
            raise self.exc
        return self.response


def timeout_session():
    return FakeSession(exc=requests.Timeout("t"))


def network_session():
    return FakeSession(exc=requests.ConnectionError("c"))
