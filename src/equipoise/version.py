"""The code version, the only place it is written (pyproject.toml reads it from here).

It is excluded from every code fingerprint (equipoise.fingerprint), so that raising it with a
release does not make any result stale. Release v1.0 is 0.1.0. Until the release of v1.1 the
version is the PEP 440 development release 0.2.0.dev0, so that v1.1 runs made before the release
do not record v1.0's 0.1.0; it becomes 0.2.0 at the release.
"""

__version__ = "0.2.0.dev0"
