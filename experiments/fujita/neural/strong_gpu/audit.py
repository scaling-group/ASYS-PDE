"""Process-wide guard that refuses to open the Fujita reference bank (or any .npz file).

Installed first in every fitting and selection process (``fit.py``, ``driver.py``) through
``sys.addaudithook``: any ``open`` of a path ending in ``.npz`` or containing
``fujita-forward`` or ``private-science-readout`` raises ``PermissionError``. Every other file
the process opens outside the Python installation is recorded, so each fit lists what it read.
"""
import os
import sys

BLOCKED = ('fujita-forward', 'private-science-readout')
OPENED = set()
_PREFIXES = tuple({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)})


def _path(value):
    if isinstance(value, int):
        return None
    try:
        return os.fsdecode(value)
    except TypeError:
        return str(value)


def _hook(event, args):
    if event != 'open' or not args:
        return
    path = _path(args[0])
    if path is None:
        return
    low = path.lower()
    if low.endswith('.npz') or any(b in low for b in BLOCKED):
        raise PermissionError(f'reference access refused: {path}')
    real = os.path.realpath(path)
    if not real.startswith(_PREFIXES) and not low.endswith(('.py', '.pyc', '.so')):
        OPENED.add(real)


def install():
    sys.addaudithook(_hook)


def opened():
    return sorted(OPENED)
