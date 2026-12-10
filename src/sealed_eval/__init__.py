"""sealed_eval: evaluation that cannot be bent after the fact.

Modules
-------
protocol   pre-registered analysis plan, frozen by SHA-256
sealed     sealed test-set manifest and an access log that limits openings
"""

from .errors import (
    LeakageError,
    ProtocolError,
    SealedEvalError,
    TamperedError,
    TestAlreadyOpenedError,
)
from .protocol import Criterion, Protocol, freeze, verify
from .sealed import AccessLog, SealedManifest, load_manifest, open_test, seal

__version__ = "0.1.0"

__all__ = [
    "AccessLog",
    "Criterion",
    "LeakageError",
    "Protocol",
    "ProtocolError",
    "SealedEvalError",
    "SealedManifest",
    "TamperedError",
    "TestAlreadyOpenedError",
    "freeze",
    "load_manifest",
    "open_test",
    "seal",
    "verify",
]
