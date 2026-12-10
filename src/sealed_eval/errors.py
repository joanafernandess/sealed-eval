"""Exceptions raised when an evaluation rule is broken.

Every rule in this package fails loudly. None of them returns a warning or a
flag that a caller could ignore.
"""


class SealedEvalError(Exception):
    """Base class for every error raised by sealed_eval."""


class ProtocolError(SealedEvalError, ValueError):
    """The protocol is malformed (for example, the primary endpoint is not a metric)."""


class TamperedError(SealedEvalError):
    """A frozen file no longer matches the hash recorded when it was frozen."""


class TestAlreadyOpenedError(SealedEvalError):
    """The sealed test set has been opened the maximum number of times."""

    __test__ = False  # stop pytest from trying to collect this class as a test


class LeakageError(SealedEvalError, AssertionError):
    """A group (anatomy, subject, phantom) appears in more than one split."""
