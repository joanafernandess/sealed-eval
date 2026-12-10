"""sealed_eval: evaluation that cannot be bent after the fact.

Modules
-------
protocol   pre-registered analysis plan, frozen by SHA-256
sealed     sealed test-set manifest and an access log that limits openings
splits     leakage-safe splits that keep each group in one split
bootstrap  case, cluster and paired bootstrap CIs; summaries across repeats
gates      pass/fail report for criteria fixed in the protocol
cli        `sealed-eval` command line
"""

from .bootstrap import (
    BootstrapResult,
    RepeatSummary,
    cluster_bootstrap_ci,
    paired_bootstrap,
    percentile_ci,
    summarize_repeats,
)
from .errors import (
    LeakageError,
    ProtocolError,
    SealedEvalError,
    TamperedError,
    TestAlreadyOpenedError,
)
from .gates import GateReport, evaluate
from .protocol import Criterion, Protocol, freeze, verify
from .sealed import AccessLog, SealedManifest, load_manifest, open_test, seal
from .splits import check_no_leakage, group_kfold, grouped_split

__version__ = "0.1.0"

__all__ = [
    "AccessLog",
    "BootstrapResult",
    "Criterion",
    "GateReport",
    "LeakageError",
    "Protocol",
    "ProtocolError",
    "RepeatSummary",
    "SealedEvalError",
    "SealedManifest",
    "TamperedError",
    "TestAlreadyOpenedError",
    "check_no_leakage",
    "cluster_bootstrap_ci",
    "evaluate",
    "freeze",
    "group_kfold",
    "grouped_split",
    "load_manifest",
    "open_test",
    "paired_bootstrap",
    "percentile_ci",
    "seal",
    "summarize_repeats",
    "verify",
]
