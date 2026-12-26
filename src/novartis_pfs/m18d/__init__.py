"""M18D static methodology audit for the local public notebook file.

This module is intentionally stdlib-only and read-only with respect to the
third-party notebook. It never imports or executes the notebook or any of its
models, never downloads anything, and never accesses hidden/confirmation data.
"""

from .audit import (
    NotebookHashDiscrepancyError,
    NotebookStaticAuditError,
    build_static_audit,
    render_markdown_report,
    write_audit_outputs,
)

__all__ = [
    "NotebookHashDiscrepancyError",
    "NotebookStaticAuditError",
    "build_static_audit",
    "render_markdown_report",
    "write_audit_outputs",
]
