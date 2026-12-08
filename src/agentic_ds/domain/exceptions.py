"""Domain exceptions carrying safe, user-presentable messages and codes."""

from __future__ import annotations


class AgenticDSError(Exception):
    """Base class; `code` is a stable, safe identifier (never a raw traceback)."""

    code = "agentic_ds_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code


class DatasetValidationError(AgenticDSError):
    """Uploaded file failed validation."""

    code = "dataset_invalid"


class TaskNotSupportedError(AgenticDSError):
    """Requested task is outside first-release scope."""

    code = "task_not_supported"


class ModelingError(AgenticDSError):
    """Training inputs are not valid (e.g. one-class target, tiny dataset)."""

    code = "modeling_invalid"


class ProviderError(AgenticDSError):
    """LLM provider unavailable, misconfigured, timed out or rate-limited."""

    code = "provider_error"


class ConsentRequiredError(AgenticDSError):
    """A cloud provider was requested without explicit user consent."""

    code = "consent_required"


class InsightValidationError(AgenticDSError):
    """LLM output failed schema or grounding validation."""

    code = "insight_invalid"