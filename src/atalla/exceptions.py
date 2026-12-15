"""Exception hierarchy. Every error carries an actionable message."""


class AtallaError(Exception):
    """Base class for all Atalla errors."""


class IngestionError(AtallaError):
    """A dataset could not be read."""


class PipelineValidationError(AtallaError):
    """A pipeline specification is invalid."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


class ExecutionError(AtallaError):
    """A pipeline or query failed while running."""


class SecurityError(AtallaError):
    """An operation was refused by a security rule."""


class ConflictError(AtallaError):
    """The request was made against a revision that is no longer current."""


class EngineUnavailableError(AtallaError):
    """The requested execution engine cannot be used."""
