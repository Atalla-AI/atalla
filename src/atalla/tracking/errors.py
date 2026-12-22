"""Tracking errors. Each carries a stable ``code`` for ``atalla doctor``-style reporting. Messages never contain secrets."""

from ..exceptions import AtallaError


class TrackingError(AtallaError):
    code = "TRACKING_ERROR"


class RunConflict(TrackingError):
    code = "RUN_CONFLICT"


class JournalCorrupt(TrackingError):
    code = "JOURNAL_CORRUPT"


class PayloadTooLarge(TrackingError):
    code = "PAYLOAD_TOO_LARGE"


class SchemaUnsupported(TrackingError):
    code = "SCHEMA_UNSUPPORTED"


class RunStateError(TrackingError):
    code = "RUN_STATE"


class BundleRejected(TrackingError):
    code = "BUNDLE_REJECTED"
