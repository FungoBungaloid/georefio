"""Turning errors into messages for the user."""

import logging

logger = logging.getLogger(__name__)


class GeoreferencingError(Exception):
    """Something the user can understand and perhaps fix. The message is shown as it is."""


class Cancelled(BaseException):
    """The user has cancelled what was going on. Not an Exception, so that nothing handles it as an error."""


def explain(error: Exception) -> str:
    """What to tell the user. Errors that can't be blamed on files or the network also go to the log."""
    if isinstance(error, (GeoreferencingError, RuntimeError, OSError)):
        return str(error)
    logger.error("Unexpected error", exc_info=error)
    return f"Unexpected error: {error!r}. There are details under View > Panels > Log Messages."
