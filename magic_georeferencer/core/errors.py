"""The one kind of exception that is meant for users."""


class GeoreferencingError(Exception):
    """Something the user can understand and perhaps fix. The message is shown as it is."""
