class PrimitiveError(Exception):
    """Base exception for primitive-operation failures."""


class InvalidDayIndexError(PrimitiveError):
    pass


class InvalidVisitIndexError(PrimitiveError):
    pass


class InvalidNodeError(PrimitiveError):
    pass


class InvalidDurationError(PrimitiveError):
    pass


class DuplicatePOIError(PrimitiveError):
    pass


class InvalidPermutationError(PrimitiveError):
    pass
