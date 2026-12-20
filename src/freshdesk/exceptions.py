class FreshdeskError(Exception):
    retryable = False

    def __init__(self, message: str, status: int | None = None, attempts: int = 1):
        super().__init__(message)
        self.status = status
        self.attempts = attempts


class AuthenticationError(FreshdeskError):
    pass


class NotFoundError(FreshdeskError):
    pass


class InvalidRequestError(FreshdeskError):
    pass


class RateLimitError(FreshdeskError):
    retryable = True


class ServerError(FreshdeskError):
    retryable = True


class FreshdeskTimeoutError(FreshdeskError):
    retryable = True


class FreshdeskConnectionError(FreshdeskError):
    retryable = True


class MalformedResponseError(FreshdeskError):
    pass


class UnexpectedResponseError(FreshdeskError):
    pass
