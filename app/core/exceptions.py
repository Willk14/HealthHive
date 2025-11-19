class AppError(Exception):
    pass


class ConfigError(AppError):
    pass


class LocalizationError(AppError):
    pass


class DataSourceUnavailable(AppError):
    pass


class EmbeddingError(AppError):
    pass


class DatabaseError(AppError):
    pass
