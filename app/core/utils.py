import asyncio
import logging
import random
import time
from collections.abc import Callable
from functools import wraps
from typing import Any, TypeVar, ParamSpec


P = ParamSpec("P")
R = TypeVar("R")


def get_logger(name: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name or "healthhive")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def exponential_backoff(
    *,
    retries: int = 5,
    base: float = 0.2,
    factor: float = 2.0,
    jitter: float = 0.1,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            delay = base
            attempt = 0
            while True:
                try:
                    return func(*args, **kwargs)
                except retry_on as e:
                    attempt += 1
                    if attempt > retries:
                        raise
                    sleep_time = delay + random.uniform(0, jitter)
                    time.sleep(sleep_time)
                    delay *= factor
        return wrapper

    return decorator


def aexponential_backoff(
    *,
    retries: int = 5,
    base: float = 0.2,
    factor: float = 2.0,
    jitter: float = 0.1,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
) -> Callable[[Callable[P, Any]], Callable[P, Any]]:
    def decorator(func: Callable[P, Any]) -> Callable[P, Any]:
        @wraps(func)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
            delay = base
            attempt = 0
            while True:
                try:
                    return await func(*args, **kwargs)
                except retry_on:
                    attempt += 1
                    if attempt > retries:
                        raise
                    sleep_time = delay + random.uniform(0, jitter)
                    await asyncio.sleep(sleep_time)
                    delay *= factor
        return wrapper

    return decorator
