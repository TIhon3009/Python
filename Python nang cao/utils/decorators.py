import time
from functools import wraps


def measure_time(func):
    """Đo thời gian thực thi của một hàm."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()

        try:
            return func(*args, **kwargs)
        finally:
            elapsed_time = time.perf_counter() - start_time
            print(
                f"[TIME] {func.__name__}: "
                f"{elapsed_time:.4f} giây"
            )

    return wrapper