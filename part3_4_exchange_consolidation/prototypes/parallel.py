"""Bound independent experiment jobs while preserving their order in reports."""

from concurrent.futures import ThreadPoolExecutor, as_completed


def ordered_map(function, items, concurrency, progress=None):
    """Run independent items. Notify progress in completion order on the calling thread."""
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    results = []
    if concurrency == 1:
        for item in items:
            results.append(function(item))
            if progress is not None:
                progress()
        return results

    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        pending = {pool.submit(function, item): index for index, item in enumerate(items)}
        results = [None] * len(pending)
        for future in as_completed(pending):
            results[pending[future]] = future.result()
            if progress is not None:
                progress()
        return results
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
