"""Runs simulations in parallel on all CPU cores."""

import atexit
import concurrent.futures
import functools
import multiprocessing
import os
from collections.abc import Callable

import threadpoolctl


def _limit_threads() -> None:
    threadpoolctl.threadpool_limits(1)


@functools.cache
def _create_pool() -> concurrent.futures.ProcessPoolExecutor:
    # Forking a process that has threads can deadlock.
    method = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
    context = multiprocessing.get_context(method)
    if method == "forkserver":
        context.set_forkserver_preload(["birches.house.simulation"])
    # Limit NumPy to one thread per process, because there is already one process per core.
    pool = concurrent.futures.ProcessPoolExecutor(os.cpu_count(), mp_context=context, initializer=_limit_threads)
    atexit.register(pool.shutdown)
    return pool


def run_in_parallel(function: Callable, cases: list[tuple], chunk_size: int = 1) -> list:
    """Calls a function with many sets of arguments, in parallel.

    Scripts that use this need the usual `if __name__ == "__main__":` guard. A single case, or a call from inside a
    worker process, runs in the current process.

    Args:
        function (Callable): The function to call. It must be importable, so a lambda won't work.
        cases (list[tuple]): The arguments of each call.
        chunk_size (int): Number of calls sent to a process at a time.

    Returns:
        list: The results, in the order of the cases.
    """
    if len(cases) < 2 or os.cpu_count() == 1 or multiprocessing.parent_process() is not None:
        return [function(*case) for case in cases]
    return list(_create_pool().map(function, *zip(*cases, strict=True), chunksize=chunk_size))
