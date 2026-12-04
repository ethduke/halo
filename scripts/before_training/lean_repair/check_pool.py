"""Run checks over a few REPL sessions in parallel, keeping jobs that share imports on one session."""

import concurrent.futures
import itertools
from collections.abc import Callable, Iterable

import lean_check


def run_grouped(
    workspace: lean_check.LeanWorkspace,
    groups: Iterable[tuple[str, list]],
    handle: Callable[[lean_check.ReplSession, str, list], list],
    workers: int,
    on_done: Callable[[str, list], None],
) -> None:
    """Call `handle(session, key, items)` for every group, each on one worker's session, and `on_done` with its result.

    A group is the unit of locality: everything in it shares an import set, so its environment is built once.
    """
    groups = list(groups)
    sessions = [lean_check.ReplSession(workspace) for _ in range(workers)]
    free = list(sessions)

    def work(key: str, items: list) -> tuple[str, list]:
        session = free.pop()
        try:
            return key, handle(session, key, items)
        finally:
            free.append(session)

    try:
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            pending = set()
            group_iter = iter(groups)
            for key, items in itertools.islice(group_iter, workers):
                pending.add(pool.submit(work, key, items))
            while pending:
                done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    on_done(*future.result())
                    nxt = next(group_iter, None)
                    if nxt is not None:
                        pending.add(pool.submit(work, *nxt))
    finally:
        for session in sessions:
            session.close()
