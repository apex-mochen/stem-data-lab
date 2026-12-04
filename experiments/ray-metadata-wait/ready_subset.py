"""Fetch a ready metadata subset without waiting for slow refs in the batch."""


def wait_for_ready_subset(wait, refs, timeout):
    if len(refs) <= 1:
        return wait(refs, num_returns=len(refs), timeout=timeout, fetch_local=True)
    ready, pending = wait(refs, num_returns=len(refs), timeout=0, fetch_local=True)
    if ready:
        return ready, pending
    ready, pending = wait(pending, num_returns=1, timeout=timeout, fetch_local=True)
    if not ready or not pending:
        return ready, pending
    extra, pending = wait(pending, num_returns=len(pending), timeout=0, fetch_local=True)
    return ready + extra, pending
