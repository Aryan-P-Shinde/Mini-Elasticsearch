class ShardError(Exception):
    """A shard could not complete a request (as opposed to rejecting bad input,
    which surfaces as ValueError)."""


class ShardUnavailable(ShardError):
    """Connection refused / timed out / node marked down."""


class StaleTerm(ShardError):
    """The caller's primary term is older than the shard's: it is talking to a deposed
    primary's world and must not be allowed to write (fencing)."""


class NeedsRecovery(ShardError):
    """A copy's history diverged from (or fell too far behind) the primary's: it can't be
    caught up from the operation log and needs a full copy."""


class NotLeader(ShardUnavailable):
    """This coordinator is not (or is no longer) the cluster's leader: it must not act on shards. `leader` is a
    hint (the leader's URL) when one is known."""

    def __init__(self, leader=None, msg: str | None = None):
        super().__init__(msg or "this coordinator is not the leader" + (f" (leader: {leader})" if leader else ""))
        self.leader = leader


class NotEnoughCopies(ShardUnavailable):
    """Fewer in-sync copies than `min_in_sync_copies`."""


class HistoryTrimmed(Exception):
    """The requested operations are no longer retained in the history window."""
