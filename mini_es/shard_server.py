"""One shard process:  MINI_ES_PATH=./data/shard0 MINI_ES_SHARD_ID=0 MINI_ES_NUM_SHARDS=3 \
                       MINI_ES_PORT=9301 python -m mini_es.shard_server
(plus the usual MINI_ES_* engine settings: they must be identical on every shard)."""
import os

from .config import build_engine
from .shard import ShardService, create_shard_app


def main() -> None:
    import uvicorn
    env = os.environ
    service = ShardService(build_engine(env), int(env.get("MINI_ES_SHARD_ID", "0")),
                           int(env.get("MINI_ES_NUM_SHARDS", "1")))
    uvicorn.run(create_shard_app(service), host=env.get("MINI_ES_HOST", "127.0.0.1"),
                port=int(env.get("MINI_ES_PORT", "9301")), log_level="warning")


if __name__ == "__main__":
    main()
