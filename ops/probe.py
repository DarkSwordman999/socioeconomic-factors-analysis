"""Exercise real Streamlit sessions on the local deployment only."""

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

from streamlit.proto.BackMsg_pb2 import BackMsg
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg
from websockets.asyncio.client import connect


async def session(port: int, timeout: float) -> float:
    started = time.monotonic()
    url = f"ws://127.0.0.1:{port}/_stcore/stream"
    async with asyncio.timeout(timeout):
        async with connect(url, subprotocols=["streamlit"], proxy=None, close_timeout=1) as socket:
            request = BackMsg()
            request.rerun_script.SetInParent()
            await socket.send(request.SerializeToString())
            charts = 0
            async for raw in socket:
                msg = ForwardMsg.FromString(raw)
                kind = msg.WhichOneof("type")
                if kind == "delta":
                    element = msg.delta.new_element
                    item = element.WhichOneof("type")
                    if item == "exception" or (item == "alert" and element.alert.format == element.alert.ERROR):
                        raise RuntimeError("application error")
                    charts += item == "plotly_chart"
                elif kind == "script_finished":
                    if msg.script_finished != ForwardMsg.FINISHED_SUCCESSFULLY or charts != 4:
                        raise RuntimeError(f"incomplete dashboard ({charts} charts)")
                    return time.monotonic() - started
    raise RuntimeError("closed before script completion")


async def measure(port, clients, rounds, timeout):
    results = []
    for _ in range(rounds):
        batch = await asyncio.gather(*(session(port, timeout) for _ in range(clients)), return_exceptions=True)
        results.extend(batch)
    times = sorted(x for x in results if isinstance(x, float))
    failures = [type(x).__name__ for x in results if isinstance(x, BaseException)]
    p95 = times[math.ceil(0.95 * len(times)) - 1] if times else None
    return dict(clients=clients, sessions=len(results), failed=len(failures), errors=sorted(set(failures)),
                p95_seconds=p95, max_seconds=max(times, default=None))


def publish(path, report):
    values = {"success": int(report["failed"] == 0), "timestamp_seconds": int(time.time()),
              "sessions": report["sessions"], "failures": report["failed"],
              "p95_seconds": report["p95_seconds"] if report["p95_seconds"] is not None else "NaN"}
    temp = path.with_suffix(".tmp")
    temp.write_text("".join(f"regions_probe_{key} {value}\n" for key, value in values.items()), encoding="ascii")
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--clients", type=int, choices=range(1, 17), default=1)
    parser.add_argument("--rounds", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    result = asyncio.run(measure(args.port, args.clients, args.rounds, 30))
    print(json.dumps(result), flush=True)
    if args.metrics:
        publish(args.metrics, result)
    raise SystemExit(int(result["failed"] > 0))
