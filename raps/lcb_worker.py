import contextlib
import io
import json
import sys

from lighteval.tasks.tasks.lcb.codegen_metrics import run_test

r = json.load(sys.stdin)
with contextlib.redirect_stdout(io.StringIO()):
    result = run_test({"input_output": json.dumps(r["tests"])}, test=r["code"], timeout=6)
result = [bool(x) if isinstance(x, bool) else int(x) for x in result]
print(
    json.dumps(
        dict(
            correct=len(result) == len(r["tests"]["inputs"])
            and all(x is True or x == 1 for x in result),
            results=result,
        )
    )
)
