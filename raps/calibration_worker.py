"""One disposable CPU evaluator; never run generated code in a GPU worker."""

import contextlib
import io
import json
import signal
import sys


def main():
    from lighteval.tasks.tasks.lcb.codegen_metrics import (
        reliability_guard,
        run_test,
        timeout_handler,
    )

    request = json.load(sys.stdin)
    q = request["question"]
    code = request["code"]
    if q["family"] == "codecontests":
        sample = {
            "input_output": json.dumps(
                dict(inputs=q["tests"]["input"], outputs=q["tests"]["output"], fn_name=None)
            )
        }
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_test(sample, test=code, timeout=6)
        result = [bool(x) if isinstance(x, bool) else int(x) for x in result]
    else:
        signal.signal(signal.SIGALRM, timeout_handler)
        reliability_guard(4 * 1024**3)
        result = []
        scope = {}
        try:
            signal.alarm(6)
            with contextlib.redirect_stdout(io.StringIO()):
                exec(q.get("test_setup_code", ""), scope)
                exec(code, scope)
            signal.alarm(0)
            for test in q["tests"]:
                signal.alarm(6)
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(test, scope)
                signal.alarm(0)
                result.append(True)
        except BaseException as e:
            result.append(-1 if isinstance(e, TimeoutError) else -2)
        finally:
            signal.alarm(0)
    expected = len(q["tests"]["input"]) if q["family"] == "codecontests" else len(q["tests"])
    print(
        json.dumps(
            dict(
                correct=len(result) == expected and all(x is True or x == 1 for x in result),
                results=result,
                expected_tests=expected,
            )
        )
    )


if __name__ == "__main__":
    main()
