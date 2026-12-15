"""Run every measurement of the Weibull and beta prototypes (draft design 0026).

Run: python proto.py [weibull] [beta]

Writes, next to this file:

- ``results_weibull.txt``: tables R, P, G, A6, C of ``weibull.py``;
- ``results_beta.txt``: tables R, P, G, A6, Z, C of ``beta.py`` (beta and zero-one inflated
  beta);
- ``results_a6_nll.txt``, ``results_betainc_grad.txt``, ``results_checks.txt``: the side
  measurements that NOTES.md quotes;

then renders NOTES.md from NOTES_template.md with the tables pasted verbatim. R uses
mpmath at 50 to 60 digits and takes the longest (a few minutes per head). The centred
forms themselves are ``weibull.crps_weibull``, ``beta.crps_beta`` and ``beta.crps_zoib``;
the published ones ``weibull.crps_weibull_published`` and ``beta.crps_beta_published``.
"""

import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
PARTS = {"weibull": ["R", "P", "G", "A6", "C"], "beta": ["R", "P", "G", "A6", "Z", "C"]}
SIDE = {"a6_nll.py": "results_a6_nll.txt", "betainc_grad.py": "results_betainc_grad.txt",
        "checks.py": "results_checks.txt"}


def run(script: str, args: list[str], out: str) -> None:
    cmd = [sys.executable, "-W", "ignore", "-u", str(HERE / script), *args]
    with (HERE / out).open("w") as fh:
        subprocess.run(cmd, cwd=HERE, stdout=fh, check=True)  # progress on stderr
    print((HERE / out).read_text())


def main() -> None:
    heads = sys.argv[1:] or list(PARTS)
    for head in heads:
        run(f"{head}.py", PARTS[head], f"results_{head}.txt")
    if set(heads) == set(PARTS):
        for script, out in SIDE.items():
            run(script, [], out)
        subprocess.run([sys.executable, str(HERE / "render_notes.py")], cwd=HERE, check=True)


if __name__ == "__main__":
    main()
