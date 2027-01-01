# Benchmark name: three options (WS-R proposal; lead/W picks one before the supp freeze)

| option | package / CLI | pitch | pros | cons |
|---|---|---|---|---|
| **ModeCov** (working name) | `modecov` | "correct-mode coverage@k" in two syllables; names the metric, not the paper | short, descriptive, pip/CLI-friendly; no clash found on PyPI or GitHub topics as of 2026-10-26 (checked by name only) | less memorable than a slogan |
| **RightWays** | `rightways` | "how many right ways does a model draw it?": the question the benchmark answers | memorable, matches the problem-first story (keeps *what*, loses *how many correct ways*) | not self-explanatory as a metric name; generic English word, harder to search for |
| **CMC@k** (Correct-Mode Coverage at k) | `cmck` | the metric name used like pass@k | reads like pass@k, fits tables and captions ("CMC@8") | an acronym; "CMC" is already used in biometrics (cumulative match characteristic) |

Recommendation: **ModeCov** for the package and benchmark, and "coverage@k" for the metric in the text. Renaming is
mechanical: package directory `src/modecov`, `pyproject.toml` (name, scripts), and the titles in README/DATASHEET.
