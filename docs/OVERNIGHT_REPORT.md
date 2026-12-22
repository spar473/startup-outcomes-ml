# Overnight report, 23 December 2026

Worked from 04:13 to about 08:45, roughly four and a half hours. **The six hours were not completed:** the usage
limit was reached. The backlog and the stretch list are done; the last improvement cycles were not run.

**In short.** The usual public-notebook recipe scores a ROC AUC of 0.806 on Crunchbase 2013. Tested honestly, the
same model scores 0.693 on 2007 to 2009 and 0.752 on the sealed year 2010. The model that the plan chose in
advance, logistic regression, scores 0.741 there. Boosting scored better on the sealed year, so that choice did
not hold. The page to read is [RESULT.md](RESULT.md); [report.html](report.html) is the same with all notebooks
in one file.

**What needed you:** three questions in [QUESTIONS.md](QUESTIONS.md), and a decision on the draft pull request.
Nothing was merged, tagged or pushed to `main`.

## What was done

| Item | Where | Commit |
| --- | --- | --- |
| 1. Dataset registry | [DATASETS.md](DATASETS.md), `registry.py` | [7d2a33e][c1] |
| 2. Data card | [DATA_CARD.md](DATA_CARD.md), notebook 01 | [3b72ffd][c2] |
| 3. Loader fixes and first walk-forward run | [RESULTS.md](RESULTS.md), `tests/test_redteam_leaks.py` | [bb76b7b][c3] |
| 4. Naive replication | notebook 02 | [790fe48][c4] |
| 5. Leakage decomposition, `startup-outcomes decompose` | notebook 03 | [a014140][c5] |
| 6. Model ladder with nested tuning and a hazard model | notebook 04 | [07fe3f6][c6] |
| 7. Calibration and uncertainty | notebook 05 | [07fe3f6][c6] |
| 8. Error analysis and importance | notebook 06 | [07fe3f6][c6] |
| 9. Candidate features (only the investor track record was kept) | notebook 04 | [dfdadd6][c7] |
| 10. Survivorship demo | notebook 02 | [9c3cf3b][c8] |
| 11. Sealed test, scored once | notebook 07 | [bef05a4][c9], run on [11345ee][c10] |
| 12. Base-rate export | notebook 08 | [5a97152][c11] |
| 13. Result page, model card, info sheet, related work, README | [RESULT.md](RESULT.md) | [53ac02d][c12], [82ea099][c13] |
| Stretch: 12-month horizon | notebook 06 | [07fe3f6][c6] |
| Stretch: 2021 to 2026 rounds, descriptive | notebook 10 | [53ac02d][c12] |
| Stretch: HTML report | [report.html](report.html) | [53ac02d][c12] |
| Added: second Crunchbase export | notebook 09 | [53ac02d][c12] |
| Added: follow-up questions after the sealed test | notebook 11 | [cdfa512][c14] |
| Added: two leak controls on the real data | notebook 11, `controls.py` | [508678a][c15] |
| Sixth-review fix: the recipe's label held at both ends | notebook 03 | [3c4e2fa][c16] |

All stamps of commit and date are in [RESULTS.md](RESULTS.md); the full diary is in [LOG.md](LOG.md).

## Dataset registry

| Dataset | Match | Licence | Used for |
| --- | --- | --- | --- |
| `crunchbase2013` (`e29f66a87702`) | confirmed; side tables inferred | CC BY 4.0, read on Kaggle; your confirmation is open | every main result |
| `crunchbase_flat` (`75746d027b4c`) | confirmed | unconfirmed (Kaggle says CC0) | the outside check |
| `success923` | see [DATASETS.md](DATASETS.md) | unconfirmed (Kaggle says CC0) | the survivorship demo only |
| `ai_rounds_2021_2026` | see [DATASETS.md](DATASETS.md) | CC BY-NC 4.0 | the descriptive 2021 to 2026 check only |

Every file has a SHA-256 in `data_registry.yaml`, checked before each load. No file is unknown. VCBench is not
present. Data rows were never committed.

## Decomposition

`crunchbase2013`, notebook 03. Every row above the walk-forward row is **leaky** and never a result.

| Step | Gradient boosting | Logistic regression |
| --- | ---: | ---: |
| Public-notebook replication | 0.806 (0.799 to 0.814) | 0.749 (0.740 to 0.758) |
| Leaky features, final-status label, random split | 0.794 (0.783 to 0.806) | 0.667 (0.653 to 0.681) |
| + features as of the cutoff | 0.757 (0.745 to 0.768) | 0.704 (0.689 to 0.716) |
| + 24-month outcome label | 0.765 (0.756 to 0.773) | 0.747 (0.738 to 0.755) |
| + no company in both train and test | 0.750 (0.742 to 0.758) | 0.744 (0.736 to 0.753) |
| Walk-forward in time instead | 0.693 (0.683 to 0.701) | 0.707 (0.698 to 0.716) |

The question changes on the way, so the first and last rows are not the size of the leak. With the question held
fixed on the same companies, boosting loses 35% (31% to 39%) of its skill above chance on the recipe's own label
and 49% (46% to 51%) on the 24-month label. The second is the harsher question, because its leaky features already
include the rounds being predicted.

## Honest results on the development years, 2007 to 2009

`crunchbase2013`, notebook 04, means of three test years.

| Mean over test cutoffs | Base rate | Logistic regression | Gradient boosting | Discrete-time hazard |
| --- | ---: | ---: | ---: | ---: |
| Average precision | 0.340 (0.332 to 0.349) | 0.552 (0.538 to 0.568) | 0.542 (0.527 to 0.557) | 0.553 (0.539 to 0.569) |
| ROC AUC | 0.500 (0.500 to 0.500) | 0.715 (0.706 to 0.724) | 0.705 (0.696 to 0.713) | 0.712 (0.703 to 0.721) |
| Brier score (lower is better) | 0.230 (0.228 to 0.231) | 0.209 (0.206 to 0.212) | 0.214 (0.211 to 0.217) | 0.209 (0.206 to 0.212) |
| Precision at k | 0.340 (0.332 to 0.349) | 0.542 (0.529 to 0.555) | 0.529 (0.516 to 0.541) | 0.540 (0.528 to 0.552) |
| Top-decile lift | 1.000 (1.000 to 1.000) | 1.940 (1.869 to 2.007) | 1.928 (1.858 to 1.995) | 1.942 (1.870 to 2.008) |
| Base rate | 0.340 (0.332 to 0.349) | 0.340 (0.332 to 0.349) | 0.340 (0.332 to 0.349) | 0.340 (0.332 to 0.349) |

## Sealed test, 31 December 2010

`crunchbase2013`, notebook 07, scored once on commit 11345ee: 13,039 companies, 33% with an event.

| Sealed test | Base rate | Logistic regression | Gradient boosting | Discrete-time hazard | Logistic, calibrated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Average precision | 0.328 (0.320 to 0.336) | 0.584 (0.567 to 0.599) | 0.606 (0.589 to 0.622) | 0.579 (0.562 to 0.595) | 0.570 (0.554 to 0.584) |
| ROC AUC | 0.500 (0.500 to 0.500) | 0.741 (0.732 to 0.749) | 0.762 (0.753 to 0.770) | 0.737 (0.727 to 0.745) | 0.740 (0.731 to 0.748) |
| Brier score (lower is better) | 0.222 (0.219 to 0.224) | 0.185 (0.182 to 0.188) | 0.181 (0.178 to 0.184) | 0.187 (0.184 to 0.190) | 0.185 (0.181 to 0.189) |
| Precision at k | 0.328 (0.320 to 0.336) | 0.561 (0.547 to 0.573) | 0.572 (0.558 to 0.584) | 0.556 (0.542 to 0.569) | 0.561 (0.549 to 0.573) |
| Top-decile lift | 1.000 (1.000 to 1.000) | 2.176 (2.097 to 2.262) | 2.212 (2.131 to 2.286) | 2.167 (2.090 to 2.252) | 2.152 (2.072 to 2.228) |
| Base rate | 0.328 (0.320 to 0.336) | 0.328 (0.320 to 0.336) | 0.328 (0.320 to 0.336) | 0.328 (0.320 to 0.336) | 0.328 (0.320 to 0.336) |

- The two conditions fixed in advance: ROC AUC above 0.78, **no**; boosting clearly better than logistic
  regression, **yes** (+0.022 average precision, 0.014 to 0.031).
- 71% of the top tenth had an event. If success were as rare as 1.9%, the same ranking would give about 9%.

## Reviewer verdicts

Separate AI agents did the checking, with their own code. Every FAIL was answered with a fix; the fixes are in [LOG.md](LOG.md).

| Round | Read at | PASS | PASS WITH NOTES | FAIL |
| --- | --- | --- | --- | --- |
| 1 | 790fe48 | | registry; naive replication; survivorship | data card; loader and first run; decomposition |
| 2 | 07fe3f6 | | data card; loader; ladder; calibration; error analysis; features; base rates | decomposition; sealed-test readiness |
| 3 | 39e98c1 | sealed test; then-and-now | earlier fixes; figures; HTML report and tests | result page and README; cards and related work; second export |
| 4 | a6ea56a | | cards; code; notebooks and figures; tests | result page and README |
| 5 | 8bda58e | project rules | cards; new code; figures | result page and README |
| 6 | 82ea099 | model card; within-stage comparison | leak controls | result page, README and info sheet (one shared error) |

The leakage red team got six attacks through on the first version. All six are fixed and stay as tests. The data
auditor found five errors in the data card and twelve traps; both lists are handled in the log.

## Open questions

Asked at the end of the night. All but one were answered later on 23 December; see [QUESTIONS.md](QUESTIONS.md).

1. Which copy of each Kaggle dataset did you download, and do the licences read there hold? Two stay "unconfirmed".
2. The data folder is inside the clone (ignored by git), while the rules ask for a folder outside it. Move it?
3. Is this population rule fine: a company with a "post-IPO" round before the date counts as already public? It
   removes 2 to 5 companies per year and was added after the first development scores had been read.

## Not verified

- **No person has reviewed the study.** The reviewers are AI agents.
- Which Kaggle copies the files are, and whether the uploaders hold the rights. The official snapshot page
  returned 404.
- Sector, country and region are as of 2013. How often they changed cannot be seen in the data.
- Why boosting wins in 2010. Training size is a guess that fits the learning curve; it was not tested on 2010.
- The sealed result rests on one year. It was scored once and not repeated, so its spread between years is unknown.
- Bugs in the shared libraries, and results on other library versions than those in `constraints.txt`. The tests
  run on Windows and Linux; the real-data notebooks ran on Windows only.
- Follow-up analyses in notebook 11 were added after the sealed test had been read. They choose nothing.
- The fixes after the sixth review have not been read by a new reviewer.
- The rewind control does not blank record-creation dates and cannot see a leak made while loading the files. Three
  of four leaks the reviewer planted got past it.
- CI on the last commit. The last reading, two passes, was at 08:17.
- Two slips: commits 53ac02d and 3c4e2fa each had a formatting error, fixed in the commit that followed.

[c1]: https://github.com/spar473/startup-outcomes-ml/commit/7d2a33e7fe8f9a948e410b493937e184ac73f2e6
[c2]: https://github.com/spar473/startup-outcomes-ml/commit/3b72ffd5cae217c268ca6939cb4d81e1b1c5fd01
[c3]: https://github.com/spar473/startup-outcomes-ml/commit/bb76b7b6aa7899b76969601ab6587a36351ce1b8
[c4]: https://github.com/spar473/startup-outcomes-ml/commit/790fe487499efa2a7a23397323ce5ef862f83c78
[c5]: https://github.com/spar473/startup-outcomes-ml/commit/a01414095f16b08b23affcca701b1548c7544ab6
[c6]: https://github.com/spar473/startup-outcomes-ml/commit/07fe3f6d7dded764344d0b5c95b276c9d1be7ca2
[c7]: https://github.com/spar473/startup-outcomes-ml/commit/dfdadd6a8b66b465f09365e26d61d36981a3a3f9
[c8]: https://github.com/spar473/startup-outcomes-ml/commit/9c3cf3bfbcd7ed0ce6651f7aa8a280106806dbe0
[c9]: https://github.com/spar473/startup-outcomes-ml/commit/bef05a4c9c3f4ea1832a96e736fb29d5fb75c4eb
[c10]: https://github.com/spar473/startup-outcomes-ml/commit/11345ee040cce0103f90fbd36635bea5fb19d1de
[c11]: https://github.com/spar473/startup-outcomes-ml/commit/5a971524d4b0293830ccbad5ba9a677a2aff704b
[c12]: https://github.com/spar473/startup-outcomes-ml/commit/53ac02d89730401e9af84ca46953e29e5f5ce9e7
[c13]: https://github.com/spar473/startup-outcomes-ml/commit/82ea0992bcc8827a1f7777bf5461006790ac349c
[c14]: https://github.com/spar473/startup-outcomes-ml/commit/cdfa51271eab0974bba997b8b41fe336a28e66b7
[c15]: https://github.com/spar473/startup-outcomes-ml/commit/508678af48852c1b3facfe647686dee03f38c309
[c16]: https://github.com/spar473/startup-outcomes-ml/commit/3c4e2fa132b3f016054a1329191720731bacfdeb
