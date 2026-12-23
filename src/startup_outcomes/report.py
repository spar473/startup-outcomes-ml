"""Build `docs/RESULTS.md` from the saved results, so no number in it is typed by hand."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .analysis import GROUP_NAMES
from .decompose import path_table, with_interval
from .registry import REPO
from .viz import MODEL_NAMES

RESULTS_DOC = REPO / "docs" / "RESULTS.md"
METRICS = {"average_precision": "Average precision", "roc_auc": "ROC AUC", 
           "brier": "Brier score (lower is better)", "precision_at_k": "Precision at k",
           "top_decile_lift": "Top-decile lift", "base_rate": "Base rate"}
SHORT = {"average_precision": "Average precision", "roc_auc": "ROC AUC", "brier": "Brier score"}
MODELS = MODEL_NAMES | {"calibrated": "Logistic, calibrated",
                        "default_boosting": "Boosting, untuned base features",
                        "default_logistic": "Logistic, untuned base features"}
RUNGS = ["base_rate", "logistic", "boosting", "hazard"]


def markdown(df: pd.DataFrame, first: str = "") -> str:
    """A frame as a Markdown table, index in the first column."""
    head = [first, *map(str, df.columns)]
    rows = [[str(i), *("" if pd.isna(v) else str(v) for v in r)]
            for i, r in zip(df.index, df.to_numpy(), strict=True)]
    align = ["---", *["---:"] * len(df.columns)]
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, align, *rows])


def _wide(records, index: str, columns: str, digits: int = 3) -> pd.DataFrame:
    df = pd.DataFrame(records)
    wide = df.assign(text=with_interval(df, digits)).pivot(index=index, columns=columns, values="text")
    return wide.loc[list(dict.fromkeys(df[index])), list(dict.fromkeys(df[columns]))]


def _source(r: dict) -> str:
    p = r["provenance"]
    ids = ", ".join(f"`{k}` ({v})" for k, v in p["datasets"].items())
    return f"*Dataset {ids}; `{p['source']}`; commit {p['commit']}; {p['date']}.*"


def _scores(records, models) -> str:
    df = pd.DataFrame(records)
    wide = _wide(df[df["model"].isin(models)], "metric", "model")
    wide = wide.loc[[m for m in METRICS if m in wide.index], [m for m in models if m in wide.columns]]
    # The base rate is a property of the test rows, so it is the same for every model.
    return markdown(wide.rename(index=METRICS, columns=MODELS), "Mean over test cutoffs")


def _steps(records) -> str:
    s = pd.DataFrame(records)
    names = [f"{MODELS[a]} minus {MODELS[b]}" for a, b in zip(s["model"], s["than"], strict=True)]
    metric = s["metric"].map(SHORT) if "metric" in s else ["Average precision"] * len(s)
    return markdown(pd.DataFrame({"Metric": list(metric), "Difference": with_interval(s, 4).to_numpy(),
                                  "Clear of zero": s["clear"].map({True: "yes", False: "no"}).to_numpy()},
                                 index=names), "Models")


def _by_year(records) -> str:
    """Boosting minus logistic in each test year."""
    return markdown(_wide(records, "fold", "metric").rename(columns=SHORT), "31 December")


def _gaps(records) -> str:
    g = pd.DataFrame(records).rename(columns={"gap": "estimate"})
    g = g.assign(group=g["group"].map(GROUP_NAMES), year=g["year"] if "year" in g else "Mean")
    return markdown(_wide(g, "group", "year"), "Record group")


def _grid(records) -> pd.DataFrame:
    g = pd.DataFrame(records).query("metric == 'roc_auc' and split == 'random_rows'")
    labels = {"final_status": "Final status", "window": "24 months"}
    sets = {"as_of_cutoff": "features at the cutoff", "same_at_snapshot": "same features, read at the end",
            "snapshot": "the recipe's columns, read at the end"}
    parts = [g[(g["label"] == a) & (g["features"] == b)].assign(row=f"{labels[a]}: {sets[b]}")
             for a in labels for b in sets]
    return _wide(pd.concat(parts), "row", "learner")


def decomposition_section(r: dict) -> str:
    lost = pd.DataFrame(r["skill_lost"])
    share = pd.DataFrame({"Share of skill above chance that is lost": with_interval(lost, 2).to_numpy()},
                         index=lost["from"] + " → " + lost["to"])
    heads = {"boosting": MODEL_NAMES["boosting"], "logistic": MODEL_NAMES["logistic"]}
    return "\n\n".join([
        "## Leakage decomposition", _source(r),
        "The rows above the last one are **leaky**: they are explained, never claimed. ROC AUC.",
        markdown(path_table(r).rename(columns=heads), "Step"),
        *(["**The same question throughout.** The path above also changes the question, and the 24-month "
           "label is easier to rank, which hides part of the loss. Here the label and the rows stay "
           "fixed. The first row is an extreme case, because its features already include the rounds that "
           "the label asks about:",
           markdown(path_table(r, path="same_question").rename(columns=heads), "Step")]
          if "same_question" in r else []),
        "A negative share means that the honest score is the higher one.", markdown(share, "From → to"),
        "The same steps in average precision. The label step changes the base rate, so compare only rows "
        "with the same label.",
        markdown(path_table(r, "average_precision").rename(columns=heads), "Step"),
        *(["Boosting minus logistic, ROC AUC, at each step:",
           markdown(pd.DataFrame({"Lead": with_interval(pd.DataFrame(r["boosting_lead"])).to_numpy()},
                                 index=[x["step"] for x in r["boosting_lead"]]), "Step"),
           "The same under walk-forward, by test year:", _by_year(r["boosting_lead_by_year"])]
          if "boosting_lead" in r else []),
        "Every combination of features and label, random split, ROC AUC. The recipe's columns are not the "
        "study's features, so compare the first two rows of each label to see what reading late adds:",
        markdown(_grid(r["grid"]).rename(columns=heads), "Label and features"),
        "Controls, as differences in ROC AUC:",
        markdown(_wide(r["controls"], "difference", "learner").rename(columns=heads), "Difference"),
        "Average ROC AUC lost to each fix over every order of applying them (Shapley values; negative means "
        "the score rose):", markdown(_wide(r["shapley"], "fix", "learner").rename(columns=heads), "Fix"),
    ])


def ladder_section(r: dict) -> str:
    m = pd.DataFrame(r["metrics"])
    folds = m[(m["metric"] == "average_precision")]
    folds = folds.assign(fold=[f[:4] if f != "mean" else "Mean" for f in folds["fold"]])
    trials = pd.DataFrame(r["feature_trials"])
    trials["group"] = trials["group"].str.replace("_", " ").str.capitalize()
    return "\n\n".join([
        "## Honest model ladder (development folds)", _source(r),
        _scores(m[m["fold"] == "mean"], RUNGS), "Average precision by test cutoff:",
        markdown(_wide(folds, "fold", "model")[RUNGS].rename(columns=MODELS), "31 December"),
        "Paired differences between models:", _steps(r["steps"]),
        *(["Boosting minus logistic, by test year. The ranking is not stable:",
           _by_year(r["boosting_minus_logistic"])] if "boosting_minus_logistic" in r else []),
        "Change in average precision when one group of features is added to the base set:",
        markdown(_wide(trials, "group", "model", 4).rename(columns=MODELS), "Group"),
    ])


def calibration_section(r: dict) -> str:
    y = pd.DataFrame(r["by_year"]).set_index("test year").round(3)
    rare = pd.DataFrame(r["at_1.9_percent"]).set_index("test year")
    return "\n\n".join([
        "## Calibration (development folds, logistic regression)", _source(r),
        "A gap is the average distance between predicted and observed within ten bins of scores.",
        markdown(y.rename(columns=str.capitalize), "Test cutoff"),
        "Change after isotonic calibration:",
        markdown(pd.DataFrame({"Change": with_interval(pd.DataFrame(r["change"]), 4).to_numpy()},
                              index=[METRICS[c["metric"]] for c in r["change"]]), "Metric"),
        "Precision of the top tenth of scores, and the same scores restated for a 1.9% base rate:",
        markdown(rare[["observed_precision", "restated_precision"]].map("{:.1%}".format).rename(
            columns={"observed_precision": "Observed", "restated_precision": "At 1.9%"}), "Test cutoff"),
    ])


def _track_record(records) -> str:
    t = pd.DataFrame(records)
    t["row"] = t["year"].astype(str) + ", " + t["companies"] + t["n"].map(" (n = {:,})".format)
    t["history"] = t["history"].map({"dated": "Investments dated before the cutoff (as used)",
                                     "recorded": "Only investments on file at the cutoff"})
    return ("Gain in average precision from the investor track record, by how much of the history may be "
            "used at test time:\n\n" + markdown(_wide(t, "row", "history", 4), "Test cutoff"))


def robustness_section(r: dict) -> str:
    rec = pd.DataFrame(r["records"])
    rec["group"] = rec["group"].map(GROUP_NAMES) + rec["n"].map(" (n = {:,})".format)
    sens = pd.DataFrame(r["sensitivity"])
    return "\n\n".join([
        "## Robustness (development folds, logistic regression)", _source(r),
        "By what was on file at the cutoff:",
        markdown(_wide(rec, "group", "metric").rename(columns=METRICS), "Record group"),
        "ROC AUC of each group minus that of everyone:",
        _gaps(r["record_gaps"]),
        "One choice changed at a time:",
        markdown(_wide(sens, "variant", "metric").rename(columns=METRICS), "Variant"),
        "\\* Uses final status, so it bounds a problem and is not point in time.",
        *([_track_record(r["track_record_check"])] if "track_record_check" in r else []),
    ])


def naive_section(naive: dict, surv: dict) -> str:
    t = pd.DataFrame(naive["table"])
    t = t[t["metric"].isin(["roc_auc", "average_precision", "accuracy", "base_rate"])]
    label = {"all": "failure = everyone else", "resolved": "failure = closed only"}
    t["row"] = t["model"].str.replace("_", " ").str.capitalize() + ", " + t["variant"].map(label)
    luck = naive["split_luck"]
    s = pd.DataFrame(surv["table"])
    names = {"success923": "The 923-company file", "resolved": "Other companies with a known ending",
             "all_funded": "All other funded companies"}
    s["population"] = s["population"].map(names) + s["n"].map(" (n = {:,})".format)
    cols = METRICS | {"accuracy": "Accuracy", "precision": "Precision"}
    return "\n\n".join([
        "## Naive replication (leaky, not a result)", _source(naive),
        markdown(_wide(t, "row", "metric").rename(columns=cols), "Model and label"),
        f"Boosting ROC AUC over ten random 80/20 splits: {luck['min']:.3f} to {luck['max']:.3f}, "
        f"mean {luck['mean']:.3f}.",
        "## Survivorship demo (leaky, not a result)", _source(surv),
        "One model trained on the 923-company file, which leaves out operating companies:",
        markdown(_wide(s, "population", "metric").rename(columns=cols), "Scored on"),
    ])


def sealed_section(r: dict) -> str:
    g = pd.DataFrame(r["record_groups"])
    g["group"] = g["group"].map(GROUP_NAMES) + g["n"].map(" (n = {:,})".format)
    rare = r["at_market_base_rate"]
    rerun = f" **Re-run after a bug fix: {r['bugfix_rerun']}**" if r.get("bugfix_rerun") else ""
    return "\n\n".join([
        "## Sealed test: 31 December 2010, scored once", _source(r) + rerun,
        f"{r['n']:,} companies at risk, {r['positives']:,} with an event. Trained on cutoffs "
        f"{r['train_cutoffs'][0][:4]} to {r['train_cutoffs'][-1][:4]}. *The* model is "
        f"{MODELS[r['final_model']].lower()}.",
        _scores(r["metrics"], [*RUNGS, "calibrated"]).replace("Mean over test cutoffs", "Sealed test"),
        "The two untuned models of the decomposition:",
        _scores(r["metrics"], ["default_boosting", "default_logistic"]).replace(
            "Mean over test cutoffs", "Sealed test"),
        "Paired differences between models:", _steps(r["steps"]), "By what was on file at the cutoff:",
        markdown(_wide(g, "group", "metric").rename(columns=METRICS), "Record group"),
        "ROC AUC of each group minus that of everyone:", _gaps(r["record_gaps"]),
        f"Precision of the top tenth of scores: {rare['observed_precision']:.1%}. Restated for a 1.9% base "
        f"rate: {rare['restated_precision']:.1%}.",
    ])


def _lost_on_sealed(sealed: dict, decomposition: dict) -> str:
    """How much of the leaky score is gone, with a cautious interval from the ends of the two intervals."""
    path = pd.DataFrame(decomposition["path"]).query("metric == 'roc_auc' and order == 0")
    a = path.set_index("learner").loc["boosting"]
    m = pd.DataFrame(sealed["metrics"]).query("metric == 'roc_auc'").set_index("model")
    rows = {}
    for name in ("default_boosting", "logistic"):
        b = m.loc[name]
        rows[MODELS[name]] = (f"{b['estimate']:.3f}", *(1 - (x - 0.5) / (y - 0.5) for x, y in (
            (b["estimate"], a["estimate"]), (b["hi"], a["lo"]), (b["lo"], a["hi"]))))
    table = pd.DataFrame({k: [v[0], f"{v[1]:.0%} ({v[2]:.0%} to {v[3]:.0%})"] for k, v in rows.items()},
                         index=["Sealed ROC AUC", "Lower skill above chance"]).T
    return (f"Drop from the leaky replication (boosting, {a['estimate']:.3f}). **This is not a clean size of "
            "the leak:** the replication asks another question of other companies, and no leaky score exists "
            "for 2010. The interval takes the widest combination of the two:\n\n"
            + markdown(table, "Sealed model"))


def flat_section(r: dict) -> str:
    def auc(records):
        d = pd.DataFrame(records)
        return d[(d["metric"] == "roc_auc") & (d["model"] != "base_rate")]

    honest, leak = auc(r["honest"]), auc(r["with_types_seen"])
    rows = pd.concat([auc(r["naive"]).assign(row="Leaky recipe: totals, final status, random folds"),
                      honest.assign(row="No later rounds used, " + honest["unknown"]),
                      leak.assign(row="Leaky: round types seen by 2014 added, " + leak["unknown"]),
                      *([auc(r["blanks"]).assign(row=lambda d: "Unknown rows dropped, " + d["version"])]
                        if "blanks" in r else [])])
    counts = pd.DataFrame(r["label_counts"]).set_index("year").loc[r["test_years"]]
    unknown = counts["unknown"].sum() / counts.to_numpy().sum()
    return "\n\n".join([
        "## Outside check: a second Crunchbase export", _source(r),
        "On the day of the first round, will the company raise again within 24 months? ROC AUC, test years "
        f"{min(r['test_years'])} to {max(r['test_years'])}. For {unknown:.0%} of these companies the file "
        "does not say. Market, place and founding date are as the file states them in 2014, so a blank is "
        "probably hindsight.", markdown(_wide(rows, "row", "model").rename(columns=MODELS), "Version")])


def then_section(r: dict) -> str:
    periods = {"gaps_2008_13": "2008 to 2013, all sectors", "gaps_2021_26": "2021 to 2026, AI in the news"}
    both = pd.concat([pd.DataFrame(r[k]).assign(period=name) for k, name in periods.items()])
    return "\n\n".join([
        "## Then and now (descriptive only)", _source(r),
        "Share of rounds followed by another within 24 months, Kaplan-Meier. The periods, sectors and ways "
        "of collecting differ, so the cause of a gap cannot be read from this. The recent file is by "
        "Fliar BI (CC BY-NC 4.0, DOI 10.17632/p53tv2j78f.1).",
        markdown(_wide(both.rename(columns={"rate": "estimate"}), "stage", "period"), "Stage of the round")])


def controls_part(r: dict, names: dict) -> list[str]:
    d = pd.DataFrame(r["rewind"]).set_index("cutoff")
    t = pd.DataFrame({"Companies": d["companies"].map("{:,}".format), "Features": d["features"].astype(str),
                      "Values changed": d["values_changed"].astype(str),
                      "Companies changed if read at the end":
                          d["companies_changed_at_the_end"].map("{:.0%}".format)})
    s = pd.DataFrame(r["shuffled_labels"])
    s = pd.DataFrame({"ROC AUC": with_interval(s).to_numpy()}, index=[names.get(m, m) for m in s["model"]])
    return ["Control: features rebuilt after deleting everything dated on or after the cutoff:",
            markdown(t, "Cutoff"), "Control: trained on shuffled labels (mean of 2007 to 2009; middle 95% of "
            "shuffles; 0.5 = nothing learned):", markdown(s, "Model")]


def spread_part(records: list[dict]) -> list[str]:
    d = pd.DataFrame(records)
    names = {"leaky": "Leaky first bar, other random splits",
             "honest": "Honest last bar, resampled training companies", "lost": "Share of skill lost"}
    d["what"] = pd.Categorical(d["what"].map(names), list(names.values()), ordered=True)
    return [f"The fixed-question comparison fitted {int(d['refits'].max())} times again (ROC AUC, middle 95% "
            "of refits, same test companies). Resampled training sets hold fewer different companies, so the "
            "honest scores sit a little lower than the published ones:",
            markdown(_wide(d, "what", "learner").rename(columns=str.capitalize), "Refitted")]


def within_part(r: dict, names: dict) -> list[str]:
    out = []
    heads = {"within_groups": "Development folds", "within_groups_sealed": "Saved sealed predictions"}
    for key, head in heads.items():
        d, lead = pd.DataFrame(r[key]["scores"]), pd.DataFrame(r[key]["lead"])
        base = d[d["metric"] == "base_rate"].drop_duplicates("group").set_index("group")["estimate"]
        d = d[d["metric"] == "roc_auc"]
        d = d.assign(model=d["model"].map(lambda m: names.get(m, m)),
                     group=[f"{x.group} (n = {x.n:,}, {base[x.group]:.0%} with an event)"
                            for x in d[["group", "n"]].itertuples()])
        out += [f"{head}, ROC AUC inside each group (private equity left out, too few events):",
                markdown(_wide(d, "group", "model"), "Companies"),
                "Lead of logistic regression over each rule, paired:",
                markdown(_wide(lead, "group", "than"), "Companies")]
    return out


def midyear_part(m: dict, table) -> list[str]:
    lost = pd.DataFrame(m["skill_lost"])
    shares = "; ".join(f"{r.learner} {r.estimate:.0%} ({r.lo:.0%} to {r.hi:.0%})" for r in lost.itertuples())
    return [f"The fixed-question comparison on 30 June instead of 31 December ({m['n']:,} rows, 2007 to "
            f"2009; default settings). Share of skill above chance that is lost: {shares}.",
            table(m["scores"], ["model"], "Model")]


def followup_section(r: dict) -> str:
    names = MODELS | {"trained_on_exits": "Logistic regression, trained on exits"}

    def table(records, columns, first, keep=("average_precision", "roc_auc", "top_decile_lift")):
        d = pd.DataFrame(records)
        d = d[d["metric"].isin(keep)].assign(model=lambda x: x["model"].map(lambda m: names.get(m, m)))
        d["row"] = d[columns].agg(": ".join, axis=1)
        return markdown(_wide(d, "row", "metric").rename(columns=METRICS), first)

    curve = pd.DataFrame(r["learning_curve"])
    curve["rows"] = curve["rows"].map("{:,}".format)
    curve["model"] = curve["model"].map(lambda m: names.get(m, m.capitalize()))
    sealed = pd.DataFrame(r["sealed_extras"])
    sealed["companies"] += sealed["n"].map(" (n = {:,})".format)
    return "\n\n".join([
        "## Follow-up questions, asked after the sealed test", _source(r),
        "Nothing here changed the model or the sealed result.",
        "Development folds, model against sorting by one column:", table(r["rules"], ["model"], "Score"),
        "Development folds, each half of the label:",
        table(r["by_outcome"], ["outcome", "model"], "Judged on"),
        *(["Lead over sorting by total raised, on the same rows:", table(
            r["lead_by_outcome"], ["outcome", "model"], "Judged on")] if "lead_by_outcome" in r else []),
        f"ROC AUC on {r['learning_curve_test_year']} by number of training rows (default settings; the range "
        "is the middle 95% of random training sets, and the last row has only one):",
        markdown(_wide(curve, "rows", "model"), "Training rows"),
        *(midyear_part(r["midyear"], table) if "midyear" in r else []),
        *(spread_part(r["refit_spread"]) if "refit_spread" in r else []),
        *(controls_part(r, names) if "rewind" in r else []),
        *(within_part(r, names) if "within_groups" in r else []),
        "The saved sealed predictions, described further. No model was fitted:",
        table(sealed, ["companies", "model"], "Companies and score",
              ("average_precision", "roc_auc", "top_decile_lift", "base_rate"))])


def challenger_section(r: dict) -> str:
    m = pd.DataFrame(r["metrics"])
    m = m[(m["fold"] == "mean") & (m["metric"] != "base_rate")]
    order = [x for x in MODEL_NAMES if x in set(m["model"])]
    leads = pd.DataFrame(r["leads"])
    leads["row"] = leads["model"].map(MODEL_NAMES) + " − " + leads["than"].map(MODEL_NAMES).str.lower()
    seeds = pd.DataFrame(r["seeds"]).groupby("model", sort=False)["ap"].agg(["first", "mean", "min", "max"])
    seeds = pd.DataFrame({"Seed used above": seeds["first"].map("{:.3f}".format),
                          "Mean": seeds["mean"].map("{:.3f}".format),
                          "Lowest": seeds["min"].map("{:.3f}".format),
                          "Highest": seeds["max"].map("{:.3f}".format)}).rename(index=MODEL_NAMES)
    by_year = _wide(leads[leads["metric"] == "average_precision"], "row", "fold")
    mean = _wide(leads[leads["fold"] == "Mean"], "row", "metric")
    scores = _wide(m, "metric", "model")[order].rename(columns=MODEL_NAMES, index=METRICS)
    return "\n\n".join([
        "## Two newer models (development folds, after the sealed test)", _source(r),
        "They choose nothing: the sealed year had been read, so it cannot judge them.",
        markdown(scores, "Mean of three years"),
        "Paired difference in average precision, by test year:", markdown(by_year, "Difference"),
        "The same on average, for every metric (for the Brier score, below zero is better):",
        markdown(mean.rename(columns=METRICS), "Difference"),
        "Mean average precision of the three years, over five random seeds:", markdown(seeds, "Model")])


def records_section(r: dict) -> str:
    """Both learners inside each record group, then each test year on its own."""
    names = {"everyone": "Everyone"} | GROUP_NAMES
    out = ["## Records on file at the time (both models, after the sealed test)", _source(r),
           "The three groups fixed in the evaluation plan. Compare ROC AUC between groups; average precision "
           "moves with the share that had an event, given in the last column."]
    heads = {"development": "Development folds, mean of 2007 to 2009. The models of the ladder above, fitted "
                            "again with the same scores:",
             "sealed": "Sealed year 2010. Re-slice of the sealed run, no refit:"}
    for key, head in heads.items():
        d = pd.DataFrame(r[key]["scores"])
        d["row"] = [f"{names[x.group]} (n = {x.n:,}): {MODELS[x.model].lower()}" for x in
                    d[["group", "n", "model"]].itertuples()]
        gap = pd.DataFrame(r[key]["gaps"]).rename(columns={"gap": "estimate"})
        gap["group"], gap["model"] = gap["group"].map(GROUP_NAMES), gap["model"].map(MODELS)
        table = _wide(d, "row", "metric")[["roc_auc", "average_precision", "top_decile_lift", "base_rate"]]
        out += [head, markdown(table.rename(columns=METRICS), "Record group and model"),
                "ROC AUC of each group minus that of everyone:",
                markdown(_wide(gap, "group", "model"), "Record group")]
    y = pd.DataFrame(r["by_year"])
    y["model"] = y["model"].map(MODELS)
    return "\n\n".join([*out, "ROC AUC of the tuned models in each test year (2010 is the sealed test), from "
                        "`ladder.json` and `sealed_test.json`:", markdown(_wide(y, "year", "model"), "Year")])


def base_rate_section(r: dict) -> str:
    d = pd.DataFrame(r["by_stage"]).dropna(subset="rate")
    counts = d["rows"].map(" ({:,} company-years, ".format) + d["companies"].map("{:,} companies)".format)
    d["stage"] = d["stage"] + counts
    d["text"] = with_interval(d, value="rate")
    text = d.pivot(index="stage", columns="outcome", values="text")
    text = text.loc[list(dict.fromkeys(d["stage"])), ["new_round", "exit"]]
    return "\n\n".join([
        "## Base rates by stage: US-heavy Crunchbase data, outside view only", _source(r),
        markdown(text.rename(columns={"new_round": "New round in 24 months",
                                      "exit": "Acquired or listed in 24 months"}), "Highest stage so far"),
        "Rates are per company-year: a company at risk in all three years counts three times. The intervals "
        "allow for that.",
    ])


def build(results: Path) -> str:
    """The whole document from the JSON files in one folder. Sections without a result are left out."""
    def load(name):
        path = results / f"{name}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    parts = [
        "# Results", "Generated by `startup-outcomes report` from `docs/results/*.json`. Do not edit by "
        "hand. The one-page reading of these tables is [RESULT.md](RESULT.md).",
        "Numbers in brackets are 95% intervals from resampling test companies 1,000 times. They do not cover "
        "refitting the model or differences between calendar years.",
    ]
    for name, section in {"sealed_test": sealed_section, "decomposition": decomposition_section,
                          "ladder": ladder_section, "calibration": calibration_section,
                          "analysis": robustness_section, "base_rates": base_rate_section,
                          "followup": followup_section, "flat_check": flat_section,
                          "challengers": challenger_section, "record_groups": records_section,
                          "then_and_now": then_section}.items():
        if (r := load(name)) is not None:
            parts.append(section(r))
            if name == "sealed_test" and load("decomposition"):
                parts.append(_lost_on_sealed(r, load("decomposition")))
    if load("naive") and load("survivorship"):
        parts.append(naive_section(load("naive"), load("survivorship")))
    parts.append("Data credit: Crunchbase 2013 Snapshot © 2013 (CC-BY).")
    return "\n\n".join(parts) + "\n"


def write(results: Path = REPO / "docs" / "results", out: Path = RESULTS_DOC) -> Path:
    out.write_text(build(results), encoding="utf-8", newline="\n")
    return out
