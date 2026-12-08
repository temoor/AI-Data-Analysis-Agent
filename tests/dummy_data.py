"""Synthetic questionnaire data with a known population model."""

import numpy as np
import pandas as pd

ITEMS = {
    "Tangibility": ["TAN1", "TAN2", "TAN3"],
    "Reliability": ["REL1", "REL2", "REL3"],
    "Responsiveness": ["RES1", "RES2", "RES3"],
    "Trust": ["TR1", "TR2", "TR3", "TR4"],
    "Satisfaction": ["SAT1", "SAT2", "SAT3"],
    "Loyalty": ["LOY1", "LOY2", "LOY3"],
}
REVERSE_ITEM = "TR4"


def make_survey(n=300, seed=7, with_issues=True):
    """
    Population model (standardised):
        Service_Quality -> Trust .5, Service_Quality -> Satisfaction .4,
        Trust -> Satisfaction .3, Satisfaction -> Loyalty .6,
        Trust -> Loyalty 0 (true null effect).
    Service_Quality is a reflective HOC of Tangibility, Reliability,
    Responsiveness. TR4 is reverse-worded.
    """
    rng = np.random.default_rng(seed)
    sq = rng.normal(size=n)
    dims = {
        "TAN": .8 * sq + .6 * rng.normal(size=n),
        "REL": .85 * sq + .53 * rng.normal(size=n),
        "RES": .75 * sq + .66 * rng.normal(size=n),
    }
    tr = .5 * sq + np.sqrt(.75) * rng.normal(size=n)
    sat = .4 * sq + .3 * tr
    sat = sat + np.sqrt(1 - sat.var()) * rng.normal(size=n)
    loy = .6 * sat
    loy = loy + np.sqrt(1 - loy.var()) * rng.normal(size=n)

    def likert(latent, lam=.82):
        x = lam * latent + np.sqrt(1 - lam ** 2) * rng.normal(size=n)
        return np.clip(np.round(3 + 1.1 * x), 1, 5).astype(float)

    data = {
        "Respondent_ID": np.arange(1, n + 1),
        "Gender": rng.choice(["Male", "Female"], n),
        "Age": rng.integers(18, 65, n),
    }
    for prefix, latent in dims.items():
        for j in range(1, 4):
            data[f"{prefix}{j}"] = likert(latent)
    for j in range(1, 5):
        data[f"TR{j}"] = likert(tr, .8)
    data[REVERSE_ITEM] = 6 - data[REVERSE_ITEM]
    for j in range(1, 4):
        data[f"SAT{j}"] = likert(sat, .85)
    for j in range(1, 4):
        data[f"LOY{j}"] = likert(loy, .8)
    df = pd.DataFrame(data)
    if with_issues:
        for column in ["TAN2", "TR1", "SAT3", "LOY2"]:
            df.loc[rng.choice(n, 6, replace=False), column] = np.nan
        df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    return df


def structure_sheet():
    rows = []
    for dim in ["Tangibility", "Reliability", "Responsiveness"]:
        for item in ITEMS[dim]:
            rows.append(["Service_Quality", dim, "Reflective", item])
    return pd.DataFrame(rows, columns=["Higher_Order_Construct", "Dimension", "Measurement_Type", "Indicator"])


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "dummy_survey.xlsx"
    with pd.ExcelWriter(target) as writer:
        make_survey().to_excel(writer, sheet_name="Questionnaire_Data", index=False)
        structure_sheet().to_excel(writer, sheet_name="PLS_SEM_Structure", index=False)
    print("written", target)
