import pandas as pd
import numpy as np
import math

demo = np.array([["AAPL", "100", "150.0", "Stock"],  #Ticker, Shares, Price, Asset Type
                 ["BUND", "200", "165.0", "Bond"],
                 ["T-NOTE", "45", "130.25", "Bond"]])

goal = np.array([["13", "365", "5"],              #Return Goal (%), Time Horizon (days), Risk Tolerance (1-10)
                 ["10", "180", "4"],
                 ["18", "7300", "4"]])

EXPECTED_RETURNS = {"Stock": 0.07, "Bond": 0.02}
RISK_WEIGHTS = {"Stock": 0.70, "Bond": 0.30}
R_RANGE = 0.20
R_FLOOR = 0.02
R_HI = 0.40
W_R, W_M, W_U = 0.40, 0.20, 0.40
K_M, X0_M = 5.0, 1.0
K_U, X0_U = 5.0, 0.5

def clip(x, a=0.0, b=1.0):
    return max(a, min(float(x), b))

def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))

def portfolio_df(demo_array):
    df = pd.DataFrame(demo_array, columns=["TICKER/ISIN", "SHARES", "PRICE", "ASSET TYPE"])
    df["SHARES"] = pd.to_numeric(df["SHARES"])
    df["PRICE"] = pd.to_numeric(df["PRICE"])
    df["TOTAL VALUE"] = df["SHARES"] * df["PRICE"]
    print("\nDEBUG - Portafoglio attuale:")
    print(df.to_string(index=False))
    _sanity_checks(df)
    return df

def _sanity_checks(df):
    assert (df["SHARES"] >= 0).all(), "Negative shares"
    assert (df["PRICE"] >= 0).all(), "Negative price"
    assert (df["ASSET TYPE"].isin(["Stock","Bond"])).all(), "Unknown asset type"

def calculate_portfolio_value(demo_array):
    df = portfolio_df(demo_array)
    return df["TOTAL VALUE"].sum()

def calculate_asset_allocation(demo_array):
    df = portfolio_df(demo_array)
    alloc_value = df.groupby("ASSET TYPE")["TOTAL VALUE"].sum()
    alloc = (alloc_value / alloc_value.sum()) * 100.0
    assert abs(alloc.sum() - 100) < 1e-6, f"Alloc doesn't sum to 100: {alloc.sum()}"
    return alloc

def calculate_portfolio_expected_return(demo_array, expected_returns=EXPECTED_RETURNS):
    df = portfolio_df(demo_array)
    total = df["TOTAL VALUE"].sum()
    if total == 0:
        return 0.0
    df["ASSET_EXP_RET"] = df["ASSET TYPE"].map(lambda t: expected_returns.get(t, 0.0))
    df["WEIGHT"] = df["TOTAL VALUE"] / total
    r_exp = (df["WEIGHT"] * df["ASSET_EXP_RET"]).sum()
    return float(r_exp)

def calculate_portfolio_risk_score(demo_array, risk_weights=RISK_WEIGHTS):
    df = portfolio_df(demo_array)
    total = df["TOTAL VALUE"].sum()
    if total == 0:
        return 0.0
    df["RW"] = df["ASSET TYPE"].map(lambda t: risk_weights.get(t, 0.0))
    df["WEIGHT"] = df["TOTAL VALUE"] / total
    raw = (df["WEIGHT"] * df["RW"]).sum()
    max_w = max(risk_weights.values()) if len(risk_weights) else 1.0
    R = raw / max_w if max_w > 0 else 0.0
    return float(clip(R, 0.0, 1.0))

def goals_df(goal_array):
    df = pd.DataFrame(goal_array, columns=["RETURN GOAL (%)", "TIME HORIZON (DAYS)", "RISK TOLERANCE (1-10)"])
    df["RETURN GOAL (%)"] = pd.to_numeric(df["RETURN GOAL (%)"])
    df["TIME HORIZON (DAYS)"] = pd.to_numeric(df["TIME HORIZON (DAYS)"])
    df["RISK TOLERANCE (1-10)"] = pd.to_numeric(df["RISK TOLERANCE (1-10)"])
    return df

def annual_required_return_cagr(return_pct: float, days: float) -> float:
    return (1.0 + return_pct/100.0) ** (365.0 / float(days)) - 1.0

def classify_score(x: float) -> str:
    if x < 0.25: return "Low"
    if x < 0.50: return "Medium"
    if x < 0.75: return "High"
    return "Extreme"

def evaluate_goals(goal_array,
                   r_exp_portfolio: float,
                   R_portfolio: float,
                   r_range=R_RANGE,
                   r_floor=R_FLOOR,
                   r_hi=R_HI,
                   wR=W_R, wM=W_M, wU=W_U,
                   kM=K_M, x0M=X0_M,
                   kU=K_U, x0U=X0_U):
    df = goals_df(goal_array).copy()
    df["r_req"] = df.apply(lambda r: annual_required_return_cagr(r["RETURN GOAL (%)"], r["TIME HORIZON (DAYS)"]), axis=1)
    gap = df["r_req"] - r_exp_portfolio
    g = gap / r_range
    tol = (df["RISK TOLERANCE (1-10)"] - 1) / 9.0
    tol = tol.clip(lower=0.0, upper=1.0)
    df["M_linear"] = (g.apply(lambda x: clip(x, 0.0, 1.0)) * (1 - 0.5*tol))
    df["M_sig"] = (g.apply(lambda x: sigmoid(kM * (x - x0M))) * (1 - 0.5*tol))
    u_raw = (df["r_req"] - r_floor) / (r_hi - r_floor)
    df["U_linear"] = u_raw.apply(lambda x: clip(x, 0.0, 1.0))
    df["U_sig"] = u_raw.apply(lambda x: sigmoid(kU * (x - x0U)))
    wR_eff = wR * (0.5 + 0.5*tol)
    wM_eff = wM * (1.0 - 0.3*tol)
    wU_eff = pd.Series([wU] * len(df), index=df.index)
    wsum = wR_eff + wM_eff + wU_eff
    wR_n, wM_n, wU_n = wR_eff/wsum, wM_eff/wsum, wU_eff/wsum
    df["Score_linear"] = wR_n * R_portfolio + wM_n * df["M_linear"] + wU_n * df["U_linear"]
    df["Score_sig"] = wR_n * R_portfolio + wM_n * df["M_sig"] + wU_n * df["U_sig"]
    df["Class_linear"] = df["Score_linear"].apply(classify_score)
    df["Class_sig"] = df["Score_sig"].apply(classify_score)
    df["r_req_%"] = (df["r_req"] * 100).round(2)
    df["r_exp_ptf_%"] = round(r_exp_portfolio * 100, 2)
    df["R_portfolio"] = round(R_portfolio, 3)
    cols = [
        "RETURN GOAL (%)","TIME HORIZON (DAYS)","RISK TOLERANCE (1-10)",
        "r_req","r_req_%","r_exp_ptf_%","R_portfolio",
        "M_linear","U_linear","Score_linear","Class_linear",
        "M_sig","U_sig","Score_sig","Class_sig"
    ]
    return df[cols]

def calculate_expected_yreturn(goal):
    df = goals_df(goal)
    df["EXPECTED YIELD (%)"] = df.apply(
        lambda r: annual_required_return_cagr(r["RETURN GOAL (%)"], r["TIME HORIZON (DAYS)"]) * 100, axis=1
    )
    return df

def calculate_M_Linear(goal, r_exp_portfolio, r_range=R_RANGE):
    df = goals_df(goal)
    df["r_req"] = df.apply(lambda r: annual_required_return_cagr(r["RETURN GOAL (%)"], r["TIME HORIZON (DAYS)"]), axis=1)
    df["M Linear"] = ((df["r_req"] - r_exp_portfolio) / r_range).apply(lambda x: clip(x, 0.0, 1.0))
    return df[["RETURN GOAL (%)","TIME HORIZON (DAYS)","M Linear"]]

def goal_risk_assessment(goal_array, r_exp_portfolio, r_hi=R_HI):
    df = goals_df(goal_array)
    assessments = []
    for _, row in df.iterrows():
        r_req = annual_required_return_cagr(row["RETURN GOAL (%)"], row["TIME HORIZON (DAYS)"])
        if r_req >= r_hi:
            assessments.append("Extremely ambitious (r_req ≥ r_hi).")
        elif r_req > r_exp_portfolio:
            assessments.append("Ambitious target (r_req > r_exp del portafoglio).")
        else:
            assessments.append("Consistent or prudent target (r_req ≤ r_exp).")
    df["ASSESSMENT"] = assessments
    return df[["RETURN GOAL (%)","TIME HORIZON (DAYS)","ASSESSMENT"]]

def main():
    print("Hello from ptf-riskrating!")
    tot = calculate_portfolio_value(demo)
    alloc = calculate_asset_allocation(demo)
    r_exp_ptf = calculate_portfolio_expected_return(demo, EXPECTED_RETURNS)
    R_ptf = calculate_portfolio_risk_score(demo, RISK_WEIGHTS)
    print(f"\nPortfolio value: {tot:,.2f}")
    print("\nAsset allocation (%) by type:")
    print((alloc.round(2).astype(str) + "%"))
    print(f"\nExpected portfolio return (CAGR): {r_exp_ptf*100:.2f}% per annum")
    print(f"Estimated portfolio risk (R 0..1): {R_ptf:.3f}")
    eval_df = evaluate_goals(goal, r_exp_portfolio=r_exp_ptf, R_portfolio=R_ptf,
                             r_range=R_RANGE, r_floor=R_FLOOR, r_hi=R_HI,
                             wR=W_R, wM=W_M, wU=W_U, kM=K_M, x0M=X0_M, kU=K_U, x0U=X0_U)
    print("\nGoal evaluation:")
    with pd.option_context('display.max_columns', None):
        print(eval_df.round({
            "r_req":4, "r_req_%":2,
            "M_linear":2,"U_linear":2,"Score_linear":2,
            "M_sig":2,"U_sig":2,"Score_sig":2
        }))
    print("\nTextual assessment:")
    print(goal_risk_assessment(goal, r_exp_portfolio=r_exp_ptf, r_hi=R_HI))

if __name__ == "__main__":
    main()
