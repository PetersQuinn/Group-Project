import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_param_ranges(csv_path: str, sep: str = ",") -> pd.DataFrame:
    """
    reads in our assumptions table and keeps the central/low/high values.
    this is the main source of truth for the monte carlo.
    """
    df = pd.read_csv(csv_path, sep=sep)
    df["Variable_name"] = df["Variable_name"].astype(str).str.strip()
    df = df.set_index("Variable_name")
    # just in case: make sure these are numeric
    for col in ["central_value", "low_sens", "high_sens"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def sample_params(df: pd.DataFrame) -> dict:
    """
    takes the parameter table and does one random draw for every variable,
    using a triangular distribution between low/central/high.
    """
    params = {}
    for name, row in df.iterrows():
        c = row["central_value"]
        lo = row["low_sens"]
        hi = row["high_sens"]

        # if we don't have a valid range, just use the central value
        if pd.isna(lo) or pd.isna(hi) or (lo == hi == c):
            params[name] = float(c)
        else:
            params[name] = float(np.random.triangular(lo, c, hi))
    return params


def annuity_factor(rate: float, n: int) -> float:
    """
    standard level annuity factor; we use this when we don't want to mess with growth.
    """
    if rate == 0:
        return float(n)
    return (1 - (1 + rate) ** (-n)) / rate


def annuity_factor_growing(rate: float, growth: float, n: int) -> float:
    """
    present value factor for a cash flow that grows at 'growth' each year.
    this is the classic growing annuity.
    """
    # if growth is basically zero or weird relative to rate, just drop back to flat
    if abs(growth) < 1e-6 or growth >= rate:
        return annuity_factor(rate, n)

    ratio = (1 + growth) / (1 + rate)
    return (1 - ratio**n) / (rate - growth)


def compute_npv_per_rebate(
    params: dict,
    tech: str,
    water_price_growth: float,
    sic_climate_factor: float = 1.0,
) -> dict:
    """
    core economics for a single rebate for HET or SIC.
    this is where we fold in:
    - discount rate
    - water + energy value
    - rebound factor (performance uncertainty)
    - water price growth over time (escalation)
    - climate factor on SIC (extra outdoor/climate variability)
    """
    r = float(params["Discount_rate"])

    water_val = float(params["Water_value_full_circuit_per_kgallon"])
    energy_val = float(params["Energy_savings_value_per_kgallon"])
    value_per_kgallon = water_val + energy_val

    # engineering savings * rebound factor
    annual_gal = float(params[f"{tech}_annual_savings_gal"]) * float(
        params[f"Rebound_factor_{tech}"]
    )

    # if this is SIC, we let climate / outdoor variability resize the realized gallons
    if tech == "SIC":
        annual_gal *= sic_climate_factor

    annual_savings = annual_gal / 1000.0 * value_per_kgallon

    lifetime_years = int(params[f"{tech}_lifetime_years"])
    horizon_years = int(params.get("Program_horizon_years", lifetime_years))
    n = min(lifetime_years, horizon_years)

    # water price escalation baked into a growing-annuity PV factor
    pv_factor = annuity_factor_growing(r, water_price_growth, n)
    pv_savings = annual_savings * pv_factor

    rebate_amount = float(params[f"{tech}_rebate_amount"])
    admin_cost = float(params["Admin_cost_per_rebate"])
    total_cost = rebate_amount + admin_cost

    npv = pv_savings - total_cost

    return {
        "annual_gal": annual_gal,
        "annual_savings": annual_savings,
        "pv_savings": pv_savings,
        "total_cost": total_cost,
        "npv": npv,
    }


def run_monte_carlo(
    df_params: pd.DataFrame,
    n_sim: int = 5000,
    random_seed: int | None = 42,
) -> dict:
    """
    runs the monte carlo and collects per-rebate and program-level NPVs.
    - we sample all the csv parameters
    - we also layer in:
        * water price escalation (shared across techs)
        * a climate factor that only hits SIC savings
    returns a dict of numpy arrays so we can summarize and plot.
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    npv_het = []
    npv_sic = []
    prog_npv_het = []
    prog_npv_sic = []
    prog_annual_gal_het = []
    prog_annual_gal_sic = []

    for _ in range(n_sim):
        # one draw for the table inputs
        params = sample_params(df_params)

        # water price escalation: 0–4%, centered around 2%
        water_price_growth = float(np.random.triangular(0.0, 0.02, 0.04))

        # climate factor on SIC: below-normal to above-normal outdoor stress
        sic_climate_factor = float(np.random.triangular(0.8, 1.0, 1.3))

        # per-rebate NPVs
        het = compute_npv_per_rebate(
            params, tech="HET", water_price_growth=water_price_growth, sic_climate_factor=1.0
        )
        sic = compute_npv_per_rebate(
            params, tech="SIC", water_price_growth=water_price_growth, sic_climate_factor=sic_climate_factor
        )

        npv_het.append(het["npv"])
        npv_sic.append(sic["npv"])

        # scale to a one-year cohort of rebates
        num_households = float(params.get("Num_eligible_households", 0.0))
        adoption_het = float(params.get("Adoption_HET_annual", 0.0))
        adoption_sic = float(params.get("Adoption_SIC_annual", 0.0))

        rebates_het = num_households * adoption_het
        rebates_sic = num_households * adoption_sic

        prog_npv_het.append(het["npv"] * rebates_het)
        prog_npv_sic.append(sic["npv"] * rebates_sic)

        prog_annual_gal_het.append(het["annual_gal"] * rebates_het)
        prog_annual_gal_sic.append(sic["annual_gal"] * rebates_sic)

    return {
        "npv_het": np.array(npv_het),
        "npv_sic": np.array(npv_sic),
        "prog_npv_het": np.array(prog_npv_het),
        "prog_npv_sic": np.array(prog_npv_sic),
        "prog_annual_gal_het": np.array(prog_annual_gal_het),
        "prog_annual_gal_sic": np.array(prog_annual_gal_sic),
    }


def summarize_distribution(x: np.ndarray) -> dict:
    """
    just a quick helper to get the stats we care about.
    """
    return {
        "mean": float(np.mean(x)),
        "p10": float(np.percentile(x, 10)),
        "p50": float(np.percentile(x, 50)),
        "p90": float(np.percentile(x, 90)),
        "prob_npv_positive": float(np.mean(x > 0)),
    }


def plot_histograms(results: dict) -> None:
    """
    creates a couple of basic histograms for per-rebate and program-level NPVs.
    """
    # per-rebate NPVs
    plt.figure()
    plt.hist(results["npv_het"], bins=40, alpha=0.6, label="HET NPV per rebate")
    plt.hist(results["npv_sic"], bins=40, alpha=0.6, label="SIC NPV per rebate")
    plt.xlabel("NPV per rebate ($)")
    plt.ylabel("Frequency")
    plt.title("Monte Carlo NPV per rebate – HET vs SIC")
    plt.legend()
    plt.tight_layout()

    # program-level NPVs
    plt.figure()
    plt.hist(results["prog_npv_het"], bins=40, alpha=0.6, label="HET program NPV")
    plt.hist(results["prog_npv_sic"], bins=40, alpha=0.6, label="SIC program NPV")
    plt.xlabel("Program NPV ($)")
    plt.ylabel("Frequency")
    plt.title("Monte Carlo Program NPV – HET vs SIC (one-year cohort)")
    plt.legend()
    plt.tight_layout()

    plt.show()


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Monte Carlo risk analysis for HET vs SIC rebate programs."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="inputs.csv",
        help="Path to the input CSV table (default: inputs.csv)",
    )
    parser.add_argument(
        "--sep",
        default=",",
        help="Field separator (',' for CSV, '\\t' for TSV). Default: ','",
    )
    parser.add_argument(
        "--n_sim",
        type=int,
        default=5000,
        help="number of Monte Carlo simulations to run (default: 5000)",
    )
    args = parser.parse_args()

    df_params = load_param_ranges(args.csv_path, sep=args.sep)
    results = run_monte_carlo(df_params, n_sim=args.n_sim)

    # print summary stats for the NPVs
    print("\nPer-rebate NPV – HET:")
    print(summarize_distribution(results["npv_het"]))
    print("\nPer-rebate NPV – SIC:")
    print(summarize_distribution(results["npv_sic"]))

    print("\nProgram NPV (one-year cohort) – HET:")
    print(summarize_distribution(results["prog_npv_het"]))
    print("\nProgram NPV (one-year cohort) – SIC:")
    print(summarize_distribution(results["prog_npv_sic"]))

    # and show the histograms
    plot_histograms(results)


if __name__ == "__main__":
    main()
