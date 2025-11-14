import pandas as pd
import math


def load_parameters(csv_path: str, sep: str = ",") -> dict:
    """
    basically takes our data file and just creates a little dictionary with the variable name column to the central value,
    since that's all we need for this analysis.
    """
    df = pd.read_csv(csv_path, sep=sep)
    # i can't remember if i had to strip any white space so i just added these safety lines
    df["Variable_name"] = df["Variable_name"].astype(str).str.strip()
    params = df.set_index("Variable_name")["central_value"].to_dict()
    return params


def annuity_factor(rate: float, n: int) -> float:
    """
    calculates the annuity factor for a given discount rate and number of periods
    """
    if rate == 0:
        return float(n)
    return (1 - (1 + rate) ** (-n)) / rate


def compute_per_rebate_and_program_metrics(params: dict) -> pd.DataFrame:
    """
    computes the per-rebate CBA metrics for HET, SIC, and Status Quo.
    this uses the central_value param and also scales things up to a 1-year program snapshot
    using Num_eligible_households and the annual adoption rates.
    """
    r = float(params["Discount_rate"])

    # combined value per 1,000 gallons (utility + energy/treatment)
    water_value = float(params["Water_value_full_circuit_per_kgallon"])
    energy_value = float(params.get("Energy_savings_value_per_kgallon", 0.0))
    value_per_kgallon = water_value + energy_value

    # grab program scale stuff if it exists, otherwise just treat it as a per-rebate-only run
    num_households = float(params.get("Num_eligible_households", 0.0))
    horizon_years = int(params.get("Program_horizon_years", 0))

    results = []

    for tech in ["HET", "SIC"]:
        annual_gal_engineering = float(params[f"{tech}_annual_savings_gal"])
        rebound = float(params[f"Rebound_factor_{tech}"])
        annual_gal = annual_gal_engineering * rebound

        # annual dollar savings from the combined per-1,000 gallon value
        annual_savings = annual_gal / 1000.0 * value_per_kgallon

        # make sure we don't extend past the planning horizon if one is set
        tech_lifetime = int(params[f"{tech}_lifetime_years"])
        if horizon_years > 0:
            lifetime_years = min(tech_lifetime, horizon_years)
        else:
            lifetime_years = tech_lifetime

        pv_factor = annuity_factor(r, lifetime_years)
        pv_savings = annual_savings * pv_factor

        # split the pv_savings into water and energy pieces just so we can see what's what if we want
        pv_savings_water = annual_gal / 1000.0 * water_value * pv_factor
        pv_savings_energy = annual_gal / 1000.0 * energy_value * pv_factor

        rebate_amount = float(params[f"{tech}_rebate_amount"])
        admin_cost = float(params["Admin_cost_per_rebate"])
        total_cost = rebate_amount + admin_cost

        npv = pv_savings - total_cost
        bc_ratio = pv_savings / total_cost if total_cost != 0 else math.nan
        lifetime_gal = annual_gal * lifetime_years
        gallons_per_dollar = lifetime_gal / total_cost if total_cost != 0 else math.nan
        payback_years = total_cost / annual_savings if annual_savings != 0 else math.nan
        roi = (pv_savings - total_cost) / total_cost if total_cost != 0 else math.nan

        # program-level: treat this as a single-year cohort of rebates issued now
        # so adoption is just the fraction of eligible households that jump in this year
        adoption_key = f"Adoption_{tech}_annual"
        adoption_rate = float(params.get(adoption_key, 0.0))
        rebates_per_year = num_households * adoption_rate
        program_pv_savings = pv_savings * rebates_per_year
        program_pv_savings_water = pv_savings_water * rebates_per_year
        program_pv_savings_energy = pv_savings_energy * rebates_per_year
        program_total_cost = total_cost * rebates_per_year
        program_npv = npv * rebates_per_year
        program_annual_gal = annual_gal * rebates_per_year

        results.append(
            {
                "Alternative": tech,
                # per-rebate metrics
                "Annual_realized_gal_per_rebate": annual_gal,
                "Annual_savings_$_per_rebate": annual_savings,
                "PV_savings_$_per_rebate": pv_savings,
                "PV_savings_water_$_per_rebate": pv_savings_water,
                "PV_savings_energy_$_per_rebate": pv_savings_energy,
                "Total_cost_$_per_rebate": total_cost,
                "NPV_$_per_rebate": npv,
                "B/C_ratio_per_rebate": bc_ratio,
                "Gallons_saved_per_$": gallons_per_dollar,
                "Payback_years": payback_years,
                "ROI": roi,
                # program snapshot metrics (one-year cohort of rebates)
                "Rebates_per_year": rebates_per_year,
                "Program_annual_realized_gal": program_annual_gal,
                "Program_PV_savings_$": program_pv_savings,
                "Program_PV_savings_water_$": program_pv_savings_water,
                "Program_PV_savings_energy_$": program_pv_savings_energy,
                "Program_total_cost_$": program_total_cost,
                "Program_NPV_$": program_npv,
            }
        )

    # status quo row is obviously just nothing since we didn't take a change
    results.append(
        {
            "Alternative": "Status_Quo",
            "Annual_realized_gal_per_rebate": 0.0,
            "Annual_savings_$_per_rebate": 0.0,
            "PV_savings_$_per_rebate": 0.0,
            "PV_savings_water_$_per_rebate": 0.0,
            "PV_savings_energy_$_per_rebate": 0.0,
            "Total_cost_$_per_rebate": 0.0,
            "NPV_$_per_rebate": 0.0,
            "B/C_ratio_per_rebate": math.nan,
            "Gallons_saved_per_$": math.nan,
            "Payback_years": math.nan,
            "ROI": math.nan,
            "Rebates_per_year": 0.0,
            "Program_annual_realized_gal": 0.0,
            "Program_PV_savings_$": 0.0,
            "Program_PV_savings_water_$": 0.0,
            "Program_PV_savings_energy_$": 0.0,
            "Program_total_cost_$": 0.0,
            "Program_NPV_$": 0.0,
        }
    )

    return pd.DataFrame(results)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Per-rebate and program-level CBA for HET vs SIC vs Status Quo."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="inputs.csv",
        help="Path to the input CSV (default: inputs.csv)",
    )
    parser.add_argument(
        "--sep",
        default=",",
        help="Field separator (',' for CSV, '\\t' for TSV). Default: ','",
    )
    parser.add_argument(
        "--out_csv",
        default=None,
        help="optional: if you pass a path here, we'll also dump the results to a CSV",
    )
    args = parser.parse_args()

    params = load_parameters(args.csv_path, sep=args.sep)
    df_results = compute_per_rebate_and_program_metrics(params)

    # pretty print
    pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
    print(df_results.to_string(index=False))

    # and if we want to keep a copy for the report / appendix we can just save it
    if args.out_csv is not None:
        df_results.to_csv(args.out_csv, index=False)


if __name__ == "__main__":
    main()
