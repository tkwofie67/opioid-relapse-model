# Code for "Contact-Driven Relapse, Recovery-Mediated Protection, and Hysteresis in a Model of Opioid Addiction and Recovery"

Python code for the numerical results in Sections 3 to 5 of the paper and the data behind its figures.

## Files

- `opioid_model.py`: the four-compartment model, the closed-form thresholds, equilibrium finding, and simulation.
- `reproduce.py`: prints the reported numbers and writes the figure data as CSV files.
- `wv_deaths.csv`: West Virginia opioid overdose deaths, 12-month-ending totals, from the National Center for Health Statistics (VSRR provisional drug overdose death counts, https://data.cdc.gov/d/xkb8-kh2a, accessed 26 December 2026).

## Running

Python 3.12 or later.

    pip install -r requirements.txt
    python reproduce.py            # everything, under a minute
    python reproduce.py fit        # one part

| Part | Result in the paper | Files written |
| --- | --- | --- |
| `analysis` | critical relapse rate, condition without contact relapse, global threshold, elasticities | |
| `map` | endemic branches, fold and Hopf values, long-run cycles | `fig2a_*.csv`, `fig2b.csv` |
| `protection` | critical protection strength, branches with protection | `fig3a_*.csv` |
| `hysteresis` | tipping point in the prescription-to-addiction rate | `fig3b.csv` |
| `release` | which rate changes release the high state | |
| `draws` | random parameter sets (fixed seed) | |
| `fit` | West Virginia illustration | `fig4.csv` |

All rates are per month.

## License

MIT, see `LICENSE`. The death counts in `wv_deaths.csv` are public data from the National Center for Health Statistics.
