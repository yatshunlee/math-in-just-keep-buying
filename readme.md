my questions after reading few chapters

1. how much, in nominal, we have to save so that can keep the amnt unchnaged in account:
- make a passive 5% a year
- avg. annual spending of 500_000 with an initial amnt 500_000
- 40 years

2. what if including inflation?

3. let's say a 10_000_000, how many we should expect to save?

4. do i prefer to create more memories in young, work slightly later in my late life?
   if so, how late? when to stop? how many i can spend more b4 35 or 40?

5. having kid? which would make above invalid too

6. wat are the systematic risks? job market regime, health, etc

These were pre claude, post claude?

---

## Interactive dashboard

The three `.py` calculations are now exposed as a Streamlit dashboard with live
inputs and an explanation of each formula.

```bash
conda activate mlp
streamlit run app.py
```

Or without activating the environment:

```bash
conda run -n mlp streamlit run app.py
```

Pages:

- `Overview` — what each original script became.
- `How much to save` — spending path, required portfolio, sustainable spending,
  optional inflation and sensitivity table.
- `Salary vs returns` — earnings projection with configurable salary growth,
  contributions, insurance premiums and return; the salary bar is split into
  take-home, contribution and insurance so the overlap is visible.
- `Rolling backtest` — weighted multi-instrument portfolios with configurable
  horizon, monthly contributions, rebalancing, and grey spaghetti paths for every
  historical window (`abc.py`'s calculation, extended and with cached downloads).
- `Methodology` — all formulas in one place.

Calculation logic lives in `core/` and is independent of Streamlit, so it can
still be imported from a script or a notebook.
