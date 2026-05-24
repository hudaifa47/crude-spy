# Electric Usage — Grid Signal Validation

This folder tests whether U.S. power grid electricity demand can serve as a
leading indicator for EIA Cushing crude oil inventory changes, as proposed
in the Grid Fusion Engine design doc. Three successive passes of increasing
precision were run before any pipeline infrastructure was built.

All scripts require only `EIA_API_KEY` in a `.env` file. No database or
Docker setup needed.

---

## Test 1 — Full balancing-area demand (`grid_correlation_test.py`)

**Question:** Does total electricity demand for the SPP (covers Cushing, OK)
and ERCOT (covers Houston) balancing authorities lead weekly Cushing
inventory changes?

**Data:** EIA grid monitor daily demand, 2 years, via
`/v2/electricity/rto/daily-region-data/data/`.

**Results** (Pearson r, best lag per region):

| Signal | Best lag | r | Assessment |
|---|---|---|---|
| SPP (Cushing region) | 3w | -0.04 | negligible |
| ERCOT (Houston region) | 3w | -0.20 | weak |
| Combined z-score | 3w | -0.13 | negligible |

**Finding:** SPP is a dead signal — the North SPP zone covers too large an
area for Cushing pipeline operations to register. ERCOT shows a faint
negative signal (higher Texas demand → inventory draw), which is
directionally correct but too weak to act on. The zone-level granularity
is the limiting factor.

---

## Test 2 — ERCOT sub-BA load zones (`lmp_correlation_test.py`, level pass)

**Question:** Does narrowing to ERCOT's 8 sub-balancing-authority zones
improve the signal? The Houston Ship Channel refinery cluster sits in the
COAS (Coast) zone. Far West Texas (FWES) covers the Permian Basin.

**Data:** EIA sub-BA hourly demand resampled to weekly, 2 years, via
`/v2/electricity/rto/region-sub-ba-data/data/`.

**Results** (best lag per zone, absolute levels):

| Zone | Best lag | r | Assessment |
|---|---|---|---|
| FWES — Far West (Permian) | 2w | +0.24 | moderate |
| COAS — Coast (refinery belt) | 3w | -0.23 | moderate |
| SOUT — South | 2w | -0.20 | moderate |
| EAST, SCEN, NCEN, WEST | 2–3w | -0.17 to -0.19 | weak |
| NRTH — North | — | ≤0.08 | negligible |

**Finding:** Geographic focus helped. COAS at lag 3w (r=-0.23) is physically
motivated: refinery demand in the coast zone leads a Cushing draw by roughly
the pipeline transit time from Oklahoma to the Gulf. FWES at lag 2w (r=+0.24)
is unexpected — Far West Texas is the Permian Basin, and the positive sign
suggests higher Permian electricity use (production activity) leads a Cushing
build. Both sit at the low end of "moderate" and warranted a seasonality check
before drawing conclusions.

---

## Test 3 — Detrended (week-over-week demand changes, same script)

**Question:** How much of the apparent signal survives after removing shared
seasonal structure? Both electricity demand and crude inventory follow
seasonal patterns tied to the calendar. If the correlation is real, it should
hold on first-differenced (WoW change) data.

**Results** (best lag per zone after detrending):

| Zone | Level r | Detrended r | Change |
|---|---|---|---|
| FWES — Far West (Permian) | +0.24 | -0.16 (unstable) | collapsed |
| COAS — Coast (refinery belt) | -0.23 | -0.19 | weakened |
| EAST — East | -0.19 | -0.24 | stronger (coincidence) |
| NCEN — North Central | -0.18 | -0.24 | stronger (coincidence) |

**Finding:** The FWES signal collapsed entirely — it was seasonal spurious
correlation, not a genuine Permian production proxy. The COAS signal lost
about 18% of its strength, confirming it is partly real but largely driven
by shared seasonal structure. EAST and NCEN gained strength after detrending
but are non-refinery zones with no physical mechanism; at n≈100 weeks this
is expected noise. An additional sign-flip pattern (positive correlation at
lag 0w across all zones after detrending) points to weather-event confounding
rather than crude flow causation.

---

## Overall Conclusion

| Test | Best signal | Best r |
|---|---|---|
| Full balancing area | ERCOT total, lag 3w | -0.20 |
| Sub-BA levels | FWES, lag 2w | +0.24 |
| Sub-BA detrended | EAST, lag 3w | -0.24 |

The best-performing zone changes with each pass and the signs are
inconsistent — characteristic of noise at this sample size (~100 weeks).
The only signal with a consistent physical story is COAS (coast refinery
zone, negative, lag 2–3w), but it sits at r≈-0.19 after detrending, below
the threshold for a tradeable leading indicator.

**Recommendation:** Do not proceed with the full Grid Fusion Engine pipeline
as specified. The EIA's publicly available zone-level electricity data does
not carry enough crude-specific signal to justify the infrastructure. The
fundamental limitation is geographic granularity — the smallest unit EIA
exposes (sub-BA load zones) still aggregates millions of customers alongside
the industrial refinery load. Extracting a genuine signal would require
metered consumption at specific industrial nodes, which is not public data.

The COAS directional finding (refinery zone demand leads Cushing draws by
2–3 weeks) may be worth revisiting as one weak feature in a larger ensemble
model, but should not anchor a standalone pipeline.
