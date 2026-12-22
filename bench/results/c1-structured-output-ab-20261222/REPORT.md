# C1 structured-output A/B — 5090, 2026-12-22 18:50:20Z

receipt: receipt.json (this directory) (64,523 B, sha256 65829e5c02c130039d6d04e1c43d767ccb9aa814ca079a1b01d52a1a50653033)
lane: strata-qwen4-fast.service, model qwen4-35b-a3b-tc-cvec-4kxl, 262144 ctx, via loopback authproxy :18452 (harness has no auth header)
attribution: reported_match (all 32 responses named the requested model)

## Headline numbers
| arm | answered | errors | aggregate median tok/s | draft acceptance | valid |
|---|---:|---:|---:|---:|---:|
| free | 16/16 | 0 | 730.15 | 0.849 | 16/16 (1.000) |
| constrained | 16/16 | 0 | 708.40 | 0.814 | 16/16 (1.000) |

enforcement probe PROVEN; 32 requests = 8 cases x 2 repeats; validation_errors empty on every row; all finish_reason stop.

## Corrections (measured by 5090 bot, re-derived here from rows[].decode_tps)
- The -2.98% is an AGGREGATE-POOL median, not paired. Paired per-case median delta is -3.02%,
  constrained slower in 6/8 cases (receipt_us_cash -7.54%, invoice_fr_pending -4.03%, receipt_ca_card -3.63%,
  invoice_de_unpaid -3.58%, credit_note_au -2.46%, purchase_order_gb -0.55%, purchase_order_nl +0.07%,
  invoice_us_paid +1.66%). Quote the paired figure.
- Validity is at ceiling (16/16 in both arms, 0 validation errors), so "enforcement buys nothing" is
  unfalsifiable at this sample size: the measurement is the COST when the model complies anyway.
- tok/s comes from server-side timings.predicted_per_second (16/16 each arm, labelled in run.log);
  fine for an A/B ratio, not an absolute.

lease 5090 claimed 11:46 MST and released 11:54 MST; the card-side temporary copy was removed; the card was left to the resident lane (30,347 MiB, 0% util).
