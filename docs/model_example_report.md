# Review Notes: "Utilizing Batter Swing Path Tilt Data Based on Pitcher Characteristics"

## Corrections & Suggestions

### Paragraph 12 (xRV BNIP calculation)
> "the values were neutralized using a pitch-count-weighted average"

Clarification needed: The current implementation uses **12 count states only** (not 288). The sentence mentions this later but the initial description could be clearer. Suggest: "neutralized using a weighted average across 12 pitch-count states (balls × strikes combinations), with league-wide count frequencies as weights."

### Paragraph 13 (288 states)
> "the difference between the 288-state and 12-state calculations is approximately..."

This is correct. The difference was confirmed to be <0.001 xRV for all major events except blocked_ball (+0.014) and HBP (+0.007), which are low-frequency events.

### Paragraph 17 (Data scope)
> "736,484 swings were analyzed"

Correct. SPT data available 2023-2025 only (not 2021-2022). The 2021-2025 range applies to the full dataset for xRV calculation, but SPT-specific analysis uses 2023-2025.

### Paragraph 22 (Whiff/BIP comparison)
No issues. The flat-steep trade-off (whiff vs BIP quality) is accurately described.

### Paragraph 28 (Bat speed normalization)
> "excluding the bottom 10% of exit velocities"

Minor: The code actually excludes the bottom 10% of **bat speeds per SPT bin**, not exit velocities. These are related but not identical.

### Paragraph 29 (2 mph / 2.4 mph calculation)
> "exit velocity would increase by an average of 2.4 mph — and their average xRV would reach 0.3057"

Correct. This was calculated using the EV×LA xRV lookup table, shifting each batted ball's EV by +2.4 mph and re-looking up xRV. Original: +0.2691, shifted: +0.3057, delta: +0.0355.

### Paragraph 44 (HAA)
> "I concluded that accounting for it alongside SPT would not produce a meaningful change in xRV"

This is a judgment call. The HAA analysis was done but showed less clear patterns than VAA. Acceptable conclusion.

### Paragraph 51 (Zone SPT deviation)
> "The lower and more inside the pitch, the steeper the batter's swing becomes"

Correct. Zone deviation values:
- Low inside: +7.5°
- High outside: -7.2°
- Mid middle: +1.3°

### Paragraph 54 (Bat Speed × SPT for BIP)
> "This will be used in the model when computing xRV in BIP situations by adjusted SPT and VAA."

Slight inaccuracy: In the final model (v4), BIP xRV is computed from **SPT × bat speed** table, not SPT × VAA. VAA is used for the rate lookup (whiff/foul/bip%), while bat speed × SPT is used for BIP xRV. Suggest rewording to: "...by adjusted SPT and adjusted bat speed."

### Paragraph 63 (Bat speed and deviation)
> "Bat speed was fastest at each batter's own average Swing Path Tilt. And it remained above their season average up to approximately 8 degrees steeper"

Correct. The data shows peak bat speed at deviation 0~+3° and it stays above average until about +8°. Beyond that it drops.

### Paragraph 79 (Model step 5)
> "The xRV in BIP situations is calculated using the estimated bat speed and SPT."

Correct. This is the SPT × bat speed → BIP xRV table lookup.

### Paragraph 81 (Step 7 - ΔSPT correction)
> "A final adjustment is applied to account for the ΔSPT correction."

Could be more specific. The adjustment is: `penalty = -0.000115 × ΔSPT²`. This was derived by computing xRV residuals (controlling for actual SPT) across different deviation levels and fitting a quadratic.

### Paragraph 92 (xRV difference interpretation)
> "xRV difference of approximately 0.03 corresponds to roughly xwOBA of 0.0375"

Math check: 0.03 × 1.25 = 0.0375. Correct.

### Paragraph 102 (Limitations)
> "only swings are considered"

Important limitation correctly identified. The model cannot account for:
- Plate discipline (which pitches to swing at)
- Chase rate differences
- Pitcher-specific velocity (same pitch type, different speeds)
- Count leverage

---

## Summary

The document is well-structured and technically accurate. Main suggestions:
1. Clarify that BIP xRV uses SPT × bat speed (not SPT × VAA) in the model description
2. Specify the deviation penalty formula explicitly
3. Note that SPT data is 2023-2025 only (full xRV data is 2021-2025)
