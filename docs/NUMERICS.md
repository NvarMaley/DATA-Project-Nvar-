# Independent numerical decisions

<!-- stage:05,06 -->
### Analytic controls

For continuous dividend yield q the deterministic integrated variance under zero vol-of-vol is θT + (v0−θ)(1−exp(−κT))/κ. Use the continuous limit at κ=0. With the corresponding constant volatility, test the Heston and Black–Scholes price and delta conventions together. Call minus put equals S exp(−qT) − K exp(−rT). The difference of deltas is exp(−qT). At expiry the analytic call delta is undefined at S=K. Report the limiting convention separately from numerical failures. Plot maturity slices against log(K/F) only after checking root support and source timestamps.

<!-- stage:06 -->
### Reconstruct the two engines

For u complex let i denote the imaginary unit. For log spot, solve B′ = −(u²+iu)/2 + (ρξiu−κ)B + ξ²B²/2 and A′ = iu(r−q) + κθB with zero initial values. The characteristic function equals exp(iu log S + A + B v₀). For a closed form set b=κ−ρξiu, d=√(b²+ξ²(u²+iu)), g=(b−d)/(b+d). Use Re(d)≥0 and the decaying exponential form:

- B=(b−d)(1−exp(−dT))/(ξ²(1−g exp(−dT))).
- A=iu(r−q)T + κθ[(b−d)T−2 log((1−g exp(−dT))/(1−g))]/ξ².

Check complex logs for discontinuities and small denominators. Evaluate the normalised Fourier probabilities P₂ with φ(u) and P₁ with φ(u−i)/φ(−i). Each equals one half plus the integral over positive frequencies of the real part of exp(−iu log K) times its transform divided by iuπ. Recover C = D(FP₁−KP₂). Delta at constant carry is exp(−qT)P₁. A separate scalar integrand must not call the batch kernel. Define the exact 352-case parameter and contract manifest before any trial. Include the full range of strike and time, both sides, sign changes, extreme variance and Feller violations. Save fixture IDs before reading errors. The proposed acceptance thresholds are numerical cross-checks, not market-error targets.

<!-- stage:07,ANN01 -->
### Boundary and derivative audit

The call payoff is max(exp(x)−K,0). Use zero at very low spot and exp(x−qτ)−K exp(−rτ) at very high spot. For the put reverse the slopes and discount the strike. At v=0 use uτ=(r−q)ux + κθuv − ru. At the upper variance boundary test curvature closure and expanded-domain sensitivity. In the transformed PDE, log-spot drift includes −v/2. Interpolate the price and its spatial derivative on the same grid. Compute δ=ux/S. At the terminal kink enforce payoff without adding a smoothness target. Discounting, unit conversions and calendar time signs must agree with the reference.

For an ADI time step split the operator into mixed term A0 and directional A1,A2. Propose θADI=0.5+√3/6. Predict U + dt A U. Solve (I−θADI dt Aj)Yj = Y(j−1)−θADI dt Aj U in each direction, then correct the predictor by half the time step times the total operator applied to the difference of last sweep and U. Repeat directional solves using the last sweep as reference. Fold boundary terms into each right-hand side. Document startup backward Euler half-steps separately and report grid maxima before interpolating.

<!-- stage:08,16,17 -->
### Simulation conventions

Use separate random streams for state evolution, inner repricing, group generation and training. Derive substreams from a registered root plus integer stage, phase, replicate and scenario IDs. Never use the process-dependent Python hash. Share explicit innovations across matched methods within a phase. Cluster antithetic innovations at the pair level. The drift test is E[exp(−rT) S_T] = S₀ exp(−qT). An antithetic pair is not two independent replicates. A variance ratio at matched CPU cost remains meaningful when means coincide.

For the spot control variate, estimate β = cov(discounted payoff, discounted spot)/var(discounted spot) on a separate pilot and subtract β times the centred control. With zero control variance set β=0 and record the branch. The pathwise call delta is the mean of exp(−rT) times 1(S_T>K) times S_T/S₀ when simulated volatility is independent of initial spot. Couple up and down bumps and keep the strike fixed. Include negative-variance diagnostics before applying the positive part. A smaller sampling standard error never eliminates the need for time refinement.

<!-- stage:10,11,14_synthetic -->
### Learning calculation

Ordinary groups use S=2,500. Proposed simulation ranges are K/S = 0.70–1.30, days = 7–365, r = −0.01 to 0.08 and q = −0.25 to 0.15. Treat the C/P bit as categorical. The 16 paired contracts use 4×4 cells. Known tests are ineligible as unseen confirmation. Hash the full parameter and contract input before scoring, then test cross-phase duplication independently of ID. Derive train features and their population moments on groups in the training set alone. When the prices use spot normalisation, the displayed financial MAE multiplies predicted and reference normalised prices by the same spot.

In a hidden layer z=W a+b and a_next=activation(z). For a scalar squared loss start with 2(prediction−target)/batch_size and backpropagate with transposed weight matrices times local derivatives. Adam uses bias-corrected first and second gradient moments and divides the first by the square root of the second plus ε. Proposed β₁=0.9, β₂=0.999, ε=1e−7. Eight direct settings use 64/128 widths, 3/4 hidden layers and 0.001/0.0003 learning rates. Use two additional training seeds on the validation-selected configuration and nested fractions of the same groups. Residual model adds the learned residual to the normalised Black–Scholes price at sqrt(v0). Keep the SiLU check and record actual total costs. The full-sample run is shared across the learning curve. Report failure if the planned number of independently trained candidates is unavailable.

<!-- stage:12,13,17 -->
### Predictive uncertainty and active design

Use scaled inputs fitted only on permitted groups. Proposed diagonal jitter levels 1e−10, 1e−8 and 1e−6 times the mean prior diagonal. A larger factor requires disclosure and stability checks. Estimate hyperparameters by marginal likelihood on the permitted sample. For a derivative GP differentiate the kernel with respect to the physical spot including transformed inputs. Validate prediction intervals on independent labels. Report calibration by nominal level. Do not confuse the GP posterior standard deviation with scenario sampling uncertainty.

For loss search maximise expected improvement on a design of 2,048 seeded candidate vectors refreshed at each proposal. Compare an acquisition restricted to training inputs with exploration via a prespecified random probe every fifth proposal. For risk selection rank uncertainty times predicted probability of exceeding a training VaR threshold, reserving one in five probes for uniform exploration. Selection may distort the tail. Use a fully revalued independent outer benchmark to compare final risk. Charge acquisition time and cost of pilot labels explicitly.
