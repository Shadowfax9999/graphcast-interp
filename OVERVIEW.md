# Looking inside an AI weather model: what we're doing and what we've found

*Plain-language overview, updated as the project moves. Last update: 2026-10-28.*
*For the numbered results see `FINDINGS.md`; for every command and table see `~/graphcast-interp/SETUP.md` (in WSL).*

---

## 1. What we're trying to do

AI weather models like Google DeepMind's **GraphCast** now forecast as well as traditional
physics-based models, but nobody fully knows *how* they do it. This project opens one up and asks
two questions:

1. **Where do its physical errors come from?** AI models are known to slowly "leak" quantities
   that the real atmosphere conserves, such as total air mass and total water (documented by the
   PhysMetrics.Weather study, arXiv 2606.10642). We want to find *where inside the network* that
   happens.
2. **Does it represent real weather structures?** Does the model have internal building blocks
   for things meteorologists recognise, like jet streams, fronts and blocking highs? An earlier
   study (MacMillan & Ouellette, arXiv 2512.24440) found some recognisable features but no
   blocking.

We use only public models, code and data. Work runs on the home PC (RTX 5080) using
**GraphCast_small**: the 1°-resolution version, cheap enough to run thousands of times. Findings
will later be checked on the full 0.25° model with rented GPUs. Most experiments use
**January 2020**. The main water tests have also been repeated for **July 2020**.

## 2. How GraphCast works (the parts that matter here)

GraphCast predicts the weather 6 hours ahead from the current state and the state 6 hours
earlier. Longer forecasts repeat this step, each time feeding its own output back in. One step
has three stages:

- **Encoder:** takes the weather at every grid point (temperature, humidity, wind, pressure… at
  13 heights) and summarises it onto a coarser mesh of 10,242 points covering the globe.
- **Processor:** 16 rounds ("layers") of message-passing on that mesh. This is where most of the
  model's reasoning about weather systems is assumed to happen.
- **Decoder:** turns the processed mesh back into a 6-hour change at every grid point.

One detail turned out to matter: the encoder also produces a summary for each grid point that
**skips the processor entirely** and goes straight to the decoder.

GraphCast was trained on **ERA5**, the standard reconstruction of past weather. ERA5 is built by
combining a physics model with observations in 12-hour "assimilation windows". That process
leaves its own fingerprints in the data, which also turned out to matter.

## 3. Our tools

- **Recording activations:** we save what each processor layer computes at every mesh point.
  That's 10.5 MB per layer per forecast step.
- **Sparse autoencoders (SAEs):** a standard interpretability tool. It decomposes a layer's
  activity into a few thousand "features", each ideally meaning one thing. We use MacMillan's
  code.
- **Splicing and editing:** we insert the SAE back into the running model and turn individual
  features up or down, to see what each one *does* to the forecast. This tests cause, not just
  correlation.
- **Swapping:** we run the model twice on slightly different inputs and swap one internal piece
  between the runs, to see which piece carries a given effect.
- **Physical checks:** PhysMetrics' conservation measures (total air mass, water, energy), plus
  standard balance checks of wind against pressure.

## 4. What we've found

### Question 2: weather structures (jets)

- **The model has a jet-stream feature.** At layer 12, SAE feature 277 lights up along the
  Northern Hemisphere jet core, for example over the Atlantic and from North Africa to Japan.
  Other features track high- and low-pressure systems.
- **It's causal, not just a correlation.** Switching feature 277 off inside the model slows the
  forecast jet by about 6 m/s in a single 6-hour step, every time. Turning it up speeds the jet
  up, in proportion. Nothing else changes much, and random control features do nothing.
- **The model repairs the edit like real physics would.** The edit changes the winds without the
  matching pressure pattern, i.e. it's out of balance. Within one or two steps GraphCast restores
  balance, much as the real atmosphere adjusts. A one-off edit fades: about a quarter to a third
  is left after a day, and about a tenth is still there after five days. That's measured on the
  jet wherever it ends up. An edit also nudges the jet sideways, and measured at its *old*
  position the jet then looks slower whichever way the edit went. That effect briefly hid the
  lasting tenth.
- The jet feature also carries a moisture signal in the subtropics: a weaker jet means a moister
  band beneath it.
- **With summer included, there is one jet feature per hemisphere.** A dictionary learned from
  January alone made feature 277 look like it jumped to the Southern Hemisphere in July. That
  was mostly the dictionary: it had never seen a southern winter, so its nearest feature
  absorbed the southern jet. Learned from January and July together, the dictionary has:
  - a **Southern Hemisphere jet** feature that covers ~85% of that jet all year and follows it
    north in winter;
  - a **Northern Hemisphere jet** feature that does the same and follows it north in summer;
  - a separate **northern winter subtropical jet** feature (the old 277's closest match), which
    is almost silent in summer.
- **They behave like 277 over several days too.** In 5-day forecasts, edits to the new jet
  features start unbalanced and are rebalanced within 12 hours, in January and July and in
  both hemispheres. A one-off edit fades to about a tenth over five days; one repeated at
  every step keeps building (the southern jet ends up ~25 m/s slower after 5 days).
- **All three are causal in both seasons.** Switching one off slows its own jet by 5–12 m/s in
  6 hours, in proportion to the edit; the other hemisphere and random features don't move.
- **The features respond to the real atmosphere, not just to our edits.** Following an earlier
  study (Hakim & Masanam), we put a classic disturbance into the starting weather: a dip in
  the jet stream off Japan. As in that study, it grows into a storm and a wave train across
  the Pacific. The jet feature lights up exactly where the jet speeds up or slows down. Out of
  4,096 features it matches the jet change best, and the same holds for the southern feature
  in a southern-winter version. Switching the jet feature off weakens the storm and wave train
  by more than half; switching off unrelated features does nothing. So the model's response
  to a physical jet disturbance runs through these features.
- **Ranked by importance, the jet comes near the top.** A second kind of dictionary ("Matryoshka")
  learns concepts in order of how much they matter. It puts the jet among its first 128 of 4,096
  concepts. There it appears as one general "jet" shared by both hemispheres, with the north- and
  south-specific versions refining it later. So the model treats the jet as one of its most
  important building blocks.
- **The two general jet features do different jobs.** Both drive the jet in both hemispheres
  when edited. Feature 55 sets jet speed: switching it off slows the jets by 10–15 m/s, but storms
  grow just the same without it. Feature 42 is what disturbances run on: it best detects a dip
  in the jet in either hemisphere, and with it switched off the storm and wave train barely
  develop (the southern one dies out entirely). Hemisphere-specific and unrelated features make
  no difference.
- **It isn't a one-off.** Retraining the dictionary with different random seeds and on a deeper
  layer finds the same thing: one jet feature that disturbances depend on. One retrain finds
  the same two features again; another merges them into one. At layer 16 a single feature
  does the job too, for two different retrains. At the earlier layers 8 and 10 it depends on the
  retrain: some dictionaries isolate it as one feature, others spread it out.
- **It holds against a proper climate background.** Rerunning the storm test against a
  ten-year average winter and summer, the standard set-up in the original study, gives the
  same answer for every dictionary: switching off the jet feature stops the storm growing.
  Against this background the jet-speed feature matters a little too.
- **And at other places.** We repeated it at six sites: the North Pacific, North Atlantic and
  Middle East subtropical jet, and three in the Southern Ocean. Feature 42 is the best
  detector of the disturbance at all six, and with it switched off the storm keeps only 6–33%
  of its energy after five days.
- **What it carries.** Without 42, the upper-level part of the disturbance collapses first: the
  waves that run along the jet and the momentum they carry. In the north that's most of the
  effect; in the south the low-level heat transport that feeds storms collapses as well.
- **It isn't the only feature that matters, and we know what the other one is.** One
  comparison feature (number 0) also halved the storm. It turns out to be the model's
  *northward wind* near the ground, with a partner feature for *southward* wind. Switching
  either off halves the storm, because a storm needs that north-south flow to carry warm air
  poleward and cold air towards the equator. So the model's storm runs on two things: the jet
  feature (the biggest effect) and the storm's own north-south circulation. The jet feature
  itself goes with westerly wind and with sharp temperature contrasts, as a real jet does.
- **Lesson for the method:** a dictionary trained on one month can give a misleading picture of
  other seasons. Train on the range of conditions you want to interpret.
- *Not yet tested:* fronts, blocking, all four seasons.

### Question 1: where the water leak comes from

We focused on water because GraphCast_small loses about 0.3% of the world's atmospheric water
compared with ERA5. Tracking that down took several steps, and two early guesses were wrong:

1. **It happens almost entirely in the first one or two steps of a forecast,** as drying in the
   lower atmosphere over tropical and subtropical oceans. After that the model's water budget
   behaves. So it's not a steady leak.
2. *Wrong guess 1:* the jet feature causes it. It doesn't; the jet edit changes water somewhere
   else.
3. *Wrong guess 2:* it's because 2020 is warmer and moister than the 1979–2015 training years.
   It isn't; a 2010 test gives the same drying.
4. **Part of the "error" is ERA5's, not GraphCast's.** ERA5's own global water swings up and down
   every 12 hours because of its assimilation windows, not real weather. GraphCast has learned
   that rhythm from its training data. About 40% of the apparent deficit is this ERA5 artefact.
5. **The rest is GraphCast's own preference for a slightly drier atmosphere.** Given an ERA5
   starting state, it removes about 0.3% of water in one step; given its own forecast as the
   starting state, it doesn't. Only the *current* state matters, not the earlier one.
6. **It's not in the processor.** We couldn't find it in any processor layer or SAE feature, and
   replacing whole layers didn't remove it. Instead, it travels through the **skip path**: the
   encoder's per-grid-point summary that bypasses the processor and goes straight to the decoder.
7. **And it's specific humidity.** Swapping only the humidity input in that skip path removes
   all of the extra drying. Other inputs barely matter.
8. **The skip path throws away most of the incoming humidity.** At every height, it cancels
   about 93% of whatever humidity the column holds, very precisely and linearly. So the model
   largely discards the current humidity rather than carrying it forward (item 9 qualifies what
   it uses instead). ERA5's lower atmosphere (850–925 hPa) is a little moister than
   the model's own, so that extra moisture is mostly discarded on the first step. That's the
   drying.
9. **It's not special to water.** The shortcut also cancels about 90% of the current
   temperature and winds. Geopotential height is the exception: only 15–50% is cancelled.
   Counting all paths, when the current state differs from the model's own forecast of it, the
   model keeps only 10–40% of the difference. For global water it keeps 28%, so about 70% of
   ERA5's extra moisture is lost in the first step.
10. **It isn't following its own trajectory either.** GraphCast takes two input times, 6 hours
    apart. Shifting the earlier one barely changes the forecast. Shifting both by the same amount
    (a consistent alternative history) keeps no more than shifting only the current one: about
    30% for water. So the model simply pulls any starting state most of the way towards what it
    "expects" in one step. That includes the global total of water, not just small-scale detail.
11. **And it isn't working its expectation out from the other inputs.** Even when every weather
    input (vertical motion, surface pressure, near-surface temperature and wind, recent rainfall
    included) is moved to match, at both times, the model keeps only about 28% of the humidity
    difference. Changing everything except humidity leaves its humidity forecast unchanged. So
    the model's one-step map simply shrinks this particular kind of difference. It can't do that
    to every kind of difference, or it would be a poor forecaster. The open question is what
    makes this kind special.
12. **What makes it special is mostly its size.** The gap between ERA5 and the model's own states
    is mostly fine detail: humidity patterns smaller than about 500 km. The model keeps only about
    a quarter of that detail. Larger-scale differences are kept much better: about three-quarters
    of large-scale humidity, and 80–97% of real weather changes in temperature, pressure and
    wind. So GraphCast_small smooths away fine humidity structure it can't predict. That's a
    known habit of models trained this way, and its 2° internal mesh can't hold such detail
    anyway. Two things add to the water loss:
    - Smoothing ERA5's fine moisture structure appears not to be water-neutral: it removes water
      overall.
    - Even a large-scale moistening is pulled back by about 25% per step, towards the model's own
      humidity.
13. **The same happens in July, adjusted for the season.** Every mechanism test gives the same
    answer in July 2020. What changes is the size and the place:
    - The loss is a little smaller (0.22% vs 0.29%).
    - It sits in the summer hemisphere: the southern mid-latitudes in January, the northern in
      July.
    - It reaches higher in the atmosphere.

    ERA5's 12-hourly water "resets" are about twice as large in July, and GraphCast's first step
    follows that bigger rhythm too. So it has learned a seasonal version of ERA5's artefact.

14. **It doesn't hurt forecast skill, and it's easy to fix.** Restoring the lost water after the
    first step halves the water bias over the next three days (in January), and no error
    score changes at all. The loss is small next to ordinary forecast error. After the first
    step the model slowly *gains* water, and in July it overtakes ERA5 within two days. That
    probably explains why another study (PhysMetrics) found the full model gaining water over
    long forecasts: both happen, at different times.

**In one sentence:** GraphCast_small smooths away fine-scale humidity detail it can't predict
and pulls any extra moisture partly back towards its own climate. ERA5's starting state has more
fine moist structure than the model's own, so a forecast from ERA5 loses about 0.2–0.3% of the
world's water in its first step, in winter and summer alike.

## 5. What it means so far

- For **jets**, the model contains a clean, causal internal representation that behaves
  physically. That's encouraging for interpreting these models with SAEs.
- For **drift**, the answer isn't where we expected. The water problem isn't spread across the
  network or hidden in deep layers; it's the model smoothing away fine detail it can't
  predict (via a shortcut that discards most of the current input locally), plus a mild pull
  towards its own moisture climate. That's a general habit, not a water-specific flaw. Some of what looks like model error is
  inherited from how ERA5 itself is made. Both points matter for anyone trying to fix
  conservation in AI weather models.
- Caveats: one small model and one year (2020) for most tests. The water and jet results now cover
  January and July 2020. Results need confirming on the
  full-resolution model.

### How new is this? (literature check, 2026-10-27)

- **Already known:**
  - AI weather models blur fine detail.
  - They rebalance perturbed winds and pressure.
  - Sparse-autoencoder features in GraphCast can be edited causally; this has been done for
    hurricanes and atmospheric rivers.
  - ERA5 has 12-hour assimilation windows.
- **Probably new:**
  - Jet-stream features that work across seasons, and the finding that a one-month dictionary
    can mislabel them.
  - Measuring ERA5's global water "resets" and showing GraphCast has learned them.
  - Tracing the first-step water loss to the encoder→decoder shortcut and to scale-dependent
    smoothing that isn't water-neutral.
- **Caveat:** the search was quick, not exhaustive. Details are in `FINDINGS.md`
  ("Novelty check").

## 6. What's next

- **Water:** measure directly how much water the smoothing of fine detail removes, and why it
  isn't neutral. Find what sets the model's own moisture level that it pulls back towards. Check
  whether the full-resolution model, with its finer mesh, loses less.
- **Towards a paper:** keep it on the water story (jets as a separate short paper). Done: the
  effect on forecasts and a simple fix. Still needed, on a rented GPU: the full 0.25° GraphCast,
  a version trained on a different analysis (HRES) as a control for the learned ERA5 rhythm,
  and more years. Rough cost: tens of dollars of GPU time. (We checked: the 0.25° models don't fit on the
  home GPU, even for a single step.)
- **Jets:** check persistence and rebalancing for the new hemisphere jet features (as for 277);
  look for a southern winter subtropical jet feature; a four-season dictionary.
- **Other structures:** fronts and blocking.
- **Confirm** the key results on the full 0.25° GraphCast.

## 7. Where things are

- `FINDINGS.md`: numbered results with status (established / refuted / open) and key numbers.
- `figures/`: all plots.
- `~/graphcast-interp/` in WSL Ubuntu: code (`scripts/`), data, results, and `SETUP.md`, the
  full lab log with commands.
- Nothing is in git yet.

## Glossary

- **Activation:** the numbers a network layer computes. Here, 512 numbers per mesh point.
- **Assimilation window (4D-Var):** the 12-hour period over which ERA5 blends observations into
  its model. The water "resets" happen at window starts (10 and 22 UTC).
- **E − P:** evaporation minus precipitation; the physical source/sink of atmospheric water.
- **ERA5:** the European reanalysis, a best-estimate record of past weather and GraphCast's
  training data.
- **Geostrophic balance:** the near-equilibrium between wind and pressure patterns in the real
  atmosphere.
- **Skip path:** the encoder's per-grid-point summary that goes straight to the decoder, bypassing
  the processor.
- **SAE feature:** one direction in a layer's activity that a sparse autoencoder learned to
  isolate, ideally with one meaning.
- **TCWV:** total column water vapour, the water in a column of air; summed over the globe it
  gives total atmospheric water.
