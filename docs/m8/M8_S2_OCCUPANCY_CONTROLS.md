# Does candidate occupancy add latency information?

Exploratory CPU analysis of the [December 13 sizing aggregate](M8_S2_COLAB_SIZING.md),
SHA-256 `def87881e22cab7911974ba764fe0fe581f5b116af6f651be5cff0909ed689ad`.
No new detector calls. This analysis is outside the frozen S2 endpoints.

## Held-out source frames

Exclude the four warmups. Check the two distinct process records for each condition
against their point counts, CPU analytical candidate pillar counts and row identities.
Average synchronized elapsed milliseconds within each pair. For the shared-geometry
sensitivity, also average C2 and D2 within each frame after checking identical selected
row hashes, point counts and pillar counts. Their lag features differ. Keep F2 distinct.

Fit ordinary least squares with an intercept on all but one drive/frame, then predict
every observation for the omitted frame. Repeat for each frame. Each retained observation
has equal weight in the pooled mean absolute error below (ms). B indicates B2. Without
B2, B alone predicts the training mean and B plus pillars reduces to pillars alone.

| Selection | Rows / frames | Points | Pillars | B | B + pillars | Points + pillars |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 16 / 9 | 29.43 | 37.08 | 29.32 | 15.61 | 15.50 |
| Exclude B2 | 12 / 7 | 21.07 | 13.84 | 30.10 | 13.84 | 14.96 |
| Combine C2/D2 | 12 / 9 | 27.82 | 43.75 | 27.76 | 16.32 | 16.25 |
| Combine and exclude B2 | 8 / 7 | 18.10 | 15.66 | 28.15 | 15.66 | 14.53 |

B2 occupies a different point-count range (1.34–1.35 million versus 729,035–739,547).
Arm membership recovers almost all the point-only signal in the pooled fit. Even in
the narrower range, adding pillars to points reduces held-out error by 6.11 ms, or
3.57 ms after combining shared geometry. The ranking of pillars alone and the joint
fit reverses after combining. Four B2 observations cannot support a reliable separate fit.

These deliberately selected stress cases come from a single KITTI drive and sensor.
Candidate pillars are a geometric proxy. Scheduling noise, scene content and other
arm differences remain possible explanations. Test the [cross-sensor budgeting
hypothesis](../ROADMAP.md) on held-out sequences and sensors before using it to
choose sweeps. Include occupancy-estimation overhead in the budget.
