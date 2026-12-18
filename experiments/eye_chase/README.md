# Can eyes help a walker catch moving prey?

## Single-cube follow-up

Run `bash experiments/eye_chase/train cube 33 8` from the project root to
start a 300-generation trial. Each role has 100 individuals, with 5 elites
copied unchanged and 95 offspring per generation. Both roles start as single cubes without eyes,
motors or limbs. Generation zero is unmutated. Every subsequent non-elite
offspring gets one to five mutations. Eye and topology mutations are enabled.
The surface gap along X is 1 m and each body part costs 0.001 fitness.
The trial keeps the paired response weight of 1,
the 14-part limit and the graph controller from the close-start experiment.
Use the measurement commands below with `cube_100_33` as the run name.

The earlier `cube_31` and `cube_32` pilots used eight individuals and two
elites per role. Across 301 checkpoints per run,
the winning predator had eyes at 11 checkpoints in seed 31 and 21 in seed 32.
No winning prey had eyes. No checkpoint winner had a path from an eye to a
motor. Both final predators had zero motors and made no contact with the
moving reference in eight starts each. Muting vision left all four final
champions' results unchanged. These counts describe the winners only.

## Original pilot

The original pilot compares 300-generation runs of `walking_predator_prey`. Every
founder has one 360° eye. The experiment tests retention and use of that eye.
It cannot establish how often an eyeless ancestor would evolve a new eye.

## Protocol

Each run starts two populations of eight. Tournament size is three. Each
walker gets two three-second trials per generation, with two physics steps
per control update. The arena is 8 m wide. Energy costs stay at 1e-6 per
unit of integrated squared motor effort in every condition. Generation zero
is the initial population. The final comparison always uses generation 300.

In the first two conditions each walker meets two opponents, both from
the usual side. The other conditions use the same trial budget on one
opponent twice. The prey starts ahead once and behind once, with both
walkers facing +X. The lateral offset changes with the generation.

`--paired-chase-weight W` adds **W × tanh((dx1 − dx2) / 2)** to the mean
fitness and movement bonus. Each dx is the walker's net X travel in meters.
Predators should move toward the prey, and prey should move away. This
requires opposite travel directions across the two trials for either role.
The bonus can also come from moving in only one trial or being pushed.
There is no reward for eye count. At W = 1 the bonus can outweigh contact,
so compare held-out performance before drawing conclusions.

| Variant | Change from the named comparison |
| --- | --- |
| standard | Original graph seed, per-body cost 0.001, one elite, three initial mutations, one to five per child, 0.75 m starting gap |
| free | standard with zero per-body cost, including eyes |
| paired | free with paired starts and W = 0 |
| response | paired with W = 0.25 |
| bearing | response with the two experimental seeds, a 14-part limit, one initial mutation and one or two per child |
| strong | bearing with W = 1, two elites and one mutation per child |
| raw | strong with the original graph seed for both roles |
| close | strong with a 0.35 m gap and topology mutations disabled |
| stock | close with the original graph seed for both roles |

The experimental seeds use the same anatomy as `examples/chaser_eye_graph.json`.
One extra graph neuron computes the cosine of the existing azimuth in radians,
so both sides of the angle discontinuity behind the walker give similar
values. Its initial stride weight is +0.16 in the predator and −0.16 in the
prey, chosen after testing several weights against a box. The sensor itself
is unchanged. These seeds give the roles an initial bias. In close and
stock, connections cannot be added or deleted. Existing eyes can still
turn into ordinary parts and eligible leaves can become eyes. The brain,
joints and body dimensions can still mutate.

## How to repeat

Run from the project root, with a fresh seed or an unused output directory.

```bash
bash experiments/eye_chase/train close 33 8
conda run -n mujoco --no-capture-output python -m experiments.eye_chase.measure runs/eye_chase/close_33
conda run -n mujoco --no-capture-output python -m experiments.eye_chase.measure runs/eye_chase/close_33 --generation -1
conda run -n mujoco --no-capture-output python -m experiments.eye_chase.measure runs/eye_chase/close_33 --partner
```

The training arguments are variant, seed and worker count. The measurement
script accepts several run directories and writes per-trial and summary CSVs
inside each one. The viewer replays the ordinary forward start of the chosen
generation with both champions. The training score also includes the reverse
start and may refer to other opponents from the population.

## Evaluation

For each role, the reference is the original graph walker with its eye inputs
held at zero. It walks away from a tested predator or toward a tested prey.
Four placements (surface gaps 0.35, 0.55, 0.90 and 1.15 m, heading offsets
0°, 18°, −18° and 0°) are each tested on both sides. Every test lasts five
seconds at the standard four physics substeps. The same test is repeated
with just the focal walker's eye inputs set to zero, preserving its mass
and controller. The partner test substitutes the other champion, with its
vision intact and both walkers facing +X. Only pairs with both replays
completed are averaged.

- **Gain** measures how much the focal animal reduces separation as predator
  or increases it as prey, compared with staying at its start along the
  opponent's recorded trajectory. Positive is better. It is time-averaged.
- **Contact** counts time in actual cross-body collision. A brief touch can
  be incidental. Check separation and gain too.
- **Wired** means a path with nonzero weights through used neuron inputs
  from an eye to a motor. A path alone does not prove useful vision.
- **Recent** counts the winning checkpoints in generations 251 through 300,
  which can repeat a genotype. These counts are not independent replicates.

## Results of 12 runs

**Use close for eye retention.** Both close runs retained a connected eye
in both roles in all 50 final checkpoints. The stock and strong variants
each achieved that in one of two runs. None of the other six single-seed
conditions finished with a connected eye in either role. In response, the
final predator had eight eyes and no motors. All founders already had eyes,
and more than one parameter changed between some variants. These small
samples do not establish an optimal weight or isolate the effect of each
change.

**Pursuit was uneven.** The table shows how much enabling the predator's eyes
reduced mean separation from the moving reference in five-second trials at
four physics substeps. Positive values favor vision. The final column is the
average contact time against the coevolved prey, with both animals seeing
versus only the predator muted.

| Run | Prey ahead | Prey behind | Coevolved contact, seeing / muted |
| --- | ---: | ---: | ---: |
| close 31 | −0.005 m | +0.625 m | 0 / 0 s |
| close 32 | +0.009 m | −0.035 m | 0.287 / 0.202 s |
| strong 31 | +0.004 m | +0.480 m | 0 / 0 s |
| stock 32 | +0.096 m | −0.035 m | 0.130 / 0.042 s |

- The close 31 predator gained 0.310 m on the reference versus 0.029 m
  for its unmutated founder. Its mean motor effort integral fell from 2,973
  to 532. It mostly learned to move when the prey started behind it.
- Close 32 illustrates sensitivity to physics resolution. Vision reduced
  mean separation by 0.273 m at the two training substeps. With four
  substeps it increased separation by 0.013 m. Use `--substeps 2` with
  the measurement command for this diagnostic.
- None of the four predators with a connected eye caught the moving
  reference in eight trials each. The free predator touched it in four
  trials, but averaged just 0.026 s of contact, had no eyes and increased
  separation relative to staying still.
- The strong 31 prey showed the clearest escape response. Vision increased
  its mean distance from the reference by 0.241 m and reduced contact from
  0.103 to 0.023 s. Both starting sides improved. The close 31 prey cut
  contact from 0.188 to 0.106 s.
- For a viewer example, open `eye_chase/stock_32` at generation **125**.
  In that particular three-second forward replay the predator maintained
  contact for 0.730 s, falling to zero with its eyes muted. This checkpoint
  was chosen for illustration after looking at replays. It did not catch
  the independent reference, and it is excluded from the final comparison.

[Comparison CSV](comparison.csv) includes the two distinct founders at
generation −1, every final champion against the reference, selected partner
matches and two-substep checks. The last two columns show the separation
benefit of vision in meters for each start. `caught` is the fraction of
trials with any touch. For bearing 31, raw 31 and strong 32 the prey did
not fit in the starting zone on two of the eight starts, leaving six valid
pairs each. All predator comparisons have eight pairs.

A follow-up could reward progress on the weaker of the two starts and
repeat selection at four substeps. That would test the main failure modes
observed here. The launcher preserves the original seeds and gaps for the
historical variants even after the change to single-cube defaults.
