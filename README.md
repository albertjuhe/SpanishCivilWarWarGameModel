# Spanish Civil War AI Model
Model able to play this game: https://github.com/albertjuhe/SpanishCivilWarWarGame and learn

## SimpleModel
First model train against challenges, 91 hexagons, first approach
Datage generated from https://github.com/albertjuhe/SpanishCivilWarWarGame challenges /dataset

## HexPolicyModel
Second model, built from scratch for full campaigns on the 1,571-hexagon map.
It uses a cross-attention architecture: a per-hexagon encoder produces one vector
per hexagon, a per-action encoder produces one query per legal action, and
cross-attention lets each legal action attend over all 1,571 hexagons to build
its context before a scorer assigns one logit per action.
Training is imitation learning (behavior cloning) on recorded campaigns with
cross-entropy over the legal actions. See `HexPolicyModel/README.md`.
