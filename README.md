# Splendor RL Agent

A reinforcement learning agent that learned two-player Splendor by playing against itself. You can play against it, ask for hints in the solver, and analyze your moves against the agent.

**[Try it in your browser](https://pndablob.github.io/games/splendor)**

![A game in progress](screenshot.png)

It plays to 15 or 21 points, with a separate network for each.

## How it works

- **Network:** a small value network that estimates the chance of winning from a position. Every card goes through the same layer and the results are added up for the board and each player's reserved cards, so card order doesn't matter. The best ones, `wide2p_15` and `wide2p_21`, have about 157,000 and 334,000 parameters.
- **Learning:** $TD(\lambda)$ on self-play. Each estimate is pulled toward the estimates that follow it and the final result.
- **Picking a move:** it scores the position after every legal move, then looks one reply ahead on the most promising ones. It never sees the deck or your face-down cards.

## Run it

```py
pip install -r requirements.txt
python gui.py
```

This opens the game in your browser, with a tab for training your own agent. The first start takes a little longer.

## Train your own

Training uses [PyTorch](https://pytorch.org/get-started/locally/). Install the CUDA version to use your GPU, then:

```py
python train_gpu.py --points 21 --size 3 --total-games 1000000 --out new21
```

`--points` can be 15 or 21, and `--size` sets how wide the network is. To keep training one you already have, use `--resume new21` with a new `--out` name. Networks weights are saved in `weights/`.

## Test it

```py
python evaluate.py new21 wide2p_21 --points 21 --games 4000
```

This plays your agent against the included one. Above 50% means yours is better.
