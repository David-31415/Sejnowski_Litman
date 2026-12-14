# All Strong Chess AIs Are Alike: Evidence for the Platonic Representation Hypothesis | [Paper 📄](https://arxiv.org/abs/2612.09309)
| [David Litman](https://davidlitman.com) and [Terrence J. Sejnowski](https://www.salk.edu/scientist/terrence-sejnowski/).

The code, data and dataset release for the paper. It takes up the Platonic representation hypothesis on public chess networks that differ in training data, training objective, tokenization scheme, architecture, and size.

![Stitching Leela CNN into Leela T82](figures/stitching_film_v2.gif)

*One result, that we can stitch two halves of a CNN and Transformer chess model and still have a strong engine*

## Files

| File | What it is |
|---|---|
| `Chessformer_Platonic_Representation_Hypothesis.ipynb` | The notebook. Every figure and number in the paper comes from it. |
| `onnx_torch.py` | Runs Leela T60, a convolutional network that chessformer_lens does not build, from lc0's own ONNX export. |
| `dsc_engine.py` | Runs DSC-150M. The model code is re-typed from [chessds-dsc](https://github.com/ChessDS/chessds-dsc) (GPL-3.0). |
| `data/positions.json` | The 3,000 positions used for representational alignment, stitching and playing strength. |
| `data/labels_sample0.json` | Stockfish's loss in pawns for every legal move of the 1,000 scored positions. |
| `data/lc0_moves_1858.json` | Leela's move order, needed to read T60's output. |
| `data/lichess_blunder_dataset.json` | **The Lichess Blunder Dataset** |
| `requirements.txt` | The Python packages the notebook needs. |

Running the notebook takes Python 3.12, then `pip install -r requirements.txt`. [Stockfish](https://stockfishchess.org) and [lc0](https://lczero.org) must be installed; their paths are set in the notebook and at the top of `onnx_torch.py`. Maia-3, Leela T82, Leela BT4 and Searchless download themselves on first use. The T82 training checkpoints, the T60 networks and [DSC-150M](https://huggingface.co/ChessDS/DSC-150M-FEN) have to be placed in `~/.cache/chessformer_lens/` by hand. The first cells rebuild the blunder files by mining a month of Lichess games and labelling every legal move with Stockfish, which takes a long time.

## The Lichess Blunder Dataset
**Also available on Hugging Face @ https://huggingface.co/datasets/davidlitman/lichess-blunder-dataset.**

`data/lichess_blunder_dataset.json` holds 12,500 blunders played by humans in rated Lichess blitz games, 2,500 in each of five rating bands (under 1000, 1000-1400, 1400-1800, 1800-2200, 2200+). Each one comes with Stockfish's loss in pawns for every legal move in the position, so a blunder can be compared with the good moves it was chosen over.

- Mined from the September 2026 Lichess games, scored with Stockfish at depth 12.
- Each blunder has the game id, the position as a FEN, the move played, the player's rating and band, whether it is greedy (a capture of a piece worth at least the piece that moves) or careless, and the loss of every legal move. The file's `about` entry describes every field.

```python
import json
blunders = json.load(open("data/lichess_blunder_dataset.json"))["blunders"]
```

## License

The code is under the MIT license (`LICENSE`), except `dsc_engine.py`, which is re-typed from chessds-dsc and stays under GPL-3.0 (`LICENSE-GPL-3.0`). The Lichess Blunder Dataset and the position files in `data/` are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (`data/LICENSE`).

## What comes next

NeuroAI, Chunking, and Terry's hypothesis that attention plays the role the striatum and basal ganglia play over the cortex.

> "Transformers only predict the next word.  This is enough to download the world's knowledge.  
> The Basal Ganglia only predicts the next reward.  This is enough to download all the experiences of a lifetime."  
> — Terry Sejnowski
