"""ChessDS DSC for the Platonic notebook: a second network trained on human games, behind the few chessformer_lens
engine calls that Tests 1 and 2 make. chessformer_lens has no adapter for it yet.

The model and the board encoding are re-typed from chessds-dsc v0.1.0 (GPL-3.0, Albert W. Hamood),
https://github.com/ChessDS/chessds-dsc. Weights: https://huggingface.co/ChessDS/DSC-150M-FEN, kept in
~/.cache/chessformer_lens/dsc/. Written by Claude.
"""
import json
import re
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

DSC_FOLDER = Path.home() / ".cache/chessformer_lens/dsc"
ELO_SCALE = 5000
TOKEN_DIM = 104       # 8 boards x 12 pieces, 4 castling, 1 en passant, 2 repetition, 1 halfmove clock
PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
PROMO_CODE = {None: 0, chess.QUEEN: 0, chess.ROOK: 1, chess.BISHOP: 2, chess.KNIGHT: 3}
CLASSICAL = 4         # time control code
FIDE = 1              # rating system code
OTB = 1               # venue code: over the board


class SoftElo(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(dim))
        self.s = nn.Parameter(torch.zeros(dim))

    def forward(self, elo):
        t = torch.clamp(elo.float() / ELO_SCALE, 0.0, 1.0).unsqueeze(-1)
        return self.w + (self.s - self.w) * t


# the attention bias made from the whole position, DSC's version of Leela's smolgen
class GeometricBias(nn.Module):
    def __init__(self, arch, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = arch["gab_head_dim"]
        self.compress = nn.Linear(arch["width"], arch["gab_compress"], bias=False)
        self.hidden = nn.Linear(64 * arch["gab_compress"], arch["gab_hidden"])
        self.ln_hidden = nn.LayerNorm(arch["gab_hidden"])
        self.heads = nn.Linear(arch["gab_hidden"], n_heads * arch["gab_head_dim"])
        self.ln_heads = nn.LayerNorm(n_heads * arch["gab_head_dim"])

    def forward(self, x, shared):
        b = x.shape[0]
        z = self.compress(x).reshape(b, -1)
        z = self.ln_hidden(F.gelu(self.hidden(z)))
        z = self.ln_heads(F.gelu(self.heads(z)))
        z = z.reshape(b, self.n_heads, self.head_dim)
        return torch.matmul(z, shared).reshape(b, self.n_heads, 64, 64)


class Block(nn.Module):
    def __init__(self, arch, n_heads):
        super().__init__()
        d = arch["width"]
        self.n_heads = n_heads
        self.head_dim = arch["head_dim"]
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.gab = GeometricBias(arch, n_heads)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, arch["mlp_mult"] * d)
        self.fc2 = nn.Linear(arch["mlp_mult"] * d, d)

    def forward(self, x, shared):
        b, n, d = x.shape
        h = self.ln1(x)
        bias = self.gab(h, shared)
        qkv = self.qkv(h).reshape(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class PolicyHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.promo = nn.Linear(d, 3)      # rook, bishop, knight offsets on the queen logit

    def forward(self, x):
        q, k = self.q(x), self.k(x)
        base = torch.matmul(q, k.transpose(1, 2)) / q.shape[-1] ** 0.5       # (B, from, to)
        offset = self.promo(k).unsqueeze(1)                                  # (B, 1, to, 3)
        logits = torch.cat([base.unsqueeze(-1), base.unsqueeze(-1) + offset], dim=-1)
        return logits.reshape(x.shape[0], 64 * 64 * 4)


# only here so the weights load with every name matched; the notebook does not read the value head
class WdlHead(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, 3)


class DSCModel(nn.Module):
    """tokens (B, 64, 104) and the conditioning -> policy logits (B, 16384), index (from · 64 + to) · 4 + promotion."""

    def __init__(self, arch):
        super().__init__()
        d = arch["width"]
        n_heads = d // arch["head_dim"]
        self.elo_mover = SoftElo(arch["elo_dim"])
        self.elo_opp = SoftElo(arch["elo_dim"])
        self.emb_tc = nn.Embedding(6, arch["cond_dim"])
        self.emb_rsys = nn.Embedding(4, arch["cond_dim"])
        self.emb_venue = nn.Embedding(3, arch["cond_dim"])
        self.emb_hist = nn.Embedding(8, arch["cond_dim"])
        self.in_proj = nn.Linear(TOKEN_DIM + 2 * arch["elo_dim"] + arch["cond_dim"], d)
        self.gab_shared = nn.Parameter(torch.zeros(arch["gab_head_dim"], 64 * 64))
        self.blocks = nn.ModuleList([Block(arch, n_heads) for _ in range(arch["n_layers"])])
        self.ln_f = nn.LayerNorm(d)
        self.policy = PolicyHead(d)
        self.wdl = WdlHead(d, arch["wdl_hidden"])

    def forward(self, tokens, elo, time_control, rating_system, venue):
        b = tokens.shape[0]
        code = torch.zeros(b, dtype=torch.long, device=tokens.device)
        cond = self.emb_tc(code + time_control) + self.emb_rsys(code + rating_system)
        cond = cond + self.emb_venue(code + venue) + self.emb_hist(code)      # 0 previous boards
        elo = torch.full((b,), float(elo), device=tokens.device)
        cond = torch.cat([self.elo_mover(elo), self.elo_opp(elo), cond], dim=-1)

        feats = tokens.float()
        feats[:, :, TOKEN_DIM - 1] *= 0.01                                    # halfmove clock / 100
        x = self.in_proj(torch.cat([feats, cond.unsqueeze(1).expand(-1, 64, -1)], dim=-1))
        for block in self.blocks:
            x = block(x, self.gab_shared)
        return self.policy(self.ln_f(x))


# (64, 104) tokens of one position in the mover's frame: token i = square i when White is to move, and the
# vertically flipped square with the colors swapped when Black is, as upstream. The single board fills all 8
# history slots.
def tokens_of(board):
    halfmove_clock = board.halfmove_clock
    if board.turn == chess.BLACK:
        board = board.mirror()
    planes = np.zeros((64, 12), dtype=np.uint8)
    column = 0
    for color in [chess.WHITE, chess.BLACK]:
        for piece_type in PIECE_TYPES:
            for square in board.pieces(piece_type, color):
                planes[square, column] = 1
            column += 1
    tokens = np.zeros((64, TOKEN_DIM), dtype=np.uint8)
    tokens[:, :96] = np.tile(planes, (1, 8))
    tokens[:, 96] = board.has_kingside_castling_rights(chess.WHITE)
    tokens[:, 97] = board.has_queenside_castling_rights(chess.WHITE)
    tokens[:, 98] = board.has_kingside_castling_rights(chess.BLACK)
    tokens[:, 99] = board.has_queenside_castling_rights(chess.BLACK)
    if board.ep_square is not None and board.has_legal_en_passant():
        tokens[board.ep_square, 100] = 1
    tokens[:, 103] = min(halfmove_clock, 100)
    return tokens


class DSCEngine:
    """DSC with the chessformer_lens calls the Platonic cells use, and nothing else.

    engine = DSCEngine("150m")
    engine.readout_points()             [(hook name, "e"), (hook name, "m0"), (hook name, "m1"), ...]: the input
                                        projection, then one per layer
    engine._forward_batch(boards, elo)  policy logits (B, 16384); each layer's output (B, 64, width) lands in
                                        engine._activations[hook name]
    engine.evaluate_batch(boards, elo)  [{"policy": [(uci, p), ...] best first}, ...]
    engine.move_info(board, move)       {"uci", "idx", "from", "to"}: the move, given as san or uci, its place in
                                        the logits, and its two squares as token indices (mirrored for Black)
    engine.move_tokens(boards, moves)   {step: (n_moves, 2 · width)}: each move's from-square token and to-square
                                        token end to end, as chessformer_lens gives
    engine.hook_points[hook name]       the layer, for register_forward_hook(engine._patch_hook(replace))

    elo = None gives the rating the weights were tuned at (2578). Time control, rating system and venue are fixed
    at classical, FIDE and over the board, the setting of its fine-tuning games.
    """

    def __init__(self, size="150m", device="mps"):
        weights_file = DSC_FOLDER / f"dsc-{size}-fen" / f"dsc-{size}-fen-v1.safetensors"
        config = json.loads(weights_file.with_suffix(".json").read_text())
        self.model = DSCModel(config["architecture"])
        self.model.load_state_dict(load_file(str(weights_file)), strict=True)      # every name and shape matches
        self.model.to(device).eval()
        self.device = device
        self.default_elo = config["defaults"]["elo"]
        self.arch = SimpleNamespace(n_layers=config["architecture"]["n_layers"])

        self.hook_points = {}
        self._activations = {}
        self._capture = True
        self.hook_points["in_proj"] = self.model.in_proj
        self.model.in_proj.register_forward_hook(self._capture_hook("in_proj"))
        for layer, block in enumerate(self.model.blocks):
            hook_name = f"block_{layer:02d}"
            self.hook_points[hook_name] = block
            block.register_forward_hook(self._capture_hook(hook_name))

    def _capture_hook(self, hook_name):
        def hook(module, inputs, output):
            if self._capture:
                self._activations[hook_name] = output.detach()
        return hook

    # a forward hook that swaps a layer's output for replace(output)
    def _patch_hook(self, replace):
        def hook(module, inputs, output):
            return replace(output)
        return hook

    @contextmanager
    def no_capture(self):
        self._capture = False
        try:
            yield
        finally:
            self._capture = True

    def readout_points(self):
        return [("in_proj", "e")] + [(f"block_{layer:02d}", f"m{layer}") for layer in range(self.arch.n_layers)]

    def _forward_batch(self, boards, elo=None):
        if elo is None:
            elo = self.default_elo
        tokens = torch.from_numpy(np.stack([tokens_of(board) for board in boards])).to(self.device)
        with torch.no_grad():
            return self.model(tokens, elo, CLASSICAL, FIDE, OTB)

    def move_info(self, board, move):
        # san or uci, as chessformer_lens takes either
        if re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?", move):
            move = chess.Move.from_uci(move)
        else:
            move = board.parse_san(move)
        sq_from, sq_to = move.from_square, move.to_square
        if board.turn == chess.BLACK:
            sq_from, sq_to = chess.square_mirror(sq_from), chess.square_mirror(sq_to)
        return {"uci": move.uci(), "idx": (sq_from * 64 + sq_to) * 4 + PROMO_CODE[move.promotion],
                "from": sq_from, "to": sq_to}

    def move_tokens(self, boards, moves, elo=None):
        board_of, sq_from, sq_to = [], [], []
        for row, (board, board_moves) in enumerate(zip(boards, moves)):
            for san in board_moves:
                info = self.move_info(board, san)
                board_of.append(row)
                sq_from.append(info["from"])
                sq_to.append(info["to"])
        self._forward_batch(boards, elo)
        tokens = {}
        for hook_name, step in self.readout_points():
            activation = self._activations[hook_name].float().cpu()
            tokens[step] = torch.cat([activation[board_of, sq_from], activation[board_of, sq_to]], dim=-1)
        return tokens

    def evaluate_batch(self, boards, elo=None):
        logits = self._forward_batch(boards, elo).float().cpu()
        results = []
        for row, board in enumerate(boards):
            ucis = [move.uci() for move in board.legal_moves]
            index = [self.move_info(board, uci)["idx"] for uci in ucis]
            p = torch.softmax(logits[row, index], dim=0)
            policy = []
            for i in torch.argsort(p, descending=True).tolist():
                policy.append((ucis[i], p[i].item()))
            results.append({"policy": policy})
        return results
