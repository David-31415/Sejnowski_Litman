"""Runs an `lc0 leela2onnx` export in PyTorch, node by node, and keeps every node's output.

Works for any lc0 net lc0 itself can convert (SE-ResNets like T60 and T78, and transformers
with activations chessformer_lens does not build, like T2 and BT2), because it follows the
exported graph instead of rebuilding the architecture. Needs only `onnx` and `torch`.
Written by Claude for the Platonic-representation exploration.
"""
import json
import re
import subprocess
import tempfile
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper

# the plane encoder and the 4288-move layout come from the chessformer_lens library
from chessformer_lens.adapters.lc0 import _leela_all_moves, _leela_planes


def attributes_of(node):
    attributes = {}
    for attribute in node.attribute:
        attributes[attribute.name] = onnx.helper.get_attribute_value(attribute)
    return attributes


def onnx_shape(x, shape):
    # ONNX Reshape: 0 keeps that input dimension, -1 is inferred
    shape = [int(s) for s in shape]
    for i, s in enumerate(shape):
        if s == 0:
            shape[i] = x.shape[i]
    return shape


class OnnxNet:
    """graph = the export, weights = its initializers on `device`.
    run(planes (B, 112, 8, 8)) returns {node output name: tensor} for every node.
    run(planes, patch) calls patch(node output name, tensor) on each node's output and carries on from what it returns."""

    def __init__(self, onnx_file, device):
        self.graph = onnx.load(str(onnx_file)).graph
        self.device = device
        self.weights = {}
        for initializer in self.graph.initializer:
            self.weights[initializer.name] = torch.from_numpy(numpy_helper.to_array(initializer).copy()).to(device)

    @torch.no_grad()
    def run(self, planes, patch=None):
        value = dict(self.weights)
        value[self.graph.input[0].name] = planes.to(self.device)
        for node in self.graph.node:
            inputs = [value[name] for name in node.input if name]
            attributes = attributes_of(node)
            op = node.op_type
            if op == "Conv":
                bias = None
                if len(inputs) == 3:
                    bias = inputs[2]
                out = F.conv2d(inputs[0], inputs[1], bias, padding=attributes["pads"][0])
            elif op == "MatMul":
                out = inputs[0] @ inputs[1]
            elif op == "Add":
                out = inputs[0] + inputs[1]
            elif op == "Sub":
                out = inputs[0] - inputs[1]
            elif op == "Mul":
                out = inputs[0] * inputs[1]
            elif op == "Div":
                out = inputs[0] / inputs[1]
            elif op == "Relu":
                out = F.relu(inputs[0])
            elif op == "Selu":
                out = F.selu(inputs[0])
            elif op == "Mish":
                out = F.mish(inputs[0])
            elif op == "Sigmoid":
                out = torch.sigmoid(inputs[0])
            elif op == "Tanh":
                out = torch.tanh(inputs[0])
            elif op == "Softplus":
                out = F.softplus(inputs[0])
            elif op == "Sqrt":
                out = torch.sqrt(inputs[0])
            elif op == "Softmax":
                out = torch.softmax(inputs[0], dim=attributes["axis"])
            elif op == "ReduceMean":
                out = inputs[0].mean(dim=tuple(attributes["axes"]), keepdim=bool(attributes["keepdims"]))
            elif op == "LayerNormalization":
                out = F.layer_norm(inputs[0], inputs[0].shape[-1:], inputs[1], inputs[2], attributes["epsilon"])
            elif op == "Reshape":
                out = inputs[0].reshape(onnx_shape(inputs[0], inputs[1]))
            elif op == "Transpose":
                out = inputs[0].permute(attributes["perm"])
            elif op == "Shape":
                out = torch.tensor(inputs[0].shape, dtype=torch.long, device=self.device)
            elif op == "Slice":
                starts, ends = inputs[1].tolist(), inputs[2].tolist()
                if len(inputs) > 3:
                    axes = inputs[3].tolist()
                else:
                    axes = list(range(len(starts)))
                out = inputs[0]
                for start, end, axis in zip(starts, ends, axes):
                    index = [slice(None)] * out.dim()
                    index[axis] = slice(start, end)
                    out = out[tuple(index)]
            elif op == "Concat":
                out = torch.cat(inputs, dim=attributes["axis"])
            elif op == "Expand":
                out = inputs[0].expand(torch.broadcast_shapes(inputs[0].shape, tuple(inputs[1].tolist())))
            elif op == "Gather":
                out = torch.index_select(inputs[0], attributes["axis"], inputs[1].long())
            elif op == "Split":
                if len(inputs) == 2:
                    pieces = torch.split(inputs[0], inputs[1].tolist(), dim=attributes["axis"])
                else:
                    pieces = torch.chunk(inputs[0], len(node.output), dim=attributes["axis"])
                for name, piece in zip(node.output, pieces):
                    value[name] = piece
                continue
            else:
                raise NotImplementedError(f"ONNX op {op} at {node.output[0]}")
            if patch is not None:
                out = patch(node.output[0], out)
            value[node.output[0]] = out

        for name in self.weights:
            del value[name]
        return value


def planes_of(fens):
    boards = [chess.Board(fen) for fen in fens]
    return torch.stack([_leela_planes(board) for board in boards])


def lc0_moves(attention_policy_net):
    """lc0's 1858 policy moves as uci, read off an attention-policy export: its mapping table
    gathers the 4288 square-pair layout into lc0's own move order. A rank 7 to 8 move with no
    suffix is the knight promotion."""
    all_moves = _leela_all_moves()
    table = attention_policy_net.weights["/const/mapping_table"].tolist()
    return [all_moves[i] for i in table]


# a move as lc0's policy names it
def lc0_name(board, move):
    if board.turn == chess.WHITE:
        uci = move.uci()
    else:
        # lc0 shows Black's positions mirrored, so its policy names Black's moves as if played from the bottom
        mirrored = chess.Move(chess.square_mirror(move.from_square), chess.square_mirror(move.to_square), move.promotion)
        uci = mirrored.uci()
    if board.is_castling(move):
        # lc0 writes castling as king takes rook
        if chess.square_file(move.to_square) == 6:
            uci = "e1h1"
        else:
            uci = "e1a1"
    if uci.endswith("n"):
        uci = uci[:-1]
    return uci


def top_move(policy_logits, fen, moves):
    """Highest-logit legal move for a fen, and its probability among legal moves."""
    board = chess.Board(fen)
    index_of_move = {uci: i for i, uci in enumerate(moves)}
    legal_uci = []
    legal_logits = []
    for move in board.legal_moves:
        legal_uci.append(move.uci())
        legal_logits.append(float(policy_logits[index_of_move[lc0_name(board, move)]]))
    p = np.exp(np.array(legal_logits) - max(legal_logits))
    p = p / p.sum()
    best = int(np.argmax(p))
    return legal_uci[best], float(p[best]), dict(zip(legal_uci, p))


LC0 = "/opt/homebrew/bin/lc0"
LC0_MOVE_FILE = Path(__file__).with_name("data") / "lc0_moves_1858.json"      # lc0's policy moves in its own order


class NodeHooks:
    """Stands in for a torch module at one node of the export: register_forward_hook(hook) works on it as on a module,
    and the hook is handed that node's tokens (B, 64, channels) and may return replacements."""

    def __init__(self):
        self.hooks = []

    def register_forward_hook(self, hook):
        self.hooks.append(hook)
        return SimpleNamespace(remove=partial(self.hooks.remove, hook))


class OnnxEngine:
    """A convolutional Leela (T60 and its kind), which chessformer_lens cannot build, behind the few engine calls
    the Platonic notebook makes.

    engine = OnnxEngine(net_file)        converts the .pb.gz with `lc0 leela2onnx` and loads the export
    engine.readout_points()              [(node, "e"), (node, "m0"), (node, "m1"), ...]: the input convolution, then
                                         the output of each residual block
    engine._forward_batch(boards)        policy logits (B, 1858); every readout lands in engine._activations[node]
                                         as (B, 64, channels), token = square in the mover's frame (Black mirrored)
    engine.evaluate_batch(boards)        [{"policy": [(uci, p), ...] best first}, ...]
    engine.move_info(board, move)        {"uci", "san", "idx", "from", "to"}: the move, given as san or uci, its place
                                         in the policy logits, and its two squares as token indices
    engine.hook_points[node]             register_forward_hook(engine._patch_hook(replace)) on it swaps that readout's
                                         tokens for replace(tokens) in the next forward pass, as on a chessformer_lens
                                         engine; `with engine.no_capture():` leaves engine._activations alone
    engine.move_tokens(boards, moves)    {step: (n_moves, 2 · channels)}: each move's from-square token and
                                         to-square token end to end, as chessformer_lens gives for a transformer

    The elo arguments are there to match the other engines and are ignored.
    """

    def __init__(self, net_file, device="mps"):
        net_file = Path(net_file)
        with tempfile.TemporaryDirectory() as folder:
            onnx_file = Path(folder) / "net.onnx"
            subprocess.run([LC0, "leela2onnx", f"--input={net_file}", f"--output={onnx_file}"],
                           check=True, capture_output=True)
            self.net = OnnxNet(onnx_file, device)
        self.device = device
        self.moves = json.loads(LC0_MOVE_FILE.read_text())
        self.index_of_move = {uci: i for i, uci in enumerate(self.moves)}

        self.readouts = []
        n_blocks = 0
        for node in self.net.graph.node:
            name = node.output[0]
            if re.fullmatch(r"/inputconv/(relu|mish)", name):
                self.readouts.append((name, "e"))
            elif re.fullmatch(r"/block\d+/conv2/(relu|mish)", name):
                # a block's output, after its skip connection
                self.readouts.append((name, f"m{n_blocks}"))
                n_blocks += 1
        self.arch = SimpleNamespace(n_layers=n_blocks, display_name=net_file.name)
        self._activations = {}
        self._capture = True
        self.hook_points = {}
        for node, step in self.readouts:
            self.hook_points[node] = NodeHooks()

    def readout_points(self):
        return list(self.readouts)

    # a forward hook that swaps a readout's tokens for replace(tokens)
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

    # the runner calls this on every node's output; only a readout with a hook registered is changed
    def _hooked(self, node, out):
        if node not in self.hook_points:
            return out
        elif len(self.hook_points[node].hooks) == 0:
            return out
        else:
            n_boards, channels = out.shape[0], out.shape[1]
            tokens = out.permute(0, 2, 3, 1).flatten(1, 2)      # (B, 64, channels), as _activations holds them
            for hook in self.hook_points[node].hooks:
                tokens = hook(None, None, tokens)
            return tokens.reshape(n_boards, 8, 8, channels).permute(0, 3, 1, 2)

    def _forward_batch(self, boards, elo=None):
        planes = torch.stack([_leela_planes(board) for board in boards])
        value = self.net.run(planes, self._hooked)
        if self._capture:
            for node, step in self.readouts:
                # (B, channels, 8, 8) to (B, 64, channels): one token per square, as in the transformers
                self._activations[node] = value[node].permute(0, 2, 3, 1).flatten(1, 2)
        return value["/output/policy"]

    def evaluate_batch(self, boards, elo=None):
        logits = self._forward_batch(boards).float().cpu()
        results = []
        for row, board in enumerate(boards):
            uci, p, p_of_move = top_move(logits[row], board.fen(), self.moves)
            ranked = sorted(p_of_move, key=p_of_move.get, reverse=True)
            results.append({"policy": [(uci, float(p_of_move[uci])) for uci in ranked]})
        return results

    def move_info(self, board, move):
        # san or uci, as chessformer_lens takes either
        if re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?", move):
            move = chess.Move.from_uci(move)
        else:
            move = board.parse_san(move)
        sq_from, sq_to = move.from_square, move.to_square
        if board.turn == chess.BLACK:
            # lc0 shows Black's positions mirrored, so the mover is always at the bottom
            sq_from, sq_to = chess.square_mirror(sq_from), chess.square_mirror(sq_to)
        return {"uci": move.uci(), "san": board.san(move), "idx": self.index_of_move[lc0_name(board, move)],
                "from": sq_from, "to": sq_to}

    def move_tokens(self, boards, moves, elo=None):
        board_of, sq_from, sq_to = [], [], []
        for row, (board, board_moves) in enumerate(zip(boards, moves)):
            for san in board_moves:
                info = self.move_info(board, san)
                board_of.append(row)
                sq_from.append(info["from"])
                sq_to.append(info["to"])
        self._forward_batch(boards)
        tokens = {}
        for node, step in self.readouts:
            activation = self._activations[node].float().cpu()
            tokens[step] = torch.cat([activation[board_of, sq_from], activation[board_of, sq_to]], dim=-1)
        return tokens
