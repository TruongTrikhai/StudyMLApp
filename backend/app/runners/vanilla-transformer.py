"""A small post-norm encoder–decoder with a reproducible CPU reference."""

from contextlib import ExitStack, contextmanager
from math import log, sqrt
from typing import Annotated

import torch
from pydantic import Field, TypeAdapter
from torch import nn
from torch.nn import functional as F

from ..protocol import DType, Tensor
from ..torch_runtime import snapshot
from .base import BaseRunner


VOCABULARY = ["<pad>", "<bos>", "<eos>", "red", "fox", "runs"]
PAD, BOS = 0, 1
WIDTH, HEADS, FEEDFORWARD = 8, 2, 16
Token = Annotated[int, Field(strict=True, ge=0, lt=len(VOCABULARY))]
Sequence = Annotated[list[Token], Field(min_length=1, max_length=32)]
token_pair = TypeAdapter(tuple[Sequence, Sequence])


class EncoderDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        options = dict(d_model=WIDTH, nhead=HEADS, dim_feedforward=FEEDFORWARD, dropout=0.0,
                       batch_first=True, device="meta", dtype=torch.float32)
        self.embedding = nn.Embedding(len(VOCABULARY), WIDTH, padding_idx=PAD, device="meta", dtype=torch.float32)
        self.encoder = nn.TransformerEncoderLayer(**options)
        self.decoder = nn.TransformerDecoderLayer(**options)
        self.readout = nn.Linear(WIDTH, len(VOCABULARY), device="meta", dtype=torch.float32)

    def embed(self, tokens):
        position = torch.arange(len(tokens), dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, WIDTH, 2, dtype=torch.float32) * (-log(10000.0) / WIDTH))
        angles = position * frequency
        encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).reshape(len(tokens), WIDTH)
        return self.embedding(tokens) * sqrt(WIDTH) + encoding

    def encode(self, source, encoder_mask):
        return self.encoder(self.embed(source), src_mask=encoder_mask)

    def decode(self, target, memory, decoder_mask, cross_mask):
        decoded = self.decoder(self.embed(target), memory, tgt_mask=decoder_mask, memory_mask=cross_mask)
        return decoded, self.readout(decoded)

    def forward(self, source, target, encoder_mask, decoder_mask, cross_mask):
        memory = self.encode(source, encoder_mask)
        decoded, logits = self.decode(target, memory, decoder_mask, cross_mask)
        return memory, decoded, logits


def build_model(seed: int):
    model = EncoderDecoder().to_empty(device="cpu")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.ndim == 2:
                nn.init.xavier_uniform_(parameter, generator=generator)
            elif name.endswith("weight"):  # LayerNorm scale
                parameter.fill_(1.0)
            else:
                parameter.zero_()
        model.embedding.weight[PAD].zero_()
    return model.eval()


def byte_tensor(tensor_id, value):
    array = value.to(torch.uint8).contiguous().numpy()
    return Tensor(tensor_id, DType.U8, array.shape, array.tobytes())


@contextmanager
def capture_attention(modules):
    """Record unbatched projections and per-head probabilities from the same forward pass."""
    captured = {}

    def request_weights(module, args, kwargs):
        return args, {**kwargs, "need_weights": True, "average_attn_weights": False}

    def record(module, inputs, output):
        projections = []
        for tokens, weight, bias in zip(inputs, module.in_proj_weight.chunk(3), module.in_proj_bias.chunk(3), strict=True):
            projected = F.linear(tokens, weight, bias)
            projections.append(projected.unflatten(-1, (module.num_heads, module.head_dim)).transpose(0, 1))
        captured[module] = (*projections, output[1])

    with ExitStack() as hooks:
        for module in modules:
            hooks.callback(module.register_forward_pre_hook(request_weights, with_kwargs=True).remove)
            hooks.callback(module.register_forward_hook(record).remove)
        yield captured


def head_tensors(start, projections):
    return [snapshot(i, item) for i, item in enumerate(projections, start=start)]


class Runner(BaseRunner):
    def steps(self, dataset: list, params: dict):
        if self.cancel_event.is_set():
            return
        replay = params == {"decoder_mode": "prefixes"}
        if params and not replay:
            raise ValueError("The Transformer supports a full pass or decoder prefix replay.")
        src_ids, tgt_ids = token_pair.validate_python(dataset)
        if all(token == PAD for token in src_ids) or tgt_ids[0] != BOS:
            raise ValueError("The source needs a non-padding token and the decoder must start with <bos>.")
        with torch.inference_mode():
            source, full_target = torch.tensor(src_ids), torch.tensor(tgt_ids)
            source_padding = source.eq(PAD)
            encoder_mask = source_padding.expand(len(source), -1)
            model = build_model(self.seed)
            with capture_attention((model.encoder.self_attn,)) as attention:
                memory = model.encode(source, encoder_mask)
            source_ids, source_mask = byte_tensor(1, source), byte_tensor(3, encoder_mask)
            encoded = snapshot(6, memory)
            encoder_heads = head_tensors(9, attention[model.encoder.self_attn])

        lengths = range(1, len(tgt_ids) + 1) if replay else (len(tgt_ids),)
        for length in lengths:
            if self.cancel_event.is_set():
                return
            with torch.inference_mode():
                target = full_target[:length]
                decoder_mask = torch.ones(length, length, dtype=torch.bool).triu(1) | target.eq(PAD)
                cross_mask = source_padding.expand(length, -1)
                self_attn, cross_attn = model.decoder.self_attn, model.decoder.multihead_attn
                with capture_attention((self_attn, cross_attn)) as attention:
                    decoded, logits = model.decode(target, memory, decoder_mask, cross_mask)
                tensors = [
                    source_ids, byte_tensor(2, target), source_mask, byte_tensor(4, decoder_mask), byte_tensor(5, cross_mask),
                    encoded, snapshot(7, decoded), snapshot(8, logits), *encoder_heads,
                    *head_tensors(13, attention[self_attn]), *head_tensors(17, attention[cross_attn]),
                ]
            if self.cancel_event.is_set():
                return
            yield tensors
