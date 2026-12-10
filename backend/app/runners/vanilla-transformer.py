"""A small post-norm encoder–decoder with a reproducible CPU reference."""

from math import log, sqrt
from typing import Annotated

import torch
from pydantic import Field, TypeAdapter
from torch import nn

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

    def forward(self, source, target, encoder_mask, decoder_mask, cross_mask):
        memory = self.encoder(self.embed(source), src_mask=encoder_mask)
        decoded = self.decoder(self.embed(target), memory, tgt_mask=decoder_mask, memory_mask=cross_mask)
        return memory, decoded, self.readout(decoded)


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


class Runner(BaseRunner):
    def steps(self, dataset: list, params: dict):
        if self.cancel_event.is_set():
            return
        if params:
            raise ValueError("The Transformer reference uses a fixed configuration.")
        src_ids, tgt_ids = token_pair.validate_python(dataset)
        if all(token == PAD for token in src_ids) or tgt_ids[0] != BOS:
            raise ValueError("The source needs a non-padding token and the decoder must start with <bos>.")
        with torch.inference_mode():
            source, target = torch.tensor(src_ids), torch.tensor(tgt_ids)
            encoder_mask = source.eq(PAD).expand(len(source), -1)
            cross_mask = source.eq(PAD).expand(len(target), -1)
            future = torch.ones(len(target), len(target), dtype=torch.bool).triu(1)
            decoder_mask = future | target.eq(PAD)
            model = build_model(self.seed)
            memory, decoded, logits = model(source, target, encoder_mask, decoder_mask, cross_mask)
            masks_and_ids = [source, target, encoder_mask, decoder_mask, cross_mask]
            tensors = [byte_tensor(i, item) for i, item in enumerate(masks_and_ids, start=1)]
            tensors.extend(snapshot(i, item) for i, item in enumerate((memory, decoded, logits), start=6))
        if not self.cancel_event.is_set():
            yield tensors
