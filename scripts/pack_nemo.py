#!/usr/bin/env python3
"""Convert the OpenUncensored NemoChonk Nano checkpoint to VegaRT's native pack."""

import argparse
import base64
import json
import math
import mmap
import os
from pathlib import Path
import re
import struct
import tempfile

import numpy as np

LAYOUT = Path(__file__).resolve().parents[1] / 'kernels/include/nemo_layout.inc'
PATTERN = 'M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-'
HEADER = 4096


def groups():
    layout = {}
    for line in LAYOUT.read_text().splitlines():
        if line.startswith('GROUP('):
            tensors = layout[line[6:-1]] = []
        elif line.startswith('W('):
            match = re.fullmatch(r'W\(\w+, "([^"]+)", (\w+), (\d+), (\d+)\)', line)
            if not match:
                raise ValueError(f'not a tensor descriptor: {line}')
            key, dtype, rows, cols = match.groups()
            tensors.append((key, dtype, int(rows), int(cols)))
    return layout


def sections():
    yield [('Embedding', '')]
    for lo, hi in [(0, 38), (38, 72)]:
        section = []
        for i in range(lo, hi):
            if PATTERN[i] not in 'M*':
                continue
            layer = f'layers.{i}.'
            section += [('Connection', layer+'attention_connection.'), ('Norm', layer+'attention_norm.'),
                        ('Gdp' if PATTERN[i] == 'M' else 'Dsa', layer+'attention.')]
            kind = PATTERN[i+1]
            if kind in 'E-':
                ffn = layer if kind == 'E' else f'layers.{i+1}.'
                section += [('Connection', ffn+'ffn_connection.'), ('Norm', ffn+'ffn_norm.')]
                section += [('Shortcut', ffn), ('Moe', ffn)] if kind == 'E' else [('Dense', ffn)]
        if lo:
            section += [('Head', ''), ('Mtp', ''), ('Dsa', 'mtp_layers.0.attention.'), ('Moe', 'mtp_layers.0.')]
        yield section
    yield [('Patch', '')] + [('VisionBlock', f'vision_encoder.transformer.layers.{i}.') for i in range(30)] + [('Projector', '')]


class Source:
    def __init__(self, path):
        params = json.loads((path / 'params.json').read_text())
        if (params['hybrid_layer_pattern'] != PATTERN or params['moe']['num_experts_per_tok'] != 10
                or params['gdp']['num_householder'] != 3 or params['dsa']['topk'] != 2048
                or not params['converted']['PackMxfp4RoutedExperts']):
            raise ValueError('expected Nano 95B-A7B with the original packed MXFP4 experts')
        self.tensors = {}
        for i in range(1, 5):
            with (path / f'consolidated-{i:05d}-of-00004.safetensors').open('rb') as f:
                data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            size, = struct.unpack_from('<Q', data)
            if size > 100_000_000:
                raise ValueError('invalid safetensors header')
            for name, info in json.loads(data[8:8+size]).items():
                if name == '__metadata__' or name.endswith('.qscale_weight'):
                    continue  # FP8 training metadata, not a multiplier on BF16 weights
                a, b = info['data_offsets']
                if not 0 <= a <= b <= len(data)-8-size or name in self.tensors:
                    raise ValueError(f'invalid tensor range or duplicate: {name}')
                self.tensors[name] = (info, memoryview(data)[8+size+a:8+size+b])

    def take(self, name, dtype, shape):
        info, data = self.tensors.pop(name)
        size = math.prod(shape) * {'U8': 1, 'BF16': 2, 'F32': 4}[dtype]
        if info['dtype'] != dtype or info['shape'] != shape or len(data) != size:
            raise ValueError(f'expected {name} {dtype} {shape}, got {info}')
        return data


def fp32(data):
    return (np.frombuffer(data, '<u2').astype('<u4') << 16).view('<f4')


def pack_tensor(src, out, name, dtype, rows, cols):
    if dtype == 'Mx':
        # [expert, output, input/2] followed by the raw UE8M0 scale plane.
        for suffix, width in [('', cols//2), ('_scale', cols//32)]:
            for e in range(512):
                out.write(src.take(name.format(e)+suffix, 'U8', [rows, width]))
    else:
        shape = [cols] if rows == 1 else [rows, cols]
        if name == 'vision_encoder.patch_conv.weight':
            shape = [rows, 3, 14, 14]
        native = 'F32' if name.endswith('.router_biases') else 'BF16'
        data = src.take(name, native, shape)
        if dtype == 'Bf16' or native == 'F32':
            out.write(data)
        elif dtype == 'Float':
            out.write(fp32(data))
        elif dtype == 'Q8':
            # Even the 262144-row embedding/head need only a few MiB of working RAM.
            start = out.tell()
            for off in range(0, len(data), 2**22):
                x = fp32(data[off:off+2**22]).reshape(-1, 32)
                d = np.abs(x).max(axis=1, keepdims=True) / np.float32(127)
                if not np.isfinite(d).all() or d.max() > 65504:
                    raise ValueError(f'non-finite Q8 scale in {name}')
                np.divide(x, d, out=x, where=d != 0)
                out.seek(start + off//2)
                out.write(np.rint(x).astype('i1'))
                out.seek(start + rows*cols + off//32)
                out.write(d.astype('<f2'))
        else:
            raise ValueError(dtype)
    out.write(bytes(-out.tell() % 256))


def tokenizer(path, output):
    """Tekken v15: rank-ordered byte BPE, preserving the 1000 control IDs verbatim."""
    t = json.loads((path / 'tekken.json').read_text())
    if t['config']['version'] != 'v15' or len(t['special_tokens']) != 1000:
        raise ValueError('expected Tekken v15')
    chars = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    alphabet = {i: chr(i) for i in chars}
    for i in range(256):
        if i not in alphabet:
            alphabet[i] = chr(256 + len(alphabet) - len(chars))
    specials = [dict(id=x['rank'], content=x['token_str'], single_word=False, lstrip=False,
                     rstrip=False, normalized=False, special=True) for x in t['special_tokens']]
    vocab = {s['content']: s['id'] for s in specials}
    merges = []
    for i, x in enumerate(t['vocab']):
        raw = base64.b64decode(x['token_bytes'], validate=True)
        word = ''.join(alphabet[b] for b in raw)
        if i != x['rank'] or word in vocab:
            raise ValueError(f'invalid rank {i}')
        for j in range(1, len(word)):
            a, b = word[:j], word[j:]
            if vocab.get(a, 0) >= 1000 and vocab.get(b, 0) >= 1000:
                merges.append([a, b])
        vocab[word] = i+1000
    if len(vocab) != 262144:
        raise ValueError('invalid vocabulary length')
    byte = dict(type='ByteLevel', add_prefix_space=False, trim_offsets=False, use_regex=False)
    split = dict(type='Split', pattern={'Regex': t['config']['pattern']}, behavior='Isolated', invert=False)
    result = dict(version='1.0', added_tokens=specials, decoder=byte,
                  pre_tokenizer=dict(type='Sequence', pretokenizers=[split, byte]),
                  model=dict(type='BPE', vocab=vocab, merges=merges))
    json.dump(result, output, separators=(',', ':'), ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('output', type=Path, help='directory for nemo.pack and tokenizer.json')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    layout = groups()
    src = Source(args.source)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        with open(Path(tmp)/'tokenizer.json', 'w', encoding='utf-8') as f:
            tokenizer(args.source, f)
        with open(Path(tmp)/'nemo.pack', 'wb') as out:
            out.seek(HEADER)
            lengths = []
            for section in sections():
                start = out.tell()
                for group, prefix in section:
                    for key, dtype, rows, cols in layout[group]:
                        pack_tensor(src, out, prefix+key, dtype, rows, cols)
                lengths.append(out.tell()-start)
                print(f'{section[0]}: {lengths[-1]:,} bytes', flush=True)
            if src.tensors:
                raise ValueError(f'unused tensors: {list(src.tensors)[:10]}')
            out.seek(0)
            out.write(struct.pack('<8s4Q', b'VEGANMO1', *lengths))
            out.flush()
            os.fsync(out.fileno())
        for name in ['tokenizer.json', 'nemo.pack']:
            os.replace(Path(tmp)/name, args.output/name)


if __name__ == '__main__':
    main()
