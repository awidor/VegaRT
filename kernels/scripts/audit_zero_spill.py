#!/usr/bin/env python3
"""
VegaRT Zero-Spill & VGPR/LDS Occupancy Auditor for gfx906 (Vega 20 / MI50).

Mandatory gate per AGENTS.md:
  Every new or edited gfx906 HIP kernel MUST have 0 B private scratch spill
  (`.private_segment_fixed_size: 0` in AMDHSA code-object metadata).

Usage:
  audit_zero_spill.py [--llvm-readelf PATH] [--clang-offload-bundler PATH] [--max-vgprs N] <file.a|file.o|binary>...
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class KernelMeta:
    source: str
    name: str
    private_bytes: int
    vgpr_count: int
    sgpr_count: int
    lds_bytes: int
    wavefront_size: int
    max_flat_workgroup_size: int

    def est_waves_per_simd(self) -> int:
        # gfx906 (Vega 20): 256 VGPRs/SIMD (allocated in granules of 4), max 10 waves/SIMD, 4 SIMDs/CU.
        if self.vgpr_count <= 0:
            return 10
        gran = ((self.vgpr_count + 3) // 4) * 4
        return min(10, max(1, 256 // gran))


def find_tool(explicit: Optional[str], candidates: List[str]) -> Optional[str]:
    if explicit:
        return explicit if Path(explicit).exists() or shutil.which(explicit) else None
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    for cand in candidates:
        for prefix in (
            Path(rocm_path) / "llvm" / "bin",
            Path(rocm_path) / "bin",
            Path("/usr/bin"),
        ):
            p = prefix / cand
            if p.exists():
                return str(p)
        found = shutil.which(cand)
        if found:
            return found
    return None


def run_cmd(cmd: List[str], env: Optional[dict[str, str]] = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False, env=env)


def extract_code_objects(
    path: Path, bundler: Optional[str], objcopy: Optional[str], tmpdir: Path, tool_env: dict[str, str]
) -> List[Path]:
    """Unbundle HIP fat-object / archive entries into raw gfx906 ELF code objects."""
    if path.suffix == ".a":
        sub = tmpdir / f"ar_{path.stem}"
        sub.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            ["ar", "x", str(path.resolve())],
            cwd=sub,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ar x failed on {path}: {res.stderr.strip()}")
        objs: List[Path] = []
        for member in sorted(sub.glob("*.o")):
            objs.extend(extract_code_objects(member, bundler, objcopy, tmpdir, tool_env))
        return objs

    # Path 1: Directly query clang-offload-bundler on `.o` / `.hip_fatbin` bundle.
    def unbundle_file(bundle_path: Path, stem: str) -> List[Path]:
        if not bundler:
            return []
        list_res = run_cmd([bundler, "--list", f"--input={bundle_path}"], env=tool_env)
        if list_res.returncode != 0:
            list_res = run_cmd([bundler, "--list", "--type=o", f"--input={bundle_path}"], env=tool_env)
        if list_res.returncode != 0:
            return []
        targets = [t.strip() for t in list_res.stdout.splitlines() if "gfx906" in t]
        extracted: List[Path] = []
        for idx, tgt in enumerate(targets):
            out_co = tmpdir / f"{stem}_{idx}.co"
            unb = run_cmd(
                [
                    bundler,
                    "--unbundle",
                    "--type=o",
                    f"--targets={tgt}",
                    f"--input={bundle_path}",
                    f"--output={out_co}",
                ],
                env=tool_env,
            )
            if unb.returncode == 0 and out_co.exists() and out_co.stat().st_size > 0:
                extracted.append(out_co)
        return extracted

    direct = unbundle_file(path, path.stem)
    if direct:
        return direct

    # Path 2: Extract `.hip_fatbin` section from host ELF `.o` (ROCm 5.7 / 6.x fatbin layout).
    if objcopy:
        fatbin = tmpdir / f"{path.stem}.hip_fatbin"
        discard = tmpdir / f"{path.stem}.discard.o"
        dump = run_cmd([objcopy, f"--dump-section=.hip_fatbin={fatbin}", str(path), str(discard)], env=tool_env)
        if dump.returncode != 0 or not fatbin.exists():
            dump = run_cmd([objcopy, f"--dump-section=.hip_fatbin={fatbin}", str(path)], env=tool_env)
        if dump.returncode == 0 and fatbin.exists() and fatbin.stat().st_size > 0:
            from_fatbin = unbundle_file(fatbin, f"{path.stem}_fb")
            if from_fatbin:
                return from_fatbin

    return [path]


def parse_readelf_notes(text: str, source_label: str) -> List[KernelMeta]:
    """Parse AMDHSA YAML metadata emitted by `llvm-readelf --notes`."""
    kernels: List[KernelMeta] = []
    in_kernels = False
    cur: dict[str, str] = {}

    def flush_cur() -> None:
        if ".name" not in cur:
            return
        name = cur.get(".name", "<unknown>").strip().strip("'\"")
        priv = int(cur.get(".private_segment_fixed_size", "0"), 0)
        vgpr_spill = int(cur.get(".vgpr_spill_count", "0"), 0)
        sgpr_spill = int(cur.get(".sgpr_spill_count", "0"), 0)
        # Count any reported VGPR/SGPR spill instructions as non-zero private spill as well.
        if priv == 0 and (vgpr_spill > 0 or sgpr_spill > 0):
            priv = max(4, (vgpr_spill + sgpr_spill) * 4)
        kernels.append(
            KernelMeta(
                source=source_label,
                name=name,
                private_bytes=priv,
                vgpr_count=int(cur.get(".vgpr_count", "0"), 0),
                sgpr_count=int(cur.get(".sgpr_count", "0"), 0),
                lds_bytes=int(cur.get(".group_segment_fixed_size", "0"), 0),
                wavefront_size=int(cur.get(".wavefront_size", "64"), 0),
                max_flat_workgroup_size=int(cur.get(".max_flat_workgroup_size", "256"), 0),
            )
        )

    kv_re = re.compile(r"^\s{2,6}(?:-\s+)?(\.[a-z0-9_]+):\s*(.+?)\s*$")
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if "amdhsa.kernels:" in line:
            in_kernels = True
            cur = {}
            continue
        if not in_kernels:
            continue
        if line.startswith("amdhsa.") or line.startswith("..."):
            flush_cur()
            cur = {}
            in_kernels = False
            continue
        if re.match(r"^  -\s+\.", line):
            flush_cur()
            cur = {}
        m = kv_re.match(line)
        if m:
            key, val = m.group(1), m.group(2)
            if key in (
                ".name",
                ".private_segment_fixed_size",
                ".vgpr_spill_count",
                ".sgpr_spill_count",
                ".vgpr_count",
                ".sgpr_count",
                ".group_segment_fixed_size",
                ".wavefront_size",
                ".max_flat_workgroup_size",
            ):
                cur[key] = val

    flush_cur()
    return kernels


def audit_archive_or_object(
    target: Path,
    readelf: str,
    bundler: Optional[str],
    objcopy: Optional[str],
    tmpdir: Path,
    tool_env: dict[str, str],
) -> List[KernelMeta]:
    results: List[KernelMeta] = []
    if target.suffix == ".a":
        sub = tmpdir / f"ar_{target.stem}"
        sub.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            ["ar", "x", str(target.resolve())],
            cwd=sub,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ar x failed on {target}: {res.stderr.strip()}")
        for member in sorted(sub.glob("*.o")):
            results.extend(audit_archive_or_object(member, readelf, bundler, objcopy, tmpdir, tool_env))
        return results

    cos = extract_code_objects(target, bundler, objcopy, tmpdir, tool_env)
    for co in cos:
        res = run_cmd([readelf, "--notes", str(co)], env=tool_env)
        if res.returncode != 0:
            continue
        results.extend(parse_readelf_notes(res.stdout, target.name))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="VegaRT gfx906 zero-spill & VGPR occupancy auditor")
    parser.add_argument("inputs", nargs="+", type=Path, help="HIP .a, .o, or executable paths")
    parser.add_argument("--llvm-readelf", default=None, help="Explicit path to llvm-readelf")
    parser.add_argument("--clang-offload-bundler", default=None, help="Explicit path to clang-offload-bundler")
    parser.add_argument("--warn-vgprs", type=int, default=128, help="Warn if VGPR count exceeds threshold")
    parser.add_argument("--allow-empty", action="store_true", help="Do not fail if no AMDHSA kernels found")
    parser.add_argument("--show", default=None, help="Only list kernels whose (mangled) name matches this regex, unabridged")
    args = parser.parse_args()

    readelf = find_tool(
        args.llvm_readelf,
        ["llvm-readelf", "llvm-readelf-20", "llvm-readelf-19", "llvm-readelf-18", "llvm-readelf-17", "readelf"],
    )
    if not readelf:
        print("ERROR: llvm-readelf not found (set ROCM_PATH or pass --llvm-readelf)", file=sys.stderr)
        return 2
    bundler = find_tool(
        args.clang_offload_bundler,
        [
            "clang-offload-bundler",
            "clang-offload-bundler-20",
            "clang-offload-bundler-19",
            "clang-offload-bundler-18",
            "clang-offload-bundler-17",
        ],
    )
    objcopy = find_tool(
        None,
        ["llvm-objcopy", "llvm-objcopy-20", "llvm-objcopy-19", "llvm-objcopy-18", "llvm-objcopy-17", "objcopy"],
    )

    all_kernels: List[KernelMeta] = []
    with tempfile.TemporaryDirectory(prefix="vegart_spill_audit_") as td:
        tmpdir = Path(td)
        tool_env = os.environ.copy()
        # Debian/Ubuntu versioned LLVM installs `llvm-objcopy-17` without unversioned `llvm-objcopy`,
        # which `clang-offload-bundler-17` searches for on PATH internally.
        if objcopy and not shutil.which("llvm-objcopy"):
            bin_dir = tmpdir / "tool_bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            os.symlink(objcopy, bin_dir / "llvm-objcopy")
            tool_env["PATH"] = f"{bin_dir}{os.pathsep}{tool_env.get('PATH', '')}"
        for inp in args.inputs:
            if not inp.exists():
                print(f"ERROR: input file not found: {inp}", file=sys.stderr)
                return 2
            all_kernels.extend(audit_archive_or_object(inp, readelf, bundler, objcopy, tmpdir, tool_env))

    if not all_kernels:
        msg = "WARNING: no AMDHSA gfx906 kernel metadata found"
        if args.allow_empty:
            print(msg)
            return 0
        print(f"ERROR: {msg}", file=sys.stderr)
        return 2

    spills: List[KernelMeta] = []
    non_wave64: List[KernelMeta] = []
    high_vgpr: List[KernelMeta] = []

    print(f"Audited {len(all_kernels)} gfx906 HIP kernels:")
    print(f"{'Spill(B)':>8} {'VGPR':>5} {'SGPR':>5} {'LDS(B)':>7} {'W/SIMD':>6} {'Wave':>4}  Kernel")
    print("-" * 88)
    show = re.compile(args.show) if args.show else None
    for k in sorted(all_kernels, key=lambda x: (-x.private_bytes, -x.vgpr_count, x.name)):
        waves = k.est_waves_per_simd()
        if show is None or show.search(k.name):
            short_name = k.name if (show is not None or len(k.name) <= 58) else k.name[:55] + "..."
            print(
                f"{k.private_bytes:8d} {k.vgpr_count:5d} {k.sgpr_count:5d} "
                f"{k.lds_bytes:7d} {waves:6d} {k.wavefront_size:4d}  {short_name}"
            )
        if k.private_bytes > 0:
            spills.append(k)
        if k.wavefront_size != 64:
            non_wave64.append(k)
        if k.vgpr_count > args.warn_vgprs:
            high_vgpr.append(k)

    print("-" * 88)
    if high_vgpr:
        print(f"NOTE: {len(high_vgpr)} kernel(s) exceed --warn-vgprs={args.warn_vgprs} (review occupancy).")
    if non_wave64:
        print(f"ERROR: {len(non_wave64)} kernel(s) did not compile as native wave64!", file=sys.stderr)
        return 1
    if spills:
        print(f"FAIL: {len(spills)} kernel(s) have non-zero scratch spill (> 0 B):", file=sys.stderr)
        for k in spills:
            print(f"  - {k.source}: {k.name} -> {k.private_bytes} B spill ({k.vgpr_count} VGPRs)", file=sys.stderr)
        return 1

    print(f"PASS: All {len(all_kernels)} gfx906 wave64 kernels verified at 0 B scratch spill.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
