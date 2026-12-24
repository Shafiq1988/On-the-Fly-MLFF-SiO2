"""Fixed-cell VASP on-the-fly training workflow and periodic contact analysis."""
import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tags(path):
    result = {}
    for line in path.read_text().splitlines():
        line = re.split("[#!]", line)[0].strip()
        if not line:
            continue
        key, value = map(str.strip, line.split("=", 1))
        require(key.upper() not in result and ";" not in value, "Duplicate or compound tag")
        result[key.upper()] = value
    return result


def header(stream):
    stream.readline()
    scale = float(stream.readline())
    cell = np.array([stream.readline().split() for _ in range(3)], float) * scale
    names = stream.readline().split()
    counts = list(map(int, stream.readline().split()))
    require(scale > 0 and cell.shape == (3, 3) and np.linalg.det(cell) > 0, "Invalid cell")
    require(len(names) == len(counts) == len(set(names)) and min(counts) > 0, "Invalid species")
    return cell, names, counts


def coordinates(stream, count):
    xyz = np.array([stream.readline().split() for _ in range(count)], float)
    require(xyz.shape == (count, 3) and np.isfinite(xyz).all(), "Invalid coordinates")
    return xyz


def frames(stream, count):
    for i, line in enumerate(stream, 1):
        match = re.fullmatch(r"Direct configuration=\s*(\d+)", line.strip())
        require(match and int(match[1]) == i, f"Bad frame index at {i}")
        yield coordinates(stream, count)


def validate(d, licensed=False):
    inc = tags(d / "INCAR")
    with (d / "POSCAR").open() as f:
        cell, names, counts = header(f)
        require(f.readline().strip().lower() == "direct", "Expected Direct coordinates")
        xyz = coordinates(f, sum(counts))
        require(not f.read().strip(), "Fresh runs must not include velocities")
    require(inc["ML_MODE"].lower() == "train" and inc["ML_LMLFF"].upper() == ".TRUE."
            and inc["ML_ISTART"] == "0", "Expected fresh training")
    require(inc["IBRION"] == "0" and inc["ISIF"] == "2" and float(inc["POTIM"]) > 0
            and int(inc["NSW"]) > 0 and float(inc["TEBEG"]) == float(inc["TEEND"]) > 0,
            "Expected fixed-cell constant-temperature MD")
    require(len(inc["RANDOM_SEED"].split()) == 3 and all(x.isdigit() for x in inc["RANDOM_SEED"].split()), "Invalid seed")
    require(inc.get("ISPIN", "1") == "1" and not any(k.startswith("LDAU") or k in
            {"MAGMOM", "LMAXMIX", "AMIX_MAG", "BMIX_MAG", "IVDW", "VDW"} for k in inc),
            "Expected the non-spin, plain-PBE MD protocol")
    require(not any((d / k).exists() for k in ("ML_AB", "ML_FF", "ML_ABN", "ML_FFN",
                "OUTCAR", "OSZICAR", "XDATCAR", "ML_LOGFILE", "CONTCAR", "WAVECAR",
                "CHGCAR", "VASP_COMPLETE")), "Not a fresh directory")
    kp = (d / "KPOINTS").read_text().splitlines()
    require(kp[1].split()[0] == "0" and kp[2].lower().startswith("g")
            and kp[3].split()[:3] == ["1"] * 3 and kp[4].split()[:3] == ["0"] * 3,
            "Expected Gamma-only sampling")
    if licensed:
        pot = (d / "POTCAR").read_text(errors="replace")
        titles = re.findall(r"^\s*TITEL\s*=\s*PAW_PBE\s+(\S+)", pot, re.M)
        require([x.split("_")[0] for x in titles] == names, "PAW-PBE order mismatch")
        if names == ["O", "Si", "Co"]:
            require(titles == ["O", "Si", "Co_pv"], "Expected Co_pv")
        enmax = re.findall(r"ENMAX\s*=\s*([\d.]+)", pot)
        require(len(enmax) == len(names) and float(inc["ENCUT"]) >= max(map(float, enmax)),
                "Check ENMAX")
    return cell, names, counts, xyz


def prepare(src, dest, smoke):
    validate(src)
    dest.mkdir(parents=True, exist_ok=False)
    for k in ("POSCAR", "KPOINTS", "INCAR"):
        shutil.copyfile(src / k, dest / k)
    if smoke:
        inp = dest / "INCAR"
        inp.write_text(re.sub(r"^NSW\s*=.*$", "NSW = 20", inp.read_text(), flags=re.M))
    validate(dest)
    print("Prepared inputs. Supply your licensed POTCAR separately.")


def check(d):
    inc = tags(d / "INCAR")
    count = int(inc["NSW"])
    for k in ("ML_ABN", "ML_FFN", "CONTCAR", "ML_LOGFILE"):
        require((d / k).stat().st_size > 0, f"Empty {k}")
    out = (d / "OUTCAR").read_text(errors="replace")
    require("General timing and accounting informations for this job" in out, "Incomplete OUTCAR")
    require(not re.search(r"BRMIX|VERY BAD NEWS|segmentation fault|fatal error|internal error|"
                          r"ZBRENT|EDDDAV|FEXCF", out, re.I), "Inspect VASP errors")
    z = (d / "OSZICAR").read_text()
    require(not re.search(r"^\s*(?:DAV|RMM|CG):\s*" + inc["NELM"] + r"\b", z, re.M), "NELM hit")
    temps = [(int(i), float(v)) for i, v in re.findall(r"^\s*(\d+)\s+T=\s*(\S+)", z, re.M)]
    require([i for i, _ in temps] == list(range(1, count + 1)), "Incomplete MD")
    t = np.array([v for _, v in temps])
    require(np.isfinite(t).all() and t.min() > 0, "Invalid temperature")
    if count == 20 and float(inc["TEBEG"]) == 300:
        require(150 <= t[0] <= 450 and 210 <= t.mean() <= 390 and t.min() >= 75
                and t.max() <= 600, "300 K smoke test outside limits")
    log = (d / "ML_LOGFILE").read_text(errors="replace")
    status = re.findall(r"^STATUS\s+(\d+)", log, re.M)
    require(status and int(status[-1]) == count and re.search(r"^REGRF?\s", log, re.M),
            "Missing final status or regression evidence")
    with (d / "XDATCAR").open() as f:
        _, _, counts = header(f)
        require(sum(1 for _ in frames(f, sum(counts))) == count, "Frame count mismatch")
    print(f"{count} steps; temperature K min/mean/max: {t.min():.1f}/{t.mean():.1f}/{t.max():.1f}")


def contacts(a, b, cell, cutoff):
    """Enumerate all images that can fall inside the cutoff, including skew cells."""
    delta = a[:, :, None, :] - b[:, None, :, :]
    delta -= np.rint(delta)
    bound = cutoff * np.linalg.norm(np.linalg.inv(cell), axis=0)
    extent = np.floor(bound + 0.5).astype(int)
    mask = np.zeros(delta.shape[:-1], dtype=bool)
    for index in np.ndindex(*(2 * extent + 1)):
        shift = np.asarray(index) - extent
        possible = np.all(abs(delta + shift) <= bound, axis=-1)
        if possible.any():
            mask[possible] |= np.linalg.norm((delta[possible] + shift) @ cell, axis=-1) < cutoff
    return mask


def analyze(path, metal="Co", mm=2.88305, mo=2.51, discard=2000, blocks=20):
    """Frame-averaged coordination and contiguous-block standard errors."""
    values = []
    with path.open() as stream:
        cell, names, counts = header(stream)
        require(metal != "O" and min(mm, mo) > 0 and discard >= 0 and blocks >= 2, "Bad analysis settings")
        slices = dict(zip(names, [slice(a, b) for a, b in zip(np.cumsum([0]+counts[:-1]), np.cumsum(counts))]))
        batch = []
        for i, xyz in enumerate(frames(stream, sum(counts)), 1):
            if i <= discard:
                continue
            batch.append(xyz)
            if len(batch) == 128:
                values.extend(measure(np.array(batch), slices, metal, cell, mm, mo))
                batch.clear()
        if batch:
            values.extend(measure(np.array(batch), slices, metal, cell, mm, mo))
    require(len(values) >= blocks and len(values) % blocks == 0, "Use equal nonempty blocks")
    arr = np.array(values)
    sem = arr.reshape(blocks, -1, 2).mean(axis=1).std(axis=0, ddof=1) / math.sqrt(blocks)
    report = dict(metal=metal, frames_total=len(values)+discard, discarded=discard, blocks=blocks,
                  cutoff_MM_A=mm, cutoff_MO_A=mo, CN_MM=arr[:, 0].mean(), CN_MO=arr[:, 1].mean(),
                  SEM_MM=sem[0], SEM_MO=sem[1])
    return {k: round(float(v), 10) if isinstance(v, np.floating) else v for k, v in report.items()}


def measure(xyz, slices, metal, cell, mm, mo):
    m = xyz[:, slices[metal]]
    a = contacts(m, m, cell, mm)
    a[:, np.arange(m.shape[1]), np.arange(m.shape[1])] = False
    b = contacts(m, xyz[:, slices["O"]], cell, mo)
    return np.column_stack([x.sum(axis=2).mean(axis=1) for x in (a, b)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("validate", "prepare", "check", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("path", type=Path)
        if name == "prepare":
            p.add_argument("dest", type=Path)
            p.add_argument("--smoke", action="store_true")
        if name == "validate":
            p.add_argument("--licensed", action="store_true")
        if name == "analyze":
            p.add_argument("--metal", default="Co")
            p.add_argument("--mm", type=float, default=2.88305)
            p.add_argument("--mo", type=float, default=2.51)
            p.add_argument("--discard", type=int, default=2000)
            p.add_argument("--blocks", type=int, default=20)
    a = parser.parse_args()
    try:
        if a.action == "prepare":
            prepare(a.path, a.dest, a.smoke)
        elif a.action == "validate":
            validate(a.path, a.licensed)
            print("Input checks passed")
        elif a.action == "check":
            check(a.path)
        else:
            print(json.dumps(analyze(a.path, a.metal, a.mm, a.mo, a.discard, a.blocks), indent=2))
    except (ValueError, KeyError, OSError, IndexError) as error:
        sys.exit(f"Check failed: {error}")


if __name__ == "__main__":
    main()
