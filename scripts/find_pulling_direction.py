#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
find_pulling_direction.py
=========================
SteerFlow - Module 1 of 2: Consensus pulling-direction selection for
constant-velocity steered molecular dynamics (SMD)

Overview
--------
Constant-velocity SMD drives a ligand out of its binding site along a
predefined reaction coordinate. When several ligands that bind the same site
are compared by rupture force or pulling work, the comparison is only
meaningful if every system is pulled along the same direction. This module
derives one shared (global) unit pulling vector from a set of static
protein-ligand complexes, e.g. docking poses or MD representatives. It does
this by scoring how open each candidate exit path is.

The module only analyses geometry: it runs no molecular dynamics. Its output
vector (global_pull_vector.txt) is the input pulling direction for Module 2,
autosmd_onepro_software.py (option --global-vector-file / --pull-vec).

Method
------
1. Structure parsing
   PDB (.pdb), Maestro text (.mae) and gzip-compressed Maestro (.maegz) files
   are read directly, without third-party dependencies. Each Maestro f_m_ct
   block is treated as an independent complex. Atoms are classified as
   protein (standard and protonation-variant amino-acid residue names) or
   ligand. Ligand atoms are either the residue names given by
   --ligand-resname or, by default, every residue that is not an amino acid,
   water or a common ion. Hydrogens are excluded from all geometric terms.

2. Local reference ("outward") vector
   For each complex, the outward vector o is the unit vector from the
   protein C-alpha centroid to the ligand heavy-atom centroid. It is a coarse
   descriptor of the direction from the protein interior toward the solvent.

3. Scoring-atom subset
   Only protein heavy atoms within --scoring-radius (default 45 A) of the
   ligand centroid are retained, capped at the --max-scoring-atoms nearest
   atoms (default 1500). This subset is used for all obstruction terms.

4. Candidate directions
   Candidate unit vectors u are sampled quasi-uniformly on the unit sphere
   using a Fibonacci (golden-angle) lattice. Directions that point back into
   the protein hemisphere are discarded. Near-duplicate directions
   (|cos| >= 0.985 per complex, >= 0.995 globally) are removed.

5. Directional score (lower is better)
   For a candidate u, the path is the segment x(t) = c_L + t*u,
   0 <= t <= L (L = --path-length, default 34 A). Here c_L is the ligand
   centroid. For each scoring atom p with axial projection t in [0, L], r is
   its perpendicular distance to the path axis. The score is

     S(u) = 60*C_near + 12*O_cyl + 2*N_fwd + P_inward - 35*(u.o)
            - 1.5*min(d_min, 10) + sigma_clr - 0.5*min(mean_clr, 8)

   where
     O_cyl    = sum over atoms with r < R of ((R - r)/R)^2 * (1 + 0.4*(1 - t/L)),
                R = --cylinder-radius (default 4 A). The factor weights
                obstruction close to the ligand more heavily.
     N_fwd    = number of atoms inside the obstruction cylinder.
     C_near   = sum over atoms with t < L_n and r < R_n of 4*((R_n - r)/R_n)^2,
                L_n = --near-length (8 A), R_n = --near-radius (3 A). This is a
                steep penalty for steric clashes at the start of the path.
     P_inward = 1000*|u.o| if u.o < 0; 150*(0.25 - u.o) if 0 <= u.o < 0.25;
                otherwise 0.
     d_min    = smallest perpendicular distance of any in-range atom to
                the axis.
     Clearance profile: the path is sampled every 1 A and, at each point, the
                distance to the nearest scoring atom is recorded. The
                minimum of this profile is the bottleneck radius and its
                position is the bottleneck location. mean_clr is the mean
                clearance and sigma_clr is the standard deviation (the
                "tunnel uniformity").
   The clearance-profile descriptors are inspired by CAVER bottleneck
   analysis. They are point-to-atom-centre distances along a straight line,
   not probe-based tunnel radii corrected for van der Waals radii.

6. Global consensus direction
   The candidate pool combines the mean outward vector, every per-complex
   outward vector and a Fibonacci lattice of at least 180 points.
   Candidates with u.o_mean < -0.10 are excluded. For each candidate the
   aggregate objective over the N complexes is

     A(u) = mean_i S_i(u) + 0.45*max_i S_i(u) + 80*N_bad - 35*mean_i(u.o_i)

   where N_bad is the number of complexes with u.o_i < 0.15. The worst-case
   term (max_i S_i) and N_bad stop a direction that suits most ligands but
   is blocked for one of them from being selected. The minimiser of A(u) is
   reported as the global pulling vector.

7. Multi-path diagnostic
   The top-N candidates (default N = 3) are compared. Multiple exit routes
   are flagged when the largest pairwise angle is >= --multipath-angle
   (default 30 deg) AND the aggregate-score spread, defined as
   max(A_2..A_N) - A_1, is < --multipath-score-gap (default 15). In that case
   separate SMD sets along the alternative directions are recommended.

8. Per-complex evaluation of the global vector
   Every complex is re-scored along the selected global vector. The report
   lists its obstruction count, clearance, outward alignment, bottleneck
   metrics and the residues that line the bottleneck (within
   --bottleneck-radius-residues, default 5 A).

The empirical weights in steps 5 and 6 were tuned heuristically for
allosteric and protein-protein-interface pockets. They are not derived from
a physical model. The selected vector should always be inspected visually
(see the VMD outputs) before production SMD runs.

Input
-----
A directory containing one or more .pdb, .mae or .maegz protein-ligand
complexes. All complexes must share the same coordinate frame (i.e. be
pre-aligned on the protein), because a single global vector is defined in
that frame.

Outputs (written to --out-dir, default: the input directory)
------------------------------------------------------------
  global_pull_vector.txt          Selected unit vector (x y z); input for Module 2
  pulling_direction_summary.txt   Human-readable summary and tunnel statistics
  pulling_direction_report.csv    Per-complex local-best and global-vector metrics
  global_candidate_scores.csv     Ranked global candidates (top --top-candidates)
  global_pull_mdp_snippet.mdp     Advisory GROMACS pull-code snippet
  multipath_report.txt            Top-N alternatives, pairwise angles, verdict
  bottleneck_residues.txt         Residues lining the bottleneck per complex
  bottleneck_profiles.csv         Clearance profiles (only with --write-profiles)
  converted_pdb_for_vmd/*.pdb     Protein + ligand PDB copies for visualisation
  vmd_all_global_direction.tcl    VMD scene for all complexes (only with --vmd)
  vmd_single/*.tcl                One VMD scene per complex (only with --vmd)
In the VMD scenes the orange/red arrow is the global vector and the
cyan/blue arrow is the per-complex local optimum.

Usage
-----
  python3 find_pulling_direction.py /path/to/complexes --vmd
  python3 find_pulling_direction.py /path/to/complexes --ligand-resname UNK --vmd
  python3 find_pulling_direction.py /path/to/complexes --path-length 30 --write-profiles --out-dir results/

Notes and limitations
---------------------
* Lengths in this module are in Angstrom. GROMACS uses nm, so the default
  --path-length of 34 A corresponds to a 3.4 nm pull. Module 2 pulls 3.0 nm
  by default (rate 0.001 nm/ps x 3 ns), so set --path-length 30 for strict
  consistency.
* The --rate and --k values are used only in the advisory MDP snippet
  (defaults 0.00034 nm/ps and 1255.2 kJ mol^-1 nm^-2). They differ from the
  Module 2 defaults (0.001 nm/ps and 600 kJ mol^-1 nm^-2). Module 2 writes its
  own pull MDP and ignores this snippet.
* The analysis uses a single static structure per complex, with no side-chain
  or backbone flexibility and no solvent. Each pose should be representative
  of the equilibrated bound state.
* DEFAULT_DIR and DEFAULT_REP1_VECTOR are workstation-specific paths. Pass the
  input directory explicitly as a positional argument on other systems.

Requirements
------------
Python >= 3.7, standard library only. VMD (optional) is needed to view the
Tcl scenes.

References
----------
Isralewitz B, Gao M, Schulten K. Steered molecular dynamics and mechanical
  functions of proteins. Curr Opin Struct Biol 11, 224-230 (2001).
Chovancova E, et al. CAVER 3.0: a tool for the analysis of transport pathways
  in dynamic protein structures. PLoS Comput Biol 8, e1002708 (2012).
Gonzalez A. Measurement of areas on a sphere using Fibonacci and
  latitude-longitude lattices. Math Geosci 42, 49-64 (2010).

Authors: Mine Isaoglu, Serdar Durdagi (Durdagi Lab).
Part of SteerFlow (https://github.com/DurdagiLab/SteerFlow) - Durdagi Lab.
License: MIT (see LICENSE).
"""

from __future__ import annotations

import os
import re
import csv
import sys
import gzip
import math
import shlex
import argparse
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MAE_TOKEN_RE = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"|\S+')

def split_mae_line_fast(line: str) -> List[str]:
    """Fast tokenizer for Maestro text rows; preserves quoted strings with spaces."""
    vals = MAE_TOKEN_RE.findall(line)
    out = []
    for v in vals:
        if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
            out.append(v[1:-1])
        else:
            out.append(v)
    return out

Vec3 = Tuple[float, float, float]

DEFAULT_DIR = "/media/mine/Elements/PRMT5_SteeredMD/Bolge_v_bilinen_allosterik/bolge_v_multi-replica/bolge_v_pull_direction"
DEFAULT_REP1_VECTOR = "/media/mine/Elements/PRMT5_SteeredMD/Bolge_v_bilinen_allosterik/bolge_v_multi-replica/bolge_v_pull_direction/global_pull_vector.txt"

WATER_RESIDUES = {"HOH", "WAT", "SOL", "TIP", "TIP3", "TIP4", "SPC", "H2O"}
ION_RESIDUES = {
    "NA", "CL", "K", "MG", "CA", "ZN", "FE", "MN", "CU", "NI", "CO", "CD", "HG",
    "NA+", "CL-", "K+", "MG2", "CA2", "SOD", "CLA", "POT"
}
STANDARD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "HID", "HIE", "HIP",
    "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "CYX", "ASH", "GLH", "LYN", "SEC", "PYL", "MSE"
}
SKIP_LIGAND_RESIDUES = WATER_RESIDUES | ION_RESIDUES

ATOMIC_NUM_TO_ELEM = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 11: "Na", 12: "Mg", 15: "P",
    16: "S", 17: "Cl", 19: "K", 20: "Ca", 26: "Fe", 30: "Zn", 35: "Br", 53: "I"
}

# =============================================================================
# Vector helpers
# =============================================================================

def add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def norm(a: Vec3) -> float:
    return math.sqrt(dot(a, a))


def normalize(a: Vec3) -> Vec3:
    n = norm(a)
    if n < 1e-12:
        return (0.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def dist(a: Vec3, b: Vec3) -> float:
    return norm(sub(a, b))


def centroid(coords: Sequence[Vec3]) -> Vec3:
    if not coords:
        return (0.0, 0.0, 0.0)
    return (
        sum(c[0] for c in coords) / len(coords),
        sum(c[1] for c in coords) / len(coords),
        sum(c[2] for c in coords) / len(coords),
    )


def fmt_vec(v: Vec3, nd: int = 6) -> str:
    return f"{v[0]:.{nd}f} {v[1]:.{nd}f} {v[2]:.{nd}f}"


def tcl_vec(v: Vec3, nd: int = 4) -> str:
    return "{" + f"{v[0]:.{nd}f} {v[1]:.{nd}f} {v[2]:.{nd}f}" + "}"


def dominant_axis(v: Vec3) -> str:
    vals = [v[0], v[1], v[2]]
    idx = max(range(3), key=lambda i: abs(vals[i]))
    return ("+" if vals[idx] >= 0 else "-") + ["X", "Y", "Z"][idx]

# =============================================================================
# Data classes
# =============================================================================

@dataclass
class Atom:
    record: str
    atom_name: str
    res_name: str
    chain: str
    resid: str
    coord: Vec3
    element: str


@dataclass
class ComplexData:
    uid: str
    filename: str
    source_path: str
    ok: bool
    reason: str
    protein_atoms: List[Atom]
    protein_heavy: List[Vec3]
    ca_coords: List[Vec3]
    ligand_atoms: List[Atom]
    ligand_heavy: List[Vec3]
    ligand_resnames: List[str]
    protein_center: Vec3
    ligand_center: Vec3
    outward: Vec3


@dataclass
class DirectionScore:
    vector: Vec3
    total: float
    obstruction: float
    close_clash: float
    forward_count: int
    min_clearance: float
    outward_dot: float
    axis: str
    # --- CAVER-style tunnel quality metrics ---
    # bottleneck_t        : path boyunca en dar noktanın konumu (Å)
    # bottleneck_radius   : o noktadaki min clearance (Å)  (== bottleneck radius)
    # tunnel_uniformity   : clearance dağılımının std'si (düşük=düz tunnel, yüksek=darboğazlı)
    # mean_clearance      : path boyunca ortalama clearance (Å)
    # profile             : [(t_Å, clearance_Å), ...] tüm bottleneck profili
    bottleneck_t: float = 0.0
    bottleneck_radius: float = 0.0
    tunnel_uniformity: float = 0.0
    mean_clearance: float = 0.0
    profile: List[Tuple[float, float]] = None


@dataclass
class ComplexResult:
    data: ComplexData
    best: DirectionScore
    global_score: Optional[DirectionScore] = None

# =============================================================================
# Atom classification
# =============================================================================

def is_hydrogen(atom_name: str, element: str) -> bool:
    e = element.strip().upper()
    if e == "H":
        return True
    a = atom_name.strip().upper()
    return a.startswith("H") or (len(a) >= 2 and a[0].isdigit() and a[1] == "H")


def is_protein_residue(res_name: str) -> bool:
    return res_name.upper() in STANDARD_AA


def atom_record_from_resname(res_name: str) -> str:
    return "ATOM" if is_protein_residue(res_name) else "HETATM"

# =============================================================================
# PDB reader
# =============================================================================

def parse_pdb_atom_line(line: str) -> Optional[Atom]:
    rec = line[:6].strip()
    if rec not in ("ATOM", "HETATM"):
        return None
    try:
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
    except ValueError:
        return None
    atom_name = line[12:16].strip()
    res_name = line[17:20].strip().upper()
    chain = line[21:22].strip() or "A"
    resid = line[22:26].strip() or "1"
    element = line[76:78].strip() if len(line) >= 78 else ""
    if not element:
        stripped = atom_name.strip()
        element = stripped[0] if stripped else ""
    return Atom(rec, atom_name, res_name, chain, resid, (x, y, z), element)


def read_pdb_atoms(path: str) -> List[Atom]:
    atoms: List[Atom] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            atom = parse_pdb_atom_line(line)
            if atom is not None:
                atoms.append(atom)
    return atoms

# =============================================================================
# MAE / MAEGZ reader
# =============================================================================

def read_text_any(path: str) -> str:
    if path.lower().endswith(".maegz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read()


def find_balanced_blocks(text: str, name_regex: str) -> List[str]:
    blocks: List[str] = []
    pattern = re.compile(name_regex, re.IGNORECASE)
    pos = 0
    while True:
        m = pattern.search(text, pos)
        if not m:
            break
        brace = text.find("{", m.end())
        if brace < 0:
            break
        depth = 0
        end = None
        for i in range(brace, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            break
        blocks.append(text[brace + 1:end])
        pos = end + 1
    return blocks


def first_existing(mapping: Dict[str, str], names: Sequence[str]) -> Optional[str]:
    """Return the actual key in `mapping` matching one of `names`, case-insensitively.

    Important: this must return the key, not mapping[key]. Older versions returned
    the value, which made get_prop(row, ...) look up row[value] and caused all
    MAE atom tables to be skipped.
    """
    lower = {k.lower(): k for k in mapping.keys()}
    for n in names:
        key = lower.get(n.lower())
        if key is not None:
            return key
    return None


def get_prop(row: Dict[str, str], candidates: Sequence[str], default: str = "") -> str:
    key = first_existing(row, candidates)
    if key is None:
        return default
    return row.get(key, default)


def split_mae_table(block: str) -> Tuple[List[str], List[List[str]]]:
    lines = [ln.strip() for ln in block.splitlines()]
    # Remove empty/comment-only lines but keep ::: markers.
    clean = []
    for ln in lines:
        if not ln:
            continue
        if ln.startswith("#"):
            continue
        clean.append(ln)

    try:
        first = clean.index(":::")
        second = clean.index(":::", first + 1)
    except ValueError:
        return [], []

    header_tokens: List[str] = []
    for ln in clean[:first]:
        if ln.startswith("m_atom") or ln == "{":
            continue
        for tok in ln.split():
            if tok not in ("{", "}"):
                header_tokens.append(tok)

    rows: List[List[str]] = []
    for ln in clean[first + 1:second]:
        if not ln or ln.startswith("#"):
            continue
        vals = split_mae_line_fast(ln)
        if vals:
            rows.append(vals)

    return header_tokens, rows


def mae_rows_to_atoms(headers: List[str], rows: List[List[str]], source: str, ct_index: int = 1) -> List[Atom]:
    atoms: List[Atom] = []
    if not headers:
        return atoms

    # Coordinate field alternatives seen across Maestro/Desmond exports.
    x_names = ["r_m_x_coord", "r_m_x", "r_ffio_x", "r_ffio_x_coord", "r_m_X_coord"]
    y_names = ["r_m_y_coord", "r_m_y", "r_ffio_y", "r_ffio_y_coord", "r_m_Y_coord"]
    z_names = ["r_m_z_coord", "r_m_z", "r_ffio_z", "r_ffio_z_coord", "r_m_Z_coord"]
    atom_names = ["s_m_pdb_atom_name", "s_m_atom_name", "s_m_mmod_atom_name", "s_ffio_pdb_atom_name", "s_ffio_atom_name"]
    res_names = ["s_m_pdb_residue_name", "s_m_residue_name", "s_m_pdb_residue", "s_ffio_pdb_residue_name", "s_ffio_residue_name"]
    chain_names = ["s_m_chain_name", "s_m_pdb_chain_name", "s_ffio_chain_name"]
    resid_names = ["i_m_residue_number", "i_m_pdb_residue_number", "i_ffio_residue_number", "s_m_pdb_residue_number"]
    elem_names = ["s_m_pdb_element", "s_m_atomic_symbol", "s_m_element", "s_ffio_atomic_symbol"]
    anum_names = ["i_m_atomic_number", "i_ffio_atomic_number"]

    for serial, vals in enumerate(rows, start=1):
        # Maestro rows usually start with row index, then values.
        if len(vals) == len(headers) + 1:
            vals = vals[1:]
        if len(vals) < len(headers):
            continue
        row = dict(zip(headers, vals[:len(headers)]))

        try:
            x = float(get_prop(row, x_names))
            y = float(get_prop(row, y_names))
            z = float(get_prop(row, z_names))
        except (TypeError, ValueError):
            continue

        atom_name = get_prop(row, atom_names, f"X{serial}").strip().strip('"') or f"X{serial}"
        res_name = get_prop(row, res_names, "LIG").strip().strip('"').upper() or "LIG"
        chain = get_prop(row, chain_names, "A").strip().strip('"') or "A"
        resid = get_prop(row, resid_names, str(ct_index)).strip().strip('"') or str(ct_index)
        element = get_prop(row, elem_names, "").strip().strip('"')
        if not element:
            anum = get_prop(row, anum_names, "")
            try:
                element = ATOMIC_NUM_TO_ELEM.get(int(float(anum)), "")
            except (TypeError, ValueError):
                element = ""
        if not element:
            # Crude but good enough for hydrogen filtering and PDB output.
            a = re.sub(r"[^A-Za-z]", "", atom_name)
            element = a[:1] if a else "X"

        record = atom_record_from_resname(res_name)
        atoms.append(Atom(record, atom_name, res_name, chain, str(resid), (x, y, z), element))

    return atoms


def read_mae_complexes(path: str) -> List[Tuple[str, List[Atom]]]:
    text = read_text_any(path)
    # Each f_m_ct generally contains one m_atom table. We preserve CT structure.
    ct_blocks = find_balanced_blocks(text, r"\bf_m_ct\b")
    if not ct_blocks:
        ct_blocks = [text]

    complexes: List[Tuple[str, List[Atom]]] = []
    base = os.path.basename(path)
    for ct_idx, ct in enumerate(ct_blocks, start=1):
        atom_blocks = find_balanced_blocks(ct, r"\bm_atom\s*\[\s*\d+\s*\]")
        if not atom_blocks:
            continue
        # Use the largest atom block in this CT if multiple are present.
        atom_block = max(atom_blocks, key=len)
        headers, rows = split_mae_table(atom_block)
        atoms = mae_rows_to_atoms(headers, rows, path, ct_index=ct_idx)
        if atoms:
            uid = base if len(ct_blocks) == 1 else f"{base}#ct{ct_idx}"
            complexes.append((uid, atoms))
    return complexes

# =============================================================================
# Complex construction
# =============================================================================

def build_complex_from_atoms(uid: str, source_path: str, atoms: List[Atom], ligand_resnames: Optional[Sequence[str]] = None) -> ComplexData:
    ligand_filter = {x.upper() for x in ligand_resnames} if ligand_resnames else set()

    protein_atoms: List[Atom] = []
    protein_heavy: List[Vec3] = []
    ca_coords: List[Vec3] = []
    ligand_atoms: List[Atom] = []
    ligand_heavy: List[Vec3] = []
    lig_names = set()

    for atom in atoms:
        res = atom.res_name.upper()
        heavy = not is_hydrogen(atom.atom_name, atom.element)

        is_user_lig = bool(ligand_filter) and res in ligand_filter
        is_auto_lig = (
            not ligand_filter
            and res not in SKIP_LIGAND_RESIDUES
            and res not in STANDARD_AA
        )

        if is_user_lig or is_auto_lig:
            ligand_atoms.append(atom)
            lig_names.add(res)
            if heavy:
                ligand_heavy.append(atom.coord)
            continue

        if res in STANDARD_AA and res not in SKIP_LIGAND_RESIDUES:
            protein_atoms.append(atom)
            if heavy:
                protein_heavy.append(atom.coord)
            if atom.atom_name.strip().upper() == "CA":
                ca_coords.append(atom.coord)

    errors = []
    if len(ca_coords) < 10 and len(protein_heavy) < 100:
        errors.append(f"protein atom/CA sayısı yetersiz: CA={len(ca_coords)}, heavy={len(protein_heavy)}")
    if len(ligand_heavy) < 3:
        errors.append(f"ligand ağır atom sayısı yetersiz: {len(ligand_heavy)}")

    prot_center = centroid(ca_coords if ca_coords else protein_heavy)
    lig_center = centroid(ligand_heavy)
    outward = normalize(sub(lig_center, prot_center))

    return ComplexData(
        uid=uid,
        filename=os.path.basename(source_path) if "#ct" not in uid else uid,
        source_path=source_path,
        ok=not errors,
        reason="; ".join(errors),
        protein_atoms=protein_atoms,
        protein_heavy=protein_heavy,
        ca_coords=ca_coords,
        ligand_atoms=ligand_atoms,
        ligand_heavy=ligand_heavy,
        ligand_resnames=sorted(lig_names),
        protein_center=prot_center,
        ligand_center=lig_center,
        outward=outward,
    )


def read_complex_file(path: str, ligand_resnames: Optional[Sequence[str]] = None) -> List[ComplexData]:
    lower = path.lower()
    if lower.endswith(".pdb"):
        atoms = read_pdb_atoms(path)
        return [build_complex_from_atoms(os.path.basename(path), path, atoms, ligand_resnames)]
    if lower.endswith(".mae") or lower.endswith(".maegz"):
        out = []
        for uid, atoms in read_mae_complexes(path):
            out.append(build_complex_from_atoms(uid, path, atoms, ligand_resnames))
        if not out:
            return [ComplexData(os.path.basename(path), os.path.basename(path), path, False, "MAE atom table okunamadı", [], [], [], [], [], [], (0,0,0), (0,0,0), (0,0,0))]
        return out
    return []

# =============================================================================
# Candidate directions and scoring
# =============================================================================

def fibonacci_sphere(n: int) -> List[Vec3]:
    out: List[Vec3] = []
    if n <= 1:
        return [(1.0, 0.0, 0.0)]
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        z = 1.0 - 2.0 * (i + 0.5) / n
        r = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden * i
        out.append((math.cos(theta) * r, math.sin(theta) * r, z))
    return out


def generate_candidate_vectors(outward: Vec3, n: int, hemisphere: bool = True) -> List[Vec3]:
    vectors = [normalize(outward)] if norm(outward) > 1e-8 else []
    for v in fibonacci_sphere(max(n * 3, 120)):
        v = normalize(v)
        if hemisphere and vectors and dot(v, outward) < -0.05:
            continue
        if all(abs(dot(v, old)) < 0.985 for old in vectors):
            vectors.append(v)
        if len(vectors) >= n:
            break
    return vectors[:n]


def bottleneck_profile(c: 'ComplexData', vector: Vec3, path_length: float,
                       step: float = 1.0) -> List[Tuple[float, float]]:
    """
    CAVER-style bottleneck profile.

    Path boyunca her `step` Å'da bir, o noktadan en yakın protein ağır atomuna
    olan minimum mesafeyi hesaplar. Sonuç (t_Å, clearance_Å) listesi.

    Yorumlama:
      - clearance büyük → o noktada tunnel geniş
      - clearance küçük → bottleneck (darboğaz)
      - clearance'ın profil boyunca dalgalanması = tunnel_uniformity (std)
    """
    u = normalize(vector)
    origin = c.ligand_center
    scoring_atoms = getattr(c, "scoring_heavy", c.protein_heavy)
    profile: List[Tuple[float, float]] = []

    t = 0.0
    while t <= path_length + 1e-9:
        point = add(origin, scale(u, t))
        if scoring_atoms:
            min_d = min(dist(point, p) for p in scoring_atoms)
        else:
            min_d = path_length
        profile.append((t, min_d))
        t += step
    return profile


def bottleneck_residues(c: 'ComplexData', vector: Vec3, bottleneck_t: float,
                        radius: float = 5.0) -> List[Tuple[str, str, str, float]]:
    """
    Bottleneck noktasının `radius` Å yakınındaki protein atomlarının
    bağlı oldukları (residue_name, residue_id, chain, distance) listesi.

    Bu CAVER'ın 'bottleneck residues' çıktısına karşılık gelir; SMD'de
    hangi residülerin çıkışı engellediğini gösterir.
    """
    u = normalize(vector)
    bottleneck_point = add(c.ligand_center, scale(u, bottleneck_t))
    hits: Dict[Tuple[str, str, str], float] = {}
    for atom in c.protein_atoms:
        d = dist(atom.coord, bottleneck_point)
        if d <= radius:
            key = (atom.res_name.strip().upper(), str(atom.resid).strip(), (atom.chain or "").strip())
            if key not in hits or d < hits[key]:
                hits[key] = d
    # En yakından en uzağa sırala
    return [(rn, rid, ch, d) for (rn, rid, ch), d in sorted(hits.items(), key=lambda x: x[1])]


def score_direction(c: ComplexData, vector: Vec3, path_length: float, cylinder_radius: float, near_length: float, near_radius: float) -> DirectionScore:
    u = normalize(vector)
    origin = c.ligand_center
    forward_count = 0
    close_count = 0
    obstruction = 0.0
    close_clash = 0.0
    min_clear = 999.0

    scoring_atoms = getattr(c, "scoring_heavy", c.protein_heavy)
    for p in scoring_atoms:
        rel = sub(p, origin)
        t = dot(rel, u)
        if t < 0.0 or t > path_length:
            continue
        closest = add(origin, scale(u, t))
        clearance = dist(p, closest)
        min_clear = min(min_clear, clearance)
        if clearance < cylinder_radius:
            forward_count += 1
            # Heavier penalty close to the path centerline and close to ligand.
            obstruction += ((cylinder_radius - clearance) / cylinder_radius) ** 2 * (1.0 + 0.4 * (1.0 - t / path_length))
        if t < near_length and clearance < near_radius:
            close_count += 1
            close_clash += ((near_radius - clearance) / near_radius) ** 2 * 4.0

    if min_clear == 999.0:
        min_clear = path_length

    outward_dot = dot(u, c.outward)
    inward_penalty = 0.0
    if outward_dot < 0.0:
        inward_penalty += 1000.0 * abs(outward_dot)
    elif outward_dot < 0.25:
        inward_penalty += 150.0 * (0.25 - outward_dot)

    # --- CAVER-style bottleneck profile (path boyunca clearance taraması) ---
    profile = bottleneck_profile(c, u, path_length, step=1.0)
    if profile:
        clearances = [cl for _, cl in profile]
        bn_t, bn_r = min(profile, key=lambda x: x[1])
        mean_clear = sum(clearances) / len(clearances)
        # Std (uniformity): düşük=düz tunnel, yüksek=darboğazlı/dalgalı
        var = sum((cl - mean_clear) ** 2 for cl in clearances) / len(clearances)
        uniformity = math.sqrt(var)
    else:
        bn_t, bn_r = 0.0, min_clear
        mean_clear = min_clear
        uniformity = 0.0

    # Favor open path, outward direction, and high minimum clearance.
    # YENİ TERİM: düzgün (uniform) bir kanalı tercih et — bottleneck profile std'si küçük olsun.
    # uniformity büyükse (=darboğazlı) skor artar (kötü).
    total = (
        60.0 * close_clash
        + 12.0 * obstruction
        + 2.0 * forward_count
        + inward_penalty
        - 35.0 * outward_dot
        - 1.5 * min(min_clear, 10.0)
        + 1.0 * uniformity                 # uniformity penalty (düşük std iyi)
        - 0.5 * min(mean_clear, 8.0)       # geniş ortalama tunnel iyi
    )

    return DirectionScore(
        vector=u,
        total=total,
        obstruction=obstruction,
        close_clash=close_clash,
        forward_count=forward_count,
        min_clearance=min_clear,
        outward_dot=outward_dot,
        axis=dominant_axis(u),
        bottleneck_t=bn_t,
        bottleneck_radius=bn_r,
        tunnel_uniformity=uniformity,
        mean_clearance=mean_clear,
        profile=profile,
    )


def best_direction_for_complex(c: ComplexData, candidates: Sequence[Vec3], args) -> DirectionScore:
    scores = [score_direction(c, v, args.path_length, args.cylinder_radius, args.near_length, args.near_radius) for v in candidates]
    return min(scores, key=lambda s: s.total)


def angle_between_vec(v1: Vec3, v2: Vec3) -> float:
    """İki birim vektör arasındaki açı (derece)."""
    a = normalize(v1)
    b = normalize(v2)
    c = max(-1.0, min(1.0, dot(a, b)))
    return math.degrees(math.acos(c))


def detect_multipath(rows: List[Dict[str, object]], top_n: int = 3,
                     angle_threshold: float = 30.0,
                     score_gap_threshold: float = 15.0) -> Dict[str, object]:
    """
    Top-N global aday yönü incele, aralarındaki açı yeterince büyükse
    multi-path unbinding tespit et.

    Returns:
      dict with:
        - top_n_vectors:   en iyi N adayın listesi (vec + aggregate skoru)
        - max_pairwise_angle: top-N içindeki en büyük açı (derece)
        - multipath_detected: bool — açı eşiği aşılırsa ve skorlar yakınsa True
        - rationale:       açıklama metni
    """
    top = rows[:max(2, min(top_n, len(rows)))]
    vecs = [(float(r["vx"]), float(r["vy"]), float(r["vz"])) for r in top]
    aggs = [float(r["aggregate"]) for r in top]

    # Tüm ikili açılar
    angles = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            angles.append((i, j, angle_between_vec(vecs[i], vecs[j])))

    max_angle = max(a[2] for a in angles) if angles else 0.0

    # Multi-path: top-N'in açıları büyük VE skorları yakın olmalı.
    # Eğer top1 ile top2-3'ün skorları çok farklıysa, alternatif yönler "gerçek" değil.
    score_gap = max(aggs[1:]) - aggs[0] if len(aggs) > 1 else 1e9
    score_close = score_gap < score_gap_threshold
    angle_far = max_angle >= angle_threshold

    multipath = score_close and angle_far

    if multipath:
        rationale = (
            f"Multi-path UNBINDING tespit edildi: top-{len(top)} adaylar arasında "
            f"max {max_angle:.1f}° açı var ve skor farkı sadece {score_gap:.1f} puan. "
            f"Ligand pocket'tan birden çok yoldan çıkabilir; her yön için ayrı SMD seti önerilir."
        )
    elif angle_far and not score_close:
        rationale = (
            f"Top adaylar arasında geniş açı var ({max_angle:.1f}°) ama top-1 belirgin "
            f"şekilde daha iyi (skor farkı {score_gap:.1f}). Tek-yönlü SMD yeterli."
        )
    else:
        rationale = (
            f"Tüm top-{len(top)} adaylar benzer yöne işaret ediyor (max açı {max_angle:.1f}°). "
            f"Tek baskın bir çıkış kanalı var, klasik SMD yeterli."
        )

    return {
        "top_n_vectors": [
            {"rank": i + 1,
             "vector": vecs[i],
             "aggregate": aggs[i],
             "axis": str(top[i]["axis"])}
            for i in range(len(vecs))
        ],
        "pairwise_angles": angles,
        "max_pairwise_angle": max_angle,
        "score_gap": score_gap,
        "multipath_detected": multipath,
        "rationale": rationale,
    }


def choose_global_direction(complexes: Sequence[ComplexData], args) -> Tuple[Vec3, List[Dict[str, object]], Dict[str, object]]:
    # Seed candidates with all local outward directions and their mean.
    mean_out = normalize((
        sum(c.outward[0] for c in complexes) / len(complexes),
        sum(c.outward[1] for c in complexes) / len(complexes),
        sum(c.outward[2] for c in complexes) / len(complexes),
    ))

    candidates: List[Vec3] = []
    for v in [mean_out] + [c.outward for c in complexes] + fibonacci_sphere(max(args.candidates * 3, 180)):
        v = normalize(v)
        if norm(v) < 1e-8:
            continue
        # Avoid directions that are globally opposite to the average outward vector.
        if dot(v, mean_out) < -0.10:
            continue
        if all(abs(dot(v, old)) < 0.995 for old in candidates):
            candidates.append(v)

    rows: List[Dict[str, object]] = []
    for idx, v in enumerate(candidates):
        scores = [score_direction(c, v, args.path_length, args.cylinder_radius, args.near_length, args.near_radius) for c in complexes]
        totals = [s.total for s in scores]
        dots = [s.outward_dot for s in scores]
        bad = sum(1 for d in dots if d < 0.15)
        mean_score = sum(totals) / len(totals)
        worst_score = max(totals)
        mean_dot = sum(dots) / len(dots)
        aggregate = mean_score + 0.45 * worst_score + 80.0 * bad - 35.0 * mean_dot
        rows.append({
            "rank": 0,
            "candidate_id": idx,
            "vx": v[0], "vy": v[1], "vz": v[2],
            "axis": dominant_axis(v),
            "aggregate": aggregate,
            "mean_score": mean_score,
            "worst_score": worst_score,
            "mean_outward_dot": mean_dot,
            "bad_dot_count": bad,
        })

    rows.sort(key=lambda r: float(r["aggregate"]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    best = rows[0]
    best_vec = normalize((float(best["vx"]), float(best["vy"]), float(best["vz"])))

    # Top-N multi-path tespiti
    multipath_info = detect_multipath(
        rows,
        top_n=getattr(args, "top_paths", 3),
        angle_threshold=getattr(args, "multipath_angle", 30.0),
        score_gap_threshold=getattr(args, "multipath_score_gap", 15.0),
    )

    return best_vec, rows, multipath_info

# =============================================================================
# Output helpers
# =============================================================================

def safe_base_name(uid: str) -> str:
    base = os.path.splitext(os.path.basename(uid.replace("#", "_")))[0]
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", base)


def pdb_atom_line(serial: int, atom: Atom) -> str:
    record = atom.record if atom.record in ("ATOM", "HETATM") else atom_record_from_resname(atom.res_name)
    atom_name = atom.atom_name[:4]
    res_name = atom.res_name[:3]
    chain = (atom.chain or "A")[:1]
    try:
        resid_int = int(float(str(atom.resid)))
    except ValueError:
        resid_int = serial % 9999
    x, y, z = atom.coord
    elem = (atom.element or atom_name[:1]).strip()[:2]
    return f"{record:<6}{serial:5d} {atom_name:<4s} {res_name:>3s} {chain}{resid_int:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {elem:>2s}\n"


def write_converted_pdbs(out_dir: str, results: Sequence[ComplexResult]) -> Dict[str, str]:
    pdb_dir = os.path.join(out_dir, "converted_pdb_for_vmd")
    os.makedirs(pdb_dir, exist_ok=True)
    mapping: Dict[str, str] = {}
    for r in results:
        base = safe_base_name(r.data.uid)
        out = os.path.join(pdb_dir, base + ".pdb")
        serial = 1
        with open(out, "w") as f:
            f.write(f"REMARK Converted for direction visualization from {r.data.filename}\n")
            for atom in r.data.protein_atoms + r.data.ligand_atoms:
                f.write(pdb_atom_line(serial, atom))
                serial += 1
            f.write("END\n")
        mapping[r.data.uid] = out
    return mapping


def write_global_vector(path: str, v: Vec3) -> None:
    with open(path, "w") as f:
        f.write(fmt_vec(v, 8) + "\n")


def write_report_csv(path: str, results: Sequence[ComplexResult]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "uid", "file", "ligand_resnames", "protein_heavy", "ligand_heavy",
            "prot_cx", "prot_cy", "prot_cz", "lig_cx", "lig_cy", "lig_cz",
            "outward_x", "outward_y", "outward_z",
            "local_best_x", "local_best_y", "local_best_z", "local_score", "local_axis",
            "local_bottleneck_t_A", "local_bottleneck_r_A", "local_uniformity", "local_mean_clearance_A",
            "global_x", "global_y", "global_z", "global_score", "global_axis",
            "global_forward_atoms", "global_min_clearance_A", "global_outward_dot",
            "global_bottleneck_t_A", "global_bottleneck_r_A", "global_uniformity", "global_mean_clearance_A",
        ])
        for r in results:
            g = r.global_score
            b = r.best
            writer.writerow([
                r.data.uid, r.data.filename, ";".join(r.data.ligand_resnames), len(r.data.protein_heavy), len(r.data.ligand_heavy),
                *[f"{x:.3f}" for x in r.data.protein_center], *[f"{x:.3f}" for x in r.data.ligand_center],
                *[f"{x:.6f}" for x in r.data.outward],
                *[f"{x:.6f}" for x in b.vector], f"{b.total:.3f}", b.axis,
                f"{b.bottleneck_t:.2f}", f"{b.bottleneck_radius:.2f}",
                f"{b.tunnel_uniformity:.3f}", f"{b.mean_clearance:.2f}",
                *([f"{x:.6f}" for x in g.vector] if g else ["", "", ""]),
                f"{g.total:.3f}" if g else "", g.axis if g else "",
                g.forward_count if g else "", f"{g.min_clearance:.3f}" if g else "", f"{g.outward_dot:.3f}" if g else "",
                f"{g.bottleneck_t:.2f}" if g else "", f"{g.bottleneck_radius:.2f}" if g else "",
                f"{g.tunnel_uniformity:.3f}" if g else "", f"{g.mean_clearance:.2f}" if g else "",
            ])


def write_candidate_scores_csv(path: str, rows: Sequence[Dict[str, object]], top_n: int) -> None:
    with open(path, "w", newline="") as f:
        fieldnames = ["rank", "candidate_id", "vx", "vy", "vz", "axis", "aggregate", "mean_score", "worst_score", "mean_outward_dot", "bad_dot_count"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows[:top_n]:
            writer.writerow(row)


def write_mdp_snippet(path: str, v: Vec3, rate: float, k: float) -> None:
    dim = ["Y" if abs(x) > 0.01 else "N" for x in v]
    with open(path, "w") as f:
        f.write("; Global consensus pull direction for AutoSMD\n")
        f.write(f"pull-coord1-geometry = direction-periodic\n")
        f.write(f"pull-coord1-dim      = {dim[0]} {dim[1]} {dim[2]}\n")
        f.write(f"pull-coord1-vec      = {fmt_vec(v, 6)}\n")
        f.write(f"pull-coord1-rate     = {rate}\n")
        f.write(f"pull-coord1-k        = {k}\n")


def write_summary(path: str, results: Sequence[ComplexResult], global_vec: Vec3, candidate_rows: Sequence[Dict[str, object]]) -> None:
    with open(path, "w") as f:
        f.write("Pulling direction advanced summary\n")
        f.write("==================================\n\n")
        f.write(f"Complex count: {len(results)}\n")
        f.write(f"Selected global vector: {fmt_vec(global_vec, 8)}\n")
        f.write(f"Dominant axis: {dominant_axis(global_vec)}\n\n")
        if candidate_rows:
            r = candidate_rows[0]
            f.write("Best global candidate metrics:\n")
            for k in ["aggregate", "mean_score", "worst_score", "mean_outward_dot", "bad_dot_count"]:
                f.write(f"  {k}: {r[k]}\n")
            f.write("\n")
        # Aggregate tunnel quality across complexes (global direction)
        bn_radii = [r.global_score.bottleneck_radius for r in results if r.global_score]
        uniformities = [r.global_score.tunnel_uniformity for r in results if r.global_score]
        if bn_radii:
            f.write("Tunnel quality (along selected global direction):\n")
            f.write(f"  bottleneck_radius (mean): {sum(bn_radii)/len(bn_radii):.2f} A\n")
            f.write(f"  bottleneck_radius (min) : {min(bn_radii):.2f} A   <- darboğazda en sıkışan kompleks\n")
            f.write(f"  tunnel_uniformity (mean): {sum(uniformities)/len(uniformities):.2f}\n")
            f.write(f"  tunnel_uniformity (max) : {max(uniformities):.2f}   <- en dalgalı tunnel\n")
            f.write("  Yorum: bottleneck < 1.5 A ise ligand sıkışır; uniformity > 3 A dalgalı tunnel\n\n")
        f.write("Per-complex scores:\n")
        for r in results:
            g = r.global_score
            if g:
                f.write(
                    f"  {r.data.uid}: ligand={','.join(r.data.ligand_resnames)} "
                    f"local={fmt_vec(r.best.vector,4)} local_score={r.best.total:.1f} "
                    f"global_score={g.total:.1f} forward_atoms={g.forward_count} "
                    f"clearance={g.min_clearance:.2f}A outward_dot={g.outward_dot:.2f} "
                    f"bn_t={g.bottleneck_t:.1f}A bn_r={g.bottleneck_radius:.2f}A "
                    f"unif={g.tunnel_uniformity:.2f}\n"
                )
            else:
                f.write(f"  {r.data.uid}: no global score\n")

# =============================================================================
# VMD outputs
# =============================================================================

def vmd_reps_block(mol_var: str, lig_resnames: Sequence[str]) -> str:
    lig_sel = " ".join(lig_resnames) if lig_resnames else "LIG UNK"
    return f"""
mol delrep 0 ${mol_var}
mol representation NewCartoon 0.30 10 4.1 0
mol color ColorID 6
mol selection {{protein}}
mol material Opaque
mol addrep ${mol_var}

mol representation Licorice 0.20 12 12
mol color ColorID 3
mol selection {{resname {lig_sel}}}
mol material Opaque
mol addrep ${mol_var}

mol representation Surf 1.40 0
mol color ColorID 23
mol selection {{protein}}
mol material Transparent
mol addrep ${mol_var}
"""


def draw_arrow_tcl(mol_var: str, start: Vec3, end: Vec3, color: str = "orange", tip_color: str = "red") -> str:
    mid = add(start, scale(sub(end, start), 0.82))
    return f"""
graphics ${mol_var} color {color}
graphics ${mol_var} cylinder {tcl_vec(start)} {tcl_vec(mid)} radius 0.25 filled yes
graphics ${mol_var} color {tip_color}
graphics ${mol_var} cone {tcl_vec(mid)} {tcl_vec(end)} radius 0.55 filled yes
"""


def write_vmd_single(path: str, pdb_path: str, r: ComplexResult, global_vec: Vec3, arrow_len: float) -> None:
    lig_c = r.data.ligand_center
    local_end = add(lig_c, scale(r.best.vector, arrow_len))
    global_end = add(lig_c, scale(global_vec, arrow_len))
    with open(path, "w") as f:
        f.write(f"""
# VMD direction visualization for {r.data.uid}
if {{[molinfo num] == 0}} {{ mol new {{{pdb_path}}} type pdb waitfor all }}
set mol [molinfo top]
{vmd_reps_block('mol', r.data.ligand_resnames)}

graphics $mol color green
graphics $mol sphere {tcl_vec(r.data.protein_center)} radius 1.1 resolution 20
graphics $mol color yellow
graphics $mol sphere {tcl_vec(r.data.ligand_center)} radius 0.9 resolution 20

# Global vector = orange/red
{draw_arrow_tcl('mol', lig_c, global_end, 'orange', 'red')}
# Local best vector = cyan/blue
{draw_arrow_tcl('mol', lig_c, local_end, 'cyan', 'blue')}

display projection orthographic
display depthcue off
color Display Background black
axes location off
puts "GLOBAL vector: {fmt_vec(global_vec, 6)}"
puts "LOCAL  vector: {fmt_vec(r.best.vector, 6)}"
""")


def write_vmd_all(path: str, pdb_map: Dict[str, str], results: Sequence[ComplexResult], global_vec: Vec3, arrow_len: float) -> None:
    with open(path, "w") as f:
        f.write("""
# VMD all complexes - global direction visualization
# Commands: next_mol, prev_mol, show_mol N, list_mols

display projection orthographic
display depthcue off
color Display Background black
axes location off
""")
        for i, r in enumerate(results):
            pdb_path = pdb_map[r.data.uid]
            lig_c = r.data.ligand_center
            global_end = add(lig_c, scale(global_vec, arrow_len))
            local_end = add(lig_c, scale(r.best.vector, arrow_len))
            f.write(f"\n# Complex {i}: {r.data.uid}\n")
            f.write(f"mol new {{{pdb_path}}} type pdb waitfor all\n")
            f.write(f"set molid_{i} [molinfo top]\nset cur_mol $molid_{i}\n")
            f.write(vmd_reps_block("cur_mol", r.data.ligand_resnames))
            f.write(f"graphics $cur_mol color green\ngraphics $cur_mol sphere {tcl_vec(r.data.protein_center)} radius 1.1 resolution 20\n")
            f.write(f"graphics $cur_mol color yellow\ngraphics $cur_mol sphere {tcl_vec(lig_c)} radius 0.9 resolution 20\n")
            f.write(draw_arrow_tcl("cur_mol", lig_c, global_end, "orange", "red"))
            f.write(draw_arrow_tcl("cur_mol", lig_c, local_end, "cyan", "blue"))
        for i in range(1, len(results)):
            f.write(f"mol off $molid_{i}\n")
        molids = " ".join([f"$molid_{i}" for i in range(len(results))])
        f.write(f"""
set _current_mol 0
set _mol_count {len(results)}
set _mol_ids [list {molids}]
proc show_mol {{idx}} {{
    global _current_mol _mol_ids _mol_count
    foreach m $_mol_ids {{ mol off $m }}
    set idx [expr {{($idx + $_mol_count) % $_mol_count}}]
    mol on [lindex $_mol_ids $idx]
    mol top [lindex $_mol_ids $idx]
    set _current_mol $idx
    display resetview
    puts "Active complex index: $idx"
}}
proc next_mol {{}} {{ global _current_mol; show_mol [expr {{$_current_mol + 1}}] }}
proc prev_mol {{}} {{ global _current_mol; show_mol [expr {{$_current_mol - 1}}] }}
proc list_mols {{}} {{
""")
        for i, r in enumerate(results):
            f.write(f"    puts \"{i}: {r.data.uid}\"\n")
        f.write(f"""
}}
show_mol 0
puts "Global vector: {fmt_vec(global_vec, 6)}"
puts "Orange/red = GLOBAL; cyan/blue = local best"
""")


def write_vmd_outputs(out_dir: str, results: Sequence[ComplexResult], global_vec: Vec3, arrow_len: float) -> None:
    pdb_map = write_converted_pdbs(out_dir, results)
    single_dir = os.path.join(out_dir, "vmd_single")
    os.makedirs(single_dir, exist_ok=True)
    for r in results:
        base = safe_base_name(r.data.uid)
        write_vmd_single(os.path.join(single_dir, base + ".tcl"), pdb_map[r.data.uid], r, global_vec, arrow_len)
    write_vmd_all(os.path.join(out_dir, "vmd_all_global_direction.tcl"), pdb_map, results, global_vec, arrow_len)


# =============================================================================
# Scoring atom preparation
# =============================================================================

def prepare_scoring_atoms(c: ComplexData, scoring_radius: float, max_scoring_atoms: int) -> None:
    """Keep only protein heavy atoms near the ligand for direction scoring.

    Direction obstruction is only meaningful around the ligand exit path. Filtering
    makes MAE batches much faster and avoids scoring distant protein regions that
    cannot intersect a 3.4 nm pull path.
    """
    if not c.protein_heavy:
        setattr(c, "scoring_heavy", [])
        return
    atoms_with_d = [(dist(p, c.ligand_center), p) for p in c.protein_heavy]
    near = [(d, p) for d, p in atoms_with_d if d <= scoring_radius]
    if not near:
        near = atoms_with_d
    near.sort(key=lambda x: x[0])
    if max_scoring_atoms and len(near) > max_scoring_atoms:
        near = near[:max_scoring_atoms]
    setattr(c, "scoring_heavy", [p for _, p in near])

# =============================================================================
# Main analysis
# =============================================================================

def collect_complex_files(directory: str) -> List[str]:
    exts = (".pdb", ".mae", ".maegz")
    return sorted(os.path.join(directory, f) for f in os.listdir(directory) if f.lower().endswith(exts))


def analyze_directory(directory: str, args) -> Tuple[List[ComplexResult], Vec3, List[Dict[str, object]], Dict[str, object]]:
    files = collect_complex_files(directory)
    if not files:
        raise SystemExit(f"[ERROR] .pdb/.mae/.maegz kompleks dosyası bulunamadı: {directory}")

    ligand_filter = args.ligand_resname if args.ligand_resname else None
    complexes: List[ComplexData] = []

    print("\n" + "=" * 78)
    print(f"Pulling direction analysis: {len(files)} file(s)")
    print(f"Directory: {os.path.abspath(directory)}")
    print("Supported: .pdb, .mae, .maegz")
    print("=" * 78)

    for path in files:
        cs = read_complex_file(path, ligand_resnames=ligand_filter)
        for c in cs:
            if not c.ok:
                print(f"[SKIP] {c.uid}: {c.reason}")
                continue
            prepare_scoring_atoms(c, args.scoring_radius, args.max_scoring_atoms)
            complexes.append(c)
            scoring_n = len(getattr(c, "scoring_heavy", c.protein_heavy))
            print(
                f"[OK] {c.uid}: ligand={','.join(c.ligand_resnames)} "
                f"protein_heavy={len(c.protein_heavy)} scoring_atoms={scoring_n} "
                f"ligand_heavy={len(c.ligand_heavy)} outward={fmt_vec(c.outward, 3)}"
            )

    if not complexes:
        raise SystemExit("[ERROR] Geçerli protein-ligand kompleksi bulunamadı. Ligand resname gerekebilir: --ligand-resname LIG")

    print("\n[1/3] Per-complex local best directions")
    temp_results: List[ComplexResult] = []
    for c in complexes:
        cand = generate_candidate_vectors(c.outward, n=args.candidates, hemisphere=True)
        best = best_direction_for_complex(c, cand, args)
        temp_results.append(ComplexResult(data=c, best=best))
        print(
            f"  {c.uid}: best={fmt_vec(best.vector, 4)} axis={best.axis} "
            f"score={best.total:.1f} forward={best.forward_count} clear={best.min_clearance:.2f}A "
            f"bn_t={best.bottleneck_t:.1f}A bn_r={best.bottleneck_radius:.2f}A "
            f"unif={best.tunnel_uniformity:.2f} outdot={best.outward_dot:.2f}"
        )

    print("\n[2/3] Global direction optimization across all complexes")
    global_vec, candidate_rows, multipath_info = choose_global_direction(complexes, args)
    print(f"  Selected GLOBAL vector: {fmt_vec(global_vec, 8)}  axis={dominant_axis(global_vec)}")
    if candidate_rows:
        row = candidate_rows[0]
        print(
            f"  Aggregate={float(row['aggregate']):.1f}, mean={float(row['mean_score']):.1f}, "
            f"worst={float(row['worst_score']):.1f}, mean_outward_dot={float(row['mean_outward_dot']):.2f}"
        )

    # ---- TOP-N TUNNEL & MULTI-PATH DETECTION ----
    print("\n[2b/3] Top alternative pull directions (multi-path check)")
    for entry in multipath_info["top_n_vectors"]:
        v = entry["vector"]
        print(f"  rank{entry['rank']}: {fmt_vec(v, 4)}  axis={entry['axis']}  aggregate={entry['aggregate']:.1f}")
    if multipath_info["pairwise_angles"]:
        print(f"  Top-N içi en büyük ikili açı: {multipath_info['max_pairwise_angle']:.1f}°")
        print(f"  Top1 vs Top2 skor farkı   : {multipath_info['score_gap']:.1f}")
    if multipath_info["multipath_detected"]:
        print(f"  [UYARI] {multipath_info['rationale']}")
    else:
        print(f"  [OK] {multipath_info['rationale']}")

    print("\n[3/3] Scoring selected global direction per complex")
    final_results: List[ComplexResult] = []
    for r in temp_results:
        g = score_direction(r.data, global_vec, args.path_length, args.cylinder_radius, args.near_length, args.near_radius)
        r.global_score = g
        final_results.append(r)
        print(
            f"  {r.data.uid}: gscore={g.total:.1f} forward={g.forward_count} "
            f"clear={g.min_clearance:.2f}A bn_t={g.bottleneck_t:.1f}A bn_r={g.bottleneck_radius:.2f}A "
            f"unif={g.tunnel_uniformity:.2f} outdot={g.outward_dot:.2f}"
        )

    return final_results, global_vec, candidate_rows, multipath_info

# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="PDB/MAE komplekslerinden ortak/global SMD çekme yönü belirle.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("directory", nargs="?", default=DEFAULT_DIR, help="Kompleks dosyalarının bulunduğu klasör")
    p.add_argument("--ligand-resname", nargs="+", default=None,
                   help="Ligand resname(leri). Verilmezse su/iyon/protein olmayan residue ligand kabul edilir.")
    p.add_argument("--candidates", type=int, default=60, help="Her kompleks için üretilecek aday yön sayısı")
    p.add_argument("--scoring-radius", type=float, default=45.0,
                   help="Ligand merkezinden bu Å yarıçap içindeki protein atomları skorlamada kullanılır")
    p.add_argument("--max-scoring-atoms", type=int, default=1500,
                   help="Her kompleks için skorlamada kullanılacak maksimum protein ağır atom sayısı")
    p.add_argument("--path-length", type=float, default=34.0,
                   help="Angstrom cinsinden analiz yolu. 34 A = 3.4 nm pull mesafesi")
    p.add_argument("--cylinder-radius", type=float, default=4.0, help="Protein obstruction tüp yarıçapı, Angstrom")
    p.add_argument("--near-length", type=float, default=8.0, help="Ligand önündeki yakın bölge uzunluğu, Angstrom")
    p.add_argument("--near-radius", type=float, default=3.0, help="Yakın çakışma yarıçapı, Angstrom")
    p.add_argument("--rate", type=float, default=0.00034, help="GROMACS pull rate nm/ps")
    p.add_argument("--k", type=float, default=1255.2, help="GROMACS spring constant kJ/mol/nm^2")
    p.add_argument("--out-dir", default=None, help="Çıktı klasörü. Varsayılan: giriş klasörü")
    p.add_argument("--global-vector-name", default="global_pull_vector.txt", help="Yazılacak global vektör dosyası")
    p.add_argument("--copy-to-rep1", action="store_true", help="Seçilen vektörü Rep1/global_pull_vector.txt konumuna da kopyala")
    p.add_argument("--rep1-vector-path", default=DEFAULT_REP1_VECTOR, help="Rep1 AutoSMD global vektör yolu")
    p.add_argument("--vmd", action="store_true", help="VMD Tcl görselleştirme dosyaları üret")
    p.add_argument("--arrow", type=float, default=20.0, help="VMD ok uzunluğu, Angstrom")
    p.add_argument("--top-candidates", type=int, default=200, help="CSV'ye yazılacak en iyi global aday sayısı")
    # --- Multi-path tunnel detection ---
    p.add_argument("--top-paths", type=int, default=3,
                   help="Multi-path kontrolünde değerlendirilecek top-N aday sayısı")
    p.add_argument("--multipath-angle", type=float, default=30.0,
                   help="Top-N adaylar arası bu açıyı (derece) aşan farklar multi-path işareti")
    p.add_argument("--multipath-score-gap", type=float, default=15.0,
                   help="Top1-Top2 skor farkı bu değerin altındaysa alternatifler ciddiye alınır")
    p.add_argument("--write-profiles", action="store_true",
                   help="Her kompleks için bottleneck profile CSV dosyaları yaz")
    p.add_argument("--bottleneck-radius-residues", type=float, default=5.0,
                   help="Bottleneck noktası civarında bu Å yarıçap içindeki residüleri raporla")
    return p


def write_bottleneck_profile_csv(out_path: str, results: Sequence[ComplexResult]) -> None:
    """Tüm komplekslerin global yön bottleneck profilini tek bir CSV'ye yaz."""
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["complex_uid", "t_angstrom", "clearance_angstrom"])
        for r in results:
            g = r.global_score
            if g is None or g.profile is None:
                continue
            for t_val, cl in g.profile:
                w.writerow([r.data.uid, f"{t_val:.2f}", f"{cl:.3f}"])


def write_bottleneck_residues_report(out_path: str, results: Sequence[ComplexResult],
                                     global_vec: Vec3, radius: float = 5.0) -> None:
    """Her kompleks için global yön bottleneck noktası civarındaki residüleri raporla."""
    with open(out_path, "w") as f:
        f.write(f"# Bottleneck residues (within {radius:.1f} A of bottleneck point along global pull vector)\n")
        f.write(f"# Global vector: {fmt_vec(global_vec, 6)}\n\n")
        for r in results:
            g = r.global_score
            if g is None:
                continue
            residues = bottleneck_residues(r.data, global_vec, g.bottleneck_t, radius=radius)
            f.write(f"=== {r.data.uid} ===\n")
            f.write(f"  bottleneck_t   = {g.bottleneck_t:.2f} A\n")
            f.write(f"  bottleneck_rad = {g.bottleneck_radius:.2f} A\n")
            f.write(f"  uniformity     = {g.tunnel_uniformity:.2f}\n")
            f.write(f"  mean_clearance = {g.mean_clearance:.2f} A\n")
            f.write(f"  Bottleneck residues (sorted by distance):\n")
            for rn, rid, ch, d in residues[:15]:
                ch_str = f" chain {ch}" if ch.strip() else ""
                f.write(f"    {rn:<4s} {str(rid):>5s}{ch_str}  d={d:.2f} A\n")
            f.write("\n")


def write_multipath_report(out_path: str, multipath_info: Dict[str, object],
                           global_vec: Vec3) -> None:
    """Multi-path detection sonucunu insan-okur biçimde raporla."""
    with open(out_path, "w") as f:
        f.write("Multi-path unbinding tunnel report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Selected global vector: {fmt_vec(global_vec, 6)}\n\n")
        f.write(f"Top-{len(multipath_info['top_n_vectors'])} candidate directions:\n")
        for entry in multipath_info["top_n_vectors"]:
            v = entry["vector"]
            f.write(f"  Rank {entry['rank']}: ({v[0]:+.4f}, {v[1]:+.4f}, {v[2]:+.4f})  "
                    f"axis={entry['axis']}  aggregate={entry['aggregate']:.2f}\n")
        f.write("\nPairwise angles between top candidates:\n")
        for i, j, ang in multipath_info["pairwise_angles"]:
            f.write(f"  rank{i+1} vs rank{j+1}: {ang:.1f} degrees\n")
        f.write(f"\nMax pairwise angle: {multipath_info['max_pairwise_angle']:.1f} degrees\n")
        f.write(f"Top1-Top2 score gap: {multipath_info['score_gap']:.2f}\n\n")
        f.write(f"Multi-path detected: {multipath_info['multipath_detected']}\n")
        f.write(f"Rationale: {multipath_info['rationale']}\n")


def main() -> None:
    args = build_parser().parse_args()
    directory = os.path.abspath(args.directory)
    if not os.path.isdir(directory):
        raise SystemExit(f"[ERROR] Klasör bulunamadı: {directory}")

    out_dir = os.path.abspath(args.out_dir) if args.out_dir else directory
    os.makedirs(out_dir, exist_ok=True)

    results, global_vec, candidate_rows, multipath_info = analyze_directory(directory, args)

    global_vec_path = os.path.join(out_dir, args.global_vector_name)
    report_csv = os.path.join(out_dir, "pulling_direction_report.csv")
    candidate_csv = os.path.join(out_dir, "global_candidate_scores.csv")
    summary_txt = os.path.join(out_dir, "pulling_direction_summary.txt")
    mdp_snippet = os.path.join(out_dir, "global_pull_mdp_snippet.mdp")
    # --- New outputs ---
    multipath_txt = os.path.join(out_dir, "multipath_report.txt")
    bn_residues_txt = os.path.join(out_dir, "bottleneck_residues.txt")
    profile_csv = os.path.join(out_dir, "bottleneck_profiles.csv")

    write_global_vector(global_vec_path, global_vec)
    write_report_csv(report_csv, results)
    write_candidate_scores_csv(candidate_csv, candidate_rows, top_n=args.top_candidates)
    write_summary(summary_txt, results, global_vec, candidate_rows)
    write_mdp_snippet(mdp_snippet, global_vec, rate=args.rate, k=args.k)
    write_multipath_report(multipath_txt, multipath_info, global_vec)
    write_bottleneck_residues_report(bn_residues_txt, results, global_vec,
                                     radius=args.bottleneck_radius_residues)
    if args.write_profiles:
        write_bottleneck_profile_csv(profile_csv, results)

    # Always write PDB copies because MAE files are not always directly usable in VMD.
    write_converted_pdbs(out_dir, results)
    if args.vmd:
        write_vmd_outputs(out_dir, results, global_vec, arrow_len=args.arrow)

    if args.copy_to_rep1:
        os.makedirs(os.path.dirname(args.rep1_vector_path), exist_ok=True)
        write_global_vector(args.rep1_vector_path, global_vec)

    print("\n" + "=" * 78)
    print("OUTPUTS")
    print("=" * 78)
    print(f"Global vector       : {global_vec_path}")
    if args.copy_to_rep1:
        print(f"Copied to Rep1      : {args.rep1_vector_path}")
    print(f"Summary             : {summary_txt}")
    print(f"Report CSV          : {report_csv}")
    print(f"Candidates CSV      : {candidate_csv}")
    print(f"MDP snippet         : {mdp_snippet}")
    print(f"Multi-path report   : {multipath_txt}")
    print(f"Bottleneck residues : {bn_residues_txt}")
    if args.write_profiles:
        print(f"Bottleneck profiles : {profile_csv}")
    print(f"PDB copies          : {os.path.join(out_dir, 'converted_pdb_for_vmd')}/")
    if args.vmd:
        print(f"VMD master          : {os.path.join(out_dir, 'vmd_all_global_direction.tcl')}")
        print(f"VMD single          : {os.path.join(out_dir, 'vmd_single')}/")

    print("\nUse this vector in autosmd_onepro_software.py:")
    print(f"  cp {global_vec_path} {DEFAULT_REP1_VECTOR}")
    print("\nSelected vector:")
    print(f"  {fmt_vec(global_vec, 8)}")
    if multipath_info["multipath_detected"]:
        print("\n[!] MULTI-PATH UYARISI:")
        print(f"    {multipath_info['rationale']}")
        print(f"    Alternatif yönler için '{multipath_txt}' dosyasına bakın.")
    print("=" * 78)


if __name__ == "__main__":
    main()
