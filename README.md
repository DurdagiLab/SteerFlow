# SteerFlow: Automated Steered Molecular Dynamics for Protein-Ligand Unbinding

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Engine](https://img.shields.io/badge/Engine-GROMACS%202021%2B-green)
![Force field](https://img.shields.io/badge/Force%20field-CHARMM36m%20%2F%20CGenFF-purple)
![Method](https://img.shields.io/badge/Method-Constant--velocity%20SMD-orange)
![Status](https://img.shields.io/badge/Status-Research%20Workflow-red)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

SteerFlow is an automated two-stage workflow for running **constant-velocity steered molecular dynamics (SMD)** on series of protein-ligand complexes with **GROMACS** and the **CHARMM36m/CGenFF** force fields. Stage 1 selects a consensus pulling direction. Stage 2 runs and analyses multi-replica pulling simulations.

---

## Overview

Ligands that bind the same site are only comparable by SMD rupture force or pulling work if every system is simulated under the same protocol, including the same pulling direction. SteerFlow standardises that protocol from start to finish:

1. **`find_pulling_direction.py`** analyses the static geometry of all complexes and selects **one global pulling vector**: the exit direction that is least obstructed across all ligands.
2. **`autosmd_onepro_software.py`** parametrises each ligand, builds and equilibrates the solvated complex, pulls the ligand along the global vector in several replicas, and computes rupture forces, work and the times at which interactions are lost from PBC-corrected trajectories.

The workflow combines:

- geometry-based consensus selection of the pulling direction, with a check for multiple possible exit paths
- automated CGenFF ligand parametrisation with penalty-score quality control
- simulation boxes sized along the pulling direction, with a half-box safety check
- staged equilibration (restrained NVT → restrained NPT → unrestrained NPT) followed by a pre-pull ligand-RMSD quality gate
- ligand-aware Cα restraints during pulling (Truong et al., 2024, mode 3)
- binding-pocket contact and H-bond analysis, smoothed rupture force, signed work, and replica consistency statistics

```mermaid
flowchart LR
    A[Protein–ligand complexes<br/>.pdb / .mae / .maegz] --> B[find_pulling_direction.py]
    B --> C[global_pull_vector.txt]
    C --> D[autosmd_onepro_software.py]
    E[Ligand .mol2 + receptor .pdb] --> D
    F[sMD_need/ reference .mdp] --> D
    D --> G[CGenFF → topology → box → ions → EM]
    G --> H[NVT 1 ns → NPT 2 ns → NPT unrestrained 2 ns]
    H --> I[SMD 3 ns × N replicas]
    I --> J[Fmax, work, contact/H-bond loss,<br/>RMSD, figures, summary CSV]
```

---

## Repository Structure

```
SteerFlow/
├── scripts/
│   ├── find_pulling_direction.py      # Stage 1: consensus pulling-direction selection
│   └── autosmd_onepro_software.py     # Stage 2: automated multi-replica SMD (AutoSMD v2.4)
├── sMD_need/                          # Reference GROMACS run-parameter files
│   ├── ions.mdp                       # genion pre-processing
│   ├── em.mdp                         # steepest-descent minimisation
│   ├── nvt.mdp                        # 1 ns position-restrained NVT
│   ├── npt.mdp                        # 2 ns position-restrained NPT
│   ├── npt_unrestrained.mdp           # 2 ns unrestrained NPT
│   └── md_pull.mdp                    # 3 ns constant-velocity SMD (example instance)
├── requirements.txt
├── LICENSE
└── README.md
```

Each script and `.mdp` file begins with a detailed header describing its method, parameters and outputs.

---

## Key Method Choices

### 1. Consensus Pulling Direction (Stage 1)

Candidate directions are sampled quasi-uniformly on the unit sphere (Fibonacci lattice). Each candidate is scored for each complex by how obstructed a straight 34 Å exit path from the ligand centroid would be:

| Term | Role |
|---|---|
| Near-path clash (first 8 Å, radius 3 Å) | Strongly penalises immediate steric blocking |
| Cylinder obstruction (radius 4 Å) | Penalises protein atoms along the path, weighted toward the ligand |
| Outward alignment | Favours directions pointing from the protein Cα centroid toward the ligand |
| Minimum / mean clearance | Favours wide paths |
| Clearance uniformity (std) | Favours paths without a narrow bottleneck (CAVER-inspired profile) |

The global vector minimises an aggregate over all complexes:

```
A(u) = mean_i S_i(u) + 0.45 · max_i S_i(u) + 80 · N_bad − 35 · mean_i(u·o_i)
```

The worst-case term and `N_bad` (the number of complexes whose outward alignment is below 0.15) prevent the selection of a direction that suits most ligands but is blocked for one of them. When the top-ranked candidates diverge by ≥ 30° but have similar scores, the run is flagged as having **multiple possible exit paths**.

### 2. Simulation Protocol (Stage 2)

| Stage | Duration | Ensemble | Restraints |
|---|---|---|---|
| Energy minimisation | Fmax < 500 kJ mol⁻¹ nm⁻¹ | – | – |
| NVT | 1 ns | 310 K, V-rescale | protein heavy atoms (`-DPOSRES`) |
| NPT | 2 ns | 310 K, 1 bar, C-rescale | protein heavy atoms (`-DPOSRES`) |
| NPT (unrestrained) | 2 ns | 310 K, 1 bar, C-rescale | none |
| SMD | 3 ns | NVT, 310 K | Cα atoms > 1.2 nm from ligand (`-DPOSRES_CA_FAR`) |

Common settings: PME electrostatics (1.2 nm), van der Waals cut-off at 1.2 nm with force-switch from 1.0 nm, no dispersion correction, LINCS (bonds to H), 2 fs time step, 0.15 M NaCl, TIP3P water.

SMD settings: umbrella pulling with `direction-periodic` geometry, **v = 0.001 nm ps⁻¹** (≈ 1 m s⁻¹), **k = 600 kJ mol⁻¹ nm⁻²**, 3.0 nm spring travel, pull output every 10 fs. Default: **3 replicas** per ligand, each with a distinct velocity seed.

### 3. Analysis Definitions

| Metric | Definition |
|---|---|
| Rupture force (Fmax) | Maximum of the 20 ps centred moving average of the **signed** force (absolute value taken after smoothing); first 50 ps skipped |
| Primary window | From 50 ps to the contact-loss time + 200 ps |
| Contact-loss time | First time after which ligand–pocket contacts stay ≤ 5 for 500 ps |
| H-bond-loss time | First time after which ligand–pocket H-bonds stay at 0 for 500 ps (r ≤ 0.35 nm, angle ≤ 30°) |
| Work | Signed trapezoidal integral `W = Σ ½(F_k + F_k+1)(ξ_k+1 − ξ_k)` |
| Pocket | Protein residues within 0.6 nm of the ligand at the end of unrestrained NPT |
| Replica QC | Mean, SD, coefficient of variation and z-score outliers of the primary Fmax |

Force units: 1 kJ mol⁻¹ nm⁻¹ = 1.66054 pN.

---

## Requirements

### Software

- **Python ≥ 3.8**, with `numpy` (required) and `matplotlib` (optional, for figures)
- **GROMACS ≥ 2021** (`gmx` in `PATH`; GPU is detected automatically)
- **CGenFF program** (SilcsBio; requires a separate licence)
- **CHARMM36m force field port for GROMACS** (`charmm36-*.ff`, MacKerell laboratory)
- **`cgenff_charmm2gmx_py3_nx2.py`** converter (MacKerell laboratory; requires `networkx`)
- **VMD** (optional) to view the pulling direction

`find_pulling_direction.py` uses only the Python standard library.

### Environment Used in the Original Study

| Component | Version |
|---|---|
| CHARMM36m force field (GROMACS port) | `charmm36-feb2026_cgenff-5.0.ff` |
| CGenFF | 5.0 (SilcsBio 2026.1-alpha) |

### Installation

```bash
git clone https://github.com/DurdagiLab/SteerFlow.git
cd SteerFlow
pip install -r requirements.txt
```

> The CGenFF program, the CHARMM36 force-field directory and the converter script are third-party software. They are **not** distributed with this repository and must be obtained from their providers.

---

## Input

### Stage 1

A directory containing one or more protein–ligand complexes (`.pdb`, `.mae` or `.maegz`) that are **aligned in a common receptor frame**.

### Stage 2

```
BASE_DIR/
├── pdb_files/            # <ligand>.mol2 (ligand already posed in the binding site)
├── protein_pdb/          # <ligand>_protein.pdb, or a single receptor .pdb for all ligands
├── sMD_need/             # the .mdp files from this repository
└── global_pull_vector.txt
```

---

## Usage

### Stage 1: Pulling Direction

```bash
python3 scripts/find_pulling_direction.py /path/to/complexes --vmd
```

With an explicit ligand residue name and a path length matched to the 3.0 nm SMD pull:

```bash
python3 scripts/find_pulling_direction.py /path/to/complexes \
  --ligand-resname UNK \
  --path-length 30 \
  --write-profiles \
  --vmd
```

Check the result visually in VMD (orange arrow = global vector, cyan arrow = best direction for that complex):

```bash
vmd -e /path/to/complexes/vmd_all_global_direction.tcl
# inside VMD: next_mol / prev_mol / list_mols
```

### Stage 2: Steered MD

```bash
cp /path/to/complexes/global_pull_vector.txt /path/to/project/

python3 scripts/autosmd_onepro_software.py \
  --base-dir /path/to/project \
  --cgenff-dir /path/to/cgenff \
  --charmm-dir /path/to/charmm36_cgenff.ff \
  --charmm2gmx /path/to/cgenff_charmm2gmx_py3_nx2.py \
  --replicas 3 \
  --ntomp 8
```

Resume an interrupted pull:

```bash
python3 scripts/autosmd_onepro_software.py --base-dir /path/to/project --resume-pull
```

---

## Main Options

### `find_pulling_direction.py`

| Argument | Description | Default |
|---|---|---|
| `directory` | Folder containing the complex files | workstation path |
| `--ligand-resname` | Ligand residue name(s); automatic detection if omitted | auto |
| `--candidates` | Candidate directions per complex | 60 |
| `--path-length` | Length of the exit path analysed (Å) | 34.0 |
| `--cylinder-radius` | Radius of the obstruction cylinder (Å) | 4.0 |
| `--near-length`, `--near-radius` | Near-path clash region (Å) | 8.0, 3.0 |
| `--scoring-radius`, `--max-scoring-atoms` | Protein atom subset used for scoring | 45.0 Å, 1500 |
| `--top-paths`, `--multipath-angle`, `--multipath-score-gap` | Multi-path detection | 3, 30°, 15 |
| `--write-profiles` | Write clearance (bottleneck) profiles | off |
| `--vmd`, `--arrow` | VMD scenes and arrow length (Å) | off, 20.0 |
| `--out-dir` | Output folder | input folder |

### `autosmd_onepro_software.py`

| Argument | Description | Default |
|---|---|---|
| `--base-dir` | Project root (`pdb_files/`, `protein_pdb/`, `sMD_need/`) | workstation path |
| `--cgenff-dir`, `--charmm-dir`, `--charmm2gmx` | Third-party tool paths | workstation paths |
| `--global-vector-file`, `--pull-vec` | Pulling direction | `BASE_DIR/global_pull_vector.txt` |
| `--rate`, `--k`, `--nsteps` | Pull rate (nm/ps), spring constant (kJ mol⁻¹ nm⁻²), steps | 0.001, 600, 1 500 000 |
| `--replicas` | Replicas per ligand | 3 |
| `--temp`, `--salt` | Temperature (K), NaCl concentration (M) | 310, 0.15 |
| `--ca-far-cutoff-nm`, `--ca-far-fc` | Ligand-aware Cα restraint cutoff and force constant | 1.2, 1000 |
| `--smooth-window-ps` | Smoothing window for Fmax | 20 |
| `--contact-loss-threshold`, `--stable-window-ps` | Thresholds for contact loss | 5, 500 |
| `--eq-rmsd-threshold-nm`, `--eq-rmsd-action` | Pre-pull ligand-RMSD QC | 0.30, WARN |
| `--cgenff-penalty-threshold`, `--cgenff-penalty-action` | CGenFF penalty QC | 50, WARN |
| `--water-buf`, `--halfbox-margin`, `--lateral-margin` | Box safety margins (nm) | 1.8, 1.5, 1.0 |
| `--cap`, `--pdb2gmx-ter-selections` | Terminal treatment in pdb2gmx | NO |
| `--ntmpi`, `--ntomp`, `--no-gpu` | Parallelisation | 1, 8, GPU auto |
| `--resume-pull` | Continue from `pull.cpt` | off |

Run either script with `-h` for the full list.

---

## Output

### Stage 1

- `global_pull_vector.txt`: the selected unit vector, used as input for Stage 2
- per-complex and candidate score tables
- multi-path report and residues lining the bottleneck
- PDB copies and VMD visualisation scripts

### Stage 2

- complete GROMACS runs for each ligand and replica
- rupture force (signed and absolute, kJ mol⁻¹ nm⁻¹ and pN), work, times of contact and H-bond loss
- RMSD, contact, H-bond and ligand–pocket COM-distance time series
- publication-style figures
- replica consistency report for each ligand
- master summary table `autosmd_summary.csv`

---

## Output Structure

```
complexes/                                  # Stage 1
├── global_pull_vector.txt
├── pulling_direction_summary.txt
├── pulling_direction_report.csv
├── global_candidate_scores.csv
├── global_pull_mdp_snippet.mdp
├── multipath_report.txt
├── bottleneck_residues.txt
├── bottleneck_profiles.csv                 # --write-profiles
├── converted_pdb_for_vmd/
├── vmd_all_global_direction.tcl            # --vmd
└── vmd_single/                             # --vmd

BASE_DIR/                                   # Stage 2
├── autosmd_master_<timestamp>.log
└── pdb_files/
    ├── autosmd_summary.csv
    └── <ligand>_str_files/
        ├── replica_consistency_summary.txt
        ├── replica_consistency_summary.csv
        └── rep01/ rep02/ rep03/
            ├── pullf.xvg  pullx.xvg
            ├── pullf_rupture_force_summary.txt
            ├── contacts.xvg  contacts_pocket.xvg
            ├── ligand_protein_hbond.xvg  ligand_pocket_hbond.xvg
            ├── protein_rmsd.xvg  ligand_internal_rmsd.xvg  ligand_proteinfit_rmsd.xvg
            ├── ligand_pocket_COMdist.xvg
            ├── pull_force_work_disp.png  pull_rmsd.png  pull_hbond_contact.png
            ├── equilibration_ligand_rmsd_qc.txt
            ├── cgenff_penalty_report.txt
            └── pull_nojump_center.xtc  pull_center_trimmed.xtc
```

---

## Notes

- **Protocol dependence.** Rupture forces and work values can only be compared between systems simulated with the same pulling rate, spring constant, restraint scheme, pulling direction and analysis thresholds.
- **Work convention.** Work is integrated along the measured pull coordinate ξ. It differs from the Jarzynski external work ∫F dλ (λ = spring reference position) by the change in spring energy ½k(λ − ξ)² between the integration limits. A single SMD trajectory does not give a free energy.
- **Reference `.mdp` files.** `sMD_need/` documents the protocol. At run time the workflow regenerates the stage-specific `.mdp` files (and writes `md_pull_new.mdp` with system-specific PBC atoms). `md_pull.mdp` is an example instance from the PRMT5:MEP50 study.
- **Replicas** share the same minimised structure and differ only in their initial velocities.
- **Index groups** are assigned by residue name: every non-solvent, non-ion residue other than the ligand (`UNK`), including cofactors, belongs to the `Pro` group.
- **Default paths** in both scripts point to the authors' workstation. Always pass the paths explicitly on the command line.
- The ligand-aware Cα restraint scheme follows Truong et al. (2024). Some comments in the source code call this reference "Tham et al.".

---

## Citation

If you use SteerFlow in your research or publication, please cite it as follows:

İsaoğlu, M., & Durdağı, S. (2026). SteerFlow: Automated Steered Molecular Dynamics Workflow for Protein-Ligand Unbinding (Version 1.0) [Source Code]. https://github.com/DurdagiLab/SteerFlow

Please also cite the methods and software the workflow depends on:

- Truong, D. T., et al. (2024). Treatment of flexibility of protein backbone in simulations of protein–ligand interactions using steered molecular dynamics. *Sci. Rep.* 14, 10475.
- Park, S., & Schulten, K. (2004). Calculating potentials of mean force from steered molecular dynamics simulations. *J. Chem. Phys.* 120, 5946–5961.
- Abraham, M. J., et al. (2015). GROMACS: High performance molecular simulations through multi-level parallelism from laptops to supercomputers. *SoftwareX* 1–2, 19–25.
- Huang, J., et al. (2017). CHARMM36m: an improved force field for folded and intrinsically disordered proteins. *Nat. Methods* 14, 71–73.
- Vanommeslaeghe, K., et al. (2010). CHARMM General Force Field (CGenFF). *J. Comput. Chem.* 31, 671–690.

---

## License

This project is released under the [MIT License](LICENSE).
