#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
autosmd_onepro_software.py  (AutoSMD v2.4)
==========================================
SteerFlow - Module 2 of 2: Automated multi-replica constant-velocity steered
molecular dynamics (SMD) of protein-ligand complexes with GROMACS and
CHARMM36m/CGenFF

Overview
--------
This module automates the full SMD workflow for a series of ligands that bind
to the same protein. For every ligand it covers ligand parametrisation,
system assembly, solvation, ionisation, energy minimisation, staged
equilibration, constant-velocity pulling along a common direction and
post-processing of the pulling trajectories. All ligands share one protocol:
the same pulling vector, rate, spring constant, restraint scheme and analysis
thresholds. Their rupture forces and pulling work can therefore be compared
directly. The common pulling vector is normally produced by Module 1
(find_pulling_direction.py).

Workflow (per ligand; steps 1-7 run once, in rep01, and are shared by all
replicas)
-----------------------------------------------------------------------
 [1]   CGenFF parametrisation of the ligand (.mol2 -> .str). The residue name
       is normalised to UNK in the .str and .mol2 files, and explicit
       lone-pair records are removed.
 [2]   CHARMM -> GROMACS conversion (cgenff_charmm2gmx_py3_nx2.py ->
       unk.itp / unk.prm / unk_ini.pdb). Only exact duplicate type-9 dihedral
       records are removed, so distinct Fourier terms are kept.
 [2b]  CGenFF penalty QC. Every parameter line with a penalty score is
       collected, and scores above --cgenff-penalty-threshold (default 50)
       are reported (WARN) or abort the run (STOP).
 [3]   Protein topology with gmx pdb2gmx (-ignh, CHARMM36m, TIP3P). Terminal
       selections are chain-aware when --cap YES is used.
 [4]   Complex assembly (protein.gro + UNK.gro) and topology patching
       (#include "unk.prm" and "unk.itp").
 [5]   Direction-aware box construction and solvation (see "Simulation box").
 [6]   Neutralisation and 0.15 M NaCl (gmx genion), index groups
       (System, Pro, Lig, Protein_LIG, Water_and_ions) and ligand-aware
       C-alpha restraint files (posre_ca_far_*.itp).
 [7]   Steepest-descent energy minimisation (Fmax < 500 kJ mol^-1 nm^-1).
 [8]   Restrained NVT, 1 ns, -DPOSRES, velocities generated with a
       replica-specific seed.
 [9]   Restrained NPT, 2 ns, -DPOSRES, C-rescale barostat.
 [10]  Unrestrained NPT, 2 ns.
 [10b] Pre-pull QC: ligand RMSD after protein fitting over the unrestrained
       NPT run (threshold --eq-rmsd-threshold-nm, default 0.30 nm).
 [11]  Half-box safety check, PBC reference-atom selection and
       constant-velocity SMD, followed by the post-pull analysis.
Replicas start from the same minimised structure and differ only in their
initial velocities (NVT gen_seed from REPLICA_SEEDS: 1111, 2222, 3333, ...).
They are statistically correlated rather than fully independent samples.

Default simulation protocol
---------------------------
  Force field        CHARMM36m (protein), CGenFF (ligand), CHARMM TIP3P water
  Electrostatics     PME, rcoulomb = 1.2 nm, Fourier spacing 0.12 nm, order 4
  van der Waals      Cut-off 1.2 nm with force-switch from 1.0 nm; no
                     dispersion correction (CHARMM36-recommended settings)
  Constraints        LINCS on bonds to hydrogen, dt = 2 fs
  Thermostat         V-rescale, 310 K, groups Protein_LIG / Water_and_ions
                     (tau_t = 0.5 ps in equilibration, 1.0 ps in pulling)
  Barostat           C-rescale, isotropic, 1 bar, tau_p = 2.0 ps (NPT only)
  Salt               0.15 M NaCl plus neutralising counter-ions
  SMD                umbrella potential, direction-periodic geometry,
                     groups Pro (reference) and Lig (pulled),
                     v = 0.001 nm/ps (1 nm/ns, about 1 m/s),
                     k = 600 kJ mol^-1 nm^-2, 1.5 x 10^6 steps
                     (3 ns, 3.0 nm displacement of the spring),
                     NVT (no pressure coupling), pull output every 10 fs
  Replicas           3 per ligand

Restraint scheme
----------------
* NVT and restrained NPT: standard heavy-atom position restraints generated
  by pdb2gmx (define = -DPOSRES).
* Unrestrained NPT: no restraints.
* SMD: only C-alpha atoms farther than --ca-far-cutoff-nm (default 1.2 nm)
  from every ligand heavy atom are restrained (define = -DPOSRES_CA_FAR,
  default force constant 1000 kJ mol^-1 nm^-2). The selection is made on the
  ionised starting structure. This is "mode 3" of Truong et al. (2024). It
  prevents rotation and drift of the receptor under the pulling force while
  keeping the binding pocket flexible.
  (Source comments and log messages call this reference "Tham et al."; the
  correct first author is Truong.)

Simulation box
--------------
The box is enlarged and the solute shifted along the pulling direction so
that the ligand stays well inside the primary cell during the whole pull.
Let v be the unit pulling vector, d = rate * nsteps * dt the pull distance,
r_L the ligand radius (largest heavy-atom distance from its centroid plus
0.2 nm), w = --water-buf + --box-extra-margin, s = --spring-lag-margin,
l = --lateral-margin and h = --halfbox-margin. For each Cartesian axis i:

  m_np   = w + r_L + l
  m_p,i  = w + |v_i| d + s + r_L + l + h
  L_i    = max(ext_i + m_np + m_p,i,  2(|v_i| d + s + r_L + l + h),  L_min)
           if |v_i| > 0, rounded up to 0.5 nm.

Here ext_i is the solute extent along axis i and L_min = --min-box. Before
pulling, the half-box criterion |v_i| d + s + r_L + l + h < L_i / 2 is
checked on the equilibrated box. GROMACS direction-periodic geometry
formally allows distances beyond L/2, so this criterion is deliberately
conservative: it keeps the ligand away from periodic images of the receptor.

Post-pull analysis
------------------
The trajectory is first made whole and continuous (gmx trjconv -pbc nojump,
then -pbc mol -center -ur compact on the Pro group). All structural metrics
are computed on this PBC-corrected trajectory, which avoids artificial jumps
in the minimum distance and phantom contacts.

* Contacts and minimum distance: gmx mindist between Pro and Lig. Primary
  metrics use the binding pocket, defined as the Pro residues within
  --pocket-cutoff-nm (0.6 nm) of the ligand at the end of the unrestrained
  NPT run. If the pocket analysis fails, whole-protein contacts are used.
* Hydrogen bonds: legacy gmx hbond interface (hbond-legacy in GROMACS 2024+)
  with r <= 0.35 nm and a hydrogen-donor-acceptor angle <= 30 deg, computed
  for the pocket and for the whole protein.
* Contact-loss time t_c: the earliest time after which the contact count stays
  <= --contact-loss-threshold (5) for an uninterrupted --stable-window-ps
  (500 ps). The H-bond-loss time is defined the same way with a threshold of
  0. Both scans include the final window.
* Rupture force F_max: the pulling force is smoothed with a centred moving
  average (--smooth-window-ps, 20 ps) applied to the SIGNED force. The first
  50 ps are skipped to exclude the spring-loading transient. |F_max| and the
  signed maximum along the pull direction are both reported, in
  kJ mol^-1 nm^-1 and pN (1 kJ mol^-1 nm^-1 = 1.66054 pN). The PRIMARY value
  is restricted to [50 ps, t_c + --loss-extra-ps (200 ps)]. The whole-
  trajectory value is reported as a diagnostic.
* Pulling work: signed trapezoidal integral over the raw pullf/pullx data,
      W = sum_k 0.5 (F_k + F_k+1)(xi_k+1 - xi_k),
  where xi is the measured pull coordinate (pullx column --pullx-column).
  This differs from the Jarzynski external work W_ext = integral F d(lambda),
  where lambda is the spring reference position, by the change in spring
  energy 0.5 k [(lambda - xi)^2] between the integration limits. The two
  agree when the spring extension is the same at both limits. The difference
  can be noticeable when the integral is truncated at t_c + 200 ps while a
  large force persists.
* RMSD: protein (Pro group, fitted on Pro), ligand internal (fitted on Lig)
  and ligand after protein fitting (fitted on Pro).
* Ligand-pocket centre-of-mass distance (gmx distance).
* Diagnostics: force plateau over the last 20 % of the run, NVT temperature
  stability, NPT density drift, and a trimmed trajectory for visualisation.
* Replica consistency per ligand: mean, population standard deviation and
  coefficient of variation of the primary rupture force, plus z-score
  outliers (|z| >= 2.5). With population statistics the largest attainable
  |z| for n replicas is (n - 1)/sqrt(n), so outliers can only be flagged
  when n >= 8.
* Figures (if matplotlib is available): force/work/displacement, RMSD, and
  H-bond/contact counts versus displacement.

Expected directory layout (BASE_DIR, set with --base-dir)
--------------------------------------------------------
  BASE_DIR/
    pdb_files/      ligand_name.mol2 for each ligand (pre-posed in the site)
    protein_pdb/    ligand_name_protein.pdb, or a single receptor .pdb
    sMD_need/       reference .mdp files; copied into every rep01 folder
    global_pull_vector.txt   pulling vector (created from --pull-vec if absent)
Ligand coordinates in the .mol2 file must already be in the receptor frame
(e.g. a docked pose). They are used as-is for complex assembly.

Note on sMD_need: the contents are copied into the work folder, but the .mdp
files used for each stage are regenerated at run time by the write_*_mdp
functions of this module (md_pull_new.mdp for the pull). The files in
sMD_need are reference copies of the protocol.

Outputs
-------
  pdb_files/ligand_str_files/repNN/    Complete per-replica GROMACS run
    pullf.xvg, pullx.xvg               Raw pull force and coordinate
    pullf_rupture_force_summary.txt    Primary/secondary F_max, work, loss times
    contacts*.xvg, *hbond*.xvg, *rmsd*.xvg, ligand_pocket_COMdist.xvg
    pull_force_work_disp.png, pull_rmsd.png, pull_hbond_contact.png
    equilibration_ligand_rmsd_qc.txt, cgenff_penalty_report.txt
  pdb_files/ligand_str_files/replica_consistency_summary.{txt,csv}
  pdb_files/autosmd_summary.csv        Master table (one row per replica)
  BASE_DIR/autosmd_master_TIMESTAMP.log

Usage
-----
  python3 autosmd_onepro_software.py --base-dir /path/to/project --cgenff-dir /path/to/cgenff --charmm-dir /path/to/charmm36.ff --charmm2gmx /path/to/cgenff_charmm2gmx_py3_nx2.py --global-vector-file /path/to/global_pull_vector.txt --replicas 3
Use --resume-pull to continue an interrupted pull from pull.cpt. Without it,
existing pull outputs are backed up and the pull is restarted from scratch.

Notes and limitations
---------------------
* Rupture forces and work values are protocol-dependent. They are comparable
  only between systems run with identical rate, spring constant, restraint
  scheme, pulling direction and analysis thresholds. Single-trajectory SMD
  work is not a free energy. Jarzynski-type estimates need many replicas and
  slow pulling.
* Index groups are assigned by residue name. Every residue that is neither
  UNK nor a recognised solvent/ion is placed in the Pro group, including
  cofactors (e.g. SAM/SAH analogues) and all protein chains.
* Box sizes scale with the pull distance and can become large for long pulls.
* Paths in the PATH CONFIGURATION block are workstation-specific defaults.
  Override them with --base-dir, --cgenff-dir, --charmm-dir and --charmm2gmx.

Requirements
------------
* Python >= 3.8 with numpy; matplotlib is optional (figures).
* GROMACS >= 2021 (C-rescale barostat; the gmx hbond interfaces of 2023 and
  2024+ are both handled). gmx must be in PATH, or set --gmx. GPU non-bonded offload is
  used automatically when available.
* CGenFF program (SilcsBio; separate licence required).
* CHARMM36m/CGenFF force-field port for GROMACS (MacKerell laboratory).
* cgenff_charmm2gmx_py3_nx2.py converter (MacKerell laboratory; requires
  networkx).

Revision notes (v2.4)
---------------------
Corrected pull-vector literal; signed work and signed-force smoothing;
return-code-based detection of the H-bond analyser; endpoint-inclusive loss
detection; explicit FAILED_POST_PULL_ANALYSIS status; token-aware residue
renaming and conservative lone-pair removal; centralised solvent/ion/metal
residue policy for index groups, PBC atoms and restraints; chain-aware
pdb2gmx terminal input; exact-duplicate-only dihedral cleanup; separate
COM-removal groups during pulling; MOL2 atom/substructure renaming; early
validation of external tools; name-based GROMACS group selection; opt-in
checkpoint continuation (--resume-pull); improved hydrogen detection for
ligand PBC atoms; consistent "Protein RMSD" labelling.

References
----------
Truong DT, Ho K, Pham DQH, Chwastyk M, Nguyen-Minh T, Nguyen MT. Treatment of
  flexibility of protein backbone in simulations of protein-ligand
  interactions using steered molecular dynamics. Sci Rep 14, 10475 (2024).
Park S, Schulten K. Calculating potentials of mean force from steered
  molecular dynamics simulations. J Chem Phys 120, 5946-5961 (2004).
Jarzynski C. Nonequilibrium equality for free energy differences.
  Phys Rev Lett 78, 2690-2693 (1997).
Abraham MJ, et al. GROMACS: High performance molecular simulations through
  multi-level parallelism from laptops to supercomputers. SoftwareX 1-2,
  19-25 (2015).
Huang J, et al. CHARMM36m: an improved force field for folded and
  intrinsically disordered proteins. Nat Methods 14, 71-73 (2017).
Vanommeslaeghe K, et al. CHARMM General Force Field (CGenFF). J Comput Chem
  31, 671-690 (2010).
Bussi G, Donadio D, Parrinello M. Canonical sampling through velocity
  rescaling. J Chem Phys 126, 014101 (2007).
Bernetti M, Bussi G. Pressure control using stochastic cell rescaling.
  J Chem Phys 153, 114107 (2020).

Authors: Mine Isaoglu, Serdar Durdagi (Durdagi Lab).
Part of SteerFlow (https://github.com/DurdagiLab/SteerFlow) - Durdagi Lab.
License: MIT (see LICENSE).
"""

import os, re, csv, glob, math, logging, shlex, shutil, argparse, subprocess, sys
from datetime import datetime
import numpy as np

# Plotting is optional: the analysis pipeline does not depend on it, but when
# matplotlib is importable we generate publication-style summary figures
# (Tham et al. 2024-style: Force/Work/Displacement, RMSD, H-bond/contact vs
# displacement) at the end of post_pull_analysis.
try:
    import matplotlib
    matplotlib.use('Agg')           # headless-safe; no display required
    import matplotlib.pyplot as plt
    _HAVE_MPL = True
except Exception:
    _HAVE_MPL = False

# =============================================================================
# PATH CONFIGURATION  (edit these paths for the local workstation)
# =============================================================================
BASE_DIR    = '/media/mine/Elements/PRMT5_SteeredMD/Bolge_v_bilinen_allosterik_98/bolge_v_multi-replica'
autosMD     = os.path.join(BASE_DIR, 'pdb_files')
protein_pdb = os.path.join(BASE_DIR, 'protein_pdb')
sMD_need    = os.path.join(BASE_DIR, 'sMD_need')

cGenFF     = '/media/mine/8TB/Programlar/AutoSMD/yeni_lisans_berna/silcsbio.2026.1-alpha/cgenff/'
charmm     = '/media/mine/8TB/Programlar/AutoSMD/yeni_lisans_berna/charmm36-feb2026_cgenff-5.0.ff/'
charmm2gmx = '/media/mine/8TB/Programlar/AutoSMD/yeni_lisans_berna/cgenff_charmm2gmx_py3_nx2.py'

# =============================================================================
# FIXED PROTOCOL PARAMETERS
# =============================================================================
DT_PS            = 0.002
LIG_RESNAME      = 'UNK'
KJMOLNM_TO_PN    = 1.66054

DEFAULT_TEMP     = 310.0
DEFAULT_RATE     = 0.001          # nm ps^-1 = 1.0 nm/ns = 1 m/s
DEFAULT_NSTEPS_PULL = 1_500_000   # 1.5M steps * 0.002 ps = 3 ns; dx = 3.0 nm at 1 m/s
DEFAULT_K        = 600.0          # kJ mol^-1 nm^-2
DEFAULT_SALT     = 0.15

# Conservative box and PBC safety margins
DEFAULT_WATER_BUF        = 1.8
DEFAULT_MIN_BOX          = 8.5
DEFAULT_HALFBOX_MARGIN   = 1.5
DEFAULT_BOX_EXTRA_MARGIN = 0.5   # nm per side; modest extra padding for large complexes

# Safety margins for ligand spring lag and lateral displacement
DEFAULT_SPRING_LAG_MARGIN = 0.8   # nm, lag allowance associated with F/k
DEFAULT_LATERAL_MARGIN    = 1.0   # nm, allowance for motion perpendicular to the pulling direction

# Additional transition window included after contact loss for rupture/work analysis
DEFAULT_LOSS_EXTRA_PS = 200.0

# Quality-control defaults
DEFAULT_CGENFF_PENALTY_THRESHOLD = 50.0
DEFAULT_EQ_RMSD_THRESHOLD_NM     = 0.30
DEFAULT_HBOND_DISTANCE_NM        = 0.35
DEFAULT_HBOND_ANGLE_DEG          = 30.0
DEFAULT_POCKET_CUTOFF_NM         = 0.60

# CRITICAL FIX #1: missing commas in list literal.
# Previous (buggy) value: [0.40952753 -0.17960050 -0.89444444]
# This was parsed as a single-element list [-0.66451741] because the minus
# signs were interpreted as arithmetic operators.
DEFAULT_PULL_VEC = [0.40952753, -0.17960050, -0.89444444]

REPLICA_SEEDS = [1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 9999, 1234]

# Residue-name policy used consistently by index generation, C-alpha reference
# selection, and ligand-aware C-alpha restraint construction. The list focuses
# on solvent molecules, standard monatomic ions, and common divalent/transition
# metal ions that should not be classified as protein atoms.
SOLVENT_ION_RESNAMES = {
    'SOL', 'WAT', 'HOH', 'TIP3', 'TIP4', 'TIP4P', 'SPC', 'SPCE',
    'SOD', 'NA', 'NA+', 'CLA', 'CL', 'CL-', 'POT', 'K', 'K+',
    'MG', 'MG2', 'MG2+', 'CA', 'CA2', 'CA2+', 'ZN', 'ZN2', 'ZN2+',
    'MN', 'MN2', 'MN2+', 'FE', 'FE2', 'FE2+', 'FE3', 'FE3+',
    'CU', 'CU1', 'CU+', 'CU2', 'CU2+', 'CO', 'CO2', 'CO2+',
    'NI', 'NI2', 'NI2+', 'CD', 'CD2', 'CD2+', 'HG', 'HG2', 'HG2+',
    'CS', 'CS+', 'RB', 'RB+', 'LI', 'LI+', 'F', 'F-', 'BR', 'BR-',
    'IOD', 'I', 'I-'
}
NON_PROTEIN_RESNAMES = set(SOLVENT_ION_RESNAMES) | {LIG_RESNAME}


def _norm_resname(resname):
    return str(resname).strip().upper()


def is_solvent_or_ion_resname(resname):
    return _norm_resname(resname) in SOLVENT_ION_RESNAMES


def is_nonprotein_resname(resname):
    return _norm_resname(resname) in NON_PROTEIN_RESNAMES

# Contact and hydrogen-bond thresholds used for analysis
CONTACT_LOSS_THRESHOLD = 5    # below this value, the interaction is considered lost
HBOND_LOSS_THRESHOLD   = 0    # first sustained zero-count event
STABLE_WINDOW_PS       = 500  # sustained duration below the threshold required for loss assignment

# Plateau-detection thresholds
NVT_TEMP_STD_MAX   = 2.0
NPT_DENS_DRIFT_MAX = 0.5
PLATEAU_LAST_PCT   = 20.0
PLATEAU_MEAN_MAX   = 50.0
PLATEAU_STD_MAX    = 80.0

# Skip the first N ps of the pulling trajectory when searching for Fmax to
# avoid the initial transient before the spring is fully loaded.
FMAX_INITIAL_SKIP_PS = 50.0


def get_replica_seed(rep_idx):
    if rep_idx < len(REPLICA_SEEDS):
        return REPLICA_SEEDS[rep_idx]
    return (rep_idx * 7919 + 31337) % 2147483647


def local_forcefield_dir_name(args):
    """Return the local .ff directory name used inside each replica folder."""
    ff_name = os.path.basename(str(args.ff_name).rstrip(os.sep))
    return ff_name if ff_name.endswith('.ff') else ff_name + '.ff'


# =============================================================================
# LOGGER
# =============================================================================
def get_logger(log_file=None, keep_master=True):
    logger = logging.getLogger('autosmd')
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    fmt = logging.Formatter('%(asctime)s  %(levelname)s  %(message)s', datefmt='%H:%M:%S')
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    if log_file:
        abs_log = os.path.abspath(log_file)
        for h in list(logger.handlers):
            if not isinstance(h, logging.FileHandler): continue
            is_master = 'autosmd_master_' in os.path.basename(h.baseFilename)
            if keep_master and is_master: continue
            if h.baseFilename == abs_log: continue
            logger.removeHandler(h); h.close()
        if not any(isinstance(h, logging.FileHandler) and h.baseFilename == abs_log
                   for h in logger.handlers):
            log_dir = os.path.dirname(abs_log)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            fh = logging.FileHandler(abs_log, mode='a', encoding='utf-8')
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger


log = get_logger()


def apply_path_config(args):
    """Apply CLI-configurable filesystem paths while preserving old defaults."""
    global BASE_DIR, autosMD, protein_pdb, sMD_need, cGenFF, charmm, charmm2gmx
    BASE_DIR = os.path.abspath(os.path.expanduser(args.base_dir))
    autosMD = os.path.abspath(os.path.expanduser(args.pdb_dir)) if args.pdb_dir else os.path.join(BASE_DIR, 'pdb_files')
    protein_pdb = os.path.abspath(os.path.expanduser(args.protein_dir)) if args.protein_dir else os.path.join(BASE_DIR, 'protein_pdb')
    sMD_need = os.path.abspath(os.path.expanduser(args.need_dir)) if args.need_dir else os.path.join(BASE_DIR, 'sMD_need')
    cGenFF = os.path.abspath(os.path.expanduser(args.cgenff_dir))
    charmm = os.path.abspath(os.path.expanduser(args.charmm_dir))
    charmm2gmx = os.path.abspath(os.path.expanduser(args.charmm2gmx))

    # Keep the local force-field directory name consistent with the force field
    # requested from pdb2gmx. If --ff-name is omitted, derive it from --charmm-dir.
    if not getattr(args, 'ff_name', None):
        args.ff_name = os.path.basename(charmm.rstrip(os.sep))
    args.ff_name = os.path.basename(str(args.ff_name).rstrip(os.sep))
    if args.ff_name.endswith('.ff'):
        args.ff_name = args.ff_name[:-3]

    if args.global_vector_file is None:
        args.global_vector_file = os.path.join(BASE_DIR, 'global_pull_vector.txt')
    else:
        args.global_vector_file = os.path.abspath(os.path.expanduser(args.global_vector_file))

    # Create only workflow directories. External software/force-field paths are validated later by copy/run steps.
    os.makedirs(BASE_DIR, exist_ok=True)
    os.makedirs(autosMD, exist_ok=True)
    os.makedirs(protein_pdb, exist_ok=True)
    os.makedirs(sMD_need, exist_ok=True)


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def run(cmd, stdin_input=None, label=''):
    """Run a command safely.

    `cmd` may be either a sequence of already-tokenized arguments or a legacy
    shell-style string. Prefer the sequence form for paths/names that can
    contain spaces or shell metacharacters. Legacy strings are still supported
    for backward compatibility and are parsed with shlex.split().
    """
    if isinstance(cmd, (list, tuple)):
        cmd_args = [str(x) for x in cmd]
        cmd_display = ' '.join(shlex.quote(x) for x in cmd_args)
    else:
        cmd_display = str(cmd)
        cmd_args = shlex.split(cmd_display)
    log.info('[RUN] %s', label if label else cmd_display[:100])
    try:
        proc = subprocess.Popen(cmd_args,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        stdout, stderr = proc.communicate(input=stdin_input)
    except FileNotFoundError as exc:
        log.error('[ERROR] Command not found for %s: %s', label or cmd_display, exc)
        return False
    except OSError as exc:
        log.error('[ERROR] Could not start command for %s: %s', label or cmd_display, exc)
        return False
    if stdout: log.debug(stdout.decode(errors='replace')[:600])
    if stderr: log.debug(stderr.decode(errors='replace')[:600])
    if proc.returncode != 0:
        log.error('[ERROR] %s\n%s', label, stderr.decode(errors='replace')[-500:])
        return False
    return True


def norm_vec(vec):
    vals = [float(x) for x in vec]
    if len(vals) != 3 or not all(math.isfinite(x) for x in vals):
        raise ValueError('The pull vector must contain three finite values.')
    n = math.sqrt(sum(x*x for x in vals))
    if n == 0:
        raise ValueError('The pull vector cannot be zero.')
    return [x/n for x in vals]


def copytree_clean(src, dst):
    if os.path.exists(dst): shutil.rmtree(dst)
    shutil.copytree(src, dst)


def copy_need_files(dst):
    if not os.path.isdir(sMD_need):
        log.warning('[WARNING] sMD_need was not found: %s', sMD_need); return
    for item in os.listdir(sMD_need):
        src = os.path.join(sMD_need, item); dp = os.path.join(dst, item)
        if os.path.isdir(src):
            if os.path.exists(dp): shutil.rmtree(dp)
            shutil.copytree(src, dp)
        else:
            shutil.copy2(src, dp)


def load_or_create_global_vec(path, fallback_vec, cli_vec_was_provided=False, overwrite=False):
    """Load the persistent pull vector or write the CLI/default vector.

    If the user explicitly supplies --pull-vec, the old global vector file is
    overwritten by default. This prevents accidentally reusing a stale vector
    from an earlier ligand set. Use --reuse-global-vector to keep the old file.
    """
    if os.path.exists(path) and not overwrite:
        with open(path) as f: parts = f.readline().split()
        if len(parts) >= 3:
            vec = norm_vec([float(p) for p in parts[:3]])
            if cli_vec_was_provided:
                log.warning('[GLOBAL VECTOR] --pull-vec was provided, but the existing vector file is being reused because --reuse-global-vector was set: %s', path)
            log.info('[GLOBAL VECTOR] Loaded from file: %.6f %.6f %.6f', *vec); return vec
    vec = norm_vec(fallback_vec)
    action = 'Overwrote' if os.path.exists(path) else 'Created new'
    with open(path, 'w') as f: f.write('{:.8f} {:.8f} {:.8f}\n'.format(*vec))
    log.info('[GLOBAL VECTOR] %s vector file: %.6f %.6f %.6f', action, *vec); return vec


def find_protein_for_ligand(ligand_name):
    specific = os.path.join(protein_pdb, '{}_protein.pdb'.format(ligand_name))
    if os.path.exists(specific): return specific
    pdbs = sorted(glob.glob(os.path.join(protein_pdb, '*.pdb')))
    if len(pdbs) == 1:
        return pdbs[0]
    if len(pdbs) > 1:
        log.warning('[PROTEIN] No "%s_protein.pdb" found and %s contains %d PDB files; '
                    'expected either one PDB or a {ligand}_protein.pdb naming convention. '
                    'Files seen: %s',
                    ligand_name, protein_pdb, len(pdbs),
                    ', '.join(os.path.basename(p) for p in pdbs[:5]))
    else:
        log.warning('[PROTEIN] No PDB file found in %s for ligand %s.', protein_pdb, ligand_name)
    return None


def detect_gpu_flags(gmx):
    try:
        r = subprocess.run(shlex.split('{} --version'.format(gmx)),
                           capture_output=True, text=True, timeout=15)
        out = r.stdout + r.stderr
        # More robust: look for explicit GPU support line, not just any GPU keyword.
        if re.search(r'GPU support:\s*(CUDA|OpenCL|HIP|SYCL)', out, re.IGNORECASE):
            log.info('[GPU] GPU support detected; using -nb gpu'); return '-nb gpu'
    except Exception: pass
    log.info('[GPU] GPU support was not detected; using CPU execution.'); return ''


def resolve_cgenff_executable(path):
    """Return the CGenFF executable path.

    Backward compatible with the old --cgenff-dir behavior: a directory means
    "<directory>/cgenff". Passing the executable itself is also accepted, which
    makes the script easier to reuse on workstations with different layouts.
    """
    p = os.path.abspath(os.path.expanduser(str(path)))
    return os.path.join(p, 'cgenff') if os.path.isdir(p) else p


def get_gromacs_version(gmx):
    """Return (version_string, full_output) from `gmx --version`, or (None, text)."""
    try:
        r = subprocess.run(shlex.split('{} --version'.format(gmx)),
                           capture_output=True, text=True, timeout=15)
    except Exception as exc:
        return None, str(exc)
    out = (r.stdout or '') + (r.stderr or '')
    if r.returncode != 0:
        return None, out
    m = re.search(r'GROMACS version:\s*([^\s]+)', out)
    if not m:
        m = re.search(r'GROMACS\s+version\s*[:=]?\s*([^\s]+)', out, re.IGNORECASE)
    return (m.group(1) if m else 'unknown'), out


def _is_executable_file(path):
    return os.path.isfile(path) and os.access(path, os.X_OK)


def validate_runtime_environment(args):
    """Fail early for missing external tools and key force-field inputs."""
    errors = []
    warnings = []

    gmx_version, gmx_output = get_gromacs_version(args.gmx)
    if not gmx_version:
        errors.append('GROMACS command is not runnable: {} ({})'.format(args.gmx, gmx_output.strip()[:300]))
    else:
        log.info('[CHECK] GROMACS executable: %s | version: %s', args.gmx, gmx_version)

    cgenff_exe = resolve_cgenff_executable(cGenFF)
    if not os.path.exists(cgenff_exe):
        errors.append('CGenFF executable was not found: {}'.format(cgenff_exe))
    elif not _is_executable_file(cgenff_exe):
        errors.append('CGenFF exists but is not marked executable: {}'.format(cgenff_exe))
    else:
        log.info('[CHECK] CGenFF executable: %s', cgenff_exe)

    if not os.path.isdir(charmm):
        errors.append('CHARMM force-field directory was not found: {}'.format(charmm))
    else:
        ff_itp = os.path.join(charmm, 'forcefield.itp')
        if not os.path.exists(ff_itp):
            errors.append('CHARMM force-field directory exists, but forcefield.itp was not found: {}'.format(ff_itp))
        log.info('[CHECK] CHARMM force-field directory: %s', charmm)

    if not os.path.isfile(charmm2gmx):
        errors.append('charmm2gmx converter was not found: {}'.format(charmm2gmx))
    else:
        log.info('[CHECK] charmm2gmx converter: %s', charmm2gmx)

    for w in warnings:
        log.warning('[CHECK] %s', w)
    if errors:
        for e in errors:
            log.error('[CHECK] %s', e)
        raise SystemExit('[ERROR] Runtime environment validation failed. See the log for details.')
    return True


# CRITICAL FIX #4 (v2.2): robust detection of the legacy H-bond analyzer.
# GROMACS 2024+ exposes the old interface as `hbond-legacy`, whereas older
# releases provide it as `hbond`. Detection is intentionally based on the
# process return code, not on text fragments in stdout/stderr, because failed
# probes may still mention the word "hbond" in diagnostic messages.
_HBOND_COMMAND_CACHE = {}
def get_hbond_command(gmx):
    """Return the compatible legacy-style GROMACS H-bond analyzer command.

    This script intentionally uses the legacy two-group interface and options
    (-num, -r, -a). GROMACS 2023.x provides that interface as `gmx hbond`, while
    GROMACS 2024+ provides the new implementation as `gmx hbond` and keeps the
    old interface as `gmx hbond-legacy`. We therefore probe hbond-legacy first,
    then hbond, and accept a candidate only if its help text contains the legacy
    options we actually use.
    """
    cache_key = str(gmx)
    if cache_key in _HBOND_COMMAND_CACHE:
        return _HBOND_COMMAND_CACHE[cache_key]

    probes = [
        ('hbond-legacy', 'GROMACS 2024+ legacy H-bond interface'),
        ('hbond',        'classic GROMACS <=2023 H-bond interface'),
    ]
    required_options = ('-num', '-r', '-a')
    for subcmd, description in probes:
        try:
            r = subprocess.run(shlex.split('{} {} -h'.format(gmx, subcmd)),
                               capture_output=True, text=True, timeout=10)
        except Exception as exc:
            log.debug('[HBOND] Probe failed for `%s %s -h`: %s', gmx, subcmd, exc)
            continue
        out = (r.stdout or '') + (r.stderr or '')
        has_legacy_options = all(opt in out for opt in required_options)
        if r.returncode == 0 and has_legacy_options:
            cmd = '{} {}'.format(gmx, subcmd)
            _HBOND_COMMAND_CACHE[cache_key] = cmd
            log.info('[HBOND] Detected %s; using `%s`.', description, cmd)
            return cmd
        if r.returncode == 0 and not has_legacy_options:
            log.debug('[HBOND] `%s %s` exists but does not expose legacy options %s; skipping.',
                      gmx, subcmd, ', '.join(required_options))

    _HBOND_COMMAND_CACHE[cache_key] = None
    log.warning('[HBOND] No compatible legacy-style GROMACS H-bond analyzer was detected. '
                'H-bond metrics will be reported as unavailable, while other '
                'post-pull analyses will continue.')
    return None


# =============================================================================
# XVG READ / WRITE / SMOOTHING
# =============================================================================
def read_xvg_xy(path, y_col=1):
    times, values = [], []
    if not os.path.exists(path): return times, values
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#') or s.startswith('@'): continue
            parts = s.split()
            if len(parts) <= y_col: continue
            try:
                times.append(float(parts[0]))
                values.append(float(parts[y_col]))
            except ValueError: continue
    return times, values


def moving_average(values, window_points):
    if window_points <= 1: return list(values)
    n, half = len(values), window_points // 2
    csum = [0.0]
    for v in values: csum.append(csum[-1] + v)
    out = []
    for i in range(n):
        start = max(0, i - half); end = min(n, i + half + 1)
        out.append((csum[end] - csum[start]) / (end - start))
    return out


def read_xvg_table(path):
    """Read a numeric .xvg table as a numpy array, skipping comments/metadata."""
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, errors='replace') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#') or s.startswith('@'):
                continue
            try:
                rows.append([float(x) for x in s.split()])
            except ValueError:
                continue
    if not rows:
        return None
    return np.array(rows, dtype=float)


def validate_xvg_column(path, y_col, label):
    """Return True when a requested XVG column exists and has numeric data."""
    data = read_xvg_table(path)
    if data is None:
        log.warning('[XVG] %s file is missing or empty: %s', label, path)
        return False
    if data.ndim != 2 or data.shape[1] <= y_col:
        log.error('[XVG] %s requires column %d, but %s has %d column(s).',
                  label, y_col, path, 0 if data.ndim != 2 else data.shape[1])
        return False
    return True


def validate_pullx_coordinate_column(path, pos_col=1):
    """Validate the pullx coordinate column used for displacement/work plots.

    GROMACS pullx files can contain extra columns when pull-print-ref-value or
    pull-print-components is enabled. This function does not guess silently; it
    confirms the requested column exists and warns if its displacement is nearly
    flat or strongly non-monotonic, both of which usually indicate a wrong
    column choice.
    """
    data = read_xvg_table(path)
    if data is None:
        log.warning('[PULLX] %s is missing or empty.', path)
        return None
    if data.ndim != 2 or data.shape[1] <= pos_col:
        log.error('[PULLX] Requested pull coordinate column %d, but %s has %d column(s).',
                  pos_col, path, 0 if data.ndim != 2 else data.shape[1])
        return None
    if data.shape[1] > 2:
        log.info('[PULLX] %s has %d numeric columns; using column %d as the pull coordinate.',
                 path, data.shape[1], pos_col)
    values = data[:, pos_col]
    if len(values) > 2:
        diffs = np.diff(values)
        span = float(np.nanmax(values) - np.nanmin(values))
        if span < 1e-6:
            log.warning('[PULLX] Column %d in %s is nearly flat; verify --pullx-column / pos_col.',
                        pos_col, path)
        same_direction_fraction = max(np.mean(diffs >= -1e-8), np.mean(diffs <= 1e-8))
        if same_direction_fraction < 0.80:
            log.warning('[PULLX] Column %d in %s is strongly non-monotonic; verify that this is the pull coordinate.',
                        pos_col, path)
    return pos_col


def write_simple_xvg(path, title, ylabel, times, values):
    with open(path, 'w') as f:
        f.write('@    title "{}"\n'.format(title))
        f.write('@    xaxis  label "Time (ps)"\n')
        f.write('@    yaxis  label "{}"\n'.format(ylabel))
        f.write('@TYPE xy\n')
        for t, y in zip(times, values):
            f.write('{:12.5f} {:15.8f}\n'.format(t, y))


# =============================================================================
# CONVERGENCE CHECKS
# =============================================================================
def check_nvt_convergence(xvg='nvt_temperature.xvg'):
    times, T = read_xvg_xy(xvg, y_col=1)
    if len(T) < 10: log.warning('[NVT-CHECK] Insufficient data.'); return
    half = len(T) // 2; last_T = T[half:]
    mean_T = sum(last_T)/len(last_T)
    std_T  = (sum((x-mean_T)**2 for x in last_T)/len(last_T))**0.5
    log.info('[NVT-CHECK] Final 50%%: T = %.2f +/- %.2f K', mean_T, std_T)
    if std_T > NVT_TEMP_STD_MAX:
        log.warning('[NVT-CHECK] High temperature standard deviation: %.2f K', std_T)
    else:
        log.info('[NVT-CHECK] Convergence is acceptable.')


def check_npt_convergence(xvg='npt_density.xvg'):
    times, D = read_xvg_xy(xvg, y_col=1)
    if len(D) < 10: log.warning('[NPT-CHECK] Insufficient data.'); return
    n = len(times); t_mean = sum(times)/n; d_mean = sum(D)/n
    num = sum((times[i]-t_mean)*(D[i]-d_mean) for i in range(n))
    den = sum((times[i]-t_mean)**2 for i in range(n))
    drift = abs(num/den if den else 0.0) * 1000.0
    q3 = 3*n//4; last25 = D[q3:]
    mean_D = sum(last25)/len(last25)
    std_D  = (sum((x-mean_D)**2 for x in last25)/len(last25))**0.5
    log.info('[NPT-CHECK] Density over the final 25%%: %.2f +/- %.2f kg/m^3, drift: %.3f kg/m^3/ns',
             mean_D, std_D, drift)
    if drift > NPT_DENS_DRIFT_MAX:
        log.warning('[NPT-CHECK] High density drift: %.3f', drift)
    else:
        log.info('[NPT-CHECK] Density is stable.')


# =============================================================================
# ANALYSIS METRIC CALCULATION
# =============================================================================
def compute_contact_loss_time(contacts_xvg, threshold=CONTACT_LOSS_THRESHOLD,
                               stable_window_ps=STABLE_WINDOW_PS):
    """
    Return the earliest sustained contact-loss time in ps.

    A loss event is assigned only when the contact count remains at or below
    `threshold` for a full `stable_window_ps` interval. The scan is
    endpoint-inclusive (`len(times) - window + 1`) so that a valid sustained
    event beginning in the final analyzable window is not missed.
    """
    times, contacts = read_xvg_xy(contacts_xvg, y_col=1)
    if len(times) < 5: return None
    dts = sorted(times[i+1]-times[i] for i in range(len(times)-1))
    dt  = dts[len(dts)//2]
    wp  = max(1, int(round(stable_window_ps / dt)))
    for i in range(len(times) - wp + 1):
        if max(contacts[i:i+wp]) <= threshold:
            return times[i]
    return None


def compute_hbond_loss_time(hbond_xvg, threshold=HBOND_LOSS_THRESHOLD,
                            stable_window_ps=STABLE_WINDOW_PS):
    """
    Return the earliest sustained hydrogen-bond-loss time in ps.

    A loss event is assigned only when the H-bond count remains at or below
    `threshold` for the complete stability window. The final valid window is
    explicitly included to avoid censoring dissociation events near the end of
    the pulling trajectory.
    """
    times, hb = read_xvg_xy(hbond_xvg, y_col=1)
    if len(times) < 5: return None
    dts = sorted(times[i+1]-times[i] for i in range(len(times)-1))
    dt  = dts[len(dts)//2]
    wp  = max(1, int(round(stable_window_ps / dt)))
    for i in range(len(times) - wp + 1):
        if max(hb[i:i+wp]) <= threshold:
            return times[i]
    return None


# CRITICAL FIX #2: SMD work must be the SIGNED line integral of force along the
# pulling coordinate. Using |F| * |dx| systematically over-estimates work by
# converting every thermal fluctuation into a positive contribution.
#
# Correct convention (Park & Schulten, J Chem Phys 120, 5946 (2004); Jarzynski,
# PRL 78, 2690 (1997)):
#
#     W = integral( F dot dx ) = integral( F(t) * v dt )    (constant velocity)
#
# In GROMACS `direction-periodic` geometry, the reported pull force is the
# signed projection of the constraint force onto the pull vector, and the pull
# coordinate xi monotonically increases with the moving reference. So:
#
#     W = sum_i  F_mid_i * (xi_{i+1} - xi_i)
#
# with both F and dxi keeping their physical signs.
def compute_smd_work(pullf_xvg, pullx_xvg, force_col=1, pos_col=1,
                     t_end_ps=None):
    """
    Estimate SMD work using the SIGNED line integral W = integral(F dx).

    Parameters
    ----------
    pullf_xvg, pullx_xvg : str
        Paths to the GROMACS pull force and pull coordinate files. Force is
        expected in kJ mol^-1 nm^-1; coordinate in nm.
    force_col, pos_col : int
        Column indices in the xvg files (0 = time).
    t_end_ps : float or None
        If provided, integration is truncated at this time. Useful for
        reporting work up to the contact-loss event.

    Returns
    -------
    float or None
        Signed work in kJ mol^-1, or None if input data are insufficient.

    Notes
    -----
    This function intentionally does NOT take abs(force). Park-Schulten /
    Jarzynski formalism requires the signed line integral; taking absolute
    values converts thermal fluctuations into systematic work contributions
    and inflates the result.
    """
    if not validate_xvg_column(pullf_xvg, force_col, 'pull force'):
        return None
    checked_pos_col = validate_pullx_coordinate_column(pullx_xvg, pos_col)
    if checked_pos_col is None:
        return None
    times_f, force = read_xvg_xy(pullf_xvg, y_col=force_col)
    times_x, pos   = read_xvg_xy(pullx_xvg, y_col=checked_pos_col)
    if len(times_f) < 2 or len(times_x) < 2: return None
    times_f   = np.array(times_f)
    force_arr = np.array(force)            # SIGNED — physical convention
    pos_interp = np.interp(times_f, times_x, pos)
    if t_end_ps is not None:
        mask = times_f <= t_end_ps
        times_f = times_f[mask]; force_arr = force_arr[mask]; pos_interp = pos_interp[mask]
    if len(times_f) < 2: return None
    dx    = np.diff(pos_interp)            # SIGNED; trapezoid increment
    f_mid = 0.5 * (force_arr[:-1] + force_arr[1:])
    return float(np.sum(f_mid * dx))


def compute_smoothed_force_max(pullf='pullf.xvg', window_ps=20.0,
                                force_col=1, t_end_ps=None,
                                t_start_ps=FMAX_INITIAL_SKIP_PS):
    """
    Calculate the maximum smoothed pulling force.

    Two complementary quantities are returned:
      * force_abs_kJmolnm : max of |smoothed_signed_force|
                            (the previous absolute-value convention)
      * force_signed_kJmolnm : max of the signed smoothed force in the pull
                               direction; this is the physically meaningful
                               rupture force for direction-periodic SMD.

    The smoothing is applied to the SIGNED force (not |F|), then the absolute
    value is taken when reporting `force_abs_*`. This avoids the bias of
    rectifying thermal noise before averaging.
    """
    if not os.path.exists(pullf): return None
    times, force = read_xvg_xy(pullf, y_col=force_col)
    if len(times) < 5: return None
    dts = sorted(times[i+1]-times[i] for i in range(len(times)-1))
    dt  = dts[len(dts)//2]
    window_points = max(1, int(round(window_ps / dt)))

    # Smooth the SIGNED force; take |.| only after smoothing.
    signed_smooth = moving_average(force, window_points)
    abs_smooth    = [abs(x) for x in signed_smooth]

    # Restrict search to [t_start_ps, t_end_ps] to skip the initial transient
    # and any post-rupture late spikes if requested.
    idx = [i for i, t in enumerate(times)
           if t >= t_start_ps and (t_end_ps is None or t <= t_end_ps)]
    if not idx:
        # Fall back to full range if filter is too aggressive
        idx = list(range(len(times)))
    if not idx: return None

    i_abs    = max(idx, key=lambda i: abs_smooth[i])
    i_signed = max(idx, key=lambda i: signed_smooth[i])

    return {
        'time_ps':           times[i_abs],
        'force_kJmolnm':     abs_smooth[i_abs],      # backwards-compatible alias
        'force_pN':          abs_smooth[i_abs] * KJMOLNM_TO_PN,
        'force_abs_kJmolnm': abs_smooth[i_abs],
        'force_abs_pN':      abs_smooth[i_abs] * KJMOLNM_TO_PN,
        'time_abs_ps':       times[i_abs],
        'force_signed_kJmolnm': signed_smooth[i_signed],
        'force_signed_pN':      signed_smooth[i_signed] * KJMOLNM_TO_PN,
        'time_signed_ps':       times[i_signed],
    }


# =============================================================================
# PULL-FORCE SMOOTHING AND RUPTURE ANALYSIS
# =============================================================================
def smooth_pullf(pullf='pullf.xvg', window_ps=20.0, force_col=1):
    """Diagnostic wrapper around compute_smoothed_force_max + plateau detection."""
    if not os.path.exists(pullf):
        log.warning('[SMOOTH] %s was not found.', pullf); return None
    times, force = read_xvg_xy(pullf, y_col=force_col)
    if len(times) < 5: return None
    dts = sorted(times[i+1]-times[i] for i in range(len(times)-1))
    dt  = dts[len(dts)//2]
    window_points = max(1, int(round(window_ps / dt)))

    # Signed smoothing — see compute_smoothed_force_max for rationale.
    signed_smooth = moving_average(force, window_points)
    abs_smooth    = [abs(x) for x in signed_smooth]

    # Search range with initial transient skip
    valid_idx = [i for i, t in enumerate(times) if t >= FMAX_INITIAL_SKIP_PS] or list(range(len(times)))
    i_abs    = max(valid_idx, key=lambda i: abs_smooth[i])
    i_signed = max(valid_idx, key=lambda i: signed_smooth[i])

    # Plateau diagnostic on |F| (last PLATEAU_LAST_PCT%)
    cutoff   = int(len(force) * (1.0 - PLATEAU_LAST_PCT/100.0))
    last_abs = [abs(x) for x in force[cutoff:]]
    mean_last = sum(last_abs)/len(last_abs) if last_abs else 0.0
    std_last  = (sum((x-mean_last)**2 for x in last_abs)/len(last_abs))**0.5 if last_abs else 0.0
    plateau   = mean_last < PLATEAU_MEAN_MAX and std_last < PLATEAU_STD_MAX
    pN_abs    = abs_smooth[i_abs] * KJMOLNM_TO_PN
    pN_signed = signed_smooth[i_signed] * KJMOLNM_TO_PN

    log.info('[SMOOTH] |Fmax|: %.3f kJ/mol/nm = %.3f pN @ %.1f ps',
             abs_smooth[i_abs], pN_abs, times[i_abs])
    log.info('[SMOOTH] signed Fmax: %.3f kJ/mol/nm = %.3f pN @ %.1f ps',
             signed_smooth[i_signed], pN_signed, times[i_signed])
    log.info('[PLATEAU] last %.0f%%: mean=%.2f sigma=%.2f -> %s',
             PLATEAU_LAST_PCT, mean_last, std_last, 'PLATEAU' if plateau else 'NOT YET')

    return {
        'smooth_max_time_ps':       times[i_abs],
        'smooth_max_force_kJmolnm': abs_smooth[i_abs],
        'smooth_max_force_pN':      pN_abs,
        'smooth_max_force_signed_kJmolnm': signed_smooth[i_signed],
        'smooth_max_force_signed_pN':      pN_signed,
        'smooth_max_time_signed_ps':       times[i_signed],
        'plateau':                  plateau,
        'last_pct_mean':            round(mean_last, 2),
        'last_pct_std':             round(std_last, 2),
    }


def estimate_trim_end_from_contacts(contacts_xvg='contacts.xvg', threshold=2.0,
                                     stable_window_ps=500.0, extra_ps=1000.0, total_ps=3000.0):
    """Estimate the VMD-export trajectory end time from sustained contact loss.

    The endpoint-inclusive scan mirrors `compute_contact_loss_time`, ensuring
    that contact loss occurring in the final valid stability window can still
    define the trimmed trajectory boundary.
    """
    times, contacts = read_xvg_xy(contacts_xvg, y_col=1)
    if len(times) < 5: return total_ps
    dts = sorted(times[i+1]-times[i] for i in range(len(times)-1))
    dt  = dts[len(dts)//2]
    wp  = max(1, int(round(stable_window_ps / dt)))
    for i in range(len(times) - wp + 1):
        if max(contacts[i:i+wp]) <= threshold:
            trim_end = max(min(total_ps, times[i] + extra_ps), total_ps * 0.3)
            log.info('[TRIM] Contact loss at %.1f ps; trim_end = %.1f ps', times[i], trim_end)
            return trim_end
    return total_ps


def energy_to_xvg(gmx, edr, output, selection_text):
    if not os.path.exists(edr): log.warning('[ENERGY] %s was not found.', edr); return False
    return run('{} energy -f {} -o {}'.format(gmx, edr, output), stdin_input=selection_text, label='energy to {}'.format(output))


# =============================================================================
# QUALITY-CONTROL AND REPLICA-CONSISTENCY HELPERS
# =============================================================================
def _fmt_optional(value, fmt='{:.3f}', na='N/A'):
    if value is None:
        return na
    try:
        return fmt.format(value)
    except (TypeError, ValueError):
        return str(value)


def check_cgenff_penalties(param_file, threshold=DEFAULT_CGENFF_PENALTY_THRESHOLD):
    high_penalty_items = []
    if not os.path.exists(param_file):
        return high_penalty_items
    penalty_re = re.compile(r'penalty\s*=?\s*([+-]?\d+(?:\.\d+)?)', re.IGNORECASE)
    with open(param_file, errors='replace') as f:
        for line_no, line in enumerate(f, start=1):
            if 'penalty' not in line.lower():
                continue
            scores = []
            for m in penalty_re.finditer(line):
                try:
                    scores.append(float(m.group(1)))
                except ValueError:
                    pass
            if not scores:
                nums = re.findall(r'[+-]?\d+(?:\.\d+)?', line)
                scores = [float(x) for x in nums] if nums else []
            if not scores:
                continue
            score = max(scores)
            if score > threshold:
                high_penalty_items.append({
                    'file': os.path.basename(param_file),
                    'line_no': line_no,
                    'penalty': score,
                    'line': line.strip(),
                })
    return high_penalty_items


def summarize_cgenff_penalties(param_files, threshold=DEFAULT_CGENFF_PENALTY_THRESHOLD):
    all_penalties = []
    high_penalties = []
    penalty_re = re.compile(r'penalty\s*=?\s*([+-]?\d+(?:\.\d+)?)', re.IGNORECASE)
    for param_file in param_files:
        if not os.path.exists(param_file):
            continue
        with open(param_file, errors='replace') as f:
            for line_no, line in enumerate(f, start=1):
                if 'penalty' not in line.lower():
                    continue
                scores = []
                for m in penalty_re.finditer(line):
                    try:
                        scores.append(float(m.group(1)))
                    except ValueError:
                        pass
                if not scores:
                    nums = re.findall(r'[+-]?\d+(?:\.\d+)?', line)
                    scores = [float(x) for x in nums] if nums else []
                if not scores:
                    continue
                score = max(scores)
                item = {
                    'file': os.path.basename(param_file),
                    'line_no': line_no,
                    'penalty': score,
                    'line': line.strip(),
                }
                all_penalties.append(item)
                if score > threshold:
                    high_penalties.append(item)
    return all_penalties, high_penalties


def write_cgenff_penalty_report(path, all_penalties, high_penalties, threshold):
    max_penalty = max((x['penalty'] for x in all_penalties), default=None)
    with open(path, 'w') as f:
        f.write('CGenFF penalty QC report\n')
        f.write('=' * 40 + '\n')
        f.write('threshold              : {:.2f}\n'.format(threshold))
        f.write('all_penalty_count      : {}\n'.format(len(all_penalties)))
        f.write('high_penalty_count     : {}\n'.format(len(high_penalties)))
        f.write('max_penalty            : {}\n'.format(_fmt_optional(max_penalty, '{:.2f}')))
        f.write('status                 : {}\n\n'.format('FAIL' if high_penalties else 'PASS'))
        if high_penalties:
            f.write('HIGH-PENALTY ITEMS\n')
            f.write('------------------\n')
            for item in high_penalties:
                f.write('{file}:{line_no}  penalty={penalty:.2f}  {line}\n'.format(**item))
    return {
        'cgenff_penalty_threshold': threshold,
        'cgenff_penalty_count': len(all_penalties),
        'cgenff_high_penalty_count': len(high_penalties),
        'cgenff_max_penalty': max_penalty,
        'cgenff_penalty_status': 'FAIL' if high_penalties else 'PASS',
    }


def check_eq_ligand_rmsd(gmx, args, tpr='npt_unrestrained.tpr', xtc='npt_unrestrained.xtc',
                          out_xvg='ligand_eq_rmsd.xvg'):
    """
    Pre-pull ligand RMSD QC gate.

    The trajectory is least-squares fitted on the protein group and the ligand
    RMSD is measured relative to the pre-pull reference. The final value and
    the mean of the final 25% are compared with args.eq_rmsd_threshold_nm.
    """
    qc = {
        'eq_rmsd_threshold_nm': args.eq_rmsd_threshold_nm,
        'eq_rmsd_final_nm': None,
        'eq_rmsd_max_nm': None,
        'eq_rmsd_last25_mean_nm': None,
        'eq_qc_status': 'NOT_RUN',
    }
    if not (os.path.exists(tpr) and os.path.exists(xtc) and os.path.exists('index.ndx')):
        qc['eq_qc_status'] = 'MISSING_INPUTS'
        log.warning('[EQ-QC] Required files for ligand RMSD QC are missing.')
        _write_eq_qc_report(qc, action=args.eq_rmsd_action)
        return qc, args.eq_rmsd_action.upper() != 'STOP'

    ok = run('{} rms -s {} -f {} -n index.ndx -o {} -tu ns'.format(gmx, tpr, xtc, out_xvg),
             stdin_input=group_stdin('Pro', 'Lig'), label='eq ligand RMSD QC')
    if not ok:
        qc['eq_qc_status'] = 'RMS_COMMAND_FAILED'
        _write_eq_qc_report(qc, action=args.eq_rmsd_action)
        return qc, args.eq_rmsd_action.upper() != 'STOP'

    times, rmsd = read_xvg_xy(out_xvg, y_col=1)
    if len(rmsd) < 2:
        qc['eq_qc_status'] = 'INSUFFICIENT_DATA'
        log.warning('[EQ-QC] Ligand RMSD output has insufficient data.')
        _write_eq_qc_report(qc, action=args.eq_rmsd_action)
        return qc, args.eq_rmsd_action.upper() != 'STOP'

    n_last = max(1, len(rmsd) // 4)
    final_rmsd = rmsd[-1]
    max_rmsd = max(rmsd)
    last25_mean = sum(rmsd[-n_last:]) / n_last
    qc.update({
        'eq_rmsd_final_nm': final_rmsd,
        'eq_rmsd_max_nm': max_rmsd,
        'eq_rmsd_last25_mean_nm': last25_mean,
    })
    failed = final_rmsd > args.eq_rmsd_threshold_nm or last25_mean > args.eq_rmsd_threshold_nm
    qc['eq_qc_status'] = 'FAIL' if failed else 'PASS'
    log.info('[EQ-QC] ligand RMSD final=%.3f nm, last25_mean=%.3f nm, max=%.3f nm, threshold=%.3f nm -> %s',
             final_rmsd, last25_mean, max_rmsd, args.eq_rmsd_threshold_nm, qc['eq_qc_status'])
    if failed:
        msg = ('[EQ-QC] Ligand moved above the RMSD threshold before pull. '
               'This replica is likely unsafe for SMD.')
        if args.eq_rmsd_action.upper() == 'STOP':
            log.error(msg + ' Pull will not be started.')
        else:
            log.warning(msg + ' Continuing because --eq-rmsd-action WARN was selected.')
    _write_eq_qc_report(qc, action=args.eq_rmsd_action)
    return qc, (not failed) or args.eq_rmsd_action.upper() != 'STOP'


def _write_eq_qc_report(qc, path='equilibration_ligand_rmsd_qc.txt', action='STOP'):
    with open(path, 'w') as f:
        f.write('Equilibration ligand RMSD QC\n')
        f.write('=' * 40 + '\n')
        f.write('threshold_nm         : {}\n'.format(_fmt_optional(qc.get('eq_rmsd_threshold_nm'))))
        f.write('final_rmsd_nm        : {}\n'.format(_fmt_optional(qc.get('eq_rmsd_final_nm'))))
        f.write('last25_mean_rmsd_nm  : {}\n'.format(_fmt_optional(qc.get('eq_rmsd_last25_mean_nm'))))
        f.write('max_rmsd_nm          : {}\n'.format(_fmt_optional(qc.get('eq_rmsd_max_nm'))))
        f.write('status               : {}\n'.format(qc.get('eq_qc_status', 'UNKNOWN')))
        f.write('action               : {}\n'.format(action))


def _read_ndx_group_names(ndx_file):
    """Return group names from a GROMACS .ndx file in file order."""
    names = []
    if not os.path.exists(ndx_file):
        return names
    with open(ndx_file, errors='replace') as f:
        for line in f:
            m = re.match(r'\s*\[\s*(.*?)\s*\]\s*$', line)
            if m:
                names.append(m.group(1))
    return names


def group_stdin(*group_names):
    """Return newline-terminated GROMACS interactive group selections.

    The workflow writes deterministic index groups named System, Pro, Lig,
    Protein_LIG, and Water_and_ions. Supplying names instead of numeric indices
    makes selections robust if GROMACS adds/reorders default groups or if the
    index-generation code is extended later.
    """
    return ('\n'.join(str(x) for x in group_names) + '\n').encode()


def _pick_ndx_group(names, preferred, prefix):
    if preferred in names:
        return preferred
    for name in names:
        if name.startswith(prefix):
            return name
    return None


def run_pocket_com_analysis(gmx, args, pbc_xtc):
    """Create a binding-pocket index at eq end and track ligand-pocket COM distance."""
    result = {'pocket_com_status': 'NOT_RUN'}
    if getattr(args, 'skip_pocket_analysis', False):
        result['pocket_com_status'] = 'SKIPPED'
        return result
    if not os.path.exists('npt_unrestrained.gro'):
        log.warning('[POCKET-COM] npt_unrestrained.gro was not found; skipping pocket COM distance.')
        result['pocket_com_status'] = 'MISSING_GRO'
        return result
    if not os.path.exists('index.ndx'):
        log.warning('[POCKET-COM] index.ndx was not found; skipping pocket COM distance.')
        result['pocket_com_status'] = 'MISSING_INDEX'
        return result
    lig_sel = '"Ligand" group "Lig"'
    pocket_sel = '"Pocket" group "Pro" and same residue as within {:.3f} of group "Lig"'.format(
        args.pocket_cutoff_nm)
    select_cmd = '{} select -s npt_unrestrained.gro -n index.ndx -on pocket.ndx -select {} {}'.format(
        gmx, shlex.quote(lig_sel), shlex.quote(pocket_sel))
    ok = run(select_cmd, label='pocket select')
    if not ok:
        log.warning('[POCKET-COM] gmx select failed; ligand-pocket COM distance will be skipped.')
        result['pocket_com_status'] = 'SELECT_FAILED'
        return result
    group_names = _read_ndx_group_names('pocket.ndx')
    ligand_group = _pick_ndx_group(group_names, 'Ligand', 'Ligand')
    pocket_group = _pick_ndx_group(group_names, 'Pocket', 'Pocket')
    if not ligand_group or not pocket_group:
        log.warning('[POCKET-COM] Could not identify Ligand/Pocket groups in pocket.ndx: %s', group_names)
        result['pocket_com_status'] = 'GROUP_NOT_FOUND'
        return result
    dist_sel = 'com of group "{}" plus com of group "{}"'.format(ligand_group, pocket_group)
    distance_cmd = '{} distance -s npt_unrestrained.gro -f {} -n pocket.ndx -select {} -oall ligand_pocket_COMdist.xvg'.format(
        gmx, pbc_xtc, shlex.quote(dist_sel))
    ok = run(distance_cmd, label='ligand-pocket COM distance')
    result['pocket_com_status'] = 'OK' if ok else 'DISTANCE_FAILED'
    if ok:
        log.info('[POCKET-COM] ligand_pocket_COMdist.xvg was written. Groups: ligand=%s pocket=%s',
                 ligand_group, pocket_group)
    return result


def run_pocket_contact_analysis(gmx, args, pbc_xtc):
    """Calculate ligand contacts only against the starting binding-pocket residues."""
    result = {
        'pocket_contact_status': 'NOT_RUN',
        'pocket_contact_xvg': None,
        'pocket_mindist_xvg': None,
        'pocket_contact_source': 'contacts.xvg',
    }
    if getattr(args, 'skip_pocket_analysis', False):
        result['pocket_contact_status'] = 'SKIPPED'
        return result
    if not os.path.exists('pocket.ndx'):
        log.warning('[POCKET-CONTACT] pocket.ndx was not found; using whole-protein contacts.xvg for contact-loss.')
        result['pocket_contact_status'] = 'MISSING_INDEX'
        return result
    group_names = _read_ndx_group_names('pocket.ndx')
    ligand_group = _pick_ndx_group(group_names, 'Ligand', 'Ligand')
    pocket_group = _pick_ndx_group(group_names, 'Pocket', 'Pocket')
    if not ligand_group or not pocket_group:
        log.warning('[POCKET-CONTACT] Could not identify Ligand/Pocket groups in pocket.ndx: %s; using whole-protein contacts.xvg.', group_names)
        result['pocket_contact_status'] = 'GROUP_NOT_FOUND'
        return result
    ok = run('{} mindist -s pull.tpr -f {} -n pocket.ndx '
             '-od ligand_pocket_mindist.xvg -on contacts_pocket.xvg '
             '-d {:.3f} -group'.format(gmx, pbc_xtc, args.pocket_cutoff_nm),
             stdin_input=('{}\n{}\n'.format(ligand_group, pocket_group)).encode(),
             label='pocket mindist/contacts')
    if not ok or not os.path.exists('contacts_pocket.xvg'):
        log.warning('[POCKET-CONTACT] Pocket contact calculation failed; using whole-protein contacts.xvg for contact-loss.')
        result['pocket_contact_status'] = 'MINDIST_FAILED'
        return result
    result.update({
        'pocket_contact_status': 'OK',
        'pocket_contact_xvg': 'contacts_pocket.xvg',
        'pocket_mindist_xvg': 'ligand_pocket_mindist.xvg',
        'pocket_contact_source': 'contacts_pocket.xvg',
    })
    log.info('[POCKET-CONTACT] contacts_pocket.xvg will be used for primary contact-loss metrics.')
    return result


def run_pocket_hbond_analysis(gmx, args, pbc_xtc):
    """Calculate ligand hydrogen bonds only against the starting binding-pocket residues."""
    result = {
        'pocket_hbond_status': 'NOT_RUN',
        'pocket_hbond_xvg': None,
        'pocket_hbond_source': 'ligand_protein_hbond.xvg',
    }
    if getattr(args, 'skip_pocket_analysis', False):
        result['pocket_hbond_status'] = 'SKIPPED'
        return result
    if not os.path.exists('pocket.ndx'):
        log.warning('[POCKET-HBOND] pocket.ndx was not found; using whole-protein ligand_protein_hbond.xvg for H-bond loss.')
        result['pocket_hbond_status'] = 'MISSING_INDEX'
        return result
    group_names = _read_ndx_group_names('pocket.ndx')
    ligand_group = _pick_ndx_group(group_names, 'Ligand', 'Ligand')
    pocket_group = _pick_ndx_group(group_names, 'Pocket', 'Pocket')
    if not ligand_group or not pocket_group:
        log.warning('[POCKET-HBOND] Could not identify Ligand/Pocket groups in pocket.ndx: %s; using whole-protein H-bonds.', group_names)
        result['pocket_hbond_status'] = 'GROUP_NOT_FOUND'
        return result
    hbond_cmd = get_hbond_command(gmx)
    if not hbond_cmd:
        log.warning('[POCKET-HBOND] No compatible legacy H-bond analyzer was detected; using whole-protein H-bond metrics if available.')
        result['pocket_hbond_status'] = 'HBOND_COMMAND_NOT_FOUND'
        return result
    ok = run('{} -s pull.tpr -f {} -n pocket.ndx '
             '-num ligand_pocket_hbond.xvg '
             '-r {} -a {}'.format(hbond_cmd, pbc_xtc, args.hbond_distance_nm, args.hbond_angle_deg),
             stdin_input=('{}\n{}\n'.format(ligand_group, pocket_group)).encode(),
             label='pocket hbond')
    if not ok or not os.path.exists('ligand_pocket_hbond.xvg'):
        log.warning('[POCKET-HBOND] Pocket H-bond calculation failed; using whole-protein ligand_protein_hbond.xvg for H-bond loss.')
        result['pocket_hbond_status'] = 'HBOND_FAILED'
        return result
    result.update({
        'pocket_hbond_status': 'OK',
        'pocket_hbond_xvg': 'ligand_pocket_hbond.xvg',
        'pocket_hbond_source': 'ligand_pocket_hbond.xvg',
    })
    log.info('[POCKET-HBOND] ligand_pocket_hbond.xvg will be used for primary H-bond loss metrics.')
    return result


def parse_rupture_force(summary_file):
    """Parse the primary rupture force in pN from pullf_rupture_force_summary.txt."""
    if not os.path.exists(summary_file):
        return None
    with open(summary_file, errors='replace') as f:
        text = f.read()
    patterns = [
        r'Rupture force until .*?contact-loss\s*:\s*[-+]?\d+(?:\.\d+)?\s*kJ/mol/nm\s*=\s*([-+]?\d+(?:\.\d+)?)\s*pN',
        r'Rupture force total trajectory\s*:\s*[-+]?\d+(?:\.\d+)?\s*kJ/mol/nm\s*=\s*([-+]?\d+(?:\.\d+)?)\s*pN',
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                return None
    return None


def detect_outliers_zscore(values, z=2.5):
    if len(values) < 3:
        return []
    mean_v = sum(values) / len(values)
    std_v = (sum((x - mean_v) ** 2 for x in values) / len(values)) ** 0.5
    if std_v == 0:
        return []
    return [
        {'index': i + 1, 'force_pN': v, 'zscore': (v - mean_v) / std_v}
        for i, v in enumerate(values)
        if abs((v - mean_v) / std_v) >= z
    ]


def summarize_ligand_replicas(ligand_dir):
    """Cross-replica rupture force distribution for a single ligand."""
    rep_dirs = sorted(d for d in glob.glob(os.path.join(ligand_dir, 'rep*')) if os.path.isdir(d))
    if not rep_dirs:
        rep_dirs = [ligand_dir]
    forces = []
    force_by_rep = []
    for rep in rep_dirs:
        summary_file = os.path.join(rep, 'pullf_rupture_force_summary.txt')
        force = parse_rupture_force(summary_file)
        rep_name = os.path.basename(rep)
        if force is not None:
            forces.append(force)
            force_by_rep.append((rep_name, force))
    if forces:
        mean_force = sum(forces) / len(forces)
        std_force = (sum((x - mean_force) ** 2 for x in forces) / len(forces)) ** 0.5
        cv = 100.0 * std_force / mean_force if mean_force else None
    else:
        mean_force = std_force = cv = None
    return {
        'n_replicas': len(forces),
        'mean_force_pN': mean_force,
        'std_force_pN': std_force,
        'cv_percent': cv,
        'outliers': detect_outliers_zscore(forces, z=2.5),
        'force_by_replica': force_by_rep,
    }


def write_ligand_replica_consistency(ligand_dir, ligand_name):
    stats = summarize_ligand_replicas(ligand_dir)
    txt_path = os.path.join(ligand_dir, 'replica_consistency_summary.txt')
    csv_path = os.path.join(ligand_dir, 'replica_consistency_summary.csv')
    with open(txt_path, 'w') as f:
        f.write('Replica consistency summary: {}\n'.format(ligand_name))
        f.write('=' * 50 + '\n')
        f.write('n_replicas      : {}\n'.format(stats['n_replicas']))
        f.write('mean_force_pN   : {}\n'.format(_fmt_optional(stats['mean_force_pN'])))
        f.write('std_force_pN    : {}\n'.format(_fmt_optional(stats['std_force_pN'])))
        f.write('cv_percent      : {}\n'.format(_fmt_optional(stats['cv_percent'])))
        f.write('outliers_z2.5   : {}\n\n'.format(len(stats['outliers'])))
        for rep_name, force in stats['force_by_replica']:
            f.write('{}\t{:.3f} pN\n'.format(rep_name, force))
        if stats['outliers']:
            f.write('\nOUTLIERS\n--------\n')
            for item in stats['outliers']:
                f.write('rep_index={} force={:.3f} pN z={:.2f}\n'.format(
                    item['index'], item['force_pN'], item['zscore']))
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['ligand', 'replica', 'rupture_force_pN'])
        writer.writeheader()
        for rep_name, force in stats['force_by_replica']:
            writer.writerow({'ligand': ligand_name, 'replica': rep_name, 'rupture_force_pN': '{:.3f}'.format(force)})
    log.info('[REPLICA-QC] %s and %s were written.', txt_path, csv_path)
    return stats


# =============================================================================
# MDP WRITERS
# =============================================================================
def write_ions_mdp(path='ions.mdp'):
    with open(path, 'w') as f:
        f.write("""; ions.mdp
integrator    = steep
emtol         = 1000.0
emstep        = 0.01
nsteps        = 50000
cutoff-scheme = Verlet
nstlist       = 20
rlist         = 1.2
coulombtype   = PME
rcoulomb      = 1.2
vdwtype       = Cut-off
vdw-modifier  = force-switch
rvdw-switch   = 1.0
rvdw          = 1.2
DispCorr      = no
pbc           = xyz
""")


def write_em_mdp(path='em.mdp'):
    with open(path, 'w') as f:
        f.write("""; em.mdp
integrator         = steep
emtol              = 500.0
emstep             = 0.002
nsteps             = 100000
nstxout-compressed = 500
nstlog             = 500
nstenergy          = 500
cutoff-scheme      = Verlet
nstlist            = 20
rlist              = 1.2
coulombtype        = PME
rcoulomb           = 1.2
vdwtype            = Cut-off
vdw-modifier       = force-switch
rvdw-switch        = 1.0
rvdw               = 1.2
DispCorr           = no
pbc                = xyz
""")


def write_nvt_mdp(path='nvt.mdp', temp=DEFAULT_TEMP, seed=-1):
    """1 ns restrained NVT with standard heavy-atom POSRES (-DPOSRES)."""
    with open(path, 'w') as f:
        f.write(f"""; nvt.mdp - 1 ns restrained NVT (seed={seed})
title                   = Restrained NVT 1 ns
define                  = -DPOSRES
integrator              = md
dt                      = 0.002
nsteps                  = 500000
nstxout                 = 0
nstvout                 = 0
nstfout                 = 0
nstenergy               = 500
nstlog                  = 500
nstxout-compressed      = 2500
compressed-x-precision  = 1000
continuation            = no
constraint_algorithm    = lincs
constraints             = h-bonds
lincs_iter              = 2
lincs_order             = 6
cutoff-scheme           = Verlet
nstlist                 = 20
rlist                   = 1.2
coulombtype             = PME
rcoulomb                = 1.2
pme_order               = 4
fourierspacing          = 0.12
vdwtype                 = Cut-off
vdw-modifier            = force-switch
rvdw-switch             = 1.0
rvdw                    = 1.2
DispCorr                = no
tcoupl                  = V-rescale
tc-grps                 = Protein_LIG  Water_and_ions
tau_t                   = 0.5          0.5
ref_t                   = {temp}       {temp}
pcoupl                  = no
gen_vel                 = yes
gen_temp                = {temp}
gen_seed                = {seed}
nstcomm                 = 100
comm-mode               = Linear
comm-grps               = System
pbc                     = xyz
""")


def write_npt_mdp(path='npt.mdp', temp=DEFAULT_TEMP):
    """2 ns restrained NPT with standard heavy-atom POSRES (-DPOSRES)."""
    with open(path, 'w') as f:
        f.write(f"""; npt.mdp - 2 ns restrained NPT
title                   = Restrained NPT 2 ns
define                  = -DPOSRES
integrator              = md
dt                      = 0.002
nsteps                  = 1000000
nstxout                 = 0
nstvout                 = 0
nstfout                 = 0
nstenergy               = 500
nstlog                  = 500
nstxout-compressed      = 1000
compressed-x-precision  = 1000
continuation            = yes
constraint_algorithm    = lincs
constraints             = h-bonds
lincs_iter              = 2
lincs_order             = 6
cutoff-scheme           = Verlet
nstlist                 = 20
rlist                   = 1.2
coulombtype             = PME
rcoulomb                = 1.2
pme_order               = 4
fourierspacing          = 0.12
vdwtype                 = Cut-off
vdw-modifier            = force-switch
rvdw-switch             = 1.0
rvdw                    = 1.2
DispCorr                = no
tcoupl                  = V-rescale
tc-grps                 = Protein_LIG  Water_and_ions
tau_t                   = 0.5          0.5
ref_t                   = {temp}       {temp}
pcoupl                  = C-rescale
pcoupltype              = isotropic
tau_p                   = 2.0
ref_p                   = 1.0
compressibility         = 4.5e-5
refcoord_scaling        = com
gen_vel                 = no
nstcomm                 = 100
comm-mode               = Linear
comm-grps               = System
pbc                     = xyz
""")


def write_npt_unrestrained_mdp(path='npt_unrestrained.mdp', temp=DEFAULT_TEMP):
    """Write a 2 ns unrestrained NPT equilibration MDP file."""
    with open(path, 'w') as f:
        f.write(f"""; ==============================================================================
; Unrestrained NPT equilibration before SMD
; System      : Solvated protein-ligand complex
; Ensemble    : NPT, unrestrained
; Duration    : 2 ns
; Temperature : {temp} K
; Pressure    : 1 bar
; ==============================================================================
title                   = Unrestrained NPT Equilibration 2 ns
integrator              = md
dt                      = 0.002
nsteps                  = 1000000
nstxout                 = 0
nstvout                 = 0
nstfout                 = 0
nstenergy               = 500
nstlog                  = 500
nstxout-compressed      = 1000
compressed-x-precision  = 1000
continuation            = yes
constraint_algorithm    = lincs
constraints             = h-bonds
lincs_iter              = 2
lincs_order             = 6
cutoff-scheme           = Verlet
nstlist                 = 20
rlist                   = 1.2
coulombtype             = PME
rcoulomb                = 1.2
pme_order               = 4
fourierspacing          = 0.12
vdwtype                 = Cut-off
vdw-modifier            = force-switch
rvdw-switch             = 1.0
rvdw                    = 1.2
DispCorr                = no
tcoupl                  = V-rescale
tc-grps                 = Protein_LIG  Water_and_ions
tau_t                   = 0.5          0.5
ref_t                   = {temp}       {temp}
pcoupl                  = C-rescale
pcoupltype              = isotropic
tau_p                   = 2.0
ref_p                   = 1.0
compressibility         = 4.5e-5
gen_vel                 = no
nstcomm                 = 100
comm-mode               = Linear
comm-grps               = System
pbc                     = xyz
""")


def write_pull_mdp(path, vec, pro_pbc, lig_pbc, temp, rate, nsteps, k):
    """Constant-velocity SMD MDP writer."""
    vec = norm_vec(vec); vx, vy, vz = vec
    total_pull = rate * nsteps * DT_PS
    total_ns   = nsteps * DT_PS / 1000.0
    with open(path, 'w') as f:
        f.write(f"""; md_pull.mdp - {total_ns:.1f} ns constant-velocity SMD
; rate={rate} nm/ps  dx={total_pull:.3f} nm  k={k} kJ/mol/nm^2
; pullf/pullx output interval = 10 fs (pull-nstxout/pull-nstfout = 5 at dt=2 fs)
; Ligand-aware Cα restraints (POSRES_CA_FAR) per Tham et al. Sci Rep 2024 (mode 3).
title                   = Steered MD Pulling {total_ns:.0f} ns
define                  = -DPOSRES_CA_FAR
integrator              = md
dt                      = 0.002
nsteps                  = {nsteps}
continuation            = yes
nstxout                 = 0
nstvout                 = 0
nstfout                 = 0
nstxout-compressed      = 500
compressed-x-precision  = 1000
nstenergy               = 500
nstlog                  = 500
constraint_algorithm    = lincs
constraints             = h-bonds
lincs_iter              = 2
lincs_order             = 6
cutoff-scheme           = Verlet
nstlist                 = 20
rlist                   = 1.2
coulombtype             = PME
rcoulomb                = 1.2
pme_order               = 4
fourierspacing          = 0.12
ewald_rtol              = 1e-5
vdwtype                 = Cut-off
vdw-modifier            = force-switch
rvdw-switch             = 1.0
rvdw                    = 1.2
DispCorr                = no
tcoupl                  = V-rescale
tc-grps                 = Protein_LIG  Water_and_ions
tau_t                   = 1.0          1.0
ref_t                   = {temp}       {temp}
pcoupl                  = no
gen_vel                 = no
nstcomm                 = 100
comm-mode               = Linear
; Use separate COM-removal groups during forced displacement.
comm-grps               = Protein_LIG  Water_and_ions
pbc                     = xyz

pull                          = yes
pull-ncoords                  = 1
pull-ngroups                  = 2
pull-group1-name              = Pro
pull-group2-name              = Lig
pull-group1-pbcatom           = {pro_pbc}
pull-group2-pbcatom           = {lig_pbc}
pull-pbc-ref-prev-step-com    = yes
pull-coord1-type              = umbrella
pull-coord1-geometry          = direction-periodic
pull-coord1-groups            = 1 2
pull-coord1-start             = yes
pull-coord1-dim               = Y Y Y
pull-coord1-vec               = {vx:.6f} {vy:.6f} {vz:.6f}
pull-coord1-rate              = {rate}
pull-coord1-k                 = {k}
pull-print-ref-value          = yes
pull-print-components         = yes
pull-nstxout                  = 5
pull-nstfout                  = 5
pull-xout-average             = no
pull-fout-average             = no
""")


# =============================================================================
# GRO, TOPOLOGY, AND INDEX HELPERS
# =============================================================================
def _renumber_gro_atom_line(line, atom_serial):
    """Return a GRO atom line with a clean 1-based atom serial in columns 16-20."""
    if len(line) < 20:
        return line
    serial = atom_serial % 100000
    return line[:15] + '{:5d}'.format(serial) + line[20:]


def build_complex_gro(protein_gro, ligand_gro, out_gro):
    with open(protein_gro) as f: p = f.readlines()
    with open(ligand_gro)  as f: l = f.readlines()
    raw_atoms = p[2:-1] + l[2:-1]
    atoms = [_renumber_gro_atom_line(line, i + 1) for i, line in enumerate(raw_atoms)]
    with open(out_gro, 'w') as f:
        f.write('Protein-Ligand complex\n{}\n'.format(len(atoms)))
        f.writelines(atoms); f.write(p[-1])


def patch_topology(top_in='topol.top', top_out='topol_new.top'):
    """Insert ligand parameter/topology includes into a pdb2gmx topology."""
    with open(top_in) as f:
        lines = f.readlines()
    out = list(lines)

    def find_forcefield_include(lines_):
        ff_re = re.compile(r'^\s*#include\s+["<][^">]*\.ff/forcefield\.itp[">]', re.IGNORECASE)
        generic_re = re.compile(r'^\s*#include\s+["<][^">]*forcefield\.itp[">]', re.IGNORECASE)
        return next((i for i, ln in enumerate(lines_) if ff_re.search(ln)),
                    next((i for i, ln in enumerate(lines_) if generic_re.search(ln)), None))

    def find_ligand_topology_insert_index(lines_):
        for i, ln in enumerate(lines_):
            if '; Include water topology' in ln:
                return i
        water_re = re.compile(r'^\s*#include\s+["<][^">]*(tip3p|spc|spce|water)\.itp[">]', re.IGNORECASE)
        for i, ln in enumerate(lines_):
            if water_re.search(ln):
                return i
        for i, ln in enumerate(lines_):
            if re.match(r'^\s*\[\s*system\s*\]', ln, re.IGNORECASE):
                return i
        return None

    ff_idx = find_forcefield_include(out)
    if ff_idx is None:
        raise RuntimeError('The force-field include line was not found.')
    if not any(re.search(r'#include\s+["<]unk\.prm[">]', ln, re.IGNORECASE) for ln in out):
        out.insert(ff_idx + 1, '\n; Include ligand parameters\n#include "unk.prm"\n')
    if not any(re.search(r'#include\s+["<]unk\.itp[">]', ln, re.IGNORECASE) for ln in out):
        w_idx = find_ligand_topology_insert_index(out)
        if w_idx is None:
            raise RuntimeError('The water topology or [ system ] insertion point was not found.')
        out.insert(w_idx, '\n; Include ligand topology\n#include "unk.itp"\n')
    if not any(re.match(r'^\s*UNK\s+1\s*$', ln) for ln in out):
        out.append('UNK                 1\n')

    with open(top_out, 'w') as f:
        f.writelines(out)


def fix_unk_prm_dihedrals(prm='unk.prm'):
    """Conservatively remove only exact duplicate type-9 dihedral records.

    CGenFF can legitimately represent a torsion as multiple Fourier terms for
    the same four atoms. Earlier cleanup keyed duplicates only by atom quartet
    and function type, which could remove distinct multiplicity/phase/force
    terms and alter the ligand intramolecular potential. The revised key uses
    the full parameter field list before any inline comment, so only truly
    repeated type-9 records are discarded.
    """
    if not os.path.exists(prm): return
    with open(prm) as f: lines = f.readlines()
    keep, seen_type9, in_dih, removed = [], set(), False, 0
    for line in lines:
        s = line.strip()
        if s.startswith('['):
            section = s.strip('[] \t').lower()
            in_dih = section in {'dihedrals', 'dihedraltypes'}
            keep.append(line)
            continue
        if in_dih and s and not s.startswith(';'):
            fields = s.split(';', 1)[0].split()
            if len(fields) >= 5:
                try:
                    funct = int(fields[4])
                except ValueError:
                    keep.append(line); continue
                if funct == 9:
                    key = tuple(fields)
                    if key in seen_type9:
                        removed += 1
                        continue
                    seen_type9.add(key)
        keep.append(line)
    with open(prm, 'w') as f: f.writelines(keep)
    log.info('[FIX] Exact duplicate type-9 dihedral records removed: %d', removed)


# CRITICAL FIX #5: word-boundary regex replacement instead of naive str.replace,
# which could mangle tokens that contain the old residue name as a substring
# (e.g. old='LIG' would also rewrite 'LIGHT', 'LIGNIN', etc).
def _word_replace(text, old, new):
    """Replace whole-word occurrences of `old` with `new`."""
    if not old:
        return text
    return re.sub(r'(?<![A-Za-z0-9_])' + re.escape(old) + r'(?![A-Za-z0-9_])',
                  new, text)


def _is_lone_pair_record(line):
    """Return True for explicit lone-pair records in CHARMM/CGenFF stream files.

    The previous substring filter removed every line containing "LP", which can
    delete unrelated comments or parameter tokens. This predicate targets common
    lone-pair atom/record patterns while preserving unrelated text.
    """
    s = line.strip()
    if not s or s.startswith(('!', '*')):
        return False
    parts = s.split()
    if not parts:
        return False
    first = parts[0].upper()
    if first in {'LONEPAIR', 'LONEPAIRRELATIVE', 'LONEPAIRBIS', 'LP'}:
        return True
    # Atom declarations with atom names such as LP, LP1, LP2, etc.
    if first in {'ATOM', 'MASS'} and len(parts) > 1 and re.match(r'^LP\d*$', parts[1].upper()):
        return True
    return False


def rewrite_mol2_ligand_resname(mol2_file, new_resname=LIG_RESNAME):
    """Normalize TRIPOS MOL2 ligand identifiers to `new_resname`.

    CGenFF/charmm2gmx is sensitive to agreement between the requested residue
    name, the MOL2 atom `subst_name` column, the MOL2 substructure name, and the
    RESI entry in the stream file. Older script logic only rewrote the molecule
    header by whole-word replacement, which missed MOL2 files whose atom-level
    residue/substructure names differed from the molecule title. This parser
    rewrites the relevant MOL2 fields explicitly:

      * @<TRIPOS>MOLECULE first non-empty name line
      * @<TRIPOS>ATOM column 8 (`subst_name`)
      * @<TRIPOS>SUBSTRUCTURE column 2 (`subst_name`)

    The function keeps the file as a valid whitespace-delimited MOL2. Column
    alignment may be simplified, but atom coordinates, types, ids, and charges
    are preserved as text tokens.
    """
    if not os.path.exists(mol2_file):
        return {'status': 'MISSING', 'changed': 0, 'atom_records': 0, 'substructures': 0, 'old_names': []}

    with open(mol2_file, errors='replace') as f:
        lines = f.readlines()

    out = []
    section = None
    molecule_name_pending = False
    changed = 0
    atom_records = 0
    substructures = 0
    old_names = set()

    for line in lines:
        stripped = line.strip()
        upper = stripped.upper()
        if upper.startswith('@<TRIPOS>'):
            section = upper.replace('@<TRIPOS>', '').strip()
            molecule_name_pending = (section == 'MOLECULE')
            out.append(line)
            continue

        if section == 'MOLECULE' and molecule_name_pending:
            if stripped:
                old = stripped.split()[0]
                if old != new_resname:
                    old_names.add(old)
                    changed += 1
                    newline = new_resname + ('\n' if line.endswith('\n') else '')
                    out.append(newline)
                else:
                    out.append(line)
                molecule_name_pending = False
            else:
                out.append(line)
            continue

        if section == 'ATOM' and stripped and not stripped.startswith('#'):
            parts = line.split()
            if len(parts) >= 8:
                atom_records += 1
                old = parts[7]
                if old != new_resname:
                    old_names.add(old)
                    parts[7] = new_resname
                    changed += 1
                    line = ' '.join(parts) + ('\n' if line.endswith('\n') else '')
            out.append(line)
            continue

        if section == 'SUBSTRUCTURE' and stripped and not stripped.startswith('#'):
            parts = line.split()
            if len(parts) >= 2:
                substructures += 1
                old = parts[1]
                if old != new_resname:
                    old_names.add(old)
                    parts[1] = new_resname
                    changed += 1
                    line = ' '.join(parts) + ('\n' if line.endswith('\n') else '')
            out.append(line)
            continue

        out.append(line)

    if changed:
        with open(mol2_file, 'w') as f:
            f.writelines(out)

    return {
        'status': 'OK',
        'changed': changed,
        'atom_records': atom_records,
        'substructures': substructures,
        'old_names': sorted(old_names),
    }


def force_ligand_resname(name):
    """Normalize the ligand residue name to LIG_RESNAME ('UNK').

    The .str file is rewritten token-aware from its RESI name to UNK, explicit
    CGenFF lone-pair records are removed conservatively, and the .mol2 file is
    parsed so both molecule-level and atom/substructure-level residue names are
    normalized to UNK.
    """
    str_file = name + '.str'
    if os.path.exists(str_file):
        with open(str_file) as f: text = f.read()
        old_res = None
        for line in text.split('\n'):
            parts = line.split()
            if len(parts) >= 2 and parts[0].upper() == 'RESI': old_res = parts[1]; break
        if old_res and old_res != LIG_RESNAME:
            log.info('[RESNAME] .str RESI: %s -> %s', old_res, LIG_RESNAME)
            text = _word_replace(text, old_res, LIG_RESNAME)
        removed_lp = sum(1 for ln in text.split('\n') if _is_lone_pair_record(ln))
        text = '\n'.join(ln for ln in text.split('\n') if not _is_lone_pair_record(ln))
        if removed_lp:
            log.info('[RESNAME] Removed %d explicit lone-pair records from %s.', removed_lp, str_file)
        with open(str_file, 'w') as f: f.write(text)

    mol2_file = name + '.mol2'
    if os.path.exists(mol2_file):
        stats = rewrite_mol2_ligand_resname(mol2_file, LIG_RESNAME)
        if stats.get('changed'):
            log.info('[RESNAME] .mol2 normalized to %s: changed=%d, atom_records=%d, substructures=%d, old_names=%s',
                     LIG_RESNAME, stats.get('changed', 0), stats.get('atom_records', 0),
                     stats.get('substructures', 0), ','.join(stats.get('old_names', [])) or 'NONE')
        else:
            log.info('[RESNAME] .mol2 already uses %s for atom/substructure residue names (%d atom records).',
                     LIG_RESNAME, stats.get('atom_records', 0))


def write_index(gro='ionized.gro', out='index.ndx'):
    """Create analysis/pulling index groups using the centralized residue policy.

    `Pro` contains only atoms whose residue name is not the ligand and not a
    recognized solvent/ion residue. This is deliberately residue-name based
    because .gro files do not carry chain metadata. Metal ions are therefore
    assigned to Water_and_ions rather than to the protein pull/reference group.
    """
    sys_a, pro_a, lig_a, wat_a = [], [], [], []
    with open(gro) as f: lines = f.readlines()
    for serial, line in enumerate(lines[2:-1], start=1):
        if len(line) < 20: continue
        res = line[5:10].strip(); sys_a.append(serial)
        if _norm_resname(res) == _norm_resname(LIG_RESNAME):
            lig_a.append(serial)
        elif is_solvent_or_ion_resname(res):
            wat_a.append(serial)
        else:
            pro_a.append(serial)
    if not (pro_a and lig_a and wat_a):
        raise RuntimeError('The index file could not be generated.')

    def fmt(name, atoms):
        b = ['[ {} ]\n'.format(name)]
        for i in range(0, len(atoms), 15): b.append(' '.join(str(x) for x in atoms[i:i+15]) + '\n')
        b.append('\n'); return b

    ndx = fmt('System', sys_a) + fmt('Pro', pro_a) + fmt('Lig', lig_a) + \
          fmt('Protein_LIG', pro_a+lig_a) + fmt('Water_and_ions', wat_a)
    with open(out, 'w') as f: f.writelines(ndx)
    log.info('[INDEX] Pro=%d Lig=%d Water/ions/metals=%d', len(pro_a), len(lig_a), len(wat_a))


def get_middle_calpha(gro):
    """Return the middle protein Cα atom serial, excluding ligand/solvent/ions.

    The atom name `CA` is ambiguous with calcium residue names in .gro files.
    The centralized non-protein residue policy prevents Ca2+ or other metal
    ions from being selected as the protein pull-group PBC reference atom.
    """
    ca = []
    with open(gro) as f: lines = f.readlines()
    for serial, line in enumerate(lines[2:-1], start=1):
        if len(line) < 20: continue
        atom = line[10:15].strip()
        res = line[5:10].strip()
        if atom == 'CA' and not is_nonprotein_resname(res):
            ca.append(serial)
    return ca[len(ca)//2] if ca else 0


def is_hydrogen_atom_name(atom_name):
    """Return True for common PDB/GRO hydrogen names such as H1, 1H, 2H, or H12.

    A simple startswith('H') check misses CHARMM/PDB-style names where a digit
    precedes the element symbol. This helper is intentionally conservative for
    ligand PBC reference selection: any atom name that looks like hydrogen is
    excluded from heavy-atom candidates.
    """
    return bool(re.match(r'^\d*H(?:\d.*|[A-Z0-9_+\-]*)?$', str(atom_name).strip().upper()))


def get_lig_center_heavy(gro):
    atoms = []
    with open(gro) as f: lines = f.readlines()
    for serial, line in enumerate(lines[2:-1], start=1):
        if len(line) < 44: continue
        if line[5:10].strip() != LIG_RESNAME: continue
        if is_hydrogen_atom_name(line[10:15]): continue
        try:
            x,y,z = float(line[20:28]), float(line[28:36]), float(line[36:44])
            atoms.append((serial,x,y,z))
        except ValueError: pass
    if not atoms: return 0
    cx = sum(a[1] for a in atoms)/len(atoms)
    cy = sum(a[2] for a in atoms)/len(atoms)
    cz = sum(a[3] for a in atoms)/len(atoms)
    return min(atoms, key=lambda a: (a[1]-cx)**2+(a[2]-cy)**2+(a[3]-cz)**2)[0]


# =============================================================================
# LIGAND-AWARE Cα POSITION RESTRAINTS (Tham et al. mode 3)
# =============================================================================
DEFAULT_CA_FAR_CUTOFF_NM = 1.2
DEFAULT_CA_FAR_FC = 1000.0
_HEAVY_POSRE_FC_INFO = 1000.0

_POSRE_CHAIN_PATTERNS = (
    re.compile(r'^posre_Protein_chain_([A-Za-z0-9]+)\.itp$'),
    re.compile(r'^posre_Protein\.itp$'),
)


def _residue_is_solvent_or_ligand(resname):
    """Compatibility wrapper for the centralized non-protein residue policy."""
    return is_nonprotein_resname(resname)


def _natural_sort_key(path):
    base = os.path.basename(str(path))
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', base)]


def get_chain_itp_files(cwd='.'):
    """Return protein chain .itp files in topology include order when possible.

    pdb2gmx writes the include statements to topol.top in the same order as the
    generated molecules. Using that order avoids silently pairing C-alpha
    restraints with alphabetically sorted topol_Protein_chain_*.itp files when
    the original structure uses a non-alphabetical chain order.
    """
    candidates = glob.glob(os.path.join(cwd, 'topol_Protein*.itp'))
    by_base = {os.path.basename(p): p for p in candidates}
    ordered = []
    top_path = os.path.join(cwd, 'topol.top')
    if os.path.exists(top_path):
        include_re = re.compile(r'^\s*#include\s+"([^"]*topol_Protein[^"/\\]*\.itp)"')
        with open(top_path, errors='replace') as f:
            for line in f:
                m = include_re.search(line)
                if not m:
                    continue
                base = os.path.basename(m.group(1))
                if base in by_base and by_base[base] not in ordered:
                    ordered.append(by_base[base])
    if len(ordered) == len(candidates) and ordered:
        return ordered
    if ordered:
        seen = set(ordered)
        ordered.extend(p for p in sorted(candidates, key=_natural_sort_key) if p not in seen)
        log.warning('[CA-FAR] Only %d/%d topol_Protein*.itp files were ordered from topol.top; appended remaining files by natural sort.', len(seen), len(candidates))
        return ordered
    return sorted(candidates, key=_natural_sort_key)

def _count_atoms_in_chain_itp(itp_path):
    try:
        with open(itp_path) as f:
            lines = f.readlines()
    except OSError:
        return 0
    in_atoms = False
    count = 0
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_atoms and count > 0:
                break
            continue
        if stripped.startswith(';'):
            continue
        if stripped.startswith('['):
            section = stripped.strip('[] \t').lower()
            if section == 'atoms':
                in_atoms = True
                continue
            else:
                if in_atoms:
                    break
                continue
        if in_atoms:
            count += 1
    return count


def _parse_gro_for_ca_far(gro, chain_atom_counts=None, cwd='.'):
    use_itp_boundaries = False
    if chain_atom_counts is None:
        chain_itps = get_chain_itp_files(cwd)
        if chain_itps:
            chain_atom_counts = [_count_atoms_in_chain_itp(p) for p in chain_itps]
            chain_atom_counts = [n for n in chain_atom_counts if n > 0]
            if chain_atom_counts:
                use_itp_boundaries = True
                log.info('[CA-FAR] Chain boundaries derived from %d topol_Protein*.itp '
                         'file(s): atoms per chain = %s',
                         len(chain_atom_counts), chain_atom_counts)
    else:
        use_itp_boundaries = bool(chain_atom_counts)

    lig_xyz = []
    chains = []
    current_chain = []
    current_chain_local = 0
    last_resid = None
    chain_idx = 0

    with open(gro) as f:
        lines = f.readlines()
    for global_serial, line in enumerate(lines[2:-1], start=1):
        if len(line) < 44:
            continue
        try:
            resid = int(line[0:5])
        except ValueError:
            continue
        resname = line[5:10].strip()
        atom    = line[10:15].strip()
        if _residue_is_solvent_or_ligand(resname):
            if resname == LIG_RESNAME and not is_hydrogen_atom_name(atom):
                try:
                    x = float(line[20:28]); y = float(line[28:36]); z = float(line[36:44])
                    lig_xyz.append((x, y, z))
                except ValueError:
                    pass
            if current_chain and not use_itp_boundaries:
                chains.append(current_chain)
                current_chain = []
                current_chain_local = 0
            last_resid = None
            continue
        if use_itp_boundaries:
            if chain_idx < len(chain_atom_counts):
                current_chain_local += 1
                if atom == 'CA':
                    try:
                        x = float(line[20:28]); y = float(line[28:36]); z = float(line[36:44])
                        current_chain.append((global_serial, current_chain_local, x, y, z))
                    except ValueError:
                        pass
                if current_chain_local >= chain_atom_counts[chain_idx]:
                    chains.append(current_chain)
                    current_chain = []
                    current_chain_local = 0
                    chain_idx += 1
            else:
                pass
        else:
            if last_resid is not None and resid < last_resid:
                if current_chain:
                    chains.append(current_chain)
                current_chain = []
                current_chain_local = 0
            last_resid = resid
            current_chain_local += 1
            if atom == 'CA':
                try:
                    x = float(line[20:28]); y = float(line[28:36]); z = float(line[36:44])
                    current_chain.append((global_serial, current_chain_local, x, y, z))
                except ValueError:
                    pass
    if current_chain:
        chains.append(current_chain)
    if use_itp_boundaries:
        log.info('[CA-FAR] Parsed %d chain(s) from .gro using itp boundaries '
                 '(expected %d).', len(chains), len(chain_atom_counts))
    return lig_xyz, chains


def select_far_calphas_per_chain(gro, cutoff_nm=DEFAULT_CA_FAR_CUTOFF_NM, cwd='.'):
    lig_xyz, chains = _parse_gro_for_ca_far(gro, cwd=cwd)
    if not lig_xyz:
        log.warning('[CA-FAR] No ligand (%s) heavy atoms found; falling back to '
                    'restraining ALL Cα atoms.', LIG_RESNAME)
    cutoff2 = cutoff_nm * cutoff_nm
    per_chain_indices = []
    total_selected = 0
    total_ca = 0
    for ch_idx, ch in enumerate(chains):
        selected = []
        for (_glob, local, x, y, z) in ch:
            total_ca += 1
            if not lig_xyz:
                selected.append(local)
                continue
            d2_min = min((x - lx)**2 + (y - ly)**2 + (z - lz)**2
                         for (lx, ly, lz) in lig_xyz)
            if d2_min > cutoff2:
                selected.append(local)
        per_chain_indices.append(selected)
        total_selected += len(selected)
        log.info('[CA-FAR] chain %d: %d / %d Cα atoms beyond %.2f nm from ligand',
                 ch_idx + 1, len(selected), len(ch), cutoff_nm)
    log.info('[CA-FAR] TOTAL: %d / %d Cα atoms selected (cutoff = %.2f nm)',
             total_selected, total_ca, cutoff_nm)
    return per_chain_indices, total_selected, total_ca


def _find_chain_itp_for_index(chain_idx, cwd='.'):
    candidates = get_chain_itp_files(cwd)
    if not candidates:
        return None
    if chain_idx >= len(candidates):
        return None
    return candidates[chain_idx]


def _chain_tag_from_itp(itp_path):
    base = os.path.basename(itp_path)
    m = re.match(r'topol_Protein_chain_([A-Za-z0-9]+)\.itp$', base)
    if m:
        return m.group(1)
    if base == 'topol_Protein.itp':
        return 'single'
    return os.path.splitext(base)[0]


def write_ca_far_posre_for_chain(out_path, local_ca_indices,
                                 fc=DEFAULT_CA_FAR_FC,
                                 cutoff_nm=DEFAULT_CA_FAR_CUTOFF_NM):
    fc_str = '{:.1f}'.format(float(fc))
    with open(out_path, 'w') as f:
        f.write('; Position restraints applied ONLY to Cα atoms farther than\n')
        f.write('; {:.2f} nm from any ligand heavy atom (Tham et al., Sci Rep 2024).\n'
                .format(cutoff_nm))
        f.write('; Activate from the .mdp file with: define = -DPOSRES_CA_FAR\n')
        f.write('; Force constant: {} kJ mol^-1 nm^-2 (per Cartesian dimension)\n'
                .format(fc_str))
        f.write('\n[ position_restraints ]\n')
        f.write(';  i funct       fcx        fcy        fcz\n')
        for local_serial in local_ca_indices:
            f.write('{:6d}     1  {:>10s} {:>10s} {:>10s}\n'
                    .format(local_serial, fc_str, fc_str, fc_str))


def inject_ca_far_posres_into_chain_itps(cwd='.', cutoff_nm=DEFAULT_CA_FAR_CUTOFF_NM):
    chain_itps = get_chain_itp_files(cwd)
    for itp in chain_itps:
        tag = _chain_tag_from_itp(itp)
        posre_name = 'posre_ca_far_{}.itp'.format(tag)
        with open(itp) as f:
            content = f.read()
        if 'POSRES_CA_FAR' in content:
            continue
        block = (
            '\n; Ligand-aware Cα position restraints '
            '(restrain Cα > {cut:.2f} nm from ligand)\n'
            '#ifdef POSRES_CA_FAR\n'
            '#include "{name}"\n'
            '#endif\n'
        ).format(cut=cutoff_nm, name=posre_name)
        if not content.endswith('\n'):
            content += '\n'
        with open(itp, 'w') as f:
            f.write(content + block)
        log.info('[CA-FAR] Injected POSRES_CA_FAR block into %s -> %s',
                 os.path.basename(itp), posre_name)


def setup_ligand_aware_ca_restraints(gro, cwd='.',
                                     cutoff_nm=DEFAULT_CA_FAR_CUTOFF_NM,
                                     fc=DEFAULT_CA_FAR_FC):
    chain_itps = get_chain_itp_files(cwd)
    if not chain_itps:
        log.warning('[CA-FAR] No topol_Protein*.itp files found in %s; '
                    'cannot write ligand-aware posre files.', cwd)
        return 0
    per_chain_indices, total_sel, total_ca = select_far_calphas_per_chain(
        gro, cutoff_nm=cutoff_nm, cwd=cwd)
    if len(per_chain_indices) != len(chain_itps):
        msg = ('[CA-FAR] FATAL: parsed {} chain(s) from {} but found {} '
               'topol_Protein*.itp file(s). Cannot pair safely.').format(
                   len(per_chain_indices), os.path.basename(gro), len(chain_itps))
        log.error(msg)
        raise RuntimeError(msg)
    for k, itp in enumerate(chain_itps):
        tag = _chain_tag_from_itp(itp)
        natoms_in_itp = _count_atoms_in_chain_itp(itp)
        indices = per_chain_indices[k]
        if indices:
            max_idx = max(indices)
            if max_idx > natoms_in_itp:
                msg = ('[CA-FAR] FATAL: chain {} (itp {}) — index {} > {}.'
                       ).format(tag, os.path.basename(itp), max_idx, natoms_in_itp)
                log.error(msg)
                raise RuntimeError(msg)
        out = os.path.join(cwd, 'posre_ca_far_{}.itp'.format(tag))
        write_ca_far_posre_for_chain(out, indices, fc=fc, cutoff_nm=cutoff_nm)
        log.info('[CA-FAR] Wrote %s with %d restraints (max_local_idx=%d, chain_size=%d)',
                 os.path.basename(out), len(indices),
                 max(indices) if indices else 0, natoms_in_itp)
    inject_ca_far_posres_into_chain_itps(cwd=cwd, cutoff_nm=cutoff_nm)
    return total_sel


def get_ligand_radius(gro, padding=0.2):
    coords = []
    with open(gro) as f:
        lines = f.readlines()
    for line in lines[2:-1]:
        if len(line) < 44: continue
        res  = line[5:10].strip()
        atom = line[10:15].strip().upper()
        if res != LIG_RESNAME: continue
        if is_hydrogen_atom_name(atom): continue
        try:
            x = float(line[20:28])
            y = float(line[28:36])
            z = float(line[36:44])
            coords.append((x, y, z))
        except ValueError: continue
    if not coords:
        log.warning('[LIG-RADIUS] Ligand coordinates could not be read; using the default value of 0.5 nm.')
        return 0.5
    cx = sum(c[0] for c in coords) / len(coords)
    cy = sum(c[1] for c in coords) / len(coords)
    cz = sum(c[2] for c in coords) / len(coords)
    rmax = max(
        math.sqrt((x-cx)**2 + (y-cy)**2 + (z-cz)**2)
        for x, y, z in coords
    )
    return rmax + padding


def compute_box_center(gro, vec, pull_dist, water_buf, min_box, margin,
                       spring_lag_margin=DEFAULT_SPRING_LAG_MARGIN,
                       lateral_margin=DEFAULT_LATERAL_MARGIN,
                       box_extra_margin=DEFAULT_BOX_EXTRA_MARGIN):
    if box_extra_margin < 0:
        raise ValueError('box_extra_margin must be non-negative.')
    vec = norm_vec(vec)
    effective_water_buf = water_buf + box_extra_margin
    coords = []
    with open(gro) as f: lines = f.readlines()
    for line in lines[2:-1]:
        if len(line) < 44:
            continue
        resname = line[5:10].strip()
        if is_solvent_or_ion_resname(resname):
            continue
        try: coords.append([float(line[20:28]), float(line[28:36]), float(line[36:44])])
        except ValueError: pass
    if not coords: raise RuntimeError('Coordinates could not be read.')
    ext = [max(c[i] for c in coords) - min(c[i] for c in coords) for i in range(3)]
    lig_radius = get_ligand_radius(gro)
    box, center = [], []
    for i in range(3):
        path_i         = abs(vec[i]) * pull_dist
        nonpull_margin = effective_water_buf + lig_radius + lateral_margin
        pull_margin    = (effective_water_buf + path_i + spring_lag_margin
                          + lig_radius + lateral_margin + margin)
        if abs(vec[i]) > 1e-8:
            val = max(ext[i] + nonpull_margin + pull_margin,
                      2.0 * (path_i + spring_lag_margin + lig_radius + lateral_margin + margin),
                      min_box)
        else:
            val = max(ext[i] + 2.0 * nonpull_margin,
                      2.0 * (lig_radius + lateral_margin + margin),
                      min_box)
        val = math.ceil(val / 0.5) * 0.5
        box.append(val)
        if   vec[i] > 1e-8:  center.append(nonpull_margin + ext[i] / 2.0)
        elif vec[i] < -1e-8: center.append(val - nonpull_margin - ext[i] / 2.0)
        else:                 center.append(val / 2.0)
    log.info('[BOX] %s nm', ['{:.2f}'.format(x) for x in box])
    log.info('[BOX-SAFETY] pull_dist           = %.2f nm', pull_dist)
    log.info('[BOX-SAFETY] ligand_radius       = %.2f nm', lig_radius)
    log.info('[BOX-SAFETY] water_buf           = %.2f nm', water_buf)
    log.info('[BOX-SAFETY] box_extra_margin    = %.2f nm', box_extra_margin)
    log.info('[BOX-SAFETY] effective_water_buf = %.2f nm', effective_water_buf)
    log.info('[BOX-SAFETY] spring_lag_margin   = %.2f nm', spring_lag_margin)
    log.info('[BOX-SAFETY] lateral_margin      = %.2f nm', lateral_margin)
    log.info('[BOX-SAFETY] halfbox_margin      = %.2f nm', margin)
    return (' '.join('{:.3f}'.format(x) for x in box),
            ' '.join('{:.3f}'.format(x) for x in center))


def check_halfbox(gro, vec, pull_dist, margin,
                  spring_lag_margin=DEFAULT_SPRING_LAG_MARGIN,
                  lateral_margin=DEFAULT_LATERAL_MARGIN):
    vec = norm_vec(vec)
    with open(gro) as f: lines = f.readlines()
    box = [float(x) for x in lines[-1].split()[:3]]
    lig_radius = get_ligand_radius(gro)
    ok = True
    for i, lbl in enumerate(['X','Y','Z']):
        required = (abs(vec[i]) * pull_dist
                    + spring_lag_margin
                    + lig_radius
                    + lateral_margin
                    + margin)
        half = box[i] / 2.0
        good = required < half; ok = ok and good
        log.info('[BOX-CHECK] %s: required=%.3f nm, L/2=%.3f nm -> %s',
                 lbl, required, half, 'OK' if good else 'FAIL')
    if not ok:
        log.error('[BOX-CHECK] Half-box validation failed. '
                  'Increase --water-buf, --halfbox-margin, or --lateral-margin.')
    return ok


# =============================================================================
# POST-PULL VISUALIZATION (Tham et al. 2024-style figures)
# =============================================================================
def _read_xvg(path):
    """Read a GROMACS .xvg file into an Nxk numpy array, skipping comments."""
    return read_xvg_table(path)


def _plot_force_work_disp(pullf_path, pullx_path, rate_nm_per_ps,
                          out_png, summary_dict, smooth_window_ps=20.0,
                          pos_col=1, force_col=1):
    """
    3-panel figure: Force(pN), Work(kcal/mol), Displacement(nm) vs Time(ns).

    Work is computed by SIGNED trapezoid integration of F * dx (same convention
    as compute_smd_work). This ensures the PNG figure and the CSV report agree.

    Fmax is reported as max(|smoothed_signed_force|) consistent with the CSV
    rupture force.
    """
    fdata = _read_xvg(pullf_path)
    xdata = _read_xvg(pullx_path)
    if fdata is None or xdata is None:
        log.warning('[PLOT] pullf.xvg or pullx.xvg missing; '
                    'force/work/disp plot skipped.')
        return
    if not validate_xvg_column(pullf_path, force_col, 'plot pull force'):
        return
    if fdata.shape[1] > 2:
        log.info('[PLOT] %s has %d numeric columns; using column %d as the pull force.',
                 pullf_path, fdata.shape[1], force_col)
    t_f       = fdata[:, 0]                          # ps
    F_kjmolnm = fdata[:, force_col]                  # kJ/mol/nm, SIGNED
    F_pN      = F_kjmolnm * KJMOLNM_TO_PN            # pN, SIGNED
    pullx_col = validate_pullx_coordinate_column(pullx_path, pos_col)
    if pullx_col is None:
        return
    t_x  = xdata[:, 0]
    pos  = xdata[:, pullx_col]
    disp = pos - pos[0]                              # nm (relative)

    # SIGNED trapezoid work, consistent with compute_smd_work. Interpolate
    # position onto force time grid first.
    pos_on_f = np.interp(t_f, t_x, pos)
    dx       = np.diff(pos_on_f)                     # SIGNED
    f_mid    = 0.5 * (F_kjmolnm[:-1] + F_kjmolnm[1:])
    work_increments = f_mid * dx
    # Prepend 0 so the array length matches t_f; cumulative signed work.
    work_kjmol = np.concatenate(([0.0], np.cumsum(work_increments)))
    work_kcal  = work_kjmol / 4.184

    # Fmax from smoothed |F|, skipping the initial transient.
    dt_ps = float(t_f[1] - t_f[0]) if len(t_f) > 1 else 1.0
    win_points = max(1, int(round(float(smooth_window_ps) / dt_ps)))
    F_smooth_signed = np.array(moving_average(list(F_kjmolnm), win_points))
    F_smooth_pN     = np.abs(F_smooth_signed) * KJMOLNM_TO_PN
    mask = t_f >= FMAX_INITIAL_SKIP_PS
    if mask.any():
        i_local = int(np.argmax(F_smooth_pN[mask]))
        global_idx = int(np.where(mask)[0][i_local])
    else:
        global_idx = int(np.argmax(F_smooth_pN))

    summary_dict['plot_fmax_pN']          = float(F_smooth_pN[global_idx])
    summary_dict['plot_t_fmax_ns']        = float(t_f[global_idx] / 1000.0)
    summary_dict['plot_work_total_kcal']  = float(work_kcal[-1])
    summary_dict['plot_disp_final_nm']    = float(disp[-1])
    summary_dict['plot_smooth_window_ps'] = float(smooth_window_ps)
    summary_dict['plot_force_column']     = int(force_col)

    fig, ax = plt.subplots(3, 1, figsize=(7, 9), sharex=True)
    ax[0].plot(t_f / 1000.0, F_pN, color='C2', lw=0.5, alpha=0.5, label='raw')
    ax[0].plot(t_f / 1000.0, np.abs(F_smooth_signed) * KJMOLNM_TO_PN,
               color='C3', lw=1.2, label='{:.1f} ps |smoothed|'.format(float(smooth_window_ps)))
    ax[0].plot(t_f[global_idx] / 1000.0, F_smooth_pN[global_idx], 'r*', ms=14,
               label='F$_{{max}}$ = {:.0f} pN'.format(F_smooth_pN[global_idx]))
    ax[0].axhline(0, color='k', lw=0.5)
    ax[0].set_ylabel('Force (pN)')
    ax[0].legend(loc='upper left', fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[0].set_title('Pulling force / work / displacement')

    ax[1].plot(t_f / 1000.0, work_kcal, color='C2', lw=1.5)
    ax[1].set_ylabel('Work (kcal/mol)')
    ax[1].grid(alpha=0.3)

    ax[2].plot(t_x / 1000.0, disp, color='C2', lw=1.5)
    ax[2].set_ylabel('Displacement (nm)')
    ax[2].set_xlabel('Time (ns)')
    ax[2].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    log.info('[PLOT] Wrote %s', os.path.basename(out_png))


def _plot_rmsd(protein_rmsd_path, ligand_rmsd_path, out_png, summary_dict):
    d_prot = _read_xvg(protein_rmsd_path)
    d_lig  = _read_xvg(ligand_rmsd_path)
    if d_prot is None or d_lig is None:
        log.warning('[PLOT] protein_rmsd.xvg or ligand RMSD missing; RMSD plot skipped.')
        return
    protein_final = float(d_prot[-1, 1])
    protein_max   = float(d_prot[:, 1].max())
    summary_dict['plot_rmsd_protein_final_nm']    = protein_final
    summary_dict['plot_rmsd_protein_max_nm']      = protein_max
    # Backward-compatible aliases retained for older summary parsers. The
    # measured group is Pro, not necessarily protein backbone.
    summary_dict['plot_rmsd_protein_bb_final_nm'] = protein_final
    summary_dict['plot_rmsd_protein_bb_max_nm']   = protein_max
    summary_dict['plot_rmsd_ligand_final_nm']     = float(d_lig[-1, 1])
    summary_dict['plot_rmsd_ligand_max_nm']       = float(d_lig[:, 1].max())
    fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax[0].plot(d_prot[:, 0], d_prot[:, 1], color='C0', lw=1.2)
    ax[0].set_ylabel('Protein RMSD, Pro group (nm)')
    ax[0].grid(alpha=0.3)
    ax[0].set_title('RMSD during pulling')
    ax[1].plot(d_lig[:, 0], d_lig[:, 1], color='C3', lw=1.2)
    ax[1].set_ylabel('Ligand RMSD (nm)')
    ax[1].set_xlabel('Time (ns)')
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    log.info('[PLOT] Wrote %s', os.path.basename(out_png))


def _plot_hbond_contact_vs_disp(hbond_path, contact_path, pullx_path,
                                out_png, summary_dict, pos_col=1):
    d_hb  = _read_xvg(hbond_path)
    d_cn  = _read_xvg(contact_path)
    d_x   = _read_xvg(pullx_path)
    if d_hb is None or d_cn is None or d_x is None:
        log.warning('[PLOT] hbond/contact/pullx missing; plot skipped.')
        return
    t_hb_ps = d_hb[:, 0] * 1000.0 if d_hb[-1, 0] < 100.0 else d_hb[:, 0]
    t_cn_ps = d_cn[:, 0] * 1000.0 if d_cn[-1, 0] < 100.0 else d_cn[:, 0]
    pullx_col = validate_pullx_coordinate_column(pullx_path, pos_col)
    if pullx_col is None:
        return
    t_x_ps  = d_x[:, 0]
    disp_x  = d_x[:, pullx_col] - d_x[0, pullx_col]
    disp_hb = np.interp(t_hb_ps, t_x_ps, disp_x)
    disp_cn = np.interp(t_cn_ps, t_x_ps, disp_x)
    fig, ax = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax[0].plot(disp_hb, d_hb[:, 1], color='C2', lw=1.0)
    ax[0].set_ylabel('# H-bonds (Pro-Lig)')
    ax[0].grid(alpha=0.3)
    ax[0].set_title('Interaction loss along pulling coordinate')
    ax[1].plot(disp_cn, d_cn[:, 1], color='C2', lw=1.0)
    ax[1].set_ylabel('# contacts (Pro-Lig)')
    ax[1].set_xlabel('Displacement (nm)')
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()
    log.info('[PLOT] Wrote %s', os.path.basename(out_png))


def write_pull_plots(args, summary_dict=None):
    if not _HAVE_MPL:
        log.info('[PLOT] matplotlib not available; skipping summary figures.')
        return
    if summary_dict is None:
        summary_dict = {}
    rate = float(getattr(args, 'rate', 0.001))
    try:
        _plot_force_work_disp('pullf.xvg', 'pullx.xvg', rate,
                              'pull_force_work_disp.png', summary_dict,
                              smooth_window_ps=getattr(args, 'smooth_window_ps', 20.0),
                              pos_col=getattr(args, 'pullx_column', 1),
                              force_col=getattr(args, 'force_column', 1))
    except Exception as exc:
        log.warning('[PLOT] force/work/disp failed: %s', exc)
    try:
        lig_rmsd = ('ligand_internal_rmsd.xvg'
                    if os.path.exists('ligand_internal_rmsd.xvg')
                    else 'ligand_proteinfit_rmsd.xvg')
        _plot_rmsd('protein_rmsd.xvg', lig_rmsd,
                   'pull_rmsd.png', summary_dict)
    except Exception as exc:
        log.warning('[PLOT] RMSD plot failed: %s', exc)
    try:
        _plot_hbond_contact_vs_disp(
            'ligand_protein_hbond.xvg', 'contacts.xvg', 'pullx.xvg',
            'pull_hbond_contact.png', summary_dict,
            pos_col=getattr(args, 'pullx_column', 1))
    except Exception as exc:
        log.warning('[PLOT] H-bond/contact plot failed: %s', exc)


# =============================================================================
# POST-PULL ANALYSIS: PBC CORRECTION BEFORE STRUCTURAL ANALYSIS
# =============================================================================
def post_pull_analysis(gmx, args):
    """
    Academically curated post-pull workflow:
      pull.xtc
        -> trjconv nojump          (pull_nojump.xtc)
        -> trjconv center/compact  (pull_nojump_center.xtc)
        -> mindist / contacts      (computed from pull_nojump_center.xtc)
        -> hbond                   (computed from pull_nojump_center.xtc)
        -> RMSD                    (computed from pull_nojump_center.xtc)
      pullf.xvg -> 20 ps smoothing of SIGNED force, then |.| for Fmax
      pullx.xvg + pullf.xvg -> SIGNED work integral
    """
    total_ps = args.nsteps * DT_PS
    hbond_cmd = get_hbond_command(gmx)

    # -- Step 1: PBC correction with nojump --------------------------------------
    log.info('[POST-PULL] Step 1/3: PBC nojump')
    ok = run('{} trjconv -s pull.tpr -f pull.xtc -n index.ndx '
             '-o pull_nojump.xtc -pbc nojump -center'.format(gmx),
             stdin_input=group_stdin('Pro', 'System'), label='trjconv nojump')
    if not ok:
        log.warning('[POST-PULL] nojump failed; raw pull.xtc will be used.')
        pbc_xtc = 'pull.xtc'
    else:
        # -- Step 2: center and compact trajectory -----------------------------------
        log.info('[POST-PULL] Step 2/3: PBC center and compact')
        ok2 = run('{} trjconv -s pull.tpr -f pull_nojump.xtc -n index.ndx '
                  '-o pull_nojump_center.xtc -pbc mol -center -ur compact'.format(gmx),
                  stdin_input=group_stdin('Pro', 'System'), label='trjconv center')
        pbc_xtc = 'pull_nojump_center.xtc' if ok2 else 'pull_nojump.xtc'
    log.info('[POST-PULL] Analyses will be performed using %s', pbc_xtc)

    # -- Step 3: Analyses using the PBC-corrected trajectory ---------------------
    log.info('[POST-PULL] Step 3/3: minimum distance and contacts')
    ok_mindist = run('{} mindist -s pull.tpr -f {} -n index.ndx '
                     '-od ligand_protein_mindist.xvg -on contacts.xvg -group'.format(gmx, pbc_xtc),
                     stdin_input=group_stdin('Pro', 'Lig'), label='mindist')
    if not ok_mindist:
        log.warning('[POST-PULL] Primary mindist/contact analysis failed; contact-loss metrics may be unavailable.')

    log.info('[POST-PULL] H-bonds')
    ok_hbond = False
    if hbond_cmd:
        ok_hbond = run('{} -s pull.tpr -f {} -n index.ndx '
                       '-num ligand_protein_hbond.xvg '
                       '-r {} -a {}'.format(hbond_cmd, pbc_xtc, args.hbond_distance_nm, args.hbond_angle_deg),
                       stdin_input=group_stdin('Pro', 'Lig'), label='hbond')
    else:
        log.warning('[POST-PULL] H-bond analysis skipped because no compatible legacy analyzer was found.')

    log.info('[POST-PULL] Ligand-pocket COM distance')
    pocket_result = run_pocket_com_analysis(gmx, args, pbc_xtc)
    log.info('[POST-PULL] Ligand-pocket minimum distance and contacts')
    pocket_contact_result = run_pocket_contact_analysis(gmx, args, pbc_xtc)
    contact_loss_xvg = pocket_contact_result.get('pocket_contact_source') or 'contacts.xvg'
    contact_loss_label = 'binding-pocket' if contact_loss_xvg == 'contacts_pocket.xvg' else 'whole-protein'
    log.info('[POST-PULL] Ligand-pocket H-bonds')
    pocket_hbond_result = run_pocket_hbond_analysis(gmx, args, pbc_xtc)
    hbond_loss_xvg = pocket_hbond_result.get('pocket_hbond_source') or 'ligand_protein_hbond.xvg'
    hbond_loss_label = 'binding-pocket' if hbond_loss_xvg == 'ligand_pocket_hbond.xvg' else 'whole-protein'

    log.info('[POST-PULL] Protein RMSD')
    ok_protein_rmsd = run('{} rms -s pull.tpr -f {} -n index.ndx '
                          '-o protein_rmsd.xvg -tu ns'.format(gmx, pbc_xtc),
                          stdin_input=group_stdin('Pro', 'Pro'), label='protein RMSD')

    log.info('[POST-PULL] Ligand internal RMSD (fit Lig, RMSD Lig)')
    ok_lig_internal = run('{} rms -s pull.tpr -f {} -n index.ndx '
        '-o ligand_internal_rmsd.xvg -tu ns'.format(gmx, pbc_xtc),
        stdin_input=group_stdin('Lig', 'Lig'), label='ligand internal RMSD')
    if ok_lig_internal and os.path.exists('ligand_internal_rmsd.xvg'):
        shutil.copyfile('ligand_internal_rmsd.xvg', 'ligand_rmsd.xvg')

    log.info('[POST-PULL] Ligand protein-fit RMSD (fit Pro, RMSD Lig)')
    ok_lig_proteinfit = run('{} rms -s pull.tpr -f {} -n index.ndx '
                            '-o ligand_proteinfit_rmsd.xvg -tu ns'.format(gmx, pbc_xtc),
                            stdin_input=group_stdin('Pro', 'Lig'), label='ligand protein-fit RMSD')

    # -- VMD trim -------------------------------------------------------------
    log.info('[POST-PULL] VMD trimmed trajectory')
    if args.auto_trim.upper() == 'YES':
        trim_end = estimate_trim_end_from_contacts(
            contacts_xvg=contact_loss_xvg,
            threshold=args.trim_contact_threshold,
            stable_window_ps=args.trim_stable_window_ps,
            extra_ps=args.trim_extra_ps,
            total_ps=total_ps)
    else:
        trim_end = min(args.trim_end_ps, total_ps)
    ok_trimmed = run('{} trjconv -s pull.tpr -f {} -n index.ndx '
                     '-o pull_center_trimmed.xtc -b 0 -e {:.1f}'.format(gmx, pbc_xtc, trim_end),
                     stdin_input=group_stdin('System'), label='trjconv trimmed')

    # -- Force smoothing -------------------------------------------------------
    log.info('[POST-PULL] Pull force smoothing')
    smooth_result = smooth_pullf('pullf.xvg', window_ps=args.smooth_window_ps,
                                  force_col=args.force_column)
    if not smooth_result:
        log.error('[POST-PULL] Pull-force smoothing failed or pullf.xvg is unavailable; post-pull analysis cannot produce rupture metrics.')
        return None

    # -- Additional metrics ------------------------------------------------------
    contact_loss_t = compute_contact_loss_time(
        contact_loss_xvg, threshold=args.contact_loss_threshold,
        stable_window_ps=args.stable_window_ps)
    whole_contact_loss_t = compute_contact_loss_time(
        'contacts.xvg', threshold=args.contact_loss_threshold,
        stable_window_ps=args.stable_window_ps)
    hbond_loss_t = compute_hbond_loss_time(
        hbond_loss_xvg, threshold=args.hbond_loss_threshold,
        stable_window_ps=args.stable_window_ps)
    whole_hbond_loss_t = compute_hbond_loss_time(
        'ligand_protein_hbond.xvg', threshold=args.hbond_loss_threshold,
        stable_window_ps=args.stable_window_ps)

    analysis_end_t = contact_loss_t + args.loss_extra_ps if contact_loss_t is not None else None

    # SIGNED work (Park-Schulten / Jarzynski convention).
    work_total_kJmol = compute_smd_work(
        'pullf.xvg', 'pullx.xvg',
        force_col=args.force_column, pos_col=args.pullx_column, t_end_ps=None)
    work_until_contact_kJmol = None
    if analysis_end_t is not None:
        work_until_contact_kJmol = compute_smd_work(
            'pullf.xvg', 'pullx.xvg',
            force_col=args.force_column, pos_col=args.pullx_column, t_end_ps=analysis_end_t)

    # Fmax over the full trajectory (smoothed)
    rupture_total = compute_smoothed_force_max(
        'pullf.xvg', window_ps=args.smooth_window_ps,
        force_col=args.force_column, t_end_ps=None)
    # Fmax up to the contact-loss window (smoothed)
    rupture_until_contact = None
    if analysis_end_t is not None:
        rupture_until_contact = compute_smoothed_force_max(
            'pullf.xvg', window_ps=args.smooth_window_ps,
            force_col=args.force_column, t_end_ps=analysis_end_t)

    if contact_loss_t is not None:
        log.info('[METRICS] %s contact-loss time : %.1f ps  (%.2f ns)',
                 contact_loss_label.capitalize(), contact_loss_t, contact_loss_t/1000)
    else:
        log.warning('[METRICS] %s contact-loss time : not detected.', contact_loss_label.capitalize())
    if whole_contact_loss_t is not None and contact_loss_xvg != 'contacts.xvg':
        log.info('[METRICS] Whole-protein contact-loss time : %.1f ps  (%.2f ns)',
                 whole_contact_loss_t, whole_contact_loss_t/1000)

    if hbond_loss_t is not None:
        log.info('[METRICS] %s H-bond loss time : %.1f ps  (%.2f ns)',
                 hbond_loss_label.capitalize(), hbond_loss_t, hbond_loss_t/1000)
    else:
        log.warning('[METRICS] %s H-bond loss time : not detected.', hbond_loss_label.capitalize())
    if whole_hbond_loss_t is not None and hbond_loss_xvg != 'ligand_protein_hbond.xvg':
        log.info('[METRICS] Whole-protein H-bond loss time : %.1f ps  (%.2f ns)',
                 whole_hbond_loss_t, whole_hbond_loss_t/1000)

    if work_total_kJmol is not None:
        log.info('[METRICS] Work total (signed)              : %.2f kJ/mol', work_total_kJmol)
    if work_until_contact_kJmol is not None:
        log.info('[METRICS] Work until contact-loss (signed) : %.2f kJ/mol', work_until_contact_kJmol)

    if rupture_total:
        log.info('[METRICS] |Fmax| total              : %.2f kJ/mol/nm = %.2f pN @ %.1f ps',
                 rupture_total['force_abs_kJmolnm'], rupture_total['force_abs_pN'], rupture_total['time_abs_ps'])
        log.info('[METRICS] signed Fmax total         : %.2f kJ/mol/nm = %.2f pN @ %.1f ps',
                 rupture_total['force_signed_kJmolnm'], rupture_total['force_signed_pN'],
                 rupture_total['time_signed_ps'])
    if rupture_until_contact:
        log.info('[METRICS] |Fmax| until contact-loss : %.2f kJ/mol/nm = %.2f pN @ %.1f ps',
                 rupture_until_contact['force_abs_kJmolnm'], rupture_until_contact['force_abs_pN'],
                 rupture_until_contact['time_abs_ps'])
        log.info('[METRICS] signed Fmax until contact-loss : %.2f kJ/mol/nm = %.2f pN @ %.1f ps',
                 rupture_until_contact['force_signed_kJmolnm'], rupture_until_contact['force_signed_pN'],
                 rupture_until_contact['time_signed_ps'])

    if smooth_result:
        post_pull_warnings = []
        if not ok_mindist:
            post_pull_warnings.append('mindist/contact analysis failed')
        if hbond_cmd and not ok_hbond:
            post_pull_warnings.append('whole-protein H-bond analysis failed')
        if not hbond_cmd:
            post_pull_warnings.append('compatible H-bond analyzer not found')
        if not ok_protein_rmsd:
            post_pull_warnings.append('protein RMSD failed')
        if not ok_lig_internal:
            post_pull_warnings.append('ligand internal RMSD failed')
        if not ok_lig_proteinfit:
            post_pull_warnings.append('ligand protein-fit RMSD failed')
        if not ok_trimmed:
            post_pull_warnings.append('trimmed trajectory generation failed')
        smooth_result['analysis_status'] = 'OK_WITH_WARNINGS' if post_pull_warnings else 'OK'
        smooth_result['post_pull_warnings'] = '; '.join(post_pull_warnings)
        smooth_result['post_pull_mindist_status'] = 'OK' if ok_mindist else 'FAILED'
        smooth_result['post_pull_hbond_status'] = ('OK' if ok_hbond else
                                                   'SKIPPED' if not hbond_cmd else 'FAILED')
        smooth_result['contact_loss_time_ps'] = contact_loss_t
        smooth_result['hbond_loss_time_ps']   = hbond_loss_t
        smooth_result['work_total_signed_kJmol']         = work_total_kJmol
        smooth_result['work_until_contact_signed_kJmol'] = work_until_contact_kJmol
        # Explicit absolute-value aliases for older downstream readers that
        # still expect *_abs_kJmol columns. Signed values above remain primary.
        smooth_result['work_total_abs_kJmol'] = (abs(work_total_kJmol)
                                                if work_total_kJmol is not None else None)
        smooth_result['work_until_contact_abs_kJmol'] = (abs(work_until_contact_kJmol)
                                                        if work_until_contact_kJmol is not None else None)
        if rupture_total:
            smooth_result['rupture_total_time_ps']            = rupture_total['time_abs_ps']
            smooth_result['rupture_total_force_kJmolnm']      = rupture_total['force_abs_kJmolnm']
            smooth_result['rupture_total_force_pN']           = rupture_total['force_abs_pN']
            smooth_result['rupture_total_signed_kJmolnm']     = rupture_total['force_signed_kJmolnm']
            smooth_result['rupture_total_signed_pN']          = rupture_total['force_signed_pN']
            smooth_result['rupture_total_signed_time_ps']     = rupture_total['time_signed_ps']
        if rupture_until_contact:
            smooth_result['rupture_until_contact_time_ps']         = rupture_until_contact['time_abs_ps']
            smooth_result['rupture_until_contact_force_kJmolnm']   = rupture_until_contact['force_abs_kJmolnm']
            smooth_result['rupture_until_contact_force_pN']        = rupture_until_contact['force_abs_pN']
            smooth_result['rupture_until_contact_signed_kJmolnm']  = rupture_until_contact['force_signed_kJmolnm']
            smooth_result['rupture_until_contact_signed_pN']       = rupture_until_contact['force_signed_pN']
            smooth_result['rupture_until_contact_signed_time_ps']  = rupture_until_contact['time_signed_ps']
        smooth_result['contact_loss_threshold'] = args.contact_loss_threshold
        smooth_result['hbond_loss_threshold']   = args.hbond_loss_threshold
        smooth_result['stable_window_ps']       = args.stable_window_ps
        smooth_result['hbond_distance_nm']      = args.hbond_distance_nm
        smooth_result['hbond_angle_deg']        = args.hbond_angle_deg
        smooth_result['contact_loss_source']    = contact_loss_xvg
        smooth_result['contact_loss_label']     = contact_loss_label
        smooth_result['hbond_loss_source']      = hbond_loss_xvg
        smooth_result['hbond_loss_label']       = hbond_loss_label
        smooth_result['whole_contact_loss_time_ps'] = whole_contact_loss_t
        smooth_result['whole_hbond_loss_time_ps']   = whole_hbond_loss_t
        smooth_result.update(pocket_result)
        smooth_result.update(pocket_contact_result)
        smooth_result.update(pocket_hbond_result)

    # Summary file
    if smooth_result:
        with open('pullf_rupture_force_summary.txt', 'w') as f:
            f.write('Rupture & Dissociation Summary\n')
            f.write('=' * 40 + '\n\n')
            f.write('METHODOLOGY\n')
            f.write('-----------\n')
            f.write('Analysis status: {}\n'.format(smooth_result.get('analysis_status', 'UNKNOWN')))
            if smooth_result.get('post_pull_warnings'):
                f.write('Analysis warnings: {}\n'.format(smooth_result['post_pull_warnings']))
            f.write('\n')
            f.write('Rupture force (Fmax) was defined as the maximum of the {:.1f} ps centered\n'.format(args.smooth_window_ps))
            f.write('moving-average of the SIGNED pulling force, with the absolute value taken\n')
            f.write('AFTER smoothing (to avoid rectifying thermal noise). Both |Fmax| and the\n')
            f.write('signed Fmax in the pull direction are reported. The first {:.1f} ps of the\n'.format(FMAX_INITIAL_SKIP_PS))
            f.write('trajectory is skipped to avoid the initial spring-loading transient.\n\n')
            f.write('Work was calculated by SIGNED trapezoid integration W = integral(F dx)\n')
            f.write('on the raw pullf.xvg / pullx.xvg (Park & Schulten 2004; Jarzynski 1997).\n\n')
            f.write('PRIMARY REPORTING METRIC\n')
            f.write('------------------------\n')
            if smooth_result.get('rupture_until_contact_force_kJmolnm') is not None:
                f.write('Rupture force until primary contact-loss: {:.3f} kJ/mol/nm = {:.3f} pN\n'.format(
                    smooth_result['rupture_until_contact_force_kJmolnm'],
                    smooth_result['rupture_until_contact_force_pN']))
                f.write('  signed Fmax (pull direction)  : {:.3f} kJ/mol/nm = {:.3f} pN\n'.format(
                    smooth_result['rupture_until_contact_signed_kJmolnm'],
                    smooth_result['rupture_until_contact_signed_pN']))
                f.write('Rupture time until primary contact-loss : {:.1f} ps\n'.format(
                    smooth_result['rupture_until_contact_time_ps']))
            else:
                f.write('Rupture force until primary contact-loss: N/A\n')
                f.write('Reason                           : primary contact-loss not detected\n')

            f.write('\nSECONDARY / DIAGNOSTIC METRIC\n')
            f.write('-----------------------------\n')
            f.write('Rupture force total trajectory  : {:.3f} kJ/mol/nm = {:.3f} pN\n'.format(
                smooth_result.get('rupture_total_force_kJmolnm', smooth_result['smooth_max_force_kJmolnm']),
                smooth_result.get('rupture_total_force_pN',      smooth_result['smooth_max_force_pN'])))
            if smooth_result.get('rupture_total_signed_kJmolnm') is not None:
                f.write('  signed Fmax total              : {:.3f} kJ/mol/nm = {:.3f} pN\n'.format(
                    smooth_result['rupture_total_signed_kJmolnm'],
                    smooth_result['rupture_total_signed_pN']))
            f.write('Rupture time total trajectory   : {:.1f} ps\n'.format(
                smooth_result.get('rupture_total_time_ps', smooth_result['smooth_max_time_ps'])))

            f.write('\nWORK (signed line integral)\n---------------------------\n')
            f.write('Work until primary contact-loss : {}\n'.format(
                '{:.2f} kJ/mol'.format(smooth_result['work_until_contact_signed_kJmol'])
                if smooth_result.get('work_until_contact_signed_kJmol') is not None else 'N/A'))
            f.write('Work total trajectory           : {}\n'.format(
                '{:.2f} kJ/mol'.format(smooth_result['work_total_signed_kJmol'])
                if smooth_result.get('work_total_signed_kJmol') is not None else 'N/A'))

            f.write('\nDISSOCIATION\n-------------\n')
            f.write('Primary contact-loss time       : {}\n'.format(
                '{:.1f} ps'.format(contact_loss_t) if contact_loss_t is not None else 'N/A'))
            f.write('Primary H-bond loss time        : {}\n'.format(
                '{:.1f} ps'.format(hbond_loss_t) if hbond_loss_t is not None else 'N/A'))
            if contact_loss_xvg != 'contacts.xvg':
                f.write('Whole-protein contact-loss time : {}\n'.format(
                    '{:.1f} ps'.format(whole_contact_loss_t) if whole_contact_loss_t is not None else 'N/A'))
            if hbond_loss_xvg != 'ligand_protein_hbond.xvg':
                f.write('Whole-protein H-bond loss time  : {}\n'.format(
                    '{:.1f} ps'.format(whole_hbond_loss_t) if whole_hbond_loss_t is not None else 'N/A'))
            f.write('Plateau                         : {}\n'.format(
                'YES' if smooth_result['plateau'] else 'NO'))

            f.write('\nTRAJECTORY\n----------\n')
            f.write('Analysis trajectory             : {}\n'.format(pbc_xtc))
            f.write('primary_contact_loss_source     : {}\n'.format(contact_loss_xvg))
            f.write('primary_contact_loss_definition : {}\n'.format(contact_loss_label))
            f.write('primary_hbond_loss_source       : {}\n'.format(hbond_loss_xvg))
            f.write('primary_hbond_loss_definition   : {}\n'.format(hbond_loss_label))
            f.write('smoothing_window_ps             : {:.1f} ps\n'.format(args.smooth_window_ps))
            f.write('fmax_initial_skip_ps            : {:.1f} ps\n'.format(FMAX_INITIAL_SKIP_PS))
            f.write('loss_extra_ps                   : {:.1f} ps\n'.format(args.loss_extra_ps))
            f.write('contact_loss_threshold          : {}\n'.format(args.contact_loss_threshold))
            f.write('hbond_loss_threshold            : {}\n'.format(args.hbond_loss_threshold))
            f.write('stable_window_ps                : {:.1f} ps\n'.format(args.stable_window_ps))
            f.write('hbond_distance_nm               : {:.3f} nm\n'.format(args.hbond_distance_nm))
            f.write('hbond_angle_deg                 : {:.1f} deg\n'.format(args.hbond_angle_deg))
            f.write('pocket_com_status               : {}\n'.format(pocket_result.get('pocket_com_status', 'NOT_RUN')))
            f.write('pocket_contact_status           : {}\n'.format(pocket_contact_result.get('pocket_contact_status', 'NOT_RUN')))
            f.write('pocket_hbond_status             : {}\n'.format(pocket_hbond_result.get('pocket_hbond_status', 'NOT_RUN')))

    files_expected = [
        'ligand_protein_mindist.xvg', 'contacts.xvg',
        'ligand_pocket_mindist.xvg', 'contacts_pocket.xvg',
        'ligand_protein_hbond.xvg', 'ligand_pocket_hbond.xvg',
        'protein_rmsd.xvg', 'ligand_rmsd.xvg',
        'ligand_internal_rmsd.xvg', 'ligand_proteinfit_rmsd.xvg',
        'pull_nojump.xtc', 'pull_nojump_center.xtc', 'pull_center_trimmed.xtc',
        'pocket.ndx', 'ligand_pocket_COMdist.xvg',
        'pullf_rupture_force_summary.txt',
    ]
    log.info('[POST-PULL] Output files:')
    for fn in files_expected:
        log.info('  %s %s', 'OK' if os.path.exists(fn) else 'MISSING', fn)

    # -- Summary figures (Tham et al. 2024-style) --------------------------------
    log.info('[POST-PULL] Summary figures')
    try:
        plot_summary = {}
        write_pull_plots(args, summary_dict=plot_summary)
        if isinstance(smooth_result, dict):
            smooth_result.update(plot_summary)
    except Exception as exc:
        log.warning('[POST-PULL] Plot generation failed (non-fatal): %s', exc)

    return smooth_result


def detect_protein_chains_from_pdb(pdb_path):
    """Return ordered protein chain identifiers from a PDB file.

    Only ATOM records whose residue names are not classified as ligand,
    solvent, or ion are used. This avoids counting crystallographic waters or
    metal ions as chains when constructing terminal-selection input for
    `gmx pdb2gmx -ter`.
    """
    chains = []
    seen = set()
    try:
        with open(pdb_path, errors='replace') as f:
            for line in f:
                if not line.startswith('ATOM'):
                    continue
                if len(line) < 22:
                    continue
                resname = line[17:20].strip()
                if is_nonprotein_resname(resname):
                    continue
                chain_id = line[21].strip() or '_'
                if chain_id not in seen:
                    seen.add(chain_id)
                    chains.append(chain_id)
    except OSError:
        return []
    return chains


def _normalize_pdb2gmx_ter_selections(raw_selections):
    """Normalize CLI terminal-selection tokens to a flat list of menu choices."""
    if raw_selections is None:
        return []
    if isinstance(raw_selections, str):
        raw_selections = [raw_selections]
    out = []
    for token in raw_selections:
        out.extend(x for x in re.split(r'[,	 ]+', str(token).strip()) if x)
    return out


def build_pdb2gmx_ter_input(args, protein_pdb_path):
    """Construct safe, chain-aware stdin for `gmx pdb2gmx -ter`.

    `pdb2gmx -ter` asks two terminal-type questions per protein chain
    (N-terminus and C-terminus). Older versions of this workflow used a fixed
    four-line input stream, which is unsafe for arbitrary chain counts and can
    silently assign terminal states to the wrong chain. Here the number of
    detected protein chains determines the expected number of answers.

    If `--pdb2gmx-ter-selections` is provided, those values are used exactly.
    Otherwise a conservative symmetric default of `0 0` per chain is generated
    and explicitly logged. Users who require ACE/NME or force-field-specific
    caps should inspect the local GROMACS terminal menu once and pass the exact
    choices via `--pdb2gmx-ter-selections`.
    """
    if args.cap.upper() != 'YES':
        return '', None

    chains = detect_protein_chains_from_pdb(protein_pdb_path)
    n_chains = len(chains) if chains else 1
    expected = 2 * n_chains
    selections = _normalize_pdb2gmx_ter_selections(args.pdb2gmx_ter_selections)

    if selections:
        if len(selections) != expected:
            raise RuntimeError(
                'pdb2gmx terminal selections do not match the detected chain count. '
                'Detected chains={} (n={}); expected {} selections, got {}: {}'.format(
                    ','.join(chains) if chains else 'UNKNOWN', n_chains,
                    expected, len(selections), selections))
        log.info('[PDB2GMX] Using user-provided terminal selections for chains %s: %s',
                 ','.join(chains) if chains else 'UNKNOWN', ' '.join(selections))
    else:
        selections = ['0', '0'] * n_chains
        log.warning('[PDB2GMX] --cap YES requested for %d detected protein chain(s) (%s), '
                    'but --pdb2gmx-ter-selections was not provided. Using conservative '
                    'symmetric default terminal selections: %s. Verify this menu once for '
                    'your GROMACS/force-field build if terminal capping is scientifically '
                    'important.',
                    n_chains, ','.join(chains) if chains else 'UNKNOWN',
                    ' '.join(selections))

    return '-ter', ('\n'.join(selections) + '\n').encode()


# =============================================================================
# PULL RESTART / OUTPUT HYGIENE
# =============================================================================
def backup_existing_pull_outputs(prefix='pull', extra_files=None):
    """Move stale pull outputs into a timestamped backup directory before a fresh pull.

    GROMACS checkpoint continuation is protocol-sensitive. When the user does
    not explicitly request --resume-pull, old pull outputs are backed up before
    regenerating pull.tpr and starting a fresh mdrun. This avoids accidental
    continuation from a checkpoint created with an older pull vector, spring
    constant, rate, nsteps, or topology.
    """
    candidates = [
        f'{prefix}.tpr', f'{prefix}.cpt', f'{prefix}_prev.cpt', f'{prefix}.xtc',
        f'{prefix}.trr', f'{prefix}.edr', f'{prefix}.log', f'{prefix}.gro',
        'pullf.xvg', 'pullx.xvg', 'pullf_prev.xvg', 'pullx_prev.xvg',
    ]
    if extra_files:
        candidates.extend(str(x) for x in extra_files)
    existing = [x for x in candidates if os.path.exists(x)]
    if not existing:
        return None
    backup_dir = 'pull_backup_' + datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(backup_dir, exist_ok=False)
    for path in existing:
        shutil.move(path, os.path.join(backup_dir, os.path.basename(path)))
    log.warning('[PULL] Existing pull outputs were moved to %s before a fresh pull: %s',
                backup_dir, ', '.join(existing))
    return backup_dir


# =============================================================================
# SINGLE-LIGAND, SINGLE-REPLICA WORKFLOW
# =============================================================================
def process_ligand(name, mol2_path, protein_path, args, global_vec, mdrun_flags):
    base_workdir = os.path.join(autosMD, '{}_str_files'.format(name))
    os.makedirs(base_workdir, exist_ok=True)
    all_analyses = []; all_ok = True
    cgenff_qc = {
        'cgenff_penalty_threshold': args.cgenff_penalty_threshold,
        'cgenff_penalty_count': 0,
        'cgenff_high_penalty_count': 0,
        'cgenff_max_penalty': None,
        'cgenff_penalty_status': 'NOT_RUN',
    }
    local_ff_dir = local_forcefield_dir_name(args)

    original_cwd = os.getcwd()
    try:
        for rep_idx in range(args.replicas):
            seed = -1 if args.replicas == 1 else get_replica_seed(rep_idx)
            repdir = os.path.join(base_workdir, 'rep{:02d}'.format(rep_idx+1)) if args.replicas > 1 else base_workdir
            os.makedirs(repdir, exist_ok=True)
            log_file = os.path.join(repdir, '{}_rep{:02d}.log'.format(name, rep_idx+1))
            global log; log = get_logger(log_file)
            log.info('\n%s', '='*70)
            log.info('LIGAND %s  |  REPLICA %d/%d  |  seed=%d', name, rep_idx+1, args.replicas, seed)
            log.info('WORKDIR: %s', repdir)
            log.info('%s', '='*70)
            os.chdir(repdir)

            if rep_idx == 0:
                copytree_clean(charmm, os.path.join(repdir, local_ff_dir))
                shutil.copy2(charmm2gmx, os.path.join(repdir, 'cgenff_charmm2gmx_py3_nx2.py'))
                shutil.copy2(mol2_path,  os.path.join(repdir, os.path.basename(mol2_path)))
                shutil.copy2(protein_path, os.path.join(repdir, '{}_protein.pdb'.format(name)))
                copy_need_files(repdir)
                write_ions_mdp(); write_em_mdp()

                log.info('\n[1/11] CGenFF')
                if not run('{} -b {} -l -f {}'.format(
                        shlex.quote(resolve_cgenff_executable(cGenFF)),
                        shlex.quote('{}.mol2'.format(name)),
                        shlex.quote('{}.str'.format(name))), label='cgenff'):
                    return False, []
                force_ligand_resname(name)

                log.info('\n[2/11] CHARMM to GROMACS')
                if not run('{py} cgenff_charmm2gmx_py3_nx2.py UNK {mol2} {strf} {ff}'.format(
                        py=shlex.quote(sys.executable),
                        mol2=shlex.quote('{}.mol2'.format(name)),
                        strf=shlex.quote('{}.str'.format(name)),
                        ff=shlex.quote(local_ff_dir)), label='cgenff2gmx'):
                    return False, []
                if not run('{} editconf -f unk_ini.pdb -o UNK.gro'.format(args.gmx), label='lig editconf'):
                    return False, []
                fix_unk_prm_dihedrals('unk.prm')

                if os.path.exists('unk.itp'):
                    with open('unk.itp') as f: itp_lines = f.readlines()
                    in_moltype = False; found_name = None; found_idx = None
                    for idx, line in enumerate(itp_lines):
                        s = line.strip()
                        if s.startswith('[') and 'moleculetype' in s.lower(): in_moltype = True; continue
                        if in_moltype:
                            if not s or s.startswith(';'): continue
                            if s.startswith('['): break
                            parts = s.split()
                            if parts: found_name = parts[0]; found_idx = idx; break
                    if found_name and found_name != LIG_RESNAME:
                        itp_lines[found_idx] = itp_lines[found_idx].replace(found_name, LIG_RESNAME, 1)
                        with open('unk.itp', 'w') as f: f.writelines(itp_lines)

                log.info('\n[2b/11] CGenFF penalty QC')
                penalty_files = [fn for fn in ['{}.str'.format(name), 'unk.itp', 'unk.prm'] if os.path.exists(fn)]
                all_penalties, high_penalties = summarize_cgenff_penalties(
                    penalty_files, threshold=args.cgenff_penalty_threshold)
                cgenff_qc = write_cgenff_penalty_report(
                    'cgenff_penalty_report.txt', all_penalties, high_penalties,
                    args.cgenff_penalty_threshold)
                if high_penalties:
                    log.warning('[CGENFF-QC] %d high-penalty parameter lines found; max penalty=%s',
                                len(high_penalties), _fmt_optional(cgenff_qc.get('cgenff_max_penalty'), '{:.2f}'))
                    for item in high_penalties[:10]:
                        log.warning('[CGENFF-QC] %s:%d penalty=%.2f | %s',
                                    item['file'], item['line_no'], item['penalty'], item['line'][:160])
                    if args.cgenff_penalty_action.upper() == 'STOP':
                        cgenff_qc['analysis_status'] = 'FAILED_CGENFF_PENALTY_QC'
                        return False, [cgenff_qc]
                else:
                    log.info('[CGENFF-QC] No penalty scores above %.2f were found.', args.cgenff_penalty_threshold)

                log.info('\n[3/11] Protein pdb2gmx')
                protein_new_pdb = '{}_protein_new.pdb'.format(name)
                if not run('{} editconf -f {}_protein.pdb -resnr 1 -o {}'.format(
                        args.gmx, shlex.quote(name), shlex.quote(protein_new_pdb)), label='editconf'):
                    return False, []
                chains = detect_protein_chains_from_pdb(protein_new_pdb)
                log.info('[PDB2GMX] Detected protein chain(s): %s',
                         ','.join(chains) if chains else 'UNKNOWN/SINGLE')
                ter_flag, pdb2gmx_in = build_pdb2gmx_ter_input(args, protein_new_pdb)
                pdb2gmx_cmd = '{} pdb2gmx -f {} -o {} -ignh -ff {} -water {} {}'.format(
                    args.gmx,
                    shlex.quote(protein_new_pdb),
                    shlex.quote('{}_protein.gro'.format(name)),
                    shlex.quote(args.ff_name),
                    shlex.quote(args.water_model),
                    ter_flag)
                if not run(pdb2gmx_cmd, stdin_input=pdb2gmx_in, label='pdb2gmx'):
                    return False, []

                log.info('\n[4/11] Complex assembly and topology preparation')
                build_complex_gro('{}_protein.gro'.format(name), 'UNK.gro', 'complex_new.gro')
                patch_topology('topol.top', 'topol_new.top')

                log.info('\n[5/11] Box definition and solvation')
                pull_dist = args.rate * args.nsteps * DT_PS
                box, center = compute_box_center(
                    'complex_new.gro', global_vec, pull_dist,
                    args.water_buf, args.min_box, args.halfbox_margin,
                    spring_lag_margin=args.spring_lag_margin,
                    lateral_margin=args.lateral_margin,
                    box_extra_margin=args.box_extra_margin
                )
                if not run('{} editconf -f complex_new.gro -o boxed.gro -box {} -center {}'.format(args.gmx, box, center), label='editconf box'):
                    return False, []
                if not run('{} solvate -cp boxed.gro -cs spc216.gro -p topol_new.top -o solvated.gro'.format(args.gmx), label='solvate'):
                    return False, []

                log.info('\n[6/11] Ions and index generation')
                if not run('{} grompp -f ions.mdp -c solvated.gro -p topol_new.top -o ions.tpr -maxwarn 2'.format(args.gmx), label='grompp ions'):
                    return False, []
                if not run('{} genion -s ions.tpr -o ionized.gro -p topol_new.top -pname NA -nname CL -neutral -conc {}'.format(args.gmx, args.salt), stdin_input=(args.water_group+'\n').encode(), label='genion'):
                    return False, []
                write_index('ionized.gro', 'index.ndx')

                n_far = setup_ligand_aware_ca_restraints(
                    'ionized.gro',
                    cwd='.',
                    cutoff_nm=args.ca_far_cutoff_nm,
                    fc=args.ca_far_fc,
                )
                if n_far == 0:
                    log.error('[CA-FAR] No far-Cα atoms were selected; aborting.')
                    return False, []

                log.info('\n[7/11] EM')
                if not run('{} grompp -f em.mdp -c ionized.gro -p topol_new.top -o em.tpr -maxwarn 2'.format(args.gmx), label='grompp em'):
                    return False, []
                if not run('{} mdrun -deffnm em -v {}'.format(args.gmx, mdrun_flags), label='mdrun em'):
                    return False, []
            else:
                src_dir = os.path.join(base_workdir, 'rep01') if args.replicas > 1 else base_workdir
                for pattern in ['topol_new.top','topol.top','index.ndx','em.gro','unk.prm',
                                'unk.itp','ionized.gro','solvated.gro','topol_*.itp',
                                'posre*.itp','posre_ca_far_*.itp',
                                '*.prm','*.str','cgenff_penalty_report.txt']:
                    for src in glob.glob(os.path.join(src_dir, pattern)):
                        dst = os.path.join(repdir, os.path.basename(src))
                        shutil.copy2(src, dst) if not os.path.isdir(src) else copytree_clean(src, dst)
                for d in [local_ff_dir]:
                    src = os.path.join(src_dir, d)
                    if os.path.isdir(src): copytree_clean(src, os.path.join(repdir, d))
                os.chdir(repdir)

            # -- NVT (per-replica seed) -------------------------------------------
            log.info('\n[8/11] Restrained NVT 1 ns (seed=%d)', seed)
            write_nvt_mdp('nvt.mdp', temp=args.temp, seed=seed)
            if not run('{} grompp -f nvt.mdp -c em.gro -r em.gro -p topol_new.top -n index.ndx -o nvt.tpr -maxwarn 2'.format(args.gmx), label='grompp nvt'):
                all_ok = False; all_analyses.append(None); continue
            if not run('{} mdrun -deffnm nvt {}'.format(args.gmx, mdrun_flags), label='mdrun nvt'):
                all_ok = False; all_analyses.append(None); continue
            energy_to_xvg(args.gmx, 'nvt.edr', 'nvt_temperature.xvg', b'Temperature\n\n')
            check_nvt_convergence('nvt_temperature.xvg')

            # -- NPT restrained ---------------------------------------------------
            log.info('\n[9/11] Restrained NPT 2 ns')
            write_npt_mdp('npt.mdp', temp=args.temp)
            if not run('{} grompp -f npt.mdp -c nvt.gro -r nvt.gro -t nvt.cpt -p topol_new.top -n index.ndx -o npt.tpr -maxwarn 2'.format(args.gmx), label='grompp npt'):
                all_ok = False; all_analyses.append(None); continue
            if not run('{} mdrun -deffnm npt {}'.format(args.gmx, mdrun_flags), label='mdrun npt'):
                all_ok = False; all_analyses.append(None); continue
            energy_to_xvg(args.gmx, 'npt.edr', 'npt_density.xvg', b'Density\n\n')
            check_npt_convergence('npt_density.xvg')

            # -- Unrestrained NPT equilibration: 2 ns -----------------------------------
            log.info('\n[10/11] Unrestrained NPT 2 ns')
            write_npt_unrestrained_mdp('npt_unrestrained.mdp', temp=args.temp)
            if not run('{} grompp -f npt_unrestrained.mdp -c npt.gro -t npt.cpt -p topol_new.top -n index.ndx -o npt_unrestrained.tpr -maxwarn 2'.format(args.gmx), label='grompp npt_unrestrained'):
                all_ok = False; all_analyses.append(None); continue
            if not run('{} mdrun -deffnm npt_unrestrained {}'.format(args.gmx, mdrun_flags), label='mdrun npt_unrestrained'):
                all_ok = False; all_analyses.append(None); continue
            energy_to_xvg(args.gmx, 'npt_unrestrained.edr', 'npt_unrestrained_density.xvg', b'Density\n\n')
            check_npt_convergence('npt_unrestrained_density.xvg')

            # -- Pull pre-flight quality control -----------------------------------
            log.info('\n[10b/11] Pull pre-flight QC: ligand equilibration RMSD')
            eq_qc, eq_ok = check_eq_ligand_rmsd(args.gmx, args)
            if not eq_ok:
                eq_qc.update(cgenff_qc)
                eq_qc['analysis_status'] = 'FAILED_EQ_RMSD_QC'
                all_ok = False; all_analyses.append(eq_qc); continue

            # -- Pull MD -----------------------------------------------------------
            log.info('\n[11/11] Pull MD %.0f ns  (rate=%.5f nm/ps  k=%.1f)', args.nsteps*DT_PS/1000, args.rate, args.k)
            pull_dist = args.rate * args.nsteps * DT_PS
            if not check_halfbox(
                'npt_unrestrained.gro', global_vec, pull_dist, args.halfbox_margin,
                spring_lag_margin=args.spring_lag_margin,
                lateral_margin=args.lateral_margin
            ):
                log.error('[ERROR] Half-box validation failed.'); all_ok = False; all_analyses.append(None); continue
            pro_pbc = get_middle_calpha('npt_unrestrained.gro')
            lig_pbc = get_lig_center_heavy('npt_unrestrained.gro')
            log.info('[PBCATOM] Pro=%d  Lig=%d', pro_pbc, lig_pbc)
            if pro_pbc <= 0:
                log.error('[PBCATOM] Protein C-alpha reference atom was not found; aborting pull setup.')
                all_ok = False; all_analyses.append(None); continue
            if lig_pbc <= 0:
                log.error('[PBCATOM] Ligand heavy-atom reference was not found for residue %s; aborting pull setup.', LIG_RESNAME)
                all_ok = False; all_analyses.append(None); continue
            write_pull_mdp('md_pull_new.mdp', global_vec, pro_pbc, lig_pbc,
                           args.temp, args.rate, args.nsteps, args.k)
            cpt_exists = os.path.exists('pull.cpt') and os.path.exists('pull.tpr')
            if args.resume_pull:
                if cpt_exists:
                    log.info('[RESTART] --resume-pull was requested; continuing from pull.cpt.')
                    ok = run('{} mdrun -deffnm pull -pf pullf.xvg -px pullx.xvg -v -cpi pull.cpt {}'.format(args.gmx, mdrun_flags), label='mdrun pull (restart)')
                else:
                    log.error('[RESTART] --resume-pull was requested, but pull.cpt and/or pull.tpr are missing.')
                    all_ok = False; all_analyses.append(None); continue
            else:
                if cpt_exists:
                    log.warning('[RESTART] Existing pull.cpt/pull.tpr detected, but checkpoint continuation is disabled by default. Use --resume-pull to continue an interrupted pull.')
                backup_existing_pull_outputs()
                if not run('{} grompp -f md_pull_new.mdp -c npt_unrestrained.gro -r npt_unrestrained.gro -t npt_unrestrained.cpt -p topol_new.top -n index.ndx -o pull.tpr -maxwarn 2'.format(args.gmx), label='grompp pull'):
                    all_ok = False; all_analyses.append(None); continue
                ok = run('{} mdrun -deffnm pull -pf pullf.xvg -px pullx.xvg -v {}'.format(args.gmx, mdrun_flags), label='mdrun pull')
            if not ok:
                all_ok = False; all_analyses.append(None); continue

            analysis = post_pull_analysis(args.gmx, args)
            if not analysis:
                failed_analysis = {}
                failed_analysis.update(cgenff_qc)
                failed_analysis.update(eq_qc)
                failed_analysis['analysis_status'] = 'FAILED_POST_PULL_ANALYSIS'
                all_ok = False
                all_analyses.append(failed_analysis)
                os.chdir(autosMD)
                continue
            analysis.update(cgenff_qc)
            analysis.update(eq_qc)
            analysis.setdefault('analysis_status', 'OK')
            all_analyses.append(analysis)
            os.chdir(autosMD)
    finally:
        try:
            os.chdir(original_cwd)
        except OSError:
            pass

    try:
        write_ligand_replica_consistency(base_workdir, name)
    except Exception as exc:
        log.warning('[REPLICA-QC] Could not write replica consistency summary for %s: %s', name, exc)
    return all_ok, all_analyses


# =============================================================================
# SUMMARY CSV: includes work, contact-loss, and hydrogen-bond-loss metrics
# =============================================================================
def write_summary_csv(summary, path, args):
    rows = []
    fields = [
        'ligand', 'status', 'replica',
        'spring_k', 'pull_rate', 'sim_time_ps', 'sim_time_ns', 'loss_extra_ps',
        'smooth_window_ps', 'fmax_initial_skip_ps',
        'contact_loss_threshold', 'hbond_loss_threshold', 'stable_window_ps',
        'hbond_distance_nm', 'hbond_angle_deg',
        'eq_qc_status', 'eq_rmsd_threshold_nm', 'eq_rmsd_final_nm',
        'eq_rmsd_last25_mean_nm', 'eq_rmsd_max_nm',
        'cgenff_penalty_status', 'cgenff_penalty_threshold',
        'cgenff_high_penalty_count', 'cgenff_max_penalty',
        'pocket_com_status', 'pocket_contact_status', 'pocket_hbond_status',
        'contact_loss_source', 'hbond_loss_source',
        'primary_rupture_time_ps',
        'primary_rupture_force_abs_kJmolnm',
        'primary_rupture_force_abs_pN',
        'primary_rupture_force_signed_kJmolnm',
        'primary_rupture_force_signed_pN',
        'primary_work_signed_kJmol',
        'total_rupture_time_ps',
        'total_rupture_force_abs_kJmolnm',
        'total_rupture_force_abs_pN',
        'total_rupture_force_signed_kJmolnm',
        'total_rupture_force_signed_pN',
        'total_work_signed_kJmol',
        'contact_loss_time_ps',
        'hbond_loss_time_ps',
        'whole_contact_loss_time_ps',
        'whole_hbond_loss_time_ps',
        'plateau',
        'last_pct_mean_kJmolnm',
        'last_pct_std_kJmolnm',
    ]
    protocol_meta = {
        'spring_k': args.k,
        'pull_rate': args.rate,
        'sim_time_ps': args.nsteps * DT_PS,
        'sim_time_ns': args.nsteps * DT_PS / 1000.0,
        'loss_extra_ps': args.loss_extra_ps,
        'smooth_window_ps': args.smooth_window_ps,
        'fmax_initial_skip_ps': FMAX_INITIAL_SKIP_PS,
        'contact_loss_threshold': args.contact_loss_threshold,
        'hbond_loss_threshold': args.hbond_loss_threshold,
        'stable_window_ps': args.stable_window_ps,
        'hbond_distance_nm': args.hbond_distance_nm,
        'hbond_angle_deg': args.hbond_angle_deg,
    }
    for name, status, analyses in summary:
        if not analyses:
            row = {'ligand': name, 'status': status}
            row.update(protocol_meta)
            row.update({f: '' for f in fields if f not in row})
            rows.append(row); continue
        for rep_idx, a in enumerate(analyses, start=1):
            row_status = a.get('analysis_status', status) if a else 'FAILED'
            row = {'ligand': name, 'status': row_status, 'replica': rep_idx}
            row.update(protocol_meta)
            if a:
                row.update({
                    'eq_qc_status': a.get('eq_qc_status', ''),
                    'eq_rmsd_threshold_nm': _fmt_optional(a.get('eq_rmsd_threshold_nm')),
                    'eq_rmsd_final_nm': _fmt_optional(a.get('eq_rmsd_final_nm')),
                    'eq_rmsd_last25_mean_nm': _fmt_optional(a.get('eq_rmsd_last25_mean_nm')),
                    'eq_rmsd_max_nm': _fmt_optional(a.get('eq_rmsd_max_nm')),
                    'cgenff_penalty_status': a.get('cgenff_penalty_status', ''),
                    'cgenff_penalty_threshold': _fmt_optional(a.get('cgenff_penalty_threshold')),
                    'cgenff_high_penalty_count': a.get('cgenff_high_penalty_count', ''),
                    'cgenff_max_penalty': _fmt_optional(a.get('cgenff_max_penalty')),
                    'pocket_com_status': a.get('pocket_com_status', ''),
                    'pocket_contact_status': a.get('pocket_contact_status', ''),
                    'pocket_hbond_status': a.get('pocket_hbond_status', ''),
                    'contact_loss_source': a.get('contact_loss_source', ''),
                    'hbond_loss_source': a.get('hbond_loss_source', ''),
                    'primary_rupture_time_ps':
                        '{:.3f}'.format(a['rupture_until_contact_time_ps'])
                        if a.get('rupture_until_contact_time_ps') is not None else 'N/A',
                    'primary_rupture_force_abs_kJmolnm':
                        '{:.3f}'.format(a['rupture_until_contact_force_kJmolnm'])
                        if a.get('rupture_until_contact_force_kJmolnm') is not None else 'N/A',
                    'primary_rupture_force_abs_pN':
                        '{:.3f}'.format(a['rupture_until_contact_force_pN'])
                        if a.get('rupture_until_contact_force_pN') is not None else 'N/A',
                    'primary_rupture_force_signed_kJmolnm':
                        '{:.3f}'.format(a['rupture_until_contact_signed_kJmolnm'])
                        if a.get('rupture_until_contact_signed_kJmolnm') is not None else 'N/A',
                    'primary_rupture_force_signed_pN':
                        '{:.3f}'.format(a['rupture_until_contact_signed_pN'])
                        if a.get('rupture_until_contact_signed_pN') is not None else 'N/A',
                    'primary_work_signed_kJmol':
                        '{:.2f}'.format(a['work_until_contact_signed_kJmol'])
                        if a.get('work_until_contact_signed_kJmol') is not None else 'N/A',
                    'total_rupture_time_ps':
                        '{:.3f}'.format(a.get('rupture_total_time_ps', a.get('smooth_max_time_ps')))
                        if a.get('rupture_total_time_ps', a.get('smooth_max_time_ps')) is not None else 'N/A',
                    'total_rupture_force_abs_kJmolnm':
                        '{:.3f}'.format(a.get('rupture_total_force_kJmolnm', a.get('smooth_max_force_kJmolnm')))
                        if a.get('rupture_total_force_kJmolnm', a.get('smooth_max_force_kJmolnm')) is not None else 'N/A',
                    'total_rupture_force_abs_pN':
                        '{:.3f}'.format(a.get('rupture_total_force_pN', a.get('smooth_max_force_pN')))
                        if a.get('rupture_total_force_pN', a.get('smooth_max_force_pN')) is not None else 'N/A',
                    'total_rupture_force_signed_kJmolnm':
                        '{:.3f}'.format(a.get('rupture_total_signed_kJmolnm', a.get('smooth_max_force_signed_kJmolnm')))
                        if a.get('rupture_total_signed_kJmolnm', a.get('smooth_max_force_signed_kJmolnm')) is not None else 'N/A',
                    'total_rupture_force_signed_pN':
                        '{:.3f}'.format(a.get('rupture_total_signed_pN', a.get('smooth_max_force_signed_pN')))
                        if a.get('rupture_total_signed_pN', a.get('smooth_max_force_signed_pN')) is not None else 'N/A',
                    'total_work_signed_kJmol':
                        '{:.2f}'.format(a['work_total_signed_kJmol'])
                        if a.get('work_total_signed_kJmol') is not None else 'N/A',
                    'contact_loss_time_ps':
                        '{:.1f}'.format(a['contact_loss_time_ps'])
                        if a.get('contact_loss_time_ps') is not None else 'N/A',
                    'hbond_loss_time_ps':
                        '{:.1f}'.format(a['hbond_loss_time_ps'])
                        if a.get('hbond_loss_time_ps') is not None else 'N/A',
                    'whole_contact_loss_time_ps':
                        '{:.1f}'.format(a['whole_contact_loss_time_ps'])
                        if a.get('whole_contact_loss_time_ps') is not None else 'N/A',
                    'whole_hbond_loss_time_ps':
                        '{:.1f}'.format(a['whole_hbond_loss_time_ps'])
                        if a.get('whole_hbond_loss_time_ps') is not None else 'N/A',
                    'plateau':               str(a.get('plateau', '')),
                    'last_pct_mean_kJmolnm': '{:.2f}'.format(a.get('last_pct_mean'))
                        if a.get('last_pct_mean') is not None else 'N/A',
                    'last_pct_std_kJmolnm':  '{:.2f}'.format(a.get('last_pct_std'))
                        if a.get('last_pct_std') is not None else 'N/A',
                })
            else:
                row.update({f: '' for f in fields if f not in row})
            rows.append(row)
    if not rows: return
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    log.info('[SUMMARY] %s was written.', path)


# =============================================================================
# CLI VALIDATION
# =============================================================================
def validate_cli_args(args):
    """Validate numeric CLI arguments before any expensive GROMACS work starts."""
    checks = [
        (args.replicas >= 1, '--replicas must be >= 1'),
        (args.nsteps > 0, '--nsteps must be > 0'),
        (args.rate > 0, '--rate must be > 0'),
        (args.k > 0, '--k must be > 0'),
        (args.salt >= 0, '--salt must be >= 0'),
        (args.temp > 0, '--temp must be > 0 K'),
        (args.water_buf >= 0, '--water-buf must be >= 0'),
        (args.min_box > 0, '--min-box must be > 0'),
        (args.halfbox_margin >= 0, '--halfbox-margin must be >= 0'),
        (args.box_extra_margin >= 0, '--box-extra-margin must be >= 0'),
        (args.spring_lag_margin >= 0, '--spring-lag-margin must be >= 0'),
        (args.lateral_margin >= 0, '--lateral-margin must be >= 0'),
        (args.loss_extra_ps >= 0, '--loss-extra-ps must be >= 0'),
        (args.contact_loss_threshold >= 0, '--contact-loss-threshold must be >= 0'),
        (args.hbond_loss_threshold >= 0, '--hbond-loss-threshold must be >= 0'),
        (args.stable_window_ps > 0, '--stable-window-ps must be > 0'),
        (args.hbond_distance_nm > 0, '--hbond-distance-nm must be > 0'),
        (args.hbond_angle_deg > 0, '--hbond-angle-deg must be > 0'),
        (args.eq_rmsd_threshold_nm > 0, '--eq-rmsd-threshold-nm must be > 0'),
        (args.cgenff_penalty_threshold >= 0, '--cgenff-penalty-threshold must be >= 0'),
        (args.pocket_cutoff_nm > 0, '--pocket-cutoff-nm must be > 0'),
        (args.ca_far_cutoff_nm >= 0, '--ca-far-cutoff-nm must be >= 0'),
        (args.ca_far_fc >= 0, '--ca-far-fc must be >= 0'),
        (args.smooth_window_ps > 0, '--smooth-window-ps must be > 0'),
        (args.force_column >= 1, '--force-column must be >= 1 because column 0 is time'),
        (args.pullx_column >= 1, '--pullx-column must be >= 1 because column 0 is time'),
        (args.trim_contact_threshold >= 0, '--trim-contact-threshold must be >= 0'),
        (args.trim_stable_window_ps > 0, '--trim-stable-window-ps must be > 0'),
        (args.trim_extra_ps >= 0, '--trim-extra-ps must be >= 0'),
        (args.trim_end_ps is None or args.trim_end_ps >= 0, '--trim-end-ps must be >= 0'),
        (args.ntmpi >= 1, '--ntmpi must be >= 1'),
        (args.ntomp >= 1, '--ntomp must be >= 1'),
    ]
    errors = [msg for ok, msg in checks if not ok]
    try:
        norm_vec(args.pull_vec)
    except Exception as exc:
        errors.append('--pull-vec must contain three finite values and must not be the zero vector: {}'.format(exc))
    if errors:
        for msg in errors:
            log.error('[ARGS] %s', msg)
        raise SystemExit('[ERROR] Invalid command-line arguments. See the log for details.')
    return True


# =============================================================================
# MAIN
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description='AutoSMD v2.4: chain-aware academically curated multi-replica SMD protocol')
    parser.add_argument('--base-dir',         default=BASE_DIR)
    parser.add_argument('--pdb-dir',          default=None)
    parser.add_argument('--protein-dir',      default=None)
    parser.add_argument('--need-dir',         default=None)
    parser.add_argument('--cgenff-dir',       default=cGenFF)
    parser.add_argument('--charmm-dir',       default=charmm)
    parser.add_argument('--charmm2gmx',       default=charmm2gmx)
    parser.add_argument('--gmx',              default='gmx')
    parser.add_argument('--ff-name',          default=None)
    parser.add_argument('--water-model',      default='tip3p')
    parser.add_argument('--temp',             type=float, default=DEFAULT_TEMP)
    parser.add_argument('--salt',             type=float, default=DEFAULT_SALT)
    parser.add_argument('--water-group',      default='SOL')
    parser.add_argument('--cap',              choices=['YES','NO'], default='NO',
                        help='Terminal capping for gmx pdb2gmx -ter. Default: NO. Set --cap YES only when you want terminal caps and have verified the terminal selections.')
    parser.add_argument('--pdb2gmx-ter-selections', nargs='*', default=None,
                        help='Explicit menu selections for gmx pdb2gmx -ter. Provide two integers per detected protein chain: N-terminus then C-terminus. Example for chains A and B: --pdb2gmx-ter-selections 0 0 0 0. Used only with --cap YES.')
    parser.add_argument('--rate',             type=float, default=DEFAULT_RATE)
    parser.add_argument('--nsteps',           type=int,   default=DEFAULT_NSTEPS_PULL)
    parser.add_argument('--k',                type=float, default=DEFAULT_K)
    parser.add_argument('--pull-vec',         nargs=3, type=float, default=DEFAULT_PULL_VEC)
    parser.add_argument('--global-vector-file', default=None)
    parser.add_argument('--water-buf',        type=float, default=DEFAULT_WATER_BUF)
    parser.add_argument('--min-box',          type=float, default=DEFAULT_MIN_BOX)
    parser.add_argument('--halfbox-margin',   type=float, default=DEFAULT_HALFBOX_MARGIN)
    parser.add_argument('--box-extra-margin', type=float, default=DEFAULT_BOX_EXTRA_MARGIN)
    parser.add_argument('--spring-lag-margin', type=float, default=DEFAULT_SPRING_LAG_MARGIN)
    parser.add_argument('--lateral-margin',    type=float, default=DEFAULT_LATERAL_MARGIN)
    parser.add_argument('--loss-extra-ps',     type=float, default=DEFAULT_LOSS_EXTRA_PS)
    parser.add_argument('--contact-loss-threshold', type=int, default=CONTACT_LOSS_THRESHOLD)
    parser.add_argument('--hbond-loss-threshold',   type=int, default=HBOND_LOSS_THRESHOLD)
    parser.add_argument('--stable-window-ps',       type=float, default=STABLE_WINDOW_PS)
    parser.add_argument('--hbond-distance-nm',      type=float, default=DEFAULT_HBOND_DISTANCE_NM)
    parser.add_argument('--hbond-angle-deg',        type=float, default=DEFAULT_HBOND_ANGLE_DEG)
    parser.add_argument('--eq-rmsd-threshold-nm',   type=float, default=DEFAULT_EQ_RMSD_THRESHOLD_NM)
    parser.add_argument('--eq-rmsd-action', choices=['STOP','WARN'], default='WARN')
    parser.add_argument('--cgenff-penalty-threshold', type=float, default=DEFAULT_CGENFF_PENALTY_THRESHOLD)
    parser.add_argument('--cgenff-penalty-action', choices=['WARN','STOP'], default='WARN')
    parser.add_argument('--pocket-cutoff-nm', type=float, default=DEFAULT_POCKET_CUTOFF_NM)
    parser.add_argument('--ca-far-cutoff-nm', type=float, default=DEFAULT_CA_FAR_CUTOFF_NM)
    parser.add_argument('--ca-far-fc', type=float, default=DEFAULT_CA_FAR_FC)
    parser.add_argument('--skip-pocket-analysis', action='store_true', default=False,
                        help='Skip all pocket-specific analyses: pocket COM distance, pocket contacts, and pocket H-bonds.')
    parser.add_argument('--skip-pocket-com', dest='skip_pocket_analysis', action='store_true',
                        help='Deprecated alias for --skip-pocket-analysis.')
    parser.add_argument('--reuse-global-vector', action='store_true', default=False,
                        help='If --pull-vec is provided and the global vector file already exists, keep the existing file instead of overwriting it.')
    parser.add_argument('--smooth-window-ps', type=float, default=20.0,
                        help='Centered moving-average window for Fmax detection (ps). '
                             'MUST be the same value for all ligands and replicas '
                             'when comparing rupture forces. Default: 20 ps '
                             '(approximately 0.02 nm displacement at v = 1 nm/ns).')
    parser.add_argument('--force-column',     type=int,   default=1)
    parser.add_argument('--pullx-column',     type=int,   default=1,
                        help='Column index in pullx.xvg to use as the pulling coordinate for signed work and displacement plots. Column 0 is time; default: 1.')
    parser.add_argument('--auto-trim',        choices=['YES','NO'], default='YES')
    parser.add_argument('--trim-contact-threshold', type=float, default=2.0)
    parser.add_argument('--trim-stable-window-ps',  type=float, default=500.0)
    parser.add_argument('--trim-extra-ps',          type=float, default=1000.0)
    parser.add_argument('--trim-end-ps',            type=float, default=None,
                        help='Manual trim end time in ps when --auto-trim NO. Default: nsteps * dt, so it follows --nsteps.')
    parser.add_argument('--replicas',         type=int,   default=3)
    parser.add_argument('--ntmpi',  type=int, default=1)
    parser.add_argument('--ntomp',  type=int, default=8)
    parser.add_argument('--no-gpu',           action='store_true', default=False)
    parser.add_argument('--force-restart',    action='store_true', default=False,
                        help='Deprecated compatibility flag. Fresh pull starts are already the default; use --resume-pull for checkpoint continuation.')
    parser.add_argument('--resume-pull',      action='store_true', default=False,
                        help='Continue an interrupted pull from pull.cpt/pull.tpr. Without this flag, stale pull outputs are backed up and a fresh pull.tpr is generated.')
    args = parser.parse_args()
    args.pull_vec_was_provided = any(
        a == '--pull-vec' or a.startswith('--pull-vec=') for a in sys.argv[1:]
    )
    if args.trim_end_ps is None:
        args.trim_end_ps = args.nsteps * DT_PS

    apply_path_config(args)
    validate_cli_args(args)
    master_log = os.path.join(BASE_DIR, 'autosmd_master_{}.log'.format(datetime.now().strftime('%Y%m%d_%H%M%S')))
    global log; log = get_logger(master_log)

    log.info('\n%s', '='*80)
    log.info('AutoSMD v2.4: chain-aware academically curated protocol (signed work + robust post-pull QC)')
    log.info('Started at : %s', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    log.info('PATHS: base=%s | pdb=%s | protein=%s | need=%s', BASE_DIR, autosMD, protein_pdb, sMD_need)
    log.info('TOOLS: cgenff=%s | charmm=%s | charmm2gmx=%s', cGenFF, charmm, charmm2gmx)
    validate_runtime_environment(args)
    log.info('global_vector_file=%s', args.global_vector_file)
    log.info('\n=== PROTOCOL ===')
    log.info('NVT 1 ns | restrained NPT 2 ns | unrestrained NPT 2 ns | SMD %.0f ns',
             args.nsteps*DT_PS/1000)
    log.info('Restraints (per Tham et al., Sci Rep 2024, PMC11076533):')
    log.info('  - NVT / restrained NPT : standard heavy-atom POSRES (pdb2gmx)')
    log.info('  - Unrestrained NPT     : none')
    log.info('  - Pull MD              : ligand-aware Cα only (POSRES_CA_FAR, '
             'cutoff=%.2f nm, fc=%.1f kJ/mol/nm^2)',
             args.ca_far_cutoff_nm, args.ca_far_fc)
    log.info('Pull: %.0f ns | rate=%.5f nm/ps | dx=%.2f nm | k=%.1f kJ/mol/nm^2',
             args.nsteps*DT_PS/1000, args.rate, args.rate*args.nsteps*DT_PS, args.k)
    log.info('Replicas: %d | ANALYSIS: using the PBC-corrected trajectory', args.replicas)
    log.info('Fmax method: %.1f ps centered moving-average on SIGNED force, then |.|; '
             'first %.0f ps skipped.', args.smooth_window_ps, FMAX_INITIAL_SKIP_PS)
    log.info('Work method: SIGNED trapezoid integral W = integral(F dx) on raw pullf/pullx '
             '(Park-Schulten / Jarzynski convention).')
    log.info('XVG columns: force-column=%d | pullx-column=%d',
             args.force_column, args.pullx_column)
    log.info('Box safety: water-buf=%.2f | box-extra=%.2f | effective-water-buf=%.2f | '
             'halfbox-margin=%.2f | spring-lag=%.2f | lateral=%.2f',
             args.water_buf, args.box_extra_margin, args.water_buf + args.box_extra_margin,
             args.halfbox_margin, args.spring_lag_margin, args.lateral_margin)
    log.info('Reporting: PRIMARY = Fmax/work until contact-loss + %.1f ps', args.loss_extra_ps)
    log.info('Thresholds: contact<=%d | hbond<=%d | stable_window=%.1f ps | hbond r=%.3f nm a=%.1f deg',
             args.contact_loss_threshold, args.hbond_loss_threshold, args.stable_window_ps,
             args.hbond_distance_nm, args.hbond_angle_deg)
    log.info('QC: eq_rmsd_threshold=%.3f nm action=%s | CGenFF penalty>%.1f action=%s',
             args.eq_rmsd_threshold_nm, args.eq_rmsd_action,
             args.cgenff_penalty_threshold, args.cgenff_penalty_action)
    log.info('%s', '='*80)

    gpu_flags   = '' if args.no_gpu else detect_gpu_flags(args.gmx)
    mdrun_flags = '{} -ntmpi {} -ntomp {} -pin on'.format(gpu_flags, args.ntmpi, args.ntomp).strip()
    os.makedirs(autosMD, exist_ok=True); os.chdir(autosMD)
    global_vec = load_or_create_global_vec(
        args.global_vector_file, args.pull_vec,
        cli_vec_was_provided=args.pull_vec_was_provided,
        overwrite=args.pull_vec_was_provided and not args.reuse_global_vector)
    mol2_files = sorted(glob.glob(os.path.join(autosMD, '*.mol2')))
    if not mol2_files: raise SystemExit('[ERROR] No .mol2 files were found in: {}'.format(autosMD))

    summary = []
    for mol2_path in mol2_files:
        name = os.path.splitext(os.path.basename(mol2_path))[0]
        protein_path = find_protein_for_ligand(name)
        if protein_path is None:
            log.error('[ERROR] Protein file was not found for ligand: %s', name); summary.append((name,'NO_PROTEIN',[])); continue
        log.info('\n%s\nLIGAND: %s\n%s', '='*80, name, '='*80)
        os.chdir(autosMD)
        try:
            ok, analyses = process_ligand(name, mol2_path, protein_path, args, global_vec, mdrun_flags)
        except Exception as exc:
            log.exception('[ERROR] %s: %s', name, exc); ok, analyses = False, []
        summary.append((name, 'OK' if ok else 'FAILED', analyses))

    os.chdir(autosMD)
    csv_path = os.path.join(autosMD, 'autosmd_summary.csv')
    write_summary_csv(summary, csv_path, args)

    log.info('\n%s\nSUMMARY\n%s', '='*80, '='*80)
    for name, status, analyses in summary:
        pN_vals = [
            a.get('rupture_until_contact_force_pN', a.get('smooth_max_force_pN'))
            for a in analyses
            if a and (a.get('rupture_until_contact_force_pN') is not None
                      or a.get('smooth_max_force_pN') is not None)
        ]
        if pN_vals:
            mean_pN = sum(pN_vals)/len(pN_vals)
            std_pN  = (sum((x-mean_pN)**2 for x in pN_vals)/len(pN_vals))**0.5
            log.info('%-40s  %s  n=%d  F=%.1f+/-%.1f pN', name, status, len(pN_vals), mean_pN, std_pN)
        else:
            log.info('%-40s  %s', name, status)
    log.info('CSV : %s', csv_path)
    log.info('Finished at: %s', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))


if __name__ == '__main__':
    main()

