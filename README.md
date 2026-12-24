# On-the-fly MLFF for transition-metal-doped SiO₂

A reproducible workflow for **VASP on-the-fly machine-learning force-field training** in fixed-cell molecular dynamics. The single worked example is Co-doped SiO₂ at 300 K. Python tools prepare clean runs, check VASP outputs and compute periodic coordination statistics. The repository does not distribute VASP, PAW datasets, force fields or trajectories.

## Workflow

```mermaid
flowchart TD
    A[Approved geometry and PAW order] --> B[Fresh 20-step smoke test]
    B --> C{Initialization and training checks pass?}
    C -->|No| D[Preserve logs and diagnose]
    C -->|Yes| E[Fresh 20,000-step production]
    E --> F{Model uncertainty triggers a reference?}
    F -->|Yes| G[DFT energies, forces and stress; update MLFF]
    F -->|No| H[Use MLFF prediction]
    G --> I[Advance MD]
    H --> I
    I -->|More steps| F
    I -->|Finished| J[Check trajectory and training records]
    J --> K[Periodic contact statistics and block errors]
```

The smoke test is a workflow check, not a training source for production. VASP's [training mode](https://vasp.at/wiki/ML_MODE) uses uncertainty estimates to decide when to acquire new first-principles data. Not every step is a DFT calculation. A pretrained MACE inference run with fixed weights is different: evaluating a model during MD does not train it. No MACE results appear here.

## What was run

The project used VASP 6.6.1 on LUMI. The example contains 36 O, 18 Si and 18 Co atoms in a periodic cell. The preparation template used spin-polarized fixed-cell relaxation with initial Co moments of 3 μB, a 0.02 eV/Å force criterion and a standard VASP executable. See [the relaxation template](examples/co-300k/INCAR.relax). It is not a record of every retry or the final relaxation input.

| Production setting | Value |
|---|---|
| Electronic structure | PAW–PBE, O / Si / Co_pv, Γ only, non-spin-polarized, no Hubbard U or dispersion correction |
| SCF | 450 eV, Accurate, Normal, EDIFF 1e-5 eV, NELM 120, NELMIN 4, Gaussian smearing 0.05 eV |
| MD | IBRION 0, ISIF 2, SMASS 2, Nosé NVT, 300 K, 0.5 fs × 20,000 = 10 ps |
| Initialization | No velocity block; seed 30003 0 0 |
| MLFF | ML_LMLFF true, ML_MODE train, ML_ISTART 0, ML_MCONF and ML_MB 1500 each, ML_RCUT1 8 Å, ML_RCUT2 5 Å |
| Execution | vasp_gam, 1 node, 128 MPI ranks, 1 OpenMP thread, NCORE 8, small partition, 72 h limit |

The [MD INCAR](examples/co-300k/INCAR) uses the corrected production settings. The older local setup geometry did not match the production trajectory. The included [POSCAR](examples/co-300k/POSCAR) therefore reconstructs the archived first XDATCAR frame, with the cell precision retained in the saved snapshot. It matches that frame's coordinates but is **not** a byte-identical copy of the original optimized input. Use it as a starting point for a new run, not to claim exact trajectory replay. Spin treatment changes between relaxation and MD; the trajectory cannot establish magnetic behavior.

## Install and test

Python 3.10+ and NumPy 1.24–2.x are required. No VASP license is necessary for the offline checks. The optional package installation also installs the `sio2-mlff` command.

```bash
git clone https://github.com/Shafiq1988/On-the-Fly-MLFF-SiO2.git
cd On-the-Fly-MLFF-SiO2
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m unittest discover -s tests -v
python mlff.py validate examples/co-300k
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. For Codex, keep the checkout together and reference [the skill](skills/vasp-otf-mlff/SKILL.md) by path. If installing the skill separately, tell Codex where the checkout lives.

## Run on a licensed Slurm cluster

Use Bash from the repository root. Set the following variables in your own shell: `VASP_GAM` (absolute executable path), `PAW_ROOT` (licensed PAW-PBE library), `SLURM_ACCOUNT` (allocation), and optionally `VASP_ENV` (site environment script). Make the same Python environment available to compute nodes. Check partition, memory and rank placement against the site policy. Never enter private credentials or local paths into tracked files.

```bash
export MLFF_TOOL="$PWD/mlff.py" VASP_GAM
export VASP_ENV
python mlff.py prepare examples/co-300k runs/smoke --smoke
cat "$PAW_ROOT/O/POTCAR" "$PAW_ROOT/Si/POTCAR" "$PAW_ROOT/Co_pv/POTCAR" > runs/smoke/POTCAR
python mlff.py validate runs/smoke --licensed
sbatch --account="$SLURM_ACCOUNT" --time=02:00:00 --chdir="$PWD/runs/smoke" "$PWD/submit.sh"
```

Record the returned job ID. Use `squeue -j "$job"` and `sacct -j "$job" -o JobID,State,Elapsed,ExitCode,MaxRSS` after assigning the ID to `job`. Inspect the job's stderr, `OSZICAR`, `REPORT`, `OUTCAR` and `ML_LOGFILE`. Check for a sensible initial temperature, regression events, changing reference counts, and sustained progress. The status log can be buffered. Do not equate an empty queue with a successful calculation.

After normal completion, run `python mlff.py check runs/smoke`. The 300 K smoke checks require a first temperature of 150–450 K, mean of 210–390 K and range within 75–600 K. These are screening bounds, not equilibrium criteria. Review the log and output structure before proceeding.

```bash
python mlff.py prepare examples/co-300k runs/production
cp runs/smoke/POTCAR runs/production/POTCAR
python mlff.py validate runs/production --licensed
sbatch --account="$SLURM_ACCOUNT" --chdir="$PWD/runs/production" "$PWD/submit.sh"
```

The batch script checks inputs and records hashes before launch. It writes a completion marker only after the output checks. The checks cover termination, selected errors, NELM hits, temperature records, trajectory completeness, regression and model files. They do not prove accuracy. Review temperature statistics, force errors and physical stability independently. For a continuation, preserve the original run and use a new directory. Follow [CONTCAR restart guidance](https://vasp.at/wiki/CONTCAR) and copy only a compatible, validated parent’s ML_ABN to ML_AB. The fresh-run command rejects this deliberately.

## Reproduce the analysis

```bash
python mlff.py check runs/production
python mlff.py analyze runs/production/XDATCAR --metal Co --mm 2.88305 --mo 2.51 --discard 2000 --blocks 20
```

The [reference output](examples/co-300k/reference.json) was recomputed from the archived 20,000-frame trajectory and matched the previous analysis. The trajectory is not bundled. The example values are for that archive, not a guarantee for a new simulation. Frames 1–2,000 were excluded, leaving 9 ps. The code counts unique neighbors per Co atom under periodic boundaries, including skew cells, with strict distance cutoffs and no self contacts. The Co–Co cutoff is the smaller of the recorded RDF minimum (3.29 Å) and 1.15 × 2.507 Å. Co–O uses the recorded first minimum of 2.51 Å. The original RDF minima were obtained from pooled temperatures; this repository uses those values as inputs.

| Contact | Mean neighbors per Co | Block standard error |
|---|---:|---:|
| Co–Co | 2.5742 | 0.0142 |
| Co–O | 2.4154 | 0.0202 |

The uncertainty is the sample standard deviation of 20 consecutive 900-frame block means divided by √20. There is only one trajectory. These are geometric contacts, not electronic bond orders or proof of metallicity. Re-estimate cutoffs and verify sensitivity for new systems.

## Scope, licensing and citation

The [MIT license](LICENSE) covers the original workflow code and documentation. The example is research data, not a substitute for a VASP license. Obtain the executable and PAW files from authorized sources. Keep raw runs outside the repository. The ignore rules are a safeguard, not a security boundary: inspect staged content before every commit.

For scientific use, cite the repository and the relevant methods:

- R. Jinnouchi et al., *Phase Transitions of Hybrid Perovskites Simulated by Machine-Learning Force Fields Trained on the Fly with Bayesian Inference*, [Phys. Rev. Lett. 122, 225701 (2019)](https://doi.org/10.1103/PhysRevLett.122.225701).
- G. Kresse and J. Furthmüller, [Phys. Rev. B 54, 11169 (1996)](https://doi.org/10.1103/PhysRevB.54.11169).
- [VASP ML_MODE](https://vasp.at/wiki/ML_MODE), [SMASS](https://vasp.at/wiki/SMASS) and [LUMI batch jobs](https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/batch-job/).
