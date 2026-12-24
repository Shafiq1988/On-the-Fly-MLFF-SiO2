---
name: vasp-otf-mlff
description: Prepare, review, monitor and analyze fixed-cell VASP on-the-fly MLFF training MD, including Slurm jobs and periodic coordination. Use for ML_MODE=train, not pretrained inference or generic MACE deployment.
---

# VASP on-the-fly MLFF

Find the repository root two levels above this skill, or ask for the checkout if installed independently. Read its README for the Co reference and CLI. Use the user's inputs for other materials. Do not copy Co cutoffs, seeds, or PAW choices to other systems.

1. Establish scope and provenance. Identify the approved geometry, cell, site order, temperature, timestep, duration, electronic settings, executable and scheduler limits. Separate relaxation, smoke, production and retries. Check the job ledger and scheduler before writing; never submit without authorization.
2. If relaxing, verify normal termination, ionic convergence, final forces, SCF behavior and finite CONTCAR geometry. A job exit code is insufficient. Transfer only the cell and positions to a fresh MD POSCAR. Remove stale velocities for fresh thermal initialization. For the archived Co workflow the spin-polarized relaxation and non-spin MD are intentionally different.
3. Prepare one new directory per run with `python mlff.py prepare INPUT RUN` (add `--smoke` for 20 steps). The tool expects Direct coordinates, fixed-cell Γ-only plain PBE, non-spin MD and fresh training. Check the actual ensemble, composition and PAW variant yourself. Use licensed local potentials only. Confirm no prior ML_AB or ML_FF. Run `python mlff.py validate RUN --licensed`. Never publish potentials or credentials.
4. For authorized Slurm execution, use the README commands and adjust site resources. Record inputs, hashes, job ID, allocation and version. Check smoke results before production; start production from the approved geometry with a fresh database. Do not treat 20 steps as a force accuracy benchmark.
5. Inspect Slurm state, timestamps, stderr, OUTCAR, OSZICAR, REPORT and ML_LOGFILE together. Check initial temperature, drift, SCF limits, regression and reference updates. A buffered log alone does not establish a stall. If failed, preserve the directory, diagnose, and stop if the cause is unknown. Retry only with authorization and a documented correction. Do not reuse rejected attempts.
6. Run `python mlff.py check RUN` after completion. Inspect final structure and training errors separately. For an authorized continuation, use a separate directory and only a compatible, validated parent: copy CONTCAR with appropriate velocities and ML_ABN as ML_AB. Verify ensemble and restart settings against the installed VASP version. The bundled fresh-run validator intentionally rejects restarts.
7. Analyze validated XDATCAR using `python mlff.py analyze FILE --metal M --mm R1 --mo R2 --discard N --blocks B` with actual symbols and numeric arguments. Justify cutoffs from partial RDFs and test sensitivity. Report the retained window and block uncertainty. Distinguish geometric contacts from bonds, and within-run variation from independent replicas. Never infer transport or chemical bonding from coordination alone.
