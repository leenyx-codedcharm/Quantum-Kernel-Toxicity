# QM descriptor recovery report

Recovery targets were restricted to IDs in the original failure log and frozen coverage plan. The original successful descriptor table, failure log, coverage plan, manifest, and frozen splits were read-only inputs.

## Recovery method

- Preserve curated isomeric SMILES, connectivity, stereochemistry, and formal charge.
- Try original ETKDGv3 parameters first, followed by ETKDGv3 with 1200 iterations, ETKDGv3 random-coordinate starts with post-embedding stereochemistry checks, and ETKDGv2. Fallback stages use 1 stable seed per stage.
- Reject failed embeddings, changed specified stereochemistry, non-finite coordinates, and severe nonbonded heavy-atom overlaps. The overlap screen uses a 0.8 Å allowance against summed van der Waals radii after optimization and a 1.1 Å starting-geometry allowance before xTB, excluding atom pairs fewer than 4 graph bonds apart.
- Minimize with MMFF94s only when all parameters are supported; otherwise try UFF only when all UFF atom types are supported. Record non-convergence/unsupported types; a collision-free geometry may still proceed to xTB.
- Run GFN2-xTB using the original version, parameters, `--opt` setting, and curated formal charge. Verify optimized atom order, charge, stereochemistry, geometry, and descriptors.

## Results

- Audited failure records: 44
- Recovered descriptors: 42
- Unresolved recovery failures: 2
- Cumulative recovery runtime: 6197.19 seconds
- Full required coverage: no

## Coverage by frozen split and partition

| Split | Partition | Required | Covered | Missing | Complete |
|---|---|---:|---:|---:|---|
| scaffold_r0 | train_64 | 64 | 64 | 0 | yes |
| scaffold_r0 | train_128 | 128 | 128 | 0 | yes |
| scaffold_r0 | train_256 | 256 | 256 | 0 | yes |
| scaffold_r0 | train_512 | 512 | 512 | 0 | yes |
| scaffold_r0 | train_1024 | 1024 | 1023 | 1 | no |
| scaffold_r0 | val | 869 | 869 | 0 | yes |
| scaffold_r0 | test | 2165 | 2165 | 0 | yes |
| scaffold_r1 | train_64 | 64 | 64 | 0 | yes |
| scaffold_r1 | train_128 | 128 | 128 | 0 | yes |
| scaffold_r1 | train_256 | 256 | 256 | 0 | yes |
| scaffold_r1 | train_512 | 512 | 512 | 0 | yes |
| scaffold_r1 | train_1024 | 1024 | 1024 | 0 | yes |
| scaffold_r1 | val | 867 | 867 | 0 | yes |
| scaffold_r1 | test | 2166 | 2165 | 1 | no |
| scaffold_r2 | train_64 | 64 | 64 | 0 | yes |
| scaffold_r2 | train_128 | 128 | 128 | 0 | yes |
| scaffold_r2 | train_256 | 256 | 256 | 0 | yes |
| scaffold_r2 | train_512 | 512 | 512 | 0 | yes |
| scaffold_r2 | train_1024 | 1024 | 1024 | 0 | yes |
| scaffold_r2 | val | 867 | 867 | 0 | yes |
| scaffold_r2 | test | 2165 | 2164 | 1 | no |
| scaffold_r3 | train_64 | 64 | 64 | 0 | yes |
| scaffold_r3 | train_128 | 128 | 128 | 0 | yes |
| scaffold_r3 | train_256 | 256 | 256 | 0 | yes |
| scaffold_r3 | train_512 | 512 | 512 | 0 | yes |
| scaffold_r3 | train_1024 | 1024 | 1024 | 0 | yes |
| scaffold_r3 | val | 869 | 869 | 0 | yes |
| scaffold_r3 | test | 2165 | 2164 | 1 | no |
| scaffold_r4 | train_64 | 64 | 64 | 0 | yes |
| scaffold_r4 | train_128 | 128 | 128 | 0 | yes |
| scaffold_r4 | train_256 | 256 | 256 | 0 | yes |
| scaffold_r4 | train_512 | 512 | 512 | 0 | yes |
| scaffold_r4 | train_1024 | 1024 | 1024 | 0 | yes |
| scaffold_r4 | val | 863 | 863 | 0 | yes |
| scaffold_r4 | test | 2205 | 2204 | 1 | no |

## Exact unresolved molecule IDs

- `scaffold_r0/train_1024`: herg_karim_007362
- `scaffold_r1/test`: herg_karim_007362
- `scaffold_r2/test`: herg_karim_007362
- `scaffold_r3/test`: herg_karim_003270
- `scaffold_r4/test`: herg_karim_003270
