# Zero Framework API Shell

> **Note:** This repository is an API-compatible pure-Python implementation of Google's [Pax](https://github.com/google/pax) and [Praxis](https://github.com/google/praxis) built on [ml-switcheroo-types](https://github.com/SamuelMarks/ml-switcheroo-types) (`v0.0.2`), [ml-switcheroo-ir](https://github.com/SamuelMarks/ml-switcheroo-ir) (`v0.0.12`), [ml-switcheroo-compiler](https://github.com/SamuelMarks/ml-switcheroo-compiler) (`v0.0.7`), `pydantic`, and the pure-Python `zero-{jax,chex,optax,orbax,grain}` ecosystem, with zero runtime `numpy` or native C/C++ execution dependencies.

# zero-pax

[![License](https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![CI](https://github.com/SamuelMarks/zero-pax/actions/workflows/ci.yml/badge.svg)](https://github.com/SamuelMarks/zero-pax/actions)
[![Test Coverage](https://img.shields.io/badge/test_coverage-100%25-brightgreen.svg)](https://github.com/SamuelMarks/zero-pax/actions)
[![Doc Coverage](https://img.shields.io/badge/doc_coverage-100%25-brightgreen.svg)](https://github.com/SamuelMarks/zero-pax/wiki)
[![API Compliance](https://img.shields.io/badge/api_compliance-100%25-brightgreen.svg)](#)

**Version:** 1.4.0

## Why this project exists

`zero-pax` is a foundational component of the **Abstract ML Machine Ecosystem**. The ecosystem solves the N-to-M translation problem in Machine Learning: instead of writing bespoke translators for every frontend framework (JAX, PyTorch, Keras, Pax) to every hardware target (WASM, WebGPU, TensorRT), computations are traced from N frontends into a strictly defined Intermediate Representation (`ml-switcheroo-ir`) and differentiated/compiled via `ml-switcheroo-compiler`.

`zero-pax` provides a **pure-Python implementation of the [Pax/Praxis](https://github.com/google/pax) (`v1.4.0`) API surface** backed by a Haskell-inspired algebraic typing spine and full `zero-*` ecosystem orchestration:
1. **108/108 Praxis Layers & Configurations (`zero_pax.praxis`)**: Certified against `ml-ecosystem-snapshots` `v0.0.11` (`pax_v1.4.0.json` via `ProvenSnapshot[EnvelopeAndHydratedPhase]` and `maxtext_v0.2.7.json` via `ProvenSnapshot[DeterministicSnapshotPhase]`), covering activations, normalizations, convolutions, attentions, embeddings, SSM/recurrent blocks, ResNets, ViTs, Conformers, and Transformers.
2. **Haskell-Inspired Algebraic Spine (`zero_pax._algebra`)**: Closed 12-variant `ZeroPaxDomainError` sum type with total `fold_zero_pax_error` elimination, refined `NewType` smart constructors with `Eq`/`Ord`/`HashableWitness` dictionaries, certified `ZERO_PAX_DIALECT_CONTRACT` (`Iso`/`Codec`/`RngWitness`), and phase-indexed `ProvenGraph[AcyclicSchemaShardingPhase]` -> `FrozenLogicalGraph` verification.
3. **End-to-End `zero-*` Ecosystem Integration (`zero_pax.praxis.{sharding,trees}`, `zero_pax.paxml`)**:
   - `zero-jax`: Mesh, `PartitionSpec`, `NamedSharding`, `checkpoint`/`remat`, `PyTree` parameter extraction/binding, `jit`, and `value_and_grad`.
   - `zero-chex`: Rank, shape, dtype, tree-structure, and finiteness assertions across training and checkpoint boundaries.
   - `zero-optax`: `PaxLearner` schedules, masked weight decay (`skip_lp_regularization`), gradient clipping, and optimizer chains (`adamw`, `adafactor`, `sgd`, `lion`).
   - `zero-orbax`: `PaxCheckpointManager` step retention/restoration and `export_pax_model` artifact export.
   - `zero-grain`: Deterministic `PaxGrainDataPipeline` batching, shuffling, sharding, and stateful iterator checkpointing inside `PaxTrainer`.

---

## Development & Verification

Provision the environment and run the full verification suite via `./setup_dev_env.sh --exec`:

```bash
./setup_dev_env.sh
./setup_dev_env.sh --exec ruff format --check src scripts tests
./setup_dev_env.sh --exec ruff check src scripts tests
./setup_dev_env.sh --exec mypy --strict src scripts tests
./setup_dev_env.sh --exec interrogate -c pyproject.toml -vv -f 100 src scripts tests
./setup_dev_env.sh --exec python3 scripts/check_docstrings.py src scripts tests
./setup_dev_env.sh --exec python3 scripts/lint_typing_and_hacks.py src scripts tests
./setup_dev_env.sh --exec python3 scripts/check_dependencies.py
./setup_dev_env.sh --exec python3 scripts/check_compliance.py
./setup_dev_env.sh --exec pytest --cov=src/zero_pax --cov=scripts --cov-branch --cov-report=json --cov-fail-under=100
./setup_dev_env.sh --exec python3 scripts/check_function_coverage.py coverage.json src/zero_pax scripts
```

---

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
