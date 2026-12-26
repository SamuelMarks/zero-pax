**Current Repository Context:** You are viewing the unified architecture documentation from within the `zero-pax` repository, an API-compatible frontend for [google/pax](https://github.com/google/pax) and [google/praxis](https://github.com/google/praxis).

# Abstract ML Machine Ecosystem Architecture

*Note: This architecture document is shared across all repositories in the `zero-*` and `ml-switcheroo-*` ecosystem to provide comprehensive technical context on how the frameworks interoperate.*

## The N-to-M Translation Problem

The Abstract ML Compiler ecosystem is designed to solve the $N \times M$ translation problem in Machine Learning. Instead of writing bespoke translators for every framework (JAX, PyTorch, Keras) to every target (WASM, WebGPU, TensorRT), we trace $N$ frontends into a strictly defined Intermediate Representation (IR), which is then consumed by $M$ backends.

This achieves a source-to-source and source-to-browser compilation pipeline utilizing **strictly zero external C/C++ execution dependencies** (relying solely on the Python Standard Library, `pydantic`, `ml-switcheroo-types` `v0.0.2`, `ml-switcheroo-ir` `v0.0.12`, `ml-switcheroo-compiler` `v0.0.7`, and the pure-Python `zero-{jax,chex,optax,orbax,grain}` ecosystem).

## Ecosystem Repository Taxonomy

The ecosystem is strictly hierarchical. Circular dependencies are forbidden. The repositories are organized into tiers:

```mermaid
graph TD
    subgraph Tier 1: Core Definitions
        IR[ml-switcheroo-ir]
    end

    subgraph Tier 2: Tracing & AD Engine
        COMP[ml-switcheroo-compiler]
    end

    subgraph Tier 3: Functional Foundation
        ZJ[zero-jax]
    end

    subgraph Tier 4: Neural Networks & Frontends
        ZF[zero-flax]
        ZP[zero-pytorch]
        ZK[zero-keras]
        ZT[zero-tensorflow]
        ZM[zero-mlx]
        ZPX[zero-pax]
        ZO[zero-optax]
        ZC[zero-chex]
        ZG[zero-grain]
        ZOB[zero-orbax]
    end

    subgraph Tier 5: Verification
        ZZ[zero-zoo]
    end

    COMP -->|Depends On| IR
    
    ZJ -->|Depends On| COMP
    ZO -->|Depends On| ZJ
    ZC -->|Depends On| COMP
    ZG -->|Depends On| COMP
    ZOB -->|Depends On| COMP
    ZJ -->|Depends On| ZC
    ZO -->|Depends On| ZC
    
    ZF -->|Depends On| ZJ
    ZF -->|Depends On| ZO
    ZF -->|Depends On| ZOB
    ZZ -.->|Tests| ZG
    ZP -->|Depends On| COMP
    ZK -->|Depends On| COMP
    ZT -->|Depends On| COMP
    ZM -->|Depends On| COMP
    ZPX -->|Depends On| COMP
    ZPX -->|Depends On| ZJ
    ZPX -->|Depends On| ZC
    ZPX -->|Depends On| ZO
    ZPX -->|Depends On| ZOB
    ZPX -->|Depends On| ZG
    
    ZZ -.->|Tests| ZF
    ZZ -.->|Tests| ZP
    ZZ -.->|Tests| ZK
    ZZ -.->|Tests| ZJ
```

### 1. `ml-switcheroo-ir` (Tier 1)
The universal, canonical dialect. Defines `LogicalNode` and `LogicalGraph`. Contains the schema validator enforcing ONNX spec compliance without requiring the heavy `onnx` pip package.

### 2. `ml-switcheroo-compiler` (Tier 2)
The computational heart. Implements:
* **TracerTape**: Uses `threading.local` for concurrent, thread-safe AOT tracing.
* **ProxyTensors**: Overloads Python math dunders to capture eager operations.
* **AD Engine (`compiler.grad`)**: Reverse-mode automatic differentiation, topological sorting, gradient accumulation, and exact mathematical VJPs.
* **Optimizations**: Static Shape Inference (matching Numpy broadcast logic), Dead Code Elimination (DCE), and Common Subexpression Elimination (CSE).

### 3. Frontends (`zero-*`) (Tiers 3 & 4)
* **`zero-jax`**: Mimics the JAX API (`jnp`, `lax`, `jit`, `grad`, `vmap`). Uses Pytree flattening to route state safely into the compiler tape.
* **`zero-chex`**: Typing and shape assertions (deeply integrated with `zero-optax` and `zero-jax`).
* **`zero-grain`**: Deterministic data loading and transformations.
* **`zero-orbax`**: Checkpoint loading (`.msgpack`/`tensorstore`) for PyTrees.
* **`zero-optax`**: Provides standard optimization schedules and gradient transformations matching Google's `optax`.
* **`zero-flax`**: Builds upon `zero-jax` to provide Neural Network layers (`Dense`, `Conv`, `Attention`) and `nnx` state functionalization.
* **`zero-pytorch`, `zero-keras`, `zero-tensorflow`, `zero-mlx`**: Mimic eager, object-oriented, and stateful semantics. They dynamically lift mutable states (like `nn.Parameter` or `tf.Variable`) into purely functional graph inputs/outputs via the compiler's internal `lift_state` pass.

### 4. `zero-zoo` (Tier 5)
The proving grounds. Contains identical architectural definitions (MLP, CNN, Micro-Transformer/NanoGPT) written across all frontends. Headless CI pipelines train these deterministically for 10 steps to assert `.allclose()` float-for-float equivalence ("Golden Seed" testing) across all simulated frameworks and final backend compilations.

---

## Compilation Pipeline & Data Flow

When a user executes code in any `zero-*` frontend, the framework delegates the logic to the backend pipeline, mapping high-level API calls down to executable WASM/WebGPU binary code.

```mermaid
sequenceDiagram
    participant User as zero-* Frontend API
    participant Compiler as ml-switcheroo-compiler
    participant IR as ml-switcheroo-ir
    participant Backend as onnx9000 (Export)

    User->>Compiler: Execute math (e.g., zero_torch.add)
    activate Compiler
    Compiler->>Compiler: Intercept via ProxyTensor
    Compiler->>Compiler: Calculate broadcast shapes (Numpy Rules)
    Compiler->>Compiler: Record to TracerTape
    Compiler-->>User: Return new ProxyTensor
    deactivate Compiler

    User->>Compiler: Trigger Compilation (.backward() / @jit)
    activate Compiler
    Compiler->>Compiler: compiler.grad() (Topological Sort & VJPs)
    Compiler->>Compiler: Optimizations (DCE, CSE, Constant Fold)
    Compiler->>Compiler: lift_state (Functionalize mutations)
    Compiler->>IR: Construct LogicalGraph & LogicalNodes
    deactivate Compiler
    
    IR->>Backend: Provide strict JSON Graph
    activate Backend
    Backend->>Backend: Static Arena Allocation (Memory Offsets)
    Backend->>Backend: Generate LEB128 WASM / WGSL Shaders
    Backend-->>User: Executable Browser Payload
    deactivate Backend
```

### Trace-to-AST Linking
To provide clear error messages and allow for framework-specific syntactic rewrites, the compiler dynamically links trace operations to the original Python syntax trees. Leveraging `inspect.currentframe()`, every `LogicalNode` emitted into the IR captures a `source_ast_ref` binding it back to the exact file path, line number, and AST ID in the user's source code.

---

## `zero-pax` Haskell-Inspired Algebraic Spine & `zero-*` Ecosystem Integration

Internally, `zero-pax` organizes its pure-Python implementation around an algebraic typing spine (`zero_pax._algebra`) while keeping the public `praxis` / `paxml` API 100% compatible with upstream `pax_v1.4.0`:

- **Closed Domain Error Algebra (`zero_pax._errors`, `zero_pax._algebra.errors`)**: All domain failures inhabit the 12-variant `ZeroPaxDomainError` union eliminated via total `fold_zero_pax_error` (`assert_never`) and projected at public API boundaries into the unified `ZeroPaxError` exception hierarchy (`ZeroPaxValueError`, `ZeroPaxTypeError`, `ZeroPaxKeyError`, `ZeroPaxIndexError`, `ZeroPaxRuntimeError`).
- **Refined `NewType` Identifiers (`zero_pax._algebra.identifiers`)**: Smart constructors (`CanonicalAxis`, `ValidatedShape`, `PositiveDim`, `NonNegativeStep`, `ProbabilityRate`, `LayerScopeName`) return `Result` / `Validation[NonEmpty[ZeroPaxDomainError], ...]` and carry explicit `Eq`, `Ord`, and `HashableWitness` dictionaries.
- **Compiler Dialect & Phase-Indexed Graph Proofs (`zero_pax._algebra.dialect`, `zero_pax._algebra.witnesses`)**: `ZERO_PAX_DIALECT_CONTRACT` certifies round-trip `Iso` and `Codec` laws (`verify_zero_pax_dialect_contract()`), `BASE_PARAMETER_PYTREE_TYPECLASS` registers `BaseParameter` with `ml-switcheroo-compiler` and `zero-jax`, and traced Praxis graphs advance through `ProvenGraph[AcyclicSortedPhase -> AcyclicAndSchemaPhase -> AcyclicSchemaShardingPhase]` into immutable `FrozenLogicalGraph` values.
- **Deep `zero-{jax,chex,optax,orbax,grain}` Integration (`zero_pax.praxis.{sharding,trees}`, `zero_pax.paxml`)**:
  - `zero-jax`: Mesh/PartitionSpec/NamedSharding lowering (`praxis/sharding.py`), `checkpoint`/`remat` autodiff policy resolution, `PyTree` parameter extraction/binding, and `jit`/`value_and_grad` differentiation (`praxis/trees.py`).
  - `zero-chex`: Shape, rank, finiteness, and tree structural/dtype invariants across forward, gradient, optimizer, and checkpoint boundaries.
  - `zero-optax`: `PaxLearner` learning-rate schedules (`constant`, `linear`, `exponential`, `warmup_cosine`), masked weight decay (`skip_lp_regularization`), gradient norm clipping, and optimizer chains (`adamw`, `adafactor`, `sgd`, `lion`).
  - `zero-orbax`: Step-managed `PaxCheckpointManager` (`PyTreeCheckpointHandler`, `JsonCheckpointHandler`, `GrainCheckpointHandler`) and `export_pax_model` (`ExportManager` / `JaxModule`).
  - `zero-grain`: Deterministic `PaxGrainDataPipeline` (`InMemoryDataSource`, `IndexSampler`, `Batch`, `DatasetIterator`) supporting exact mid-epoch checkpoint save and restore inside `PaxTrainer`.
