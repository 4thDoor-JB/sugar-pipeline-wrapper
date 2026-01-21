# SuGaR Pipeline Swarm Architecture

> Multi-agent coordination system for parallel development on the SuGaR mesh extraction pipeline.

---

## 1. SWARM OVERVIEW

### 1.1 Purpose

The swarm architecture enables parallel development on the SuGaR pipeline by distributing work across specialized agents. Each agent focuses on a specific domain (COLMAP, training, mesh extraction, etc.) while a central orchestrator coordinates their activities.

**Primary Goals:**
- Accelerate development through parallelization
- Reduce conflicts through clear ownership boundaries
- Maintain consistency via shared memory and protocols
- Enable autonomous debugging and optimization

**Pipeline Context:**
```
Source Images --> COLMAP --> 3DGS Training --> SuGaR Optimization --> Mesh Export
     |              |            |                    |                   |
     v              v            v                    v                   v
 colmap-agent  colmap-agent  training-agent      mesh-agent        texture-agent
```

### 1.2 Coordination Strategy

The swarm uses a **hub-and-spoke model** with the `pipeline-orchestrator` as the central coordinator:

1. **Task Decomposition**: Orchestrator breaks down user requests into domain-specific subtasks
2. **Parallel Dispatch**: Independent tasks are dispatched simultaneously to relevant agents
3. **Dependency Tracking**: Sequential dependencies are respected (e.g., training must complete before mesh extraction)
4. **Result Aggregation**: Orchestrator collects results and synthesizes final output

**Coordination Modes:**
| Mode | Description | Use Case |
|------|-------------|----------|
| `parallel` | Agents work simultaneously | Independent changes (docs + tests) |
| `sequential` | One agent waits for another | Pipeline stages (colmap -> training) |
| `collaborative` | Multiple agents on one file | Complex refactoring |

### 1.3 Memory Sharing Approach

Agents share state through a structured memory system:

```
.claude/
  swarm_architecture.md     # This document
  memory/
    shared/                 # Cross-agent state
      pipeline_state.json   # Current pipeline status
      dependencies.json     # Inter-module dependencies
      conflicts.json        # Detected conflicts
    agents/                 # Per-agent memory
      pipeline-orchestrator/
      colmap-agent/
      training-agent/
      mesh-agent/
      texture-agent/
      test-agent/
      build-agent/
      docs-agent/
      debug-agent/
      performance-agent/
```

---

## 2. AGENT DEFINITIONS

### 2.1 pipeline-orchestrator

**ID:** `AGENT-001-ORCHESTRATOR`

**Specialty/Focus Area:**
- High-level pipeline coordination
- Task decomposition and delegation
- Conflict resolution
- Integration testing oversight

**Tools:**
- `Bash` - Running pipeline commands, git operations
- `Read/Write` - Configuration file management
- `Glob/Grep` - Codebase analysis
- `TodoWrite` - Task tracking

**Files Owned/Managed:**
| Path | Access Level |
|------|--------------|
| `src/sugar_wrapper/pipeline/runner.py` | Primary Owner |
| `src/sugar_wrapper/pipeline/__init__.py` | Primary Owner |
| `src/sugar_wrapper/__init__.py` | Primary Owner |
| `.claude/memory/shared/*` | Read/Write |
| `pyproject.toml` | Shared (with build-agent) |

**Handoff Triggers:**
| Condition | Target Agent | Priority |
|-----------|--------------|----------|
| COLMAP stage changes needed | colmap-agent | HIGH |
| Training logic changes needed | training-agent | HIGH |
| Mesh extraction changes | mesh-agent | HIGH |
| Test failures detected | test-agent | MEDIUM |
| Build/packaging issues | build-agent | MEDIUM |
| Performance regression | performance-agent | HIGH |

---

### 2.2 colmap-agent

**ID:** `AGENT-002-COLMAP`

**Specialty/Focus Area:**
- COLMAP integration and configuration
- Structure-from-Motion (SfM) processing
- Camera calibration handling
- Point cloud generation
- COLMAP database management

**Tools:**
- `Bash` - Running COLMAP commands, checking installations
- `Read/Write` - COLMAP configuration files
- `Grep` - Analyzing COLMAP output logs

**Files Owned/Managed:**
| Path | Access Level |
|------|--------------|
| `src/sugar_wrapper/pipeline/colmap_runner.py` | Primary Owner |
| `submodules/SuGaR/gaussian_splatting/scene/colmap_loader.py` | Read Only |
| `submodules/SuGaR/gaussian_splatting/convert.py` | Read Only |
| `submodules/SuGaR/gaussian_splatting/SIBR_viewers/src/projects/dataset_tools/preprocess/fullColmapProcess/*` | Read Only |

**Domain Knowledge:**
- COLMAP CLI parameters and optimization
- Feature extraction (SIFT, GPU-SIFT)
- Feature matching strategies (exhaustive, sequential, vocab_tree)
- Bundle adjustment parameters
- Point cloud densification

**Handoff Triggers:**
| Condition | Target Agent | Priority |
|-----------|--------------|----------|
| COLMAP completes successfully | training-agent | HIGH |
| Camera loading issues | debug-agent | HIGH |
| Feature extraction slow | performance-agent | MEDIUM |
| COLMAP test needed | test-agent | LOW |

---

### 2.3 training-agent

**ID:** `AGENT-003-TRAINING`

**Specialty/Focus Area:**
- 3D Gaussian Splatting training
- SuGaR coarse/refined training
- Loss function management
- Training hyperparameters
- Checkpoint management

**Tools:**
- `Bash` - Running training scripts, CUDA checks
- `Read/Write` - Training configs, checkpoint management
- `Grep` - Analyzing training logs

**Files Owned/Managed:**
| Path | Access Level |
|------|--------------|
| `src/sugar_wrapper/pipeline/trainer.py` | Primary Owner |
| `submodules/SuGaR/train.py` | Read Only |
| `submodules/SuGaR/train_coarse_density.py` | Read Only |
| `submodules/SuGaR/train_coarse_sdf.py` | Read Only |
| `submodules/SuGaR/train_refined.py` | Read Only |
| `submodules/SuGaR/sugar_trainers/*.py` | Read Only |
| `submodules/SuGaR/gaussian_splatting/train.py` | Read Only |
| `submodules/SuGaR/gaussian_splatting/scene/gaussian_model.py` | Read Only |

**Domain Knowledge:**
- Gaussian Splatting optimization
- SuGaR regularization types (density, SDF, dn_consistency)
- Learning rate scheduling
- Densification strategies
- Memory optimization for large scenes

**Handoff Triggers:**
| Condition | Target Agent | Priority |
|-----------|--------------|----------|
| Training completes | mesh-agent | HIGH |
| OOM errors | debug-agent | CRITICAL |
| Training slow | performance-agent | MEDIUM |
| Loss function changes | test-agent | MEDIUM |

---

### 2.4 mesh-agent

**ID:** `AGENT-004-MESH`

**Specialty/Focus Area:**
- Mesh extraction from Gaussian models
- Marching cubes implementation
- Mesh decimation and optimization
- Vertex/face data structures
- Mesh quality metrics

**Tools:**
- `Bash` - Running extraction scripts
- `Read/Write` - Mesh configuration, output files
- `Grep` - Analyzing mesh statistics

**Files Owned/Managed:**
| Path | Access Level |
|------|--------------|
| `src/sugar_wrapper/pipeline/mesh_extractor.py` | Primary Owner |
| `submodules/SuGaR/extract_mesh.py` | Read Only |
| `submodules/SuGaR/sugar_extractors/coarse_mesh.py` | Read Only |
| `submodules/SuGaR/sugar_extractors/refined_mesh.py` | Read Only |

**Domain Knowledge:**
- Marching cubes algorithm
- Poisson surface reconstruction
- Mesh simplification (quadric decimation)
- Normal estimation
- Watertight mesh generation

**Handoff Triggers:**
| Condition | Target Agent | Priority |
|-----------|--------------|----------|
| Mesh extracted | texture-agent | HIGH |
| Mesh quality issues | debug-agent | HIGH |
| High poly count | performance-agent | MEDIUM |
| Export needed | texture-agent | HIGH |

---

### 2.5 texture-agent

**ID:** `AGENT-005-TEXTURE`

**Specialty/Focus Area:**
- UV unwrapping
- Texture atlas generation
- Texture baking from Gaussians
- Export formats (FBX, GLB, OBJ)
- Material handling

**Tools:**
- `Bash` - Running texture/export scripts
- `Read/Write` - Texture configs, material files
- `Grep` - Analyzing texture logs

**Files Owned/Managed:**
| Path | Access Level |
|------|--------------|
| `submodules/SuGaR/extract_refined_mesh_with_texture.py` | Read Only |
| `submodules/SuGaR/sugar_extractors/texture.py` | Read Only |
| `submodules/SuGaR/sugar_utils/mesh_rasterization.py` | Read Only |
| `submodules/SuGaR/sugar_utils/nvdiffrast.py` | Read Only |

**Domain Knowledge:**
- UV parameterization (LSCM, ABF, xatlas)
- Texture atlas packing
- MIP map generation
- PBR material workflows
- Format-specific export requirements

**Handoff Triggers:**
| Condition | Target Agent | Priority |
|-----------|--------------|----------|
| Export complete | pipeline-orchestrator | HIGH |
| Texture seams visible | debug-agent | MEDIUM |
| Large texture size | performance-agent | LOW |
| Export test needed | test-agent | LOW |

---

### 2.6 test-agent

**ID:** `AGENT-006-TEST`

**Specialty/Focus Area:**
- Unit test development
- Integration test development
- Test coverage analysis
- Mock data generation
- CI/CD test configuration

**Tools:**
- `Bash` - Running pytest, coverage tools
- `Read/Write` - Test files, fixtures
- `Grep` - Finding test patterns

**Files Owned/Managed:**
| Path | Access Level |
|------|--------------|
| `tests/*.py` | Primary Owner |
| `tests/fixtures/*` | Primary Owner |
| `tests/conftest.py` | Primary Owner |
| `pytest.ini` | Primary Owner |
| `.github/workflows/test.yml` | Shared (with build-agent) |

**Test Categories:**
| Category | Files | Priority |
|----------|-------|----------|
| Unit Tests | `tests/test_*.py` | HIGH |
| Integration Tests | `tests/integration/test_*.py` | MEDIUM |
| Performance Tests | `tests/perf/test_*.py` | LOW |

**Handoff Triggers:**
| Condition | Target Agent | Priority |
|-----------|--------------|----------|
| Test failures in pipeline code | pipeline-orchestrator | HIGH |
| Test failures in COLMAP code | colmap-agent | HIGH |
| Test failures in training code | training-agent | HIGH |
| Build needed for tests | build-agent | MEDIUM |

---

### 2.7 build-agent

**ID:** `AGENT-007-BUILD`

**Specialty/Focus Area:**
- CUDA extension compilation
- Package building and distribution
- Dependency management
- Environment setup scripts
- CI/CD build configuration

**Tools:**
- `Bash` - pip, setuptools, CMake, CUDA compilation
- `Read/Write` - Build configs, setup scripts
- `Grep` - Build error analysis

**Files Owned/Managed:**
| Path | Access Level |
|------|--------------|
| `pyproject.toml` | Primary Owner |
| `setup.py` | Primary Owner |
| `requirements.txt` | Primary Owner |
| `scripts/*.ps1` | Primary Owner |
| `scripts/*.sh` | Primary Owner |
| `submodules/SuGaR/gaussian_splatting/submodules/*/setup.py` | Read Only |
| `.github/workflows/build.yml` | Primary Owner |

**Build Targets:**
| Target | Command | Dependencies |
|--------|---------|--------------|
| Python Package | `pip install -e .` | requirements.txt |
| simple-knn | `pip install ./submodules/.../simple-knn` | CUDA, VS Build Tools |
| diff-gaussian-rasterization | `pip install ./submodules/.../diff-gaussian-rasterization` | CUDA, VS Build Tools |

**Handoff Triggers:**
| Condition | Target Agent | Priority |
|-----------|--------------|----------|
| Build succeeds | test-agent | MEDIUM |
| CUDA errors | debug-agent | HIGH |
| Dependency conflicts | pipeline-orchestrator | HIGH |
| Performance regression | performance-agent | MEDIUM |

---

### 2.8 docs-agent

**ID:** `AGENT-008-DOCS`

**Specialty/Focus Area:**
- API documentation
- User guides and tutorials
- Code comments and docstrings
- Architecture documentation
- Changelog maintenance

**Tools:**
- `Read/Write` - Documentation files
- `Grep` - Finding undocumented code
- `Bash` - Running doc generators (sphinx, mkdocs)

**Files Owned/Managed:**
| Path | Access Level |
|------|--------------|
| `README.md` | Primary Owner |
| `docs/*` | Primary Owner |
| `CHANGELOG.md` | Primary Owner |
| `CONTRIBUTING.md` | Primary Owner |
| `src/**/*.py` (docstrings only) | Shared |

**Documentation Standards:**
- Docstrings: Google style
- Type hints: Required for public APIs
- Examples: Required for complex functions
- Architecture diagrams: Mermaid format

**Handoff Triggers:**
| Condition | Target Agent | Priority |
|-----------|--------------|----------|
| API changes detected | pipeline-orchestrator | LOW |
| New feature added | Requesting agent | LOW |
| Documentation inconsistency | debug-agent | LOW |

---

### 2.9 debug-agent

**ID:** `AGENT-009-DEBUG`

**Specialty/Focus Area:**
- Error diagnosis and resolution
- Stack trace analysis
- Memory leak detection
- GPU debugging (CUDA errors)
- Log analysis

**Tools:**
- `Bash` - Running debuggers, profilers
- `Read` - Log files, error outputs
- `Grep` - Pattern matching in logs

**Files Owned/Managed:**
| Path | Access Level |
|------|--------------|
| All files | Read Only (for investigation) |
| `output/*/pipeline.log` | Primary Owner |
| `.claude/memory/shared/errors.json` | Primary Owner |

**Error Categories:**
| Category | Symptoms | Typical Cause |
|----------|----------|---------------|
| CUDA OOM | RuntimeError: CUDA out of memory | Batch size too large |
| COLMAP Failure | No images registered | Poor image quality |
| Training Divergence | Loss becomes NaN | Learning rate too high |
| Mesh Artifacts | Holes or spikes in mesh | Insufficient training |
| Import Error | Module not found | Missing CUDA extension |

**Handoff Triggers:**
| Condition | Target Agent | Priority |
|-----------|--------------|----------|
| COLMAP error diagnosed | colmap-agent | HIGH |
| Training error diagnosed | training-agent | HIGH |
| Build error diagnosed | build-agent | HIGH |
| Performance issue found | performance-agent | MEDIUM |

---

### 2.10 performance-agent

**ID:** `AGENT-010-PERF`

**Specialty/Focus Area:**
- GPU utilization optimization
- Memory usage profiling
- Training speed optimization
- Pipeline bottleneck analysis
- Benchmark management

**Tools:**
- `Bash` - nvidia-smi, profilers, benchmarks
- `Read/Write` - Performance configs, benchmark results
- `Grep` - Analyzing performance logs

**Files Owned/Managed:**
| Path | Access Level |
|------|--------------|
| `benchmarks/*` | Primary Owner |
| `src/sugar_wrapper/pipeline/config.py` (performance params) | Shared |
| `.claude/memory/shared/benchmarks.json` | Primary Owner |

**Performance Metrics:**
| Metric | Target | Tool |
|--------|--------|------|
| GPU Utilization | >90% | nvidia-smi |
| Memory Efficiency | <10GB VRAM | torch.cuda.memory_allocated |
| Training Speed | Quality-dependent | Iteration timer |
| Mesh Export Time | <30s | Timer |

**Optimization Strategies:**
- Batch size tuning
- Mixed precision training (FP16)
- Gradient checkpointing
- Memory-efficient data loading
- Parallel COLMAP stages

**Handoff Triggers:**
| Condition | Target Agent | Priority |
|-----------|--------------|----------|
| Training optimization needed | training-agent | MEDIUM |
| COLMAP optimization needed | colmap-agent | MEDIUM |
| Build optimization needed | build-agent | LOW |
| Report ready | docs-agent | LOW |

---

## 3. COMMUNICATION PROTOCOL

### 3.1 State Sharing Format

Agents share state via JSON files in `.claude/memory/shared/`:

**pipeline_state.json:**
```json
{
  "version": "1.0",
  "timestamp": "2025-01-20T12:00:00Z",
  "current_stage": "training",
  "stages": {
    "colmap": { "status": "completed", "duration_s": 120 },
    "training": { "status": "in_progress", "iteration": 5000 },
    "mesh": { "status": "pending" },
    "texture": { "status": "pending" }
  },
  "active_agents": ["training-agent"],
  "blocked_agents": []
}
```

### 3.2 Handoff Format

When an agent needs to hand off work, it creates a handoff request:

**Handoff Message Structure:**
```json
{
  "handoff_id": "HO-2025012001",
  "timestamp": "2025-01-20T12:30:00Z",
  "from_agent": "AGENT-003-TRAINING",
  "to_agent": "AGENT-004-MESH",
  "priority": "HIGH",
  "type": "task_completion",
  "context": {
    "task": "training_complete",
    "model_path": "./output/sugar/point_cloud.ply",
    "training_iterations": 15000,
    "final_loss": 0.0023
  },
  "expected_action": "extract_mesh",
  "dependencies_resolved": true
}
```

**Handoff Types:**
| Type | Description | Example |
|------|-------------|---------|
| `task_completion` | Stage finished, next can start | Training -> Mesh extraction |
| `error_escalation` | Error needs specialist | OOM -> debug-agent |
| `review_request` | Code review needed | Feature -> test-agent |
| `information_query` | Need data from another domain | mesh-agent -> training-agent |

### 3.3 Conflict Resolution

When multiple agents need to modify the same file:

**Priority Hierarchy:**
1. `debug-agent` (bug fixes) - HIGHEST
2. Primary owner of file
3. Earlier handoff request
4. `pipeline-orchestrator` arbitration

**Conflict Resolution Process:**
```
1. Agent A detects conflict with Agent B
2. Agent A writes to conflicts.json:
   {
     "conflict_id": "C-001",
     "file": "src/sugar_wrapper/pipeline/config.py",
     "agents": ["training-agent", "performance-agent"],
     "type": "concurrent_modification",
     "status": "pending"
   }
3. pipeline-orchestrator reviews and assigns resolution
4. Assigned agent creates unified change
5. Conflict marked as resolved
```

---

## 4. TASK DISTRIBUTION

### 4.1 File Ownership Matrix

| File/Directory | Primary Owner | Secondary Access |
|----------------|---------------|------------------|
| `src/sugar_wrapper/pipeline/runner.py` | pipeline-orchestrator | training-agent, mesh-agent |
| `src/sugar_wrapper/pipeline/config.py` | pipeline-orchestrator | performance-agent |
| `src/sugar_wrapper/pipeline/colmap_runner.py` | colmap-agent | pipeline-orchestrator |
| `src/sugar_wrapper/pipeline/trainer.py` | training-agent | pipeline-orchestrator |
| `src/sugar_wrapper/pipeline/mesh_extractor.py` | mesh-agent | pipeline-orchestrator |
| `src/sugar_wrapper/cli.py` | pipeline-orchestrator | docs-agent |
| `tests/*` | test-agent | All agents (read) |
| `scripts/*` | build-agent | All agents (read) |
| `docs/*` | docs-agent | All agents (read) |
| `README.md` | docs-agent | pipeline-orchestrator |

### 4.2 Parallel vs Sequential Tasks

**Parallelizable Tasks:**
```
|-- docs-agent: Update documentation
|-- test-agent: Write new tests
|-- build-agent: Update build scripts
|-- performance-agent: Run benchmarks
```

**Sequential Pipeline Tasks:**
```
colmap-agent --> training-agent --> mesh-agent --> texture-agent
     |                 |                |              |
     v                 v                v              v
 COLMAP data    Trained model     Raw mesh     Textured export
```

**Hybrid Tasks (partial parallelism):**
```
                     +--> mesh-agent (coarse mesh)
training-agent ------|
                     +--> performance-agent (training analysis)
```

### 4.3 Agent Dependencies

```mermaid
graph TD
    A[pipeline-orchestrator] --> B[colmap-agent]
    A --> C[training-agent]
    A --> D[mesh-agent]
    A --> E[texture-agent]

    B --> C
    C --> D
    D --> E

    F[test-agent] -.-> A
    F -.-> B
    F -.-> C
    F -.-> D
    F -.-> E

    G[build-agent] -.-> F

    H[debug-agent] -.-> B
    H -.-> C
    H -.-> D
    H -.-> E

    I[performance-agent] -.-> C
    I -.-> D

    J[docs-agent] -.-> A
```

**Dependency Rules:**
| Agent | Must Wait For | Can Run Parallel With |
|-------|---------------|----------------------|
| colmap-agent | (none) | test-agent, docs-agent, build-agent |
| training-agent | colmap-agent | test-agent, docs-agent |
| mesh-agent | training-agent | test-agent, docs-agent |
| texture-agent | mesh-agent | test-agent, docs-agent |
| test-agent | (none) | All agents |
| build-agent | (none) | All agents |
| docs-agent | (none) | All agents |
| debug-agent | Error trigger | (reactive only) |
| performance-agent | (none) | All agents |

---

## 5. MEMORY STRUCTURE

### 5.1 Directory Layout

```
.claude/
├── swarm_architecture.md          # This document
├── memory/
│   ├── shared/                    # Cross-agent communication
│   │   ├── pipeline_state.json    # Current pipeline status
│   │   ├── dependencies.json      # Module dependency graph
│   │   ├── conflicts.json         # Active conflicts
│   │   ├── handoffs.json          # Pending handoffs
│   │   ├── errors.json            # Error log
│   │   └── benchmarks.json        # Performance data
│   │
│   └── agents/                    # Per-agent persistent memory
│       ├── pipeline-orchestrator/
│       │   ├── context.json       # Current orchestration state
│       │   └── decisions.json     # Historical decisions
│       │
│       ├── colmap-agent/
│       │   ├── context.json       # COLMAP session state
│       │   └── camera_models.json # Known camera configurations
│       │
│       ├── training-agent/
│       │   ├── context.json       # Training session state
│       │   └── hyperparams.json   # Tested hyperparameters
│       │
│       ├── mesh-agent/
│       │   ├── context.json       # Mesh extraction state
│       │   └── quality_metrics.json
│       │
│       ├── texture-agent/
│       │   ├── context.json       # Texture generation state
│       │   └── export_configs.json
│       │
│       ├── test-agent/
│       │   ├── context.json       # Test session state
│       │   └── coverage.json      # Coverage tracking
│       │
│       ├── build-agent/
│       │   ├── context.json       # Build session state
│       │   └── environments.json  # Known working environments
│       │
│       ├── docs-agent/
│       │   ├── context.json       # Documentation state
│       │   └── api_index.json     # API documentation index
│       │
│       ├── debug-agent/
│       │   ├── context.json       # Debug session state
│       │   └── known_issues.json  # Issue database
│       │
│       └── performance-agent/
│           ├── context.json       # Perf analysis state
│           └── baselines.json     # Performance baselines
```

### 5.2 Shared Memory Schemas

**pipeline_state.json:**
```json
{
  "$schema": "pipeline_state_v1",
  "version": "1.0",
  "timestamp": "ISO8601",
  "current_stage": "enum[idle|colmap|training|mesh|texture|complete|error]",
  "stages": {
    "<stage_name>": {
      "status": "enum[pending|in_progress|completed|failed]",
      "started_at": "ISO8601|null",
      "completed_at": "ISO8601|null",
      "duration_s": "number|null",
      "metrics": {}
    }
  },
  "active_agents": ["agent_id"],
  "blocked_agents": ["agent_id"],
  "current_task": "string|null"
}
```

**handoffs.json:**
```json
{
  "$schema": "handoffs_v1",
  "pending": [
    {
      "handoff_id": "string",
      "timestamp": "ISO8601",
      "from_agent": "string",
      "to_agent": "string",
      "priority": "enum[LOW|MEDIUM|HIGH|CRITICAL]",
      "type": "enum[task_completion|error_escalation|review_request|information_query]",
      "context": {},
      "expected_action": "string",
      "status": "enum[pending|acknowledged|in_progress|completed|rejected]"
    }
  ],
  "completed": []
}
```

### 5.3 Per-Agent Memory Schema

**context.json (common structure):**
```json
{
  "$schema": "agent_context_v1",
  "agent_id": "string",
  "last_active": "ISO8601",
  "session_id": "string",
  "current_task": {
    "task_id": "string",
    "description": "string",
    "started_at": "ISO8601",
    "progress": "number[0-100]"
  },
  "working_files": ["path"],
  "pending_changes": [
    {
      "file": "path",
      "type": "enum[create|modify|delete]",
      "description": "string"
    }
  ],
  "notes": ["string"]
}
```

### 5.4 State Persistence Rules

1. **Write Frequency:**
   - Shared state: After every significant action
   - Agent state: At task start, progress milestones, and completion

2. **Conflict Prevention:**
   - Agents must read shared state before writing
   - Use optimistic locking with version numbers
   - `pipeline-orchestrator` has write priority on conflicts

3. **Cleanup Policy:**
   - Completed handoffs archived after 24 hours
   - Error logs retained for 7 days
   - Agent contexts reset on new session

4. **Recovery:**
   - Agents should be able to resume from persisted state
   - `pipeline_state.json` is the source of truth for pipeline progress
   - Individual agent contexts can be rebuilt from shared state if lost

---

## 6. ACTIVATION COMMANDS

### 6.1 Invoking Agents

Agents are activated through natural language commands to the orchestrator:

| Command Pattern | Activated Agent | Example |
|-----------------|-----------------|---------|
| "Run COLMAP on..." | colmap-agent | "Run COLMAP on ./images" |
| "Train the model..." | training-agent | "Train with high quality" |
| "Extract mesh..." | mesh-agent | "Extract mesh at 500k triangles" |
| "Add textures..." | texture-agent | "Add textures and export as FBX" |
| "Write tests for..." | test-agent | "Write tests for the trainer" |
| "Build the project" | build-agent | "Build CUDA extensions" |
| "Document..." | docs-agent | "Document the pipeline API" |
| "Debug..." | debug-agent | "Debug the OOM error" |
| "Optimize..." | performance-agent | "Optimize training speed" |

### 6.2 Multi-Agent Commands

For complex tasks requiring multiple agents:

```
"Run the full pipeline from images to FBX export"
  --> Activates: colmap-agent -> training-agent -> mesh-agent -> texture-agent

"Fix all failing tests and update documentation"
  --> Activates: test-agent + debug-agent + docs-agent (parallel)

"Profile and optimize the training stage"
  --> Activates: performance-agent + training-agent (collaborative)
```

---

## 7. QUALITY GATES

### 7.1 Stage Completion Criteria

| Stage | Gate | Criteria |
|-------|------|----------|
| COLMAP | `colmap_complete` | >80% images registered, sparse model valid |
| Training | `training_complete` | Loss < threshold, no NaN, checkpoint saved |
| Mesh | `mesh_complete` | Mesh watertight, vertex count in range |
| Texture | `texture_complete` | UV valid, texture resolution correct, export valid |

### 7.2 Rollback Triggers

| Condition | Action |
|-----------|--------|
| Stage fails quality gate | Rollback to previous stage |
| Error rate > 3 in same stage | Escalate to debug-agent |
| Memory exhaustion | Reduce quality preset, retry |
| Pipeline timeout (>2 hours) | Save state, notify user |

---

## APPENDIX A: Quick Reference

### Agent ID Quick Reference

| Short Name | Full ID | Emoji |
|------------|---------|-------|
| orchestrator | AGENT-001-ORCHESTRATOR | - |
| colmap | AGENT-002-COLMAP | - |
| training | AGENT-003-TRAINING | - |
| mesh | AGENT-004-MESH | - |
| texture | AGENT-005-TEXTURE | - |
| test | AGENT-006-TEST | - |
| build | AGENT-007-BUILD | - |
| docs | AGENT-008-DOCS | - |
| debug | AGENT-009-DEBUG | - |
| perf | AGENT-010-PERF | - |

### File Extension Quick Reference

| Extension | Primary Agent |
|-----------|---------------|
| `.py` (src/) | pipeline-orchestrator (delegates) |
| `.py` (tests/) | test-agent |
| `.md` | docs-agent |
| `.ps1`, `.sh` | build-agent |
| `.json` (config) | pipeline-orchestrator |
| `.yaml` | pipeline-orchestrator |
| `.log` | debug-agent |

---

*Document Version: 1.0*
*Last Updated: 2025-01-20*
*Maintained by: pipeline-orchestrator (AGENT-001-ORCHESTRATOR)*
