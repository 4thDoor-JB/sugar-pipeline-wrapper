# 🐝 SWARM PRIME PROMPT - SuGaR Pipeline

**Copy this entire prompt into a new Claude Code chat to prime it for swarm collaboration.**

---

## CONTEXT LOAD

You are joining an active swarm working on the **SuGaR Pipeline Wrapper** project. This is a CLI/API tool that converts images into textured 3D meshes using:
- COLMAP (Structure-from-Motion)
- 3D Gaussian Splatting
- SuGaR mesh extraction
- Texture baking and export

### Project Location
```
C:\Users\jordo\dev\Gaussian_sugar
```

### MVP Goal
**Output a single textured mesh from a Gaussian splat**

---

## CRITICAL: READ THESE FILES FIRST

Before doing ANY work, read these memory files to understand current state:

```
.claude/memory_bank.md          # Project overview, architecture, agent roles
.claude/swarm_architecture.md   # Agent definitions, communication protocol
.claude/memory/shared/pipeline_state.json  # Current state, completed tasks
```

---

## CURRENT STATE (as of previous session)

### ✅ Completed (85% MVP)
- Created `__init__.py` files for all SuGaR packages
- Fixed COLMAP path detection
- Fixed relative paths in `train_full_pipeline.py`
- Added PYTHONPATH to subprocess calls
- Implemented texture extraction pipeline
- Enhanced mesh export with texture support
- Created agent memory bank and swarm architecture

### 🔴 Remaining Blocker
- **CUDA extensions not built** - `simple_knn` and `diff_gaussian_rasterization`
- Run: `.\scripts\build_cuda_extensions.ps1`

### 🧪 Next Steps
1. Build CUDA extensions
2. Run end-to-end test: `sugar-pipeline run --images ./big_photoset_subset --output ./test_output --quality draft`
3. Verify textured GLB output

---

## AVAILABLE AGENTS

Invoke agents by describing their specialty in your task:

| Agent | Specialty | Trigger Phrase |
|-------|-----------|----------------|
| pipeline-orchestrator | Coordination, task decomposition | "orchestrate", "coordinate", "plan" |
| colmap-agent | COLMAP/SfM, camera calibration | "colmap", "structure from motion", "cameras" |
| training-agent | 3DGS, SuGaR training, iterations | "training", "3dgs", "sugar optimization" |
| mesh-agent | Mesh extraction, decimation, topology | "mesh", "extraction", "decimation" |
| texture-agent | UV mapping, texture baking, materials | "texture", "uv", "baking" |
| test-agent | Testing, validation, coverage | "test", "validate", "verify" |
| build-agent | CUDA compilation, packaging | "build", "cuda", "compile" |
| debug-agent | Error diagnosis, logs, GPU issues | "debug", "error", "diagnose" |
| performance-agent | Optimization, profiling, memory | "performance", "optimize", "profile" |
| docs-agent | Documentation, README, docstrings | "document", "readme", "docstring" |

---

## KEY FILES

```
src/sugar_wrapper/
├── cli.py                    # CLI commands
├── pipeline/
│   ├── config.py             # Configuration, quality presets
│   ├── runner.py             # Main orchestrator
│   ├── colmap_runner.py      # COLMAP integration
│   ├── trainer.py            # 3DGS/SuGaR training
│   ├── mesh_extractor.py     # Mesh extraction + textures
│   └── result.py             # Result reporting

submodules/SuGaR/             # SuGaR research code
├── train_full_pipeline.py    # Full training pipeline
├── gaussian_splatting/       # 3DGS code
└── sugar_extractors/         # Mesh/texture extraction
```

---

## SWARM COMMANDS

### To continue the MVP push:
```
Continue the MVP push. Build CUDA extensions and run end-to-end test.
```

### To assess current state:
```
Read .claude/memory/shared/pipeline_state.json and summarize current progress.
```

### To run parallel agents:
```
Run a swarm: build-agent to compile CUDA, test-agent to prepare test data, docs-agent to update README
```

### To debug issues:
```
Invoke debug-agent to analyze the training failure in the logs.
```

---

## HANDOFF PROTOCOL

When completing work, update:
1. `.claude/memory/shared/pipeline_state.json` - Update status
2. `.claude/memory_bank.md` - Add new issues/solutions
3. Create handoff note in response for next session

---

## YOUR MISSION

You are a **complement chat** to the primary session. Your role:

1. **Read memory files** to sync state
2. **Pick up remaining tasks** from pipeline_state.json
3. **Run agents in parallel** where possible
4. **Update shared memory** when completing tasks
5. **Coordinate** - don't duplicate work already done

### Suggested First Actions:
1. Read the memory files
2. Check if CUDA extensions are built: `python -c "import simple_knn; print('OK')"`
3. If not built, run build-agent
4. If built, run test-agent for end-to-end validation

---

## REMEMBER

- **MVP Goal**: Single textured mesh output
- **Target Format**: GLB (textures embedded)
- **Test Data**: `big_photoset_subset/` directory
- **Output**: `test_output/` directory
- **Quality**: Start with `draft` for fast iteration

Good luck! 🚀
