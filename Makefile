# Run GNU Make at the repository root. Rust selects the training and inference device.
.DEFAULT_GOAL := help
CARGO ?= cargo
BACKEND ?= $(if $(DICTRACT_BACKEND),$(DICTRACT_BACKEND),$(if $(MDX_BACKEND),$(MDX_BACKEND),auto))
CARGO_RUN = $(CARGO) run --quiet --locked --release
CLI = $(CARGO_RUN) --bin dictract --
RUN = $(CLI) workflow
OPTIONS = --backend "$(BACKEND)" $(if $(RUN_DIR),--run-dir "$(RUN_DIR)") \
          $(if $(MODEL),--model "$(MODEL)") $(if $(OUTPUT),--output "$(OUTPUT)") \
          $(if $(WORKERS),--workers "$(WORKERS)") $(if $(STEPS),--steps "$(STEPS)") \
          $(if $(SPLIT_STEPS),--split-steps "$(SPLIT_STEPS)") $(if $(EPOCHS),--epochs "$(EPOCHS)") \
          $(if $(BATCH_TOKENS),--batch-tokens "$(BATCH_TOKENS)") $(if $(BATCH_SIZE),--batch-size "$(BATCH_SIZE)") \
          $(if $(INPUT),--input "$(INPUT)") $(if $(WORD),--word "$(WORD)") $(if $(filter 1,$(REBUILD)),--rebuild)

DATA_TASKS = sources prepare verify
TRAIN_TASKS = train split all resume adapt status
EVAL_TASKS = validate audit evaluate benchmark parity
INFERENCE_TASKS = html predict trace
ACTIONS = setup doctor $(DATA_TASKS) $(TRAIN_TASKS) $(EVAL_TASKS) $(INFERENCE_TASKS) test
V1_TASKS = v1-demo v1-inspect v1-train v1-augment v1-eval v1-compare v1-bench

.PHONY: help build demo draft $(ACTIONS) fmt fmt-check lint check $(V1_TASKS)
help:
	@echo "dictract  |  Apple Silicon: Metal  |  Linux: Candle CPU"
	@echo "Start      make doctor    make demo    make train RUN_DIR=runs/experiment"
	@echo "Data       $(DATA_TASKS) draft BOOK=5 INPUT=sample.jsonl"
	@echo "Train      $(TRAIN_TASKS)"
	@echo "Evaluate   $(EVAL_TASKS)"
	@echo "Inference  $(INFERENCE_TASKS)   e.g. make predict INPUT=data/multilingual.jsonl"
	@echo "Develop    setup doctor build test fmt fmt-check lint check"
	@echo "Legacy     $(V1_TASKS)"
	@echo "Options    BACKEND RUN_DIR MODEL OUTPUT WORKERS STEPS SPLIT_STEPS EPOCHS"
	@echo "           BATCH_TOKENS BATCH_SIZE INPUT WORD REBUILD    See README.md"

build:
	$(CARGO) build --locked --release --bins

$(ACTIONS):
	@$(RUN) $@ $(OPTIONS)

demo: INPUT ?= data/entry.html
demo:
	@$(RUN) html $(OPTIONS)

# Draft labels from a small JSONL file or stdin without changing the corpus.
draft:
	@$(CARGO_RUN) --bin prepare -- "$(if $(BOOK),$(BOOK),$(error set BOOK to a template ID))" $(if $(INPUT),< "$(INPUT)")

fmt:
	$(CARGO) fmt --all

fmt-check:
	$(CARGO) fmt --all -- --check

lint:
	$(CARGO) clippy --locked --release --all-targets -- -D warnings

check: fmt-check lint test

# The v1 demo and its synthetic training examples use Candle CPU.
v1-demo v1-eval v1-compare v1-bench: MODEL ?= tests/fixtures/models/varied.safetensors
v1-demo:
	@$(CLI) demo "$(MODEL)"

v1-inspect:
	@$(CLI) inspect $(if $(INPUT),< "$(INPUT)")

v1-augment v1-train: INPUT ?= data/v1/train.jsonl
v1-augment: COPIES ?= 2
v1-augment:
	@$(CARGO_RUN) --example augment -- "$(INPUT)" "$(COPIES)"

v1-train: EPOCHS ?= 40
v1-train:
	@$(CLI) train "$(INPUT)" "$(if $(OUTPUT),$(OUTPUT),$(error set OUTPUT to a new .safetensors file))" "$(EPOCHS)"

v1-eval v1-compare: INPUT ?= data/v1/holdout.jsonl
v1-eval v1-compare:
	@$(CLI) $(patsubst v1-%,%,$@) "$(INPUT)" "$(MODEL)"

v1-bench: INPUT ?= data/v1/probe-input.jsonl
v1-bench:
	@$(CLI) bench "$(INPUT)" "$(MODEL)"
