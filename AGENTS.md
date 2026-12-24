# Development Constraints

- Write all instructions in this file in English.
- Use Chinese for research discussions, result summaries, and the research journal.
- Write Git commit messages in English.
- Follow the Conventional Commits specification for all Git commit messages.
- Do not write tests for any change unless the user explicitly asks for them.
- Reuse existing code and entry points where they fit. Keep one-off experiment scripts with their archive. Verify work through the actual entry point or output.

## Research scope and comparisons

- Develop a shared pen-motion vocabulary for Chinese, English, digits, and common symbols. Preserve joins within characters and words. Study joins between neighboring Han characters and between neighboring English words in short real sequences. Defer full-line and mixed-line generation until after this stage.
- Follow the requested languages, kinds of samples, training budget, and evaluation scope. A full run uses all eligible data after the stated holdouts and exclusions. Use small probes to answer specific questions and record their actual scope.
- Check `progress.md` and the archived runs before choosing a baseline. Reuse a comparison only if its data, inputs, and metrics answer the current question. Treat previous configurations and workflow defaults as choices that can change when the evidence warrants it.
- When comparing variants, hold the other factors steady where practical. Check the split, data exposure, tokenizer, initialization, and decoding as they affect the question. Report run counts, actual budgets, denominators, and any differences that limit the conclusion.
- Record what the generator receives at inference, including text, symbolic structure, target glyph data, or writer information. State whether the holdout concerns character identities, writer identities, or specific writer and character pairs. For strict unseen-character claims, exclude normalized equivalents and check for prior exposure through training data, codec fitting, and templates.

## Training and evaluation

- Reuse validated caches when they fit the experiment. Trace suspected data problems to the source. Check sample IDs, labels, split membership, writer mappings, and codec versions as relevant before relying on a cache.
- Run healthy training jobs continuously. Use saved epoch weights for evaluation when needed. Keep recovery available on demand, with periodic recovery snapshots opt-in. Verify interruptions and restarts from the training logs. A `resume.pt` file records a saved state.
- For legibility and naturalness, inspect same-prompt generated trajectories and real handwriting references. Check starts, turns, joins, and endings, and replay pen order when it helps. Use Windows handwriting recognition to track batches and find cases to inspect. Report its scores as recognition results and disclose how samples or candidates were selected.
- For training-only requests, verify the recorded progress and saved weights within the requested scope. Add review pages or other optional artifacts when they help answer the question or the user requests them.

## Model releases

- Use `YYYY-MM-DD` model versions. Package `model-YYYY-MM-DD.zip` with the [local release workflow](docs/en/release.md). Add `model-base-YYYY-MM-DD.zip` when the release includes a separate base model.

## Experiment archives

- Use each experiment's start date in Beijing time. Under `out/YYYY-MM-DD/`, give each experiment its own directory for configuration, training logs, weights, evaluation results, and samples.
- When training or evaluation continues on a later date, use the original experiment directory and record the actual completion date in the journal. Later experiments should reference the archived paths for existing data, caches, vocabularies, and baselines.
- In `progress.md` at the repository root, record each day's research questions, results, and reasons for keeping or rejecting an approach. Store the static samples that illustrate those findings under `docs/samples/YYYY-MM-DD/` and link to them from the journal using relative paths. For comparison figures, explain how the samples were chosen and what each column shows.
- Lead journal entries with full runs and decisions when available. Keep short probes as supporting evidence.
- Leave journal entries and their samples in the working tree until the user explicitly asks to commit them. Include the referenced static samples when committing the journal.
- Keep full predictions, interactive HTML, training logs, weights, caches, and raw data in the local archive. Format local archive paths as inline code in the journal. Link only to files in the repository or to public sources.
