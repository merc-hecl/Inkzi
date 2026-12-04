# Development Constraints

- Write all instructions in this file in English.
- Write Git commit messages in English.
- Follow the Conventional Commits specification for all Git commit messages.
- Do not write tests for any change unless the user explicitly asks for them.

## Research scope and comparisons

- Develop a shared pen-motion vocabulary for Chinese, English, digits, and common symbols. Preserve joins within characters and words. Study joins between neighboring Han characters and between neighboring English words in short real sequences. Defer full-line and mixed-line generation until after this stage.

## Experiment archives

- Use each experiment's start date in Beijing time. Under `out/YYYY-MM-DD/`, give each experiment its own directory for configuration, training logs, weights, evaluation results, and samples.
- When training or evaluation continues on a later date, use the original experiment directory and record the actual completion date in the journal. Later experiments should reference the archived paths for existing data, caches, vocabularies, and baselines.
- In `progess.md` at the repository root, record each day's research questions, results, and reasons for keeping or rejecting an approach. Commit the static samples that illustrate those findings under `docs/samples/YYYY-MM-DD/` and link to them from the journal using relative paths. For comparison figures, explain how the samples were chosen and what each column shows.
- Keep full predictions, interactive HTML, training logs, weights, caches, and raw data in the local archive. Format local archive paths as inline code in the journal. Link only to files in the repository or to public sources.
