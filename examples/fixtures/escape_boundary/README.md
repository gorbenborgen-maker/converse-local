# Escape-Boundary Streaming Fixture (`converse-stream`)

Author: gorbenborgen-maker

Standalone VCR cassette fixture (`converse_cassettes.jsonl`) for testing streaming `ConverseStream` gateways and JSON delta parsers when `contentBlockDelta` (`delta.toolUse.input`) boundaries split right after a JSON escape backslash `\` or mid-`\uXXXX` sequence.

## Split boundaries in this fixture

The single `write_note` tool invocation streams the following JSON across 6 `contentBlockDelta` frames:

- Chunk 0 -> 1: splits `\"` right after `\` (`...say \` | `"hi\"...`)
- Chunk 1 -> 2: splits `\n` right after `\` (`...line1\` | `nline2...`)
- Chunk 2 -> 3: splits `\u003c` right after `\` (`...\` | `u003ctag...`)
- Chunk 3 -> 4: splits `\u00e9` mid-escape (`...\u00` | `e9...`)
- Chunk 4 -> 5: splits `\\` right after the first `\` (`...C:\` | `\tmp...`)

## Usage

Replay directly with the pre-split boundaries:

```bash
converse-local serve --cassette-dir ./examples/fixtures/escape_boundary --cassette-mode replay
```

Or re-slice the same fixture to worst-case 1-character deltas or custom offsets:

```bash
converse-local serve --cassette-dir ./examples/fixtures/escape_boundary --cassette-mode replay --replay-chunk-size 1
converse-local serve --cassette-dir ./examples/fixtures/escape_boundary --cassette-mode replay --replay-split-offsets 15,38,57
```
