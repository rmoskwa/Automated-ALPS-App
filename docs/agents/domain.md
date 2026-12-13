# Domain Docs

How the engineering skills should consume this repo's domain documentation when exploring the codebase.

This repo uses its own names for the standard files:

| Skills' default | This repo        | What it is                                        |
| --------------- | ---------------- | ------------------------------------------------- |
| `GLOSSARY.md`   | **`CONTEXT.md`** | Ubiquitous language: load-bearing domain terms    |
| `docs/adr/`     | **`docs/PRDs/`** | Decision records, numbered `NNNN-slug.md`         |

## Before exploring, read these

- **`CONTEXT.md`** at the repo root: the glossary.
- **`docs/PRDs/`**: read the PRDs that touch the area you're about to work in. They are the ADRs of record: keep them, never delete them.

If one of these files is missing, **carry on without it**. Don't point out that it's missing.

## Where new domain docs go

`/domain-modeling` (reached via `/grill-with-docs` and `/improve-codebase-architecture`) writes here:

- New or sharpened terms go into **`CONTEXT.md`**.
- New decisions become the **next numbered file in `docs/PRDs/`** (e.g. `0025-<slug>.md`).

Never create `GLOSSARY.md`, `GLOSSARY-MAP.md` or `docs/adr/` in this repo.

## File structure

Single-context repo:

```
/
├── CONTEXT.md
├── docs/PRDs/
│   ├── 0001-toolrunner-seam.md
│   ├── ...
│   └── 0024-cli-end-to-end-processing.md
└── dti_alps/
```

## Use the glossary's vocabulary

When your output names a domain concept (in an issue title, a refactor proposal, a hypothesis, a test name), use the term as `CONTEXT.md` defines it. Don't drift to synonyms the glossary explicitly avoids.

If the concept you need isn't in `CONTEXT.md` yet, that's a signal: either you're inventing language the project doesn't use (reconsider) or there's a real gap (note it for `/domain-modeling`).

## Flag PRD conflicts

If your output contradicts an existing PRD, surface it explicitly rather than silently overriding:

> _Contradicts PRD 0018 (finish engine/GUI split), but worth reopening because…_
