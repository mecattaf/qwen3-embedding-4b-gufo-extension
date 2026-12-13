# Provenance

This repository continues the Qwen3-Embedding-8B Gufo extension that the owner
(mecattaf) wrote for Gufo v0.33.0 and ran from his NixOS configuration.

- First commit: the files of `deployment-config`
  `pkgs/gufo-extensions/qwen3-embedding` at deployment-config commit
  `configuration-snapshot`, byte for byte. That directory
  is a snapshot of the extension's original local repository, commit
  `4eb92c68288f158e2eee80a717dde06da3f90ed1` (tag `wp2-done`, extension
  `qwen3_embedding` 0.1.0, Gufo v0.33.0 `77dff828`). The original repository
  has no public remote and its history was not available, so the history
  starts at the snapshot. The snapshot left out `tests/fixtures`, `docs`,
  `functional` and `tools`; `docs/QUALITY.md` and the golden fixtures of
  0.1.0 are therefore not here, and 0.1.0's quality figure (cosine >=
  0.999508 against llama.cpp b9925 on 128 texts) is quoted as declared, not
  re-measured.
- Then: renamed to `qwen3_embedding_8b` (provider `qwen3-embedding-8b`),
  because the registry extension `qwen3_embedding` (twstagg,
  Qwen3-Embedding-0.6B) owns the old names; ported to Gufo v0.41.0
  (extension API 0.3.76); `prompt_name` through model directories (text
  parts encoded one by one at first, joined into one string since decision
  D1 in `docs/STATUS.md`); models[] and `models.lock.json`; a tokenizer fixture against
  the Hugging Face tokenizer. See `git log` and `docs/STATUS.md`.

Code adapted from other projects is listed with sources, revisions and
licenses in `THIRD_PARTY_NOTICES.md`.
