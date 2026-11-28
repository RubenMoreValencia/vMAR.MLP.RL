# GitHub publication checklist / Lista de publicación

## Verified in the prepared source folder

- [x] Source layout: C23 shared/static targets, R mathematical consumer,
  native-backed Python API, five example environments.
- [x] English README and Spanish README; API matrix; scientific evidence
  with positive, neutral and negative results.
- [x] MIT LICENSE, citation metadata (`CITATION.cff`), NEWS and attribution.
- [x] Python files parse and C23 RL source files pass GCC C2x syntax checks
  when compiled against available vMAR/vMAR.MLP public headers.
- [x] Additional Linux GCC C2x verification on 2026-11-28: directly linked
  the C23 shared object with current available vMAR/vMAR.MLP sources;
  `test_rl_public.c` passed and all **five** Python `unittest` functions passed
  with the actual native library (not mocked, none skipped).

## Owner's final gates **before public tag**

- [ ] Confirm intended public repository name `vMAR.MLP.RL` and ensure
  `vMAR`, `vMAR.MLP`, `vMAR.MLP.RL` contain authoritative revisions.
- [ ] Replace `ruben@example.org` in `R/DESCRIPTION` with the **author-approved**
  maintainer contact. Do not fabricate an email address.
- [ ] From a clean macOS/Linux checkout compile using CMake and run CTest;
  inspect shared ABI symbols and confirm clean `cmake --install` and consumer
  `find_package(vMARMLPRL)`.
- [ ] In RStudio, install authoritative dependencies, run `devtools::document()`
  to generate `.Rd` files, commit those files, and verify
  `devtools::test()` / `devtools::check()` with no errors, warnings or notes.
- [ ] Configure the independent C23 parity fixture explicitly and verify
  that R–C23 tests do not skip; record the fixture version.
- [ ] Repeat Python tests against the native macOS `.dylib` built from the
  exact final GitHub checkout (Linux `.so` tested successfully above).
- [ ] Verify historical source redistribution rights and the correct
  licensing of every integrated third-party component.
- [ ] Review `CITATION.cff` for repository URL and approved release date;
  add DOI only after archival DOI registration.
- [ ] Archive reproducibility metadata (OS, compiler, R/Python versions and
  hashes of the selected fixtures) when tagging `v0.0.1`.

**Publication is not equivalent to verification of policy superiority.**
Document the negative factory result alongside the delayed-reward success.
