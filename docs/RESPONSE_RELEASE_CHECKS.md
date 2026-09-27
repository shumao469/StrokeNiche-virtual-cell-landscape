# Response release checks

Checked locally on 27 September 2026 for the 0.4.0 release.

- 61 automated tests passed, including the original gene/drug explorer and the
  new response pages. Task filters, individual-unit views, reset-to-All,
  endpoint changes, four frozen models and upload-empty state were exercised.
- All 28 donor–condition inference groups were replayed from baseline inputs.
  Maximum absolute difference from frozen predictions: 2.220446049250313e-15.
- Summary values reconcile with donor/target rows at the documented unit.
  All 14,000 gene-level rows reconcile with their 28 donor–condition MSEs.
- All 34 directly copied source artifacts match recorded SHA-256 hashes;
  seven additional source files contribute to the compressed gene table.
- Python source compilation passed.
- The local Streamlit root and health endpoint return HTTP 200 when reached
  directly on loopback. The local environment's proxy must not intercept loopback.

Browser and Windows UI inspection were unavailable in this session. Automated
Streamlit execution is not a substitute for normal/narrow-screen visual review.
The seven publication previews reuse the previously verified vector library;
this release does not claim new visual acceptance of the Streamlit page layout.

No public Streamlit deployment was performed. GitHub CI status is independent of
these local checks and should be read from the workflow run for the release commit.
