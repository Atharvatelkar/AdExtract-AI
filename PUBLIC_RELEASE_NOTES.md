# Public distribution checklist

- Real newspaper PDF replaced with an original synthetic test fixture.
- Historical match manifest, original annotation dataset and numeric seed excluded.
- Original baseline model files are unchanged; publish only if authorized.
- No private trained model, reviewed pages or virtual environment included.
- Existing extraction pipeline preserved; historical manifest action hidden and absent manifest handled explicitly.
- Private trainer now reports a clear missing-seed error. Authorized compatible seed is required for the actual V7 training workflow.
- Original regression tests retained; synthetic fixture may change sample-dependent assertions. Full execution is not established in this environment.
- Review applicable third-party licenses before selecting a repository license.

The original internal ZIP remains unchanged.
