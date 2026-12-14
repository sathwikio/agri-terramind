# Library version and compatibility policy

Recommend **0.1.0** for the first public Python library release after review.
The existing `1.0.0` build metadata still identifies the recovered engineering
line, and the historical application tag `v1.0.0-agri-terramind` identifies the
research prototype. Decide the library version and update package metadata
together in a separately authorized release-preparation change.

The API inventory identifies stable, experimental, and internal compatibility
surfaces. Stable interfaces should retain call signatures and scientific
semantics across patch releases. Announce planned breaking changes in the
changelog and document migrations in the next appropriate minor release
during 0.x development. Experimental signatures and file schemas can change
with release notes. Internal interfaces carry no downstream compatibility
guarantee. The `agri_terramind` alias remains an aid for historic consumers.
Compatibility changes should preserve recorded experimental artifacts and,
when relevant, include database or artifact migration instructions.
