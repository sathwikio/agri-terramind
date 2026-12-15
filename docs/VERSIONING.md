# Library version and compatibility policy

The maintainer approved **0.1.0** for the first public Python library release.
The historical application tag `v1.0.0-agri-terramind` identifies the
research prototype. Earlier engineering wheels used version 1.0.0
during private release preparation.

The API inventory identifies stable, experimental, and internal compatibility
surfaces. Stable interfaces should retain call signatures and scientific
semantics across patch releases. Announce planned breaking changes in the
changelog and document migrations in the next appropriate minor release
during 0.x development. Experimental signatures and file schemas can change
with release notes. Internal interfaces carry no downstream compatibility
guarantee. The `agri_terramind` alias remains an aid for historic consumers.
Compatibility changes should preserve recorded experimental artifacts and,
when relevant, include database or artifact migration instructions.
