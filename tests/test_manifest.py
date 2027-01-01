"""Tests for manifest generation."""


from mqs_molecule_generation.utils.manifest import RunManifest, build_manifest


class TestRunManifest:
    """Test RunManifest."""

    def test_build_manifest(self) -> None:
        """Test manifest building."""
        manifest = build_manifest()
        assert isinstance(manifest, RunManifest)
        assert manifest.git_sha is not None
        assert manifest.lockfile_hash is not None
        assert manifest.python_version is not None

    def test_manifest_fields(self) -> None:
        """Test manifest has all required fields."""
        manifest = build_manifest()
        assert manifest.git_sha
        assert isinstance(manifest.git_dirty, bool)
        assert manifest.lockfile_hash
        assert manifest.python_version
        assert isinstance(manifest.package_versions, dict)

    def test_manifest_model_dump(self) -> None:
        """Test manifest can be dumped to dict."""
        manifest = build_manifest()
        data = manifest.model_dump()
        assert isinstance(data, dict)
        assert "git_sha" in data
        assert "lockfile_hash" in data

    def test_manifest_package_versions(self) -> None:
        """Test package versions are captured."""
        manifest = build_manifest()
        # Should have entries for numpy, click at minimum
        assert "numpy" in manifest.package_versions
        assert "click" in manifest.package_versions

    def test_absent_package_reports_not_installed(self) -> None:
        """A package that cannot be imported is reported, not omitted."""
        from mqs_molecule_generation.utils import manifest as manifest_mod

        original = manifest_mod._PACKAGES
        try:
            manifest_mod._PACKAGES = ("numpy", "definitely_not_a_real_package")
            versions = manifest_mod._get_package_versions()
        finally:
            manifest_mod._PACKAGES = original

        assert versions["definitely_not_a_real_package"] == "not-installed"
        assert versions["numpy"] not in ("not-installed", "unknown")
