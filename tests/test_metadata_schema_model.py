"""Per-collection metadata schema: Collection declares which payload keys
are filterable, their types, and how values are resolved (payload
passthrough, file mtime year, JSON sidecar). to_dict/from_dict must
round-trip the nested schema; legacy collections without the keys must
still load (defaults: empty schema, no sidecar pattern)."""

from src.models.collection import Collection, MetadataField


class TestMetadataField:
    def test_defaults(self):
        f = MetadataField(key="year")
        assert f.label == "year"
        assert f.type == "text"
        assert f.source == "payload"
        assert f.source_key == ""

    def test_round_trip(self):
        f = MetadataField(key="year", label="Year", type="integer",
                          source="file_mtime_year")
        assert MetadataField.from_dict(f.to_dict()) == f

    def test_valid_types_and_sources(self):
        for t in ("text", "integer"):
            for s in ("payload", "file_mtime_year", "sidecar"):
                MetadataField(key="k", type=t, source=s)
        import pytest
        with pytest.raises(ValueError):
            MetadataField(key="k", type="float")
        with pytest.raises(ValueError):
            MetadataField(key="k", source="nonsense")
        with pytest.raises(ValueError):
            MetadataField(key="")


class TestCollectionSchema:
    def test_defaults_empty(self):
        c = Collection(name="plain")
        assert c.metadata_schema == []
        assert c.sidecar_pattern == ""

    def test_round_trip_with_schema(self):
        c = Collection(
            name="zotero",
            metadata_schema=[
                MetadataField(key="publication_year", label="Year", type="integer"),
                MetadataField(key="journal", label="Journal", type="text"),
            ],
            sidecar_pattern="{path}.json",
        )
        d = c.to_dict()
        c2 = Collection.from_dict(d)
        assert c2.metadata_schema == c.metadata_schema
        assert c2.sidecar_pattern == "{path}.json"

    def test_legacy_dict_without_new_keys(self):
        d = {"name": "old", "source_folders": ["/tmp/x"]}
        c = Collection.from_dict(d)
        assert c.metadata_schema == []
        assert c.sidecar_pattern == ""
