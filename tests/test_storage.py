import pytest

from healthtrack.storage import ResultStore, StorageError


def test_save_round_trip_uses_private_uuid_files(tmp_path):
    store = ResultStore(tmp_path / "saved")
    record = store.save({"status": "ok", "predictions": [{"condition": "Migraine", "confidence": 0.8}]})
    loaded = store.get(record["id"])
    assert loaded["result"]["predictions"][0]["condition"] == "Migraine"
    path = tmp_path / "saved" / f"{record['id']}.json"
    assert path.stat().st_mode & 0o777 == 0o600
    listed = store.list_results()
    assert listed[0]["summary"] == "Migraine"


def test_invalid_and_missing_ids_are_refused(tmp_path):
    store = ResultStore(tmp_path / "saved")
    with pytest.raises(StorageError) as invalid:
        store.get("../secret")
    assert invalid.value.status_code == 400
    with pytest.raises(StorageError) as missing:
        store.get("11111111-1111-1111-1111-111111111111")
    assert missing.value.status_code == 404


def test_corrupt_files_are_skipped_in_the_list(tmp_path):
    directory = tmp_path / "saved"
    directory.mkdir()
    (directory / "notes.json").write_text("{not json")
    store = ResultStore(directory)
    assert store.list_results() == []
