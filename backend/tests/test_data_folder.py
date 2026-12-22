"""The choice of the folder that keeps the videos sent and the analyses (data_folder.py)."""

from pathlib import Path

import pytest

from nitobad import data_folder
from nitobad.data_folder import VARIABLE, FolderError


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    monkeypatch.delenv(VARIABLE, raising=False)
    monkeypatch.setattr(data_folder, "ENV_FILE", tmp_path / ".env")
    return tmp_path / ".env"


@pytest.mark.parametrize("name", ["plain", "with space", "it's 100% #1 $HOME", "é"])
def test_the_folder_saved_is_the_folder_read(env_file, tmp_path, name):
    folder = data_folder.prepare(str(tmp_path / name))
    assert folder.is_dir() and not list(folder.iterdir())
    data_folder.save(folder, env_file)
    assert data_folder.current(env_file) == (folder, "chosen")


def test_other_lines_are_kept_and_the_default_comes_back(env_file, tmp_path):
    env_file.write_text(f"DETECTOR=rfdetr\n{VARIABLE}=old\n", encoding="utf-8")
    data_folder.save(tmp_path / "a", env_file)
    data_folder.save(tmp_path / "b", env_file)
    assert data_folder.chosen(env_file) == tmp_path / "b"
    assert env_file.read_text(encoding="utf-8").count(VARIABLE) == 1
    data_folder.save(None, env_file)
    assert env_file.read_text(encoding="utf-8") == "DETECTOR=rfdetr\n"
    assert data_folder.current(env_file, tmp_path / "data") == (tmp_path / "data", "default")


def test_a_file_with_only_the_choice_goes_away(env_file, tmp_path):
    data_folder.save(tmp_path, env_file)
    data_folder.save(None, env_file)
    assert not env_file.exists()


@pytest.mark.parametrize("line", ["videos", '"videos"', "videos  # my disk", "'videos' # my disk"])
def test_a_line_written_by_hand(env_file, tmp_path, line):
    env_file.write_text(f"{VARIABLE}={line}\n", encoding="utf-8-sig")
    assert data_folder.chosen(env_file) == tmp_path / "videos"


def test_the_environment_wins(env_file, tmp_path, monkeypatch):
    data_folder.save(tmp_path / "file", env_file)
    monkeypatch.setenv(VARIABLE, str(tmp_path / "env"))
    assert data_folder.current(env_file) == (tmp_path / "env", "environment")


def test_folders_refused(tmp_path):
    (tmp_path / "file").write_text("x")
    cases = {
        "  ": "empty",
        "videos/here": "not_absolute",
        f"{tmp_path}\n{VARIABLE}=x": "bad_name",
        str(tmp_path / "file"): "not_a_folder",
        str(tmp_path / "file" / "under"): "not_a_folder",
    }
    for text, code in cases.items():
        with pytest.raises(FolderError) as refused:
            data_folder.prepare(text)
        assert refused.value.code == code, text


def test_quotes_of_copy_as_path_are_dropped(tmp_path):
    assert data_folder.prepare(f'"{tmp_path}"') == tmp_path


def test_a_chosen_folder_that_is_gone_is_not_made_again(tmp_path):
    with pytest.raises(SystemExit, match="cannot be opened"):
        data_folder.open_or_exit(tmp_path / "unplugged", "chosen")
    assert not (tmp_path / "unplugged").exists()
    data_folder.open_or_exit(tmp_path / "data", "default")
    assert (tmp_path / "data").is_dir()


@pytest.fixture
def client(env_file, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from nitobad import api

    monkeypatch.setattr(api, "DATA_SOURCE", "default")
    monkeypatch.setattr(api, "DATA_DIR", data_folder.DEFAULT)
    return TestClient(api.app)


def test_the_page_chooses_for_the_next_start(client, tmp_path):
    before = client.get("/api/storage").json()
    assert before["next"] == before["folder"] and not before["locked"]
    after = client.put("/api/storage", json={"folder": str(tmp_path / "big disk")}).json()
    assert after["folder"] == before["folder"]
    assert Path(after["next"]) == tmp_path / "big disk" and after["next_free_bytes"] > 0
    assert client.put("/api/storage", json={"folder": None}).json() == before


def test_the_page_says_why_a_folder_is_refused(client):
    answer = client.put("/api/storage", json={"folder": "videos"})
    assert (answer.status_code, answer.json()["detail"]) == (400, "not_absolute")


def test_a_folder_set_by_the_environment_is_not_chosen_here(client, tmp_path, monkeypatch):
    from nitobad import api

    monkeypatch.setattr(api, "DATA_SOURCE", "environment")
    assert client.get("/api/storage").json()["locked"]
    assert client.put("/api/storage", json={"folder": str(tmp_path)}).status_code == 409


def test_a_service_does_not_tell_its_folders(client, monkeypatch):
    from nitobad import api

    monkeypatch.setattr(api, "SERVICE_TOKEN", "secret")
    headers = {"Authorization": "Bearer secret"}
    assert client.get("/api/storage", headers=headers).status_code == 404
    assert client.put("/api/storage", json={"folder": None}, headers=headers).status_code == 404
