"""Routes of the Storage page (/api/storage): where the videos sent and the analyses are kept."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from . import data_folder


class StorageChoice(BaseModel):
    folder: str | None = Field(max_length=1000)  # None: back to data/ in the project


def build_router(folder: Path, source: str, service: bool = False) -> APIRouter:
    """`folder` is the data folder of this run and `source` who said it (data_folder.current). An app run as the
    service of another server (`service`) does not tell its folders."""
    router = APIRouter()
    locked = source == "environment"  # set by NITOMATCH_DATA_DIR (Docker does): not chosen from the interface

    def state() -> dict:
        following = folder if locked else data_folder.chosen() or data_folder.DEFAULT
        return {
            "folder": str(folder),
            "free_bytes": data_folder.free_bytes(folder),
            "default": str(data_folder.DEFAULT),
            "locked": locked,
            # the folder of the next start, and its room: another one when it was just chosen
            "next": str(following),
            "next_free_bytes": data_folder.free_bytes(following),
        }

    @router.get("/api/storage")
    def storage() -> dict:
        if service:
            raise HTTPException(404, "not found")
        return state()

    @router.put("/api/storage")
    def choose_storage(req: StorageChoice) -> dict:
        """Keep them elsewhere from the next start. Nothing is moved. A refusal is a code of FolderError."""
        if service:
            raise HTTPException(404, "not found")
        if locked:
            raise HTTPException(409, "locked")
        try:
            wanted = None if req.folder is None else data_folder.prepare(req.folder)
            data_folder.save(None if wanted == data_folder.DEFAULT else wanted)
        except data_folder.FolderError as error:
            raise HTTPException(400, error.code)
        except OSError:
            raise HTTPException(500, "not_saved")
        return state()

    return router
