"""Authenticated invitations and the shared wish list, independent of paid agent calls."""

import secrets

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from app.auth import StoreDep, UserDep
from app.groups import MAX_COMPANIONS, Group, GroupConflict, GroupSummary
from app.store import Store

router = APIRouter(prefix="/api/groups")
NOT_FOUND = "Группа не найдена или доступ закрыт"


class NewGroup(BaseModel):
    title: str = Field("", max_length=100)
    journey_id: str | None = Field(None, min_length=1, max_length=32)


class Invitation(BaseModel):
    token: str = Field(pattern=r"^[a-zA-Z0-9_-]{43}$")


class Wish(BaseModel):
    wish: str = Field(max_length=150)


def _require(found: bool) -> None:
    if not found:
        raise HTTPException(404, NOT_FOUND)


async def owned_group(store: Store, uid: int, gid: str) -> Group:
    group = await store.groups.get(uid, gid)
    if not group or not group.is_owner:
        raise HTTPException(404, NOT_FOUND)
    return group


@router.post("", status_code=201)
async def create_group(req: NewGroup, user: UserDep, store: StoreDep) -> dict[str, str]:
    try:
        gid = await store.groups.create(
            user.id, req.title.strip() or "Новая поездка", req.journey_id
        )
    except GroupConflict as e:
        raise HTTPException(409, str(e)) from e
    if not gid:
        raise HTTPException(404, "Путешествие не найдено")
    return {"id": gid}


@router.get("")
async def drafts(user: UserDep, store: StoreDep) -> list[GroupSummary]:
    return await store.groups.drafts(user.id)


@router.post("/preview")
async def preview(req: Invitation, user: UserDep, store: StoreDep) -> dict[str, str]:
    result = await store.groups.preview(req.token)
    if not result:
        raise HTTPException(404, "Приглашение недействительно. Попросите новую ссылку.")
    return result


@router.post("/join")
async def join(req: Invitation, user: UserDep, store: StoreDep) -> dict[str, str]:
    try:
        gid = await store.groups.join(user.id, req.token)
    except GroupConflict as e:
        raise HTTPException(409, str(e)) from e
    if not gid:
        raise HTTPException(404, "Приглашение недействительно. Попросите новую ссылку.")
    return {"id": gid}


@router.get("/{gid}")
async def get_group(gid: str, user: UserDep, store: StoreDep) -> Group:
    group = await store.groups.get(user.id, gid)
    if not group:
        raise HTTPException(404, NOT_FOUND)
    return group


@router.post("/{gid}/invite")
async def invite(gid: str, user: UserDep, store: StoreDep, response: Response) -> Invitation:
    group = await owned_group(store, user.id, gid)
    if len(group.members) >= MAX_COMPANIONS:
        raise HTTPException(409, "В группе уже шесть попутчиков")
    token = secrets.token_urlsafe(32)
    _require(await store.groups.invite(user.id, gid, token))
    response.headers["Cache-Control"] = "no-store"
    return Invitation(token=token)


@router.delete("/{gid}/invite", status_code=204)
async def revoke(gid: str, user: UserDep, store: StoreDep) -> Response:
    _require(await store.groups.invite(user.id, gid, None))
    return Response(status_code=204)


@router.put("/{gid}/wish", status_code=204)
async def save_wish(gid: str, req: Wish, user: UserDep, store: StoreDep) -> Response:
    _require(await store.groups.wish(user.id, gid, " ".join(req.wish.split())))
    return Response(status_code=204)


@router.delete("/{gid}/members/{member_id}", status_code=204)
async def remove(gid: str, member_id: int, user: UserDep, store: StoreDep) -> Response:
    _require(await store.groups.remove(user.id, gid, member_id))
    return Response(status_code=204)


@router.delete("/{gid}", status_code=204)
async def disband(gid: str, user: UserDep, store: StoreDep) -> Response:
    _require(await store.groups.close(user.id, gid))
    return Response(status_code=204)
