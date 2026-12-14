"""A trip's planning group. Membership, not possession of the group id, grants access."""

import hashlib
import secrets
from datetime import datetime, timedelta

from pydantic import BaseModel
from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db import Companion, Journey, PlanningGroup, User, utcnow

# Six 150-character wishes plus instructions fit the existing 1000-character replanner.
MAX_COMPANIONS = 6
INVITE_TTL = timedelta(hours=48)


class Member(BaseModel):
    user_id: int
    name: str
    wish: str


class GroupSummary(BaseModel):
    id: str
    title: str
    organizer: str
    is_owner: bool
    journey_id: str | None


class Group(GroupSummary):
    members: list[Member]
    invite_until: datetime | None
    updated_at: datetime | None  # route version, so guests need not poll the entire map

    @property
    def wishes(self) -> list[str]:
        return [member.wish for member in self.members if member.wish]


class GroupConflict(ValueError):
    """The group changed or the same person tried to join twice."""


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def shared_journeys(user_id: int):
    return select(PlanningGroup.journey_id).join(Companion).where(Companion.user_id == user_id)


def _visible(user_id: int):
    return (
        select(
            PlanningGroup.id,
            PlanningGroup.title,
            User.name.label("organizer"),
            (PlanningGroup.owner_id == user_id).label("is_owner"),
            PlanningGroup.journey_id,
        )
        .join(User, User.id == PlanningGroup.owner_id)
        .where(
            or_(
                PlanningGroup.owner_id == user_id,
                PlanningGroup.id.in_(
                    select(Companion.group_id).where(Companion.user_id == user_id)
                ),
            )
        )
    )


class GroupStore:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]):
        self._db = sessions

    async def create(self, uid: int, title: str, journey_id: str | None) -> str | None:
        async with self._db.begin() as s:
            if journey_id:
                city = await s.scalar(select(Journey.city).filter_by(id=journey_id, user_id=uid))
                if city is None:
                    return None
                title = city
            group = PlanningGroup(
                id=secrets.token_hex(16), owner_id=uid, title=title, journey_id=journey_id
            )
            s.add(group)
            try:
                await s.flush()
            except IntegrityError as exc:
                raise GroupConflict("Группа уже создана. Обновите страницу.") from exc
            return group.id

    async def drafts(self, uid: int) -> list[GroupSummary]:
        async with self._db() as s:
            rows = await s.execute(_visible(uid).where(PlanningGroup.journey_id.is_(None)))
            return [GroupSummary(**row) for row in rows.mappings()]

    async def get(self, uid: int, gid: str) -> Group | None:
        async with self._db() as s:
            query = (
                _visible(uid)
                .add_columns(PlanningGroup.invite_until, Journey.updated_at)
                .outerjoin(Journey, Journey.id == PlanningGroup.journey_id)
                .where(PlanningGroup.id == gid)
            )
            row = (await s.execute(query)).mappings().one_or_none()
            if row is None:
                return None
            members = await s.execute(
                select(Companion.user_id, User.name, Companion.wish)
                .join(User, User.id == Companion.user_id)
                .where(Companion.group_id == gid)
                .order_by(Companion.user_id)
            )
            group = Group(**row, members=list(members.mappings()))
            if not group.is_owner or (group.invite_until and group.invite_until <= utcnow()):
                group.invite_until = None
            return group

    async def invite(self, uid: int, gid: str, token: str | None) -> bool:
        async with self._db.begin() as s:
            result = await s.execute(
                update(PlanningGroup)
                .filter_by(id=gid, owner_id=uid)
                .values(
                    invite_hash=_digest(token) if token else None,
                    invite_until=utcnow() + INVITE_TTL if token else None,
                )
            )
            return result.rowcount > 0

    async def preview(self, token: str) -> dict[str, str] | None:
        async with self._db() as s:
            row = (
                await s.execute(
                    select(PlanningGroup.title, User.name)
                    .join(User, User.id == PlanningGroup.owner_id)
                    .where(
                        PlanningGroup.invite_hash == _digest(token),
                        PlanningGroup.invite_until > utcnow(),
                    )
                )
            ).one_or_none()
            return {"title": row.title, "organizer": row.name} if row else None

    async def join(self, uid: int, token: str) -> str | None:
        async with self._db.begin() as s:
            # Claim the link in one write. A full group or duplicate membership rolls
            # this transaction back, leaving the invitation usable by its recipient.
            gid = await s.scalar(
                update(PlanningGroup)
                .where(
                    PlanningGroup.invite_hash == _digest(token),
                    PlanningGroup.invite_until > utcnow(),
                    PlanningGroup.owner_id != uid,
                )
                .values(invite_hash=None, invite_until=None)
                .returning(PlanningGroup.id)
            )
            if gid is None:
                return None
            if await s.get(Companion, (gid, uid)):
                raise GroupConflict("Вы уже участвуете в этой поездке")
            count = await s.scalar(
                select(func.count()).select_from(Companion).filter_by(group_id=gid)
            )
            if count >= MAX_COMPANIONS:
                raise GroupConflict("В группе уже шесть попутчиков")
            s.add(Companion(group_id=gid, user_id=uid))
            return gid

    async def wish(self, uid: int, gid: str, wish: str) -> bool:
        async with self._db.begin() as s:
            result = await s.execute(
                update(Companion).filter_by(group_id=gid, user_id=uid).values(wish=wish)
            )
            return result.rowcount > 0

    async def remove(self, uid: int, gid: str, member_id: int) -> bool:
        async with self._db.begin() as s:
            query = delete(Companion).filter_by(group_id=gid, user_id=member_id)
            if uid != member_id:
                query = query.where(
                    Companion.group_id.in_(select(PlanningGroup.id).filter_by(owner_id=uid))
                )
            return (await s.execute(query)).rowcount > 0

    async def close(self, uid: int, gid: str) -> bool:
        async with self._db.begin() as s:
            result = await s.execute(delete(PlanningGroup).filter_by(id=gid, owner_id=uid))
            return result.rowcount > 0
