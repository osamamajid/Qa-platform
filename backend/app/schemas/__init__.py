import re
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator, model_validator

_HAS_WORD = re.compile(r"\w", re.UNICODE)


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ---------------- auth / users
class RegisterIn(BaseModel):
    username: str = Field(min_length=3, max_length=40, pattern=r"^[\w.\-]+$")
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)

    @field_validator("password")
    @classmethod
    def strong(cls, v):
        if not (re.search(r"[A-Za-z]", v) and re.search(r"\d", v)):
            raise ValueError("password must contain letters and digits")
        return v


class LoginIn(BaseModel):
    username: str = Field(max_length=255)
    password: str = Field(max_length=128)


class ResetRequestIn(BaseModel):
    email: EmailStr


class ResetConfirmIn(BaseModel):
    token: str = Field(max_length=200)
    new_password: str = Field(min_length=8, max_length=128)


class UserBrief(ORM):
    id: int
    username: str
    reputation: int
    profile_image: str | None = None


class UserOut(UserBrief):
    email: str
    biography: str | None = None
    role: str
    created_at: datetime


class UserUpdate(BaseModel):
    biography: str | None = Field(default=None, max_length=2000)
    profile_image: str | None = Field(default=None, max_length=500, pattern=r"^https?://")


# ---------------- taxonomy
class TagOut(ORM):
    id: int
    name: str
    description: str | None = None


class CategoryOut(ORM):
    id: int
    name: str
    description: str | None = None
    parent_category_id: int | None = None


class CategoryIn(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    description: str | None = Field(default=None, max_length=1000)
    parent_category_id: int | None = None


# ---------------- questions / answers
class QuestionIn(BaseModel):
    title: str = Field(min_length=10, max_length=300)
    body: str = Field(default="", max_length=20000)
    language: str | None = Field(default=None, pattern=r"^(ar|en|mixed)$")
    category_id: int | None = None
    tags: list[str] = Field(default_factory=list, max_length=5)

    @field_validator("title")
    @classmethod
    def title_words(cls, v):
        v = v.strip()
        if len(v) < 10 or not _HAS_WORD.search(v):
            raise ValueError("title must be at least 10 characters of text")
        return v

    @field_validator("tags")
    @classmethod
    def clean_tags(cls, v):
        out = []
        for t in v:
            t = t.strip().lower()[:50]
            if t and t not in out:
                out.append(t)
        return out


class QuestionUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=10, max_length=300)
    body: str | None = Field(default=None, max_length=20000)
    category_id: int | None = None
    tags: list[str] | None = Field(default=None, max_length=5)
    status: str | None = Field(default=None, pattern=r"^(open|closed)$")


class AnswerIn(BaseModel):
    question_id: int
    answer_text: str = Field(min_length=5, max_length=20000)


class AnswerUpdate(BaseModel):
    answer_text: str = Field(min_length=5, max_length=20000)


class CommentOut(ORM):
    id: int
    content: str
    created_at: datetime
    author: UserBrief | None = None


class AnswerOut(ORM):
    id: int
    question_id: int
    answer_text: str
    is_accepted: bool
    votes_count: int
    created_at: datetime
    author: UserBrief | None = None
    my_vote: int = 0


class QuestionSummary(ORM):
    id: int
    title: str
    language: str
    status: str
    views_count: int
    votes_count: int
    answers_count: int = 0
    has_accepted: bool = False
    created_at: datetime
    author: UserBrief | None = None
    category: CategoryOut | None = None
    tags: list[TagOut] = []


class QuestionOut(QuestionSummary):
    body: str
    updated_at: datetime
    answers: list[AnswerOut] = []
    comments: list[CommentOut] = []
    my_vote: int = 0


class Page(BaseModel):
    items: list
    total: int
    page: int
    page_size: int


class VoteIn(BaseModel):
    question_id: int | None = None
    answer_id: int | None = None
    vote_type: int = Field(ge=-1, le=1)

    @model_validator(mode="after")
    def one_target(self):
        if (self.question_id is None) == (self.answer_id is None) or self.vote_type == 0:
            raise ValueError("give exactly one of question_id / answer_id and vote_type ±1")
        return self


class CommentIn(BaseModel):
    question_id: int | None = None
    answer_id: int | None = None
    content: str = Field(min_length=2, max_length=2000)

    @model_validator(mode="after")
    def one_target(self):
        if (self.question_id is None) == (self.answer_id is None):
            raise ValueError("give exactly one of question_id / answer_id")
        return self


class ReportIn(BaseModel):
    question_id: int | None = None
    answer_id: int | None = None
    reason: str = Field(min_length=3, max_length=1000)

    @model_validator(mode="after")
    def one_target(self):
        if (self.question_id is None) == (self.answer_id is None):
            raise ValueError("give exactly one of question_id / answer_id")
        return self


class AdminUserUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str | None = Field(default=None, pattern=r"^(user|moderator|admin)$")
    is_active: bool | None = Field(default=None, strict=True)


# ---------------- search
class SearchIn(BaseModel):
    query: str = Field(max_length=1000)
    language: str | None = Field(default=None, pattern=r"^(ar|en|mixed|auto)$")
    top_k: int = Field(default=10, ge=1, le=50)
    category_id: int | None = None
    # "search" = a user search (logged, 30/min); "related"/"duplicate_check" = UI lookups (not logged, looser limit)
    purpose: str = Field(default="search", pattern=r"^(search|related|duplicate_check)$")

    @field_validator("query")
    @classmethod
    def meaningful(cls, v):
        v = " ".join(v.split())
        if len(v) < 2 or not _HAS_WORD.search(v):
            raise ValueError("query must contain at least 2 characters of text")
        return v


class FeedbackIn(BaseModel):
    question_id: int
    helpful: bool
