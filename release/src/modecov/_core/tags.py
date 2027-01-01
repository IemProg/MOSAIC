"""Member spec -> directory tag (import-light; usable from the scorer envs)."""
from .members import MemberSpec


def member_tag(spec: str) -> str:
    return MemberSpec.parse(spec).tag
