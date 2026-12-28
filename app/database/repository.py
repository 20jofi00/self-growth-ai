from sqlalchemy import select

from app.database.db import async_session
from app.database.models import Conversation, Message, Roles


async def create_conversation() -> int:
    async with async_session() as session:
        conversation = Conversation()
        session.add(conversation)
        await session.commit()
        return conversation.id


async def save_message(
    conversation_id: int,
    role: Roles,
    content: str,
) -> None:
    async with async_session() as session:
        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
        )
        session.add(message)
        await session.commit()


async def get_messages(conversation_id: int) -> list[Message]:
    async with async_session() as session:
        data = await session.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.id)
        )
        return list(data.scalars().all())


async def save_exchange(
    conversation_id: int,
    question: str,
    answer: str,
) -> None:
    async with async_session.begin() as session:
        session.add_all(
            [
                Message(
                    conversation_id=conversation_id,
                    role=Roles.USER,
                    content=question,
                ),
                Message(
                    conversation_id=conversation_id,
                    role=Roles.ASSISTANT,
                    content=answer,
                ),
            ]
        )
