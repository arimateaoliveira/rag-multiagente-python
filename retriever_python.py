import os
import ollama
import psycopg2
from dotenv import load_dotenv

load_dotenv()


def _connect():
    return psycopg2.connect(
        host=os.getenv("DB_HOST_PYTHON", os.getenv("DB_HOST", "localhost")),
        port=int(os.getenv("DB_PORT_PYTHON", os.getenv("DB_PORT", "5433"))),
        dbname=os.getenv("DB_NAME_PYTHON", os.getenv("DB_NAME", "ragpython")),
        user=os.getenv("DB_USER_PYTHON", os.getenv("DB_USER", "postgres")),
        password=os.getenv("DB_PASSWORD_PYTHON", os.getenv("DB_PASSWORD", "senha123")),
    )


def connect_db():
    return _connect()


def embed_text(text: str):
    model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    response = ollama.embeddings(model=model, prompt=text)
    return response['embedding']


def buscar_documentos(pergunta: str, k: int = 20):
    query_emb = embed_text(pergunta)
    emb_str = '[' + ','.join(map(str, query_emb)) + ']'

    conn = _connect()
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT conteudo, secoes, entidades,
                   1 - (embedding <=> %s::vector) as similarity
            FROM documentos
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """, (emb_str, emb_str, k))
        return cur.fetchall()
    finally:
        conn.close()
