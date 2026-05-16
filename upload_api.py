import os
import PyPDF2
import psycopg2
from pgvector.psycopg2 import register_vector
from fastapi import FastAPI, UploadFile, File, HTTPException
from dotenv import load_dotenv

load_dotenv()

# Conexão com banco local
conn = psycopg2.connect(
    host=os.getenv("DB_HOST_PYTHON", "localhost"),
    port=os.getenv("DB_PORT_PYTHON", "5433"),
    dbname=os.getenv("DB_NAME_PYTHON", "ragpython"),
    user=os.getenv("DB_USER_PYTHON", "postgres"),
    password=os.getenv("DB_PASSWORD_PYTHON", "senha123")
)
register_vector(conn)
cur = conn.cursor()

# Criar tabela se não existir (com vector(768))
cur.execute("""
    CREATE TABLE IF NOT EXISTS documentos (
        id SERIAL PRIMARY KEY,
        nome TEXT,
        conteudo TEXT,
        embedding vector(768)
    )
""")
conn.commit()

app = FastAPI(title="Upload PDF para RAG Local")

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Apenas PDF é permitido")

    # Extrai texto do PDF
    pdf_reader = PyPDF2.PdfReader(file.file)
    texto_completo = ""
    for page in pdf_reader.pages:
        texto_completo += page.extract_text() or ""

    if not texto_completo.strip():
        raise HTTPException(400, "PDF sem texto extraível")

    # Gera embedding via Ollama (nomic-embed-text)
    import ollama
    embedding = ollama.embeddings(model="nomic-embed-text", prompt=texto_completo)["embedding"]

    # Salva no banco
    cur.execute(
        "INSERT INTO documentos (nome, conteudo, embedding) VALUES (%s, %s, %s)",
        (file.filename, texto_completo, embedding)
    )
    conn.commit()

    return {"status": "ok", "nome": file.filename, "tokens": len(texto_completo.split())}

@app.get("/documentos")
def listar_documentos():
    cur.execute("SELECT id, nome, LEFT(conteudo, 100) FROM documentos")
    return {"documentos": cur.fetchall()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)