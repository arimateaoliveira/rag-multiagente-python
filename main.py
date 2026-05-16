import os
import re
import io
import json
import ollama
import psycopg2
import pdfplumber
from docx import Document
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from pgvector.psycopg2 import register_vector
from contextlib import asynccontextmanager

from factual_resume import (
    RESPOSTA_INSUFICIENTE,
    carregar_entidades_globais,
    extrair_experiencias,
    init_factual_schema,
    pergunta_factual,
    responder_factual,
    salvar_experiencias,
)

load_dotenv()

DB_HOST = os.getenv("DB_HOST_PYTHON", "localhost")
DB_PORT = os.getenv("DB_PORT_PYTHON", "5433")
DB_NAME = os.getenv("DB_NAME_PYTHON", "ragpython")
DB_USER = os.getenv("DB_USER_PYTHON", "postgres")
DB_PASS = os.getenv("DB_PASSWORD_PYTHON", "senha123")

def get_db_connection():
    conn = psycopg2.connect(
        host=DB_HOST, port=DB_PORT, dbname=DB_NAME,
        user=DB_USER, password=DB_PASS
    )
    register_vector(conn)
    return conn

def init_db():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS documentos (
            id SERIAL PRIMARY KEY,
            nome TEXT,
            conteudo TEXT,
            secoes TEXT,
            entidades TEXT,
            embedding vector(768)
        )
    """)
    init_factual_schema(cur)
    conn.commit()
    cur.close()
    conn.close()

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(title="RAG Multiagente + Upload", lifespan=lifespan)

# ─── Extração multi-formato ────────────────────────────────────────

def extrair_texto(arquivo: UploadFile) -> str:
    nome = arquivo.filename.lower()
    conteudo = arquivo.file.read()

    if nome.endswith(".pdf"):
        return _extrair_pdf(conteudo)
    elif nome.endswith(".docx"):
        return _extrair_docx(conteudo)
    elif nome.endswith(".txt"):
        return conteudo.decode("utf-8", errors="replace")
    else:
        raise HTTPException(400, f"Formato não suportado: {nome}")

def _extrair_pdf(conteudo: bytes) -> str:
    with pdfplumber.open(io.BytesIO(conteudo)) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)

def _extrair_docx(conteudo: bytes) -> str:
    doc = Document(io.BytesIO(conteudo))
    return "\n".join(p.text for p in doc.paragraphs)

# ─── Detecção de seções via spaCy ──────────────────────────────────

try:
    import spacy
    _nlp = spacy.load("pt_core_news_lg")
except Exception:
    _nlp = None

_SECOES_PADRAO = {
    "experiencia": "Experiência Profissional",
    "formacao": "Formação Acadêmica",
    "educacao": "Formação Acadêmica",
    "certificacoes": "Certificações",
    "certificados": "Certificações",
    "cursos": "Certificações",
    "habilidades": "Habilidades Técnicas",
    "competencias": "Habilidades Técnicas",
    "idiomas": "Idiomas",
    "resumo": "Resumo",
    "objetivo": "Objetivo",
}

def detectar_secoes(texto: str) -> dict[str, list[str]]:
    secoes: dict[str, list[str]] = {}
    lines = texto.split("\n")
    secao_atual = "Geral"
    buffer = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        chave = stripped.lower().rstrip(":").strip()
        if chave in _SECOES_PADRAO:
            if buffer:
                secoes.setdefault(secao_atual, []).extend(buffer)
            secao_atual = _SECOES_PADRAO[chave]
            buffer = []
            continue

        if _nlp:
            doc = _nlp(stripped[:200])
            for ent in doc.ents:
                if ent.label_ == "MISC" and ent.text.lower().rstrip(":").strip() in _SECOES_PADRAO:
                    if buffer:
                        secoes.setdefault(secao_atual, []).extend(buffer)
                    secao_atual = _SECOES_PADRAO[ent.text.lower().rstrip(":").strip()]
                    buffer = []
                    break

        buffer.append(stripped)

    if buffer:
        secoes.setdefault(secao_atual, []).extend(buffer)

    return secoes

# ─── Extração de entidades via LLM ──────────────────────────────────

_PROMPT_ENTIDADES = """Extraia as seguintes entidades do texto de currículo abaixo.
Retorne APENAS um JSON válido, sem markdown, sem ```, sem texto extra.

Use null se uma categoria não tiver dados.

Categorias:
- empresas: lista de nomes de empresas onde a pessoa trabalhou
- cargos: lista de cargos ocupados  
- tecnologias: lista de tecnologias, ferramentas, linguagens, frameworks
- certificacoes: lista de certificações
- formacao: lista de formações acadêmicas

Texto:
{texto}

JSON:"""

def extrair_entidades(texto: str) -> dict:
    todas = {"empresas": [], "cargos": [], "tecnologias": [], "certificacoes": [], "formacao": []}
    vistos = {k: set() for k in todas}
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        return todas

    blocos = [texto[i:i+4000] for i in range(0, len(texto), 3500)]
    import requests as _req

    for bloco in blocos:
        if len(bloco) < 50:
            continue
        prompt = _PROMPT_ENTIDADES.format(texto=bloco)
        try:
            resp = _req.post(
                "https://api.deepseek.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": "deepseek-chat", "messages": [{"role": "user", "content": prompt}], "temperature": 0.0},
                timeout=30,
            )
            raw = resp.json()["choices"][0]["message"]["content"]
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
            ent = json.loads(raw)
            for chave in todas:
                itens = ent.get(chave, [])
                if isinstance(itens, str):
                    itens = [itens]
                for item in itens:
                    item_str = str(item).strip()
                    chave_lower = item_str.lower()
                    if item_str and chave_lower not in vistos[chave]:
                        vistos[chave].add(chave_lower)
                        todas[chave].append(item_str)
        except Exception:
            continue

    return todas


# ─── Chunking inteligente ──────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 900):
    if not text or not isinstance(text, str):
        return []
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if not lines:
        return [text[:chunk_size]]

    grupos = []
    buffer = ""
    for line in lines:
        if len(line) <= 70 and not line.endswith((".", ":", ")", ",")):
            if buffer and len(buffer) > 30:
                grupos.append(buffer)
            buffer = line + "\n"
        else:
            buffer += line + "\n"

    if buffer:
        grupos.append(buffer)

    chunks = []
    current = ""
    for g in grupos:
        if len(current) + len(g) < chunk_size:
            current += g
        else:
            if current.strip():
                chunks.append(current.strip())
            current = g
    if current.strip():
        chunks.append(current.strip())

    return chunks if chunks else [text[:chunk_size]]


def _remover_documento_existente(cur, nome: str) -> None:
    cur.execute("DELETE FROM experiencias WHERE documento_nome = %s", (nome,))
    cur.execute("DELETE FROM documentos WHERE nome = %s", (nome,))

# ─── Upload ────────────────────────────────────────────────────────

@app.post("/upload")
async def upload_documento(file: UploadFile = File(...)):
    texto = extrair_texto(file)
    if not texto.strip():
        raise HTTPException(400, "Documento sem texto extraível")

    secoes = detectar_secoes(texto)
    entidades = extrair_entidades(texto)
    experiencias = extrair_experiencias(texto, entidades)
    chunks = chunk_text(texto, chunk_size=900)

    if not chunks:
        raise HTTPException(400, "Nenhum chunk foi gerado.")

    conn = get_db_connection()
    cur = conn.cursor()
    secoes_json = json.dumps(secoes, ensure_ascii=False)
    entidades_json = json.dumps(entidades, ensure_ascii=False)

    _remover_documento_existente(cur, file.filename)

    for i, chunk in enumerate(chunks):
        try:
            embedding = ollama.embeddings(model="nomic-embed-text", prompt=chunk)["embedding"]
            cur.execute(
                "INSERT INTO documentos (nome, conteudo, secoes, entidades, embedding) VALUES (%s, %s, %s, %s, %s)",
                (file.filename, chunk, secoes_json, entidades_json, embedding)
            )
        except Exception as e:
            print(f"Erro no chunk {i}: {e}")

    salvar_experiencias(conn, file.filename, experiencias)

    conn.commit()
    cur.close()
    conn.close()

    return {
        "status": "ok",
        "nome": file.filename,
        "chunks": len(chunks),
        "secoes": list(secoes.keys()),
        "entidades": {k: v for k, v in entidades.items() if v},
        "experiencias": [
            {
                "empresa": exp.empresa,
                "cargo": exp.cargo,
                "periodo": exp.periodo,
                "tecnologias": exp.tecnologias,
            }
            for exp in experiencias
        ],
    }

# ─── Listar documentos ────────────────────────────────────────────

@app.get("/documentos")
def listar_documentos():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, nome, LEFT(conteudo, 100), LEFT(entidades, 200) FROM documentos")
    docs = [
        {"id": r[0], "nome": r[1], "preview": r[2], "entidades_resumo": r[3]}
        for r in cur.fetchall()
    ]
    cur.close()
    conn.close()
    return {"documentos": docs}


@app.get("/experiencias")
def listar_experiencias():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT documento_nome, empresa, cargo, periodo, tecnologias, LEFT(evidencia, 220)
        FROM experiencias
        ORDER BY documento_nome, empresa
    """)
    experiencias = [
        {
            "documento": r[0],
            "empresa": r[1],
            "cargo": r[2],
            "periodo": r[3],
            "tecnologias": r[4] or [],
            "evidencia_preview": r[5],
        }
        for r in cur.fetchall()
    ]
    cur.close()
    conn.close()
    return {"experiencias": experiencias}

# ─── Busca vetorial ───────────────────────────────────────────────

def buscar_documentos(pergunta: str, k: int = 20):
    emb = ollama.embeddings(model="nomic-embed-text", prompt=pergunta)["embedding"]
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT conteudo, secoes, entidades,
               1 - (embedding <=> %s::vector) as distancia
        FROM documentos
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """, (emb, emb, k))
    resultados = cur.fetchall()
    cur.close()
    conn.close()
    return resultados

# ─── Perguntar (RAG determinístico) ───────────────────────────────

@app.post("/perguntar")
def perguntar(request: dict):
    pergunta = str(request.get("pergunta", "")).strip()
    if not pergunta:
        raise HTTPException(400, "Campo 'pergunta' obrigatório")

    conn = get_db_connection()
    entidades = carregar_entidades_globais(conn)
    if pergunta_factual(pergunta):
        resposta_factual = responder_factual(conn, pergunta, entidades)
        conn.close()
        if resposta_factual:
            return resposta_factual
    else:
        conn.close()

    # ─── Fallback: busca vetorial + LLM para perguntas abertas ───
    resultados = buscar_documentos(pergunta, k=20)
    if not resultados:
        return {"resposta": "Nenhum documento encontrado."}

    chunks = [r[0] for r in resultados]

    contexto = "\n\n".join(chunks[:8])
    resumo_entidades = json.dumps(entidades, ensure_ascii=False, indent=2)
    prompt = f"""Pergunta: {pergunta}

Contexto dos documentos:
{contexto}

Entidades extraídas dos documentos:
{resumo_entidades}

Responda APENAS com informações PRESENTES no contexto e nas entidades acima.
NÃO invente, NÃO complete, NÃO deduza nomes, empresas, tecnologias ou datas.
Se não houver informação suficiente, responda exatamente:
'Nao ha informacao suficiente nos documentos para responder esta pergunta.'"""

    try:
        from crewai import Agent, Task, Crew
        from crewai.llm import LLM

        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY não configurada")

        llm = LLM(
            model="deepseek/deepseek-chat",
            base_url="https://api.deepseek.com/v1",
            api_key=os.environ.get("DEEPSEEK_API_KEY"),
            temperature=0.1,
        )

        agente = Agent(
            role="Assistente de Documentos",
            goal="Responder perguntas baseado APENAS nos documentos",
            backstory=(
                "Você usa exclusivamente o contexto fornecido e as entidades extraídas. "
                "NUNCA invente informações. Responda APENAS com fatos presentes. "
                "Se não houver informação suficiente, diga exatamente: "
                "'Não há informação suficiente nos documentos para responder esta pergunta.'"
            ),
            llm=llm,
            verbose=False,
        )
        task = Task(
            description=prompt,
            expected_output="Resposta baseada exclusivamente nos documentos",
            agent=agente,
        )
        crew = Crew(agents=[agente], tasks=[task], verbose=False)
        resultado = crew.kickoff()
        resposta = str(resultado).strip()
    except Exception:
        resposta = RESPOSTA_INSUFICIENTE

    for emp in entidades.get("empresas", []):
        if emp.lower() in resposta.lower():
            break
    else:
        import re as _re
        possiveis_empresas = _re.findall(r"[A-Z][a-zà-ú]+(?:\s[A-Z][a-zà-ú]+)*", resposta)
        for cand in possiveis_empresas:
            if (
                len(cand) > 3
                and cand.lower() not in [e.lower() for e in entidades.get("empresas", [])]
                and cand.lower() not in ["não", "há", "informação", "suficiente", "para", "responder", "esta", "pergunta", "com", "base", "nos", "documentos", "contexto", "entidades", "exclusivamente", "presentes", "acima", "extraídas"]
            ):
                resposta = "Não há informação suficiente nos documentos para responder esta pergunta."
                break

    return {"resposta": resposta}

# ─── Health check ──────────────────────────────────────────────────

@app.get("/")
def health():
    return {"status": "API RAG + Upload rodando", "porta": 8001}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
