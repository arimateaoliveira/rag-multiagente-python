# 🤖 RAG Multiagente

**Sistema RAG (Retrieval-Augmented Generation) com múltiplos agentes inteligentes para análise e consulta de documentos curriculares.**

Transforme currículos em conhecimento estruturado e consultável. Faça perguntas em linguagem natural e receba respostas baseadas exclusivamente no conteúdo dos documentos — sem alucinações, sem invenções.

---

## ✨ Funcionalidades

- **Upload multi-formato** — PDF, DOCX e TXT com extração inteligente de texto
- **Detecção automática de seções** — Experiência, Formação, Habilidades, Certificações, Idiomas
- **Extração de entidades via LLM** — Empresas, cargos, tecnologias, certificações e formação acadêmica
- **Busca vetorial** — Embeddings semânticos com Ollama + pgvector para recuperação contextual
- **Pipeline multiagente** — Agentes CrewAI especializados em pesquisa e revisão de documentos
- **Respostas determinísticas** — Para perguntas factuais (empresas, tecnologias), o sistema consulta a base estruturada sem LLM
- **Grounding automático** — Validação de que toda resposta está ancorada nos documentos

---

## 🧱 Arquitetura de Componentes

```mermaid
graph TB
    subgraph "👤 Usuário"
        U[Cliente HTTP]
    end

    subgraph "🌐 API Layer — FastAPI :8001"
        API["/upload<br/>Upload de documentos"]
        LIST["/documentos<br/>Listagem"]
        EXP["/experiencias<br/>Experiências extraídas"]
        ASK["/perguntar<br/>Ask — RAG Pipeline"]
    end

    subgraph "🧠 Extração & Processamento"
        EXTRACTOR[Extrator de Texto<br/>pdfplumber · python-docx]
        SPACY[Detector de Seções<br/>spaCy pt_core_news_lg]
        ENTITIES[Extrator de Entidades<br/>DeepSeek API]
        CHUNKER[Chunker Inteligente<br/>Agrupa por parágrafos]
    end

    subgraph "🔢 Embedding"
        OLLAMA[Ollama<br/>nomic-embed-text<br/>768 dimensões]
    end

    subgraph "🗄️ Armazenamento"
        PG[(PostgreSQL + pgvector<br/>documentos · experiencias)]
    end

    subgraph "🔍 Pipeline RAG"
        RETRIEVER[Busca Vetorial<br/>cosine similarity ≤> operator]
        FACTUAL[Responder Factual<br/>Consulta SQL estruturada]
        CREW[Multiagente CrewAI<br/>Pesquisador + Revisor]
        VALIDATOR[Validador de Grounding<br/>similaridade cosseno]
    end

    U -->|POST /upload| API
    U -->|GET /documentos| LIST
    U -->|GET /experiencias| EXP
    U -->|POST /perguntar| ASK

    API --> EXTRACTOR
    EXTRACTOR --> SPACY
    SPACY --> ENTITIES
    ENTITIES --> CHUNKER
    CHUNKER --> OLLAMA
    OLLAMA --> PG

    LIST --> PG
    EXP --> PG

    ASK --> FACTUAL
    FACTUAL -->|pergunta factual| PG
    FACTUAL -->|resposta direta| U
    ASK -->|pergunta aberta| RETRIEVER
    RETRIEVER -->|consulta vetorial| PG
    RETRIEVER --> CREW
    CREW -->|Pesquisador → Revisor| VALIDATOR
    VALIDATOR -->|resposta grounded| U
    VALIDATOR -->|alucinação detectada| U

    style PG fill:#336791,stroke:#1a1a1a,color:#fff
    style OLLAMA fill:#d4c5f0,stroke:#1a1a1a
    style CREW fill:#ff6b6b,stroke:#1a1a1a,color:#fff
    style FACTUAL fill:#51cf66,stroke:#1a1a1a
    style VALIDATOR fill:#ffd43b,stroke:#1a1a1a
```

## 🔄 Fluxo de Processamento

### Upload de Documento

```
PDF/DOCX/TXT  →  Extração de Texto  →  Detecção de Seções  →  Extração de Entidades (DeepSeek)
     ↓
Chunking Inteligente  →  Embedding (Ollama)  →  PostgreSQL + pgvector
     ↓
Extração de Experiências  →  Tabela experencias (estruturada)
```

### Pergunta & Resposta (Ask)

```
Pergunta  →  É factual?
              ├─ Sim → Consulta SQL estruturada → Resposta direta
              └─ Não → Busca Vetorial (top-20 chunks)
                           ↓
                       CrewAI Multiagente
                       ├─ Agente Pesquisador: seleciona trechos relevantes
                       └─ Agente Revisor: produz resposta final
                           ↓
                       Validação de Grounding
                       ├─ Passou → Resposta final
                       └─ Falhou → "Não há informação suficiente"
```

## 🛠️ Stack Tecnológica

| Camada | Tecnologia | Propósito |
|--------|-----------|-----------|
| **API** | FastAPI + Uvicorn | Servidor HTTP assíncrono, rotas REST |
| **Multiagente** | CrewAI | Orquestração de agentes Pesquisador e Revisor |
| **LLM** | DeepSeek Chat API | Extração de entidades, respostas abertas |
| **Embeddings** | Ollama (nomic-embed-text) | Vetores de 768 dimensões para busca semântica |
| **NLP** | spaCy (pt_core_news_lg) | Detecção de seções em português |
| **Banco** | PostgreSQL 15+ + pgvector | Armazenamento relacional + vetorial |
| **PDF** | pdfplumber + PyPDF2 | Extração de texto de currículos |
| **DOCX** | python-docx | Extração de texto de documentos Word |
| **Validação** | NumPy | Similaridade cosseno para grounding |

## 🚀 Como Executar

### Pré-requisitos

- **Python 3.12+**
- **PostgreSQL 15+** com extensão **pgvector**
- **Ollama** instalado e rodando localmente
- **Chave de API DeepSeek**

### 1. Clone o repositório

```bash
git clone <repo-url>
cd rag-multiagente-python
```

### 2. Configure o ambiente

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m spacy download pt_core_news_lg
```

### 3. Configure as variáveis de ambiente

Crie um arquivo `.env` na raiz:

```env
DB_HOST_PYTHON=localhost
DB_PORT_PYTHON=5432
DB_NAME_PYTHON=ragpython
DB_USER_PYTHON=postgres
DB_PASSWORD_PYTHON=sua_senha
DEEPSEEK_API_KEY=sk-sua-chave-aqui
```

### 4. Prepare o banco de dados

```bash
# Instale a extensão pgvector no PostgreSQL
psql -U postgres -c "CREATE DATABASE ragpython;"
psql -U postgres -d ragpython -c "CREATE EXTENSION vector;"
```

### 5. Inicie o Ollama

```bash
ollama pull nomic-embed-text
ollama serve
```

### 6. Execute a API

```bash
python main.py
```

A API estará disponível em `http://localhost:8001`.

## 📡 Endpoints da API

### `POST /upload`
Faz upload de um currículo (PDF, DOCX ou TXT).

```bash
curl -X POST http://localhost:8001/upload \
  -F "file=@curriculo.pdf"
```

**Resposta:**
```json
{
  "status": "ok",
  "nome": "curriculo.pdf",
  "chunks": 8,
  "secoes": ["experiencia", "formacao", "habilidades"],
  "entidades": {
    "empresas": ["Nubank", "iFood"],
    "tecnologias": ["AWS", "Python", "Kafka"]
  },
  "experiencias": [
    {
      "empresa": "Nubank",
      "cargo": "Engenheiro de Software Sênior",
      "periodo": "2022 - 2025",
      "tecnologias": ["AWS", "Python", "Kafka"]
    }
  ]
}
```

### `GET /documentos`
Lista todos os documentos armazenados.

### `GET /experiencias`
Lista todas as experiências profissionais extraídas.

### `POST /perguntar`
Faz uma pergunta sobre os documentos.

```bash
curl -X POST http://localhost:8001/perguntar \
  -H "Content-Type: application/json" \
  -d '{"pergunta": "Quais empresas a pessoa trabalhou com AWS?"}'
```

**Resposta:**
```json
{
  "resposta": "- Nubank\n- iFood",
  "fonte": "estruturado",
  "empresas": ["Nubank", "iFood"],
  "tecnologias_consultadas": ["AWS"]
}
```

### `GET /`
Health check da API.

## 🧪 Modo CLI

Para testes rápidos sem a API:

```bash
python agentes_upgraded.py
```

Digite sua pergunta e receba a resposta processada pelo pipeline multiagente completo.

## 🔒 Segurança contra Alucinações

O sistema implementa múltiplas camadas de proteção:

1. **Caminho determinístico** — Perguntas factuais (empresas, tecnologias, certificações) são respondidas diretamente via SQL, sem LLM
2. **Prompt restritivo** — O LLM é instruído a nunca inventar e a declarar explicitamente quando não há informação
3. **Validação de Grounding** — Toda resposta do LLM é verificada contra os chunks originais por similaridade cosseno
4. **Validação de entidades** — Nomes de empresa na resposta são checados contra as entidades extraídas; entidades não reconhecidas acionam fallback

## 📁 Estrutura do Projeto

```
.
├── main.py                  # API principal FastAPI (porta 8001)
├── factual_resume.py        # Extração de experiências e respostas estruturadas
├── agentes_upgraded.py      # Pipeline multiagente com CrewAI
├── retriever_python.py      # Busca vetorial com pgvector
├── upload_api.py            # API auxiliar de upload (porta 8002)
├── requirements.txt         # Dependências Python
├── .env                     # Variáveis de ambiente (não versionado)
└── .gitignore               # Arquivos ignorados pelo git
```

---

Feito com 💜 — RAG Multiagente
