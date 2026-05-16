import json
import os
import re
from dataclasses import dataclass

import requests


RESPOSTA_INSUFICIENTE = "Não há informação suficiente nos documentos para responder esta pergunta."

ENTIDADE_KEYS = ("empresas", "cargos", "tecnologias", "certificacoes", "formacao")

TECH_ALIASES = {
    "amazon web services": "AWS",
    "aws lambda": "Lambda",
    "amazon lambda": "Lambda",
    "amazon ec2": "EC2",
    "amazon s3": "S3",
    "simple storage service": "S3",
    "amazon dynamodb": "DynamoDB",
    "amazon kinesis": "Kinesis",
    "amazon sqs": "SQS",
    "amazon sns": "SNS",
}

AWS_TECHS = {
    "aws",
    "lambda",
    "ec2",
    "s3",
    "dynamodb",
    "kinesis",
    "sqs",
    "sns",
    "cloudwatch",
    "cloudformation",
    "iam",
    "ecs",
    "eks",
    "rds",
    "api gateway",
}

KNOWN_TECHS = [
    "AWS",
    "Amazon Web Services",
    "Lambda",
    "EC2",
    "S3",
    "DynamoDB",
    "Kinesis",
    "SQS",
    "SNS",
    "CloudWatch",
    "CloudFormation",
    "IAM",
    "ECS",
    "EKS",
    "RDS",
    "API Gateway",
    "Azure",
    "GCP",
    "Java",
    "Python",
    "FastAPI",
    "Docker",
    "Kubernetes",
    "PostgreSQL",
    "Kafka",
    "Redis",
    "Spring",
    "React",
    "Node.js",
]


@dataclass
class Experiencia:
    empresa: str
    cargo: str | None
    periodo: str | None
    tecnologias: list[str]
    evidencia: str


def normalizar_nome(valor: str) -> str:
    return re.sub(r"\s+", " ", str(valor or "").strip())


def normalizar_tecnologia(valor: str) -> str:
    valor = normalizar_nome(valor)
    return TECH_ALIASES.get(valor.lower(), valor)


def dedupe_preservando_ordem(itens: list[str]) -> list[str]:
    vistos = set()
    saida = []
    for item in itens:
        item = normalizar_nome(item)
        chave = item.lower()
        if item and chave not in vistos:
            vistos.add(chave)
            saida.append(item)
    return saida


def init_factual_schema(cur) -> None:
    cur.execute("""
        CREATE TABLE IF NOT EXISTS experiencias (
            id SERIAL PRIMARY KEY,
            documento_nome TEXT NOT NULL,
            empresa TEXT NOT NULL,
            cargo TEXT,
            periodo TEXT,
            tecnologias TEXT[] DEFAULT '{}',
            evidencia TEXT NOT NULL,
            created_at TIMESTAMPTZ DEFAULT NOW()
        )
    """)
    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_experiencias_empresa_lower
        ON experiencias (LOWER(empresa))
    """)
    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_experiencias_tecnologias
        ON experiencias USING GIN (tecnologias)
    """)


_PROMPT_EXPERIENCIAS = """Extraia experiências profissionais do currículo abaixo.
Retorne APENAS JSON válido, sem markdown, sem texto extra.

Formato obrigatório:
{{
  "experiencias": [
    {{
      "empresa": "nome da empresa empregadora ou cliente",
      "cargo": "cargo ou null",
      "periodo": "periodo ou null",
      "tecnologias": ["tecnologias usadas nessa empresa"],
      "evidencia": "trecho literal curto que comprova"
    }}
  ]
}}

Regras:
- Não coloque serviços, tecnologias ou produtos como empresa.
- Lambda, EC2, S3, DynamoDB, Kinesis, SQS e SNS são tecnologias AWS, não empresas.
- Inclua apenas experiências com evidência textual no currículo.
- Se uma tecnologia aparecer no mesmo bloco da empresa/projeto, associe-a à experiência.

Texto:
{texto}

JSON:"""


def _json_do_llm(prompt: str) -> dict | None:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        return None
    try:
        resp = requests.post(
            "https://api.deepseek.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
            },
            timeout=45,
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"]
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
        return json.loads(raw)
    except Exception:
        return None


def extrair_experiencias_llm(texto: str) -> list[Experiencia]:
    experiencias: list[Experiencia] = []
    vistos = set()
    blocos = [texto[i:i + 7000] for i in range(0, len(texto), 6500)]
    for bloco in blocos:
        if len(bloco.strip()) < 80:
            continue
        payload = _json_do_llm(_PROMPT_EXPERIENCIAS.format(texto=bloco))
        if not payload:
            continue
        for item in payload.get("experiencias", []):
            empresa = normalizar_nome(item.get("empresa"))
            evidencia = normalizar_nome(item.get("evidencia"))
            if not empresa or not evidencia:
                continue
            tecnologias = item.get("tecnologias") or []
            if isinstance(tecnologias, str):
                tecnologias = [tecnologias]
            exp = Experiencia(
                empresa=empresa,
                cargo=normalizar_nome(item.get("cargo")) or None,
                periodo=normalizar_nome(item.get("periodo")) or None,
                tecnologias=dedupe_preservando_ordem([normalizar_tecnologia(t) for t in tecnologias]),
                evidencia=evidencia[:2500],
            )
            chave = (exp.empresa.lower(), (exp.periodo or "").lower(), exp.evidencia[:120].lower())
            if chave not in vistos:
                vistos.add(chave)
                experiencias.append(exp)
    return experiencias


def tecnologias_no_texto(texto: str) -> list[str]:
    encontradas = []
    for tech in KNOWN_TECHS:
        if re.search(rf"(?<![\w.+-]){re.escape(tech)}(?![\w.+-])", texto, flags=re.IGNORECASE):
            encontradas.append(normalizar_tecnologia(tech))
    return dedupe_preservando_ordem(encontradas)


def extrair_experiencias_fallback(texto: str, entidades: dict) -> list[Experiencia]:
    empresas = entidades.get("empresas") or []
    if isinstance(empresas, str):
        empresas = [empresas]

    experiencias = []
    vistos = set()
    for empresa in dedupe_preservando_ordem(empresas):
        pattern = re.compile(
            rf"(.{{0,900}}\b{re.escape(empresa)}\b.{{0,2200}})",
            flags=re.IGNORECASE | re.DOTALL,
        )
        for match in pattern.finditer(texto):
            evidencia = normalizar_nome(match.group(1))
            techs = tecnologias_no_texto(evidencia)
            chave = (empresa.lower(), evidencia[:120].lower())
            if chave not in vistos:
                vistos.add(chave)
                experiencias.append(
                    Experiencia(
                        empresa=empresa,
                        cargo=None,
                        periodo=None,
                        tecnologias=techs,
                        evidencia=evidencia[:2500],
                    )
                )
    return experiencias


def extrair_experiencias(texto: str, entidades: dict) -> list[Experiencia]:
    experiencias = extrair_experiencias_llm(texto)
    if experiencias:
        return experiencias
    return extrair_experiencias_fallback(texto, entidades)


def salvar_experiencias(conn, documento_nome: str, experiencias: list[Experiencia]) -> None:
    cur = conn.cursor()
    cur.execute("DELETE FROM experiencias WHERE documento_nome = %s", (documento_nome,))
    for exp in experiencias:
        cur.execute(
            """
            INSERT INTO experiencias
                (documento_nome, empresa, cargo, periodo, tecnologias, evidencia)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (documento_nome, exp.empresa, exp.cargo, exp.periodo, exp.tecnologias, exp.evidencia),
        )
    cur.close()


def carregar_entidades_globais(conn) -> dict:
    cur = conn.cursor()
    cur.execute("SELECT DISTINCT entidades FROM documentos WHERE entidades IS NOT NULL AND entidades != 'null'")
    rows = cur.fetchall()
    cur.close()

    todas = {k: [] for k in ENTIDADE_KEYS}
    vistos = {k: set() for k in ENTIDADE_KEYS}
    for row in rows:
        try:
            ent = json.loads(row[0]) if isinstance(row[0], str) else row[0]
        except Exception:
            continue
        if not isinstance(ent, dict):
            continue
        for chave in ENTIDADE_KEYS:
            itens = ent.get(chave, [])
            if isinstance(itens, str):
                itens = [itens]
            for item in itens:
                item_str = normalizar_nome(item)
                chave_lower = item_str.lower()
                if item_str and chave_lower not in vistos[chave]:
                    vistos[chave].add(chave_lower)
                    todas[chave].append(item_str)
    return todas


def detectar_tecnologias_na_pergunta(pergunta: str, entidades: dict | None = None) -> list[str]:
    candidatos = list(KNOWN_TECHS)
    if entidades:
        candidatos.extend(entidades.get("tecnologias") or [])
    achadas = []
    for tech in dedupe_preservando_ordem(candidatos):
        termo = re.escape(tech.lower())
        if re.search(rf"(?<![\w.+-]){termo}(?![\w.+-])", pergunta.lower()):
            achadas.append(normalizar_tecnologia(tech))
    if re.search(r"(?<![\w.+-])aws(?![\w.+-])", pergunta.lower()):
        achadas.insert(0, "AWS")
    return dedupe_preservando_ordem(achadas)


def pergunta_pede_lista_limpa(pergunta: str) -> bool:
    p = pergunta.lower()
    return any(x in p for x in ["apenas", "somente", "só os nomes", "so os nomes", "liste os nomes"])


def pergunta_factual(pergunta: str) -> bool:
    p = pergunta.lower()
    termos_entidade = [
        "empresa",
        "empresas",
        "trabalhei",
        "trabalhou",
        "onde",
        "tecnologia",
        "tecnologias",
        "stack",
        "ferramenta",
        "linguagem",
        "framework",
        "certifica",
        "certificado",
        "formação",
        "formacao",
        "faculdade",
        "universidade",
    ]
    return any(t in p for t in termos_entidade)


def buscar_empresas_por_tecnologias(conn, tecnologias: list[str]) -> list[str]:
    if not tecnologias:
        return []
    techs_norm = [t.lower() for t in tecnologias]
    usar_aws_expandido = any(t in AWS_TECHS for t in techs_norm)

    cur = conn.cursor()
    cur.execute(
        """
        SELECT DISTINCT empresa
        FROM experiencias
        WHERE EXISTS (
            SELECT 1
            FROM unnest(tecnologias) AS t
            WHERE LOWER(t) = ANY(%s)
               OR (%s AND LOWER(t) = ANY(%s))
               OR (%s AND LOWER(t) LIKE 'aws%%')
        )
        ORDER BY empresa
        """,
        (techs_norm, usar_aws_expandido, list(AWS_TECHS), usar_aws_expandido),
    )
    rows = cur.fetchall()
    cur.close()
    return [r[0] for r in rows]


def buscar_empresas_por_tecnologias_em_chunks(conn, entidades: dict, tecnologias: list[str]) -> list[str]:
    empresas = entidades.get("empresas", [])
    if isinstance(empresas, str):
        empresas = [empresas]
    empresas = dedupe_preservando_ordem(empresas)
    if not empresas or not tecnologias:
        return []

    termos = {t.lower() for t in tecnologias}
    if any(t in AWS_TECHS for t in termos):
        termos.update(AWS_TECHS)

    cur = conn.cursor()
    cur.execute("SELECT conteudo FROM documentos")
    chunks = [r[0] or "" for r in cur.fetchall()]
    cur.close()

    encontradas = []
    for empresa in empresas:
        empresa_lower = empresa.lower()
        for chunk in chunks:
            chunk_lower = chunk.lower()
            if empresa_lower in chunk_lower and any(t in chunk_lower for t in termos):
                encontradas.append(empresa)
                break
    return dedupe_preservando_ordem(encontradas)


def buscar_todas_empresas(conn) -> list[str]:
    cur = conn.cursor()
    cur.execute("SELECT DISTINCT empresa FROM experiencias ORDER BY empresa")
    rows = cur.fetchall()
    cur.close()
    return [r[0] for r in rows]


def buscar_tecnologias_por_empresa(conn, empresa: str) -> list[str]:
    cur = conn.cursor()
    cur.execute(
        """
        SELECT tecnologias
        FROM experiencias
        WHERE LOWER(empresa) LIKE LOWER(%s)
        """,
        (f"%{empresa}%",),
    )
    techs = []
    for row in cur.fetchall():
        techs.extend(row[0] or [])
    cur.close()
    return dedupe_preservando_ordem(techs)


def responder_factual(conn, pergunta: str, entidades: dict) -> dict | None:
    p = pergunta.lower()
    techs = detectar_tecnologias_na_pergunta(pergunta, entidades)

    if any(t in p for t in ["empresa", "empresas", "trabalhei", "trabalhou", "onde"]):
        empresas = buscar_empresas_por_tecnologias(conn, techs) if techs else buscar_todas_empresas(conn)
        if not empresas and techs:
            empresas = buscar_empresas_por_tecnologias_em_chunks(conn, entidades, techs)
        if not empresas and not techs:
            empresas = entidades.get("empresas", [])
        if not empresas:
            return {"resposta": RESPOSTA_INSUFICIENTE, "fonte": "estruturado"}
        resposta = "\n".join(empresas) if pergunta_pede_lista_limpa(pergunta) else "\n".join(f"- {e}" for e in empresas)
        return {"resposta": resposta, "fonte": "estruturado", "empresas": empresas, "tecnologias_consultadas": techs}

    if any(t in p for t in ["tecnologia", "tecnologias", "stack", "ferramenta", "linguagem", "framework"]):
        empresas_mencionadas = [e for e in buscar_todas_empresas(conn) if e.lower() in p]
        if empresas_mencionadas:
            techs_resp = []
            for empresa in empresas_mencionadas:
                techs_resp.extend(buscar_tecnologias_por_empresa(conn, empresa))
            techs_resp = dedupe_preservando_ordem(techs_resp)
        else:
            techs_resp = entidades.get("tecnologias", [])
        if not techs_resp:
            return {"resposta": RESPOSTA_INSUFICIENTE, "fonte": "estruturado"}
        resposta = "\n".join(techs_resp) if pergunta_pede_lista_limpa(pergunta) else "\n".join(f"- {t}" for t in techs_resp)
        return {"resposta": resposta, "fonte": "estruturado", "tecnologias": techs_resp}

    if any(t in p for t in ["certifica", "certificado"]):
        certificacoes = entidades.get("certificacoes", [])
        if certificacoes:
            return {"resposta": "\n".join(certificacoes), "fonte": "estruturado", "certificacoes": certificacoes}
        return {"resposta": RESPOSTA_INSUFICIENTE, "fonte": "estruturado"}

    if any(t in p for t in ["formação", "formacao", "faculdade", "universidade"]):
        formacao = entidades.get("formacao", [])
        if formacao:
            return {"resposta": "\n".join(formacao), "fonte": "estruturado", "formacao": formacao}
        return {"resposta": RESPOSTA_INSUFICIENTE, "fonte": "estruturado"}

    return None
