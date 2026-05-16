import os
import json
import re
import numpy as np
import ollama
from crewai import Agent, Crew, Task
from crewai.llm import LLM
from dotenv import load_dotenv

from factual_resume import carregar_entidades_globais, pergunta_factual, responder_factual
from retriever_python import buscar_documentos, connect_db

load_dotenv()

FINAL_TAGS = ("FIM_PESQUISA", "FIM_ANALISE", "FIM_REVISAO")


def _normalizar_pergunta(pergunta) -> str:
    if isinstance(pergunta, dict):
        pergunta = next(iter(pergunta.values()), "")
    if not isinstance(pergunta, str):
        raise ValueError("Pergunta deve ser um texto.")
    pergunta = pergunta.strip()
    if not pergunta:
        raise ValueError("Pergunta não pode ser vazia.")
    return pergunta


def _criar_llm() -> LLM:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("Variável de ambiente DEEPSEEK_API_KEY não configurada.")
    return LLM(
        model="deepseek/deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key=api_key,
        temperature=0.1,
        timeout=60,
    )


def _extrair_entidades_consolidadas(resultados: list) -> dict:
    todas = {"empresas": [], "cargos": [], "tecnologias": [], "certificacoes": [], "formacao": []}
    vistos = {k: set() for k in todas}
    for row in resultados:
        entidades_raw = row[2]
        if not entidades_raw:
            continue
        try:
            ent = json.loads(entidades_raw) if isinstance(entidades_raw, str) else entidades_raw
        except Exception:
            continue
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
    return todas


def _verificar_groundness(resposta: str, chunks: list[str], threshold: float = 0.5) -> bool:
    if not chunks:
        return False
    emb_resposta = ollama.embeddings(model="nomic-embed-text", prompt=resposta)["embedding"]
    for chunk in chunks:
        emb_chunk = ollama.embeddings(model="nomic-embed-text", prompt=chunk)["embedding"]
        sim = np.dot(emb_resposta, emb_chunk) / (
            np.linalg.norm(emb_resposta) * np.linalg.norm(emb_chunk)
        )
        if sim >= threshold:
            return True
    return False


def _extrair_citacoes(chunks: list[str], max_citacoes: int = 2) -> list[str]:
    return chunks[:max_citacoes]


def _limpar_resposta_final(texto: str) -> str:
    for tag in FINAL_TAGS:
        texto = texto.replace(tag, "")
    return texto.replace("**", "").strip()


def _validar_resposta_contra_entidades(resposta: str, entidades: dict) -> str:
    empresas_entidade = [e.lower() for e in entidades.get("empresas", [])]
    techs_entidade = [t.lower() for t in entidades.get("tecnologias", [])]

    palavras_empresa = re.findall(r"[A-Z][a-zà-ú]+(?:\s[A-Z][a-zà-ú]+)*", resposta)
    for cand in palavras_empresa:
        cand_lower = cand.lower()
        if (
            len(cand) > 3
            and cand_lower not in empresas_entidade
            and cand_lower not in [
                "não", "há", "informação", "suficiente", "para", "responder", "esta",
                "pergunta", "com", "base", "nos", "documentos", "contexto", "entidades",
                "exclusivamente", "presentes", "acima", "extraídas", "extraidas",
                "sobre", "sua", "são", "das", "dos", "das", "mais", "mas",
            ]
        ):
            return "Não há informação suficiente nos documentos para responder esta pergunta."

    return resposta


def _responder_deterministico(pergunta: str, entidades: dict, chunks: list[str]) -> str | None:
    pergunta_lower = pergunta.lower()

    if any(p in pergunta_lower for p in ["empresa", "empresas", "trabalhou", "trabalhei", "onde"]):
        techs_lista_fixa = ["AWS", "Azure", "GCP", "Java", "Python"]
        techs_na_pergunta = [
            t for t in dict.fromkeys(entidades.get("tecnologias", []) + techs_lista_fixa)
            if t.lower() in pergunta_lower
        ]
        if techs_na_pergunta:
            empresas_filtradas = []
            for emp in entidades.get("empresas", []):
                emp_lower = emp.lower()
                for chunk in chunks:
                    chunk_lower = chunk.lower()
                    if emp_lower in chunk_lower and any(t.lower() in chunk_lower for t in techs_na_pergunta):
                        empresas_filtradas.append(emp)
                        break
            if empresas_filtradas:
                techs_str = ", ".join(techs_na_pergunta)
                return f"Empresas onde trabalhou com {techs_str}:\n" + "\n".join(f"- {e}" for e in empresas_filtradas)

        if entidades.get("empresas"):
            return "Empresas onde trabalhou:\n" + "\n".join(f"- {e}" for e in entidades["empresas"])

    if any(p in pergunta_lower for p in ["tecnologia", "stack", "stacks", "ferramenta", "linguagem", "framework"]):
        if entidades.get("tecnologias"):
            return "Tecnologias mencionadas:\n" + "\n".join(f"- {t}" for t in entidades["tecnologias"])

    if any(p in pergunta_lower for p in ["certifica", "certificado"]):
        if entidades.get("certificacoes"):
            return "Certificações:\n" + "\n".join(f"- {c}" for c in entidades["certificacoes"])

    if any(p in pergunta_lower for p in ["formação", "formacao", "faculdade", "universidade"]):
        if entidades.get("formacao"):
            return "Formação acadêmica:\n" + "\n".join(f"- {f}" for f in entidades["formacao"])

    return None


def responder(pergunta: str) -> str:
    pergunta = _normalizar_pergunta(pergunta)
    if pergunta_factual(pergunta):
        conn = connect_db()
        try:
            entidades_globais = carregar_entidades_globais(conn)
            resposta_factual = responder_factual(conn, pergunta, entidades_globais)
            if resposta_factual:
                return resposta_factual["resposta"]
        finally:
            conn.close()

    resultados = buscar_documentos(pergunta, k=20)
    chunks = [r[0] for r in resultados]
    entidades = _extrair_entidades_consolidadas(resultados)

    resp_deterministica = _responder_deterministico(pergunta, entidades, chunks)
    if resp_deterministica:
        return resp_deterministica

    contexto = "\n\n".join(chunks[:8])
    resumo_entidades = json.dumps(entidades, ensure_ascii=False, indent=2)

    llm = _criar_llm()

    pesquisador = Agent(
        role="Pesquisador de Documentos",
        goal="Buscar nos documentos trechos relevantes para a pergunta",
        backstory=(
            "Você recebe trechos dos documentos e entidades extraídas. "
            "Use APENAS as informações fornecidas. Não invente."
        ),
        llm=llm,
        verbose=False,
    )

    revisor = Agent(
        role="Revisor de Documentos",
        goal="Produzir resposta final baseada exclusivamente nos dados",
        backstory=(
            "Escreva resposta curta e objetiva em português. "
            "Texto puro, sem markdown. "
            "NUNCA invente. Se não houver informação suficiente, responda: "
            "'Não há informação suficiente nos documentos para responder esta pergunta.'"
        ),
        llm=llm,
        verbose=False,
    )

    task_pesquisa = Task(
        description=(
            f"Pergunta: '{pergunta}'\n\n"
            f"TRECHOS DOS DOCUMENTOS:\n{contexto}\n\n"
            f"ENTIDADES EXTRAÍDAS:\n{resumo_entidades}\n\n"
            "Selecione APENAS os trechos com informação que responda diretamente a pergunta."
        ),
        expected_output="Trechos relevantes dos documentos",
        agent=pesquisador,
    )

    task_revisao = Task(
        description=(
            f"Com base na pesquisa, responda: '{pergunta}'\n"
            "Responda APENAS com fatos dos trechos. Não invente."
        ),
        expected_output="Resposta profissional e direta baseada nos documentos",
        agent=revisor,
        context=[task_pesquisa],
    )

    crew = Crew(
        agents=[pesquisador, revisor],
        tasks=[task_pesquisa, task_revisao],
        verbose=False,
    )

    try:
        resultado = crew.kickoff()
    except Exception as exc:
        raise RuntimeError(f"Falha ao executar pipeline: {exc}") from exc

    final = getattr(resultado, "raw", None) or str(resultado)
    final = _limpar_resposta_final(final)

    final = _validar_resposta_contra_entidades(final, entidades)

    if chunks and not _verificar_groundness(final, chunks):
        citacoes = _extrair_citacoes(chunks)
        if citacoes:
            final = (
                "Não há informação suficiente nos documentos para responder esta pergunta. "
                "Conteúdo disponível:\n" + "\n\n".join(citacoes[:2])
            )
        else:
            final = "Não há informação suficiente nos documentos para responder esta pergunta."

    return final


if __name__ == "__main__":
    pergunta = input("Digite sua pergunta sobre os documentos: ")
    resposta = responder(pergunta)
    print("\n" + "=" * 60)
    print("RESPOSTA:")
    print("=" * 60)
    print(resposta)
