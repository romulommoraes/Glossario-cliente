import csv
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import requests

from classificador_relacoes import ResolvedorClassificacaoRelacoes


# =================================================================================
# 1. MODELOS
# =================================================================================

@dataclass
class CampoMetadata:
    """
    Representa os metadados consolidados de um campo lido dos arquivos CSV.

    Atributos:
    - tabela: nome lógico da tabela/origem (derivado do nome do arquivo)
    - campo: nome técnico/original da coluna
    - nome_amigavel: rótulo amigável em português, preservando acentos
    - tipo: tipo inferido a partir da amostra da coluna
    - sinonimias: termos tratados como equivalência forte
    - campos_relacionados: termos semanticamente próximos, mas não equivalentes
    - redundancia_potencial: termos quase equivalentes, candidatos a duplicidade
    - descricao_campo: descrição opcional do campo
    """
    tabela: str
    campo: str
    nome_amigavel: str = ""
    tipo: str = ""
    sinonimias: list[str] | None = None
    campos_relacionados: list[str] | None = None
    redundancia_potencial: list[str] | None = None
    descricao_campo: str = ""

    def to_dict_export(self) -> dict[str, Any]:
        return {
            "Tabela": self.tabela,
            "Campo": self.campo,
            "Nome Amigável": self.nome_amigavel,
            "Tipo": self.tipo,
            "Sinonimias": ", ".join(self.sinonimias or []),
            "Campos Relacionados": ", ".join(self.campos_relacionados or []),
            "Redundância Potencial": ", ".join(self.redundancia_potencial or []),
            "Descrição do Campo": self.descricao_campo or "",
        }


# =================================================================================
# 2. CONFIGURAÇÃO
# =================================================================================

class Configuracao:
    """
    Responsável por carregar e validar o config.json.
    """

    def __init__(self, caminho_config: Path):
        if not caminho_config.exists():
            raise FileNotFoundError(f"Config não encontrado: {caminho_config}")

        with open(caminho_config, "r", encoding="utf-8") as f:
            self.raw = json.load(f)

        self.input_dir = Path(self.raw.get("input_dir", "inputs"))
        self.output_dir = Path(self.raw.get("output_dir", "outputs"))
        self.csv_files = self.raw.get("csv_files", [])
        self.xlsx_dicionario = self.raw.get("xlsx_dicionario", "")
        self.modo_descricao = str(self.raw.get("modo_descricao", "nenhum")).strip().lower()
        self.dicionario = self.raw.get("dicionario", {})
        self.llm = self.raw.get("llm", {})
        self.normalizacao = self.raw.get("normalizacao", {})
        self.semantica = self.raw.get("semantica", {})
        self.classificacao_relacoes = self.raw.get("classificacao_relacoes", {})

        self._validar()

    def _validar(self) -> None:
        modos_validos = {"nenhum", "dicionario", "llm", "dicionario+llm"}
        if self.modo_descricao not in modos_validos:
            raise ValueError(
                f"modo_descricao inválido: {self.modo_descricao}. "
                f"Use um destes: {', '.join(sorted(modos_validos))}"
            )

        if self.semantica.get("enabled", False):
            motor_semantico = str(self.semantica.get("motor", "")).strip().lower()
            motores_validos = {"sentence_transformers", "wordnet"}
            if motor_semantico not in motores_validos:
                raise ValueError(
                    f"Motor semântico inválido: {motor_semantico}. "
                    f"Use um destes: {', '.join(sorted(motores_validos))}"
                )

        if self.classificacao_relacoes.get("enabled", False):
            motor_relacoes = str(self.classificacao_relacoes.get("motor", "nenhum")).strip().lower()
            motores_validos = {"nenhum", "lexico_vetorial"}
            if motor_relacoes not in motores_validos:
                raise ValueError(
                    f"Classificador de relações inválido: {motor_relacoes}. "
                    f"Use um destes: {', '.join(sorted(motores_validos))}"
                )


# =================================================================================
# 3. LEITURA DE METADADOS DOS CSVs
# =================================================================================

class LeitorMetadados:
    """
    Lê arquivos CSV e extrai metadados básicos dos campos.
    """

    def extrair_de_csv(
        self,
        caminho_csv: Path,
        separador: str = ",",
        encoding: str = "utf-8",
        linhas_amostra: int = 30,
    ) -> list[CampoMetadata]:
        try:
            df = pd.read_csv(caminho_csv, nrows=linhas_amostra, sep=separador, encoding=encoding)
        except UnicodeDecodeError:
            df = pd.read_csv(caminho_csv, nrows=linhas_amostra, sep=separador, encoding="latin-1")
        except Exception as e:
            print(f"[ERRO] Falha ao ler {caminho_csv.name}: {e}")
            return []

        campos: list[CampoMetadata] = []
        for coluna in df.columns:
            tipo_inferido = self._inferir_tipo(df[coluna])
            campos.append(
                CampoMetadata(
                    tabela=caminho_csv.stem,
                    campo=str(coluna),
                    tipo=tipo_inferido,
                    sinonimias=[],
                    campos_relacionados=[],
                    redundancia_potencial=[],
                )
            )
        return campos

    def _inferir_tipo(self, serie: pd.Series) -> str:
        try:
            tipo = str(serie.dtype).lower()

            if "int" in tipo:
                return "inteiro"
            if "float" in tipo:
                return "decimal"
            if "bool" in tipo:
                return "booleano"
            if "datetime" in tipo:
                return "datahora"

            amostra = serie.dropna().astype(str).head(20).tolist()
            if not amostra:
                return "texto"

            if all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", v.strip()) for v in amostra):
                return "data"

            if all(re.fullmatch(r"\d{2}/\d{2}/\d{4}", v.strip()) for v in amostra):
                return "data"

            if all(re.fullmatch(r"\d+([.,]\d+)?", v.strip()) for v in amostra):
                return "numérico"

            return "texto"
        except Exception:
            return "texto"


# =================================================================================
# 4. NORMALIZAÇÃO DE NOMES
# =================================================================================

class NormalizadorNomes:
    """
    Gera nomes amigáveis em português preservando acentos e cedilha.
    """

    ABREVIACOES = {
        "vlr": "valor",
        "qtd": "quantidade",
        "qtde": "quantidade",
        "dt": "data",
        "dth": "data hora",
        "dh": "data hora",
        "cod": "código",
        "cd": "código",
        "num": "número",
        "nr": "número",
        "desc": "descrição",
        "ds": "descrição",
        "obs": "observação",
        "cpf": "CPF",
        "cnpj": "CNPJ",
        "id": "ID",
        "pct": "percentual",
        "perc": "percentual",
        "vl": "valor",
        "tx": "taxa",
        "dtini": "data início",
        "dtfim": "data fim",
        "uf": "UF",
    }

    TERMOS_FIXOS = {
        "data": "Data",
        "codigo": "Código",
        "descricao": "Descrição",
        "numero": "Número",
        "informacao": "Informação",
        "operacao": "Operação",
        "liquidacao": "Liquidação",
        "custodia": "Custódia",
        "taxa": "Taxa",
        "percentual": "Percentual",
        "inicio": "Início",
        "fim": "Fim",
        "referencia": "Referência",
        "cliente": "Cliente",
        "saldo": "Saldo",
        "valor": "Valor",
        "quantidade": "Quantidade",
    }

    PREPOSICOES_MINUSCULAS = {"de", "da", "do", "das", "dos", "e", "em", "para", "por", "com"}

    def processar(self, campos: list[CampoMetadata]) -> None:
        for campo in campos:
            campo.nome_amigavel = self._gerar_nome_amigavel(campo.campo)

    def _gerar_nome_amigavel(self, nome_original: str) -> str:
        texto = str(nome_original).strip()
        texto = re.sub(r"(?<=[a-záàâãéêíóôõúç])(?=[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ])", " ", texto)
        texto = re.sub(r"(?<=[A-Z])(?=[A-Z][a-záàâãéêíóôõúç])", " ", texto)
        texto = re.sub(r"[_\-.\/\\]+", " ", texto)
        texto = re.sub(r"\s+", " ", texto).strip()

        tokens = []
        for bruto in texto.split():
            expandido = self._expandir_token(bruto)
            tokens.extend(expandido.split())

        tokens = self._refinar_expressao(tokens)
        tokens_formatados = [self._formatar_palavra(tok, i) for i, tok in enumerate(tokens)]
        return re.sub(r"\s+", " ", " ".join(tokens_formatados)).strip()

    def _expandir_token(self, token: str) -> str:
        token_limpo = token.strip()
        token_base = self._sem_acentos(token_limpo).lower()

        if token_base in self.ABREVIACOES:
            return self.ABREVIACOES[token_base]

        token_quebrado = re.sub(r"(?<=\D)(?=\d)|(?<=\d)(?=\D)", " ", token_limpo)
        partes = token_quebrado.split()

        partes_expandidas = []
        for p in partes:
            p_base = self._sem_acentos(p).lower()
            partes_expandidas.append(self.ABREVIACOES.get(p_base, p))

        return " ".join(partes_expandidas)

    def _refinar_expressao(self, tokens: list[str]) -> list[str]:
        if len(tokens) >= 2:
            primeiro = self._sem_acentos(tokens[0]).lower()
            segundo = self._sem_acentos(tokens[1]).lower()

            if primeiro == "data" and segundo not in self.PREPOSICOES_MINUSCULAS:
                return [tokens[0], "de"] + tokens[1:]

            if primeiro == "valor" and segundo not in self.PREPOSICOES_MINUSCULAS:
                return [tokens[0], "de"] + tokens[1:]

        return tokens

    def _formatar_palavra(self, palavra: str, indice: int) -> str:
        base = self._sem_acentos(palavra).lower()

        if palavra.upper() in {"CPF", "CNPJ", "ID", "UF"}:
            return palavra.upper()
        if indice > 0 and base in self.PREPOSICOES_MINUSCULAS:
            return base
        if base in self.TERMOS_FIXOS:
            return self.TERMOS_FIXOS[base]
        return palavra.capitalize()

    def _sem_acentos(self, texto: str) -> str:
        return "".join(
            c for c in unicodedata.normalize("NFD", texto)
            if unicodedata.category(c) != "Mn"
        )


# =================================================================================
# 5. SINONÍMIA HEURÍSTICA BASE
# =================================================================================

class ResolvedorSinonimias:
    """
    Resolve sinonímias heurísticas simples a partir de um mapa fixo.
    """

    MAPA_SINONIMOS = {
        "data": ["dt", "período", "data referência", "competência", "vencimento"],
        "valor": ["montante", "quantia", "saldo", "cifra", "importe"],
        "cliente": ["consumidor", "contratante", "empresa", "tomador"],
        "operação": ["transação", "contrato", "movimentação", "negócio"],
        "juros": ["taxa", "rendimento", "remuneração", "encargo"],
        "custodiante": ["banco", "instituição", "agente de custódia"],
        "código": ["id", "identificador", "chave"],
        "descrição": ["detalhe", "resumo", "texto explicativo"],
        "percentual": ["porcentagem", "alíquota", "taxa percentual"],
    }

    def aplicar(self, campos: list[CampoMetadata]) -> None:
        for campo in campos:
            nome = self._normalizar_match(campo.nome_amigavel)
            sinonimos = set(campo.sinonimias or [])

            for termo, relacionados in self.MAPA_SINONIMOS.items():
                termo_norm = self._normalizar_match(termo)
                if termo_norm in nome:
                    sinonimos.update(relacionados)

            campo.sinonimias = sorted(sinonimos)

    def _normalizar_match(self, texto: str) -> str:
        texto = texto.lower().strip()
        texto = "".join(
            c for c in unicodedata.normalize("NFD", texto)
            if unicodedata.category(c) != "Mn"
        )
        return re.sub(r"\s+", " ", texto)


# =================================================================================
# 6. CONTRATO DOS MOTORES SEMÂNTICOS
# =================================================================================

class MotorSemanticoBase:
    def enriquecer_sinonimias(self, campos: list[CampoMetadata]) -> None:
        raise NotImplementedError

    def sugerir_descricao(self, campo: CampoMetadata) -> str:
        raise NotImplementedError


# =================================================================================
# 7. MOTOR SEMÂNTICO: SENTENCE TRANSFORMERS
# =================================================================================

class MotorSemanticoSentenceTransformer(MotorSemanticoBase):
    """
    Motor semântico baseado em embeddings vetoriais.
    """

    def __init__(
        self,
        model_name: str,
        similarity_threshold: float = 0.72,
        max_sinonimos_por_campo: int = 6,
    ):
        self.model_name = model_name
        self.similarity_threshold = float(similarity_threshold)
        self.max_sinonimos_por_campo = int(max_sinonimos_por_campo)
        self._model = None

    def _obter_modelo(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError(
                    "sentence-transformers não está instalado. "
                    "Execute: pip install sentence-transformers"
                ) from e

            print(f"[INFO] Carregando modelo semântico: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)

        return self._model

    def enriquecer_sinonimias(self, campos: list[CampoMetadata]) -> None:
        if not campos:
            return

        modelo = self._obter_modelo()
        textos = [self._texto_representativo(campo) for campo in campos]
        embeddings = modelo.encode(textos, convert_to_tensor=True)

        try:
            from sentence_transformers import util
        except ImportError as e:
            raise ImportError("sentence-transformers não está instalado corretamente.") from e

        matriz = util.cos_sim(embeddings, embeddings)

        for i, campo in enumerate(campos):
            candidatos: list[tuple[str, float]] = []

            for j in range(len(campos)):
                if i == j:
                    continue

                score = float(matriz[i][j])
                if score >= self.similarity_threshold:
                    nome_relacionado = campos[j].nome_amigavel.strip()
                    if nome_relacionado and nome_relacionado != campo.nome_amigavel:
                        candidatos.append((nome_relacionado, score))

            candidatos.sort(key=lambda x: x[1], reverse=True)
            sinonimos_existentes = set(campo.sinonimias or [])
            novos = []

            for nome, _score in candidatos[: self.max_sinonimos_por_campo]:
                if nome not in sinonimos_existentes:
                    novos.append(nome)

            campo.sinonimias = sorted(sinonimos_existentes.union(novos))

    def sugerir_descricao(self, campo: CampoMetadata) -> str:
        nome = campo.nome_amigavel.strip()
        tipo = campo.tipo.strip().lower()

        if not nome:
            return ""

        nome_lower = nome.lower()
        if "data" in nome_lower:
            return f"Campo de data relacionado a {nome_lower}."
        if "valor" in nome_lower:
            return f"Campo numérico referente a {nome_lower}."
        if "taxa" in nome_lower or "percentual" in nome_lower:
            return f"Campo que representa taxa ou percentual de {nome_lower}."
        if tipo:
            return f"Campo do tipo {tipo} referente a {nome_lower}."
        return f"Campo referente a {nome_lower}."

    def _texto_representativo(self, campo: CampoMetadata) -> str:
        partes = [campo.nome_amigavel or "", campo.campo or "", campo.tipo or ""]
        return " | ".join([p.strip() for p in partes if p and p.strip()])


# =================================================================================
# 8. MOTOR SEMÂNTICO: WORDNET
# =================================================================================

class MotorSemanticoWordNet(MotorSemanticoBase):
    """
    Motor semântico baseado em WordNet via NLTK.
    """

    def __init__(self, language: str = "por", max_sinonimos_por_campo: int = 6):
        self.language = language
        self.max_sinonimos_por_campo = int(max_sinonimos_por_campo)
        self._validado = False

    def _validar_recursos(self) -> None:
        if self._validado:
            return

        try:
            from nltk.corpus import wordnet as wn
            wn.synsets("teste")
            self._validado = True
        except LookupError as e:
            raise LookupError(
                "Recursos do WordNet não encontrados. Execute no Python:\n"
                "import nltk\n"
                "nltk.download('wordnet')\n"
                "nltk.download('omw-1.4')"
            ) from e
        except ImportError as e:
            raise ImportError("nltk não está instalado. Execute: pip install nltk") from e

    def enriquecer_sinonimias(self, campos: list[CampoMetadata]) -> None:
        self._validar_recursos()

        try:
            from nltk.corpus import wordnet as wn
        except ImportError as e:
            raise ImportError("nltk não está instalado corretamente.") from e

        for campo in campos:
            sinonimos_existentes = set(campo.sinonimias or [])
            tokens = self._extrair_tokens_relevantes(campo.nome_amigavel)
            coletados = set()

            for token in tokens:
                synsets = wn.synsets(token, lang=self.language)
                for syn in synsets:
                    for lema in syn.lemma_names(self.language):
                        lema_limpo = self._limpar_lema(lema)
                        if lema_limpo:
                            coletados.add(lema_limpo)

            coletados.discard(campo.nome_amigavel.strip())
            novos = sorted(coletados)[: self.max_sinonimos_por_campo]
            campo.sinonimias = sorted(sinonimos_existentes.union(novos))

    def sugerir_descricao(self, campo: CampoMetadata) -> str:
        nome = campo.nome_amigavel.strip()
        return f"Campo relacionado a {nome.lower()}." if nome else ""

    def _extrair_tokens_relevantes(self, texto: str) -> list[str]:
        tokens = re.findall(r"[A-Za-zÀ-ÿ0-9]+", (texto or "").lower())
        ignorar = {"de", "da", "do", "das", "dos", "e", "em", "para", "com"}
        return [t for t in tokens if len(t) > 2 and t not in ignorar]

    def _limpar_lema(self, lema: str) -> str:
        lema = (lema or "").replace("_", " ").strip()
        return lema[:1].upper() + lema[1:] if lema else ""


# =================================================================================
# 9. RESOLVEDOR SEMÂNTICO
# =================================================================================

class ResolvedorSemantico:
    """
    Resolve e executa o motor semântico selecionado no config.json.
    """

    def __init__(self, config_semantica: dict[str, Any]):
        self.config_semantica = config_semantica or {}
        self.enabled = bool(self.config_semantica.get("enabled", False))
        self.motor_nome = str(self.config_semantica.get("motor", "")).strip().lower()
        self.aplicar_em_sinonimias = bool(self.config_semantica.get("aplicar_em_sinonimias", True))
        self.aplicar_em_descricao = bool(self.config_semantica.get("aplicar_em_descricao", False))
        self._motor: Optional[MotorSemanticoBase] = None

    def obter_motor(self) -> Optional[MotorSemanticoBase]:
        if not self.enabled:
            return None

        if self._motor is not None:
            return self._motor

        if self.motor_nome == "sentence_transformers":
            cfg = self.config_semantica.get("sentence_transformers", {})
            self._motor = MotorSemanticoSentenceTransformer(
                model_name=str(cfg.get("model_name", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")),
                similarity_threshold=float(cfg.get("similarity_threshold", 0.72)),
                max_sinonimos_por_campo=int(cfg.get("max_sinonimos_por_campo", 6)),
            )
            return self._motor

        if self.motor_nome == "wordnet":
            cfg = self.config_semantica.get("wordnet", {})
            self._motor = MotorSemanticoWordNet(
                language=str(cfg.get("language", "por")),
                max_sinonimos_por_campo=int(cfg.get("max_sinonimos_por_campo", 6)),
            )
            return self._motor

        raise ValueError(
            f"Motor semântico inválido: {self.motor_nome}. "
            f"Use 'sentence_transformers' ou 'wordnet'."
        )

    def aplicar_sinonimias(self, campos: list[CampoMetadata]) -> None:
        if not self.enabled or not self.aplicar_em_sinonimias:
            return

        motor = self.obter_motor()
        if motor is None:
            return

        print(f"[INFO] Aplicando motor semântico em sinonímias: {self.motor_nome}")
        motor.enriquecer_sinonimias(campos)

    def sugerir_descricao(self, campo: CampoMetadata) -> str:
        if not self.enabled or not self.aplicar_em_descricao:
            return ""

        motor = self.obter_motor()
        return motor.sugerir_descricao(campo) if motor else ""


# =================================================================================
# 10. LEITOR DE DICIONÁRIO DE DADOS (XLSX OPCIONAL)
# =================================================================================

class LeitorDicionarioDados:
    """
    Lê um XLSX opcional de dicionário de dados.
    """

    def carregar(self, caminho_xlsx: Path) -> dict[tuple[str, str], str]:
        if not caminho_xlsx or not caminho_xlsx.exists():
            return {}

        try:
            df = pd.read_excel(caminho_xlsx)
            colunas_norm = {self._norm(c): c for c in df.columns}

            col_tabela = colunas_norm.get("tabela")
            col_campo = colunas_norm.get("campo")
            col_desc = (
                colunas_norm.get("descricao")
                or colunas_norm.get("descricao do campo")
                or colunas_norm.get("descrição")
                or colunas_norm.get("descrição do campo")
            )

            if not col_tabela or not col_campo or not col_desc:
                print("[AVISO] XLSX encontrado, mas não possui colunas esperadas.")
                return {}

            mapa: dict[tuple[str, str], str] = {}
            for _, row in df.iterrows():
                tabela = str(row[col_tabela]).strip()
                campo = str(row[col_campo]).strip()
                desc = str(row[col_desc]).strip()

                if tabela and campo and desc and desc.lower() != "nan":
                    mapa[(tabela.lower(), campo.lower())] = desc

            return mapa
        except Exception as e:
            print(f"[AVISO] Falha ao ler dicionário XLSX: {e}")
            return {}

    def _norm(self, texto: str) -> str:
        texto = str(texto).strip().lower()
        texto = "".join(
            c for c in unicodedata.normalize("NFD", texto)
            if unicodedata.category(c) != "Mn"
        )
        return re.sub(r"\s+", " ", texto)


# =================================================================================
# 11. CLIENTE LLM LOCAL (OPCIONAL)
# =================================================================================

class ClienteLLM:
    """
    Cliente simples para backend LLM local.
    """

    def __init__(self, habilitado: bool, provider: str, base_url: str, model: str, timeout: int = 60):
        self.habilitado = habilitado
        self.provider = provider.lower().strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = int(timeout)

    def gerar_descricao(self, campo: CampoMetadata) -> str:
        if not self.habilitado:
            return ""
        if self.provider == "ollama":
            return self._gerar_ollama(campo)
        return ""

    def _gerar_ollama(self, campo: CampoMetadata) -> str:
        prompt = f"""
Você é um especialista em modelagem de dados de negócio.

Gere uma descrição curta, clara e corporativa em português para o campo abaixo.

Tabela: {campo.tabela}
Campo técnico: {campo.campo}
Nome amigável: {campo.nome_amigavel}
Tipo: {campo.tipo}

Regras:
- Responda em uma única frase.
- Não invente excesso de contexto.
- Se o nome for ambíguo, descreva de forma genérica e útil.
- Não use markdown.
""".strip()

        try:
            url = f"{self.base_url}/api/generate"
            payload = {"model": self.model, "prompt": prompt, "stream": False}
            response = requests.post(url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            return str(data.get("response", "")).strip()
        except Exception as e:
            print(f"[AVISO] Falha ao consultar LLM para {campo.campo}: {e}")
            return ""


# =================================================================================
# 12. ENRIQUECIMENTO DE DESCRIÇÃO
# =================================================================================

class EnriquecedorDescricao:
    """
    Resolve a descrição final do campo combinando dicionário, semântica e LLM.
    """

    def __init__(
        self,
        modo: str,
        mapa_dicionario: dict[tuple[str, str], str],
        cliente_llm: ClienteLLM,
        resolvedor_semantico: Optional[ResolvedorSemantico] = None,
    ):
        self.modo = modo
        self.mapa_dicionario = mapa_dicionario
        self.cliente_llm = cliente_llm
        self.resolvedor_semantico = resolvedor_semantico

    def aplicar(self, campos: list[CampoMetadata]) -> None:
        for campo in campos:
            desc_dict = self._buscar_dicionario(campo)
            desc_semantica = self._buscar_semantica(campo)

            if self.modo == "nenhum":
                campo.descricao_campo = ""
            elif self.modo == "dicionario":
                campo.descricao_campo = desc_dict
            elif self.modo == "llm":
                campo.descricao_campo = self.cliente_llm.gerar_descricao(campo)
            elif self.modo == "dicionario+llm":
                campo.descricao_campo = desc_dict or desc_semantica or self.cliente_llm.gerar_descricao(campo)
            else:
                campo.descricao_campo = desc_dict or desc_semantica

    def _buscar_dicionario(self, campo: CampoMetadata) -> str:
        return self.mapa_dicionario.get((campo.tabela.lower(), campo.campo.lower()), "")

    def _buscar_semantica(self, campo: CampoMetadata) -> str:
        return self.resolvedor_semantico.sugerir_descricao(campo) if self.resolvedor_semantico else ""


# =================================================================================
# 13. EXPORTAÇÃO
# =================================================================================

class Exportador:
    """
    Exporta o resultado consolidado em CSV e JSON.
    """

    def exportar_csv(self, campos: list[CampoMetadata], caminho_saida: Path, delimiter: str = ";") -> None:
        caminho_saida.parent.mkdir(parents=True, exist_ok=True)
        colunas = [
            "Tabela",
            "Campo",
            "Nome Amigável",
            "Tipo",
            "Sinonimias",
            "Campos Relacionados",
            "Redundância Potencial",
            "Descrição do Campo",
        ]

        with open(caminho_saida, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=colunas, delimiter=delimiter)
            writer.writeheader()
            for campo in campos:
                writer.writerow(campo.to_dict_export())

    def exportar_json(self, campos: list[CampoMetadata], caminho_saida: Path) -> None:
        caminho_saida.parent.mkdir(parents=True, exist_ok=True)
        payload = [campo.to_dict_export() for campo in campos]
        with open(caminho_saida, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)


# =================================================================================
# 14. ORQUESTRADOR PRINCIPAL
# =================================================================================

class PipelineDicionario:
    """
    Orquestra todo o pipeline.
    """

    def __init__(self, config: Configuracao):
        self.config = config
        self.leitor = LeitorMetadados()
        self.normalizador = NormalizadorNomes()
        self.resolvedor_sinonimias = ResolvedorSinonimias()
        self.leitor_dicionario = LeitorDicionarioDados()

        llm_cfg = self.config.llm
        self.cliente_llm = ClienteLLM(
            habilitado=bool(llm_cfg.get("enabled", False)),
            provider=str(llm_cfg.get("provider", "ollama")),
            base_url=str(llm_cfg.get("base_url", "http://localhost:11434")),
            model=str(llm_cfg.get("model", "qwen2.5:3b")),
            timeout=int(llm_cfg.get("timeout", 60)),
        )

        self.resolvedor_semantico = ResolvedorSemantico(self.config.semantica)
        self.resolvedor_classificacao_relacoes = ResolvedorClassificacaoRelacoes(self.config.classificacao_relacoes)
        self.exportador = Exportador()

    def executar(self) -> None:
        input_dir = self.config.input_dir
        output_dir = self.config.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        print("[INFO] Iniciando pipeline...")
        print(f"[INFO] Pasta de entrada: {input_dir.resolve()}")
        print(f"[INFO] Pasta de saída:   {output_dir.resolve()}")
        print(f"[INFO] Modo descrição:   {self.config.modo_descricao}")

        if self.config.semantica.get("enabled", False):
            print(f"[INFO] Motor semântico: {self.config.semantica.get('motor', '')}")

        if self.config.classificacao_relacoes.get("enabled", False):
            print(f"[INFO] Classificador de relações: {self.config.classificacao_relacoes.get('motor', '')}")

        arquivos_csv = self._resolver_arquivos_csv()
        if not arquivos_csv:
            print("[AVISO] Nenhum CSV encontrado para processamento.")
            return

        todos_campos: list[CampoMetadata] = []
        for arquivo in arquivos_csv:
            print(f"[INFO] Lendo arquivo: {arquivo.name}")
            campos = self.leitor.extrair_de_csv(
                caminho_csv=arquivo,
                separador=str(self.config.raw.get("csv_delimiter", ",")),
                encoding=str(self.config.raw.get("csv_encoding", "utf-8")),
                linhas_amostra=int(self.config.raw.get("sample_rows", 30)),
            )
            todos_campos.extend(campos)

        self.normalizador.processar(todos_campos)
        self.resolvedor_sinonimias.aplicar(todos_campos)
        self.resolvedor_semantico.aplicar_sinonimias(todos_campos)
        self.resolvedor_classificacao_relacoes.aplicar(todos_campos)

        mapa_dict = {}
        if self.config.xlsx_dicionario:
            caminho_xlsx = input_dir / self.config.xlsx_dicionario
            mapa_dict = self.leitor_dicionario.carregar(caminho_xlsx)

        enriquecedor = EnriquecedorDescricao(
            modo=self.config.modo_descricao,
            mapa_dicionario=mapa_dict,
            cliente_llm=self.cliente_llm,
            resolvedor_semantico=self.resolvedor_semantico,
        )
        enriquecedor.aplicar(todos_campos)

        todos_campos = self._ordenar_campos(todos_campos)

        caminho_csv_saida = output_dir / str(self.config.raw.get("output_csv_name", "dicionario_dados.csv"))
        caminho_json_saida = output_dir / str(self.config.raw.get("output_json_name", "dicionario_dados.json"))

        self.exportador.exportar_csv(
            todos_campos,
            caminho_csv_saida,
            delimiter=str(self.config.raw.get("output_csv_delimiter", ";")),
        )
        self.exportador.exportar_json(todos_campos, caminho_json_saida)

        print(f"[OK] {len(todos_campos)} campos processados.")
        print(f"[OK] CSV  gerado em: {caminho_csv_saida}")
        print(f"[OK] JSON gerado em: {caminho_json_saida}")

    def _resolver_arquivos_csv(self) -> list[Path]:
        input_dir = self.config.input_dir
        if self.config.csv_files:
            arquivos = [input_dir / nome for nome in self.config.csv_files]
            existentes = [a for a in arquivos if a.exists()]
            faltantes = [a.name for a in arquivos if not a.exists()]
            if faltantes:
                print(f"[AVISO] Arquivos não encontrados e ignorados: {', '.join(faltantes)}")
            return existentes
        return sorted(input_dir.glob("*.csv"))

    def _ordenar_campos(self, campos: list[CampoMetadata]) -> list[CampoMetadata]:
        return sorted(campos, key=lambda c: (c.tabela.lower(), c.campo.lower()))


# =================================================================================
# 15. MAIN
# =================================================================================

def main() -> None:
    base_dir = Path(__file__).resolve().parent
    caminho_config = base_dir / "config.json"

    try:
        config = Configuracao(caminho_config)
        pipeline = PipelineDicionario(config)
        pipeline.executar()
    except Exception as e:
        print(f"[ERRO FATAL] {e}")


if __name__ == "__main__":
    main()
