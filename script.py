import csv
import json
import re
import unicodedata
from dataclasses import dataclass, field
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
    Representa o registro consolidado de um campo do glossário.

    Saídas principais:
    - colunas-base do glossário
    - duas colunas de sugestões de sinonímia, uma por motor
    - classificações adicionais de relação
    - descrição opcional
    """
    tabela: str
    campo: str
    nome_amigavel: str = ""
    tipo: str = ""
    sinonimias_sentence_transformers: list[str] = field(default_factory=list)
    sinonimias_wordnet: list[str] = field(default_factory=list)
    campos_relacionados: list[str] = field(default_factory=list)
    redundancia_potencial: list[str] = field(default_factory=list)
    descricao_campo: str = ""

    def to_dict_export(self) -> dict[str, Any]:
        return {
            "Tabela": self.tabela,
            "Campo": self.campo,
            "Nome Amigável": self.nome_amigavel,
            "Tipo": self.tipo,
            "Sinonímias Sentence Transformers": ", ".join(self.sinonimias_sentence_transformers),
            "Sinonímias WordNet": ", ".join(self.sinonimias_wordnet),
            "Campos Relacionados": ", ".join(self.campos_relacionados),
            "Redundância Potencial": ", ".join(self.redundancia_potencial),
            "Descrição do Campo": self.descricao_campo or "",
        }


# =================================================================================
# 2. CONFIGURAÇÃO
# =================================================================================

class Configuracao:
    """Carrega e valida o config.json."""

    def __init__(self, caminho_config: Path):
        if not caminho_config.exists():
            raise FileNotFoundError(f"Config não encontrado: {caminho_config}")

        with open(caminho_config, "r", encoding="utf-8") as f:
            self.raw = json.load(f)

        self.input_dir = Path(self.raw.get("input_dir", "inputs"))
        self.output_dir = Path(self.raw.get("output_dir", "outputs"))
        self.csv_files = self.raw.get("csv_files", [])
        self.xlsx_dicionario = self.raw.get("xlsx_dicionario", "")
        self.csv_delimiter = str(self.raw.get("csv_delimiter", ","))
        self.csv_encoding = str(self.raw.get("csv_encoding", "utf-8"))
        self.sample_rows = int(self.raw.get("sample_rows", 30))
        self.output_csv_name = str(self.raw.get("output_csv_name", "dicionario_dados.csv"))
        self.output_json_name = str(self.raw.get("output_json_name", "dicionario_dados.json"))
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
                f"modo_descricao inválido: {self.modo_descricao}. Use um destes: {', '.join(sorted(modos_validos))}"
            )

        estrategia = str(self.semantica.get("estrategia_sinonimias", "combinada")).strip().lower()
        estrategias_validas = {"combinada", "nenhuma"}
        if estrategia not in estrategias_validas:
            raise ValueError(
                f"estrategia_sinonimias inválida: {estrategia}. Use um destes: {', '.join(sorted(estrategias_validas))}"
            )


# =================================================================================
# 3. LEITURA DE METADADOS DOS CSVs
# =================================================================================

class LeitorMetadados:
    """Lê CSVs e infere metadados básicos dos campos."""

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
            campos.append(
                CampoMetadata(
                    tabela=caminho_csv.stem,
                    campo=str(coluna),
                    tipo=self._inferir_tipo(df[coluna]),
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
    """Gera nomes amigáveis em português preservando acentos no resultado final."""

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
        "juros": "Juros",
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
            tokens.extend(self._expandir_token(bruto).split())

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
            if primeiro in {"data", "valor"} and segundo not in self.PREPOSICOES_MINUSCULAS:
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
# 5. MOTORES DE SINONÍMIA
# =================================================================================

class MotorSinonimiaBase:
    """Contrato simples para sugestões de sinonímia por motor."""

    def sugerir(self, campos: list[CampoMetadata]) -> None:
        raise NotImplementedError


class MotorSinonimiaSentenceTransformers(MotorSinonimiaBase):
    """
    Sugere até N nomes semanticamente próximos usando embeddings.

    Saída preenchida em:
    - campo.sinonimias_sentence_transformers
    """

    def __init__(self, model_name: str, similarity_threshold: float = 0.82, max_sugestoes: int = 3):
        self.model_name = model_name
        self.similarity_threshold = float(similarity_threshold)
        self.max_sugestoes = int(max_sugestoes)
        self._model = None

    def _obter_modelo(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError(
                    "sentence-transformers não está instalado. Execute: pip install sentence-transformers"
                ) from e
            print(f"[INFO] Carregando modelo semântico: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def sugerir(self, campos: list[CampoMetadata]) -> None:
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
                    candidatos.append((campos[j].nome_amigavel.strip(), score))

            candidatos.sort(key=lambda x: x[1], reverse=True)
            campo.sinonimias_sentence_transformers = [
                nome for nome, _ in candidatos[: self.max_sugestoes]
                if nome and nome != campo.nome_amigavel
            ]

    def _texto_representativo(self, campo: CampoMetadata) -> str:
        partes = [campo.nome_amigavel or "", campo.campo or "", campo.tipo or ""]
        return " | ".join(p.strip() for p in partes if p and p.strip())


class MotorSinonimiaWordNet(MotorSinonimiaBase):
    """
    Sugere até N sinônimos por WordNet/NLTK a partir de tokens do nome amigável.

    Observação:
    - em português, o retorno pode ser bem mais limitado que embeddings.
    - ainda assim, o campo separado deixa isso explícito e comparável.
    """

    def __init__(self, language: str = "por", max_sugestoes: int = 3):
        self.language = language
        self.max_sugestoes = int(max_sugestoes)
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
                "Recursos do WordNet não encontrados. Execute no terminal:\n"
                "python -c \"import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')\""
            ) from e
        except ImportError as e:
            raise ImportError("nltk não está instalado. Execute: pip install nltk") from e

    def sugerir(self, campos: list[CampoMetadata]) -> None:
        self._validar_recursos()

        try:
            from nltk.corpus import wordnet as wn
        except ImportError as e:
            raise ImportError("nltk não está instalado corretamente.") from e

        for campo in campos:
            tokens = self._extrair_tokens_relevantes(campo.nome_amigavel)
            coletados = []
            vistos = set()

            for token in tokens:
                synsets = wn.synsets(token, lang=self.language)
                for syn in synsets:
                    for lema in syn.lemma_names(self.language):
                        lema_limpo = self._limpar_lema(lema)
                        if lema_limpo and lema_limpo not in vistos and lema_limpo != campo.nome_amigavel:
                            coletados.append(lema_limpo)
                            vistos.add(lema_limpo)
                            if len(coletados) >= self.max_sugestoes:
                                break
                    if len(coletados) >= self.max_sugestoes:
                        break
                if len(coletados) >= self.max_sugestoes:
                    break

            campo.sinonimias_wordnet = coletados[: self.max_sugestoes]

    def _extrair_tokens_relevantes(self, texto: str) -> list[str]:
        tokens = re.findall(r"[A-Za-zÀ-ÿ0-9]+", (texto or "").lower())
        ignorar = {"de", "da", "do", "das", "dos", "e", "em", "para", "com"}
        return [t for t in tokens if len(t) > 2 and t not in ignorar]

    def _limpar_lema(self, lema: str) -> str:
        lema = (lema or "").replace("_", " ").strip()
        if not lema:
            return ""
        return lema[:1].upper() + lema[1:]


class ResolvedorSinonimiasCombinadas:
    """
    Orquestra a abordagem combinada de sinonímias.

    A estratégia atual gera duas colunas independentes no output:
    - Sinonímias Sentence Transformers
    - Sinonímias WordNet

    Isso evita misturar sugestões heterogêneas e facilita benchmark/curadoria.
    """

    def __init__(self, config_semantica: dict[str, Any]):
        self.config_semantica = config_semantica or {}
        self.estrategia = str(self.config_semantica.get("estrategia_sinonimias", "combinada")).strip().lower()
        self.sentence_cfg = self.config_semantica.get("sentence_transformers", {})
        self.wordnet_cfg = self.config_semantica.get("wordnet", {})

        self.habilitar_sentence = bool(self.sentence_cfg.get("enabled", True))
        self.habilitar_wordnet = bool(self.wordnet_cfg.get("enabled", True))

        self.motor_sentence = MotorSinonimiaSentenceTransformers(
            model_name=str(self.sentence_cfg.get("model_name", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")),
            similarity_threshold=float(self.sentence_cfg.get("similarity_threshold", 0.82)),
            max_sugestoes=int(self.sentence_cfg.get("max_sugestoes", 3)),
        )
        self.motor_wordnet = MotorSinonimiaWordNet(
            language=str(self.wordnet_cfg.get("language", "por")),
            max_sugestoes=int(self.wordnet_cfg.get("max_sugestoes", 3)),
        )

    def aplicar(self, campos: list[CampoMetadata]) -> None:
        if self.estrategia == "nenhuma":
            return

        if self.habilitar_sentence:
            print("[INFO] Gerando sinonímias com Sentence Transformers")
            self.motor_sentence.sugerir(campos)

        if self.habilitar_wordnet:
            print("[INFO] Gerando sinonímias com WordNet")
            self.motor_wordnet.sugerir(campos)


# =================================================================================
# 6. LEITOR DE DICIONÁRIO DE DADOS (XLSX OPCIONAL)
# =================================================================================

class LeitorDicionarioDados:
    """Lê XLSX opcional de dicionário de dados."""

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
# 7. CLIENTE LLM LOCAL (OPCIONAL)
# =================================================================================

class ClienteLLM:
    """Cliente simples para backend LLM local, com foco atual em Ollama."""

    def __init__(self, habilitado: bool, provider: str, base_url: str, model: str, timeout: int = 60):
        self.habilitado = habilitado
        self.provider = provider.lower().strip()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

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
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=self.timeout,
            )
            response.raise_for_status()
            return str(response.json().get("response", "")).strip()
        except Exception as e:
            print(f"[AVISO] Falha ao consultar LLM para {campo.campo}: {e}")
            return ""


# =================================================================================
# 8. ENRIQUECIMENTO DE DESCRIÇÃO
# =================================================================================

class EnriquecedorDescricao:
    """Resolve a descrição final combinando dicionário e LLM conforme config."""

    def __init__(
        self,
        modo: str,
        mapa_dicionario: dict[tuple[str, str], str],
        cliente_llm: ClienteLLM,
    ):
        self.modo = modo
        self.mapa_dicionario = mapa_dicionario
        self.cliente_llm = cliente_llm

    def aplicar(self, campos: list[CampoMetadata]) -> None:
        for campo in campos:
            desc_dict = self.mapa_dicionario.get((campo.tabela.lower(), campo.campo.lower()), "")

            if self.modo == "nenhum":
                campo.descricao_campo = ""
            elif self.modo == "dicionario":
                campo.descricao_campo = desc_dict
            elif self.modo == "llm":
                campo.descricao_campo = self.cliente_llm.gerar_descricao(campo)
            elif self.modo == "dicionario+llm":
                campo.descricao_campo = desc_dict or self.cliente_llm.gerar_descricao(campo)
            else:
                campo.descricao_campo = desc_dict


# =================================================================================
# 9. EXPORTAÇÃO
# =================================================================================

class Exportador:
    """Exporta o resultado consolidado em CSV e JSON."""

    def exportar_csv(self, campos: list[CampoMetadata], caminho_saida: Path, delimiter: str = ";") -> None:
        caminho_saida.parent.mkdir(parents=True, exist_ok=True)
        colunas = [
            "Tabela",
            "Campo",
            "Nome Amigável",
            "Tipo",
            "Sinonímias Sentence Transformers",
            "Sinonímias WordNet",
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
        with open(caminho_saida, "w", encoding="utf-8") as f:
            json.dump([campo.to_dict_export() for campo in campos], f, indent=2, ensure_ascii=False)


# =================================================================================
# 10. ORQUESTRADOR PRINCIPAL
# =================================================================================

class PipelineDicionario:
    """Orquestra leitura, normalização, sinonímias, classificação, descrição e exportação."""

    def __init__(self, config: Configuracao):
        self.config = config
        self.leitor = LeitorMetadados()
        self.normalizador = NormalizadorNomes()
        self.resolvedor_sinonimias = ResolvedorSinonimiasCombinadas(self.config.semantica)
        self.leitor_dicionario = LeitorDicionarioDados()
        self.classificador_relacoes = ResolvedorClassificacaoRelacoes(self.config.classificacao_relacoes)

        llm_cfg = self.config.llm
        self.cliente_llm = ClienteLLM(
            habilitado=bool(llm_cfg.get("enabled", False)),
            provider=str(llm_cfg.get("provider", "ollama")),
            base_url=str(llm_cfg.get("base_url", "http://localhost:11434")),
            model=str(llm_cfg.get("model", "qwen2.5:3b")),
            timeout=int(llm_cfg.get("timeout", 60)),
        )
        self.exportador = Exportador()

    def executar(self) -> None:
        input_dir = self.config.input_dir
        output_dir = self.config.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        print("[INFO] Iniciando pipeline...")
        print(f"[INFO] Pasta de entrada: {input_dir.resolve()}")
        print(f"[INFO] Pasta de saída:   {output_dir.resolve()}")
        print(f"[INFO] Modo descrição:   {self.config.modo_descricao}")
        print(f"[INFO] Estratégia sinonímias: {self.config.semantica.get('estrategia_sinonimias', 'combinada')}")
        if self.config.classificacao_relacoes.get("enabled", False):
            print(f"[INFO] Classificador de relações: {self.config.classificacao_relacoes.get('motor', '')}")

        arquivos_csv = self._resolver_arquivos_csv()
        if not arquivos_csv:
            print("[AVISO] Nenhum CSV encontrado para processamento.")
            return

        todos_campos: list[CampoMetadata] = []
        for arquivo in arquivos_csv:
            print(f"[INFO] Lendo arquivo: {arquivo.name}")
            todos_campos.extend(
                self.leitor.extrair_de_csv(
                    caminho_csv=arquivo,
                    separador=self.config.csv_delimiter,
                    encoding=self.config.csv_encoding,
                    linhas_amostra=self.config.sample_rows,
                )
            )

        self.normalizador.processar(todos_campos)
        self.resolvedor_sinonimias.aplicar(todos_campos)
        self.classificador_relacoes.classificar(todos_campos)

        mapa_dict = {}
        if self.config.xlsx_dicionario:
            mapa_dict = self.leitor_dicionario.carregar(input_dir / self.config.xlsx_dicionario)

        EnriquecedorDescricao(
            modo=self.config.modo_descricao,
            mapa_dicionario=mapa_dict,
            cliente_llm=self.cliente_llm,
        ).aplicar(todos_campos)

        todos_campos = sorted(todos_campos, key=lambda c: (c.tabela.lower(), c.campo.lower()))

        self.exportador.exportar_csv(
            todos_campos,
            output_dir / self.config.output_csv_name,
            delimiter=str(self.config.raw.get("output_csv_delimiter", ";")),
        )
        self.exportador.exportar_json(todos_campos, output_dir / self.config.output_json_name)

        print(f"[OK] {len(todos_campos)} campos processados.")
        print(f"[OK] CSV  gerado em: {output_dir / self.config.output_csv_name}")
        print(f"[OK] JSON gerado em: {output_dir / self.config.output_json_name}")

    def _resolver_arquivos_csv(self) -> list[Path]:
        if self.config.csv_files:
            arquivos = [self.config.input_dir / nome for nome in self.config.csv_files]
            existentes = [a for a in arquivos if a.exists()]
            faltantes = [a.name for a in arquivos if not a.exists()]
            if faltantes:
                print(f"[AVISO] Arquivos não encontrados e ignorados: {', '.join(faltantes)}")
            return existentes
        return sorted(self.config.input_dir.glob("*.csv"))


# =================================================================================
# 11. MAIN
# =================================================================================

def main() -> None:
    base_dir = Path(__file__).resolve().parent
    caminho_config = base_dir / "config.json"

    try:
        config = Configuracao(caminho_config)
        PipelineDicionario(config).executar()
    except Exception as e:
        print(f"[ERRO FATAL] {e}")


if __name__ == "__main__":
    main()
