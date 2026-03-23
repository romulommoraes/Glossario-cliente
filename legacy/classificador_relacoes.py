import re
import unicodedata
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class CampoRelacionalView:
    """
    Visão mínima de campo consumida pelo classificador lateral de relações.

    A classe foi desenhada para ser compatível com objetos mais ricos do pipeline
    principal, desde que exponham os mesmos atributos.
    """
    nome_amigavel: str
    tipo: str = ""
    sinonimias: list[str] | None = None
    campos_relacionados: list[str] | None = None
    redundancia_potencial: list[str] | None = None


class ClassificadorRelacoesBase(ABC):
    """
    Contrato base para classificadores plugáveis de relações entre campos.

    Entrada principal:
    - nome_amigavel

    Saída:
    - atualiza os campos:
        - sinonimias
        - campos_relacionados
        - redundancia_potencial
    """

    @abstractmethod
    def classificar(self, campos: list[Any]) -> None:
        raise NotImplementedError


class ClassificadorRelacoesNenhum(ClassificadorRelacoesBase):
    """
    Implementação nula.

    Útil para benchmark:
    - mantém o comportamento atual
    - não interfere no pipeline
    """

    def classificar(self, campos: list[Any]) -> None:
        return


class ClassificadorRelacoesLexicoVetorial(ClassificadorRelacoesBase):
    """
    Classifica relações entre campos com base em:

    1. similaridade vetorial entre nomes amigáveis
    2. similaridade lexical por tokens
    3. contenção estrutural entre tokens
    4. compatibilidade de tipos

    Princípios:
    - redundância potencial exige equivalência muito forte
    - sinonímia exige forte proximidade com pouca divergência estrutural
    - relação conceitual admite proximidade com divergência maior

    A abordagem é genérica e agnóstica ao domínio.
    """

    def __init__(
        self,
        model_name: str,
        relacionado_threshold: float = 0.78,
        sinonimia_threshold: float = 0.88,
        redundancia_threshold: float = 0.93,
        token_jaccard_relacionado_min: float = 0.30,
        token_jaccard_sinonimia_min: float = 0.75,
        token_contencao_redundancia_min: float = 0.90,
        max_relacoes_por_campo: int = 6,
        stopwords: Optional[list[str]] = None,
    ):
        self.model_name = model_name
        self.relacionado_threshold = float(relacionado_threshold)
        self.sinonimia_threshold = float(sinonimia_threshold)
        self.redundancia_threshold = float(redundancia_threshold)
        self.token_jaccard_relacionado_min = float(token_jaccard_relacionado_min)
        self.token_jaccard_sinonimia_min = float(token_jaccard_sinonimia_min)
        self.token_contencao_redundancia_min = float(token_contencao_redundancia_min)
        self.max_relacoes_por_campo = int(max_relacoes_por_campo)
        self.stopwords = set(stopwords or ["de", "da", "do", "das", "dos", "e", "em", "para", "por", "com"])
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

            print(f"[INFO] Carregando classificador léxico-vetorial: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)

        return self._model

    def classificar(self, campos: list[Any]) -> None:
        if not campos:
            return

        modelo = self._obter_modelo()

        textos = [str(getattr(campo, "nome_amigavel", "")).strip() for campo in campos]
        embeddings = modelo.encode(textos, convert_to_tensor=True)

        try:
            from sentence_transformers import util
        except ImportError as e:
            raise ImportError("sentence-transformers não está instalado corretamente.") from e

        matriz = util.cos_sim(embeddings, embeddings)

        candidatos_por_campo: dict[int, dict[str, list[tuple[str, float]]]] = {
            i: {
                "sinonimias": [],
                "campos_relacionados": [],
                "redundancia_potencial": [],
            }
            for i in range(len(campos))
        }

        for i in range(len(campos)):
            nome_a = str(getattr(campos[i], "nome_amigavel", "")).strip()
            tokens_a = self._tokens_normalizados(nome_a)

            for j in range(len(campos)):
                if i == j:
                    continue

                nome_b = str(getattr(campos[j], "nome_amigavel", "")).strip()
                tokens_b = self._tokens_normalizados(nome_b)

                score_vetorial = float(matriz[i][j])
                score_jaccard = self._jaccard(tokens_a, tokens_b)
                score_contencao = self._contencao(tokens_a, tokens_b)
                tipos_compativeis = self._tipos_compativeis(
                    str(getattr(campos[i], "tipo", "")),
                    str(getattr(campos[j], "tipo", "")),
                )

                classificacao = self._classificar_relacao(
                    score_vetorial=score_vetorial,
                    score_jaccard=score_jaccard,
                    score_contencao=score_contencao,
                    tipos_compativeis=tipos_compativeis,
                    tokens_a=tokens_a,
                    tokens_b=tokens_b,
                )

                if classificacao:
                    candidatos_por_campo[i][classificacao].append((nome_b, score_vetorial))

        for i, campo in enumerate(campos):
            self._aplicar_resultados(campo, candidatos_por_campo[i])

    def _classificar_relacao(
        self,
        score_vetorial: float,
        score_jaccard: float,
        score_contencao: float,
        tipos_compativeis: bool,
        tokens_a: set[str],
        tokens_b: set[str],
    ) -> str:
        diferenca_lexical_relevante = len(tokens_a.symmetric_difference(tokens_b)) >= 2

        if (
            score_vetorial >= self.redundancia_threshold
            and score_jaccard >= self.token_jaccard_sinonimia_min
            and score_contencao >= self.token_contencao_redundancia_min
            and tipos_compativeis
        ):
            return "redundancia_potencial"

        if (
            score_vetorial >= self.sinonimia_threshold
            and score_jaccard >= self.token_jaccard_sinonimia_min
            and not diferenca_lexical_relevante
        ):
            return "sinonimias"

        if (
            score_vetorial >= self.relacionado_threshold
            and score_jaccard >= self.token_jaccard_relacionado_min
        ):
            return "campos_relacionados"

        return ""

    def _aplicar_resultados(self, campo: Any, resultados: dict[str, list[tuple[str, float]]]) -> None:
        for chave in ("sinonimias", "campos_relacionados", "redundancia_potencial"):
            existentes = set(getattr(campo, chave, []) or [])
            candidatos = resultados.get(chave, [])
            candidatos.sort(key=lambda x: x[1], reverse=True)

            novos = []
            for nome, _score in candidatos[: self.max_relacoes_por_campo]:
                if nome not in existentes and nome != getattr(campo, "nome_amigavel", ""):
                    novos.append(nome)

            setattr(campo, chave, sorted(existentes.union(novos)))

    def _tokens_normalizados(self, texto: str) -> set[str]:
        bruto = self._sem_acentos(texto.lower())
        tokens = re.findall(r"[a-z0-9]+", bruto)
        return {t for t in tokens if t not in self.stopwords and len(t) > 1}

    def _jaccard(self, a: set[str], b: set[str]) -> float:
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        return len(a.intersection(b)) / len(a.union(b))

    def _contencao(self, a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        inter = len(a.intersection(b))
        menor = min(len(a), len(b))
        return inter / menor if menor > 0 else 0.0

    def _tipos_compativeis(self, tipo_a: str, tipo_b: str) -> bool:
        a = (tipo_a or "").strip().lower()
        b = (tipo_b or "").strip().lower()

        if not a or not b or a == b:
            return True

        grupos = [
            {"inteiro", "decimal", "numérico"},
            {"data", "datahora"},
            {"texto"},
            {"booleano"},
        ]

        return any(a in grupo and b in grupo for grupo in grupos)

    def _sem_acentos(self, texto: str) -> str:
        return "".join(
            c for c in unicodedata.normalize("NFD", texto)
            if unicodedata.category(c) != "Mn"
        )


class ResolvedorClassificacaoRelacoes:
    """
    Resolve e executa o classificador plugável de relações.

    Objetivo:
    - permitir benchmark entre baseline e versão melhorada
    - minimizar mudanças no pipeline principal
    """

    def __init__(self, config_relacoes: dict[str, Any]):
        self.config_relacoes = config_relacoes or {}
        self.enabled = bool(self.config_relacoes.get("enabled", False))
        self.motor_nome = str(self.config_relacoes.get("motor", "nenhum")).strip().lower()
        self._classificador: Optional[ClassificadorRelacoesBase] = None

    def obter_classificador(self) -> ClassificadorRelacoesBase:
        if self._classificador is not None:
            return self._classificador

        if not self.enabled or self.motor_nome == "nenhum":
            self._classificador = ClassificadorRelacoesNenhum()
            return self._classificador

        if self.motor_nome == "lexico_vetorial":
            cfg = self.config_relacoes.get("lexico_vetorial", {})
            self._classificador = ClassificadorRelacoesLexicoVetorial(
                model_name=str(
                    cfg.get(
                        "model_name",
                        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                    )
                ),
                relacionado_threshold=float(cfg.get("relacionado_threshold", 0.78)),
                sinonimia_threshold=float(cfg.get("sinonimia_threshold", 0.88)),
                redundancia_threshold=float(cfg.get("redundancia_threshold", 0.93)),
                token_jaccard_relacionado_min=float(cfg.get("token_jaccard_relacionado_min", 0.30)),
                token_jaccard_sinonimia_min=float(cfg.get("token_jaccard_sinonimia_min", 0.75)),
                token_contencao_redundancia_min=float(cfg.get("token_contencao_redundancia_min", 0.90)),
                max_relacoes_por_campo=int(cfg.get("max_relacoes_por_campo", 6)),
                stopwords=list(cfg.get("stopwords", ["de", "da", "do", "das", "dos", "e", "em", "para", "por", "com"])),
            )
            return self._classificador

        raise ValueError(
            f"Classificador de relações inválido: {self.motor_nome}. "
            f"Use 'nenhum' ou 'lexico_vetorial'."
        )

    def aplicar(self, campos: list[Any]) -> None:
        classificador = self.obter_classificador()
        if isinstance(classificador, ClassificadorRelacoesNenhum):
            return

        print(f"[INFO] Aplicando classificador de relações: {self.motor_nome}")
        classificador.classificar(campos)
