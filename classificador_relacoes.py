import re
import unicodedata
from abc import ABC, abstractmethod
from typing import Any, Optional


class ClassificadorRelacoesBase(ABC):
    """
    Contrato base para classificadores plugáveis de relações entre campos.

    O classificador atua sobre o nome amigável já normalizado e preenche,
    no próprio objeto do campo, as coleções:
    - campos_relacionados
    - redundancia_potencial

    Opcionalmente, também pode refinar sinonímias fortes, mas no desenho atual
    o papel principal dele é classificar relações genéricas entre campos.
    """

    @abstractmethod
    def classificar(self, campos: list[Any]) -> None:
        raise NotImplementedError


class ClassificadorRelacoesNenhum(ClassificadorRelacoesBase):
    """Implementação nula para benchmark e desligamento explícito via config."""

    def classificar(self, campos: list[Any]) -> None:
        return


class ClassificadorRelacoesLexicoVetorial(ClassificadorRelacoesBase):
    """
    Classifica relações entre campos usando uma abordagem genérica e agnóstica:

    1. similaridade vetorial dos nomes amigáveis
    2. Jaccard lexical entre tokens normalizados
    3. contenção lexical entre conjuntos de tokens
    4. compatibilidade de tipos inferidos

    Interpretação das classes:
    - redundancia_potencial: equivalência muito forte; possível duplicidade
    - campos_relacionados: mesma família conceitual, mas sem equivalência forte

    A lógica foi desenhada para evitar listas fixas de domínio.
    """

    def __init__(
        self,
        model_name: str,
        relacionado_threshold: float = 0.78,
        redundancia_threshold: float = 0.96,
        token_jaccard_relacionado_min: float = 0.30,
        token_jaccard_redundancia_min: float = 0.85,
        token_contencao_redundancia_min: float = 1.0,
        max_relacoes_por_campo: int = 6,
        stopwords: Optional[list[str]] = None,
        usar_tipo: bool = True,
    ):
        self.model_name = model_name
        self.relacionado_threshold = float(relacionado_threshold)
        self.redundancia_threshold = float(redundancia_threshold)
        self.token_jaccard_relacionado_min = float(token_jaccard_relacionado_min)
        self.token_jaccard_redundancia_min = float(token_jaccard_redundancia_min)
        self.token_contencao_redundancia_min = float(token_contencao_redundancia_min)
        self.max_relacoes_por_campo = int(max_relacoes_por_campo)
        self.stopwords = set(stopwords or ["de", "da", "do", "das", "dos", "e", "em", "para", "por", "com"])
        self.usar_tipo = bool(usar_tipo)
        self._model = None

    def _obter_modelo(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError(
                    "sentence-transformers não está instalado. Execute: pip install sentence-transformers"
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

        acumulador: dict[int, dict[str, list[tuple[str, float]]]] = {
            i: {"campos_relacionados": [], "redundancia_potencial": []}
            for i in range(len(campos))
        }

        for i in range(len(campos)):
            campo_a = campos[i]
            nome_a = str(getattr(campo_a, "nome_amigavel", "")).strip()
            tokens_a = self._tokens_normalizados(nome_a)

            for j in range(len(campos)):
                if i == j:
                    continue

                campo_b = campos[j]
                nome_b = str(getattr(campo_b, "nome_amigavel", "")).strip()
                tokens_b = self._tokens_normalizados(nome_b)

                score_vetorial = float(matriz[i][j])
                score_jaccard = self._jaccard(tokens_a, tokens_b)
                score_contencao = self._contencao(tokens_a, tokens_b)
                tipos_compativeis = self._tipos_compativeis(
                    str(getattr(campo_a, "tipo", "")),
                    str(getattr(campo_b, "tipo", "")),
                )

                if self._eh_redundancia(score_vetorial, score_jaccard, score_contencao, tipos_compativeis):
                    acumulador[i]["redundancia_potencial"].append((nome_b, score_vetorial))
                    continue

                if self._eh_relacionado(score_vetorial, score_jaccard, tokens_a, tokens_b, tipos_compativeis):
                    acumulador[i]["campos_relacionados"].append((nome_b, score_vetorial))

        for i, campo in enumerate(campos):
            self._aplicar_lista(campo, "campos_relacionados", acumulador[i]["campos_relacionados"])
            self._aplicar_lista(campo, "redundancia_potencial", acumulador[i]["redundancia_potencial"])

    def _eh_redundancia(
        self,
        score_vetorial: float,
        score_jaccard: float,
        score_contencao: float,
        tipos_compativeis: bool,
    ) -> bool:
        if self.usar_tipo and not tipos_compativeis:
            return False

        return (
            score_vetorial >= self.redundancia_threshold
            and score_jaccard >= self.token_jaccard_redundancia_min
            and score_contencao >= self.token_contencao_redundancia_min
        )

    def _eh_relacionado(
        self,
        score_vetorial: float,
        score_jaccard: float,
        tokens_a: set[str],
        tokens_b: set[str],
        tipos_compativeis: bool,
    ) -> bool:
        if self.usar_tipo and not tipos_compativeis:
            return False

        divergencia = len(tokens_a.symmetric_difference(tokens_b))

        return (
            score_vetorial >= self.relacionado_threshold
            and score_jaccard >= self.token_jaccard_relacionado_min
            and divergencia >= 1
        )

    def _aplicar_lista(self, campo: Any, atributo: str, candidatos: list[tuple[str, float]]) -> None:
        existentes = set(getattr(campo, atributo, []) or [])
        candidatos.sort(key=lambda x: x[1], reverse=True)

        novos = []
        for nome, _score in candidatos[: self.max_relacoes_por_campo]:
            if nome and nome not in existentes and nome != getattr(campo, "nome_amigavel", ""):
                novos.append(nome)

        setattr(campo, atributo, sorted(existentes.union(novos)))

    def _tokens_normalizados(self, texto: str) -> set[str]:
        texto = self._sem_acentos((texto or "").lower())
        tokens = re.findall(r"[a-z0-9]+", texto)
        return {t for t in tokens if len(t) > 1 and t not in self.stopwords}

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
        return any(a in g and b in g for g in grupos)

    def _sem_acentos(self, texto: str) -> str:
        return "".join(
            c for c in unicodedata.normalize("NFD", texto)
            if unicodedata.category(c) != "Mn"
        )


class ResolvedorClassificacaoRelacoes:
    """
    Resolve e executa o classificador plugável de relações.

    Mantém o pipeline principal desacoplado do algoritmo concreto e facilita
    benchmark entre baseline e versão melhorada via config.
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
                redundancia_threshold=float(cfg.get("redundancia_threshold", 0.96)),
                token_jaccard_relacionado_min=float(cfg.get("token_jaccard_relacionado_min", 0.30)),
                token_jaccard_redundancia_min=float(cfg.get("token_jaccard_redundancia_min", 0.85)),
                token_contencao_redundancia_min=float(cfg.get("token_contencao_redundancia_min", 1.0)),
                max_relacoes_por_campo=int(cfg.get("max_relacoes_por_campo", 6)),
                stopwords=list(cfg.get("stopwords", ["de", "da", "do", "das", "dos", "e", "em", "para", "por", "com"])),
                usar_tipo=bool(cfg.get("usar_tipo", True)),
            )
            return self._classificador

        raise ValueError(
            f"Classificador de relações inválido: {self.motor_nome}. Use 'nenhum' ou 'lexico_vetorial'."
        )

    def classificar(self, campos: list[Any]) -> None:
        if not self.enabled:
            return

        classificador = self.obter_classificador()
        print(f"[INFO] Aplicando classificador de relações: {self.motor_nome}")
        classificador.classificar(campos)
