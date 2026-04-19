"""Ferramentas de carregamento e apresentacao inicial de dados para AED.

Este modulo concentra a etapa de entrada de dados e a primeira inspecao do
conjunto analisado. A ideia e disponibilizar uma interface simples para uso em
Google Colab, mas suficientemente estruturada para reaproveitamento em outros
notebooks ou scripts.
"""

from __future__ import annotations
from pathlib import Path
from typing import Any
import pandas as pd


class DataLoader:
    """Carrega um arquivo tabular e gera visoes iniciais para a AED.

    A classe foi desenhada para centralizar a primeira etapa do fluxo de
    analise exploratoria: leitura do arquivo, validacao basica e apresentacao
    resumida da base. Em um notebook, essa separacao ajuda a deixar clara a
    fronteira entre "entrada dos dados" e "tratamento/analise".

    O objeto guarda internamente um ``DataFrame`` apos a leitura. A partir
    disso, disponibiliza metodos para:

    - obter a base carregada;
    - visualizar amostras do conteudo;
    - inspecionar dimensoes e memoria;
    - resumir tipos, nulos e cardinalidade por coluna;
    - produzir uma visao geral consolidada da volumetria.

    Attributes:
        file_path: Caminho do arquivo de entrada.
        sep: Separador utilizado na leitura do arquivo.
        encoding: Codificacao do arquivo texto.
        read_kwargs: Parametros extras repassados para ``pandas.read_csv``.
        df: DataFrame carregado, quando disponivel.

    Examples:
        >>> loader = DataLoader("/content/churn-bigml-80.csv")
        >>> df = loader.load()
        >>> loader.get_shape()
        (2666, 20)
        >>> loader.column_summary().head()
    """

    def __init__(
        self,
        file_path: str | Path,
        sep: str = ",",
        encoding: str = "utf-8",
        **read_kwargs: Any,
    ) -> None:
        """Inicializa o carregador com as configuracoes de leitura.

        Args:
            file_path: Caminho absoluto ou relativo do arquivo CSV.
            sep: Separador de colunas. O padrao e virgula.
            encoding: Codificacao usada na leitura do arquivo.
            **read_kwargs: Parametros adicionais aceitos por
                ``pandas.read_csv``.

        Examples:
            >>> loader = DataLoader("dados/clientes.csv", sep=";")
            >>> loader.file_path.name
            'clientes.csv'
        """

        self.file_path = Path(file_path)
        self.sep = sep
        self.encoding = encoding
        self.read_kwargs = read_kwargs
        self.df: pd.DataFrame | None = None

    def load(self) -> pd.DataFrame:
        """Le o arquivo informado e armazena o resultado internamente.

        O metodo valida a existencia do arquivo antes da leitura. Caso a
        leitura seja concluida com sucesso, o ``DataFrame`` e armazenado na
        instancia e uma copia profunda e retornada ao chamador.

        Returns:
            pd.DataFrame: Copia do ``DataFrame`` carregado.

        Raises:
            FileNotFoundError: Se o caminho do arquivo nao existir.

        Examples:
            >>> loader = DataLoader("/content/churn-bigml-80.csv")
            >>> df = loader.load()
            >>> isinstance(df, pd.DataFrame)
            True
        """

        if not self.file_path.exists():
            raise FileNotFoundError(f"Arquivo nao encontrado: {self.file_path}")

        self.df = pd.read_csv(
            self.file_path,
            sep=self.sep,
            encoding=self.encoding,
            **self.read_kwargs,
        )
        return self.df.copy(deep=True)

    def get_dataframe(self) -> pd.DataFrame:
        """Retorna uma copia da base carregada.

        Este metodo protege o estado interno da classe, retornando sempre uma
        copia profunda do ``DataFrame``.

        Returns:
            pd.DataFrame: Copia da base carregada.

        Raises:
            ValueError: Se ``load`` ainda nao tiver sido executado.

        Examples:
            >>> loader = DataLoader("/content/churn-bigml-80.csv")
            >>> _ = loader.load()
            >>> df = loader.get_dataframe()
        """

        return self._require_dataframe().copy(deep=True)

    def get_shape(self) -> tuple[int, int]:
        """Retorna a dimensao da base carregada.

        Returns:
            tuple[int, int]: Quantidade de linhas e colunas.

        Raises:
            ValueError: Se o dataset ainda nao tiver sido carregado.

        Examples:
            >>> loader = DataLoader("/content/churn-bigml-80.csv")
            >>> _ = loader.load()
            >>> loader.get_shape()
            (2666, 20)
        """

        df = self._require_dataframe()
        return df.shape

    def preview(self, rows: int = 5, mode: str = "head") -> pd.DataFrame:
        """Gera uma visualizacao simples do conteudo da base.

        Args:
            rows: Quantidade de linhas a serem retornadas.
            mode: Tipo de visualizacao. Valores aceitos:
                ``"head"``, ``"tail"`` e ``"sample"``.

        Returns:
            pd.DataFrame: Recorte do dataset conforme o modo escolhido.

        Raises:
            ValueError: Se o dataset nao estiver carregado ou se ``mode`` for
                invalido.

        Examples:
            >>> loader = DataLoader("/content/churn-bigml-80.csv")
            >>> _ = loader.load()
            >>> loader.preview(rows=3, mode="sample")
        """

        df = self._require_dataframe()

        if mode == "head":
            return df.head(rows).copy()
        if mode == "tail":
            return df.tail(rows).copy()
        if mode == "sample":
            sample_size = min(rows, len(df))
            return df.sample(sample_size, random_state=42).copy()

        raise ValueError("mode deve ser 'head', 'tail' ou 'sample'.")

    def overall_summary(self) -> pd.DataFrame:
        """Produz uma visao consolidada das principais metricas do dataset.

        Returns:
            pd.DataFrame: Tabela com metricas globais como linhas e um campo
            ``value`` contendo os valores consolidados.

        Raises:
            ValueError: Se o dataset ainda nao tiver sido carregado.

        Examples:
            >>> loader = DataLoader("/content/churn-bigml-80.csv")
            >>> _ = loader.load()
            >>> loader.overall_summary()
        """

        df = self._require_dataframe()
        total_cells = df.shape[0] * df.shape[1]
        total_missing = int(df.isna().sum().sum())
        duplicate_rows = int(df.duplicated().sum())
        memory_mb = float(df.memory_usage(deep=True).sum() / (1024**2))

        summary = {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "total_cells": int(total_cells),
            "missing_values": total_missing,
            "missing_percentage": round((total_missing / total_cells) * 100, 4)
            if total_cells
            else 0.0,
            "duplicate_rows": duplicate_rows,
            "memory_usage_mb": round(memory_mb, 4),
        }

        return pd.DataFrame(
            {"metric": list(summary.keys()), "value": list(summary.values())}
        )

    def column_summary(self, max_examples: int = 3) -> pd.DataFrame:
        """Resume a volumetria e a qualidade de cada coluna da base.

        Para cada coluna sao calculados tipo, nulos, nao nulos, percentual de
        nulos, cardinalidade e alguns valores de exemplo. Esse metodo atende
        diretamente ao requisito de "volumetria por coluna".

        Args:
            max_examples: Quantidade maxima de valores de exemplo exibidos por
                coluna.

        Returns:
            pd.DataFrame: Tabela com uma linha por coluna e colunas de
            diagnostico.

        Raises:
            ValueError: Se o dataset ainda nao tiver sido carregado.

        Examples:
            >>> loader = DataLoader("/content/churn-bigml-80.csv")
            >>> _ = loader.load()
            >>> summary = loader.column_summary()
            >>> summary[["column", "dtype", "null_count"]].head()
        """

        df = self._require_dataframe()
        rows = []

        for column in df.columns:
            series = df[column]
            non_null_count = int(series.notna().sum())
            null_count = int(series.isna().sum())
            unique_count = int(series.nunique(dropna=True))
            examples = series.dropna().astype(str).unique()[:max_examples]
            example_text = ", ".join(examples.tolist())
            memory_kb = float(series.memory_usage(deep=True) / 1024)

            rows.append(
                {
                    "column": column,
                    "dtype": str(series.dtype),
                    "rows": int(len(series)),
                    "non_null_count": non_null_count,
                    "null_count": null_count,
                    "null_percentage": round((null_count / len(series)) * 100, 4)
                    if len(series)
                    else 0.0,
                    "unique_count": unique_count,
                    "memory_usage_kb": round(memory_kb, 4),
                    "example_values": example_text,
                }
            )

        return pd.DataFrame(rows)

    def volumetry_by_column(self, max_examples: int = 3) -> pd.DataFrame:
        """Alias semantico para o resumo de colunas.

        Este metodo existe para aproximar a nomenclatura do codigo ao vocabulio
        pedido no enunciado do trabalho.

        Args:
            max_examples: Quantidade maxima de valores de exemplo por coluna.

        Returns:
            pd.DataFrame: Mesmo resultado retornado por ``column_summary``.

        Examples:
            >>> loader = DataLoader("/content/churn-bigml-80.csv")
            >>> _ = loader.load()
            >>> loader.volumetry_by_column().head()
        """

        return self.column_summary(max_examples=max_examples)

    def describe_data(self, include: str | list[str] | None = "all") -> pd.DataFrame:
        """Executa o ``describe`` do pandas sobre a base carregada.

        Args:
            include: Valor repassado para ``DataFrame.describe``. O valor
                ``"all"`` e util para uma visao completa em notebooks.

        Returns:
            pd.DataFrame: Estatisticas descritivas do dataset.

        Raises:
            ValueError: Se o dataset ainda nao tiver sido carregado.

        Examples:
            >>> loader = DataLoader("/content/churn-bigml-80.csv")
            >>> _ = loader.load()
            >>> loader.describe_data()
        """

        df = self._require_dataframe()
        return df.describe(include=include).copy()

    def build_presentation_bundle(self, sample_rows: int = 5) -> dict[str, pd.DataFrame]:
        """Agrupa as principais visoes iniciais em uma unica estrutura.

        Este metodo facilita a exibicao inicial no notebook, retornando em um
        dicionario os blocos mais importantes para apresentacao da base.

        Args:
            sample_rows: Quantidade de linhas usadas na amostra inicial.

        Returns:
            dict[str, pd.DataFrame]: Pacote com visoes de resumo global,
            resumo por coluna, estatisticas descritivas e amostra inicial.

        Examples:
            >>> loader = DataLoader("/content/churn-bigml-80.csv")
            >>> _ = loader.load()
            >>> bundle = loader.build_presentation_bundle(sample_rows=3)
            >>> bundle.keys()
            dict_keys(['overall_summary', 'column_summary', 'describe', 'preview'])
        """

        return {
            "overall_summary": self.overall_summary(),
            "column_summary": self.column_summary(),
            "describe": self.describe_data(),
            "preview": self.preview(rows=sample_rows, mode="head"),
        }

    def _require_dataframe(self) -> pd.DataFrame:
        """Valida a existencia do ``DataFrame`` interno antes do uso.

        Returns:
            pd.DataFrame: Referencia ao dataframe interno.

        Raises:
            ValueError: Se o carregamento ainda nao tiver ocorrido.
        """

        if self.df is None:
            raise ValueError("Nenhum dataset foi carregado. Execute load() antes.")
        return self.df
