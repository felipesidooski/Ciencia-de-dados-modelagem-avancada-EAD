"""Analise univariada para notebooks de AED.

Este modulo contem uma classe dedicada ao estudo isolado de uma unica coluna,
incluindo estatisticas descritivas e visualizacoes automaticas coerentes com o
tipo identificado.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


class UnivariateAnalyzer:
    """Analisa uma coluna isoladamente com resumo estatistico e grafico.

    A classe identifica automaticamente se a variavel analisada e numerica ou
    categorica e escolhe a estrategia de resumo mais adequada para esse caso.

    Para colunas numericas:

    - calcula estatisticas descritivas;
    - estima a quantidade de outliers pelo criterio do IQR;
    - plota histograma e boxplot.

    Para colunas categoricas:

    - calcula frequencia absoluta e relativa;
    - lista as categorias mais frequentes;
    - plota grafico de barras.

    Attributes:
        df: Base de dados utilizada na analise.
        default_figsize: Tamanho padrao dos graficos.
        style: Estilo visual aplicado ao seaborn.

    Examples:
        >>> analyzer = UnivariateAnalyzer(df)
        >>> analyzer.analyze("total_day_minutes")
        >>> analyzer.analyze("international_plan")
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        figsize: tuple[int, int] = (14, 5),
        style: str = "whitegrid",
    ) -> None:
        """Inicializa o analisador univariado.

        Args:
            dataframe: Base que sera consultada nas analises.
            figsize: Tamanho padrao dos graficos.
            style: Estilo do seaborn aplicado antes dos plots.

        Raises:
            TypeError: Se ``dataframe`` nao for um ``DataFrame``.

        Examples:
            >>> analyzer = UnivariateAnalyzer(df, figsize=(12, 4))
        """

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe deve ser uma instancia de pandas.DataFrame.")

        self.df = dataframe.copy(deep=True)
        self.default_figsize = figsize
        self.style = style
        sns.set_theme(style=style)

    def detect_column_type(self, column: str) -> str:
        """Detecta se uma coluna deve ser tratada como numerica ou categorica.

        Args:
            column: Nome da coluna a ser inspecionada.

        Returns:
            str: ``"numeric"`` ou ``"categorical"``.

        Raises:
            KeyError: Se a coluna nao existir.

        Examples:
            >>> analyzer = UnivariateAnalyzer(df)
            >>> analyzer.detect_column_type("total_day_minutes")
            'numeric'
        """

        self._validate_column(column)
        series = self.df[column]

        if pd.api.types.is_numeric_dtype(series):
            return "numeric"
        return "categorical"

    def summarize(self, column: str, top_n: int = 10) -> dict[str, Any]:
        """Resume uma coluna sem gerar visualizacao grafica.

        Args:
            column: Nome da coluna analisada.
            top_n: Quantidade maxima de categorias exibidas em colunas
                categoricas.

        Returns:
            dict[str, Any]: Estrutura contendo metadados da coluna e tabelas de
            resumo.

        Raises:
            KeyError: Se a coluna nao existir.

        Examples:
            >>> analyzer = UnivariateAnalyzer(df)
            >>> result = analyzer.summarize("churn")
            >>> result["column_type"]
            'categorical'
        """

        self._validate_column(column)
        series = self.df[column]
        column_type = self.detect_column_type(column)

        base_summary: dict[str, Any] = {
            "column": column,
            "column_type": column_type,
            "total_rows": int(len(series)),
            "non_null_count": int(series.notna().sum()),
            "null_count": int(series.isna().sum()),
            "null_percentage": round((series.isna().sum() / len(series)) * 100, 4)
            if len(series)
            else 0.0,
            "unique_count": int(series.nunique(dropna=True)),
        }

        if column_type == "numeric":
            clean_series = series.dropna()
            q1 = clean_series.quantile(0.25) if not clean_series.empty else None
            q3 = clean_series.quantile(0.75) if not clean_series.empty else None
            iqr = (q3 - q1) if q1 is not None and q3 is not None else None

            outlier_mask = pd.Series([False] * len(clean_series))
            if iqr is not None:
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                outlier_mask = (clean_series < lower_bound) | (clean_series > upper_bound)

            numeric_summary = pd.DataFrame(
                {
                    "metric": [
                        "mean",
                        "median",
                        "std",
                        "min",
                        "max",
                        "q1",
                        "q3",
                        "iqr",
                        "outlier_count",
                    ],
                    "value": [
                        clean_series.mean(),
                        clean_series.median(),
                        clean_series.std(),
                        clean_series.min(),
                        clean_series.max(),
                        q1,
                        q3,
                        iqr,
                        int(outlier_mask.sum()),
                    ],
                }
            )

            base_summary["summary_table"] = numeric_summary
            return base_summary

        frequency_table = (
            series.astype("string")
            .fillna("<<MISSING>>")
            .value_counts(dropna=False)
            .head(top_n)
            .rename_axis("category")
            .reset_index(name="count")
        )
        frequency_table["percentage"] = (
            frequency_table["count"] / len(series) * 100
        ).round(4)

        base_summary["summary_table"] = frequency_table
        return base_summary

    def plot(
        self,
        column: str,
        bins: int = 30,
        top_n: int = 10,
        figsize: tuple[int, int] | None = None,
    ) -> plt.Figure:
        """Gera o grafico mais apropriado para a coluna analisada.

        Args:
            column: Nome da coluna alvo.
            bins: Quantidade de classes do histograma para colunas numericas.
            top_n: Quantidade maxima de categorias mostradas em colunas
                categoricas.
            figsize: Tamanho do grafico. Se ``None``, usa o padrao da classe.

        Returns:
            matplotlib.figure.Figure: Figura gerada.

        Raises:
            KeyError: Se a coluna nao existir.

        Examples:
            >>> analyzer = UnivariateAnalyzer(df)
            >>> _ = analyzer.plot("total_day_minutes")
        """

        self._validate_column(column)
        column_type = self.detect_column_type(column)
        figure_size = figsize or self.default_figsize

        if column_type == "numeric":
            fig, axes = plt.subplots(1, 2, figsize=figure_size)
            sns.histplot(
                data=self.df,
                x=column,
                bins=bins,
                kde=True,
                ax=axes[0],
                color="#2a6f97",
            )
            axes[0].set_title(f"Distribuicao de {column}")

            sns.boxplot(
                data=self.df,
                x=column,
                ax=axes[1],
                color="#61a5c2",
            )
            axes[1].set_title(f"Boxplot de {column}")
            plt.tight_layout()
            return fig

        fig, ax = plt.subplots(figsize=figure_size)
        frequency_table = (
            self.df[column]
            .astype("string")
            .fillna("<<MISSING>>")
            .value_counts(dropna=False)
            .head(top_n)
            .rename_axis("category")
            .reset_index(name="count")
        )
        sns.barplot(
            data=frequency_table,
            x="count",
            y="category",
            ax=ax,
            color="#468faf",
        )
        ax.set_title(f"Frequencia das categorias de {column}")
        ax.set_xlabel("Contagem")
        ax.set_ylabel("Categoria")
        plt.tight_layout()
        return fig

    def analyze(
        self,
        column: str,
        bins: int = 30,
        top_n: int = 10,
        figsize: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Executa a analise univariada completa de uma coluna.

        O metodo combina resumo e plot em uma chamada unica, o que costuma ser
        conveniente em notebooks exploratorios.

        Args:
            column: Nome da coluna a analisar.
            bins: Quantidade de classes do histograma numerico.
            top_n: Quantidade maxima de categorias exibidas.
            figsize: Tamanho do grafico gerado.

        Returns:
            dict[str, Any]: Resumo consolidado retornado por ``summarize``.

        Examples:
            >>> analyzer = UnivariateAnalyzer(df)
            >>> result = analyzer.analyze("customer_service_calls")
            >>> result["summary_table"]
        """

        summary = self.summarize(column=column, top_n=top_n)
        self.plot(column=column, bins=bins, top_n=top_n, figsize=figsize)
        return summary

    def _validate_column(self, column: str) -> None:
        """Valida a existencia da coluna solicitada.

        Args:
            column: Nome da coluna a validar.

        Raises:
            KeyError: Se a coluna nao existir no dataframe.
        """

        if column not in self.df.columns:
            raise KeyError(f"Coluna nao encontrada: {column}")
