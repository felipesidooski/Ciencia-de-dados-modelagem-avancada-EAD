"""Analise multivariada para notebooks de AED.

Este modulo concentra funcoes para estudar relacoes entre multiplas variaveis,
com foco especial em comparacoes com uma variavel alvo, como ``Churn``.
"""

from __future__ import annotations

from typing import Any, Sequence

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


class MultivariateAnalyzer:
    """Explora relacoes entre varias colunas de um ``DataFrame``.

    A classe foi desenhada para o contexto de AED com suporte a:

    - correlacao entre variaveis numericas;
    - comparacao de colunas com uma variavel alvo;
    - escolha automatica de estrategia de plot conforme o tipo das variaveis;
    - analise em lote de varias colunas em uma unica chamada.

    Attributes:
        df: Base de dados usada nas analises.
        target: Nome da variavel alvo, quando houver.
        default_figsize: Tamanho padrao dos graficos.
        style: Estilo visual do seaborn.

    Examples:
        >>> analyzer = MultivariateAnalyzer(df, target="churn")
        >>> analyzer.correlation_analysis()
        >>> analyzer.target_analysis(["international_plan", "total_day_minutes"])
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        target: str | None = None,
        figsize: tuple[int, int] = (12, 6),
        style: str = "whitegrid",
    ) -> None:
        """Inicializa o analisador multivariado.

        Args:
            dataframe: Base sobre a qual as relacoes serao estudadas.
            target: Nome da variavel alvo. Pode ser ``None`` quando a analise
                nao depender de um alvo especifico.
            figsize: Tamanho padrao dos graficos.
            style: Estilo visual usado pelo seaborn.

        Raises:
            TypeError: Se ``dataframe`` nao for um ``DataFrame``.
            KeyError: Se ``target`` for informado e nao existir.

        Examples:
            >>> analyzer = MultivariateAnalyzer(df, target="churn")
        """

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe deve ser uma instancia de pandas.DataFrame.")
        if target is not None and target not in dataframe.columns:
            raise KeyError(f"Variavel alvo nao encontrada: {target}")

        self.df = dataframe.copy(deep=True)
        self.target = target
        self.default_figsize = figsize
        self.style = style
        sns.set_theme(style=style)

    def numeric_columns(self, columns: Sequence[str] | None = None) -> list[str]:
        """Lista colunas numericas disponiveis para analise.

        Args:
            columns: Subconjunto opcional a ser filtrado.

        Returns:
            list[str]: Colunas numericas detectadas.

        Examples:
            >>> analyzer = MultivariateAnalyzer(df, target="churn")
            >>> analyzer.numeric_columns()
        """

        candidates = self._resolve_columns(columns)
        return [
            column
            for column in candidates
            if pd.api.types.is_numeric_dtype(self.df[column])
        ]

    def categorical_columns(self, columns: Sequence[str] | None = None) -> list[str]:
        """Lista colunas nao numericas disponiveis para analise.

        Args:
            columns: Subconjunto opcional a ser filtrado.

        Returns:
            list[str]: Colunas tratadas como categoricas.

        Examples:
            >>> analyzer = MultivariateAnalyzer(df, target="churn")
            >>> analyzer.categorical_columns()
        """

        candidates = self._resolve_columns(columns)
        return [
            column
            for column in candidates
            if not pd.api.types.is_numeric_dtype(self.df[column])
        ]

    def correlation_analysis(
        self,
        columns: Sequence[str] | None = None,
        method: str = "pearson",
        annot: bool = True,
        figsize: tuple[int, int] | None = None,
    ) -> pd.DataFrame:
        """Calcula e plota a matriz de correlacao entre colunas numericas.

        Args:
            columns: Colunas numericas alvo. Se ``None``, usa todas as
                colunas numericas disponiveis.
            method: Metodo de correlacao aceito pelo pandas, como
                ``"pearson"``, ``"spearman"`` ou ``"kendall"``.
            annot: Define se os coeficientes serao escritos no heatmap.
            figsize: Tamanho do grafico gerado.

        Returns:
            pd.DataFrame: Matriz de correlacao calculada.

        Raises:
            ValueError: Se menos de duas colunas numericas estiverem
                disponiveis para a analise.

        Examples:
            >>> analyzer = MultivariateAnalyzer(df, target="churn")
            >>> corr = analyzer.correlation_analysis()
        """

        numeric_columns = self.numeric_columns(columns)
        if len(numeric_columns) < 2:
            raise ValueError("Sao necessarias ao menos duas colunas numericas.")

        corr_matrix = self.df[numeric_columns].corr(method=method)
        fig, ax = plt.subplots(figsize=figsize or self.default_figsize)
        sns.heatmap(
            corr_matrix,
            annot=annot,
            cmap="Blues",
            fmt=".2f",
            square=False,
            ax=ax,
        )
        ax.set_title(f"Matriz de correlacao ({method})")
        plt.tight_layout()
        return corr_matrix

    def target_analysis(
        self,
        columns: Sequence[str] | None = None,
        top_n: int = 10,
        figsize: tuple[int, int] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Compara varias colunas com a variavel alvo definida na classe.

        Para cada coluna selecionada:

        - se for numerica, gera estatisticas por grupo da variavel alvo e
          exibe boxplot;
        - se for categorica, calcula contagens e taxas por categoria e
          exibe barplot da taxa da classe positiva.

        Args:
            columns: Colunas a serem comparadas com o alvo. Se ``None``, usa
                todas as colunas exceto a variavel alvo.
            top_n: Numero maximo de categorias mantidas em colunas categoricas.
            figsize: Tamanho do grafico gerado.

        Returns:
            dict[str, pd.DataFrame]: Resultado tabular de cada analise.

        Raises:
            ValueError: Se a classe tiver sido criada sem uma variavel alvo.

        Examples:
            >>> analyzer = MultivariateAnalyzer(df, target="churn")
            >>> results = analyzer.target_analysis(
            ...     ["international_plan", "customer_service_calls"]
            ... )
        """

        if self.target is None:
            raise ValueError("Defina uma variavel alvo para usar target_analysis().")

        target_columns = self._resolve_columns(columns, exclude_target=True)
        results: dict[str, pd.DataFrame] = {}

        for column in target_columns:
            if pd.api.types.is_numeric_dtype(self.df[column]):
                results[column] = self._analyze_numeric_vs_target(
                    column=column,
                    figsize=figsize,
                )
            else:
                results[column] = self._analyze_categorical_vs_target(
                    column=column,
                    top_n=top_n,
                    figsize=figsize,
                )

        return results

    def analyze_relationship(
        self,
        x: str,
        y: str,
        hue: str | None = None,
        top_n: int = 10,
        figsize: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Analisa a relacao entre duas variaveis quaisquer.

        A estrategia e escolhida automaticamente:

        - numerica x numerica: scatterplot e correlacao;
        - categorica x numerica: boxplot por categoria;
        - categorica x categorica: tabela de contingencia e heatmap.

        Args:
            x: Primeira coluna.
            y: Segunda coluna.
            hue: Coluna opcional para colorir o grafico, quando suportado.
            top_n: Numero maximo de categorias mantidas quando houver colunas
                categoricas de alta cardinalidade.
            figsize: Tamanho do grafico gerado.

        Returns:
            dict[str, Any]: Estrutura com ``analysis_type`` e ``summary_table``.

        Raises:
            KeyError: Se alguma coluna nao existir.

        Examples:
            >>> analyzer = MultivariateAnalyzer(df, target="churn")
            >>> analyzer.analyze_relationship(
            ...     "total_day_minutes",
            ...     "total_day_charge",
            ... )
        """

        self._validate_column(x)
        self._validate_column(y)
        if hue is not None:
            self._validate_column(hue)

        x_is_numeric = pd.api.types.is_numeric_dtype(self.df[x])
        y_is_numeric = pd.api.types.is_numeric_dtype(self.df[y])
        figure_size = figsize or self.default_figsize

        if x_is_numeric and y_is_numeric:
            correlation = self.df[[x, y]].corr().iloc[0, 1]
            fig, ax = plt.subplots(figsize=figure_size)
            sns.scatterplot(data=self.df, x=x, y=y, hue=hue, ax=ax)
            ax.set_title(f"Relacao entre {x} e {y}")
            plt.tight_layout()
            summary = pd.DataFrame(
                {"metric": ["pearson_correlation"], "value": [correlation]}
            )
            return {"analysis_type": "numeric_vs_numeric", "summary_table": summary}

        if x_is_numeric != y_is_numeric:
            categorical_column = y if not y_is_numeric else x
            numeric_column = x if x_is_numeric else y

            top_categories = (
                self.df[categorical_column]
                .astype("string")
                .fillna("<<MISSING>>")
                .value_counts()
                .head(top_n)
                .index
            )
            filtered_df = self.df[
                self.df[categorical_column]
                .astype("string")
                .fillna("<<MISSING>>")
                .isin(top_categories)
            ].copy()
            filtered_df[categorical_column] = (
                filtered_df[categorical_column].astype("string").fillna("<<MISSING>>")
            )

            summary = (
                filtered_df.groupby(categorical_column)[numeric_column]
                .agg(["count", "mean", "median", "std", "min", "max"])
                .reset_index()
            )

            fig, ax = plt.subplots(figsize=figure_size)
            sns.boxplot(
                data=filtered_df,
                x=categorical_column,
                y=numeric_column,
                ax=ax,
            )
            ax.set_title(f"{numeric_column} por {categorical_column}")
            ax.tick_params(axis="x", rotation=45)
            plt.tight_layout()
            return {"analysis_type": "categorical_vs_numeric", "summary_table": summary}

        contingency = pd.crosstab(
            self.df[x].astype("string").fillna("<<MISSING>>"),
            self.df[y].astype("string").fillna("<<MISSING>>"),
        )

        if contingency.shape[0] > top_n:
            contingency = contingency.iloc[:top_n, :]
        if contingency.shape[1] > top_n:
            contingency = contingency.iloc[:, :top_n]

        fig, ax = plt.subplots(figsize=figure_size)
        sns.heatmap(contingency, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title(f"Tabela de contingencia: {x} x {y}")
        plt.tight_layout()
        return {"analysis_type": "categorical_vs_categorical", "summary_table": contingency}

    def pairplot(
        self,
        columns: Sequence[str],
        hue: str | None = None,
    ) -> sns.axisgrid.PairGrid:
        """Gera um pairplot para um subconjunto reduzido de colunas.

        Este metodo e util para uma inspecao visual rapida de relacoes
        numericas em um conjunto pequeno de variaveis.

        Args:
            columns: Colunas a serem exibidas no pairplot.
            hue: Coluna opcional para colorir os pontos.

        Returns:
            sns.axisgrid.PairGrid: Objeto grafico retornado pelo seaborn.

        Raises:
            KeyError: Se alguma coluna nao existir.

        Examples:
            >>> analyzer = MultivariateAnalyzer(df, target="churn")
            >>> _ = analyzer.pairplot(
            ...     ["total_day_minutes", "total_eve_minutes", "customer_service_calls"],
            ...     hue="churn",
            ... )
        """

        selected_columns = self._resolve_columns(columns)
        if hue is not None:
            self._validate_column(hue)

        grid = sns.pairplot(self.df[selected_columns + ([hue] if hue else [])], hue=hue)
        return grid

    def _analyze_numeric_vs_target(
        self,
        column: str,
        figsize: tuple[int, int] | None = None,
    ) -> pd.DataFrame:
        """Resume e plota uma coluna numerica em relacao ao alvo.

        Args:
            column: Coluna numerica alvo.
            figsize: Tamanho do grafico.

        Returns:
            pd.DataFrame: Estatisticas da coluna segmentadas pela variavel alvo.
        """

        summary = (
            self.df.groupby(self.target)[column]
            .agg(["count", "mean", "median", "std", "min", "max"])
            .reset_index()
        )

        fig, axes = plt.subplots(1, 2, figsize=figsize or (14, 5))
        sns.boxplot(data=self.df, x=self.target, y=column, ax=axes[0], color="#89c2d9")
        axes[0].set_title(f"{column} por {self.target}")

        sns.histplot(
            data=self.df,
            x=column,
            hue=self.target,
            stat="density",
            common_norm=False,
            bins=30,
            ax=axes[1],
        )
        axes[1].set_title(f"Distribuicao de {column} por {self.target}")
        plt.tight_layout()
        return summary

    def _analyze_categorical_vs_target(
        self,
        column: str,
        top_n: int = 10,
        figsize: tuple[int, int] | None = None,
    ) -> pd.DataFrame:
        """Resume e plota uma coluna categorica em relacao ao alvo.

        Args:
            column: Coluna categorica alvo.
            top_n: Quantidade maxima de categorias analisadas.
            figsize: Tamanho do grafico.

        Returns:
            pd.DataFrame: Tabela com contagens e taxas por categoria.
        """

        working_df = self.df[[column, self.target]].copy()
        working_df[column] = working_df[column].astype("string").fillna("<<MISSING>>")

        top_categories = working_df[column].value_counts().head(top_n).index
        working_df = working_df[working_df[column].isin(top_categories)]

        count_table = pd.crosstab(working_df[column], working_df[self.target])
        rate_table = pd.crosstab(
            working_df[column],
            working_df[self.target],
            normalize="index",
        ).mul(100)

        positive_label = rate_table.columns[-1]
        summary = count_table.copy()
        summary[f"target_rate_{positive_label}_pct"] = rate_table[positive_label].round(4)
        summary = summary.reset_index()

        fig, axes = plt.subplots(1, 2, figsize=figsize or (16, 5))
        sns.countplot(data=working_df, y=column, hue=self.target, ax=axes[0])
        axes[0].set_title(f"Contagem de {column} por {self.target}")

        plot_df = summary[[column, f"target_rate_{positive_label}_pct"]].sort_values(
            by=f"target_rate_{positive_label}_pct",
            ascending=False,
        )
        sns.barplot(
            data=plot_df,
            x=f"target_rate_{positive_label}_pct",
            y=column,
            ax=axes[1],
            color="#468faf",
        )
        axes[1].set_title(f"Taxa do alvo em {column}")
        axes[1].set_xlabel("Percentual")
        plt.tight_layout()
        return summary

    def _resolve_columns(
        self,
        columns: Sequence[str] | None,
        exclude_target: bool = False,
    ) -> list[str]:
        """Resolve um subconjunto valido de colunas.

        Args:
            columns: Colunas solicitadas ou ``None``.
            exclude_target: Se ``True``, remove a variavel alvo do resultado.

        Returns:
            list[str]: Lista de colunas validadas.

        Raises:
            KeyError: Se alguma coluna nao existir.
        """

        if columns is None:
            resolved = list(self.df.columns)
        else:
            resolved = list(columns)
            missing = [column for column in resolved if column not in self.df.columns]
            if missing:
                raise KeyError(f"Colunas nao encontradas: {missing}")

        if exclude_target and self.target is not None:
            resolved = [column for column in resolved if column != self.target]
        return resolved

    def _validate_column(self, column: str) -> None:
        """Valida a existencia da coluna solicitada.

        Args:
            column: Nome da coluna.

        Raises:
            KeyError: Se a coluna nao existir.
        """

        if column not in self.df.columns:
            raise KeyError(f"Coluna nao encontrada: {column}")
