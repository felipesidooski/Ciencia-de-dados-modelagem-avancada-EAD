"""Ferramentas de tratamento e padronizacao de dados para AED.

O objetivo deste modulo e organizar as operacoes de limpeza de forma
reaproveitavel. Cada metodo altera o dataframe interno, registra o processo em
um log e retorna uma copia atualizada da base.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

import pandas as pd


class DataCleaner:
    """Executa processos de limpeza e padronizacao em um ``DataFrame``.

    A classe separa o tratamento da base em pequenas operacoes combinaveis,
    deixando o notebook mais legivel e permitindo que cada acao seja aplicada
    em uma coluna, em varias colunas ou no dataset inteiro.

    O fluxo foi pensado para cenarios tipicos de AED:

    - padronizar nomes de colunas;
    - remover espacos desnecessarios em valores textuais;
    - normalizar variaveis binarias;
    - converter tipos de dados;
    - tratar valores ausentes;
    - remover linhas duplicadas;
    - registrar tudo em um historico de tratamento.

    Attributes:
        df_original: Copia da base original recebida na inicializacao.
        df: Base atualmente tratada.
        treatment_log: Lista de dicionarios com o historico das acoes.

    Examples:
        >>> cleaner = DataCleaner(df)
        >>> cleaner.standardize_column_names()
        >>> cleaner.normalize_binary_columns(["churn"], output="boolean")
        >>> cleaner.remove_duplicates()
        >>> df_clean = cleaner.get_dataframe()
    """

    def __init__(self, dataframe: pd.DataFrame) -> None:
        """Inicializa a classe a partir de uma base ja carregada.

        Args:
            dataframe: DataFrame de entrada sobre o qual os tratamentos serao
                executados.

        Raises:
            TypeError: Se ``dataframe`` nao for uma instancia de
                ``pandas.DataFrame``.

        Examples:
            >>> cleaner = DataCleaner(df)
            >>> cleaner.get_dataframe().shape == df.shape
            True
        """

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("dataframe deve ser uma instancia de pandas.DataFrame.")

        self.df_original = dataframe.copy(deep=True)
        self.df = dataframe.copy(deep=True)
        self.treatment_log: list[dict[str, Any]] = []

    def get_dataframe(self) -> pd.DataFrame:
        """Retorna uma copia da base tratada atual.

        Returns:
            pd.DataFrame: Copia da base apos as transformacoes executadas.

        Examples:
            >>> cleaner = DataCleaner(df)
            >>> treated = cleaner.get_dataframe()
        """

        return self.df.copy(deep=True)

    def reset(self) -> pd.DataFrame:
        """Restaura a base para o estado original recebido na inicializacao.

        O log de tratamento nao e apagado, o que ajuda a manter o registro do
        experimento realizado no notebook.

        Returns:
            pd.DataFrame: Copia da base restaurada.

        Examples:
            >>> cleaner = DataCleaner(df)
            >>> cleaner.standardize_column_names()
            >>> cleaner.reset()
        """

        self.df = self.df_original.copy(deep=True)
        self._log(
            action="reset",
            columns=list(self.df.columns),
            details="Base restaurada para o estado original.",
        )
        return self.get_dataframe()

    def standardize_column_names(
        self,
        columns: Sequence[str] | None = None,
        lowercase: bool = True,
        snake_case: bool = True,
    ) -> pd.DataFrame:
        """Padroniza os nomes das colunas para facilitar o uso no notebook.

        O processo pode aplicar:

        - remocao de espacos extras nas extremidades;
        - transformacao para minusculas;
        - conversao para ``snake_case``.

        Args:
            columns: Colunas alvo. Se ``None``, aplica em todas as colunas.
            lowercase: Define se os nomes serao convertidos para minusculas.
            snake_case: Define se espacos e simbolos serao trocados por
                underscore.

        Returns:
            pd.DataFrame: Copia da base com nomes atualizados.

        Raises:
            KeyError: Se alguma coluna informada nao existir.

        Examples:
            >>> cleaner = DataCleaner(df)
            >>> cleaner.standardize_column_names()
            >>> "account_length" in cleaner.get_dataframe().columns
            True
        """

        target_columns = self._resolve_columns(columns)
        rename_map: dict[str, str] = {}

        for column in target_columns:
            new_name = column.strip()
            if lowercase:
                new_name = new_name.lower()
            if snake_case:
                new_name = re.sub(r"[^0-9a-zA-Z]+", "_", new_name)
                new_name = re.sub(r"_+", "_", new_name).strip("_")
            rename_map[column] = new_name

        self.df = self.df.rename(columns=rename_map)
        self._log(
            action="standardize_column_names",
            columns=target_columns,
            details=f"Renomeadas {len(rename_map)} colunas.",
        )
        return self.get_dataframe()

    def strip_string_values(self, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """Remove espacos extras de valores textuais.

        Esse tratamento e util para evitar categorias duplicadas por diferenca
        de espacos, como ``"Yes"`` e ``" Yes"``.

        Args:
            columns: Colunas alvo. Se ``None``, a classe seleciona todas as
                colunas textuais do dataset atual.

        Returns:
            pd.DataFrame: Copia da base atualizada.

        Examples:
            >>> cleaner = DataCleaner(df)
            >>> cleaner.strip_string_values()
        """

        target_columns = self._resolve_columns(columns, only_text=True)

        for column in target_columns:
            self.df[column] = self.df[column].apply(
                lambda value: value.strip() if isinstance(value, str) else value
            )

        self._log(
            action="strip_string_values",
            columns=target_columns,
            details="Espacos extras removidos de colunas textuais.",
        )
        return self.get_dataframe()

    def replace_values(
        self,
        replacements: dict[Any, Any],
        columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Substitui valores em uma ou mais colunas.

        Args:
            replacements: Dicionario no formato ``{valor_antigo: valor_novo}``.
            columns: Colunas alvo. Se ``None``, a substituicao e aplicada no
                dataframe inteiro.

        Returns:
            pd.DataFrame: Copia da base com as substituicoes aplicadas.

        Examples:
            >>> cleaner = DataCleaner(df)
            >>> cleaner.replace_values({"No": "Nao", "Yes": "Sim"})
        """

        if columns is None:
            self.df = self.df.replace(replacements)
            target_columns = list(self.df.columns)
        else:
            target_columns = self._resolve_columns(columns)
            for column in target_columns:
                self.df[column] = self.df[column].replace(replacements)

        self._log(
            action="replace_values",
            columns=target_columns,
            details=f"Substituicoes aplicadas: {replacements}",
        )
        return self.get_dataframe()

    def normalize_binary_columns(
        self,
        columns: Sequence[str],
        true_values: Iterable[Any] | None = None,
        false_values: Iterable[Any] | None = None,
        output: str = "category",
    ) -> pd.DataFrame:
        """Normaliza colunas binarias para um padrao consistente.

        Este metodo e especialmente util para colunas como ``Yes/No`` ou
        ``True/False``. O mapeamento reconhece um conjunto amplo de variacoes e
        permite escolher o tipo final de saida.

        Args:
            columns: Colunas binarias alvo.
            true_values: Valores interpretados como verdadeiro. Se ``None``,
                sera usado um conjunto padrao.
            false_values: Valores interpretados como falso. Se ``None``,
                sera usado um conjunto padrao.
            output: Formato final desejado. Valores aceitos:
                ``"category"``, ``"boolean"`` e ``"int"``.

        Returns:
            pd.DataFrame: Copia da base com colunas binarias normalizadas.

        Raises:
            KeyError: Se alguma coluna informada nao existir.
            ValueError: Se ``output`` nao for suportado.

        Examples:
            >>> cleaner = DataCleaner(df)
            >>> cleaner.normalize_binary_columns(
            ...     columns=["International plan", "Voice mail plan", "Churn"],
            ...     output="category",
            ... )
        """

        target_columns = self._resolve_columns(columns)

        true_tokens = {
            "1",
            "true",
            "yes",
            "sim",
            "y",
            "t",
            "verdadeiro",
        }
        false_tokens = {
            "0",
            "false",
            "no",
            "nao",
            "n",
            "f",
            "falso",
        }

        if true_values is not None:
            true_tokens = {str(value).strip().lower() for value in true_values}
        if false_values is not None:
            false_tokens = {str(value).strip().lower() for value in false_values}

        for column in target_columns:
            normalized = self.df[column].apply(
                lambda value: self._normalize_binary_value(
                    value=value,
                    true_tokens=true_tokens,
                    false_tokens=false_tokens,
                )
            )

            if output == "category":
                normalized = normalized.map(
                    {True: "Yes", False: "No"}
                ).astype("category")
            elif output == "boolean":
                normalized = normalized.astype("boolean")
            elif output == "int":
                normalized = normalized.map({True: 1, False: 0}).astype("Int64")
            else:
                raise ValueError("output deve ser 'category', 'boolean' ou 'int'.")

            self.df[column] = normalized

        self._log(
            action="normalize_binary_columns",
            columns=target_columns,
            details=f"Colunas binarias normalizadas para o formato '{output}'.",
        )
        return self.get_dataframe()

    def convert_types(
        self,
        type_mapping: dict[str, str],
        errors: str = "raise",
    ) -> pd.DataFrame:
        """Converte tipos de colunas com base em um mapeamento explicito.

        Tipos suportados:

        - ``"numeric"``
        - ``"int"``
        - ``"float"``
        - ``"string"``
        - ``"category"``
        - ``"boolean"``
        - ``"datetime"``

        Args:
            type_mapping: Dicionario no formato
                ``{coluna: tipo_destino}``.
            errors: Estrategia de tratamento de erro. Valores aceitos:
                ``"raise"``, ``"coerce"`` e ``"ignore"``.

        Returns:
            pd.DataFrame: Copia da base com tipos convertidos.

        Raises:
            KeyError: Se alguma coluna nao existir.
            ValueError: Se algum tipo solicitado nao for suportado.

        Examples:
            >>> cleaner = DataCleaner(df)
            >>> cleaner.convert_types(
            ...     {"Area code": "category", "Total day charge": "float"}
            ... )
        """

        supported_errors = {"raise", "coerce", "ignore"}
        if errors not in supported_errors:
            raise ValueError("errors deve ser 'raise', 'coerce' ou 'ignore'.")

        self._resolve_columns(type_mapping.keys())

        for column, target_type in type_mapping.items():
            self.df[column] = self._convert_series(
                series=self.df[column],
                target_type=target_type,
                errors=errors,
            )

        self._log(
            action="convert_types",
            columns=list(type_mapping.keys()),
            details=f"Conversao de tipos aplicada: {type_mapping}",
        )
        return self.get_dataframe()

    def handle_missing(
        self,
        columns: Sequence[str] | None = None,
        strategy: str = "auto",
        fill_value: Any | None = None,
        drop: bool = False,
    ) -> pd.DataFrame:
        """Trata valores ausentes em uma, varias ou todas as colunas.

        O metodo oferece dois modos principais:

        - preenchimento de nulos;
        - remocao de linhas com nulos nas colunas selecionadas.

        Quando ``drop=False`` e ``strategy="auto"``, a estrategia padrao sera:

        - mediana para colunas numericas;
        - moda para colunas categoricas/textuais.

        Args:
            columns: Colunas alvo. Se ``None``, utiliza todas as colunas.
            strategy: Estrategia de preenchimento. Valores aceitos:
                ``"auto"``, ``"mean"``, ``"median"``, ``"mode"`` e
                ``"constant"``.
            fill_value: Valor fixo usado quando ``strategy="constant"``.
            drop: Se ``True``, remove linhas com nulos nas colunas alvo em vez
                de preencher.

        Returns:
            pd.DataFrame: Copia da base tratada.

        Raises:
            KeyError: Se alguma coluna nao existir.
            ValueError: Se a estrategia for invalida ou incompatvel com o tipo
                da coluna.

        Examples:
            >>> cleaner = DataCleaner(df)
            >>> cleaner.handle_missing(columns=["Total day charge"], strategy="median")
            >>> cleaner.handle_missing(columns=["State"], strategy="mode")
        """

        target_columns = self._resolve_columns(columns)

        if drop:
            rows_before = len(self.df)
            self.df = self.df.dropna(subset=target_columns)
            removed_rows = rows_before - len(self.df)
            self._log(
                action="handle_missing",
                columns=target_columns,
                details=f"Linhas com nulos removidas. Total removido: {removed_rows}.",
            )
            return self.get_dataframe()

        valid_strategies = {"auto", "mean", "median", "mode", "constant"}
        if strategy not in valid_strategies:
            raise ValueError(
                "strategy deve ser 'auto', 'mean', 'median', 'mode' ou 'constant'."
            )

        for column in target_columns:
            series = self.df[column]

            if strategy == "constant":
                self.df[column] = series.fillna(fill_value)
                continue

            if strategy == "auto":
                if pd.api.types.is_numeric_dtype(series):
                    value = series.median()
                else:
                    mode = series.mode(dropna=True)
                    value = mode.iloc[0] if not mode.empty else fill_value
                self.df[column] = series.fillna(value)
                continue

            if strategy == "mean":
                if not pd.api.types.is_numeric_dtype(series):
                    raise ValueError(
                        f"A estrategia 'mean' exige coluna numerica: {column}"
                    )
                self.df[column] = series.fillna(series.mean())
                continue

            if strategy == "median":
                if not pd.api.types.is_numeric_dtype(series):
                    raise ValueError(
                        f"A estrategia 'median' exige coluna numerica: {column}"
                    )
                self.df[column] = series.fillna(series.median())
                continue

            if strategy == "mode":
                mode = series.mode(dropna=True)
                value = mode.iloc[0] if not mode.empty else fill_value
                self.df[column] = series.fillna(value)

        self._log(
            action="handle_missing",
            columns=target_columns,
            details=f"Valores ausentes tratados com estrategia '{strategy}'.",
        )
        return self.get_dataframe()

    def remove_duplicates(
        self,
        subset: Sequence[str] | None = None,
        keep: str = "first",
    ) -> pd.DataFrame:
        """Remove linhas duplicadas da base.

        Args:
            subset: Colunas usadas na comparacao. Se ``None``, usa todas.
            keep: Politica do pandas para manutencao da duplicata restante.
                Valores comuns: ``"first"``, ``"last"`` e ``False``.

        Returns:
            pd.DataFrame: Copia da base sem duplicatas.

        Raises:
            KeyError: Se alguma coluna informada em ``subset`` nao existir.

        Examples:
            >>> cleaner = DataCleaner(df)
            >>> cleaner.remove_duplicates()
        """

        if subset is not None:
            self._resolve_columns(subset)

        rows_before = len(self.df)
        self.df = self.df.drop_duplicates(subset=subset, keep=keep)
        removed_rows = rows_before - len(self.df)

        self._log(
            action="remove_duplicates",
            columns=list(subset) if subset is not None else list(self.df.columns),
            details=f"Duplicatas removidas: {removed_rows}.",
        )
        return self.get_dataframe()

    def run_pipeline(
        self,
        standardize_names: bool = True,
        strip_strings: bool = True,
        binary_columns: Sequence[str] | None = None,
        binary_output: str = "category",
        type_mapping: dict[str, str] | None = None,
        missing_columns: Sequence[str] | None = None,
        missing_strategy: str | None = None,
        drop_duplicates: bool = True,
    ) -> pd.DataFrame:
        """Executa um pipeline basico de tratamento em ordem padronizada.

        O pipeline foi pensado para o uso em notebooks didaticos, quando se
        deseja uma configuracao inicial consistente antes das analises.

        A ordem de execucao e:

        1. padronizacao de nomes;
        2. remocao de espacos em textos;
        3. normalizacao de colunas binarias;
        4. conversao de tipos;
        5. tratamento de ausentes;
        6. remocao de duplicatas.

        Args:
            standardize_names: Define se os nomes das colunas serao
                padronizados.
            strip_strings: Define se colunas textuais terao espacos removidos.
            binary_columns: Lista de colunas binarias a normalizar.
            binary_output: Formato final das colunas binarias.
            type_mapping: Mapeamento de tipos a converter.
            missing_columns: Colunas alvo do tratamento de ausentes.
            missing_strategy: Estrategia de preenchimento de ausentes.
            drop_duplicates: Define se duplicatas serao removidas.

        Returns:
            pd.DataFrame: Copia da base apos o pipeline.

        Examples:
            >>> cleaner = DataCleaner(df)
            >>> cleaner.run_pipeline(
            ...     binary_columns=["international_plan", "voice_mail_plan", "churn"],
            ...     type_mapping={"area_code": "category"},
            ...     missing_strategy="auto",
            ... )
        """

        if standardize_names:
            self.standardize_column_names()
        if strip_strings:
            self.strip_string_values()
        if binary_columns:
            self.normalize_binary_columns(binary_columns, output=binary_output)
        if type_mapping:
            self.convert_types(type_mapping)
        if missing_strategy:
            self.handle_missing(columns=missing_columns, strategy=missing_strategy)
        if drop_duplicates:
            self.remove_duplicates()

        self._log(
            action="run_pipeline",
            columns=list(self.df.columns),
            details="Pipeline basico de tratamento concluido.",
        )
        return self.get_dataframe()

    def get_treatment_log(self) -> pd.DataFrame:
        """Retorna o historico de transformacoes executadas.

        Returns:
            pd.DataFrame: Log tabular com acao, colunas e detalhes.

        Examples:
            >>> cleaner = DataCleaner(df)
            >>> cleaner.standardize_column_names()
            >>> cleaner.get_treatment_log()
        """

        return pd.DataFrame(self.treatment_log)

    def _resolve_columns(
        self,
        columns: Sequence[str] | None,
        only_text: bool = False,
    ) -> list[str]:
        """Valida e resolve a lista de colunas alvo.

        Args:
            columns: Sequencia de colunas solicitadas ou ``None``.
            only_text: Se ``True``, filtra apenas colunas textuais.

        Returns:
            list[str]: Lista validada de colunas.

        Raises:
            KeyError: Se alguma coluna informada nao existir.
        """

        if columns is None:
            resolved = list(self.df.columns)
        else:
            resolved = list(columns)
            missing = [column for column in resolved if column not in self.df.columns]
            if missing:
                raise KeyError(f"Colunas nao encontradas: {missing}")

        if only_text:
            resolved = [
                column
                for column in resolved
                if pd.api.types.is_object_dtype(self.df[column])
                or pd.api.types.is_string_dtype(self.df[column])
                or isinstance(self.df[column].dtype, pd.CategoricalDtype)
            ]

        return resolved

    def _convert_series(
        self,
        series: pd.Series,
        target_type: str,
        errors: str,
    ) -> pd.Series:
        """Converte uma serie individual para o tipo solicitado.

        Args:
            series: Serie de entrada.
            target_type: Tipo de destino.
            errors: Politica de erro aplicada nas conversoes.

        Returns:
            pd.Series: Serie convertida.

        Raises:
            ValueError: Se o tipo nao for suportado.
        """

        normalized_type = target_type.strip().lower()

        if normalized_type == "numeric":
            return pd.to_numeric(series, errors=errors)
        if normalized_type == "int":
            numeric = pd.to_numeric(series, errors=errors)
            return numeric.astype("Int64")
        if normalized_type == "float":
            return pd.to_numeric(series, errors=errors).astype(float)
        if normalized_type == "string":
            return series.astype("string")
        if normalized_type == "category":
            return series.astype("category")
        if normalized_type == "boolean":
            normalized = series.apply(
                lambda value: self._normalize_binary_value(
                    value=value,
                    true_tokens={"1", "true", "yes", "sim", "y", "t", "verdadeiro"},
                    false_tokens={"0", "false", "no", "nao", "n", "f", "falso"},
                )
            )
            return normalized.astype("boolean")
        if normalized_type == "datetime":
            return pd.to_datetime(series, errors=errors)

        raise ValueError(f"Tipo de conversao nao suportado: {target_type}")

    def _normalize_binary_value(
        self,
        value: Any,
        true_tokens: set[str],
        false_tokens: set[str],
    ) -> Any:
        """Normaliza um valor binario individual.

        Args:
            value: Valor original.
            true_tokens: Tokens aceitos como verdadeiro.
            false_tokens: Tokens aceitos como falso.

        Returns:
            Any: ``True``, ``False`` ou ``pd.NA``. Valores nao reconhecidos sao
            preservados quando possivel.
        """

        if pd.isna(value):
            return pd.NA

        if isinstance(value, bool):
            return value

        text = str(value).strip().lower()
        if text in true_tokens:
            return True
        if text in false_tokens:
            return False

        try:
            numeric_value = float(text)
            if numeric_value == 1:
                return True
            if numeric_value == 0:
                return False
        except ValueError:
            pass

        return pd.NA

    def _log(self, action: str, columns: Sequence[str], details: str) -> None:
        """Registra uma entrada no historico interno de tratamento.

        Args:
            action: Nome da acao executada.
            columns: Colunas impactadas.
            details: Descricao textual do processo.
        """

        self.treatment_log.append(
            {
                "action": action,
                "columns": ", ".join(columns),
                "details": details,
                "rows": int(self.df.shape[0]),
                "columns_count": int(self.df.shape[1]),
            }
        )
