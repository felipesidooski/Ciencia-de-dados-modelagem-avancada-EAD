"""Ponto de entrada em linha de comando para a estrutura de AED.

Este script conecta as classes do projeto a uma interface simples baseada em
argumentos. A ideia e permitir a execucao de apresentacao, limpeza e analise
univariada sem precisar escrever codigo adicional.
"""

from __future__ import annotations
import argparse
import contextlib
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Generator, Sequence

import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    """Constroi o parser base de argumentos do projeto.

    Returns:
        argparse.ArgumentParser: Parser configurado com os argumentos
        principais da aplicacao.

    Examples:
        >>> parser = build_parser()
        >>> isinstance(parser, argparse.ArgumentParser)
        True
    """

    parser = argparse.ArgumentParser(
        description=(
            "Executa processos de carregamento, limpeza, analise univariada "
            "e analise multivariada sobre um dataset CSV."
        ),
        epilog=(
            "Analise univariada dinamica: use argumentos no formato "
            "--uni-<nome_da_coluna>, por exemplo --uni-churn ou "
            "--uni-total_day_minutes. Analise multivariada: use --multi-corr, "
            "--multi-target ou --multi-rel."
        ),
    )
    parser.add_argument(
        "--file",
        required=True,
        help="Nome do arquivo CSV dentro do dataset do Kaggle a ser processado.",
    )
    parser.add_argument(
        "--dataset",
        default="mnassrib/telecom-churn-datasets",
        help=(
            "Identificador do dataset no Kaggle no formato "
            "'usuario/nome-do-dataset'."
        ),
    )
    parser.add_argument(
        "--sep",
        default=",",
        help="Separador do CSV. O padrao e ','.",
    )
    parser.add_argument(
        "--encoding",
        default="utf-8",
        help="Codificacao do arquivo CSV. O padrao e 'utf-8'.",
    )
    parser.add_argument(
        "--presentatio",
        action="store_true",
        help="Apresenta o dataset com resumo global, volumetria e amostra.",
    )
    parser.add_argument(
        "--presentation",
        action="store_true",
        help="Alias de --presentatio para apresentar o dataset.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Executa o pipeline basico de limpeza e apresenta o resultado.",
    )
    parser.add_argument(
        "--target",
        default="churn",
        help="Variavel alvo usada nas analises multivariadas. O padrao e 'churn'.",
    )
    parser.add_argument(
        "--multi-corr",
        nargs="?",
        const="auto",
        default=None,
        help=(
            "Executa matriz de correlacao. Use 'auto' ou informe colunas "
            "separadas por virgula."
        ),
    )
    parser.add_argument(
        "--multi-target",
        nargs="?",
        const="auto",
        default=None,
        help=(
            "Compara colunas com a variavel alvo. Use 'auto' ou informe "
            "colunas separadas por virgula."
        ),
    )
    parser.add_argument(
        "--multi-rel",
        nargs=2,
        action="append",
        metavar=("X", "Y"),
        help="Analisa a relacao entre duas variaveis. Pode ser repetido.",
    )
    parser.add_argument(
        "--hue",
        default=None,
        help="Coluna opcional para colorir relacoes multivariadas, como 'churn'.",
    )
    return parser


def extract_univariate_columns(argv: Sequence[str]) -> list[str]:
    """Extrai colunas solicitadas no formato dinamico ``--uni-<coluna>``.

    Esse formato foi adotado para aproximar a interface da especificacao do
    projeto. Como o nome da coluna faz parte do proprio argumento, esta funcao
    percorre os parametros crus recebidos na linha de comando e coleta todos os
    prefixos ``--uni-`` encontrados.

    Args:
        argv: Lista de argumentos crus recebidos pela aplicacao.

    Returns:
        list[str]: Colunas solicitadas para analise univariada.

    Examples:
        >>> extract_univariate_columns(["--uni-churn", "--uni-total_day_minutes"])
        ['churn', 'total_day_minutes']
    """

    columns: list[str] = []

    for argument in argv:
        if argument.startswith("--uni-"):
            column_name = argument[len("--uni-") :].strip()
            if column_name:
                columns.append(column_name)

    return columns


def parse_column_list(value: str | None) -> list[str] | None:
    """Converte um argumento textual em lista de colunas.

    Args:
        value: Texto recebido pela linha de comando. Os valores ``None``,
            ``"auto"`` e ``"all"`` indicam selecao automatica.

    Returns:
        list[str] | None: Lista de colunas ou ``None`` para selecao automatica.

    Examples:
        >>> parse_column_list("churn,total_day_minutes")
        ['churn', 'total_day_minutes']
        >>> parse_column_list("auto") is None
        True
    """

    if value is None:
        return None

    normalized_value = value.strip().lower()
    if normalized_value in {"", "auto", "all", "*"}:
        return None

    return [column.strip() for column in value.split(",") if column.strip()]


def print_section(title: str) -> None:
    """Imprime um titulo simples para organizar a saida no terminal.

    Args:
        title: Texto que identifica a secao apresentada.

    Examples:
        >>> print_section("Resumo")
    """

    line = "=" * len(title)
    print(f"\n{title}\n{line}")


def download_kaggle_dataset(dataset: str) -> Path:
    """Baixa um dataset usando o pacote oficial ``kagglehub``.

    A implementacao segue o padrao recomendado pelo Kaggle:

    ``path = kagglehub.dataset_download("mnassrib/telecom-churn-datasets")``

    Args:
        dataset: Identificador do dataset no Kaggle.

    Returns:
        Path: Diretorio onde o ``kagglehub`` disponibilizou os arquivos.

    Examples:
        >>> # Exemplo ilustrativo
        >>> # path = download_kaggle_dataset("mnassrib/telecom-churn-datasets")
    """

    try:
        import kagglehub
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "O pacote 'kagglehub' nao esta instalado no ambiente atual. "
            "Instale as dependencias com 'pip install -r requirements.txt'."
        ) from error

    try:
        downloaded_path = kagglehub.dataset_download(dataset)
    except Exception as error:
        raise RuntimeError(
            "Falha ao baixar o dataset do Kaggle. "
            f"Dataset: {dataset}. Detalhes: {error}"
        ) from error

    return Path(downloaded_path)


def copy_dataset_to_temp(downloaded_path: Path, destination_dir: Path) -> Path:
    """Copia os arquivos baixados pelo ``kagglehub`` para uma pasta temporaria.

    O ``kagglehub`` pode reutilizar um cache local. Para preservar o requisito
    de apagar os arquivos usados ao final do processamento sem mexer no cache do
    pacote, copiamos o conteudo para um diretorio temporario controlado pelo
    script.

    Args:
        downloaded_path: Pasta retornada por ``kagglehub.dataset_download``.
        destination_dir: Pasta temporaria criada pela aplicacao.

    Returns:
        Path: Diretorio temporario contendo uma copia dos arquivos do dataset.

    Raises:
        FileNotFoundError: Se o caminho retornado pelo ``kagglehub`` nao existir.

    Examples:
        >>> # Exemplo ilustrativo
        >>> # copy_dataset_to_temp(Path("/cache/dataset"), Path("/tmp/run"))
    """

    if not downloaded_path.exists():
        raise FileNotFoundError(
            f"O caminho retornado pelo kagglehub nao existe: {downloaded_path}"
        )

    temp_dataset_dir = destination_dir / "dataset"
    shutil.copytree(downloaded_path, temp_dataset_dir)
    return temp_dataset_dir


def resolve_downloaded_file(download_dir: Path, file_name: str) -> Path:
    """Localiza o arquivo solicitado entre os arquivos baixados do Kaggle.

    Args:
        download_dir: Diretorio temporario onde o dataset foi extraido.
        file_name: Nome do arquivo desejado dentro do dataset.

    Returns:
        Path: Caminho absoluto do arquivo solicitado.

    Raises:
        FileNotFoundError: Se o arquivo solicitado nao existir no download.

    Examples:
        >>> # Exemplo ilustrativo
        >>> # resolve_downloaded_file(Path("/tmp/base"), "churn-bigml-80.csv")
    """

    requested_name = Path(file_name).name
    available_files = sorted(path for path in download_dir.rglob("*") if path.is_file())

    for path in available_files:
        if path.name == requested_name:
            return path.resolve()

    available_names = "\n".join(f"- {path.name}" for path in available_files)
    raise FileNotFoundError(
        "Arquivo solicitado nao foi encontrado dentro do dataset baixado.\n"
        f"Arquivo pedido: {requested_name}\n"
        f"Arquivos disponiveis:\n{available_names}"
    )


@contextlib.contextmanager
def prepare_kaggle_file(dataset: str, file_name: str) -> Generator[Path, None, None]:
    """Baixa um dataset via ``kagglehub``, expõe um arquivo e limpa ao final.

    O metodo usa ``kagglehub.dataset_download`` para obter o dataset, copia os
    arquivos para um diretorio temporario, resolve o arquivo pedido e garante a
    limpeza automatica da copia temporaria quando o processamento termina.

    Observacao: o cache interno do ``kagglehub`` pode permanecer no ambiente,
    porque ele e controlado pela propria biblioteca. O script apaga a copia
    temporaria usada no processamento.

    Args:
        dataset: Identificador do dataset do Kaggle.
        file_name: Nome do arquivo desejado dentro do dataset.

    Yields:
        Path: Caminho temporario do arquivo pronto para leitura.

    Raises:
        RuntimeError: Se o download falhar.
        FileNotFoundError: Se o arquivo nao existir no dataset.

    Examples:
        >>> # Exemplo ilustrativo
        >>> # with prepare_kaggle_file("mnassrib/telecom-churn-datasets", "churn-bigml-80.csv") as file_path:
        >>> #     print(file_path)
    """

    with tempfile.TemporaryDirectory(prefix="kaggle_dataset_") as temp_dir:
        temp_path = Path(temp_dir)
        downloaded_path = download_kaggle_dataset(dataset=dataset)
        temp_dataset_path = copy_dataset_to_temp(
            downloaded_path=downloaded_path,
            destination_dir=temp_path,
        )
        file_path = resolve_downloaded_file(
            download_dir=temp_dataset_path,
            file_name=file_name,
        )
        yield file_path


def load_dataframe(file_path: str, sep: str, encoding: str) -> tuple[DataLoader, pd.DataFrame]:
    """Carrega o dataset e retorna o loader junto com a base lida.

    Args:
        file_path: Caminho do arquivo CSV.
        sep: Separador de colunas.
        encoding: Codificacao do arquivo.

    Returns:
        tuple[DataLoader, pd.DataFrame]: Instancia do carregador e copia da
        base carregada.

    Examples:
        >>> # Exemplo ilustrativo
        >>> # loader, df = load_dataframe("dados.csv", ",", "utf-8")
    """

    from data_loader import DataLoader

    loader = DataLoader(file_path=file_path, sep=sep, encoding=encoding)
    dataframe = loader.load()
    return loader, dataframe


def run_presentation(loader: DataLoader) -> None:
    """Executa a apresentacao inicial do dataset.

    Sao exibidos resumo global, resumo por coluna, estatisticas descritivas e
    uma amostra das primeiras linhas.

    Args:
        loader: Carregador ja inicializado e com base carregada.

    Examples:
        >>> # Exemplo ilustrativo
        >>> # run_presentation(loader)
    """

    bundle = loader.build_presentation_bundle(sample_rows=5)

    print_section("Resumo Global")
    print(bundle["overall_summary"].to_string(index=False))

    print_section("Volumetria por Coluna")
    print(bundle["column_summary"].to_string(index=False))

    print_section("Estatisticas Descritivas")
    print(bundle["describe"].to_string())

    print_section("Amostra Inicial")
    print(bundle["preview"].to_string(index=False))


def run_cleaning(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Executa um pipeline padrao de limpeza e imprime o resultado.

    O pipeline atual realiza:

    - padronizacao de nomes de colunas;
    - remocao de espacos extras em textos;
    - remocao de duplicatas.

    Alem disso, aplica algumas conversoes uteis para o dataset de churn quando
    as colunas correspondentes estiverem presentes.

    Args:
        dataframe: Base original carregada.

    Returns:
        pd.DataFrame: Base tratada pronta para analise.

    Examples:
        >>> # Exemplo ilustrativo
        >>> # clean_df = run_cleaning(df)
    """

    from data_cleaner import DataCleaner

    cleaner = DataCleaner(dataframe)
    cleaner.standardize_column_names()
    cleaner.strip_string_values()

    current_df = cleaner.get_dataframe()
    binary_candidates = [
        column
        for column in ["international_plan", "voice_mail_plan", "churn"]
        if column in current_df.columns
    ]
    if binary_candidates:
        cleaner.normalize_binary_columns(binary_candidates, output="category")

    current_df = cleaner.get_dataframe()
    type_mapping = {}
    if "area_code" in current_df.columns:
        type_mapping["area_code"] = "category"
    if type_mapping:
        cleaner.convert_types(type_mapping)

    cleaner.remove_duplicates()
    cleaned_df = cleaner.get_dataframe()

    print_section("Log de Tratamento")
    print(cleaner.get_treatment_log().to_string(index=False))

    print_section("Base Limpa - Amostra")
    print(cleaned_df.head().to_string(index=False))

    print_section("Base Limpa - Tipos")
    print(cleaned_df.dtypes.astype(str).to_string())

    return cleaned_df


def run_univariate_analysis(dataframe: pd.DataFrame, columns: Sequence[str]) -> None:
    """Executa analise univariada para uma ou mais colunas.

    Args:
        dataframe: Base a ser analisada.
        columns: Colunas solicitadas via argumentos dinamicos ``--uni-*``.

    Raises:
        KeyError: Se alguma coluna solicitada nao existir.

    Examples:
        >>> # Exemplo ilustrativo
        >>> # run_univariate_analysis(df, ["churn"])
    """

    from univariate_analyzer import UnivariateAnalyzer

    analyzer = UnivariateAnalyzer(dataframe)

    for column in columns:
        print_section(f"Analise Univariada - {column}")
        summary = analyzer.analyze(column)
        print(summary["summary_table"].to_string(index=False))


def run_multivariate_analysis(
    dataframe: pd.DataFrame,
    target: str,
    corr_columns: str | None = None,
    target_columns: str | None = None,
    relationships: Sequence[Sequence[str]] | None = None,
    hue: str | None = None,
) -> None:
    """Executa analises multivariadas solicitadas pela linha de comando.

    Args:
        dataframe: Base limpa a ser analisada.
        target: Coluna alvo usada nas comparacoes com a variavel dependente.
        corr_columns: Colunas separadas por virgula para a matriz de correlacao.
            Quando ``None`` ou ``"auto"``, usa todas as colunas numericas.
        target_columns: Colunas separadas por virgula para comparacao com o alvo.
            Quando ``None`` ou ``"auto"``, usa todas as colunas exceto o alvo.
        relationships: Sequencia de pares ``[x, y]`` para analise de relacao.
        hue: Coluna opcional para colorir graficos de relacao.

    Examples:
        >>> # Exemplo ilustrativo
        >>> # run_multivariate_analysis(df, target="churn", corr_columns="auto")
    """

    from multivariate_analyzer import MultivariateAnalyzer

    analyzer = MultivariateAnalyzer(dataframe, target=target)

    if corr_columns is not None:
        print_section("Analise Multivariada - Correlacao")
        corr = analyzer.correlation_analysis(columns=parse_column_list(corr_columns))
        print(corr.to_string())

    if target_columns is not None:
        print_section(f"Analise Multivariada - Comparacao com {target}")
        results = analyzer.target_analysis(columns=parse_column_list(target_columns))

        for column_name, table in results.items():
            print_section(f"{column_name} x {target}")
            print(table.to_string(index=False))

    if relationships:
        for x_column, y_column in relationships:
            print_section(f"Analise Multivariada - {x_column} x {y_column}")
            relationship = analyzer.analyze_relationship(
                x=x_column,
                y=y_column,
                hue=hue,
            )
            print(f"Tipo de analise: {relationship['analysis_type']}")
            print(relationship["summary_table"].to_string())


def main(argv: Sequence[str] | None = None) -> int:
    """Executa o fluxo principal da aplicacao.

    Args:
        argv: Argumentos opcionais para execucao programatica. Quando ``None``,
            usa os argumentos reais da linha de comando.

    Returns:
        int: Codigo de saida do processo.

    Examples:
        >>> # Exemplo ilustrativo
        >>> # main(["--file", "churn-bigml-80.csv", "--presentatio"])
    """

    raw_args = list(sys.argv[1:] if argv is None else argv)
    uni_columns = extract_univariate_columns(raw_args)
    filtered_args = [argument for argument in raw_args if not argument.startswith("--uni-")]

    parser = build_parser()
    args = parser.parse_args(filtered_args)
    has_multivariate = any(
        [
            args.multi_corr is not None,
            args.multi_target is not None,
            args.multi_rel is not None,
        ]
    )

    if not (
        args.presentatio
        or args.presentation
        or args.clean
        or uni_columns
        or has_multivariate
    ):
        parser.error(
            "Informe ao menos uma operacao: --presentatio, --presentation, "
            "--clean, --uni-<nome_da_coluna>, --multi-corr, --multi-target "
            "ou --multi-rel."
        )

    try:
        with prepare_kaggle_file(dataset=args.dataset, file_name=args.file) as file_path:
            print_section("Origem dos Dados")
            print(f"Dataset Kaggle: {args.dataset}")
            print(f"Arquivo selecionado: {args.file}")
            print(f"Arquivo temporario: {file_path}")
            print("Observacao: os arquivos baixados serao removidos automaticamente ao final.")

            loader, dataframe = load_dataframe(
                file_path=str(file_path),
                sep=args.sep,
                encoding=args.encoding,
            )

            if args.presentatio or args.presentation:
                run_presentation(loader)

            cleaned_df = dataframe
            if args.clean or uni_columns or has_multivariate:
                cleaned_df = run_cleaning(dataframe)

            if uni_columns:
                run_univariate_analysis(cleaned_df, uni_columns)

            if has_multivariate:
                run_multivariate_analysis(
                    dataframe=cleaned_df,
                    target=args.target,
                    corr_columns=args.multi_corr,
                    target_columns=args.multi_target,
                    relationships=args.multi_rel,
                    hue=args.hue,
                )
    except (FileNotFoundError, RuntimeError) as error:
        parser.error(str(error))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
